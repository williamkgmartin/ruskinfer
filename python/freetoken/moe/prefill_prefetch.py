# Added by William Martin (2026) for ruskinfer (Apache-2.0).
"""Early expert fetches for short prompts.

A short prompt loads only the experts it routes to (``ensure_experts_prefill``), and a layer's routes are known only once
the layer runs, so PCIe is idle while the GPU computes. Experts are used very unevenly though: the ones recent prompts
used most are almost always needed again. While a layer runs, the copy engine brings in the next layer's most used
experts that are not cached. The layer then finds them as ordinary cache hits, and a wrong guess costs only its copy.

The guesses land in slots set aside for the length of the prompt, two alternating groups taken from the least recently
used ones. Only the layer they were fetched for is told about them: ``slot_for_id`` lists none before the prompt is done, so
one that fails halfway leaves no wrong entry behind. Their ``usage`` is ``RESERVED``, which no eviction picks."""

from __future__ import annotations

import os
import weakref

import numpy as np
import torch

RESERVED = 1 << 40
# experts per layer and prompt token: longer prompts leave PCIe idle for longer and need more of the experts; 0 turns it off
_PER_TOKEN = float(os.getenv("FREETOKEN_PREFILL_PREFETCH_PER_TOKEN", "0.13"))
_MAX = int(os.getenv("FREETOKEN_PREFILL_PREFETCH_MAX", "128"))


class PrefillPrefetch:
    def __init__(self, cache) -> None:
        # the cache owns this: a cycle would leave its GPU memory to the garbage collector
        self.cache = weakref.proxy(cache)
        # how much of recent prompts each expert served, [layers, experts]; the assignment of each prompt adds to it
        self.popularity = torch.zeros(cache.num_layers, cache.num_experts, device=cache.device)
        self.stream = torch.cuda.Stream(cache.device)
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.free = [torch.cuda.Event(), torch.cuda.Event()]
        self.active = False

    @staticmethod
    def usable(cache) -> bool:
        return (
            _PER_TOKEN > 0
            and cache.device.type == "cuda"
            and len(cache.pool_sizes) == 1
            and cache.layer_order is None
            and cache.expert_range is None
            and cache._copy_fused_ok
            and not cache._unpinned_layers
        )

    def abandon(self) -> None:
        """Give the slots back after a prompt that raised before its last layer."""
        if self.active:
            self.stream.synchronize()
            self.cache.usage.masked_fill_(self.cache.usage == RESERVED, 0)
            self.active = False

    def begin(self, num_tokens: int) -> None:
        """At a short prompt's first layer: choose the slots and every layer's experts, and start on layer 1."""
        cache = self.cache
        self.abandon()
        count = min(int(_PER_TOKEN * num_tokens), _MAX, (cache.cache_size - cache.num_experts) // 2)
        if count <= 0 or cache.num_layers < 2:
            return
        # the only host sync: what is cached now. Nothing but this prompt changes it until the last layer
        state = torch.cat((self.popularity.view(-1).double(), cache.slot_for_id.view(-1).double(), cache.usage.double())).cpu().numpy()
        total = cache.num_layers * cache.num_experts
        popularity, slot_of, usage = state[:total], state[total : 2 * total], state[2 * total :]
        if not popularity.any():
            return  # nothing served yet
        slots = np.argsort(usage, kind="stable")[: 2 * count]
        reserved = np.zeros(cache.cache_size, dtype=bool)
        reserved[slots] = True
        cached = slot_of >= 0
        evicted = np.nonzero(cached)[0]
        evicted = evicted[reserved[slot_of[evicted].astype(np.int64)]]
        cached[evicted] = False
        score = np.where(cached, 0.0, popularity).reshape(cache.num_layers, -1)
        top = np.argsort(-score, axis=1, kind="stable")[:, :count]
        self.experts = [np.sort(ids[score[l, ids] > 0]) for l, ids in enumerate(top)]
        self.slots = [np.sort(slots[:count]), np.sort(slots[count:])]

        device = cache.device
        both = torch.from_numpy(np.concatenate(self.slots)).to(device)
        experts = torch.from_numpy(np.concatenate(self.experts).astype(np.int32)).to(device)
        self._experts_dev = experts.split([len(e) for e in self.experts])
        self._slots_dev = both.int().split(count)
        self._reserved = both
        cache.slot_for_id.view(-1).index_fill_(0, torch.from_numpy(evicted).to(device), -1)
        cache.id_of_slot.index_fill_(0, both, -1)
        cache.usage.index_fill_(0, both, RESERVED)
        self.active = True
        self.fetch(1)

    def fetch(self, layer_id: int) -> None:
        """Start copying ``layer_id``'s experts, over those of the layer two before it, whose GEMMs are launched."""
        cache, group = self.cache, layer_id % 2
        if not self.active or layer_id >= cache.num_layers:
            return
        experts = self.experts[layer_id]
        self.free[group].record()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self.free[group])
            if len(experts):
                slots = self.slots[group][: len(experts)]
                dst, src, size = [], [], []
                for b, feat in enumerate(cache._row_bytes[cache.layer_layout[layer_id]]):
                    if feat:
                        dst.append(cache._copy_dst_ptrs_host[b] + slots * feat)
                        src.append(cache._copy_src_ptrs_host[layer_id][b] + experts * feat)
                        size.append(np.full(len(experts), feat))
                cache._batch_memcpy(
                    *(torch.from_numpy(np.concatenate(a).astype(np.int64)) for a in (dst, src, size)), self.stream.cuda_stream
                )
            self.ready[group].record(self.stream)

    def arrive(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Before the layer's assignment: (experts, their slots) fetched for it, which its GEMMs may read from here on."""
        if not self.active or layer_id == 0:
            return None
        group, experts = layer_id % 2, self._experts_dev[layer_id]
        torch.cuda.current_stream(self.cache.device).wait_event(self.ready[group])
        return experts, self._slots_dev[group][: len(experts)]

    def after(self, layer_id: int) -> None:
        """After the layer's GEMMs were launched: its slots are free for the layer after next."""
        if not self.active:
            return
        if layer_id + 1 < self.cache.num_layers:
            self.fetch(layer_id + 2)
        else:
            self._keep_last()
            self.active = False

    def _keep_last(self) -> None:
        """The prompt is done: list what the two groups hold now, the experts of the last two layers, as cached, and free the rest."""
        cache = self.cache
        cache.usage.index_fill_(0, self._reserved, 0)
        for layer_id in range(max(cache.num_layers - 2, 1), cache.num_layers):
            experts = self._experts_dev[layer_id]
            slots = self._slots_dev[layer_id % 2][: len(experts)]
            cache.slot_for_id[layer_id].index_copy_(0, experts.long(), slots.to(cache.slot_for_id.dtype))
            cache.id_of_slot.index_copy_(0, slots.long(), (layer_id * cache.num_experts + experts).to(cache.id_of_slot.dtype))
            # as recent as a hit of this prompt
            cache.usage.index_copy_(0, slots.long(), (cache.step - cache.num_layers).clamp_min(1).expand(len(slots)))
