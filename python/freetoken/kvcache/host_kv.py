"""K/V in pinned host RAM for sparse attention, with a small GPU cache of the token groups that decode reads.

Sparse attention (QSA) reads ~2,000 tokens per layer and query whatever the context length, and consecutive steps read
mostly the same ones. So a long context can live in host RAM: decode copies only the groups that ``GroupCache`` misses over
PCIe, and a prefill chunk, which reads all over the context, copies one layer at a time into a GPU window
(``QSAKVCache.load_window``). The attention output is bit-identical to K/V in VRAM. HiSparse (arXiv 2608.07009) has the
same split.
"""

from __future__ import annotations

import math

import torch


_claimed: list[torch.Tensor] = []


def claim_host_kv(nbytes: int) -> None:
    """Pin ``nbytes`` now for the next ``alloc_host_kv``.

    The engine calls this before it loads the experts, while RAM is free. Pinned after them, a 128K context's 2.5 GiB must
    evict that much file cache at once, which stalled a 32 GB machine for seconds; the experts arrive at disk speed."""
    from freetoken.kernel.pinned import alloc_pinned_tensor

    _claimed[:] = [alloc_pinned_tensor(nbytes, dtype=torch.uint8)]


def alloc_host_kv(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Uninitialized pinned host tensor of exactly ``shape``, and the same memory as a CUDA tensor for the kernels.

    torch's own pinned allocator rounds up to a power of two, 4 GB for the 2.6 GB of a 128K context."""
    from freetoken.kernel.pinned import alloc_pinned_tensor, device_ptr

    nbytes = math.prod(shape) * dtype.itemsize
    claimed = _claimed.pop() if _claimed else None
    if claimed is not None and nbytes <= claimed.numel():
        host = claimed[:nbytes].view(dtype).view(shape)
    else:
        claimed = None  # too small: free it before allocating again
        host = alloc_pinned_tensor(*shape, dtype=dtype)
    alias = torch.empty(0, dtype=dtype, device=device)  # its device has an index, which a storage needs
    storage = torch._C._construct_storage_from_data_pointer(device_ptr(host), alias.device, host.numel() * host.element_size())
    return host, alias.set_(storage, 0, shape)


class GroupCache:
    """Per-layer LRU cache of KV token groups on the GPU.

    A group is ``ratio`` consecutive KV slots, keyed by ``slot // ratio``. Every operation has a fixed shape and stays on the
    GPU, so a decode step can be captured in a CUDA graph.
    """

    def __init__(self, k: torch.Tensor, v: torch.Tensor, slots: int, ratio: int, device: torch.device) -> None:
        layers, pages, page_size, heads, dim = k.shape
        self.slots, self.ratio = slots, ratio
        self.num_groups = n = pages * page_size // ratio
        self._source = [t.reshape(layers, n, ratio, heads, dim) for t in (k, v)]
        # row ``slots`` and group ``n`` are sinks that masked-off scatters write to
        self._data = torch.zeros(2, layers, slots + 1, ratio, heads, dim, dtype=k.dtype, device=device)
        self._slot_of = torch.full((layers, 1, n + 1), -1, dtype=torch.int32, device=device)
        self._group_in = torch.full((layers, slots + 1), n, dtype=torch.int64, device=device)
        self._used_at = torch.zeros(layers, slots, dtype=torch.int64, device=device)
        self._clock = torch.zeros(layers, 1, dtype=torch.int64, device=device)

    @staticmethod
    def groups_per_step(rows: int, width: int, ratio: int) -> int:
        """Most distinct groups ``rows`` selections of ``width`` tokens name: whole groups plus one partial group each."""
        return rows * (width // ratio + 1)

    @staticmethod
    def bytes_for(layers: int, slots: int, ratio: int, token_bytes: int) -> int:
        """GPU bytes that do not depend on the context: the cached rows and their owner and last-use entries."""
        return layers * (slots + 1) * (ratio * token_bytes + 16)

    @staticmethod
    def bytes_per_token(layers: int, ratio: int) -> int:
        return -(-4 * layers // ratio)  # one int32 slot entry per group and layer

    def fits(self, rows: int, width: int) -> bool:
        return self.groups_per_step(rows, width, self.ratio) <= self.slots

    def invalidate(self, layer: int, out_loc: torch.Tensor) -> None:
        """Forget the groups that hold the KV slots ``out_loc``, whose K/V was just rewritten."""
        self._slot_of[layer, 0].index_fill_(0, out_loc.to(torch.int64) // self.ratio, -1)

    def fetch(self, layer: int, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Make the KV slots ``tokens`` ([rows, width], -1 = none) resident.

        Returns ``(k, v, table)``: the layer's cached rows and the ``[1, groups]`` map from group to row, in the layout of a
        paged pool with ``ratio`` tokens per page."""
        from freetoken.kernel.triton.kv_groups import copy_rows

        n, sink = self.num_groups, self.slots
        slot_of, group_in, used_at = self._slot_of[layer, 0], self._group_in[layer], self._used_at[layer]
        now = self._clock[layer].add_(1)
        # sorted, so that each distinct group is handled once, at its first occurrence
        group = torch.where(tokens >= 0, tokens // self.ratio, n).flatten().to(torch.int64).sort().values
        first = torch.ones_like(group, dtype=torch.bool)
        first[1:] = group[1:] != group[:-1]
        first &= group < n
        slot = slot_of[group].to(torch.int64)
        hit, miss = first & (slot >= 0), first & (slot < 0)
        stamps = torch.cat([used_at, used_at.new_zeros(1)])
        stamps.scatter_(0, torch.where(hit, slot, sink), now.expand(group.numel()))
        # the least recently used slots, after this step's hits were stamped: there are enough slots for every group of a
        # step (fits), so none of them is a slot this step reads
        most = self.groups_per_step(tokens.shape[0], tokens.shape[1], self.ratio)
        assert most <= self.slots, f"{tuple(tokens.shape)} tokens can name {most} groups, the cache holds {self.slots}"
        victims = stamps[: self.slots].topk(most, largest=False).indices
        dst = torch.where(miss, victims[(miss.cumsum(0) - 1).clamp(0, most - 1)], sink)
        # drop the evicted group's entry, unless that group was rewritten since and lives in another slot
        old = torch.where(miss, group_in[dst], n)
        slot_of.scatter_(0, torch.where(slot_of[old] == dst, old, n), -1)
        slot_of.scatter_(0, torch.where(miss, group, n), dst.to(torch.int32))
        slot_of[n:].fill_(-1)
        group_in.scatter_(0, dst, group)
        stamps.scatter_(0, dst, now.expand(group.numel()))
        used_at.copy_(stamps[: self.slots])
        for source, data in zip(self._source, self._data):
            copy_rows(source[layer], data[layer], group, dst, miss)
        return self._data[0, layer], self._data[1, layer], self._slot_of[layer]


__all__ = ["GroupCache", "alloc_host_kv"]
