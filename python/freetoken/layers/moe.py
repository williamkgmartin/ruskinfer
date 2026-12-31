# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
import os
from typing import TYPE_CHECKING, Iterator, Tuple

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import DistributedCommunicator, get_tp_info
from freetoken.moe import is_offload_moe_strategy
from freetoken.moe.fused import fused_topk
from freetoken.moe.offload_cache import OffloadMoeCache


from .base import BaseOP
from .quantization import ExpertView, LayerKind, QuantConfig, quant_method_for

if TYPE_CHECKING:
    from freetoken.distributed.peer import PeerSum
    from freetoken.models.config import ModelConfig

# Router decision (topk_weights[float32], topk_ids[int32]) for models whose router
# is computed outside the MoE layer. Such models call ``routed_forward`` with a
# precomputed routing instead of going through the generic softmax+top-k path.
TopK = Tuple[torch.Tensor, torch.Tensor]

# Hybrid decode overlaps the CPU overflow GEMV behind the GPU PCIe fetch + GEMM by
# default. Set FREETOKEN_HYBRID_OVERLAP=0 to force the serial path (CPU sync before the
# GPU work) -- a measurement-only escape hatch to A/B the overlap benefit.
_HYBRID_OVERLAP = os.getenv("FREETOKEN_HYBRID_OVERLAP", "1") != "0"

# Sparse short-prompt prefill: for prompts with at most this many tokens, load only the
# missing active experts into the LRU slot cache instead of streaming all num_experts over
# PCIe and invalidating the 2*num_experts prefill staging slots. Set to 0 to disable.
_SPARSE_PREFILL_MAX_TOKENS = int(os.getenv("FREETOKEN_SPARSE_PREFILL_MAX_TOKENS", "384"))
# The same limit where the CPU computes a share of the missing experts (hybrid): streaming whole layers catches up later.
_SHARED_PREFILL_MAX_TOKENS = int(os.getenv("FREETOKEN_SPARSE_PREFILL_MAX_TOKENS", "1536"))


def shared_prefill_max_tokens() -> int:
    return min(_SHARED_PREFILL_MAX_TOKENS, 4096)  # it sizes the CPU executor's buffers


def can_share_prefill(layers, cache: OffloadMoeCache) -> bool:
    """Whether the CPU can compute a share of short prompts' experts, asked once for the whole model: the layers of one
    prompt must all load their experts the same way, as streaming writes over slots that the other way uses."""
    if any(layer.__dict__.get("_expert_lora") is not None or layer.expert_range is not None for layer in layers):
        return False  # the CPU has no expert LoRA, and one GPU's share of the experts takes the kernel of decode
    # a GPU kernel that does not skip the CPU's routes reads slot 0 for them, times 0: its content must be of the layer's format
    one_format = len(set(cache.layer_layout)) == 1
    return one_format or all(layer.prefill_skips_inactive_slots for layer in layers)


# unpinned (locked / mapped) layers' prefill copies only the routed experts; 0 copies whole layers (A/B switch)
_UNPINNED_SPARSE_PREFILL = os.getenv("FREETOKEN_UNPINNED_SPARSE_PREFILL", "1") != "0"

# Near-lossless cache-biased routing & hit-preserving cold-miss pruning (opt-in, default 0.0 = exact lossless):
# - FREETOKEN_MOE_CACHE_BIAS: selection-only logit bonus for GPU-resident experts during decode/verify
#   while keeping unbiased softmax routing weights.
# - FREETOKEN_MOE_MISS_PRUNE_W: drop non-resident tail misses with weight < threshold (keeping all
#   GPU hits and top MIN_K experts), renormalizing surviving weights.
_MOE_CACHE_BIAS = float(os.getenv("FREETOKEN_MOE_CACHE_BIAS", "0.0"))
_MOE_CACHE_BIAS_PROTECT_ENDS = int(os.getenv("FREETOKEN_MOE_CACHE_BIAS_PROTECT_ENDS", "0"))
_MOE_MISS_PRUNE_W = float(os.getenv("FREETOKEN_MOE_MISS_PRUNE_W", "0.0"))
_MOE_MISS_PRUNE_MIN_K = int(os.getenv("FREETOKEN_MOE_MISS_PRUNE_MIN_K", "2"))


class MoELayer(BaseOP):
    """Resident routed experts.

    The expert format comes from ``quant_method`` (declared by ``create_weights``, run by
    ``apply``); without a ``quant_config`` the experts are plain bf16. The gated activation is
    ``act(clamp(g, limit) * alpha) * (clamp(u) + beta)`` with ``interleaved`` gate|up rows
    for gpt-oss."""

    quant_layer_kind = LayerKind.MOE

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        allocate_experts: bool = True,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        layer_id: int | None = None,
        strategy: str = "resident",
        decode_target: str = "gpu",
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self._comm = DistributedCommunicator()

        tp_info = get_tp_info()
        self.tp_rank = tp_info.rank
        self.tp_size = tp_size = tp_info.size
        self.renormalize = renormalize
        self.activation = activation
        self.apply_router_weight_on_input = apply_router_weight_on_input
        self.alpha = alpha
        self.beta = beta
        self.limit = limit
        self.interleaved = interleaved
        self.has_bias = has_bias
        self.layer_id = layer_id
        self.strategy = strategy
        self.decode_target = decode_target
        self.prefix = prefix
        # --expert-parallel-size: the ids this GPU computes, and the sum over the GPUs' partial outputs
        self.expert_range: tuple[int, int] | None = None
        self.peer_sum: PeerSum | None = None
        self.out_dtype: torch.dtype | None = None
        self.quant_method = quant_method_for(quant_config, self, prefix)
        if allocate_experts:
            self.quant_method.create_weights(self)

    def finalize(self) -> None:
        self.quant_method.finalize(self)

    def _own_routes(self, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The routing with every expert another GPU owns made inactive: id -1, weight 0."""
        if self.expert_range is None:
            return topk_weights, topk_ids
        lo, hi = self.expert_range
        own = (topk_ids >= lo) & (topk_ids < hi)
        return torch.where(own, topk_weights, 0), torch.where(own, topk_ids, -1)

    def _maybe_all_reduce(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.peer_sum is not None:
            return self.peer_sum.sum(hidden_states.float()).to(self.out_dtype)
        if self.tp_size > 1:
            return self._comm.all_reduce(hidden_states)
        return hidden_states

    def _resident_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        topk_weights, topk_ids = self._own_routes(topk_weights, topk_ids)
        has_el = self.__dict__.get("_expert_lora") is not None
        if has_el:
            self._cur_expert_ids = topk_ids
        if self.expert_range is not None:
            topk_ids = (topk_ids - self.expert_range[0]).clamp_min(-1)  # the banks hold the owned rows only
        try:
            return self.quant_method.apply(
                hidden_states, topk_weights, topk_ids, self.quant_method.resident_view(self),
                layer=self, is_prefill=get_global_ctx().batch.is_prefill,
            )
        finally:
            if has_el:
                self._cur_expert_ids = None

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        Same name and shape as ``OffloadMoELayer.routed_forward`` so a model with
        its own router calls ``experts.routed_forward(...)`` without knowing whether
        the experts are resident or offloaded. The shared contract is the offload
        one: ``topk_ids`` must be safe to mutate in place (the offload decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.
        The resident path does not mutate it today, but callers must not rely on
        that.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        """
        out = self._resident_gemm(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self._maybe_all_reduce(self._resident_gemm(hidden_states, topk_weights, topk_ids))


class OffloadMoELayer(MoELayer):
    def __init__(
        self,
        layer_id: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        strategy: str = "offload",
        decode_target: str = "gpu",
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            renormalize=renormalize,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            allocate_experts=False,
            alpha=alpha,
            beta=beta,
            limit=limit,
            interleaved=interleaved,
            has_bias=has_bias,
            layer_id=layer_id,
            strategy=strategy,
            decode_target=decode_target,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.offload_cache: OffloadMoeCache | None = None

    @property
    def skips_inactive_slots(self) -> bool:
        return self.quant_method.kernel.supports_inactive_slots

    @property
    def prefill_skips_inactive_slots(self) -> bool:
        return self.quant_method.kernel.prefill_skips_inactive(self.quant_method.cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        ctx = get_global_ctx()
        if ctx.batch.is_prefill:
            final_hidden_states = self.prefill_forward(hidden_states, router_logits)
        else:
            final_hidden_states = self.decode_forward(hidden_states, router_logits)
        return self._maybe_all_reduce(final_hidden_states)

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        The entry point for models whose router does not fit ``fused_topk`` (sigmoid
        scores, selection bias, group-limited top-k, ...); identical to ``forward``
        past the router. ``topk_ids`` must be safe to mutate in place (decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        """
        ctx = get_global_ctx()
        if ctx.batch.is_prefill:
            out = self._prefill_routed(hidden_states, topk_weights, topk_ids)
        else:
            out = self._decode_routed(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out)

    def decode_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        slot_row = None
        bias = 0.0
        prune_w = 0.0
        if (
            (_MOE_CACHE_BIAS > 0.0 or _MOE_MISS_PRUNE_W > 0.0)
            and self.offload_cache is not None
            and self.offload_cache.decode_target in ("gpu", "hybrid")
            and not self.offload_cache.is_cpu_layer(self.layer_id)
            and (
                _MOE_CACHE_BIAS_PROTECT_ENDS <= 0
                or _MOE_CACHE_BIAS_PROTECT_ENDS <= self.layer_id < self.offload_cache.num_layers - _MOE_CACHE_BIAS_PROTECT_ENDS
            )
        ):
            slot_row = self.offload_cache.slot_for_id[self.layer_id]
            bias = _MOE_CACHE_BIAS
            prune_w = _MOE_MISS_PRUNE_W
        if slot_row is not None:
            topk_weights, topk_ids = fused_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=self.top_k,
                renormalize=self.renormalize,
                slot_row=slot_row,
                cache_bias=bias,
                miss_prune_w=prune_w,
                miss_prune_min_k=_MOE_MISS_PRUNE_MIN_K,
            )
        else:
            topk_weights, topk_ids = fused_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=self.top_k,
                renormalize=self.renormalize,
            )
        return self._decode_routed(hidden_states, topk_weights, topk_ids)

    def prefill_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self._prefill_routed(hidden_states, topk_weights, topk_ids)

    # ------------------------------------------------------------------
    # Data movement -- one decision tree for every quant format (the banks
    # registry makes the cache machinery bank-count agnostic). Decode loads
    # on demand; prefill streams whole layers, double-buffered when overlap
    # is enabled. The kernels only ever see bank views plus row indices;
    # which kernel runs is decided afterwards, in ``_expert_gemm``.
    # ------------------------------------------------------------------

    def _decode_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """On-demand load: ``ensure_experts`` rewrites ``topk_ids`` into cache slot
        ids in place (loading missing experts), then the GEMM reads the full slot
        cache. All device-side with fixed shapes, so the decode call is CUDA-graph
        capturable.

        For ``decode_target == "cpu"`` the experts are instead computed on the CPU
        (high RAM bandwidth) straight from the host banks: ship hidden/routing to
        pinned host memory, run the GEMV on the worker pool via host nodes, ship the
        result back. The GPU slot cache is untouched (topk_ids keep their raw expert
        ids), so no ``ensure_experts``/``copy_missing`` here."""
        cache = self.offload_cache
        assert cache is not None
        topk_weights, topk_ids = self._own_routes(topk_weights, topk_ids)
        has_el = self.__dict__.get("_expert_lora") is not None
        dead = None
        if cache.live_rows is not None and (batch := get_global_ctx().batch).phase == "verify":
            # rows behind an unlikely draft: weight 0, and the experts of the request's first row, which it needs anyway
            dead = ~cache.live_rows[: topk_ids.shape[0], None]
            first = topk_ids.view(-1, batch.rows_per_req, self.top_k)[:, :1].expand(-1, batch.rows_per_req, -1)
            topk_ids = torch.where(dead, first.reshape(topk_ids.shape), topk_ids)
            topk_weights = topk_weights.masked_fill(dead, 0.0)
        if cache.is_cpu_layer(self.layer_id):
            if has_el:
                raise NotImplementedError(
                    f"Layer {self.layer_id} has routed-expert LoRA, which requires GPU offload decode (--moe-strategy offload)"
                )
            executor = cache.cpu_executor
            assert executor is not None, "CPU MoE executor was not initialized"
            if dead is not None:
                topk_ids = topk_ids.masked_fill(dead, -1)  # which the CPU skips
            return executor.decode(self.layer_id, hidden_states, topk_weights, topk_ids)
        if cache.decode_target == "hybrid" and not has_el:
            return self._decode_hybrid(cache, hidden_states, topk_weights, topk_ids, dead)
        orig_ids = topk_ids.clone() if has_el else None
        if _MOE_MISS_PRUNE_W > 0.0:
            # flashlib.lru_ensure requires non-negative expert ids; map pruned routes (-1, weight=0)
            # onto an already-active route from the same row so no extra misses/copies are triggered.
            fallback = topk_ids[:, :1].clamp_min(0)
            topk_ids.copy_(torch.where(topk_ids >= 0, topk_ids, fallback))
        self._ensure_routed(cache, topk_weights, topk_ids)
        cache.copy_missing()
        if has_el:
            self._cur_expert_ids = orig_ids
        try:
            return self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=cache.pool_bank_views(self.layer_id),
                n=None,
                alphas=cache.alphas_for_slots(self.layer_id),
                is_prefill=False,
            )
        finally:
            if has_el:
                self._cur_expert_ids = None

    def _ensure_routed(self, cache: OffloadMoeCache, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> None:
        """Every active route's expert into the slot cache, its id rewritten to the slot."""
        if self.expert_range is None:
            cache.ensure_experts(self.layer_id, topk_ids)
        else:
            cache.ensure_active_experts(self.layer_id, topk_ids, topk_weights)

    def _decode_hybrid(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        dead: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hybrid decode: GPU computes cache hits + <=K freshly-fetched experts, the CPU
        computes the overflow misses, overlapped, then the partials merge.

        The CPU pool is kicked off (``decode_submit``) before the GPU PCIe fetch + GEMM so
        the CPU overflow GEMV runs concurrently with the GPU work. Capture-safe: the
        routing split runs inside the hybrid ensure kernel and the CPU submit/sync are host nodes.
        Each route is computed exactly once -- CPU-assigned routes reach the GPU as slot -1 with
        weight 0 (a kernel with ``supports_inactive_slots`` skips them without a read; any other reads
        slot 0, whose storage is a payload or the bank's zero fill) and the CPU ids are -1 for
        GPU-assigned routes (the C++ kernel skips id<0).
        """
        executor = cache.cpu_executor
        assert executor is not None, "CPU MoE executor was not initialized"
        # the kernel reads every route's slot: give the inactive ones slot 0, which holds a
        # complete payload or the bank's zero fill (never uninitialized storage), times weight 0
        # with several quants this holds only because the cache zeroes its staging area after prefill
        clamp = not self.skips_inactive_slots
        gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(self.layer_id, topk_ids, topk_weights, clamp=clamp)
        if dead is not None:
            cpu_ids = cpu_ids.masked_fill(dead, -1)
        pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, cpu_ids)

        # Measurement knob: FREETOKEN_HYBRID_OVERLAP=0 syncs the CPU pool *before* the
        # PCIe fetch + GPU GEMM, serializing the two so an A/B isolates the overlap win.
        cpu_routed_early = (
            executor.decode_sync(pending) if not _HYBRID_OVERLAP else None
        )

        try:
            cache.copy_missing()
            gpu_routed = self._expert_gemm(
                cache,
                hidden_states,
                gpu_w,
                gpu_slots,
                views=cache.pool_bank_views(self.layer_id),
                n=None,
                alphas=cache.alphas_for_slots(self.layer_id),
                is_prefill=False,
            )
        except BaseException:
            if _HYBRID_OVERLAP:
                executor.decode_sync(pending)  # or its late end would release the next step's wait
            raise
        if not _HYBRID_OVERLAP:
            return gpu_routed + cpu_routed_early
        return executor.decode_sync(pending, add_to=gpu_routed)

    def _prefill_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill movement: stream whole layers -- double-buffered behind the
        previous layer's GEMMs when ``prefill_overlap`` is on, else a synchronous
        ``materialize_layer``. In both, position == expert id, so the routing ids
        pass through unmapped."""
        cache = self.offload_cache
        assert cache is not None
        topk_weights, topk_ids = self._own_routes(topk_weights, topk_ids)
        has_el = self.__dict__.get("_expert_lora") is not None
        tokens = hidden_states.shape[0]
        # the same answer for every layer of a prompt, see can_share_prefill
        shared = (
            cache.decode_target == "hybrid" and cache.prefill_cpu_cost is not None and tokens <= cache.cpu_executor.max_tokens
        )
        assert not (shared and has_el), "the CPU's share of a prompt has no expert LoRA"
        if (
            0 < tokens <= (_SHARED_PREFILL_MAX_TOKENS if shared else _SPARSE_PREFILL_MAX_TOKENS)
            and topk_ids.is_cuda
            and cache.device.type == "cuda"
            and cache.decode_target in ("gpu", "hybrid")
            and not cache._unpinned_layers
            and not cache.slots_lent  # the kernels would hand out slots without memory; streaming leaves those alone
            and min(cache.pool_sizes) >= self.num_experts
            and (self.expert_range is None or topk_ids.numel() <= cache.evict_slots.numel())  # the kernel's limit
        ):
            orig_ids = topk_ids.clone() if has_el else None
            pending, executor = None, cache.cpu_executor
            cache.begin_sparse_prefill(self.layer_id, tokens)
            if self.expert_range is not None:
                cache.ensure_active_experts(self.layer_id, topk_ids, topk_weights)
            elif not shared:
                cache.ensure_experts_prefill(self.layer_id, topk_ids)
            else:
                routes = cache.ensure_experts_prefill(self.layer_id, topk_ids, topk_weights, clamp=not self.prefill_skips_inactive_slots)
                pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, routes.cpu_ids)
                topk_weights = routes.gpu_w
            # ensure_experts_prefill rewrote topk_ids to slot ids of this layer's pool, so the
            # prefill kernels' id range is the pool's slot count, not num_experts
            views = cache.pool_bank_views(self.layer_id)
            try:
                cache.copy_missing()
                if has_el:
                    self._cur_expert_ids = orig_ids
                out = self._expert_gemm(
                    cache,
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    views=views,
                    n=views[0].shape[0],
                    alphas=cache.alphas_for_slots(self.layer_id),
                    is_prefill=True,
                    partial=pending is not None,
                )
                cache.end_sparse_prefill(self.layer_id)
            except BaseException:
                if pending is not None:
                    executor.decode_sync(pending)  # or its late end would release the next step's wait
                raise
            finally:
                if has_el:
                    self._cur_expert_ids = None
            return out if pending is None else executor.decode_sync(pending, add_to=out)
        step = cache.prefill_step(self.layer_id)
        if cache.prefill_overlap:
            views = self._wait_prefill_overlap(cache, step)
            if has_el:
                self._cur_expert_ids = topk_ids
            try:
                out = self._expert_gemm(
                    cache,
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    views=views,
                    n=self.num_experts,
                    alphas=cache.alphas_for_layer(self.layer_id),
                    is_prefill=True,
                )
            finally:
                if has_el:
                    self._cur_expert_ids = None
            cache.release_prefill_layer(self.layer_id, step)
            return out
        if self.layer_id in cache._unpinned_layers and _UNPINNED_SPARSE_PREFILL:
            # an unpinned (locked / mapped) layer's prefill is a synchronous pageable copy: move only the routed experts
            cache.set_prefill_rows(topk_ids)
        cache.materialize_layer(self.layer_id)
        cache.copy_missing()
        if has_el:
            self._cur_expert_ids = topk_ids
        try:
            out = self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=cache.stage_views(self.layer_id, 0),
                n=self.num_experts,
                alphas=cache.alphas_for_layer(self.layer_id),
                is_prefill=True,
            )
        finally:
            if has_el:
                self._cur_expert_ids = None
        cache.release_prefill_layer(self.layer_id, step)
        return out

    def _wait_prefill_overlap(self, cache: OffloadMoeCache, step: int) -> tuple[torch.Tensor, ...]:
        """Double-buffer choreography for this layer's overlap prefill: kick off the
        next layer's full-layer H2D copy, then return this layer's bank views (in
        bank registration order; buffer position == expert id, so routing ids pass
        through unmapped). The caller runs ``release_prefill_layer`` after its GEMMs.
        """
        cache.prefetch_prefill_layer(self.layer_id, step)
        cache.prefetch_prefill_layer(cache.next_prefill_layer(step), step + 1)
        return cache.wait_prefill_layer(self.layer_id, step)

    # ------------------------------------------------------------------
    # Kernel dispatch: ``views`` are the bank tensors the movement step produced (in bank registration order) and ``topk_ids`` already index their rows.
    # ------------------------------------------------------------------

    def _expert_gemm(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        views: tuple[torch.Tensor, ...],
        n: int | None,
        alphas: tuple[torch.Tensor, torch.Tensor] | None,
        is_prefill: bool,
        partial: bool = False,
    ) -> torch.Tensor:
        from freetoken.moe.legacy_format import canonical_role  # legacy_format imports this package

        view = ExpertView(
            {canonical_role(name): t for name, t in zip(cache.bank_schema, views)},
            slots=None if n is not None else topk_ids, n=n, alphas=alphas, partial=partial,
        )
        return self.quant_method.apply(
            hidden_states, topk_weights, topk_ids, view, layer=self, is_prefill=is_prefill
        )


def iter_moe_layers(model) -> Iterator[MoELayer]:
    if isinstance(model, MoELayer):
        yield model
    if not isinstance(model, BaseOP):
        return
    for value in model.__dict__.values():
        if isinstance(value, BaseOP):
            yield from iter_moe_layers(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from iter_moe_layers(item)


def make_moe_layer(
    config: "ModelConfig",
    *,
    layer_id: int | None = None,
    activation: str = "silu",
    renormalize: bool | None = None,
    apply_router_weight_on_input: bool = False,
    num_experts: int | None = None,
    top_k: int | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    resident_cls: type[MoELayer] | None = None,
    offload_cls: "type[OffloadMoELayer] | None" = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    limit: float | None = None,
    interleaved: bool = False,
    has_bias: bool = False,
    quant_config: QuantConfig | None = None,
    prefix: str = "",
) -> MoELayer:
    """Build the experts layer for ``config.moe_strategy`` -- the one construction
    seam between a model and the MoE strategy.

    Picks ``OffloadMoELayer`` for the offload family (offload/cpu/hybrid) and
    ``MoELayer`` otherwise. Geometry defaults come from ``config``; pass overrides
    for models whose fields deviate. ``resident_cls``/``offload_cls`` keep model-specific
    subclasses constructible through the same seam.
    """
    offload = is_offload_moe_strategy(config.moe_strategy)
    layer_cls = (offload_cls or OffloadMoELayer) if offload else (resident_cls or MoELayer)
    kwargs = dict(
        num_experts=num_experts if num_experts is not None else config.num_experts,
        top_k=top_k if top_k is not None else config.num_experts_per_tok,
        hidden_size=hidden_size if hidden_size is not None else config.hidden_size,
        intermediate_size=(
            intermediate_size if intermediate_size is not None else config.moe_intermediate_size
        ),
        renormalize=renormalize if renormalize is not None else config.norm_topk_prob,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        alpha=alpha,
        beta=beta,
        limit=limit,
        interleaved=interleaved,
        has_bias=has_bias,
        quant_config=quant_config,
        prefix=prefix,
        layer_id=layer_id,
    )
    if offload:
        assert layer_id is not None, "offload MoE backends need the layer_id"
        kwargs["strategy"] = config.moe_strategy
        kwargs["decode_target"] = config.decode_target
    return layer_cls(**kwargs)
