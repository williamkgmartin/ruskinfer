# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
from __future__ import annotations

import os
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from flashlib.kernels.slot_cache import lru_ensure
from freetoken.kernel.prefill_assign import MAX_EXPERTS, prefill_assign_jit
from freetoken.moe.prefill_prefetch import RESERVED
from freetoken.utils.torch_utils import is_cuda_oom


def _retry_triton_oom(fn, *args, **kwargs):
    """Run a Triton kernel launch; on a CUDA driver/Triton OOM outside graph capture,
    release PyTorch's caching-allocator reserve once and retry.

    Triton's kernel loader/launcher allocates through the CUDA driver directly, bypassing
    PyTorch's caching allocator. After a large prefill chunk, PyTorch may still hold
    hundreds of MiB in reserved-but-free blocks while the driver sees near-zero free VRAM,
    causing a spurious ``Triton Error [CUDA]: out of memory`` on a newly-specialized launch.
    """
    try:
        return fn(*args, **kwargs)
    except RuntimeError as exc:
        if not is_cuda_oom(exc) or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            raise
        torch.cuda.empty_cache()
        return fn(*args, **kwargs)

# Hybrid backend: which of a step's missing experts to fetch (when capped below the miss
# count). "recency" (default) fetches the experts most-recently active before this step
# (LRU on the expert -> prioritizes recurring misses, lowering the steady miss rate);
# "lowest_id" fetches the smallest expert ids (the original, routing-blind heuristic).
_HYBRID_FETCH_BY_RECENCY = (
    os.getenv("FREETOKEN_HYBRID_FETCH", "recency").strip().lower() != "lowest_id"
)
# How fetch_fraction * misses becomes a fetch count: "min-wait" (default) picks the integer
# that makes the PCIe fetch and the CPU compute finish closest together, "stochastic" rounds
# up with probability equal to the fractional part, "prefer-fetch" always rounds up.
_HYBRID_FETCH_ROUNDING = {"min-wait": 0, "stochastic": 1, "prefer-fetch": 2}
_hybrid_fetch_round = (os.getenv("FREETOKEN_HYBRID_FETCH_ROUND") or "min-wait").strip().lower()
if _hybrid_fetch_round not in _HYBRID_FETCH_ROUNDING:
    raise ValueError(f"FREETOKEN_HYBRID_FETCH_ROUND={_hybrid_fetch_round!r}: expected one of {sorted(_HYBRID_FETCH_ROUNDING)}")
_HYBRID_FETCH_ROUND = _HYBRID_FETCH_ROUNDING[_hybrid_fetch_round]
_HYBRID_FETCH_SEED = 0
# Phase 2 of the hybrid ensure kernel scans a pool wider than this in tiles of this width.
_HYBRID_EVICT_CHUNK = 8192


def ensure_experts(cache, layer_id: int, expert_ids: torch.Tensor) -> None:
    """Make this layer's routed experts resident; rewrite ``expert_ids`` to slot ids.

    Delegates to flashlib's slot cache. ``id_base`` maps this layer's expert ids into the
    flat ``layer * num_experts + expert`` space the cache indexes by, and maps
    ``src_indices`` back, so ``copy_missing`` still resolves against this layer's own host
    tensor. ``out_indices`` aliases the input, preserving the in-place rewrite every
    downstream GEMM depends on.
    """
    id_of_slot, usage = cache.pool_state(layer_id)
    _retry_triton_oom(
        lru_ensure,
        expert_ids,
        cache.slot_for_id.view(-1),
        id_of_slot,
        usage,
        cache.step,
        expert_ids,
        cache.src_indices,
        cache.evict_slots,
        cache.num_indices,
        stats=cache.lru_stats[layer_id] if cache.collect_stats else None,
        id_base=layer_id * cache.num_experts,
    )


class HybridRoutes(NamedTuple):
    """One layer's routes split between the GPU and the CPU, each [bs, top_k]."""

    gpu_slots: torch.Tensor  # cache slot of each route; a CPU route is -1, or 0 with clamp
    gpu_w: torch.Tensor  # router weights, 0 for a CPU route
    cpu_ids: torch.Tensor  # expert ids, -1 for a GPU route


# The GPU's expert GEMM per prompt token, in units of one expert's fetch: the CPU computes during it too
_PREFILL_GPU_TOKEN_COST = float(os.getenv("FREETOKEN_PREFILL_GPU_TOKEN_COST", "0.03"))


def ensure_experts_prefill(
    cache, layer_id: int, expert_ids: torch.Tensor, weights: torch.Tensor | None = None, clamp: bool = False
) -> HybridRoutes | None:
    """The experts a short prompt routes to: which are cached, which the GPU fetches and where, which the CPU computes.

    ``lru_ensure`` keeps the whole query in registers and is specialized on its size, so a prompt's
    routes (tokens * top_k) cost a compile of up to minutes per power of two. Here the query is
    reduced to a count per expert first: one launch, compiled once, whose cost hardly grows with the prompt.
    The pool must hold at least ``num_experts`` slots. ``lru_stats`` is left alone: it reports decode.

    A prompt visits every layer once and routes to more experts than the cache holds, so evicting the
    least recently used ones would throw out the experts of the layers still to come. After empty slots, those
    this prefill filled for its earlier layers go first, and a hit does not become more recent than them.

    With ``weights`` (hybrid) the CPU computes a share of the missing experts instead of the GPU fetching
    them, and the routes come back split as from :func:`ensure_experts_hybrid`. Fetching an expert costs the
    same for one token as for all, so the CPU takes those with the fewest tokens, up to the count at which
    both sides finish together (``cache.prefill_cpu_cost``).

    Experts that ``cache.prefill_prefetch`` fetched for this layer count as cached; the table never lists them."""
    num_slots = cache.pool_slots(layer_id)
    assert num_slots >= cache.num_experts, "a prefill may route to every expert of the layer"
    prefetch = cache.prefill_prefetch
    early = prefetch.arrive(layer_id) if prefetch is not None else None
    popularity = prefetch.popularity[layer_id] if prefetch is not None else None
    position = cache.next_sparse_prefill_position(layer_id)
    costs = (0, 0, 0)
    if weights is not None:
        expert_cost, token_cost = cache.prefill_cpu_cost[layer_id]
        costs = tuple(round(c * 1024) for c in (expert_cost, token_cost, _PREFILL_GPU_TOKEN_COST * expert_ids.shape[0]))
    assign = _assign_prefill_kernel if expert_ids.is_cuda and cache.num_experts <= MAX_EXPERTS else _assign_prefill_ops
    return assign(cache, layer_id, expert_ids, weights, clamp, position, costs, popularity, early)


def _assign_prefill_kernel(cache, layer_id, expert_ids, weights, clamp, position, costs, popularity, early) -> HybridRoutes | None:
    assert expert_ids.dtype == torch.int32 and expert_ids.is_contiguous(), (expert_ids.dtype, expert_ids.stride())
    id_of_slot, usage = cache.pool_state(layer_id)
    routes = None
    if weights is not None:
        weights = weights.float().contiguous()
        routes = HybridRoutes(expert_ids, torch.empty_like(weights), torch.empty_like(expert_ids))
    experts, slots = early if early is not None else (None, None)
    prefill_assign_jit(cache.num_experts, (
        expert_ids, weights, routes and routes.gpu_w, routes and routes.cpu_ids,
        cache.slot_for_id[layer_id], cache.slot_for_id, id_of_slot, usage, cache.step,
        cache.evict_slots, cache.src_indices, cache.num_indices, popularity, experts, slots,
        expert_ids.numel(), expert_ids.shape[0], layer_id, cache.num_experts, usage.numel(), position,
        0 if experts is None else experts.numel(), *costs, RESERVED, int(clamp),
    ), cache.num_indices)
    return routes


def _assign_prefill_ops(cache, layer_id, expert_ids, weights, clamp, position, costs, popularity, early) -> HybridRoutes | None:
    """The rules of ``kernel/csrc/jit/prefill_assign.cuh`` as tensor ops: the reference for its test, and the CPU's version."""
    id_of_slot, usage = cache.pool_state(layer_id)
    slot_row = cache.slot_for_id[layer_id]
    num_experts, num_slots = cache.num_experts, id_of_slot.numel()
    ids = expert_ids.reshape(-1).long()
    order = torch.arange(num_slots, device=ids.device)

    tokens = torch.zeros(num_experts, dtype=torch.int32, device=ids.device).index_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
    if popularity is not None:
        popularity.mul_(0.9).add_(tokens.float() / expert_ids.shape[0])
    hit = (tokens > 0) & (slot_row >= 0)
    missing = (tokens > 0) & (slot_row < 0)
    if early is not None:
        missing[early[0].long()] = False
    if weights is not None:
        on_cpu = _prefill_cpu_share(tokens, missing, *costs)
        missing = missing & ~on_cpu
    num_missing = missing.sum()
    step = cache.step.add_(1)
    first_step = step - position  # of this prefill's first layer
    # amax with 0 leaves a slot alone, so the experts that are no hit can all point at slot 0
    hit_slots = slot_row.clamp_min(0).long()
    usage.scatter_reduce_(0, hit_slots, torch.where(hit, first_step - 1, 0), "amax")

    # empty slots, those filled earlier in this prefill, then the least recently used, ties to the lowest; never this layer's hits
    age = torch.where(usage == 0, -2, torch.where((usage >= first_step) & (usage < RESERVED), -1, usage)) * num_slots + order
    age.scatter_reduce_(0, hit_slots, torch.where(hit, torch.iinfo(age.dtype).max, torch.iinfo(age.dtype).min), "amax")
    victims = torch.topk(age, num_experts, largest=False).indices
    taken = order[:num_experts] < num_missing
    victims = torch.sort(torch.where(taken, victims, victims + num_slots)).values % num_slots  # the taken ones in slot order
    rows = torch.sort(missing, descending=True, stable=True).indices  # the missing experts in id order, then the rest
    old = id_of_slot[victims]
    # amin with the largest int32 leaves an entry alone: the slots that evict nothing all point at id 0, which may be
    # cached in a larger pool, so this pool's size would not do
    keep = torch.iinfo(torch.int32).max
    cache.slot_for_id.view(-1).scatter_reduce_(
        0, old.clamp_min(0).long(), torch.where(taken & (old >= 0), -1, keep).to(torch.int32), "amin"
    )
    id_of_slot[victims] = torch.where(taken, layer_id * num_experts + rows, old).to(torch.int32)
    usage[victims] = torch.where(taken, step, usage[victims])
    slot_row.copy_(torch.where(missing, victims[(missing.cumsum(0) - 1).clamp_min(0)], slot_row))

    cache.evict_slots[:num_experts] = victims.to(torch.int32)
    cache.src_indices[:num_experts] = rows.to(torch.int32)
    cache.num_indices.copy_(num_missing)
    slot = slot_row.clone()
    if early is not None:
        slot[early[0].long()] = early[1]
    routes = None
    if weights is not None:
        cpu_route = on_cpu[ids].view_as(expert_ids)
        routes = HybridRoutes(expert_ids, torch.where(cpu_route, 0, weights.float()), torch.where(cpu_route, expert_ids, -1))
        slot[on_cpu] = -1
    expert_ids.copy_(slot[ids].view_as(expert_ids))
    if clamp:
        expert_ids.clamp_min_(0)
    return routes


def _prefill_cpu_share(tokens: torch.Tensor, missing: torch.Tensor, expert_cost: int, token_cost: int, gpu_cost: int) -> torch.Tensor:
    """The missing experts the CPU computes, as a mask: ``expert_cost`` + ``token_cost`` per token after the first, in 1/1024
    of one expert's fetch, against 1024 for each expert left to fetch and ``gpu_cost`` for the GPU's own share of the layer."""
    num_experts = tokens.numel()
    order = torch.sort(torch.where(missing, tokens, torch.iinfo(tokens.dtype).max), stable=True).indices
    num_missing = missing.sum()
    rank = torch.arange(num_experts, device=tokens.device)
    listed = rank < num_missing
    cost = torch.where(listed, expert_cost + token_cost * (tokens[order].long() - 1), 0).cumsum(0)
    rest = (num_missing - rank - 1) * 1024 + gpu_cost
    slower = torch.where(listed, torch.maximum(cost, rest), torch.iinfo(torch.int64).max)
    least = slower.min()
    best = torch.where(slower == least, rank, num_experts).min()
    take = listed & (rank <= best) & (least < num_missing * 1024 + gpu_cost)
    return torch.zeros_like(missing).index_put_((order,), take)


def ensure_experts_hybrid(
    cache,
    layer_id: int,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    max_fetch: int,
    fetch_fraction: float = 0.0,
    clamp: bool = False,
    fetch_cap: int | None = None,
) -> HybridRoutes:
    """Capped-fetch variant of ``ensure_experts`` (hybrid backend).

    Identical LRU bookkeeping, but only the first ``max_fetch`` of this step's missing
    experts are given a slot and scheduled for copy; the overflow misses stay
    non-resident and their ``expert_ids`` positions are rewritten to ``-1`` (compute on
    the CPU). ``fetch_fraction`` > 0 replaces the fixed cap with the bandwidth-matched
    split (fraction = pcie_bw / cpu_bw): fetch ~fraction of the step's misses, rounded as
    ``FREETOKEN_HYBRID_FETCH_ROUND`` says (default: the integer that makes the PCIe fetch and the CPU overflow compute finish closest together).
    ``num_indices`` = capped fetch count (copy_missing); ``num_missing_full`` =
    pre-cap miss count (stats).

    The same launch splits the routes: ``expert_ids`` becomes the GPU slots in place, and
    ``clamp`` gives CPU routes slot 0 instead of -1 for GEMM kernels that read every slot.
    ``fetch_cap`` bounds the fetch count after ``max_fetch`` / ``fetch_fraction`` (a fixed-size staging buffer)."""
    assert expert_ids.is_cuda, "the hybrid ensure kernel runs on the GPU"
    # Q16 fixed point: the kernel caps in integers.
    frac_q16 = min(1 << 16, max(0, round(fetch_fraction * (1 << 16))))
    weights = weights.contiguous()
    routes = HybridRoutes(expert_ids, torch.empty_like(weights), torch.empty_like(expert_ids))
    cap = cache.num_experts if fetch_cap is None else fetch_cap
    _retry_triton_oom(
        _ensure_experts_hybrid_gpu, cache, layer_id, expert_ids, weights, routes, clamp, max_fetch, frac_q16, cap
    )
    return routes


def prefill_hit_compact(cache, layer_id: int) -> None:
    """Compact this layer's cache-resident experts into gather indices, device-side.

    hit = slot_for_id[layer_id][e] >= the pool's staging threshold (the double buffer owns the
    slots below, so those bytes are volatile within a prefill chunk and classify
    as miss). Writes fixed-shape ``_prefill_hit_dst``/``_prefill_hit_src`` (buffer
    row / pool-local slot) and the count into ``_prefill_hit_num``; one launch on the
    current stream, no host sync. Safe against the concurrent buffer invalidation
    on the copy stream: that only rewrites entries already below the threshold."""
    num_experts = cache.num_experts
    _retry_triton_oom(
        _prefill_hit_compact_kernel[(1,)],
        cache.slot_for_id[layer_id],
        cache._prefill_hit_dst,
        cache._prefill_hit_src,
        cache._prefill_hit_num,
        cache._pool_stable_from[cache.pool_of_layer[layer_id]],
        num_experts,
        BLOCK=triton.next_power_of_2(num_experts),
    )


def materialize_layer(cache, layer_id: int) -> None:
    if cache.expert_range is not None and layer_id not in cache._unpinned_layers:
        # only this GPU's experts are loaded: stage them, register nothing, and zero the row the matrix kernels' tiles run into
        lo, hi = cache.expert_range
        cache._invalidate_prefill_buffer(0, layer_id)
        rows = torch.arange(lo, hi, dtype=torch.int32, device=cache.device)
        cache.evict_slots[: hi - lo].copy_(rows)
        cache.src_indices[: hi - lo].copy_(rows)
        cache.num_indices.fill_(hi - lo)
        for view in cache.stage_views(layer_id, 0):
            view[hi : hi + 1].zero_()
        return
    if len(cache.pool_sizes) == 1:
        _materialize_layer_gpu(cache, layer_id)
        return
    # staging buffer 0 may overlap several pools, so it only holds the layer for this forward and registers nothing
    E = cache.num_experts
    cache._invalidate_prefill_buffer(0, layer_id)
    rows = torch.arange(E, dtype=torch.int32, device=cache.device)
    cache.evict_slots[:E].copy_(rows)
    cache.src_indices[:E].copy_(rows)
    cache.num_indices.fill_(E)


def reset_cache(cache) -> None:
    _reset_cache_gpu(cache)






def _ensure_experts_hybrid_gpu(
    cache,
    layer_id: int,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    routes: HybridRoutes,
    clamp: bool,
    max_fetch: int,
    frac_q16: int,
    fetch_cap: int,
) -> None:
    id_of_slot, usage = cache.pool_state(layer_id)
    num_slots = id_of_slot.numel()
    block_e = triton.next_power_of_2(cache.num_experts)
    block_a = triton.next_power_of_2(max(1, expert_ids.numel()))
    chunk = min(_HYBRID_EVICT_CHUNK, triton.next_power_of_2(num_slots))
    # with 4 warps a 4096+ chunk spills on sm80-sm89
    num_warps = 8 if chunk >= 4096 else 4
    _ensure_experts_hybrid_kernel[(1,)](
        expert_ids,
        cache.slot_for_id,
        id_of_slot,
        usage,
        cache.step,
        cache.active_mask,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        cache.num_missing_full,
        cache.expert_recency,
        weights,
        routes.cpu_ids,
        routes.gpu_w,
        *(cache.hybrid_stats if cache.collect_stats else (expert_ids,) * 2),
        layer_id,
        expert_ids.numel(),
        int(max_fetch),
        int(frac_q16),
        int(fetch_cap),
        cache.num_experts,
        num_slots,
        _HYBRID_FETCH_SEED,
        BLOCK_E=block_e,
        BLOCK_A=block_a,
        CHUNK=chunk,
        SMALL=num_slots <= chunk,
        BY_RECENCY=_HYBRID_FETCH_BY_RECENCY,
        ROUND=_HYBRID_FETCH_ROUND,
        CLAMP=clamp,
        STATS=cache.collect_stats,
        num_warps=num_warps,
    )


def _materialize_layer_gpu(cache, layer_id: int) -> None:
    block = triton.next_power_of_2(max(cache.num_experts, cache.cache_size))
    _materialize_layer_kernel[(1,)](
        cache.slot_for_id,
        cache.id_of_slot,
        cache.usage,
        cache.step,
        cache.evict_slots,
        cache.src_indices,
        cache.num_indices,
        layer_id,
        cache.num_experts,
        cache.cache_size,
        BLOCK=block,
    )


def _reset_cache_gpu(cache) -> None:
    block = 256
    total_ids = cache.num_layers * cache.num_experts
    grid = (triton.cdiv(max(total_ids, cache.cache_size), block),)
    _reset_cache_kernel[grid](
        cache.slot_for_id,
        cache.id_of_slot,
        cache.usage,
        cache.step,
        cache.active_mask,
        cache.num_indices,
        total_ids,
        cache.num_experts,
        cache.cache_size,
        BLOCK=block,
    )


@triton.jit
def _reset_cache_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    num_indices_ptr,
    total_ids: tl.constexpr,
    num_experts: tl.constexpr,
    cache_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(slot_for_id_ptr + off, -1, mask=off < total_ids)
    tl.store(id_of_slot_ptr + off, -1, mask=off < cache_size)
    tl.store(usage_ptr + off, 0, mask=off < cache_size)
    tl.store(active_mask_ptr + off, 0, mask=off < num_experts)
    if tl.program_id(0) == 0:
        tl.store(step_ptr, 0)
        tl.store(num_indices_ptr, 0)


@triton.jit
def _materialize_layer_kernel(
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    layer_id: tl.constexpr,
    num_experts: tl.constexpr,
    cache_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    expert_mask = off < num_experts
    slot_mask = off < cache_size
    slot = off

    base = layer_id * num_experts
    old_id = tl.load(id_of_slot_ptr + slot, mask=slot_mask, other=-1)
    # Flat ids make "belongs to this layer" a range check instead of a field compare.
    same_layer = slot_mask & (old_id >= base) & (old_id < base + num_experts)
    tl.store(id_of_slot_ptr + slot, -1, mask=same_layer)
    tl.store(usage_ptr + slot, 0, mask=same_layer)

    old_valid = expert_mask & (old_id >= 0) & (~same_layer)
    tl.store(slot_for_id_ptr + old_id, -1, mask=old_valid)

    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    tl.store(id_of_slot_ptr + slot, base + off, mask=expert_mask)
    tl.store(slot_for_id_ptr + base + off, slot, mask=expert_mask)
    tl.store(usage_ptr + slot, step, mask=expert_mask)
    tl.store(evict_slots_ptr + off, slot, mask=expert_mask)
    tl.store(src_indices_ptr + off, off, mask=expert_mask)  # layer-local row
    tl.store(num_indices_ptr, num_experts)




@triton.jit(do_not_specialize=["layer_id", "num_active", "max_fetch", "fetch_frac_q16", "fetch_cap", "cache_size", "id_of_slot_ptr", "usage_ptr"])
def _ensure_experts_hybrid_kernel(
    expert_ids_ptr,
    slot_for_id_ptr,
    id_of_slot_ptr,
    usage_ptr,
    step_ptr,
    active_mask_ptr,
    evict_slots_ptr,
    src_indices_ptr,
    num_indices_ptr,
    num_missing_full_ptr,
    expert_recency_ptr,
    weights_ptr,
    cpu_ids_ptr,
    gpu_w_ptr,
    stats_ptr,
    stats_layer_ptr,
    layer_id,
    num_active,
    max_fetch,
    fetch_frac_q16,
    fetch_cap,
    num_experts: tl.constexpr,
    cache_size,
    seed,
    BLOCK_E: tl.constexpr,
    BLOCK_A: tl.constexpr,
    CHUNK: tl.constexpr,
    SMALL: tl.constexpr,
    BY_RECENCY: tl.constexpr,
    ROUND: tl.constexpr,
    CLAMP: tl.constexpr,
    STATS: tl.constexpr,
):
    """Capped-fetch timestamp-LRU (hybrid backend).

    Same as ``_ensure_experts_lru_v2_kernel`` but only ``min(num_missing, max_fetch)``
    missing experts are evicted-into / scheduled for copy; the overflow misses stay
    non-resident, so Phase 3 rewrites their positions to -1 (the layer computes those on
    the CPU). ``fetch_frac_q16`` > 0 (Q16 fixed point) replaces the fixed cap with the
    bandwidth-matched split ``~frac * num_missing`` (see the Phase-1 comment), computed
    in-kernel because ``num_missing`` only exists device-side (CUDA graph). ``num_indices``
    = the capped fetch count (copy_missing), ``num_missing_full`` = the pre-cap miss count
    (stats).

    Which misses to fetch is the cap policy. ``BY_RECENCY`` (default) fetches the experts
    most-recently active before this step (LRU on the expert, via ``expert_recency``),
    breaking ties toward the lower expert id -- this prioritizes *recurring* misses for
    caching, lowering the steady miss rate. Otherwise the lowest expert ids are fetched
    (``missing_rank``), the original routing-blind heuristic.

    Victims are the least-used slots, ties to the lowest slot. Every usage is at most the
    step before this launch, so the hit slots stamped with ``step`` in Phase 1 are never
    picked. A pool of at most CHUNK slots stays in registers (SMALL); a larger one is scanned
    from memory in CHUNK tiles per victim."""
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    base = layer_id * num_experts

    # ---- Phase 1: active + missing over experts ----
    off_e = tl.arange(0, BLOCK_E)
    e_mask = off_e < num_experts
    off_a = tl.arange(0, BLOCK_A)
    a_mask = off_a < num_active
    e_vec = tl.load(expert_ids_ptr + off_a, mask=a_mask, other=-1)
    valid_a = a_mask & (e_vec >= 0)
    is_active = tl.histogram(tl.where(valid_a, e_vec, 0), BLOCK_E, mask=valid_a) > 0
    tl.store(active_mask_ptr + off_e, is_active.to(tl.int32), mask=e_mask)
    slot = tl.load(slot_for_id_ptr + base + off_e, mask=e_mask, other=-1)
    is_missing = is_active & (slot == -1) & e_mask
    num_missing = tl.sum(is_missing.to(tl.int32))
    # Cap the fetches; the overflow misses are computed on the CPU (left non-resident).
    if fetch_frac_q16 > 0:
        # Bandwidth-matched split (fetch_frac = pcie_bw / cpu_bw): fetch time scales with
        # F * (1 - frac), CPU time with (M - F) * frac; they balance at F = frac * M. Pick
        # the integer neighbor that minimizes the slower (max) side of the overlap.
        lo = (num_missing * fetch_frac_q16) >> 16
        if ROUND == 1:
            # step is unique per launch, so each (layer, step) draws its own number
            rem = (num_missing * fetch_frac_q16) & 0xFFFF
            u = tl.rand(seed, (step & 0x7FFFFFFF).to(tl.int32))
            max_fetch = lo + ((u * 65536.0) < rem.to(tl.float32)).to(tl.int32)
        elif ROUND == 2:
            max_fetch = (num_missing * fetch_frac_q16 + 0xFFFF) >> 16
        else:
            cost_lo = tl.maximum(lo * ((1 << 16) - fetch_frac_q16), (num_missing - lo) * fetch_frac_q16)
            cost_hi = tl.maximum(
                (lo + 1) * ((1 << 16) - fetch_frac_q16), (num_missing - lo - 1) * fetch_frac_q16
            )
            max_fetch = tl.where(cost_lo <= cost_hi, lo, lo + 1)
    is_hit = is_active & (slot >= 0)
    # a pool smaller than num_experts may hold fewer free slots than misses
    num_fetch = tl.minimum(tl.minimum(num_missing, tl.minimum(max_fetch, fetch_cap)), cache_size - tl.sum(is_hit.to(tl.int32)))
    tl.store(num_missing_full_ptr, num_missing.to(tl.int64))
    tl.store(num_indices_ptr, num_fetch.to(tl.int64))
    tl.store(usage_ptr + slot, step, mask=is_hit)

    # ---- Phase 2: evict victims by argmin(usage), only for the capped fetches ----
    if num_fetch > 0:
        # Fetch-selection priority: encode (recency desc, id asc) into one strictly-ordered
        # score so argmax has no ties (rec deltas are multiples of num_experts; the id term
        # spans only [0, num_experts), so it can only break exact-recency ties). Only the
        # fetch path reads it, so a nofetch step skips the 256-wide recency load.
        if BY_RECENCY:
            rec = tl.load(expert_recency_ptr + base + off_e, mask=e_mask, other=-1).to(tl.int64)
            score = tl.where(
                is_missing, rec * num_experts + (num_experts - 1 - off_e), -1152921504606846976
            ).to(tl.int64)
        else:
            missing_rank = tl.cumsum(is_missing.to(tl.int32)) - 1
        off_k = tl.arange(0, CHUNK)
        tl.debug_barrier()  # the scan below must see the hit stamps
        if SMALL:
            u_reg = tl.load(usage_ptr + off_k, mask=off_k < cache_size, other=9223372036854775807).to(tl.int64)
        for i in tl.range(num_fetch):
            if SMALL:
                victim = tl.argmin(u_reg, axis=0).to(tl.int32)
                u_reg = tl.where(off_k == victim, step, u_reg)
            else:
                best_u = tl.full((), 9223372036854775807, tl.int64)
                best_s = tl.full((), 0, tl.int32)
                for c0 in tl.range(0, cache_size, CHUNK):
                    offs = c0 + off_k
                    uu = tl.load(usage_ptr + offs, mask=offs < cache_size, other=9223372036854775807).to(tl.int64)
                    cmin = tl.min(uu, axis=0)
                    carg = (tl.argmin(uu, axis=0) + c0).to(tl.int32)
                    take = cmin < best_u
                    best_s = tl.where(take, carg, best_s)
                    best_u = tl.where(take, cmin, best_u)
                victim = best_s
            old_id = tl.load(id_of_slot_ptr + victim)
            if old_id >= 0:
                tl.store(slot_for_id_ptr + old_id, -1)
            if BY_RECENCY:
                e = tl.argmax(score, axis=0).to(tl.int32)
                score = tl.where(off_e == e, -1152921504606846976, score)
            else:
                e = tl.sum(tl.where((missing_rank == i) & is_missing, off_e, 0))
            tl.store(id_of_slot_ptr + victim, base + e)
            tl.store(slot_for_id_ptr + base + e, victim)
            tl.store(usage_ptr + victim, step)
            tl.store(evict_slots_ptr + i, victim)
            tl.store(src_indices_ptr + i, e)  # layer-local row
            tl.debug_barrier()  # the next scan must see this victim's stamp
    tl.debug_barrier()  # Phase 3 reads slot_for_id entries written above

    # ---- Phase 3: rewrite expert_ids -> slot id (hit/fetched) or -1 (overflow -> CPU) ----
    # e_vec is the pre-rewrite routing: Phase 2 only mutates slot state, and all routes
    # are read below before the in-place store. Pruned routes (e_vec < 0) stay inactive on both GPU and CPU.
    s_vec = tl.load(slot_for_id_ptr + base + tl.where(valid_a, e_vec, 0), mask=valid_a, other=-1)
    w_vec = tl.load(weights_ptr + off_a, mask=a_mask, other=0.0)
    on_gpu = valid_a & (s_vec >= 0)
    tl.store(cpu_ids_ptr + off_a, tl.where(on_gpu | (~valid_a), -1, e_vec), mask=a_mask)
    tl.store(gpu_w_ptr + off_a, tl.where(on_gpu, w_vec, 0.0), mask=a_mask)
    if CLAMP:
        s_vec = tl.maximum(s_vec, 0)
    tl.store(expert_ids_ptr + off_a, s_vec, mask=a_mask)

    # stats_ptr: (missing, fetched, active, calls); stats_layer_ptr: the same per layer, [num_layers, 4]
    if STATS:
        n_active = tl.sum((is_active & e_mask).to(tl.int64))
        tl.store(stats_ptr + 0, tl.load(stats_ptr + 0) + num_missing)
        tl.store(stats_ptr + 1, tl.load(stats_ptr + 1) + num_fetch)
        tl.store(stats_ptr + 2, tl.load(stats_ptr + 2) + n_active)
        tl.store(stats_ptr + 3, tl.load(stats_ptr + 3) + 1)
        row = stats_layer_ptr + layer_id * 4
        tl.store(row + 0, tl.load(row + 0) + num_missing)
        tl.store(row + 1, tl.load(row + 1) + num_fetch)
        tl.store(row + 2, tl.load(row + 2) + n_active)
        tl.store(row + 3, tl.load(row + 3) + 1)

    # Bump every active expert's recency to this step (LRU on the expert): an overflow miss
    # computed on the CPU now ranks high if it recurs, so it gets fetched next time.
    if BY_RECENCY:
        step_vec = tl.zeros((BLOCK_E,), dtype=tl.int64) + step
        tl.store(expert_recency_ptr + base + off_e, step_vec, mask=is_active & e_mask)


@triton.jit(do_not_specialize=["threshold"])
def _prefill_hit_compact_kernel(
    slot_ptr,     # [num_experts] int32: this layer's slot_for_id row
    dst_ptr,      # [num_experts] int32 out: buffer rows (expert ids), compacted
    src_ptr,      # [num_experts] int32 out: pool-local slots, compacted
    num_ptr,      # [1] int64 out: hit count
    threshold,    # first pool-local slot outside the staging buffers
    num_experts,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    lane = offs < num_experts
    slots = tl.load(slot_ptr + offs, mask=lane, other=-1)
    is_hit = lane & (slots >= threshold)
    pos = tl.cumsum(is_hit.to(tl.int32)) - 1
    tl.store(dst_ptr + pos, offs.to(tl.int32), mask=is_hit)
    tl.store(src_ptr + pos, slots, mask=is_hit)
    tl.store(num_ptr, tl.sum(is_hit.to(tl.int64)))
