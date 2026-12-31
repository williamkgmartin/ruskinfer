# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
"""Pure GPU-memory budget policy shared by startup auto-sizing and runtime rebuild.

No torch/GPU side effects: every function here is integer/byte arithmetic over already-
measured quantities, so it is unit-testable without a device.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from freetoken.utils import div_ceil



def layer_bank_bytes(sources: dict[str, "list[torch.Tensor]"]) -> list[list[int]]:
    """One expert's bytes in each bank of each layer, read off the loaded (TP-sharded) banks."""
    num_layers = len(next(iter(sources.values())))
    return [[t[l][0].numel() * t[l].element_size() for t in sources.values()] for l in range(num_layers)]


def layer_slot_bytes(sources: dict[str, "list[torch.Tensor]"]) -> list[int]:
    """Bytes one expert slot of each layer occupies on GPU: its row bytes summed over all banks.

    Each bank source is per-layer ``[num_experts, *row_shape]`` tensors and is
    already TP-sharded upstream, so the per-row byte count is the per-rank slot
    size.
    """
    # marlin/b12x gate_up/down alpha scales are fixed [L*E] residency (do not scale
    # with cache_size), so they are intentionally excluded from the per-slot growth term.
    # tensor[0].numel() is the per-row element count (one expert slot); see the matching
    # slot-byte idiom in kvcache/linear_state_pool.py and kvcache/dsv4/v4_pool.py.
    return [sum(rows) for rows in layer_bank_bytes(sources)]


def expert_bytes_per_slot(sources: dict[str, "list[torch.Tensor]"]) -> int:
    """Bytes one expert slot occupies on GPU, rounded up to the mean over layers when their bank layouts differ."""
    per_layer = layer_slot_bytes(sources)
    return -(-sum(per_layer) // len(per_layer))


def prefill_activation_reserve_bytes(
    config,
    baseline_free: int,
    memory_ratio: float,
) -> int:
    """Extra VRAM headroom (above the ``(1 - memory_ratio) * baseline_free`` remainder)
    needed when ``max_extend_tokens`` (``--max-prefill-length``) and/or CUDA-graph batch
    count exceed what the default ``(1 - memory_ratio)`` cushion covers.

    Returns 0 whenever the implicit ``(1 - memory_ratio)`` headroom already suffices (e.g.
    default 8 GB config with ``max_extend_tokens=2048, bs=1``, or 24+ GB GPUs) or when
    model dimensions are absent (minimal unit-test stubs).
    """
    max_extend = getattr(config, "max_extend_tokens", 0) or 0
    mc = getattr(config, "model_config", None)
    hidden = getattr(mc, "hidden_size", 0) or 0
    if max_extend <= 0 or hidden <= 0 or baseline_free <= 0:
        return 0
    dtype = getattr(config, "dtype", None)
    dtype_bytes = dtype.itemsize if dtype is not None else 2
    is_moe = bool(getattr(mc, "is_moe", False) or (getattr(mc, "num_experts", 0) or 0) > 1)
    top_k = (getattr(mc, "num_experts_per_tok", 1) or 1) if is_moe else 1
    moe_inter = (
        getattr(mc, "moe_intermediate_size", 0)
        or getattr(mc, "intermediate_size", 0)
        or hidden
    )
    # Peak prefill working activations: attention QKV/output/residual, old + new hyper-connection streams, MoE expanded
    # buffers (one more copy in fp16, whose rows are scaled in fp32). Qwen4 with MTP peaks at 173 KiB per token in bf16
    # and 214 in fp16; this gives 176 and 216.
    hc_count = getattr(getattr(mc, "qwen4_args", None), "hc_count", 0) or 0
    attn_bytes = (16 + 2 * hc_count) * max_extend * hidden * dtype_bytes
    moe_copies = 3 if dtype == torch.float16 else 2
    moe_bytes = (moe_copies * max_extend * top_k * (hidden + moe_inter) * dtype_bytes) if is_moe else (
        4 * max_extend * moe_inter * dtype_bytes
    )
    # CUDA graph capture + Triton / allocator cushion
    graph_bs = getattr(config, "cuda_graph_bs", None)
    if graph_bs is not None:
        n_graphs = len(graph_bs)
    else:
        max_bs = getattr(config, "cuda_graph_max_bs", None)
        if max_bs is None:
            max_bs = getattr(config, "max_running_req", 1) or 1
        if max_bs <= 0:
            n_graphs = 0
        else:
            candidates = [1, 2, 4] + list(range(8, max_bs + 1, 8))
            n_graphs = sum(1 for bs in candidates if bs <= max_bs)
    graph_overhead = (256 << 20) + (48 << 20) * min(n_graphs, 8)
    needed_headroom = attn_bytes + moe_bytes + graph_overhead
    implicit_headroom = int(max(0.0, 1.0 - memory_ratio) * baseline_free)
    return max(0, needed_headroom - implicit_headroom)


def plan_slot_lending(config, baseline_free: int, wanted: int, slot_bytes: int, spare_slots: int) -> tuple[int, int]:
    """(chunk tokens, expert slots lent to it) for prompts longer than ``max_extend_tokens``: the largest chunk up to ``wanted``
    whose memory beyond a normal chunk's fits ``spare_slots``. (0, 0) if none is larger than the normal one."""
    base = config.max_extend_tokens

    def reserve(tokens: int) -> int:
        view = SimpleNamespace(**{k: getattr(config, k, None) for k in ("model_config", "dtype", "cuda_graph_bs", "cuda_graph_max_bs", "max_running_req")})
        view.max_extend_tokens = tokens
        return prefill_activation_reserve_bytes(view, baseline_free, config.memory_ratio)

    tokens = wanted
    while tokens > base:
        # a slot more than the bytes need: each bank lends whole 2 MiB pages, less than one page short per bank
        extra = reserve(tokens) - reserve(base)
        slots = -(-(extra + (8 << 20)) // slot_bytes) if extra > 0 else 0
        if slots <= spare_slots:
            return tokens, slots
        tokens = (tokens - 1) // 1024 * 1024
    return 0, 0


def net_cache_budget_bytes(
    memory_ratio: float, baseline_free: int, weights_bytes: int, fixed_cache_size: int
) -> int:
    """Net GPU bytes available for the MoE + KV pools: ``memory_ratio`` of the pre-model
    baseline minus weights and fixed (non-paged) cache. The ``(1-memory_ratio)`` remainder
    is the CUDA-graph/activation headroom. Single source of truth for startup auto-sizing
    and the runtime-rebuild fit check."""
    return int(memory_ratio * baseline_free) - weights_bytes - fixed_cache_size


def required_bytes(
    moe_cache_size: int, num_pages: int, per_expert_bytes: int, cache_per_page: int
) -> int:
    """GPU bytes a ``(moe_cache_size, num_pages)`` geometry occupies (MoE slots + KV pages)."""
    return moe_cache_size * per_expert_bytes + num_pages * cache_per_page


# Largest part of the expert + KV budget that a KV reserve with --kv-reserve-min-tokens takes. KV bytes per token differ
# widely between models, so a token count alone cannot bound what a context costs in expert slots.
KV_TARGET_SHARE = 0.5


def plan_cache_budget(
    budget_bytes: int,
    per_expert_bytes: int,
    cache_per_page: int,
    num_experts: int,
    total_experts: int,
    prefill_overlap: bool,
    kv_reserve_pages: int,
    max_slots: int,
    min_slots: int = 0,
    kv_min_pages: int | None = None,
) -> tuple[int, int, bool]:
    """Split ``budget_bytes`` MoE-first into (moe_cache_size, num_pages, prefill_overlap).

    ``budget_bytes`` is the net pool for MoE cache + KV cache (caller already subtracted
    weights + fixed_cache_size; the (1-memory_ratio) remainder is the graph headroom).
    Experts greedily fill the budget after reserving ``kv_reserve_pages`` for KV, clamped
    to ``[floor, min(total_experts, max_slots)]`` (floor is ``2*num_experts`` when prefill
    overlap is feasible else ``num_experts``, and at least ``min_slots``); KV pages take whatever remains.

    ``kv_min_pages`` lets a reserve that does not fit next to the minimum expert slots shrink to what
    does, down to that many pages. Without it the whole reserve is required.
    """
    assert per_expert_bytes > 0, "per_expert_bytes must be positive"
    assert cache_per_page > 0, "cache_per_page must be positive (owned-KV models unsupported here)"

    hi = min(total_experts, max_slots)
    # Prefill overlap borrows two full expert-layer buffers, so it needs >= 2*num_experts
    # slots; disable it (and lower the floor) if the cap cannot fit that.
    overlap = prefill_overlap and hi >= 2 * num_experts
    lo = max(2 * num_experts if overlap else num_experts, min(min_slots, hi))
    assert hi >= lo, f"slot cap {hi} below the minimum {lo} slots"

    if kv_min_pages is not None:
        affordable = (budget_bytes - lo * per_expert_bytes) // cache_per_page
        kv_reserve_pages = min(kv_reserve_pages, max(affordable, kv_min_pages))
    kv_reserve_bytes = kv_reserve_pages * cache_per_page
    # MoE-priority: reserve KV first, then experts greedily take the remaining budget.
    raw = (budget_bytes - kv_reserve_bytes) // per_expert_bytes
    moe_cache_size = max(lo, min(raw, hi))
    # A tiny budget may have forced moe_cache_size below 2*num_experts even with overlap on.
    overlap = overlap and moe_cache_size >= 2 * num_experts

    remaining = budget_bytes - moe_cache_size * per_expert_bytes
    num_pages = max(remaining // cache_per_page, kv_reserve_pages)
    # A tiny budget can floor num_pages at kv_reserve_pages even when ``remaining`` is below
    # the reserve (or negative), yielding a plan that exceeds budget_bytes. Reject here so
    # --moe-cache-auto fails in arithmetic instead of OOMing in a later CUDA allocation.
    total = moe_cache_size * per_expert_bytes + num_pages * cache_per_page
    assert total <= budget_bytes, (
        f"cache budget too small: minimum plan (moe={moe_cache_size} slots, "
        f"kv={num_pages} pages) needs {total} B > budget {budget_bytes} B "
        "(raise memory_ratio, lower kv_reserve_tokens, or free GPU memory)"
    )
    assert num_pages > 1, "not enough memory for KV cache after MoE allocation"
    return moe_cache_size, num_pages, overlap


def resolve_moe_cache_auto(
    *,
    baseline_free: int,
    weights_bytes: int,
    memory_ratio: float,
    cache_per_page: int,
    fixed_cache_size: int,
    per_expert_bytes: int,
    num_experts: int,
    total_experts: int,
    prefill_overlap: bool,
    kv_reserve_tokens: int,
    page_size: int,
    max_slots: int | None = None,
    min_slots: int = 0,
    kv_min_tokens: int | None = None,
    kv_target_min_tokens: int | None = None,
) -> tuple[int, int, bool]:
    """Resolve --moe-cache-auto into (moe_cache_size, num_pages, prefill_overlap).

    ``max_slots`` is the expert kernel's addressable slot limit; the plan never exceeds it.

    Applies memory_ratio to the persisted pre-model baseline exactly once, then defers
    the MoE-vs-KV split to plan_cache_budget. The (1-memory_ratio) remainder is the
    CUDA-graph/activation headroom (not subtracted here).
    """
    budget_bytes = net_cache_budget_bytes(memory_ratio, baseline_free, weights_bytes, fixed_cache_size)
    max_slots = total_experts if max_slots is None else min(max_slots, total_experts)
    kv_reserve_pages = div_ceil(kv_reserve_tokens, page_size)
    if kv_target_min_tokens is not None:
        share_pages = int(budget_bytes * KV_TARGET_SHARE) // cache_per_page
        kv_reserve_pages = min(kv_reserve_pages, max(share_pages, div_ceil(kv_target_min_tokens, page_size)))
    return plan_cache_budget(
        budget_bytes=budget_bytes,
        per_expert_bytes=per_expert_bytes,
        cache_per_page=cache_per_page,
        num_experts=num_experts,
        total_experts=total_experts,
        prefill_overlap=prefill_overlap,
        kv_reserve_pages=kv_reserve_pages,
        max_slots=max_slots,
        min_slots=min_slots,
        kv_min_pages=None if kv_min_tokens is None else div_ceil(kv_min_tokens, page_size),
    )
