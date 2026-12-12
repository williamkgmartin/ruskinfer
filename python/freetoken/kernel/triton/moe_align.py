"""Triton moe_align_block_size (provenance: moe_align<-vllm/redesign).

Optional pure-triton drop-in producing the same buffers as the vendored
sgl/CUDA ``moe_align_block_size``:

    moe_align_block_size(topk_ids, block_size, num_experts)
        -> (sorted_token_ids, expert_ids, num_tokens_post_pad)

Semantics (large-batch path of the sgl CUDA kernel, which is the only branch the
required shapes exercise, since num_experts+1 > 64):

  * effective_E = num_experts + 1  (fused.py's call convention: one extra sentinel
    expert slot). Buffer sizes mirror fused.py exactly so shapes match the vendored op.
  * count[e]   = #tokens routed to expert e   (e in [0, effective_E))
  * cumsum[0]=0, cumsum[i] = cumsum[i-1] + ceil(count[i-1]/block)*block
  * num_tokens_post_pad = cumsum[effective_E]
  * expert_ids[cumsum[i]/block : cumsum[i+1]/block) = i
  * sorted_token_ids: tokens scattered into [cumsum[e], cumsum[e]+count[e]) in
    ascending flat-index order, so every output is bitwise deterministic (the sgl
    CUDA reference ranks with atomicAdd, which makes the order within an expert
    region run-to-run random). Every other slot, including the tail past
    num_tokens_post_pad, holds the sentinel value ``numel``; expert_ids past the
    padded block count hold -1 (consumers stop at num_tokens_post_pad).

Two paths, mirroring the sgl CUDA kernel's small/large split:

  * small (numel <= 1024, every decode shape): ONE fused single-CTA launch
    (_moe_align_small). Histogram/cumsum/expert_ids live in registers
    (tl.histogram + tl.cumsum); cumsum spills through global scratch across one
    tl.debug_barrier() so the scatter can gather per-token bases; a token's rank is
    the number of earlier tokens routed to the same expert (chunked pairwise
    compare). Single launch vs sgl's 2 -- launch overhead dominates here.
  * large (prefill): 5 parallel launches, data-dependent chain
    count -> prefix -> cumsum -> {expert_ids, scatter}:
      1. _fill_and_count  (fixed BLOCK_SIZE=256, H100-tuned): sentinel-fill
         sorted_token_ids, per-program histogram of topk_ids -> hist[program, e].
      1b. _block_prefix   exclusive scan of hist over programs (per expert) ->
         each program's starting rank per expert, and the counts.
      2. _cumsum_experts  (1 CTA): parallel padded prefix-sum (tl.cumsum). (A prior
         version scanned experts serially on one lane -> O(E) latency-bound,
         ~6x native at 256 experts.)
      3. _fill_expert_ids (fixed BLOCK_SIZE=256, H100-tuned): parallel binary search
         over cumsum.
      4. _scatter         (fixed BLOCK_SIZE=256, H100-tuned): pos = cumsum[e] +
         prefix[program, e] + #(earlier tokens of this program with expert e).

No triton.autotune anywhere in this module: all launch configs below are fixed,
chosen from a one-time H100 sweep (see comments at each launch site), matching
the upstream (vLLM/sglang) style of hardcoding/heuristics instead of autotuning.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

_SMALL_CAP = 1024  # fused single-CTA path for numel <= this (covers all decode shapes)


@triton.jit
def _stable_rank(e_h, HIST: tl.constexpr, N: tl.constexpr):
    """Sort the block's (expert, index) keys: returns per *sorted* lane the expert, the original lane index and the
    lane's rank among the block's tokens of that expert (stable: ascending index), without atomics."""
    i = tl.arange(0, N)
    ks = tl.sort(e_h * N + i)
    es = ks // N
    h = tl.histogram(es, HIST)
    start = tl.cumsum(h, 0) - h  # first sorted lane of each expert
    return es, ks % N, i - tl.gather(start, es, 0)


@triton.jit(do_not_specialize=["numel", "sentinel", "sorted_numel", "num_m_blocks"])
def _moe_align_small(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    cumsum_ptr,        # scratch [effective_E+1]: spills cumsum across the barrier
    numel,
    sentinel,
    sorted_numel,      # len(sorted_token_ids)
    num_m_blocks,      # len(expert_ids)
    effective_E: tl.constexpr,
    block_size: tl.constexpr,
    N_PAD: tl.constexpr,   # next_pow2(numel)
    HIST: tl.constexpr,    # next_pow2(effective_E+1) -> top bin is a spare for invalid ids
    FILL: tl.constexpr,
):
    tn = tl.arange(0, N_PAD)
    tmask = tn < numel
    e = tl.load(topk_ids_ptr + tn, mask=tmask, other=-1)
    valid = tmask & (e >= 0) & (e < effective_E)
    e_h = tl.where(valid, e, HIST - 1)  # invalid ids -> spare bin (>= effective_E)

    counts = tl.histogram(e_h, HIST)
    le = tl.arange(0, HIST)
    m_e = le < effective_E
    cnt = tl.where(m_e, counts, 0)
    nblk = (cnt + block_size - 1) // block_size
    excl_blk = tl.cumsum(nblk, 0) - nblk
    npp = tl.sum(nblk, 0) * block_size

    tl.store(cumsum_ptr + le, excl_blk * block_size, mask=m_e)
    tl.store(cumsum_ptr + effective_E, npp)
    tl.store(num_tokens_post_pad_ptr, npp)

    # expert_ids: each expert lane writes its own padded block range (register-only)
    for j in tl.range(0, tl.max(nblk, 0)):
        tl.store(expert_ids_ptr + excl_blk + j, le, mask=m_e & (j < nblk))
    # ... and -1 past the padded block count (never read, but never left uninitialised)
    fo = tl.arange(0, FILL)
    for s in tl.range(npp // block_size, num_m_blocks, FILL):
        tl.store(expert_ids_ptr + s + fo, -1, mask=s + fo < num_m_blocks)

    # sentinel-fill the whole of sorted (pre-barrier so the scatter stores win below)
    for s in tl.range(0, sorted_numel, FILL):
        tl.store(sorted_token_ids_ptr + s + fo, sentinel, mask=s + fo < sorted_numel)

    tl.debug_barrier()  # cumsum stores visible; sentinel ordered before scatter

    # rank = #earlier tokens routed to the same expert (deterministic, unlike an atomic counter)
    es, ts, rank = _stable_rank(e_h, HIST, N_PAD)
    vs = es < effective_E
    base = tl.load(cumsum_ptr + es, mask=vs, other=0)
    tl.store(sorted_token_ids_ptr + base + rank, ts, mask=vs)


@triton.jit(do_not_specialize=["numel", "sorted_numel", "sentinel"])
def _fill_and_count(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    hist_ptr,          # [n_programs_scatter, HIST]: per-program expert histogram
    numel,             # #valid flattened tokens
    sorted_numel,      # len(sorted_token_ids) == max_num_tokens_padded
    sentinel,          # == numel
    effective_E: tl.constexpr,
    HIST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # (a) sentinel-fill sorted_token_ids (covers padding slots the scatter never touches)
    tl.store(sorted_token_ids_ptr + offs, sentinel, mask=offs < sorted_numel)
    # (b) per-program register histogram -> its own row of hist. No atomics: the scatter derives every token's rank
    #     from these rows, so the result does not depend on scheduling. Token blocks are the scatter's (same size).
    if pid * BLOCK_SIZE < numel:
        e = tl.load(topk_ids_ptr + offs, mask=offs < numel, other=-1)
        valid = (offs < numel) & (e >= 0) & (e < effective_E)
        e_h = tl.where(valid, e, HIST - 1)  # invalid -> spare top bin (>= effective_E)
        h = tl.histogram(e_h, HIST)
        le = tl.arange(0, HIST)
        tl.store(hist_ptr + pid * HIST + le, h)


@triton.jit(do_not_specialize=["P"])
def _block_prefix(
    hist_ptr,          # [P, HIST]
    prefix_ptr,        # [P, HIST] out: #tokens of expert e in programs < p
    counts_ptr,        # [effective_E] out
    P,
    effective_E: tl.constexpr,
    HIST: tl.constexpr,
    BE: tl.constexpr,
    BP: tl.constexpr,
):
    e = tl.program_id(0) * BE + tl.arange(0, BE)
    me = e < effective_E
    run = tl.zeros([BE], dtype=tl.int32)
    pr = tl.arange(0, BP)
    for p0 in tl.range(0, P, BP):
        rows = p0 + pr
        m = (rows[:, None] < P) & me[None, :]
        t = tl.load(hist_ptr + rows[:, None] * HIST + e[None, :], mask=m, other=0)
        tl.store(prefix_ptr + rows[:, None] * HIST + e[None, :], tl.cumsum(t, 0) - t + run[None, :], mask=m)
        run += tl.sum(t, 0)
    tl.store(counts_ptr + e, run, mask=me)


@triton.jit
def _cumsum_experts(
    counts_ptr,
    cumsum_ptr,
    num_tokens_post_pad_ptr,
    effective_E: tl.constexpr,
    block_size: tl.constexpr,
    E_PADDED: tl.constexpr,
):
    # Padded prefix-sum over all experts computed in parallel with tl.cumsum. (The old
    # kernel walked the experts serially on a single lane -> O(effective_E) dependent
    # loads, ~5x the native op at 256 experts / bs=1 decode.) cumsum[e] = token offset
    # where expert e's padded region starts; cumsum[E] = num_tokens_post_pad.
    lane = tl.arange(0, E_PADDED)
    m = lane < effective_E
    c = tl.load(counts_ptr + lane, mask=m, other=0)
    nblk = tl.where(m, (c + block_size - 1) // block_size, 0)   # padded blocks per expert
    excl = tl.cumsum(nblk, axis=0) - nblk                        # exclusive block offset
    tl.store(cumsum_ptr + lane, excl * block_size, mask=m)
    total_tok = tl.sum(nblk, axis=0) * block_size
    tl.store(cumsum_ptr + effective_E, total_tok)
    tl.store(num_tokens_post_pad_ptr, total_tok)


@triton.jit
def _fill_expert_ids(
    cumsum_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    num_m_blocks,
    block_size: tl.constexpr,
    effective_E: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # expert_ids[b] = expert owning block b = largest e with block_offset[e] <= b, where
    # block_offset[e] = cumsum[e] / block_size. Resolved for every block index in
    # parallel by a binary search over the small monotone cumsum array (O(log E) vs the
    # old serial per-block fill).
    pid = tl.program_id(0)
    b = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total_blk = tl.load(num_tokens_post_pad_ptr) // block_size
    mask = b < total_blk
    lo = b - b
    hi = lo + effective_E
    for _ in tl.static_range(STEPS):
        mid = (lo + hi) // 2
        off = tl.load(cumsum_ptr + mid, mask=mask, other=0) // block_size
        go = off <= b
        lo = tl.where(go, mid + 1, lo)
        hi = tl.where(go, hi, mid)
    tl.store(expert_ids_ptr + b, lo - 1, mask=mask)
    tl.store(expert_ids_ptr + b, -1, mask=(b >= total_blk) & (b < num_m_blocks))  # tail: never left uninitialised


@triton.jit(do_not_specialize=["numel"])
def _scatter(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    cumsum_ptr,
    prefix_ptr,
    numel,
    effective_E: tl.constexpr,
    HIST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    e = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
    valid = mask & (e >= 0) & (e < effective_E)
    # rank = tokens of expert e in earlier programs + earlier tokens of this program with expert e
    es, ls, rank = _stable_rank(tl.where(valid, e, HIST - 1), HIST, BLOCK_SIZE)
    vs = es < effective_E
    rank += tl.load(prefix_ptr + pid * HIST + es, mask=vs, other=0)
    base = tl.load(cumsum_ptr + es, mask=vs, other=0)
    tl.store(sorted_token_ids_ptr + base + rank, pid * BLOCK_SIZE + ls, mask=vs)


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert topk_ids.dtype == torch.int32
    assert topk_ids.is_contiguous()
    device = topk_ids.device
    numel = topk_ids.numel()
    effective_E = num_experts + 1  # mirrors fused.py's num_experts+1 convention

    # Buffer sizes mirror freetoken.moe.fused.moe_align_block_size exactly.
    if numel < num_experts + 1:
        max_num_tokens_padded = numel * block_size
    else:
        max_num_tokens_padded = numel + (num_experts + 1) * (block_size - 1)
    max_num_m_blocks = _div_ceil(max_num_tokens_padded, block_size)

    sorted_token_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((max_num_m_blocks,), dtype=torch.int32, device=device)
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=device)

    cumsum = torch.empty((effective_E + 1,), dtype=torch.int32, device=device)
    hist_w = triton.next_power_of_2(effective_E + 1)

    if 0 < numel <= _SMALL_CAP:
        # Fixed via H100 sweep (9-config grid; this num_warps ladder -- w2 at
        # numel<=64, w4@128, w8@256, w16@1024 -- won every decode shape, within 5%
        # of a live tuned search; forced-fixed beat live-tuned by 25-38% on the
        # atomic-heavy kernels because do_bench noise picks bad winners).
        num_warps = triton.next_power_of_2(min(16, max(2, numel // 32)))
        _moe_align_small[(1,)](
            topk_ids,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum,
            numel,
            numel,          # sentinel
            max_num_tokens_padded,
            max_num_m_blocks,
            effective_E,
            block_size,
            triton.next_power_of_2(numel),
            hist_w,
            1024,           # FILL
            num_warps=num_warps,
            num_stages=3,
        )
        return sorted_token_ids, expert_ids, num_tokens_post_pad

    counts = torch.empty((effective_E,), dtype=torch.int32, device=device)
    n_prog = triton.cdiv(max(numel, 1), 256)  # the scatter's token blocks (its BLOCK_SIZE=256 below)
    hist = torch.empty((n_prog, hist_w), dtype=torch.int32, device=device)  # every row written by _fill_and_count
    prefix = torch.empty((n_prog, hist_w), dtype=torch.int32, device=device)
    sorted_numel = max_num_tokens_padded
    n_big = max(sorted_numel, numel, effective_E)
    grid1 = lambda meta: (triton.cdiv(n_big, meta["BLOCK_SIZE"]),)
    # Fixed via H100 sweep (9-config grid; BLOCK 256 won every kernel/shape; forced-
    # fixed beat live-tuned by 25-38% on the atomic-heavy kernels because do_bench
    # noise picks bad winners).
    _fill_and_count[grid1](
        topk_ids,
        sorted_token_ids,
        hist,
        numel,
        sorted_numel,
        numel,          # sentinel
        effective_E,
        hist_w,
        BLOCK_SIZE=256,
        num_warps=8,
        num_stages=3,
    )

    _block_prefix[(triton.cdiv(effective_E, 64),)](
        hist, prefix, counts, n_prog, effective_E, hist_w, BE=64, BP=64, num_warps=4,
    )

    _cumsum_experts[(1,)](
        counts,
        cumsum,
        num_tokens_post_pad,
        effective_E,
        block_size,
        triton.next_power_of_2(effective_E),
    )

    grid_eids = lambda meta: (triton.cdiv(max(max_num_m_blocks, 1), meta["BLOCK_SIZE"]),)
    # Same fixed-config rationale as _fill_and_count above.
    _fill_expert_ids[grid_eids](
        cumsum,
        expert_ids,
        num_tokens_post_pad,
        max_num_m_blocks,
        block_size,
        effective_E,
        effective_E.bit_length(),
        BLOCK_SIZE=256,
        num_warps=4,
        num_stages=3,
    )

    grid3 = lambda meta: (triton.cdiv(max(numel, 1), meta["BLOCK_SIZE"]),)
    # Same fixed-config rationale as _fill_and_count above.
    _scatter[grid3](
        topk_ids,
        sorted_token_ids,
        cumsum,
        prefix,
        numel,
        effective_E,
        hist_w,
        BLOCK_SIZE=256,
        num_warps=8,
        num_stages=3,
    )

    return sorted_token_ids, expert_ids, num_tokens_post_pad


__all__ = ["moe_align_block_size"]
