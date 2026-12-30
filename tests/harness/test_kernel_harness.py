"""ruskinfer (FreeToken): property-based verification of the hot-path Triton kernels against fp64 eager oracles.

Run: ``pytest -v tests/harness/test_kernel_harness.py`` (``HARNESS_PROFILE=thorough`` for 200 examples/property).
See ``kernel_harness.py`` for the acceptance rules; do not loosen them to make a kernel pass.

These are inference kernels (no autograd), so the training-parity property does not apply to them. Its inference
analogue is the multi-step decode drift specs at the bottom: 50 single-token decode calls carrying recurrent / conv
state in place, against one fp64 recurrence over the whole sequence.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("hypothesis")

import kernel_harness as kh  # noqa: E402
from kernel_harness import Dim, HarnessFailure, KernelSpec, make_tests, too_big  # noqa: E402

F32, BF16, F64 = torch.float32, torch.bfloat16, torch.float64
_ROWS = Dim(0, 2048)


def _sm89():
    return None if torch.cuda.get_device_capability() >= (8, 0) else "needs sm_80+"


# ------------------------------------------------------------------------------------------------- norms


def _norm_inputs(g):
    N, H = g.d["N"], g.d["H"]
    too_big(N * H)
    shape = (N, H) if not g.v["heads"] else (N, 3, H)  # 3D = per-head qk-norm on a fused-QKV slice
    return dict(x=g.act(*shape, dtype=g.dt("x")), w=g.weight(H, dtype=g.dt("w"), center=1.0, spread=0.2),
                eps=1e-6, gemma=g.v["gemma"])


def _norm_ref(x, w, eps, gemma):
    ww = (w.to(x.dtype) + 1.0) if gemma else w.to(x.dtype)
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * ww).to(x.dtype)


def _norm_fn(x, w, eps, gemma):
    from freetoken.kernel.triton import norm
    return (norm.gemma_rmsnorm if gemma else norm.rmsnorm)(x, w, eps)


def _addnorm_inputs(g):
    N, H = g.d["N"], g.d["H"]
    too_big(N * H)
    return dict(x=g.act(N, H, dtype=g.dt("x")), residual=g.act(N, H, dtype=g.dt("x")),
                w=g.weight(H, dtype=g.dt("w"), center=1.0, spread=0.2), eps=1e-6, gemma=g.v["gemma"])


def _addnorm_ref(x, residual, w, eps, gemma):
    r = (x + residual).to(x.dtype)
    return _norm_ref(r, w, eps, gemma), r


def _addnorm_fn(x, residual, w, eps, gemma):
    from freetoken.kernel.triton import norm
    (norm.gemma_fused_add_rmsnorm if gemma else norm.fused_add_rmsnorm)(x, residual, w, eps)
    return x, residual


# ------------------------------------------------------------------------------------------------- activations

_ACTS = ("silu", "gelu", "gelu_tanh", "swigluoai", "swiglu_clamp", "softcap_swiglu")


def _act_inputs(g):
    N, d = g.d["N"], g.d["d"]
    too_big(N * 2 * d)
    return dict(x=g.act(N, 2 * d, dtype=g.dt("x"), logits=g.case.magnitude == "large"), kind=g.v["act"],
                out=torch.zeros(N, d, dtype=g.dt("x"), device="cuda") if g.v["out"] else None)


def _act_ref(x, kind, out):
    d = x.shape[-1] // 2
    gt, up = x[..., :d], x[..., d:]
    if kind == "silu":
        y = F.silu(gt) * up
    elif kind == "gelu":
        y = F.gelu(gt) * up
    elif kind == "gelu_tanh":
        y = F.gelu(gt, approximate="tanh") * up
    elif kind == "swigluoai":
        a, lim = 1.702, 7.0
        gc = gt.clamp(max=lim)
        y = gc * torch.sigmoid(a * gc) * (up.clamp(-lim, lim) + 1)
    elif kind == "swiglu_clamp":
        a, lim = 1.0, 10.0
        gc = gt.clamp(max=lim)
        y = gc * torch.sigmoid(a * gc) * up.clamp(-lim, lim)
    else:
        gc, uc = 4.0, 25.0
        y = gc * torch.tanh(gt / gc) * torch.sigmoid(gt) * (uc * torch.tanh(up / uc))
    return y.to(x.dtype)


def _act_fn(x, kind, out):
    from freetoken.kernel.triton import activation as A
    f = {"silu": A.silu_and_mul, "gelu": A.gelu_and_mul, "gelu_tanh": A.gelu_tanh_and_mul,
         "swigluoai": A.swigluoai_and_mul, "swiglu_clamp": A.swiglu_clamp_and_mul,
         "softcap_swiglu": A.softcap_swiglu_and_mul}[kind]
    y = f(x, out)
    return out if out is not None else y  # a caller-supplied ``out`` must hold the result


# ------------------------------------------------------------------------------------------------- rope


def _rope_inputs(g):
    N, hq, hk, D = g.d["N"], g.d["hq"], g.d["hk"], g.v["head"]
    rot = D if g.v["full"] else D // 2
    too_big(N * hq * D)
    maxpos = 4096
    inv = 1.0 / (10000.0 ** (torch.arange(0, rot, 2, device="cuda", dtype=F64) / rot))
    t = torch.arange(maxpos, device="cuda", dtype=F64)
    fr = torch.outer(t, inv)
    cache = torch.cat([fr.cos(), fr.sin()], -1).float()  # [maxpos, rot]
    return dict(positions=g.randint(0, maxpos, (N,)), query=g.act(N, hq * D, dtype=g.dt("q")),
                key=g.act(N, hk * D, dtype=g.dt("q")), head_size=D, cos_sin_cache=cache, is_neox=g.v["neox"])


def _rope_apply(x, pos, D, cache, neox):
    N = x.shape[0]
    xv = x.reshape(N, x.shape[-1] // D, D)
    rot = cache.shape[1]
    cs = cache[pos]
    cos, sin = cs[:, None, : rot // 2].to(x.dtype), cs[:, None, rot // 2:].to(x.dtype)
    xr, xp = xv[..., :rot], xv[..., rot:]
    if neox:
        a, b = xr[..., : rot // 2], xr[..., rot // 2:]
        out = torch.cat([a * cos - b * sin, b * cos + a * sin], -1)
    else:
        a, b = xr[..., 0::2], xr[..., 1::2]
        out = torch.stack([a * cos - b * sin, b * cos + a * sin], -1).flatten(-2)
    return torch.cat([out, xp], -1).reshape(x.shape)


def _rope_ref(positions, query, key, head_size, cos_sin_cache, is_neox):
    c = cos_sin_cache.to(query.dtype) if query.dtype == F64 else cos_sin_cache
    return (_rope_apply(query, positions, head_size, c, is_neox).to(query.dtype),
            _rope_apply(key, positions, head_size, c, is_neox).to(key.dtype))


def _rope_fn(positions, query, key, head_size, cos_sin_cache, is_neox):
    from freetoken.kernel.triton.rope import apply_rope_with_cos_sin_cache_inplace
    apply_rope_with_cos_sin_cache_inplace(positions, query, key, head_size, cos_sin_cache, is_neox)
    return query, key


# ------------------------------------------------------------------------------------------------- routers


def _router_inputs(g):
    N, E = g.d["N"], g.d["E"]
    k = min(g.v["k"], E)
    too_big(N * E)
    return dict(logits=g.act(N, E, dtype=g.dt("x"), logits=True), k=k, renorm=g.v["renorm"],
                bias=(g.randn(E) * 0.5).float(), kind=g.v["kind"])


def _router_ref(logits, k, renorm, bias, kind):
    x = logits.double()
    p = torch.softmax(x, -1) if kind == "softmax" else torch.sigmoid(x)
    # softmax is monotone in the logits: rank by them, since softmax probabilities underflow to exact 0 even in
    # fp64 for +-1e4 logits and would fake a tie (the kernel rightly ranks a -3312 logit above a -3408 one)
    sel = x if kind == "softmax" else p + bias.double()
    return p, sel


def _router_fn(logits, k, renorm, bias, kind):
    from freetoken.kernel.triton import moe_router as R
    if kind == "softmax":
        return R.fused_topk_softmax(logits, k, renorm)
    return R.fused_topk_sigmoid(logits, bias, k, renorm)


def _router_compare(kr, ref, base, case):
    """ids: the k best by the selection score (lowest id wins exact ties; either side of a near-tie is fine);
    weights: the unbiased scores at those ids (renormalised if asked) to fp32 accuracy."""
    w, ids = kr.outs
    p, sel = ref.outs
    k, renorm = case.variant["k"], case.variant["renorm"]
    N, E = p.shape
    k = min(k, E)
    if N == 0:
        return
    ids = ids.long()
    if bool(((ids < 0) | (ids >= E)).any()):
        raise HarnessFailure(f"expert id out of range [0, {E}): {ids[(ids < 0) | (ids >= E)][:4].tolist()}", case)
    if bool((ids.sort(1).values[:, 1:] == ids.sort(1).values[:, :-1]).any()):
        raise HarnessFailure("duplicate expert id within a row", case)
    order = torch.argsort(-sel, dim=1, stable=True)  # stable: lowest id first among exact ties
    kth = sel.gather(1, order[:, k - 1: k])
    nxt = sel.gather(1, order[:, k: k + 1]) if k < E else torch.full_like(kth, -math.inf)
    tol = 1e-6 * kth.abs() + 1e-30
    chosen = sel.gather(1, ids)
    must = sel > kth + tol  # strictly better than the boundary: must be chosen
    got = torch.zeros_like(must).scatter_(1, ids, True)
    if bool((must & ~got).any()) or bool((chosen < kth - tol).any()):
        r = int(((must & ~got).any(1) | (chosen < kth - tol).any(1)).nonzero()[0])
        raise HarnessFailure(f"row {r}: kernel ids {sorted(ids[r].tolist())} are not the top-{k} "
                             f"(oracle {sorted(order[r, :k].tolist())})", case)
    exact_tie = (kth == nxt)[:, 0]  # documented tie-break: lowest id
    if bool(exact_tie.any()):
        bad = exact_tie & (ids.sort(1).values != order[:, :k].sort(1).values).any(1)
        if bool(bad.any()):
            r = int(bad.nonzero()[0])
            raise HarnessFailure(f"row {r}: exact tie must keep the lowest ids: got {sorted(ids[r].tolist())}, "
                                 f"expected {sorted(order[r, :k].tolist())}", case)
    exp = p.gather(1, ids)
    if renorm:
        exp = exp / exp.sum(1, keepdim=True)
    err = (w.double() - exp).abs()
    allowed = 8 * torch.finfo(F32).eps * exp.abs().amax(1, keepdim=True) + 1e-30
    if bool((err > allowed).any()):
        r = int((err > allowed).any(1).nonzero()[0])
        raise HarnessFailure(f"row {r}: routing weights {w[r].tolist()} != {exp[r].tolist()}", case)


# ------------------------------------------------------------------------------------------------- shared-expert gate


def _sg_inputs(g):
    N, H = g.d["N"], g.d["H"]
    too_big(N * H)
    return dict(h=g.act(N, H, dtype=g.dt("x")), w=(g.randn(H) / math.sqrt(H)).to(g.dt("x")))


def _sg_ref(h, w):
    out = torch.sigmoid(h @ w.to(h.dtype))
    return out if h.dtype == F64 else out.float()


def _sg_fn(h, w):
    from freetoken.kernel.triton.moe_shared_gate import shared_gate_sigmoid
    return shared_gate_sigmoid(h, w)


def _sgma_inputs(g):
    N, H = g.d["N"], g.d["H"]
    too_big(N * H)
    return dict(routed=g.act(N, H, dtype=g.dt("x")), shared=g.act(N, H, dtype=g.dt("x")), gate=g.rand(N))


def _sgma_ref(routed, shared, gate):
    return (routed + gate.to(routed.dtype)[:, None] * shared).to(routed.dtype)


def _sgma_fn(routed, shared, gate):
    from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add
    return shared_gate_mul_add(routed, shared, gate)


# ------------------------------------------------------------------------------------------------- moe_align


def _align_inputs(g):
    N, E = g.d["N"], g.d["E"]
    k = min(g.v["k"], E)
    too_big(N * k)
    # each token picks k distinct experts; a few padded rows carry id -1 / E (ignored experts) when asked
    ids = torch.argsort(g.rand(N, E), dim=1)[:, :k].to(torch.int32) if N else torch.zeros(0, k, dtype=torch.int32,
                                                                                            device="cuda")
    return dict(topk_ids=ids.contiguous(), block_size=g.v["block"], num_experts=E)


def _align_ref(topk_ids, block_size, num_experts):
    return (topk_ids,)


def _copy_rows_inputs(g):
    # ``take`` picks at most the destination's rows; the others name rows that must stay as they are
    n, m, words = g.d["N"], g.d["M"], g.d["W"]
    too_big((n + m) * words)
    dst_row = torch.argsort(g.rand(m))[: min(n, m)]
    dst_row = torch.cat([dst_row, dst_row.new_zeros(n - len(dst_row))])
    take = g.rand(n) < 0.6
    take[m:] = False
    return dict(src=g.act(n + 1, words, dtype=g.dt("src")), dst=g.act(m, words, dtype=g.dt("src")),
                src_row=(g.rand(n) * (n + 1)).long().clamp(max=n), dst_row=dst_row, take=take)


def _copy_rows_ref(src, dst, src_row, dst_row, take):
    out = dst.clone()
    out[dst_row[take]] = src[src_row[take]]
    return out


def _copy_rows_fn(src, dst, src_row, dst_row, take):
    from freetoken.kernel.triton.kv_groups import copy_rows
    copy_rows(src, dst, src_row, dst_row, take)
    return dst


def _align_fn(topk_ids, block_size, num_experts):
    from freetoken.kernel.triton.moe_align import moe_align_block_size
    return moe_align_block_size(topk_ids, block_size, num_experts)


def _align_compare(kr, ref, base, case):
    """sorted_token_ids groups every flat (token, slot) index by expert into block_size-aligned segments; padding
    slots hold numel; expert_ids gives each block's expert; num_tokens_post_pad is the padded total."""
    sorted_ids, expert_ids, ntp = kr.outs
    (ids,) = ref.outs
    bs = case.variant["block"]
    E = case.dims["E"]
    flat = ids.reshape(-1).long()
    numel = flat.numel()
    total = int(ntp.reshape(-1)[0])
    counts = torch.bincount(flat, minlength=E)[:E] if numel else torch.zeros(E, dtype=torch.long, device=ids.device)
    padded = ((counts + bs - 1) // bs) * bs
    if total != int(padded.sum()):
        raise HarnessFailure(f"num_tokens_post_pad={total}, expected {int(padded.sum())} (counts {counts.tolist()})",
                             case)
    if total % bs:
        raise HarnessFailure(f"num_tokens_post_pad={total} is not a multiple of block_size={bs}", case)
    s = sorted_ids[:total].long()
    real = s < numel
    if int(real.sum()) != numel or (numel and not torch.equal(torch.sort(s[real]).values,
                                                              torch.arange(numel, device=s.device))):
        raise HarnessFailure("sorted_token_ids is not a permutation of 0..numel-1 plus padding", case)
    if bool((s[~real] != numel).any()):
        raise HarnessFailure(f"padding slots must hold numel={numel}: {s[~real][:6].tolist()}", case)
    blk_exp = expert_ids[: total // bs].long()
    tok_blk = torch.arange(total, device=s.device) // bs
    if bool((flat[s[real]] != blk_exp[tok_blk[real]]).any()):
        raise HarnessFailure("a token sits in a block assigned to a different expert", case)


# ------------------------------------------------------------------------------------------------- sampling


def _sm_inputs(g):
    B, V = g.d["B"], g.d["V"]
    too_big(B * V)
    t = g.v["temp"]
    temp = (0.2 + 2 * g.rand(B)) if t == "tensor" else t
    return dict(logits=g.act(B, V, dtype=g.dt("x"), logits=True), temperature=temp)


def _sm_ref(logits, temperature):
    x = logits.double() if logits.dtype == F64 else logits.float()
    t = temperature if not isinstance(temperature, torch.Tensor) else temperature.to(x.dtype)[:, None]
    return torch.softmax(x / t, -1)


def _sm_fn(logits, temperature):
    from freetoken.kernel.triton.sampling import softmax
    return softmax(logits, temperature)


def _renorm_inputs(g):
    B, V = g.d["B"], g.d["V"]
    too_big(B * V)
    p = torch.softmax(g.act(B, V, logits=g.case.magnitude == "large").float() * 3, -1)
    kind = g.v["kind"]
    param = g.randint(1, V + 1, (B,)).to(torch.int32) if kind == "top_k" else (0.05 + 0.95 * g.rand(B))
    return dict(probs=p, param=param, kind=kind)


def _renorm_ref(probs, param, kind):
    return (probs.double(),)


def _renorm_fn(probs, param, kind):
    from freetoken.kernel.triton import sampling as S
    return S.top_k_renorm_probs(probs, param) if kind == "top_k" else S.top_p_renorm_probs(probs, param)


def _renorm_compare(kr, ref, base, case):
    """The kept set is the top-k (or the smallest prefix of descending probs with mass >= top_p), up to ties at the
    boundary; kept entries are p / sum(kept), the rest exactly 0."""
    (out,) = kr.outs
    (p,) = ref.outs
    kind = case.variant["kind"]
    if p.shape[0] == 0:
        return
    from kernel_harness import Gen
    from kernel_harness import Case  # noqa: F401
    param = _renorm_inputs(Gen(case))["param"]
    kept = out > 0
    sp, order = torch.sort(p, dim=1, descending=True, stable=True)
    if kind == "top_k":
        n_lo = n_hi = param.long().clamp(max=p.shape[1])
    else:  # the exact crossing of p (fp32 p, fp32 probs), give or take the fp64 cumsum's own error (1e-9 relative)
        cs = torch.cumsum(sp, 1)
        tp = param.double()[:, None]
        n_lo = ((cs < tp * (1 - 1e-9)).sum(1) + 1).clamp(max=p.shape[1])
        n_hi = ((cs < tp * (1 + 1e-9)).sum(1) + 1).clamp(max=p.shape[1])
    thr_hi = sp.gather(1, (n_lo - 1)[:, None])  # the fewest tokens: everything above this must be kept
    thr_lo = sp.gather(1, (n_hi - 1)[:, None])  # the most tokens: nothing below this may be kept
    must = p > thr_hi  # thresholds are exact fp32 values of p: ties are kept, nothing else slips through
    may = p >= thr_lo
    if bool((must & ~kept).any()) or bool((kept & ~may).any()):
        r = int(((must & ~kept) | (kept & ~may)).any(1).nonzero()[0])
        raise HarnessFailure(f"row {r}: kept {int(kept[r].sum())} entries, expected {int(n_lo[r])}..{int(n_hi[r])} "
                             f"(threshold {thr_lo[r].item():.6g}..{thr_hi[r].item():.6g})", case)
    # the kept set must be a top set: no dropped entry above a kept one (up to ties)
    lo_kept = torch.where(kept, p, torch.full_like(p, float("inf"))).amin(1)
    hi_drop = torch.where(kept, torch.full_like(p, -1.0), p).amax(1)
    hole = hi_drop >= lo_kept  # ties at the threshold are all kept, so a dropped entry is strictly smaller
    if bool(hole.any()):
        r = int(hole.nonzero()[0])
        raise HarnessFailure(f"row {r}: dropped {hi_drop[r].item():.6g} but kept {lo_kept[r].item():.6g}", case)
    exp = torch.where(kept, p, torch.zeros_like(p))
    exp = exp / exp.sum(1, keepdim=True)
    err = (out.double() - exp).abs()
    if bool((err > 16 * torch.finfo(F32).eps * exp.amax(1, keepdim=True)).any()):
        r = int((err > 16 * torch.finfo(F32).eps * exp.amax(1, keepdim=True)).any(1).nonzero()[0])
        raise HarnessFailure(f"row {r}: renormalised probs off by {err[r].max().item():.3g}", case)


# ------------------------------------------------------------------------------------------------- FLA: l2norm, gated norm


def _l2_inputs(g):
    N, D = g.d["N"], g.d["D"]
    too_big(N * D)
    return dict(x=g.act(N, D, dtype=g.dt("x")))


def _l2_ref(x):
    return (x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


def _l2_fn(x):
    from freetoken.kernel.fla.l2norm import l2norm_fwd
    return l2norm_fwd(x, 1e-6)


def _gn_inputs(g):
    N, D = g.d["N"], g.d["D"]
    too_big(N * D)
    return dict(x=g.act(N, D, dtype=g.dt("x")), z=g.act(N, D, dtype=g.dt("x")),
                w=g.weight(D, dtype=g.dt("x"), center=1.0, spread=0.2), before=g.v["before"])


def _gn_ref(x, z, w, before):
    def rms(t):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w.to(t.dtype)
    y = rms(x) * F.silu(z) if before else rms(x * F.silu(z))
    return y.to(x.dtype)


def _gn_fn(x, z, w, before):
    from freetoken.kernel.fla.layernorm_gated import rms_norm_gated
    return rms_norm_gated(x=x, weight=w, bias=None, z=z, eps=1e-6, norm_before_gate=before, is_rms_norm=True)


# ------------------------------------------------------------------------------------------------- FLA: gated delta rule


def _gdn_inputs(g):
    B, T, H, K = g.d["B"], g.d["T"], g.d["H"], g.v["K"]
    G = g.v["gva"]
    HV, V = H * G, g.v["V"]
    too_big(B * T * HV * max(K, V))
    dt = g.dt("x")
    q = g.randn(B, T, H, K).to(dt)
    k = g.randn(B, T, H, K).to(dt)
    if not g.v["l2"]:
        q, k = F.normalize(q.float(), dim=-1).to(dt), F.normalize(k.float(), dim=-1).to(dt)
    gmag = {"normal": 1.0, "large": 30.0, "tiny": 1e-4}.get(g.case.magnitude, 1.0)
    return dict(q=q, k=k, v=g.act(B, T, HV, V, dtype=dt) if g.case.magnitude != "large" else g.randn(B, T, HV, V).to(dt),
                g=(F.logsigmoid(g.randn(B, T, HV)) * gmag).float(), beta=torch.sigmoid(g.randn(B, T, HV)).to(dt),
                h0=(g.randn(B, HV, V, K) * 0.1).float() if g.v["h0"] else None, l2=g.v["l2"], impl=g.v["impl"])


def gdn_ref(q, k, v, g, beta, h0, l2, scale=None):
    """Naive per-step gated delta rule with state S[V, K] (FLA layout): S <- e^g S; u = beta (v - S k);
    S <- S + u k^T; o = scale * S q."""
    if l2:
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    G = HV // H
    scale = K ** -0.5 if scale is None else scale
    S = h0.to(q.dtype).clone() if h0 is not None else q.new_zeros(B, HV, V, K)
    outs = []
    for t in range(T):
        qt = q[:, t].repeat_interleave(G, 1)
        kt = k[:, t].repeat_interleave(G, 1)
        S = S * torch.exp(g[:, t].to(q.dtype))[..., None, None]
        u = beta[:, t].to(q.dtype)[..., None] * (v[:, t].to(q.dtype) - torch.einsum("bhvk,bhk->bhv", S, kt))
        S = S + u[..., None] * kt[..., None, :]
        outs.append(scale * torch.einsum("bhvk,bhk->bhv", S, qt))
    o = torch.stack(outs, 1) if outs else q.new_zeros(B, 0, HV, V)
    return o.to(v.dtype), S.float() if q.dtype != F64 else S


def _gdn_ref(q, k, v, g, beta, h0, l2, impl):
    return gdn_ref(q, k, v, g, beta, h0, l2)


def _gdn_fn(q, k, v, g, beta, h0, l2, impl):
    # both kernels write the final state into ``initial_state`` (with inplace_final_state=False the recurrent kernel
    # returns per-token states instead, and the chunk kernel's third output is per-chunk states)
    h = h0.clone() if h0 is not None else torch.zeros(q.shape[0], v.shape[2], v.shape[3], q.shape[3], device=q.device)
    if impl == "recurrent":
        from freetoken.kernel.fla.fused_recurrent import fused_recurrent_gated_delta_rule
        B, T = q.shape[:2]
        o, states = fused_recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=h0, inplace_final_state=False,
                                                     use_qk_l2norm_in_kernel=l2)  # per-token states [B*T, ...]
        return o, states.view(B, T, *states.shape[1:])[:, -1].float()
    from freetoken.kernel.fla.chunk import chunk_gated_delta_rule
    o, _, _ = chunk_gated_delta_rule(q, k, v, g, beta, initial_state=h,
                                     initial_state_indices=torch.arange(q.shape[0], device=q.device, dtype=torch.int32),
                                     use_qk_l2norm_in_kernel=l2)
    return o, h


# ------------------------------------------------------------------------------------------------- causal conv1d


def _conv_ref_seq(x, w, state0):
    """x [dim, T], w [dim, width], state0 [dim, width-1] -> silu(causal conv) [dim, T], final state."""
    width = w.shape[1]
    xx = torch.cat([state0.to(x.dtype), x], 1)
    T = x.shape[1]
    y = sum(xx[:, i: i + T] * w[:, i: i + 1].to(x.dtype) for i in range(width))
    return F.silu(y), xx[:, -(width - 1):]


def _convp_inputs(g):
    dim, width, nseq = g.d["dim"], g.v["width"], g.d["nseq"]
    lens = (g.randint(1, g.d["L"] + 1, (nseq,))).tolist()
    total = sum(lens)
    too_big(dim * total)
    slots = nseq + 2
    return dict(x=g.act(dim, total, dtype=g.dt("x")), weight=g.randn(dim, width).to(g.dt("x")),
                conv_states=(g.randn(slots, dim, width - 1) * 0.5).to(g.dt("x")),
                lens=lens, cache_indices=g.randperm(slots)[:nseq].to(torch.int32),
                has_initial_state=g.rand(nseq) < 0.5)


def _convp_ref(x, weight, conv_states, lens, cache_indices, has_initial_state):
    ys, st = [], conv_states.clone()
    s = 0
    for i, L in enumerate(lens):
        idx = int(cache_indices[i])
        s0 = conv_states[idx] if bool(has_initial_state[i]) else torch.zeros_like(conv_states[idx])
        y, fin = _conv_ref_seq(x[:, s: s + L], weight, s0)
        ys.append(y)
        st[idx] = fin.to(st.dtype)
        s += L
    return torch.cat(ys, 1).to(x.dtype), st


def _convp_fn(x, weight, conv_states, lens, cache_indices, has_initial_state):
    from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_fn
    qsl = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int32, device=x.device)
    y = causal_conv1d_fn(x, weight, None, conv_states, qsl, lens, cache_indices=cache_indices,
                         has_initial_state=has_initial_state, activation="silu")
    return y, conv_states


# ------------------------------------------------------------------------------------------------- multi-step decode drift

_STEPS = 50


def _gdn_dec_inputs(g):
    B, H, K, V = g.d["B"], g.d["H"], g.v["K"], g.v["V"]
    G = g.v["gva"]
    HV = H * G
    dt = g.dt("x")
    q = F.normalize(g.randn(B, _STEPS, H, K), dim=-1).to(dt)
    k = F.normalize(g.randn(B, _STEPS, H, K), dim=-1).to(dt)
    slots = B + 3
    return dict(q=q, k=k, v=g.randn(B, _STEPS, HV, V).to(dt), g=F.logsigmoid(g.randn(B, _STEPS, HV) + 2).float(),
                beta=torch.sigmoid(g.randn(B, _STEPS, HV)).to(dt), pool=(g.randn(slots, HV, V, K) * 0.1).float(),
                idx=g.randperm(slots)[:B].to(torch.int32))


def _gdn_dec_ref(q, k, v, g, beta, pool, idx):
    h0 = pool[idx.long()]
    o, S = gdn_ref(q, k, v, g, beta, h0, False)
    return o, S


def _gdn_dec_fn(q, k, v, g, beta, pool, idx):
    """Token-by-token decode: one fused_recurrent call per step, state carried in place in a slot pool."""
    from freetoken.kernel.fla.fused_recurrent import fused_recurrent_gated_delta_rule
    pool = pool.clone()
    B = q.shape[0]
    outs = []
    cu = torch.arange(B + 1, device=q.device, dtype=torch.int32)
    for t in range(q.shape[1]):
        flat = lambda x: x[:, t: t + 1].reshape(1, B, *x.shape[2:])  # noqa: E731 - varlen: B sequences of 1 token
        o, _ = fused_recurrent_gated_delta_rule(flat(q), flat(k), flat(v), flat(g), flat(beta), initial_state=pool,
                                                inplace_final_state=True, cu_seqlens=cu, ssm_state_indices=idx)
        outs.append(o.reshape(B, 1, *o.shape[2:]))
    return torch.cat(outs, 1), pool[idx.long()]


def _unit_if(x, cond):
    return F.normalize(x, dim=-1) if cond else x


def _sgdn_inputs(g):
    """fused_sigmoid_gating_delta_rule_update: the GDN decode / target-verify kernel (gates computed in-kernel)."""
    B, T, H, K, V, G = g.d["B"], g.d["T"], g.d["H"], g.v["K"], g.v["V"], g.v["gva"]
    HV = H * G
    dt = g.dt("x")
    slots = B + 3
    idx = g.randperm(slots)[:B].to(torch.int32)
    if g.v["pad"] and B > 1:
        idx[g.randint(0, B, ()).item()] = -1  # a padded batch row: zero initial state, no write-back
    cache = g.v["cache"]
    return dict(A_log=(g.randn(HV) * 0.5).float(), a=g.act(B, T, HV, dtype=dt, logits=True), dt_bias=g.randn(HV).float(),
                # without in-kernel l2norm the caller owns the delta rule's ||k|| <= 1 precondition (the recurrence
                # amplifies rounding by |1 - beta ||k||^2| per step otherwise), as in the other GDN specs
                q=_unit_if(g.randn(B, T, H, K), not g.v["l2"]).to(dt), k=_unit_if(g.randn(B, T, H, K), not g.v["l2"]).to(dt),
                v=g.act(B, T, HV, V, dtype=dt),
                b=g.act(B, T, HV, dtype=dt, logits=True), pool=(g.randn(slots, HV, V, K) * 0.1).float(), idx=idx,
                l2=g.v["l2"], dsu=g.v["dsu"],
                cbuf=torch.full((slots, T, HV, V, K), float("nan"), device=g.device) if cache else None,
                cidx=g.randperm(slots)[:B].to(torch.int32) if cache else None, varlen=g.v["varlen"])


def _sgdn_ref(A_log, a, dt_bias, q, k, v, b, pool, idx, l2, dsu, cbuf, cidx, varlen=False):
    c = F64 if q.dtype == F64 else F32  # oracle: fp64 inputs; eager baseline: fp32 math like the kernel's
    x = (a.to(c) + dt_bias.to(c))
    g = -torch.exp(A_log.to(c)) * F.softplus(x)  # exact softplus (the kernel switches to x above 20)
    beta = torch.sigmoid(b.to(c))
    B, T, H, K = q.shape
    HV = v.shape[2]
    q, k, v = q.to(c), k.to(c), v.to(c)
    if l2:
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    li = idx.long()
    S = torch.where((li >= 0)[:, None, None, None], pool.to(c)[li.clamp_min(0)], 0.0)
    G = HV // H
    outs, steps = [], []
    for t in range(T):
        qt, kt = q[:, t].repeat_interleave(G, 1) * K ** -0.5, k[:, t].repeat_interleave(G, 1)
        S = S * torch.exp(g[:, t])[..., None, None]
        u = beta[:, t][..., None] * (v[:, t] - torch.einsum("bhvk,bhk->bhv", S, kt))
        S = S + u[..., None] * kt[..., None, :]
        outs.append(torch.einsum("bhvk,bhk->bhv", S, qt))
        steps.append(S)
    o = torch.stack(outs, 1)
    pool_out = pool.to(c).clone()
    if not dsu:
        keep = li >= 0
        pool_out[li[keep]] = S[keep]
    res = [o, pool_out]
    if cbuf is not None:
        res.append(torch.stack(steps, 1))  # [B, T, HV, V, K], compared at the kernel's cache slots
    return tuple(res)


def _sgdn_fn(A_log, a, dt_bias, q, k, v, b, pool, idx, l2, dsu, cbuf, cidx, varlen=False):
    from freetoken.kernel.fla import fused_sigmoid_gating_delta_rule_update
    B_, T_ = q.shape[:2]
    pool = pool.clone()
    cb = cbuf.clone() if cbuf is not None else None
    cu = None
    if varlen:
        # the production layout (layers/linear_attn/gdn.py): [1, total] tokens with cu_seqlens, q/k/v column slices
        # of one fused conv output and a/b 2-D column slices of the projection
        B, T, H, K = q.shape
        HV, V = v.shape[2], v.shape[3]
        n = B * T
        mixed = torch.cat([q.reshape(n, H * K), k.reshape(n, H * K), v.reshape(n, HV * V)], -1)
        qf, kf, vf = torch.split(mixed, [H * K, H * K, HV * V], dim=-1)
        q, k, v = qf.reshape(1, n, H, K), kf.reshape(1, n, H, K), vf.reshape(1, n, HV, V)
        ba = torch.cat([b.reshape(n, HV), a.reshape(n, HV)], -1)
        b, a = torch.split(ba, [HV, HV], dim=-1)
        cu = torch.arange(0, n + 1, T, device=q.device, dtype=torch.int32)
    o = fused_sigmoid_gating_delta_rule_update(A_log, a, dt_bias, 1.0, 20.0, q, k, v, b, pool, idx,
                                               use_qk_l2norm_in_kernel=l2, disable_state_update=dsu, cu_seqlens=cu,
                                               intermediate_states_buffer=cb, intermediate_state_indices=cidx)
    res = [o.reshape(B_, T_, *o.shape[-2:]), pool]
    if cb is not None:
        res.append(cb[cidx.long()])
    return tuple(res)


# ------------------------------------------------------------------------------------------------- ggml quantized GEMM
_GG = {"Q4_0": 2, "Q8_0": 8, "Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_NL": 20, "IQ4_XS": 23}
_GG_SCALES = {2: [(0, 2)], 8: [(0, 2)], 20: [(0, 2)], 23: [(0, 2)], 12: [(0, 2), (2, 4)], 13: [(0, 2), (2, 4)],
              10: [(80, 82), (82, 84)], 14: [(208, 210)], 11: [(108, 110)]}


def _gg_blocks(g, qtype, rows, k, scale=(1e-4, 0.1)):
    """[rows, row_bytes] random ggml blocks: random quants, finite sign-mixed fp16 scales (incl. 0 and subnormal)."""
    import gguf
    bs, tb = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(qtype)]
    nb = rows * (k // bs)
    raw = g.randint(0, 256, (nb, tb), dtype=torch.int32).to(torch.uint8)
    for a, b in _GG_SCALES[qtype]:
        lo, hi = scale
        v = torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * g.rand(nb)) * torch.where(g.rand(nb) < 0.5, -1.0, 1.0)
        v[::97] = 0.0
        v[5::101] = 3e-6
        raw[:, a:b] = v.to(torch.float16).view(torch.uint8).view(nb, 2)
    return raw.reshape(rows, -1)


def _gg_deq(raw, qtype, k):
    import gguf
    import numpy as np
    arr = np.ascontiguousarray(raw.detach().cpu().numpy()).reshape(raw.shape[0], -1)
    out = gguf.quants.dequantize(arr, gguf.GGMLQuantizationType(qtype)).astype(np.float64)
    return torch.from_numpy(out.reshape(raw.shape[0], k)).to(raw.device)


def _ggmm_inputs(g):
    from freetoken.layers.quantization.ggml_types import pad_rows
    M, N, kb = g.d["M"], g.d["N"], g.d["kb"]
    qt = _GG[g.v["qtype"]]
    K = 256 * kb
    too_big(M * K + N * K)
    pad = pad_rows(qt, K)
    w = _gg_blocks(g, qt, N + pad, K)
    if pad:
        w[N:] = 0  # the MMQ tail the loader appends (zero rows)
    return dict(x=g.act(M, K, dtype=g.dt("x")), w=w, N=N, qtype=qt, out=g.v["out"])


def _ggmm_fn(x, w, N, qtype, out):
    from freetoken.kernel import ggml
    wv = w[:N]
    if out:
        buf = torch.full((x.shape[0], N + 3), float("nan"), device=x.device, dtype=x.dtype)
        ggml.mul_mat(wv, qtype, x, out=buf[:, 1:N + 1])  # strided [M, N] view inside a NaN-guarded buffer
        return buf[:, 1:N + 1], buf[:, 0], buf[:, N + 1:]
    return (ggml.mul_mat(wv, qtype, x),)


def _ggmm_ref(x, w, N, qtype, out):
    """fp64 x @ deq(w)^T plus the analytic error budget of ggml's int8 activation path: x is quantized to q8_1 in
    32-value blocks (step d = amax / 127 in fp32, d stored as fp16), so per element |x - x_q| <= d/2 + 127 |d - fp16(d)|.
    The fp16-stored block sums (min terms of K/_1 quants) and fp32 accumulation get a 2^-9 / 8 eps32 share of
    sum |w||x|. Any correct q8_1 GEMM lands inside; a dropped block, wrong scale, row or tail does not."""
    K = x.shape[1]
    wd = _gg_deq(w[:N], qtype, K)
    xd = x.double()
    y = xd @ wd.t()
    xb = xd.view(x.shape[0], K // 32, 32)
    d = xb.abs().amax(-1).float() / 127  # as ggml computes it, in fp32
    d16 = d.to(torch.float16).double()
    dq = (d.double() / 2 + 127 * (d.double() - d16).abs())  # per-block |x - x_q| bound   [M, K/32]
    wa = wd.abs().view(N, K // 32, 32)
    quant = torch.einsum("mb,nb->mn", dq, wa.sum(-1))
    wx = xd.abs() @ wd.abs().t()
    wmax = wa.amax(-1)  # per-block max |w| bounds the min-term weight
    sums = torch.einsum("mb,nb->mn", xb.abs().sum(-1), 2 * wmax)
    bound = quant + 2.0 ** -9 * (wx + sums) + 8 * torch.finfo(F32).eps * wx + 1e-30
    return y, bound


def _ggmm_compare(kr, ref, base, case):
    y, bound = ref.outs
    got = kr.outs[0].double()
    if len(kr.outs) == 3 and not (torch.isnan(kr.outs[1]).all() and torch.isnan(kr.outs[2]).all()):
        raise HarnessFailure("mul_mat(out=view) wrote outside the view", case)
    finfo = torch.finfo(kr.outs[0].dtype)
    representable = y.abs() + bound < finfo.max
    rnd = y.abs() * finfo.eps  # final rounding into the output dtype
    bad = representable & ~((got - y).abs() <= bound + rnd)
    if bool(bad.any()):
        i = bad.nonzero()[0].tolist()
        raise HarnessFailure(f"[{i[0]}, {i[1]}]: kernel={got[i[0], i[1]].item():.8g} fp64={y[i[0], i[1]].item():.8g} "
                             f"err={(got - y)[i[0], i[1]].abs().item():.3g} > q8_1 budget "
                             f"{(bound + rnd)[i[0], i[1]].item():.3g} ({int(bad.sum())} elements)", case)


def _conv_dec_inputs(g):
    B, dim, width = g.d["B"], g.d["dim"], g.v["width"]
    slots = B + 2
    return dict(x=g.act(B, _STEPS, dim, dtype=g.dt("x")), weight=g.randn(dim, width).to(g.dt("x")),
                conv_state=(g.randn(slots, dim, width - 1) * 0.5).to(g.dt("x")),
                idx=g.randperm(slots)[:B].to(torch.int32))


def _conv_dec_ref(x, weight, conv_state, idx):
    ys, sts = [], []
    for b in range(x.shape[0]):
        y, fin = _conv_ref_seq(x[b].t(), weight, conv_state[int(idx[b])])
        ys.append(y.t())
        sts.append(fin)
    return torch.stack(ys).to(x.dtype), torch.stack(sts).to(x.dtype)


def _conv_dec_fn(x, weight, conv_state, idx):
    from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_update
    st = conv_state.clone()
    ys = [causal_conv1d_update(x[:, t], st, weight, None, "silu", conv_state_indices=idx) for t in range(x.shape[1])]
    return torch.stack(ys, 1), st[idx.long()]


def _assign_inputs(g):
    """A slot cache while serving: experts of 3 layers cached, some by this prompt's first layer, and slots set aside."""
    E, L, step = g.d["E"], 3, 50
    slots = E + g.d["spare"]
    ids = (g.rand(g.d["N"], min(g.v["k"], E)) ** 3 * E).clamp_max(E - 1).int()  # low experts get most tokens
    held = torch.full((slots,), -1, dtype=torch.int32, device=g.device)
    taken = (g.rand(slots) < g.v["full"]).nonzero().flatten()[: L * E]
    held[taken] = g.rand(L * E).argsort()[: len(taken)].int()
    usage = torch.where(held >= 0, (g.rand(slots) * step).long() + 1, 0)
    aside = g.rand(slots).argsort()[: min(4, g.d["spare"], E) if g.v["early"] else 0]
    held[aside], usage[aside] = -1, 1 << 40
    return dict(ids=ids, w=g.rand(*ids.shape), held=held, usage=usage, step=step, aside=aside, num_experts=E,
                share=g.v["share"], clamp=g.v["clamp"])


def _assign_run(name, ids, w, held, usage, step, aside, num_experts, share, clamp):
    from types import SimpleNamespace

    from freetoken.moe import offload_kernels
    E, layer, dev = num_experts, 1, ids.device
    ids, held, usage = ids.clone(), held.clone(), usage.clone()
    slot_for_id = torch.full((3 * E,), -1, dtype=torch.int32, device=dev)
    listed = (held >= 0).nonzero().flatten()
    slot_for_id[held[listed].long()] = listed.int()
    plan = lambda: torch.zeros(E, dtype=torch.int32, device=dev)
    cache = SimpleNamespace(
        num_experts=E, slot_for_id=slot_for_id.view(3, E), step=torch.tensor([step], device=dev), evict_slots=plan(),
        src_indices=plan(), num_indices=torch.zeros(1, dtype=torch.int64, device=dev), pool_state=lambda _: (held, usage))
    free = (cache.slot_for_id[layer] < 0).nonzero().flatten()[: len(aside)].int()
    early = (free, aside[: len(free)].int()) if len(free) else None
    costs = (300, 170, 31 * ids.shape[0]) if share else (0, 0, 0)
    routes = getattr(offload_kernels, name)(cache, layer, ids, w if share else None, clamp, 1, costs, None, early)
    n = cache.num_indices
    done = torch.arange(E, device=dev) < n  # the rest of the plan is scratch
    return (ids, cache.slot_for_id, held, usage, cache.step, n, cache.evict_slots * done, cache.src_indices * done,
            *((routes.gpu_w.float(), routes.cpu_ids) if share else ()))


def _assign_fn(**kw):
    return _assign_run("_assign_prefill_kernel", **kw)


def _assign_ref(**kw):
    return _assign_run("_assign_prefill_ops", **kw)


# ------------------------------------------------------------------------------------------------- specs

_XW = ("x", "w")

KERNEL_SPECS: list[KernelSpec] = [
    KernelSpec("rmsnorm", _norm_inputs, _norm_fn, _norm_ref, dims={"N": _ROWS, "H": Dim(1, 8192)},
               variants={"gemma": (False, True), "heads": (False, True)}, mixed={"w": ("fp32", "bf16")},
               layout=_XW, strided="either"),
    KernelSpec("fused_add_rmsnorm", _addnorm_inputs, _addnorm_fn, _addnorm_ref, dims={"N": _ROWS, "H": Dim(1, 8192)},
               variants={"gemma": (False, True)}, mixed={"w": ("fp32", "bf16")}, layout=("x", "residual", "w"),
               strided="either", inplace=("x", "residual")),
    KernelSpec("act_and_mul", _act_inputs, _act_fn, _act_ref, dims={"N": _ROWS, "d": Dim(1, 8192)},
               variants={"act": _ACTS, "out": (False, True)}, layout=("x", "out"), strided="either",
               inplace=("out",)),
    KernelSpec("rope_inplace", _rope_inputs, _rope_fn, _rope_ref,
               dims={"N": _ROWS, "hq": Dim(1, 16), "hk": Dim(1, 8)},
               variants={"head": (64, 128, 256, 80), "neox": (True, False), "full": (True, False)},
               layout=("query", "key", "positions"), strided="either", inplace=("query", "key")),
    KernelSpec("topk_router", _router_inputs, _router_fn, _router_ref, dims={"N": _ROWS, "E": Dim(1, 512)},
               variants={"k": (1, 2, 4, 8, 10), "renorm": (True, False), "kind": ("softmax", "sigmoid")},
               layout=("logits",), strided="either", compare=_router_compare,
               magnitudes=("normal", "large", "const_rows", "outliers", "mixed_rows", "zeros")),
    KernelSpec("shared_gate_sigmoid", _sg_inputs, _sg_fn, _sg_ref, dims={"N": _ROWS, "H": Dim(1, 8192)},
               layout=("h", "w"), strided="either"),
    KernelSpec("shared_gate_mul_add", _sgma_inputs, _sgma_fn, _sgma_ref, dims={"N": _ROWS, "H": Dim(1, 8192)},
               layout=("routed", "shared", "gate"), strided="either"),
    KernelSpec("moe_align_block_size", _align_inputs, _align_fn, _align_ref, dims={"N": Dim(0, 4096), "E": Dim(1, 512)},
               variants={"k": (1, 2, 4, 8), "block": (16, 32, 64, 128)}, layout=("topk_ids",), strided="either",
               compare=_align_compare, magnitudes=("normal",), dtypes=("fp32",)),
    KernelSpec("kv_groups_copy_rows", _copy_rows_inputs, _copy_rows_fn, _copy_rows_ref,
               dims={"N": Dim(1, 3000), "M": Dim(1, 3000), "W": Dim(2, 2048, 2)}, exact=True,
               layout=("src", "src_row", "dst_row", "take"), strided="either", inplace=("dst",)),
    KernelSpec("prefill_assign", _assign_inputs, _assign_fn, _assign_ref,
               dims={"N": Dim(1, 1536), "E": Dim(1, 1024), "spare": Dim(0, 1500)}, exact=True, dtypes=("fp32",), magnitudes=("normal",),
               variants={"k": (1, 4, 8), "full": (0.0, 0.5, 1.0), "early": (False, True), "share": (False, True),
                         "clamp": (False, True)}, layout=("ids", "w"), strided="either"),
    KernelSpec("softmax", _sm_inputs, _sm_fn, _sm_ref, dims={"B": Dim(0, 64), "V": Dim(1, 160000)},
               variants={"temp": (1.0, 0.7, 1e-3, "tensor")}, layout=("logits",), strided="either"),
    KernelSpec("topk_topp_renorm", _renorm_inputs, _renorm_fn, _renorm_ref, dims={"B": Dim(1, 64), "V": Dim(1, 160000)},
               variants={"kind": ("top_k", "top_p")}, layout=("probs",), strided="either", compare=_renorm_compare,
               dtypes=("fp32",), magnitudes=("normal", "large", "const_rows")),
    KernelSpec("fla_l2norm", _l2_inputs, _l2_fn, _l2_ref, dims={"N": _ROWS, "D": Dim(1, 512)}, layout=("x",),
               strided="either"),
    KernelSpec("fla_rms_norm_gated", _gn_inputs, _gn_fn, _gn_ref, dims={"N": _ROWS, "D": Dim(1, 4096)},
               variants={"before": (True, False)}, layout=("x", "z", "w"), strided="either"),
    KernelSpec("gated_delta_rule", _gdn_inputs, _gdn_fn, _gdn_ref,
               dims={"B": Dim(1, 4), "T": Dim(1, 300), "H": Dim(1, 4)},
               variants={"K": (64, 128, 256, 96), "V": (64, 128, 32), "gva": (1, 2), "h0": (False, True),
                         "l2": (False, True), "impl": ("recurrent", "chunk")},
               dtypes=("bf16", "fp16"), layout=("q", "k", "v"), strided="either",
               magnitudes=("normal", "large", "tiny")),
    KernelSpec("causal_conv1d_prefill", _convp_inputs, _convp_fn, _convp_ref,
               dims={"dim": Dim(1, 4096), "nseq": Dim(1, 6), "L": Dim(1, 300)}, variants={"width": (2, 3, 4)},
               layout=("x",), strided="either", inplace=("conv_states",)),
    KernelSpec("ggml_mul_mat", _ggmm_inputs, _ggmm_fn, _ggmm_ref, dims={"M": Dim(1, 300), "N": Dim(1, 700), "kb": Dim(1, 12)},
               variants={"qtype": tuple(_GG), "out": (False, True)}, dtypes=("bf16", "fp16", "fp32"),
               layout=("x",), strided="either", compare=_ggmm_compare, magnitudes=("normal", "large", "tiny", "outliers",
               "mixed_rows", "zeros", "const_rows"),
               notes="llama.cpp MMVQ (small M) and MMQ (large M) paths, judged against fp64 with q8_1's error budget"),
    KernelSpec("gdn_sigmoid_gating_update", _sgdn_inputs, _sgdn_fn, _sgdn_ref,
               dims={"B": Dim(1, 9), "T": Dim(1, 8), "H": Dim(1, 4)},
               variants={"K": (128, 64, 96), "V": (128, 64, 48), "gva": (1, 2), "l2": (True, False),
                         "dsu": (False, True), "cache": (False, True), "pad": (False, True), "varlen": (True, False)},
               dtypes=("bf16", "fp16", "fp32"), layout=("q", "k", "v", "a", "b"), strided="either",
               notes="decode (T=1) and target-verify (T>1, intermediate states, disable_state_update) paths; the whole "
                     "slot pool is compared, so stray writes to other slots or padded rows are caught"),
    KernelSpec("gdn_decode_50_steps", _gdn_dec_inputs, _gdn_dec_fn, _gdn_dec_ref, dims={"B": Dim(1, 8), "H": Dim(1, 4)},
               variants={"K": (128, 64), "V": (128, 64), "gva": (1, 2)}, dtypes=("bf16",),
               magnitudes=("normal",), notes="inference analogue of multi-step training parity"),
    KernelSpec("conv_decode_50_steps", _conv_dec_inputs, _conv_dec_fn, _conv_dec_ref,
               dims={"B": Dim(1, 16), "dim": Dim(1, 4096)}, variants={"width": (2, 3, 4)}, magnitudes=("normal", "large"),
               notes="inference analogue of multi-step training parity"),
]

make_tests(KERNEL_SPECS, globals())
