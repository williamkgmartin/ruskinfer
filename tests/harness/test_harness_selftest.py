"""Mutation self-test for the kernel harness: does it actually catch kernel bugs?

A passing KERNEL_SPECS run only means something if the harness detects the bug classes it claims to. Each mutant
below plants one realistic GPU-kernel defect into a correct reference RMSNorm, and the property named next to it must
fail on it; the unmutated implementation must pass every property. When you add a check to the harness, add the
mutant that motivates it here, and when you loosen anything, this file says what you gave up.

Vendored with kernel_harness.py (keep the copies byte-identical across ruskin and ruskin-infer).
"""
from __future__ import annotations

import pytest
import torch

import kernel_harness as kh
from kernel_harness import Dim, KernelSpec

F32 = torch.float32


def ref(x, w):
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w).to(x.dtype)


def good(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)


# ------------------------------------------------------------------------------------------------ forward mutants
def stride_blind(x, w):
    """Reads the storage as if the input were contiguous (ignores the row stride)."""
    xc = torch.as_strided(x, x.shape, (x.shape[-1], 1), x.storage_offset()) if x.dim() == 2 else x
    return good(xc, w)


def drops_tail(x, w):
    """Missing mask on the last partial block: the tail element of a non-multiple-of-64 row is never written."""
    y = good(x, w)
    if y.shape[-1] > 1 and y.shape[-1] % 64:
        y[..., -1] = 0
    return y


def odd_off_by_one(x, w):
    """Off-by-one that only shows on odd widths (primes): the last column reuses its neighbour's weight."""
    if x.shape[-1] % 2 and x.shape[-1] > 1:
        w = torch.cat([w[:-1], w[-2:-1]])
    return good(x, w)


def big_shape_path(x, w):
    """A separate code path for wide rows (H >= 1024) that forgets the weight."""
    return good(x, torch.ones_like(w)) if x.shape[-1] >= 1024 else good(x, w)


def low_prec(x, w):
    """Accumulates the sum of squares in the input dtype, sequentially in chunks."""
    acc = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
    for c in range(0, x.shape[-1], 16):
        acc = acc + x[..., c:c + 16].pow(2).sum(-1).to(x.dtype)
    return (x.float() * torch.rsqrt(acc.float()[..., None] / x.shape[-1] + 1e-6) * w.float()).to(x.dtype)


def racy(x, w):
    """Run-to-run nondeterminism (reduction order decided by atomics / scheduling)."""
    y = good(x, w)
    flip = torch.rand(y.shape, device=y.device) < 0.5  # unseeded: differs between the two identical runs
    return torch.where(flip, y, torch.nextafter(y, torch.full_like(y, float("inf"))))


def uninit_tail(x, w):
    """Returns a buffer whose last row was never written (grid one block short)."""
    y = good(x, w)
    out = torch.empty_like(y)
    if y.shape[0] > 1:
        out[:-1] = y[:-1]
    else:
        out.copy_(y)
    return out


def mutates_input(x, w):
    """Normalises in place, clobbering the caller's input."""
    y = good(x, w)
    x.copy_(y)
    return y.clone()


def writes_guard(x, w):
    """Writes one element past the end of its input view (an unmasked store)."""
    y = good(x, w)
    if x.numel():
        end = x.storage_offset() + sum((n - 1) * s for n, s in zip(x.shape, x.stride())) + 1
        if end < x.untyped_storage().nbytes() // x.element_size():
            torch.as_strided(x, (1,), (1,), end).fill_(0)
    return y


# ----------------------------------------------------------------------------------------------- autograd mutants
class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.bad = False
        xf, wf = x.float(), w.float()
        r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
        ctx.save_for_backward(xf, wf, r)
        ctx.dt = (x.dtype, w.dtype)
        return (xf * r * wf).to(x.dtype)

    @staticmethod
    def backward(ctx, gy):
        xf, wf, r = ctx.saved_tensors
        g = gy.float() * wf
        gx = r * g
        if not ctx.bad:  # the mean-correction term a buggy backward forgets
            gx = gx - xf * r.pow(3) * (g * xf).mean(-1, keepdim=True)
        gw = (gy.float() * xf * r).reshape(-1, xf.shape[-1]).sum(0)
        return gx.to(ctx.dt[0]), gw.to(ctx.dt[1])


class _RMSBad(_RMS):
    @staticmethod
    def forward(ctx, x, w):
        y = _RMS.forward(ctx, x, w)
        ctx.bad = True
        return y


def good_ad(x, w):
    return _RMS.apply(x, w)


def wrong_backward(x, w):
    return _RMSBad.apply(x, w)


def biased(x, w):
    """A systematic 1-ulp-ish bias (rounds every result toward zero): invisible in one call, compounds in training."""
    y = _RMS.apply(x, w)
    return y - y.detach() * (2.0 ** -9 if y.dtype != F32 else 2.0 ** -20)


# ------------------------------------------------------------------------------------------------------------ specs
def inputs(g):
    N, H = g.d["N"], g.d["H"]
    return dict(x=g.act(N, H, dtype=g.dt("x")), w=g.weight(H, dtype=g.dt("w"), center=1.0, spread=0.2))


def spec(name, fn, dtypes=("bf16", "fp16", "fp32"), **kw):
    return KernelSpec(name, inputs, fn, ref, dims={"N": Dim(1, 512), "H": Dim(1, 4096)}, layout=("x",),
                      accum=(F32, "H"), dtypes=dtypes, **kw)


def _determinism(s):  # every property runs the kernel twice; boundary is the cheapest
    kh.prop_boundary(s)


# (name, implementation, property that must catch it, spec overrides, failure text that proves it was caught for the
# right reason -- a mutant "caught" because it crashed would say nothing about the check it is meant to exercise)
MUTANTS = [
    ("stride_blind", stride_blind, kh.prop_layout, {}, ("rows exceed tolerance", "non-finite", "produced nan")),
    ("drops_tail", drops_tail, kh.prop_boundary, {}, ("rows exceed tolerance",)),
    ("odd_off_by_one", odd_off_by_one, kh.prop_boundary, {}, ("rows exceed tolerance",)),
    ("big_shape_path", big_shape_path, kh.prop_boundary, {}, ("rows exceed tolerance",)),
    ("low_prec", low_prec, kh.prop_extremes, {"dtypes": ("fp16",)}, ("rows exceed tolerance", "produced inf",
                                                                    "produced nan", "produced -inf")),
    ("racy", racy, _determinism, {}, ("differs bitwise between two identical runs",)),
    ("uninit_tail", uninit_tail, kh.prop_boundary, {}, ("produced nan", "differs bitwise")),
    ("mutates_input", mutates_input, kh.prop_boundary, {}, ("mutated input",)),
    ("writes_guard", writes_guard, kh.prop_layout, {}, ("guard",)),
    ("wrong_backward", wrong_backward, kh.prop_boundary, {"grads": ("x", "w")}, ("grad[x]",)),
    ("biased", biased, kh.prop_training, {"grads": ("x", "w"), "train": True, "dtypes": ("fp32",)},
     ("drift", "rows exceed tolerance")),
]


def _messages(e):
    out = [str(e)]
    for sub in getattr(e, "exceptions", ()):  # hypothesis may report several distinct failures as a group
        out += _messages(sub)
    return out


@pytest.mark.parametrize("name,fn,prop,kw,why", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_is_caught(name, fn, prop, kw, why):
    s = spec(name, fn, **kw)
    with pytest.raises(BaseException) as ei:
        prop(s)
    msgs = _messages(ei.value)
    assert any("kernel raised" not in m and any(w in m for w in why) for m in msgs), \
        f"{name} was not caught for the expected reason {why}: {[m[:300] for m in msgs]}"


@pytest.mark.parametrize("prop", [kh.prop_boundary, kh.prop_layout, kh.prop_extremes], ids=lambda p: p.__name__)
def test_correct_forward_passes(prop):
    prop(spec("good", good))


_ILL_CONDITIONED = pytest.mark.xfail(strict=True, reason=(
    "known false positive of the acceptance rule, kept visible on purpose: at H=1 (always run as a corner case) "
    "dx = r g (1 - x^2 r^2) with x^2 r^2 ~ 1. The *problem* is well conditioned (the half-ulp perturbed oracle moves "
    "by ~1e-7 relative), but every fp32 evaluation of this formula, eager PyTorch's included, cancels catastrophically "
    "and loses ~eps32*|g| absolutely. Which of two such evaluations lands closer is rounding luck; this one lands "
    "~2.5x eager. strict: once the rule (or this control) changes so that it passes, XPASS fails and this marker "
    "must go."))


@pytest.mark.parametrize("prop", [pytest.param(kh.prop_boundary, marks=_ILL_CONDITIONED), kh.prop_training],
                         ids=["prop_boundary", "prop_training"])
def test_correct_autograd_passes(prop):
    prop(spec("good_ad", good_ad, grads=("x", "w"), train=True))
