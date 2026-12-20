"""Mutation self-test for the kernel harness: does it actually catch kernel bugs?

A passing KERNEL_SPECS run only means something if the harness detects the bug classes it claims to. Each mutant
below plants one realistic GPU-kernel defect into a correct reference RMSNorm, and the property named next to it must
fail on it; the unmutated implementation must pass every property. When you add a check to the harness, add the
mutant that motivates it here, and when you loosen anything, this file says what you gave up.

Vendored with kernel_harness.py (keep the copies byte-identical across ruskin and ruskinfer).
"""
from __future__ import annotations

import pytest
import torch

pytest.importorskip("hypothesis")

import kernel_harness as kh  # noqa: E402
from kernel_harness import Dim, KernelSpec  # noqa: E402

pytestmark = pytest.mark.gpu  # every property drives CUDA kernels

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
    """Run-to-run nondeterminism: the sum of squares is accumulated in an order decided at run time (atomics /
    scheduling). Each order is a correct fp32 reduction, so every single run honours the contract; only comparing
    two identical runs bitwise exposes it."""
    xf = x.float()
    perm = torch.randperm(x.shape[-1], device=x.device)  # unseeded: differs between the two identical runs
    ss = torch.zeros(x.shape[:-1], dtype=torch.float32, device=x.device)
    for c in range(0, x.shape[-1], 64):
        ss = ss + xf[..., perm[c:c + 64]].pow(2).sum(-1)
    r = torch.rsqrt(ss[..., None] / x.shape[-1] + 1e-6)
    return (xf * r * w.float()).to(x.dtype)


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
                      dtypes=dtypes, **kw)


def _determinism(s):  # every property runs the kernel twice; boundary is the cheapest
    kh.prop_boundary(s)


# (name, implementation, property that must catch it, spec overrides, failure text that proves it was caught for the
# right reason -- a mutant "caught" because it crashed would say nothing about the check it is meant to exercise)
MUTANTS = [
    ("stride_blind", stride_blind, kh.prop_layout, {}, ("exceed the", "non-finite", "produced nan")),
    ("drops_tail", drops_tail, kh.prop_boundary, {}, ("exceed the",)),
    ("odd_off_by_one", odd_off_by_one, kh.prop_boundary, {}, ("exceed the",)),
    ("big_shape_path", big_shape_path, kh.prop_boundary, {}, ("exceed the",)),
    ("low_prec", low_prec, kh.prop_extremes, {"dtypes": ("fp16",)}, ("exceed the", "produced inf",
                                                                    "produced nan", "produced -inf")),
    ("racy", racy, _determinism, {"dtypes": ("fp32",)}, ("differs bitwise between two identical runs",)),
    ("uninit_tail", uninit_tail, kh.prop_boundary, {}, ("produced nan", "differs bitwise")),
    ("mutates_input", mutates_input, kh.prop_boundary, {}, ("mutated input",)),
    ("writes_guard", writes_guard, kh.prop_layout, {}, ("guard",)),
    ("wrong_backward", wrong_backward, kh.prop_boundary, {"grads": ("x", "w")}, ("grad[x]",)),
    ("biased", biased, kh.prop_training, {"grads": ("x", "w"), "train": True, "dtypes": ("fp32",)},
     ("drift", "exceed the")),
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


# The H=1 corner case is the old rule's known false positive: dx = r g (1 - x^2 r^2) cancels catastrophically in any
# fp32 evaluation. The contract bound propagates that cancellation (absolute error ~ eps32 |r g|), so the control must
# pass every property; a regression here means the bound engine got tighter than arithmetic allows.
@pytest.mark.parametrize("prop", [kh.prop_boundary, kh.prop_layout, kh.prop_extremes, kh.prop_training],
                         ids=lambda p: p.__name__)
def test_correct_autograd_passes(prop):
    prop(spec("good_ad", good_ad, grads=("x", "w"), train=True))
