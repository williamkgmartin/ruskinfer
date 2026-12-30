"""Triton *_and_mul activation kernels (PDL usage modeled on flashinfer).

Optional pure-triton drop-in for
freetoken.kernel.activation.{silu,gelu,gelu_tanh}_and_mul:

    y = act(x[..., :d]) * x[..., d:],   d = x.shape[-1] // 2

Elementwise / memory-bound. Single kernel; the activation kind is a
compile-time constexpr so each variant specializes cleanly. Uses Hopper PDL
(griddepcontrol) like flashinfer's enable_pdl path to close the fixed per-launch
gap that dominates tiny decode graph replays.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.language.extra.cuda import gdc_wait, gdc_launch_dependents

from freetoken.utils.arch import is_rocm, is_sm90_supported


SILU = 0
GELU = 1
GELU_TANH = 2
# SwiGLU-OAI (gpt-oss / MiniMax-M3 "swigluoai"), UNINTERLEAVED halves (gate [:d],
# up [d:], matching this file's *_and_mul layout -- the interleaved gpt-oss bank
# variant lives in triton/mxfp4_moe.py):
#   y = clamp(gate, max=limit) * sigmoid(alpha * gate) * (clamp(up, +-limit) + 1)
SWIGLUOAI = 3
# GLM-5.3 "swiglu_limit": swigluoai's clamped form WITHOUT the (up + 1) bias.
SWIGLU_CLAMP = 4
# Inkling 2: the sigmoid sees the raw gate, softcaps bound the linear gate factor and up:
#   y = alpha * tanh(gate / alpha) * sigmoid(gate) * limit * tanh(up / limit)
SOFTCAP_SWIGLU = 5

_SQRT_2_OVER_PI = 0.7978845608028654  # sqrt(2/pi)
_GELU_C = 0.044715


@functools.cache
def _pdl_supported() -> bool:
    # PDL / griddepcontrol is an sm_90+ (Hopper/Blackwell) feature; pre-Hopper
    # ptxas rejects the intrinsic. The fallback path is exactly where a non-Hopper
    # card (3090 sm_86, 4090/4060 sm_89, A100 sm_80) is most likely, so gate it off.
    return is_sm90_supported()


@triton.jit
def _mul_sigmoid(x, z):
    """x * sigmoid(z), written with exp(-|z|): 1 + exp(-z) overflows fp32 for z < -88.7, which would round the
    result to zero while it is still a normal number. exp(-|z|) goes subnormal at the same point, so the result is
    returned as two normal factors (the second is exactly 1 for z >= -80). The caller multiplies the first by its other
    operands before it applies the second: x * sigmoid(z) alone can underflow where its product with ``up`` does not."""
    az = tl.abs(z)
    b = tl.minimum(az, 80.0)
    e1 = libdevice.exp(-b)
    e2 = libdevice.exp(b - az)
    tail = tl.where(z < 0, e2, 1.0)
    x = tl.where(tail == 0.0, x * 0.0, x)  # the product is 0 whatever ``up`` is: keep x * up from overflowing to inf * 0
    return tl.div_rn(tl.where(z < 0, x * e1, x), 1.0 + e1 * e2), tail


@triton.jit
def _gelu_tanh(x):
    """0.5 x (1 + tanh(y)) == x * sigmoid(z), z = 2 y = 2 sqrt(2 / pi) (x + 0.044715 x^3), which does not cancel for
    x << 0. The sigmoid turns an absolute error in z into a relative one, so z is carried as an unevaluated fp32 pair
    (z, zl) and zl is applied to first order: sigmoid(z + zl) = sigmoid(z) (1 + sigmoid(-z) zl).
    Returned as two factors, like _mul_sigmoid."""
    q = x * x
    ql = tl.fma(x, x, -q)
    s = 1.0 + 0.044714998453855515 * q  # fp32(0.044715); the rest of the constant is 1.546e-09
    bb = s - 1.0
    # The rounding error of s: a TwoSum whose product goes through an explicit FMA. Naming the product (t) and using
    # t - bb would let LLVM contract that into the same FMA, which then counts the error of t twice.
    sl = (1.0 - (s - bb)) + tl.fma(0.044714998453855515, q, -bb)
    sl = sl + (0.044714998453855515 * ql + 1.5461444832776117e-09 * q)
    m = 1.5957691669464111 * x
    ml = tl.fma(1.5957691669464111, x, -m) + -4.534068032135963e-08 * x
    z = m * s
    zl = tl.fma(m, s, -z) + m * sl + ml * s
    act, tail = _mul_sigmoid(x, z)
    s1, s2 = _mul_sigmoid(1.0, -z)
    # beyond |z| = 256 the result is 0 or x, and huge or infinite x would make the correction NaN
    return act + tl.where(tl.abs(z) < 256.0, act * (s1 * s2) * zl, 0.0), tail


@triton.jit
def _gelu(x):
    """0.5 x (1 + erf(z)) == 0.5 x erfc(a), a = -x / sqrt(2), which does not cancel for x << 0. erfc amplifies the
    rounding of ``a`` by about 2 a^2, so the rounding error r is recovered with an FMA and put back to first order:
    erfc(a + r) = erfc(a) - 2 / sqrt(pi) exp(-a^2) r. Where nothing cancels, 1 + erf is the more accurate form.

    Below x = -10 it is -exp(-x^2 / 2) / sqrt(2 pi) times the asymptotic series of erfc (first omitted term 1e-8), so that
    the exponential can be split: erfc goes subnormal near x = -13, where the product with ``up`` can still be a normal
    number. h is x rounded to 1/16, which makes h^2 / 2 exact. Returned as two factors, like _mul_sigmoid."""
    a = -x * 0.7071067690849304  # fp32(1 / sqrt(2)); the rest of the constant is 1.21e-8
    r = tl.fma(-x, 0.7071067690849304, -a) - x * 1.2101617152815436e-08
    r = tl.where(tl.abs(a) < 16.0, r, 0.0)  # erfc is 0 or 2 beyond; also keeps x = inf from becoming NaN
    tail = libdevice.erfc(a) - 1.1283791670955126 * libdevice.exp(-a * a) * r
    near = 0.5 * x * tl.where(x > -0.5, 1.0 + libdevice.erf(-a), tail)
    c = tl.minimum(tl.maximum(x, -64.0), -10.0)  # exp(-64^2 / 2) is 0 whatever ``up`` is
    h = tl.floor(c * 16.0 + 0.5) * 0.0625
    e = 0.5 * h * h
    b = tl.minimum(e, 80.0)
    u = 1.0 / (c * c)
    series = 1.0 + u * (-1.0 + u * (3.0 + u * (-15.0 + u * (105.0 - 945.0 * u))))
    far = -0.3989422804014327 * series * libdevice.exp(-0.5 * (c - h) * (c + h)) * libdevice.exp(-b)
    return tl.where(x < -10.0, far, near), tl.where(x < -10.0, libdevice.exp(b - e), 1.0)


@triton.jit
def _act_and_mul_kernel(
    out_ptr,
    x_ptr,
    d,
    alpha,
    limit,
    ACT: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # One program handles a contiguous BLOCK_D chunk of one output row.
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < d

    # Input row stride is 2*d; gate is [:d], up is [d:].
    x_row = x_ptr + row * (2 * d)
    # PDL (Hopper griddepcontrol): wait for the producer kernel's writes to be
    # visible before loading, then signal the next launch may begin its prologue
    # once all reads are issued.
    if ENABLE_PDL:
        gdc_wait()
    gate = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_row + d + cols, mask=mask, other=0.0).to(tl.float32)
    if ENABLE_PDL:
        gdc_launch_dependents()

    # Accurate exp and correctly rounded division throughout: ex2.approx / tanh.approx (and exp(x) as
    # ex2(x * log2 e), whose rounded argument costs |x| * eps relatively) were up to 10x less accurate than eager
    # PyTorch, and this kernel is memory-bound, so exactness is free.
    if ACT == 0:  # SILU: x * sigmoid(x)
        act, tail = _mul_sigmoid(gate, gate)
        y = act * up * tail
    elif ACT == 2:  # GELU_TANH
        act, tail = _gelu_tanh(gate)
        y = act * up * tail
    elif ACT == 3:  # SWIGLUOAI: clamped gate/up, sigmoid(alpha*gate), (up + 1) bias
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
        act, tail = _mul_sigmoid(gate, gate * alpha)
        y = act * (up + 1.0) * tail
    elif ACT == 4:  # SWIGLU_CLAMP (GLM-5.3): swigluoai without the (up + 1) bias
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
        act, tail = _mul_sigmoid(gate, gate * alpha)
        y = act * up * tail
    elif ACT == 5:  # SOFTCAP_SWIGLU (Inkling 2): alpha / limit are the gate / up softcaps
        act, tail = _mul_sigmoid(alpha * libdevice.tanh(gate / alpha), gate)
        y = act * (limit * libdevice.tanh(up / limit)) * tail
    else:  # GELU (erf)
        act, tail = _gelu(gate)
        y = act * up * tail
    out_row = out_ptr + row * d
    tl.store(out_row + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def _act_and_mul(
    kind: int,
    x: torch.Tensor,
    out: torch.Tensor | None,
    alpha: float = 0.0,
    limit: float = 0.0,
):
    assert x.is_cuda and x.is_contiguous()
    d = x.shape[-1] // 2
    out_shape = x.shape[:-1] + (d,)
    if out is not None and not out.is_contiguous():
        # the kernel writes row * d: a strided ``out`` would be over-run (and reshape would silently copy it)
        return out.copy_(_act_and_mul(kind, x, None, alpha, limit))
    if out is None:
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    x2 = x.reshape(-1, x.shape[-1])
    o2 = out.reshape(-1, d)
    M = x2.shape[0]
    grid = lambda meta: (M, triton.cdiv(d, meta["BLOCK_D"]))
    pdl = _pdl_supported()
    # Fixed via H100 sweep (72-config grid; 512/w4/s3 within 11% everywhere,
    # 1024/w4/s2 best at rows>=4096).
    block_d = min(triton.next_power_of_2(d), 1024 if M >= 4096 else 512)
    num_stages = 2 if block_d == 1024 else 3
    _act_and_mul_kernel[grid](
        o2, x2, d, alpha, limit, ACT=kind, ENABLE_PDL=pdl,
        BLOCK_D=block_d, num_warps=4, num_stages=num_stages,
        **({} if is_rocm() else {"launch_pdl": pdl}),
    )
    return out


def silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    return _act_and_mul(SILU, x, out)


def gelu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    return _act_and_mul(GELU, x, out)


def gelu_tanh_and_mul(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    return _act_and_mul(GELU_TANH, x, out)


def swigluoai_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor:
    """SwiGLU-OAI over UNINTERLEAVED halves (gate ``x[..., :d]``, up ``x[..., d:]``):
    ``clamp(gate, max=limit) * sigmoid(alpha * gate) * (clamp(up, +-limit) + 1)``.
    Same math as gpt-oss's interleaved ``gpt_oss_swiglu_kernel``; this layout matches
    the [gate; up] halves the NVFP4 expert banks and merged gate_up projections use."""
    return _act_and_mul(SWIGLUOAI, x, out, alpha=alpha, limit=limit)


def swiglu_clamp_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    alpha: float = 1.0,
    limit: float = 10.0,
) -> torch.Tensor:
    """GLM-5.3 clamped SwiGLU over UNINTERLEAVED halves: ``clamp(gate, max=limit) * sigmoid(alpha * gate) * clamp(up, +-limit)``."""
    return _act_and_mul(SWIGLU_CLAMP, x, out, alpha=alpha, limit=limit)


def softcap_swiglu_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Inkling 2 softcapped SwiGLU over UNINTERLEAVED halves:
    ``gate_cap * tanh(gate / gate_cap) * sigmoid(gate) * up_cap * tanh(up / up_cap)``."""
    return _act_and_mul(SOFTCAP_SWIGLU, x, out, alpha=gate_cap, limit=up_cap)


__all__ = [
    "silu_and_mul",
    "gelu_and_mul",
    "gelu_tanh_and_mul",
    "swigluoai_and_mul",
    "swiglu_clamp_and_mul",
    "softcap_swiglu_and_mul",
]
