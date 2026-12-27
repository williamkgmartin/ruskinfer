"""Precision contracts: a computed error bound for every element of a kernel's output (shared by ruskin and ruskinfer).

VENDORED with kernel_harness.py: kept byte-identical in ``ruskin/tests/harness/`` and ``ruskinfer/tests/harness/``.

A :class:`Contract` states how a kernel is allowed to compute: the dtype of its elementwise arithmetic (``compute``),
the dtype its sums and dot products accumulate in (``accum``), the precision matmul operands are rounded to before
multiplying (``dot_inputs``: tf32 / bf16 tensor cores), how accurate its elementary functions are (``fn_ulps``) and
whether it may flush subnormals (``ftz``). Intermediates a kernel deliberately stores below ``compute`` precision are
marked in the reference with :func:`store` and listed in ``Contract.decisions``: those are design choices, recorded
where a reviewer sees them.

The reference is run once in fp64 on :class:`ErrTensor` values. Every op propagates a rigorous bound on how far a
contract-conforming implementation can be from the exact value (running error analysis):

* exact ops (views, indexing, neg, abs, max/min, clamp, comparisons-as-selection) pass the bound through;
* each arithmetic op adds its input bounds through the op (first order is not assumed: ``f(x +- e)`` is evaluated, so
  propagation is exact for monotone functions and covers known interior extrema of the others) plus its own rounding
  ``u|y| + eta`` (``u`` = unit roundoff of ``compute``, ``eta`` = half the smallest subnormal, or the smallest normal
  under ``ftz``);
* elementary functions add ``fn_ulps`` ulps; correctly rounded ones (sqrt, division) half an ulp;
* an ``n``-term sum or dot product adds ``gamma(n) * sum|terms|`` with ``gamma(n) = min(n - 1, lam * sqrt(n)) * u_acc``:
  the worst case for any summation order up to ``lam**2`` terms, and beyond that the probabilistic bound of Higham &
  Mary (2019), which a sum with independent rounding errors exceeds with probability below ``2 exp(-lam**2 / 2)``
  (``lam = 8``: ~1e-14). Matmuls also add the rounding of their operands to ``dot_inputs``.

Gradients come out bounded too: autograd runs on the ErrTensors, so the bound follows the backward formula autograd
(or the reference's own ``autograd.Function``) uses. Branches (``where``, comparisons, sort order) follow the exact
value; a kernel that lands on the other side of a discontinuity is outside first-order analysis, which is why specs
with discontinuous semantics keep their own ``compare``.

Ops without a rule raise: a bound is never silently dropped.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import torch
from torch.utils import _pytree as pytree

aten = torch.ops.aten
F64 = torch.float64
_INF = float("inf")


def unit_roundoff(dt: torch.dtype) -> float:
    if dt in (torch.float8_e4m3fn, torch.float8_e5m2):
        return 2.0 ** -4 if dt == torch.float8_e4m3fn else 2.0 ** -3
    return torch.finfo(dt).eps / 2


def underflow(dt: torch.dtype) -> float:
    """Half the smallest subnormal: the absolute rounding error near zero."""
    fi = torch.finfo(dt)
    return fi.smallest_normal * fi.eps / 2


TF32 = "tf32"  # pseudo-dtype for Contract.dot_inputs: 10 explicit mantissa bits
_U_TF32 = 2.0 ** -11


@dataclass(frozen=True)
class Contract:
    compute: torch.dtype = torch.float32  # elementwise arithmetic and intermediates
    accum: torch.dtype = torch.float32  # sums, dot products, scans
    dot_inputs: object = None  # matmul operands rounded to this first (TF32, torch.bfloat16, ...); None = exact
    fn_ulps: float = 2.0  # exp, log, tanh, sigmoid, erf, ...: error in ulps of ``compute``
    ftz: bool = False  # subnormals may be flushed to zero
    # Gradual underflow is not preserved through reordered arithmetic: an implementation that multiplies in another
    # order underflows at another point, and a later factor amplifies that by an amount no single-order analysis
    # bounds. With this set, outputs may also differ by the smallest normal number of ``compute`` (absolute).
    subnormal_floor: bool = True
    lam: float = 8.0  # probabilistic reduction bound parameter (see module docstring)
    decisions: tuple = ()  # lossy design choices this contract encodes (each a sentence; see ``store``)


class _Resolved:
    def __init__(self, c: Contract):
        self.contract = c
        u64 = unit_roundoff(F64)
        self.u = unit_roundoff(c.compute) + u64
        self.eta = (torch.finfo(c.compute).smallest_normal if c.ftz else underflow(c.compute))
        self.ua = unit_roundoff(c.accum) + u64
        self.etaa = (torch.finfo(c.accum).smallest_normal if c.ftz else underflow(c.accum))
        self.ud = 0.0 if c.dot_inputs is None else (_U_TF32 if c.dot_inputs == TF32 else unit_roundoff(c.dot_inputs))
        self.fn = c.fn_ulps * 2 * unit_roundoff(c.compute)
        self.lam = c.lam

    def gamma(self, n):
        """Relative accumulation bound of an n-term sum (n: int or tensor)."""
        if isinstance(n, torch.Tensor):
            n = n.to(F64).clamp_min(1)
            return torch.minimum(n - 1, self.lam * n.sqrt()) * self.ua
        n = max(int(n), 1)
        return min(n - 1, self.lam * math.sqrt(n)) * self.ua

    def loc(self, y):
        """Rounding of one compute-dtype result."""
        return self.u * y.abs() + self.eta


_STACK: list = []  # module-global, not a contextvar: autograd runs backward ops on its own worker threads


@contextlib.contextmanager
def contract(c: Contract):
    _STACK.append(_Resolved(c))
    try:
        yield
    finally:
        _STACK.pop()


def _round(x, dtype):
    if isinstance(x, ErrTensor):
        v = x.val
        return ErrTensor(v, x.err + unit_roundoff(dtype) * v.abs() + underflow(dtype))
    if isinstance(x, torch.Tensor) and x.is_floating_point() and torch.finfo(x.dtype).eps < torch.finfo(dtype).eps:
        return x.to(dtype).to(x.dtype)
    return x


class _Store(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dtype, grad_dtype):
        ctx.grad_dtype = grad_dtype
        return _round(x, dtype) if dtype is not None else x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return (_round(g, ctx.grad_dtype) if ctx.grad_dtype is not None else g), None, None


def store(x, dtype: torch.dtype):
    """Mark a deliberate rounding of ``x`` to ``dtype`` (an intermediate the kernel stores in lower precision).

    On an ErrTensor this adds the rounding to the bound (the value stays exact); on a plain tensor of higher precision
    it rounds, so the same reference describes eager implementations too. Gradients pass through unchanged."""
    return _Store.apply(x, dtype, None)


def store_grad(x, dtype: torch.dtype):
    """Identity forward; the gradient flowing back through ``x`` is rounded to ``dtype`` (a backward pass that stores
    an upstream gradient in lower precision before using it)."""
    return _Store.apply(x, None, dtype)


def dtype_of(x) -> torch.dtype:
    """The dtype the kernel saw for input ``x``: references run on fp64 ErrTensors (or compute-dtype copies) that
    remember it."""
    return getattr(x, "orig_dtype", None) or x.dtype


def remember_dtype(t, dtype):
    if isinstance(t, torch.Tensor) and dtype is not None:
        t.orig_dtype = dtype
    return t


# ----------------------------------------------------------------------------------------------------------- tensor


class ErrTensor(torch.Tensor):
    """An fp64 value with an elementwise bound on a contract-conforming implementation's distance from it."""

    @staticmethod
    def __new__(cls, val, err, requires_grad=False):
        return torch.Tensor._make_wrapper_subclass(
            cls, val.shape, strides=val.stride(), storage_offset=val.storage_offset(), dtype=val.dtype,
            device=val.device, layout=val.layout, requires_grad=requires_grad)

    def __init__(self, val, err, requires_grad=False):
        if err.shape != val.shape:
            err = err.expand(val.shape)
        self.val, self.err = val, err

    __torch_function__ = torch._C._disabled_torch_function_impl

    def __repr__(self):
        return f"ErrTensor(val={self.val!r}, err={self.err!r})"

    def __tensor_flatten__(self):
        return ["val", "err"], None

    @staticmethod
    def __tensor_unflatten__(inner, meta, outer_size, outer_stride):
        return ErrTensor(inner["val"], inner["err"])

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        return _dispatch(func, args, kwargs or {})


def wrap(x: torch.Tensor, requires_grad=False) -> "ErrTensor":
    """An exact fp64 input (the values handed to the kernel are known exactly); remembers ``x``'s dtype."""
    v = x.detach().to(F64)
    return remember_dtype(ErrTensor(v, torch.zeros_like(v), requires_grad=requires_grad), dtype_of(x))


def split(x):
    """(value, bound) of an ErrTensor; (value, None) of anything else."""
    if isinstance(x, ErrTensor):
        return x.val, x.err
    return x, None


# ----------------------------------------------------------------------------------------------------------- helpers


def _V(x):
    if isinstance(x, ErrTensor):
        return x.val
    if isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != F64:
        return x.to(F64)
    return x


def _E(x, c):
    """Bound of an operand: ErrTensor -> err; plain tensor -> 0 (exact); Python number -> its rounding to compute."""
    if isinstance(x, ErrTensor):
        return x.err
    if isinstance(x, torch.Tensor):
        return torch.zeros((), dtype=F64, device=x.device)
    if isinstance(x, bool) or isinstance(x, int):
        return 0.0
    if isinstance(x, float):
        if not math.isfinite(x):
            return 0.0
        return abs(float(torch.tensor(x, dtype=c.contract.compute).double()) - x)
    raise TypeError(type(x))


def _abs(x):
    return x.abs() if isinstance(x, torch.Tensor) else abs(x)


def _out(v, e):
    if not isinstance(e, torch.Tensor):
        e = torch.full_like(v, float(e))
    e = torch.nan_to_num(e.to(F64), nan=_INF, posinf=_INF)
    if e.shape != v.shape:
        e = e.expand(v.shape)
    return ErrTensor(v, e.clone() if e.stride() != v.stride() and v.is_contiguous() else e)


def _reduced_n(x, dim):
    if dim is None or (isinstance(dim, (list, tuple)) and len(dim) == 0):
        return x.numel()
    dims = [dim] if isinstance(dim, int) else list(dim)
    return math.prod(x.shape[d] for d in dims) if x.dim() else 1


def _keep(t, dim, keepdim, x):
    """Re-insert reduced dims of ``t`` (reduced without keepdim) so it broadcasts against ``x``."""
    if keepdim or dim is None:
        return t if dim is not None else t.reshape([1] * x.dim())
    dims = sorted(d % x.dim() for d in ([dim] if isinstance(dim, int) else dim))
    for d in dims:
        t = t.unsqueeze(d)
    return t


# ----------------------------------------------------------------------------------------------------------- rules

_RULES: dict = {}


def _rule(*ops):
    def deco(f):
        for op in ops:
            _RULES[op] = f
        return f
    return deco


_STRUCT = {aten.view, aten._unsafe_view, aten.permute, aten.transpose, aten.t, aten.expand, aten.slice, aten.select,
           aten.unsqueeze, aten.squeeze, aten.clone, aten.detach, aten.alias, aten.as_strided, aten.cat, aten.stack,
           aten.split, aten.split_with_sizes, aten.unbind, aten.chunk, aten.narrow, aten.index, aten.index_select,
           aten.gather, aten.flip, aten.repeat, aten.roll, aten.diagonal, aten.unfold, aten._reshape_alias,
           aten.slice_scatter, aten.select_scatter, aten.where, aten.lift_fresh, aten.expand_copy, aten.view_copy,
           aten.permute_copy, aten.transpose_copy, aten.unsqueeze_copy, aten.squeeze_copy, aten.t_copy, aten.tril,
           aten.triu, aten.repeat_interleave, aten.diag_embed, aten.masked_select, aten.take_along_dim, aten.movedim,
           aten.pixel_shuffle, aten.index_put, aten.slice_backward, aten.select_backward, aten.diagonal_backward,
           aten.unfold_backward, aten.narrow_copy, aten.flatten, aten.unflatten, aten.split_copy, aten.unbind_copy,
           aten.alias_copy, aten.detach_copy, aten.slice_copy, aten.select_copy, aten.as_strided_copy,
           aten.as_strided_scatter, aten.diagonal_scatter}

_DISCRETE = {aten.eq, aten.ne, aten.lt, aten.le, aten.gt, aten.ge, aten.isnan, aten.isinf, aten.isfinite,
             aten.isposinf, aten.isneginf, aten.argmax, aten.argmin, aten.sign, aten.logical_not, aten.logical_and,
             aten.logical_or, aten.logical_xor, aten.any, aten.all, aten.nonzero, aten._local_scalar_dense,
             aten.equal, aten.is_same_size, aten.searchsorted, aten.bucketize, aten.floor, aten.ceil, aten.round,
             aten.trunc, aten.signbit, aten.argsort, aten.count_nonzero, aten.is_nonzero, aten.nonzero_static,
             aten.sym_size, aten.sym_stride, aten.sym_numel, aten.sym_storage_offset, aten.floor_divide,
             aten.remainder, aten.bitwise_and, aten.bitwise_or, aten.bitwise_not, aten.bitwise_xor}

_NEW = {aten.zeros_like, aten.ones_like, aten.empty_like, aten.full_like, aten.new_zeros, aten.new_ones,
        aten.new_full, aten.new_empty, aten.new_empty_strided, aten.rand_like, aten.randn_like, aten.empty_strided,
        aten.scalar_tensor}


def _plain_args(args, kwargs, err=False):
    def f(x):
        if isinstance(x, ErrTensor):
            return x.err if err else x.val
        if err and isinstance(x, torch.Tensor) and x.is_floating_point():
            return torch.zeros(x.shape, dtype=F64, device=x.device)
        if not err and isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != F64:
            return x.to(F64)
        return x
    return pytree.tree_map(f, args), pytree.tree_map(f, kwargs)


def _struct(func, args, kwargs):
    va, vk = _plain_args(args, kwargs)
    ea, ek = _plain_args(args, kwargs, err=True)
    if func.overloadpacket is aten.where and func is not aten.where.self:
        ea = [0.0 if not isinstance(a, torch.Tensor) else a for a in ea]
    vo = func(*va, **vk)
    eo = func(*ea, **ek)
    fv, spec = pytree.tree_flatten(vo)
    fe = pytree.tree_leaves(eo)
    res = [ErrTensor(a, b) if isinstance(a, torch.Tensor) and a.is_floating_point() else a for a, b in zip(fv, fe)]
    return pytree.tree_unflatten(res, spec)


def _inplace(func, args, kwargs, out_of_place):
    """Generic in-place op: compute out of place, then write value and bound into the destination."""
    dst = args[0]
    res = out_of_place(*args, **kwargs)
    rv, re = split(res)
    if isinstance(dst, ErrTensor):
        dst.val.copy_(rv)
        dst.err.copy_(re if re is not None else torch.zeros_like(rv))
        return dst
    if re is not None and bool((re != 0).any()):
        raise NotImplementedError(
            f"errbound: {func} writes a bounded value into a plain tensor, which would drop its error bound; build the "
            "destination from an input (new_zeros / zeros_like / clone) so it carries a bound")
    dst.copy_(rv)
    return dst


def _dispatch(func, args, kwargs):
    c = _STACK[-1] if _STACK else None
    if c is None:
        raise RuntimeError("ErrTensor used outside errbound.contract()")
    packet = func.overloadpacket
    name = func._schema.name
    if func in _RULES:
        return _RULES[func](c, func, *args, **kwargs)
    if packet in _RULES:
        return _RULES[packet](c, func, *args, **kwargs)
    if packet in (aten.copy_,):
        dst, src = args[0], args[1]
        if isinstance(dst, ErrTensor):
            dst.val.copy_(_V(src))
            dst.err.copy_(_E(src, c) if isinstance(src, ErrTensor) else torch.zeros_like(dst.err))
            return dst
        return _inplace(func, args, kwargs, lambda d, s, *a, **k: s)
    if func._schema.is_mutable and name.endswith("_") and not name.endswith("__"):
        base = getattr(aten, name.split("::")[-1][:-1], None)
        if base is not None:
            ov = getattr(base, func._overloadname, None) or base.default

            def oop(*a, **k):
                return ov(*a, **k)
            return _inplace(func, args, kwargs, oop)
    if packet in _NEW:
        va, vk = _plain_args(args, kwargs)
        v = func(*va, **vk)
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            v = v.to(F64)
            return ErrTensor(v, torch.zeros_like(v))
        return v
    if packet in _STRUCT:
        if packet is aten.index_put and (kwargs.get("accumulate") or (len(args) > 3 and args[3])):
            return _index_put_acc(c, func, *args, **kwargs)
        return _struct(func, args, kwargs)
    if packet in _DISCRETE:
        va, vk = _plain_args(args, kwargs)
        return func(*va, **vk)
    raise NotImplementedError(f"errbound: no error rule for {func} (add one to errbound.py; never drop the bound)")


# -- conversions


@_rule(aten._to_copy)
def _to_copy(c, func, x, *a, **k):
    dt = k.get("dtype")
    v, e = split(x)
    if dt is not None and not dt.is_floating_point:
        return v.to(dt)
    if e is None:
        return func(x, *a, **k)
    if dt is None or dt == F64:
        return ErrTensor(v.clone(), e.clone())
    return ErrTensor(v.clone(), e + unit_roundoff(dt) * v.abs() + underflow(dt))


# -- elementwise arithmetic


def _binary_parts(c, a, b):
    return _V(a), _E(a, c), _V(b), _E(b, c)


@_rule(aten.add, aten.sub)
def _addsub(c, func, a, b, alpha=1):
    va, ea, vb, eb = _binary_parts(c, a, b)
    sgn = -1 if func.overloadpacket is aten.sub else 1
    if alpha != 1:
        eb = abs(alpha) * eb + _E(float(alpha), c) * _abs(vb)
        vb = alpha * vb
    v = va + sgn * vb if isinstance(va, torch.Tensor) else sgn * vb + va
    return _out(v, ea + eb + c.loc(v))


@_rule(aten.rsub)
def _rsub(c, func, a, b, alpha=1):
    return _addsub(c, aten.sub.Tensor, b, a * alpha if alpha != 1 else a)


@_rule(aten.mul)
def _mul(c, func, a, b):
    va, ea, vb, eb = _binary_parts(c, a, b)
    v = va * vb
    return _out(v, _abs(va) * eb + _abs(vb) * ea + ea * eb + c.loc(v))


@_rule(aten.div)
def _div(c, func, a, b, rounding_mode=None):
    if rounding_mode is not None:
        return func(_V(a), _V(b), rounding_mode=rounding_mode)
    va, ea, vb, eb = _binary_parts(c, a, b)
    q = va / vb
    ea = torch.as_tensor(ea, dtype=F64, device=q.device)
    eb = torch.as_tensor(eb, dtype=F64, device=q.device)
    d = _abs(vb) - eb  # the divisor stays bounded away from zero, or the bound is vacuous
    prop = torch.where(d > 0, (ea + q.abs() * eb) / torch.as_tensor(d, dtype=F64, device=q.device).clamp_min(1e-300),
                       torch.full_like(q, _INF))
    prop = torch.where((ea == 0) & (eb == 0), torch.zeros_like(prop), prop)  # exact operands: only the rounding
    return _out(q, prop + c.loc(q))


@_rule(aten.neg)
def _neg(c, func, x):
    v, e = split(x)
    return ErrTensor(-v, e)


@_rule(aten.abs)
def _absr(c, func, x):
    v, e = split(x)
    return ErrTensor(v.abs(), e)


def _lipschitz_multi(c, func, *xs, **k):
    vs = [_V(x) for x in xs]
    es = [_E(x, c) for x in xs]
    v = func(*vs, **k)
    e = es[0]
    for o in es[1:]:
        e = torch.maximum(torch.as_tensor(e, dtype=F64, device=v.device), torch.as_tensor(o, dtype=F64, device=v.device))
    return _out(v, e)


@_rule(aten.maximum, aten.minimum, aten.fmax, aten.fmin)
def _maxmin(c, func, a, b):
    return _lipschitz_multi(c, func, a, b)


@_rule(aten.clamp, aten.clamp_min, aten.clamp_max, aten.relu, aten.hardtanh)
def _clamp(c, func, x, *a, **k):
    a = [(_V(t) if isinstance(t, torch.Tensor) else t) for t in a]
    k = {n: (_V(t) if isinstance(t, torch.Tensor) else t) for n, t in k.items()}
    v, e = split(x)
    return _out(func(v, *a, **k), e)


@_rule(aten.addcmul)
def _addcmul(c, func, s, a, b, value=1):
    return s + (a * b) * value if value != 1 else s + a * b


@_rule(aten.addcdiv)
def _addcdiv(c, func, s, a, b, value=1):
    return s + (a / b) * value if value != 1 else s + a / b


@_rule(aten.lerp)
def _lerp(c, func, a, b, w):
    return a + (b - a) * w


@_rule(aten.square)
def _square(c, func, x):
    return x * x


# -- unary functions: propagate by evaluating at x +- e (and any interior extremum), then add the function's own error

def _unary(c, x, f, *, ulps=None, crit=(), lipschitz=None):
    v, e = split(x)
    y = f(v)
    local = (c.fn if ulps is None else ulps * 2 * (c.u - unit_roundoff(F64))) * y.abs() + c.eta
    if e is None:
        return _out(y, local + unit_roundoff(F64) * y.abs())
    if lipschitz is not None:
        d = lipschitz * e
    else:
        lo, hi = v - e, v + e
        d = torch.maximum((f(lo) - y).abs(), (f(hi) - y).abs())
        for p in crit:
            inside = (lo <= p) & (p <= hi)
            if bool(inside.any()):
                d = torch.where(inside, torch.maximum(d, (f(torch.full_like(v, p)) - y).abs()), d)
        d = torch.where(e == 0, torch.zeros_like(d), torch.nan_to_num(d, nan=_INF))
    return _out(y, d + local)


_SILU_MIN = -1.2784645427610738
_GELU_MIN = (-0.7517915246935, -0.7522)


@_rule(aten.exp)
def _exp(c, func, x):
    return _unary(c, x, torch.exp)


@_rule(aten.exp2)
def _exp2(c, func, x):
    return _unary(c, x, torch.exp2)


@_rule(aten.expm1)
def _expm1(c, func, x):
    return _unary(c, x, torch.expm1)


@_rule(aten.log)
def _log(c, func, x):
    return _unary(c, x, torch.log)


@_rule(aten.log2)
def _log2(c, func, x):
    return _unary(c, x, torch.log2)


@_rule(aten.log1p)
def _log1p(c, func, x):
    return _unary(c, x, torch.log1p)


@_rule(aten.sqrt)
def _sqrt(c, func, x):
    return _unary(c, x, torch.sqrt, ulps=0.5)


@_rule(aten.rsqrt)
def _rsqrt(c, func, x):
    return _unary(c, x, torch.rsqrt)


@_rule(aten.reciprocal)
def _recip(c, func, x):
    return _unary(c, x, torch.reciprocal, ulps=0.5)


@_rule(aten.sigmoid)
def _sigmoid(c, func, x):
    return _unary(c, x, torch.sigmoid)


@_rule(aten.tanh)
def _tanh(c, func, x):
    return _unary(c, x, torch.tanh)


@_rule(aten.erf)
def _erf(c, func, x):
    return _unary(c, x, torch.erf)


@_rule(aten.sinh)
def _sinh(c, func, x):
    return _unary(c, x, torch.sinh)


@_rule(aten.cosh)
def _cosh(c, func, x):
    return _unary(c, x, torch.cosh, crit=(0.0,))


@_rule(aten.sin)
def _sin(c, func, x):
    return _unary(c, x, torch.sin, lipschitz=1.0)


@_rule(aten.cos)
def _cos(c, func, x):
    return _unary(c, x, torch.cos, lipschitz=1.0)


@_rule(aten.silu)
def _silu(c, func, x):
    return _unary(c, x, torch.nn.functional.silu, crit=(_SILU_MIN,))


@_rule(aten.gelu)
def _gelu(c, func, x, approximate="none"):
    # not F.gelu: its 1 + erf / 1 + tanh cancels, also in fp64 (2% off at x = -8, exactly 0 from -8.4 down)
    if approximate == "tanh":
        k0, k1 = math.sqrt(2 / math.pi), 0.044715
        return _unary(c, x, lambda t: t * torch.sigmoid(2 * k0 * (t + k1 * t * t * t)), crit=_GELU_MIN)
    return _unary(c, x, lambda t: 0.5 * t * torch.erfc(t * -math.sqrt(0.5)), crit=_GELU_MIN)


@_rule(aten.softplus)
def _softplus(c, func, x, beta=1, threshold=20):
    return _unary(c, x, lambda t: torch.nn.functional.softplus(t, beta, threshold))


@_rule(aten.log_sigmoid_forward)
def _logsig(c, func, x):
    out = _unary(c, x, torch.nn.functional.logsigmoid)
    return out, torch.zeros(0, dtype=F64, device=out.device)


@_rule(aten.pow)
def _pow(c, func, a, b):
    if isinstance(b, (int, float)) and not isinstance(a, (int, float)):
        if b == 2:
            return a * a
        if b == 1:
            return a
        if b == 0.5:
            return torch.sqrt(a)
        if b == -0.5:
            return torch.rsqrt(a)
        crit = (0.0,) if float(b).is_integer() and int(b) % 2 == 0 else ()
        return _unary(c, a, lambda t: torch.pow(t, b), crit=crit)
    if isinstance(a, (int, float)):
        return torch.exp(b * math.log(a)) if a > 0 else _unary(c, b, lambda t: torch.pow(a, t))
    raise NotImplementedError("errbound: pow(Tensor, Tensor)")


# -- backward formulas autograd emits, written in bounded primitives

@_rule(aten.sigmoid_backward)
def _sigmoid_bw(c, func, g, y):
    return g * (y * (1 - y))


@_rule(aten.tanh_backward)
def _tanh_bw(c, func, g, y):
    return g * (1 - y * y)


@_rule(aten.threshold_backward)
def _threshold_bw(c, func, g, x, thr):
    keep = _V(x) > thr
    return torch.where(keep, g, torch.zeros_like(_V(g)))


@_rule(aten.hardtanh_backward)
def _hardtanh_bw(c, func, g, x, lo, hi):
    vx = _V(x)
    return torch.where((vx > lo) & (vx < hi), g, torch.zeros_like(_V(g)))


@_rule(aten.silu_backward)
def _silu_bw(c, func, g, x):
    s = torch.sigmoid(x)
    return g * (s * (1 + x * (1 - s)))


@_rule(aten.gelu_backward)
def _gelu_bw(c, func, g, x, approximate="none"):
    if approximate == "tanh":
        k0, k1 = math.sqrt(2 / math.pi), 0.044715
        inner = k0 * (x + k1 * x * x * x)
        t = torch.tanh(inner)
        return g * (0.5 * (1 + t) + 0.5 * x * (1 - t * t) * k0 * (1 + 3 * k1 * x * x))
    cdf = 0.5 * (1 + torch.erf(x * (1 / math.sqrt(2))))
    pdf = torch.exp(-0.5 * x * x) * (1 / math.sqrt(2 * math.pi))
    return g * (cdf + x * pdf)


@_rule(aten.softplus_backward)
def _softplus_bw(c, func, g, x, beta, threshold):
    lin = _V(x) * beta > threshold
    return torch.where(lin, g, g * torch.sigmoid(x * beta))


@_rule(aten.log_sigmoid_backward)
def _logsig_bw(c, func, g, x, buf):
    return g * torch.sigmoid(-x)


@_rule(aten._softmax_backward_data)
def _softmax_bw(c, func, g, y, dim, dt):
    return y * (g - (g * y).sum(dim, keepdim=True))


@_rule(aten._log_softmax_backward_data)
def _logsoftmax_bw(c, func, g, y, dim, dt):
    return g - torch.exp(y) * g.sum(dim, keepdim=True)


# -- reductions


@_rule(aten.sum)
def _sum(c, func, x, dim=None, keepdim=False, dtype=None):
    v, e = split(x)
    if e is None:
        return func(x, dim, keepdim, dtype=dtype) if dim is not None else func(x, dtype=dtype)
    n = _reduced_n(v, dim)
    if dim is None or (isinstance(dim, (list, tuple)) and len(dim) == 0):
        s, se, sa = v.sum(), e.sum(), v.abs().sum()
    else:
        s, se, sa = v.sum(dim, keepdim), e.sum(dim, keepdim), v.abs().sum(dim, keepdim)
    return _out(s, se + c.gamma(n) * sa + n * c.etaa + c.loc(s))


@_rule(aten.mean)
def _mean(c, func, x, dim=None, keepdim=False, dtype=None):
    n = _reduced_n(_V(x), dim)
    s = torch.sum(x, dim, keepdim) if dim is not None else torch.sum(x)
    return s / n


@_rule(aten.amax, aten.amin)
def _amax(c, func, x, dim=(), keepdim=False):
    v, e = split(x)
    return _out(func(v, dim, keepdim), e.amax(dim, keepdim) if e.dim() else e)


@_rule(aten.max, aten.min)
def _max(c, func, x, *a, **k):
    v, e = split(x)
    if not a and not k:
        return _out(func(v), e.max())
    if isinstance(a[0] if a else None, torch.Tensor) or isinstance(a[0] if a else None, ErrTensor):
        return _lipschitz_multi(c, aten.maximum.default if func.overloadpacket is aten.max else aten.minimum.default,
                                x, a[0])
    dim = a[0] if a else k["dim"]
    keepdim = (a[1] if len(a) > 1 else k.get("keepdim", False))
    vals, idx = func(v, dim, keepdim)
    return _out(vals, e.amax(dim, keepdim)), idx


@_rule(aten.sort)
def _sort(c, func, x, *a, **k):
    v, e = split(x)
    vals, idx = func(v, *a, **k)
    dim = k.get("dim", -1) if func is aten.sort.stable else (a[0] if a else k.get("dim", -1))
    return _out(vals, e.amax(dim, keepdim=True).expand_as(vals)), idx


@_rule(aten.topk)
def _topk(c, func, x, k_, dim=-1, largest=True, sorted=True):
    v, e = split(x)
    vals, idx = func(v, k_, dim, largest, sorted)
    return _out(vals, e.amax(dim, keepdim=True).expand_as(vals)), idx


@_rule(aten.logsumexp)
def _lse(c, func, x, dim, keepdim=False):
    v, e = split(x)
    n = _reduced_n(v, dim)
    y = torch.logsumexp(v, dim, keepdim)
    return _out(y, e.amax(dim, keepdim) + (c.gamma(n) + c.fn + c.u) + c.fn * y.abs() + c.eta)


@_rule(aten._softmax)
def _softmax(c, func, x, dim, half_to_float=False):
    v, e = split(x)
    n = v.shape[dim] if v.dim() else 1
    y = torch.softmax(v, dim)
    s = e + (y * e).sum(dim, keepdim=True)
    return _out(y, y * torch.expm1(s) + y * (2 * c.fn + c.gamma(n) + 2 * c.u) + c.eta)


@_rule(aten._log_softmax)
def _log_softmax(c, func, x, dim, half_to_float=False):
    v, e = split(x)
    n = v.shape[dim] if v.dim() else 1
    y = torch.log_softmax(v, dim)
    p = y.exp()
    return _out(y, e + (p * e).sum(dim, keepdim=True) + (c.gamma(n) + c.fn + c.u) + c.fn * y.abs() + c.eta)


@_rule(aten.cumsum)
def _cumsum(c, func, x, dim, dtype=None):
    v, e = split(x)
    s = torch.cumsum(v, dim)
    n = v.shape[dim] if v.dim() else 1
    shape = [1] * v.dim()
    if v.dim():
        shape[dim] = n
    idx = torch.arange(1, n + 1, device=v.device, dtype=F64).view(shape)
    return _out(s, torch.cumsum(e, dim) + c.gamma(idx) * torch.cumsum(v.abs(), dim) + idx * c.etaa + c.loc(s))


def _mm_bound(c, func, a, b):
    va, ea, vb, eb = _V(a), _E(a, c), _V(b), _E(b, c)
    k = va.shape[-1]
    v = func(va, vb)
    aa, ab = va.abs(), vb.abs()
    P = func(aa, ab)
    e = c.loc(v) + (c.gamma(k) + 2 * c.ud + c.ud * c.ud) * P + k * c.etaa
    if isinstance(eb, torch.Tensor) and eb.dim():
        e = e + func(aa, eb.expand(vb.shape))
    if isinstance(ea, torch.Tensor) and ea.dim():
        e = e + func(ea.expand(va.shape), ab)
        if isinstance(eb, torch.Tensor) and eb.dim():
            e = e + func(ea.expand(va.shape), eb.expand(vb.shape))
    return _out(v, e)


@_rule(aten.mm, aten.bmm)
def _mm(c, func, a, b):
    return _mm_bound(c, func, a, b)


@_rule(aten.mv)
def _mv(c, func, a, x):
    return torch.mm(a, x.unsqueeze(-1)).squeeze(-1)


@_rule(aten.dot)
def _dot(c, func, a, b):
    return torch.mm(a.unsqueeze(0), b.unsqueeze(-1)).reshape(())


@_rule(aten.addmm)
def _addmm(c, func, s, a, b, beta=1, alpha=1):
    p = torch.mm(a, b)
    return (s * beta if beta != 1 else s) + (p * alpha if alpha != 1 else p)


@_rule(aten.baddbmm)
def _baddbmm(c, func, s, a, b, beta=1, alpha=1):
    p = torch.bmm(a, b)
    return (s * beta if beta != 1 else s) + (p * alpha if alpha != 1 else p)


@_rule(aten.linalg_vector_norm)
def _vnorm(c, func, x, ord=2, dim=None, keepdim=False, dtype=None):
    if ord == 2:
        return torch.sqrt((x * x).sum(dim, keepdim) if dim is not None else (x * x).sum())
    if ord == float("inf"):
        return x.abs().amax(dim if dim is not None else (), keepdim)
    if ord == 1:
        return x.abs().sum(dim, keepdim) if dim is not None else x.abs().sum()
    raise NotImplementedError(f"errbound: vector_norm ord={ord}")


@_rule(aten.var, aten.std, aten.var_mean, aten.std_mean)
def _var(c, func, x, dim=None, *a, correction=None, keepdim=False, **k):
    if a:
        raise NotImplementedError("errbound: positional var/std overload")
    corr = 1 if correction is None else correction
    n = _reduced_n(_V(x), dim)
    m = x.mean(dim, keepdim=True)
    d = x - m
    var = (d * d).sum(dim, keepdim) / max(n - corr, 1)
    p = func.overloadpacket
    if p is aten.var:
        return var
    if p is aten.std:
        return torch.sqrt(var)
    mm = m if keepdim else m.squeeze(dim) if dim is not None else m.reshape(())
    return (var if p is aten.var_mean else torch.sqrt(var)), mm


def _index_put_acc(c, func, x, indices, values, accumulate=False):
    vx, ex = split(x)
    vv, ev = _V(values), _E(values, c)
    v = torch.index_put(vx, indices, vv, True)
    cnt = torch.index_put(torch.zeros_like(vx), indices, torch.ones_like(vv), True)
    ab = torch.index_put(vx.abs(), indices, vv.abs(), True)
    e0 = ex if ex is not None else torch.zeros_like(vx)
    ev = ev if isinstance(ev, torch.Tensor) and ev.dim() else torch.zeros_like(vv)
    e = torch.index_put(e0, indices, ev.expand(vv.shape), True) + c.gamma(cnt + 1) * ab + c.loc(v)
    return _out(v, e)


@_rule(aten.scatter_add, aten.index_add)
def _scatter_add(c, func, x, dim, index, src, *a, **k):
    vx, ex = split(x)
    vs, es = _V(src), _E(src, c)
    v = func(vx, dim, index, vs, *a, **k)
    cnt = func(torch.zeros_like(vx), dim, index, torch.ones_like(vs), *a, **k)
    ab = func(vx.abs(), dim, index, vs.abs(), *a, **k)
    e0 = ex if ex is not None else torch.zeros_like(vx)
    es = es if isinstance(es, torch.Tensor) and es.dim() else torch.zeros_like(vs)
    return _out(v, func(e0, dim, index, es, *a, **k) + c.gamma(cnt + 1) * ab + c.loc(v))


@_rule(aten.masked_fill)
def _masked_fill(c, func, x, mask, value):
    v, e = split(x)
    mv = _V(mask) if isinstance(mask, ErrTensor) else mask
    val = _V(value) if isinstance(value, torch.Tensor) else value
    return ErrTensor(v.masked_fill(mv, val), e.masked_fill(mv, 0.0))


@_rule(aten.fill)
def _fill(c, func, x, value):
    v, e = split(x)
    return ErrTensor(torch.full_like(v, float(_V(value)) if isinstance(value, torch.Tensor) else value),
                     torch.zeros_like(v))


@_rule(aten.constant_pad_nd)
def _pad(c, func, x, pad, value=0.0):
    v, e = split(x)
    return ErrTensor(func(v, pad, value), func(e, pad, 0.0))


@_rule(aten.zero)
def _zero(c, func, x):
    v, e = split(x)
    return ErrTensor(torch.zeros_like(v), torch.zeros_like(v))


@_rule(aten.native_layer_norm)
def _layer_norm(c, func, x, shape, w, b, eps):
    dims = tuple(range(-len(shape), 0))
    m = x.mean(dims, keepdim=True)
    d = x - m
    var = (d * d).mean(dims, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    y = d * rstd
    if w is not None:
        y = y * w
    if b is not None:
        y = y + b
    return y, m, rstd
