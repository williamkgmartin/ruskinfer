"""Property-based GPU verification harness for custom kernels (shared by ruskin and ruskin-infer).

VENDORED: this file is kept byte-identical in ``ruskin/tests/harness/`` and ``ruskin-infer/tests/harness/``.
Edit one copy, then copy it over (``cmp`` the two before committing).

Every operator is described by a :class:`KernelSpec`: an input builder, the kernel under test (``fn``) and a pure,
dtype-agnostic eager PyTorch reference (``ref_fn``). The harness runs ``ref_fn`` twice:

* the **oracle**: every floating input upcast to ``torch.float64``; this is ground truth;
* the **baseline**: inputs in the target dtype; this is what plain eager PyTorch achieves at that precision;
* the **perturbed oracle**: the fp64 oracle on inputs (and upstream gradients) each moved by a random relative
  amount of at most half an ulp of their own dtype. Its distance from the oracle measures the output's inherent
  sensitivity (condition) at that input precision: what *any* correctly-rounded implementation may differ by.

A kernel result passes when, row by row, ``max|out - oracle| <= max(factor * ref_err, floor)`` with
``ref_err = max(|baseline - oracle|, |perturbed - oracle|)`` (rows where a reference is non-finite but the oracle is
representable contribute nothing). ``floor`` is a few ulps of the output dtype (plus the accumulation error the
kernel declares) times the row's magnitude. The kernel may be no more than ``factor`` times worse than eager PyTorch
or than the problem's own conditioning, and the rule adapts by itself to dtype, shape and magnitude. Specs with a
custom ``compare`` (discontinuous ops: quantizers, top-k, sampling) are judged against the baseline only, since a
perturbation could flip a discrete choice. Outputs must also be finite wherever the oracle is finite and
representable in the output dtype.

Properties (one pytest test per property per spec, see ``make_tests``):

1. boundary/alignment: prime, odd, pow2 and pow2+-1 dimensions; contiguous inputs; fwd (+bwd) vs oracle, run
   twice and compared bitwise (catches races), on an allocator pre-filled with NaN bytes (so unwritten outputs
   show up), with every input checked for unexpected mutation.
2. layout/strides: last-dim slices (``x[..., ::2]``), padded rows, transposed storage, a 1-element misaligned base
   pointer and dim-0 slices. All padding is filled with NaN, so an out-of-bounds or wrong-stride read poisons the
   result. The upstream gradients get the same layouts, including stride-0 expanded grads. A kernel must either be
   correct or raise an explicit Python error. Specs with ``strided="accept"`` must be correct.
3. numerical extremes: +-1e4 logits, 1e-6 tiny values, ~1e-38 (sub)normals, zero-variance rows, outlier spikes, rows with mixed
   scales, and mixed input dtypes.
4. autograd + torch.compile: gradients for every differentiable input vs fp64 autograd, ``torch.library.opcheck``
   for ``torch.library`` ops, and the ``torch.compile``d call vs the oracle.
5. multi-step training parity: 50 AdamW steps through the kernel vs the fp64 oracle, with drift bounded by the
   drift of eager PyTorch at the same dtype.

Failures print the full case as JSON. Reproduce one with
``HARNESS_REPLAY='<json>' pytest <test file> -k replay``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

try:
    from hypothesis import HealthCheck, Phase, assume, given, note, settings
    from hypothesis import strategies as st
except ImportError:  # pragma: no cover - collected as a skip by the test files
    given = None

# ----------------------------------------------------------------------------------------------------------- config


@dataclass(frozen=True)
class HarnessConfig:
    """Global acceptance rules. Do NOT loosen these to make a kernel pass: fix the kernel."""

    max_examples: int = 25  # hypothesis examples per (spec, property); HARNESS_PROFILE=thorough -> 200
    compile_examples: int = 4  # torch.compile recompiles per shape: keep it small
    max_numel: int = 1 << 22  # per generated tensor
    fwd_factor: float = 2.0  # kernel error may be at most this multiple of eager-same-dtype error ...
    bwd_factor: float = 2.0
    floor_ulps: float = 4.0  # ... or this many ulps of the output dtype times the row's magnitude ...
    accum_ulps: float = 2.0  # ... plus accum_ulps * eps(accum dtype) * sqrt(reduction length) * row magnitude
    drift_steps: int = 50
    drift_lr: float = 1e-2
    drift_factor: float = 2.0  # loss/param drift vs fp64 at most this multiple of eager-same-dtype drift ...
    drift_floor_ulps: float = 8.0  # ... or this many ulps of the compute dtype (relative)

    @classmethod
    def from_env(cls) -> "HarnessConfig":
        prof = os.environ.get("HARNESS_PROFILE", "default")
        if prof == "thorough":
            return cls(max_examples=200, compile_examples=12)
        if prof == "quick":
            return cls(max_examples=6, compile_examples=2)
        return cls()


CFG = HarnessConfig.from_env()

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64}
DTYPE_NAMES = {v: k for k, v in DTYPES.items()}
MAGNITUDES = ("normal", "large", "tiny", "subnormal", "const_rows", "outliers", "mixed_rows", "zeros")
LAYOUTS = ("contiguous", "sliced", "row_pad", "transposed", "offset", "dim0_sliced")
GRAD_LAYOUTS = LAYOUTS + ("expanded",)

PRIMES = (2, 3, 5, 7, 11, 13, 17, 31, 61, 127, 251, 509, 1021, 2039, 2053, 3581, 4093, 8191)
UNALIGNED = (2051, 3587, 4097, 6143, 1000, 1537)


def eps_of(dtype: torch.dtype) -> float:
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return 0.125 if dtype == torch.float8_e4m3fn else 0.25
    return torch.finfo(dtype).eps


# ----------------------------------------------------------------------------------------------------------- specs


@dataclass(frozen=True)
class Dim:
    """A fuzzed integer dimension in ``[lo, hi]``, always a multiple of ``multiple``."""

    lo: int
    hi: int
    multiple: int = 1


@dataclass
class KernelSpec:
    name: str
    make_inputs: Callable[["Gen"], dict]  # builds contiguous inputs; harness re-lays out the ``layout`` ones
    fn: Callable[..., Any]  # kernel under test, called as fn(**inputs)
    ref_fn: Callable[..., Any]  # pure eager torch reference, dtype agnostic (computes in its inputs' dtype)
    dims: dict[str, Dim] = field(default_factory=dict)
    dtypes: tuple = ("bf16", "fp16", "fp32")
    mixed: dict[str, tuple] = field(default_factory=dict)  # input -> alternative dtypes for mixed-precision cases
    variants: dict[str, tuple] = field(default_factory=dict)  # discrete options (qtype, softcap, ...)
    grads: tuple = ()  # inputs to differentiate (autograd through fn)
    layout: tuple = ()  # inputs subject to stride fuzzing
    strided: str = "accept"  # "accept": strided inputs must give correct results; "either": or raise explicitly
    magnitudes: tuple = MAGNITUDES  # magnitude modes the op is defined for
    exact: bool = False  # bit-exact comparison (decoders, integer outputs)
    compare: Callable | None = None  # custom check(out, oracle, baseline, case) for non-floating semantics
    accum: Any = None  # (accum dtype, dim name or length) of the main reduction, or callable(case) -> that
    out_ulps: float | None = None  # override the ulp floor where the op's output quantization is coarser by design
    invalid: Callable[["Gen"], dict] | None = None  # inputs the op cannot handle: it must raise, not return garbage
    inplace: tuple = ()  # inputs the kernel is documented to mutate
    compile: bool = True
    op: Any = None  # torch.library op (OpOverload/CustomOpDef) -> torch.library.opcheck
    train: bool = False  # run the 50-step AdamW parity loop over ``grads``
    nondeterministic: bool = False
    requires: Callable[[], str | None] | None = None  # returns a skip reason, or None when runnable
    notes: str = ""

    def skip_reason(self) -> str | None:
        if not torch.cuda.is_available():
            return "CUDA unavailable"
        return self.requires() if self.requires else None


@dataclass
class Case:
    spec: str
    dims: dict
    dtype: str
    mixed: dict
    variant: dict
    layout: str
    layout_targets: list
    grad_layout: str
    magnitude: str
    seed: int

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "Case":
        return cls(**json.loads(s))


# ----------------------------------------------------------------------------------------------------------- inputs


class Gen:
    """Deterministic input builder handed to ``KernelSpec.make_inputs``."""

    def __init__(self, case: Case, device="cuda"):
        self.case, self.device = case, device
        self.g = torch.Generator(device=device).manual_seed(case.seed)
        self.d = case.dims
        self.v = case.variant
        self.dtype = DTYPES[case.dtype]

    def dt(self, name: str) -> torch.dtype:
        """dtype of input ``name`` (honours mixed-precision cases)."""
        return DTYPES[self.case.mixed.get(name, self.case.dtype)]

    def randn(self, *shape, dtype=torch.float32):
        return torch.randn(*shape, generator=self.g, device=self.device, dtype=torch.float32).to(dtype)

    def rand(self, *shape, dtype=torch.float32):
        return torch.rand(*shape, generator=self.g, device=self.device, dtype=torch.float32).to(dtype)

    def randint(self, lo, hi, shape, dtype=torch.int64):
        return torch.randint(lo, hi, shape, generator=self.g, device=self.device, dtype=dtype)

    def randperm(self, n, dtype=torch.int64):
        return torch.randperm(n, generator=self.g, device=self.device).to(dtype)

    def act(self, *shape, dtype=None, logits=False):
        """Activation-like tensor following the case's magnitude mode (``logits`` -> +-1e4 for ``large``)."""
        dtype = dtype or self.dtype
        m = self.case.magnitude
        x = self.randn(*shape)
        last = shape[-1] if shape else 1
        if m == "large":
            x = (self.rand(*shape) * 2 - 1) * 1e4
            if not logits:  # keep fp16 representable: huge values, finite storage
                x = x.clamp(-6e4, 6e4)
        elif m == "tiny":
            x = x * 1e-6
        elif m == "subnormal":  # straddles fp32/bf16 min normal (1.18e-38): catches flush-to-zero divisions
            x = x * 3e-38
        elif m == "const_rows":
            x = self.randn(*shape[:-1], 1).expand(*shape).contiguous() if shape else x
            if x.numel() and x.dim() >= 2:
                x.view(-1, last)[0] = 0.0  # one all-zero row
        elif m == "outliers":
            spikes = self.rand(*shape) < 0.002
            x = torch.where(spikes, torch.sign(x) * 1e4, x)
        elif m == "mixed_rows":
            rows = x.numel() // max(1, last)
            scale = torch.pow(10.0, (self.rand(rows) * 8 - 4)).view(*shape[:-1], 1) if shape else 1.0
            x = x * scale
        elif m == "zeros":
            x = torch.zeros_like(x)
        return x.to(dtype)

    def weight(self, *shape, dtype=None, center=0.0, spread=1.0):
        """Parameter-like tensor; magnitude modes only apply to ``act``."""
        return (center + spread * self.randn(*shape)).to(dtype or self.dtype)


def _fill_nan_like(shape, dtype, device):
    if dtype.is_floating_point:
        return torch.full(shape, float("nan"), dtype=dtype, device=device)
    if dtype == torch.bool:
        return torch.zeros(shape, dtype=dtype, device=device)
    return torch.zeros(shape, dtype=dtype, device=device)  # integer guards: valid-but-wrong values


def relayout(x: torch.Tensor, layout: str, pad: int = 3) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Same logical values, different memory layout. Returns ``(view, base_buffer_or_None)``; padding is NaN."""
    if layout == "contiguous" or x.dim() == 0 or x.numel() == 0:
        return x, None
    S, dev, dt = tuple(x.shape), x.device, x.dtype
    if layout == "transposed" and x.dim() < 2:
        layout = "sliced"
    if layout == "dim0_sliced" and x.dim() < 2:
        layout = "offset"
    if layout == "sliced":
        buf = _fill_nan_like(S[:-1] + (2 * S[-1],), dt, dev)
        buf[..., ::2] = x
        return buf[..., ::2], buf
    if layout == "row_pad":
        buf = _fill_nan_like(S[:-1] + (S[-1] + pad,), dt, dev)
        buf[..., : S[-1]] = x
        return buf[..., : S[-1]], buf
    if layout == "transposed":
        return x.transpose(-1, -2).contiguous().transpose(-1, -2), None
    if layout == "offset":
        n = x.numel()
        buf = _fill_nan_like((n + 2 * pad,), dt, dev)
        buf[pad: pad + n] = x.reshape(-1)
        return buf[pad: pad + n].view(S), buf
    if layout == "dim0_sliced":
        buf = _fill_nan_like((2 * S[0],) + S[1:], dt, dev)
        buf[::2] = x
        return buf[::2], buf
    if layout == "expanded":  # stride-0 leading dims (what autograd hands to backward after a broadcast/sum)
        row = x.reshape(-1, S[-1])[:1] if x.dim() >= 1 else x
        return row.reshape((1,) * (x.dim() - 1) + (S[-1],)).expand(S), None
    raise ValueError(layout)


@dataclass
class Materialized:
    inputs: dict
    guards: list  # (name, base buffer, snapshot bytes)
    snapshots: dict  # name -> clone of the logical input before the call (immutability check)


def materialize(spec: KernelSpec, case: Case, *, device="cuda") -> Materialized:
    gen = Gen(case, device)
    inputs = spec.make_inputs(gen)
    guards = []
    if case.layout != "contiguous":
        for name in case.layout_targets:
            t = inputs.get(name)
            if isinstance(t, torch.Tensor):
                view, buf = relayout(t, case.layout)
                inputs[name] = view
                if buf is not None:
                    guards.append((name, buf, None))
    guards = [(n, b, b.clone()) for n, b, _ in guards]
    snaps = {k: v.detach().clone() for k, v in inputs.items() if isinstance(v, torch.Tensor) and k not in spec.inplace}
    return Materialized(inputs, guards, snaps)


def poison_allocator(device="cuda"):
    """Fill freed caching-allocator blocks with 0xFF (NaN in every float format) so unwritten outputs are caught."""
    if not torch.cuda.is_available():
        return
    keep = [torch.empty(1 << 20, dtype=torch.uint8, device=device).fill_(0xFF) for _ in range(16)]
    keep += [torch.empty(16 << 20, dtype=torch.uint8, device=device).fill_(0xFF) for _ in range(4)]
    del keep


class PoisonEmpty(torch.utils._python_dispatch.TorchDispatchMode):
    """Fill every buffer the code under test allocates with ``torch.empty*`` with ``byte``, at allocation time.

    ``poison_allocator`` only poisons the cache *before* a call: temporaries allocated inside the call then hand their
    blocks, holding real (stale) data, to later ``torch.empty`` outputs, and a kernel that leaves part of such an
    output unwritten returns those stale values, identically in both determinism runs. Poisoning each allocation
    (NaN-pattern 0xFF on the first run, 0x00 on the determinism re-run) turns every read of never-written memory into a
    NaN or a bitwise mismatch between the runs.
    """
    _OPS = None

    def __init__(self, byte: int):
        super().__init__()
        self.byte = byte
        if PoisonEmpty._OPS is None:
            a = torch.ops.aten
            PoisonEmpty._OPS = {a.empty.memory_format, a.empty_like.default, a.empty_strided.default,
                                a.new_empty.default, a.new_empty_strided.default}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in self._OPS and isinstance(out, torch.Tensor) and out.is_cuda and out.untyped_storage().nbytes():
            torch.empty(0, dtype=torch.uint8, device=out.device).set_(out.untyped_storage()).fill_(self.byte)
        return out


# ----------------------------------------------------------------------------------------------------------- running


def _tensors(out) -> list:
    if out is None:
        return []
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (tuple, list)):
        res = []
        for o in out:
            res.extend(_tensors(o))
        return res
    if isinstance(out, dict):
        return _tensors(list(out.values()))
    raise TypeError(f"unsupported output type {type(out)}")


def _upcast(v):
    if isinstance(v, torch.Tensor) and v.is_floating_point():
        return v.detach().to(torch.float64)
    if isinstance(v, (tuple, list)):
        return type(v)(_upcast(x) for x in v)
    return v


def _perturb(v, gen):
    """fp64 copy of ``v`` with each element scaled by ``1 + u * eps(dtype) / 2``, ``u ~ U[-1, 1]``."""
    if isinstance(v, torch.Tensor) and v.is_floating_point():
        x = v.detach().to(torch.float64)
        if v.dtype == torch.float64 or not x.numel():
            return x
        u = torch.rand(x.shape, generator=gen, device=x.device, dtype=torch.float64) * 2 - 1
        return x * (1 + u * (eps_of(v.dtype) / 2))
    if isinstance(v, (tuple, list)):
        return type(v)(_perturb(x, gen) for x in v)
    return v


def _detach_clone(v):
    return v.detach().clone() if isinstance(v, torch.Tensor) else v


@dataclass
class RunResult:
    outs: list
    grads: dict


def _grad_outputs(outs: list, case: Case, layout: str, device="cuda") -> list:
    g = torch.Generator(device=device).manual_seed(case.seed + 7919)
    res = []
    for o in outs:
        if not o.is_floating_point() or not o.requires_grad:
            res.append(None)
            continue
        go = torch.randn(o.shape, generator=g, device=device, dtype=torch.float32).to(o.dtype)
        res.append(relayout(go, layout)[0] if layout != "contiguous" else go)
    return res


def run_impl(spec: KernelSpec, case: Case, impl: str, *, fn=None, grad_layout=None, poison: int | None = None) -> RunResult:
    """impl: 'kernel' | 'oracle' (fp64 ref) | 'baseline' (ref in target dtype) | 'perturbed' (fp64 ref on inputs
    moved by <= half an ulp of their dtype). ``poison``: fill the kernel's own ``torch.empty*`` allocations (forward
    and backward) with this byte (see PoisonEmpty)."""
    m = materialize(spec, case)
    inputs = m.inputs
    pgen = None
    if impl == "oracle":
        inputs = {k: _upcast(v) for k, v in inputs.items()}
    elif impl == "perturbed":
        pgen = torch.Generator(device="cuda").manual_seed(case.seed + 31337)
        inputs = {k: _perturb(v, pgen) for k, v in inputs.items()}
    leaves = {}
    for name in spec.grads:
        t = inputs.get(name)
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            leaves[name] = t.detach().requires_grad_(True)
            inputs[name] = leaves[name]
    call = fn or (spec.fn if impl == "kernel" else spec.ref_fn)
    mode = PoisonEmpty(poison) if poison is not None and impl == "kernel" else contextlib.nullcontext()
    with mode, torch.enable_grad() if leaves else torch.no_grad():
        out = call(**inputs)
    outs = _tensors(out)
    grads = {}
    if leaves:
        gos = _grad_outputs(outs, case, grad_layout or "contiguous")
        if impl == "oracle":
            gos = [g.to(torch.float64) if g is not None else None for g in gos]
        elif impl == "perturbed":
            gos = [_perturb(g, pgen) if g is not None else None for g in gos]
        pairs = [(o, g) for o, g in zip(outs, gos) if g is not None]
        if pairs:
            ls = list(leaves.values())
            mode = PoisonEmpty(poison) if poison is not None and impl == "kernel" else contextlib.nullcontext()
            with mode:
                gs = torch.autograd.grad([o for o, _ in pairs], ls, [g for _, g in pairs], allow_unused=True)
            grads = {n: (gr.detach() if gr is not None else None) for n, gr in zip(leaves, gs)}
    if impl == "kernel":
        _check_guards(spec, case, m)
    return RunResult([o.detach() for o in outs], grads)


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() != b.numel():
        return False
    if a.numel() == 0:
        return True
    def flat(t):  # fresh stride-1 copy: .contiguous() keeps odd strides on size-1 tensors, which view() rejects
        return torch.empty(t.numel(), dtype=t.dtype, device=t.device).copy_(t.reshape(-1)).view(torch.uint8)

    return torch.equal(flat(a), flat(b))


def _check_guards(spec: KernelSpec, case: Case, m: Materialized):
    for name, buf, snap in m.guards:
        if name not in spec.inplace:
            if not _bitwise_equal(buf, snap):
                raise HarnessFailure(f"kernel wrote into input '{name}' or its NaN guard padding", case)
            continue
        # in-place inputs: the logical view may change, the padding around it may not
        outside = torch.ones(buf.numel(), dtype=torch.bool, device=buf.device)
        outside[_view_flat_indices(buf, m.inputs[name])] = False
        if not _bitwise_equal(buf.reshape(-1)[outside], snap.reshape(-1)[outside]):
            raise HarnessFailure(f"in-place kernel wrote outside the logical view of '{name}'", case)
    for name, before in m.snapshots.items():
        if not _bitwise_equal(m.inputs[name].detach(), before):
            raise HarnessFailure(f"kernel mutated input '{name}', which is not declared in-place", case)


def _view_flat_indices(buf: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
    off = view.storage_offset() - buf.storage_offset()
    idx = torch.zeros(view.shape, dtype=torch.int64, device=buf.device) + off
    for d, (n, s) in enumerate(zip(view.shape, view.stride())):
        shape = [1] * view.dim()
        shape[d] = n
        idx = idx + (torch.arange(n, device=buf.device) * s).view(shape)
    return idx.reshape(-1)


# ----------------------------------------------------------------------------------------------------------- compare


class HarnessFailure(AssertionError):
    def __init__(self, msg: str, case: Case | None):
        self.case = case
        repro = ""
        if case is not None:
            repro = (f"\n  case: {case.to_json()}\n  reproduce: HARNESS_REPLAY='{case.to_json()}' "
                     f"pytest <this test file> -k replay")
        super().__init__(f"[{case.spec if case else '?'}] {msg}{repro}")


def _rows(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 0:
        return t.reshape(1, 1)
    return t.reshape(-1, t.shape[-1]) if t.shape[-1] else t.reshape(1, -1)


def compare(spec: KernelSpec, case: Case, what: str, out: torch.Tensor, ref: torch.Tensor,
            base, factor: float):
    """``base``: one reference tensor, or a list of ``(label, tensor-or-None)`` references (see module docstring)."""
    if base is None:
        bases = []
    elif isinstance(base, torch.Tensor):
        bases = [(f"eager-{DTYPE_NAMES.get(base.dtype, base.dtype)}", base)]
    else:
        bases = list(base)
    if ref is None:  # e.g. an input the output does not depend on: the kernel may return None or zeros
        if out is not None and out.numel() and bool((out != 0).any()):
            raise HarnessFailure(f"{what}: oracle gradient is None (no dependence) but kernel's is non-zero", case)
        return
    if out is None:
        raise HarnessFailure(f"{what}: kernel produced no gradient/output but the oracle did", case)
    if tuple(out.shape) != tuple(ref.shape):
        raise HarnessFailure(f"{what}: shape {tuple(out.shape)} != oracle {tuple(ref.shape)}", case)
    if spec.exact or not out.is_floating_point():
        r = ref.to(out.dtype) if ref.dtype != out.dtype else ref
        same = (out == r) | (torch.isnan(out) & torch.isnan(r)) if out.is_floating_point() else out == r
        if not bool(same.all()):
            bad = (~same).nonzero()[:5].tolist()
            ex = [(i, out[tuple(i)].item(), r[tuple(i)].item()) for i in bad]
            raise HarnessFailure(f"{what}: {(~same).sum().item()}/{same.numel()} elements differ "
                                 f"(index, kernel, oracle): {ex}", case)
        return
    if out.numel() == 0:
        return
    o, r = out.double(), ref.double()
    rep = torch.isfinite(r) & (r.abs() <= torch.finfo(out.dtype).max)
    nonfin = ~torch.isfinite(o) & rep
    if bool(nonfin.any()):
        i = nonfin.nonzero()[0].tolist()
        raise HarnessFailure(f"{what}: kernel produced {o[tuple(i)].item()} at {i} where the fp64 oracle is "
                             f"{r[tuple(i)].item():.6g} ({nonfin.sum().item()} non-finite elements)", case)
    err = torch.where(rep, (o - r).abs(), torch.zeros_like(o))
    mag = torch.where(rep, r.abs(), torch.zeros_like(r))
    E, M = _rows(err), _rows(mag)
    row_err, row_mag = E.amax(1), M.amax(1)
    ulps = spec.out_ulps if spec.out_ulps is not None else CFG.floor_ulps
    floor = ulps * eps_of(out.dtype) * row_mag
    acc = spec.accum(case) if callable(spec.accum) else spec.accum
    if acc is not None:
        adt, dname = acc
        n = case.dims.get(dname, 1) if isinstance(dname, str) else int(dname)
        floor = floor + CFG.accum_ulps * eps_of(adt) * math.sqrt(max(1, n)) * row_mag
    floor = torch.maximum(floor, torch.full_like(floor, torch.finfo(out.dtype).tiny))
    ref_err = torch.zeros_like(row_err)
    shown = []
    for label, b in bases:
        if b is None or tuple(b.shape) != tuple(ref.shape) or not b.is_floating_point():
            continue
        b = b.double()
        b_ok = (torch.isfinite(b) | ~rep).reshape(E.shape)
        berr = _rows(torch.where(rep, (b - r).abs(), torch.zeros_like(b))).amax(1)
        # rows where a reference itself overflowed give no information: it contributes nothing there
        berr = torch.where(b_ok.all(1), berr, torch.zeros_like(berr))
        ref_err = torch.maximum(ref_err, berr)
        shown.append((label, _rows(b)))
    allowed = torch.maximum(floor, factor * ref_err)
    bad = row_err > allowed
    if bool(bad.any()):
        ratio = (row_err / allowed.clamp_min(1e-300))
        w = int(torch.argmax(torch.where(bad, ratio, torch.zeros_like(ratio))))
        col = int(torch.argmax(E[w]))
        ob, rb = _rows(o)[w, col].item(), _rows(r)[w, col].item()
        refs = " ".join(f"{label}={t[w, col].item():.8g}" for label, t in shown) or "(no reference)"
        raise HarnessFailure(
            f"{what}: {int(bad.sum())}/{bad.numel()} rows exceed tolerance; worst row {w} col {col}: kernel={ob:.8g} "
            f"oracle={rb:.8g} {refs} "
            f"err={row_err[w].item():.3g} allowed={allowed[w].item():.3g} (x{ratio[w].item():.1f})", case)


def check_case(spec: KernelSpec, case: Case, *, fn=None, check_determinism=True):
    """Run kernel/oracle/baseline on ``case`` and assert the acceptance rule for outputs and gradients."""
    poison_allocator()
    try:
        k1 = run_impl(spec, case, "kernel", fn=fn, grad_layout=case.grad_layout, poison=0xFF)
    except HarnessFailure:
        raise
    except Exception as e:  # noqa: BLE001
        if _explicit_rejection(spec, case, e):
            return "rejected"
        raise HarnessFailure(f"kernel raised {type(e).__name__}: {e}\n{traceback.format_exc(limit=6)}", case) from e
    torch.cuda.synchronize()
    ref = run_impl(spec, case, "oracle")
    try:
        base = run_impl(spec, case, "baseline", grad_layout=case.grad_layout)
    except Exception:  # noqa: BLE001 - eager PyTorch may not support the dtype; fall back to the ulp floor
        base = None
    if spec.compare is None and len(k1.outs) != len(ref.outs):  # a custom compare defines its own structure
        raise HarnessFailure(f"kernel returned {len(k1.outs)} tensors, oracle {len(ref.outs)}", case)
    if spec.compare is not None:
        spec.compare(k1, ref, base, case)
    else:
        pert = run_impl(spec, case, "perturbed")
        bn = f"eager-{case.dtype}"

        def refs(get):
            return [(bn, get(base) if base else None), ("perturbed-oracle", get(pert))]

        for i, (o, r) in enumerate(zip(k1.outs, ref.outs)):
            compare(spec, case, f"output[{i}]", o, r,
                    refs(lambda x: x.outs[i] if i < len(x.outs) else None), CFG.fwd_factor)
        for name in spec.grads:
            compare(spec, case, f"grad[{name}]", k1.grads.get(name), ref.grads.get(name),
                    refs(lambda x: x.grads.get(name)), CFG.bwd_factor)
    if check_determinism and not spec.nondeterministic:
        poison_allocator()
        k2 = run_impl(spec, case, "kernel", fn=fn, grad_layout=case.grad_layout, poison=0x00)
        for i, (a, b) in enumerate(zip(k1.outs, k2.outs)):
            if not _bitwise_equal(a, b):
                raise HarnessFailure(f"output[{i}] differs bitwise between two identical runs "
                                     "(race, uninitialised read or nondeterministic reduction)", case)
        for name in spec.grads:
            a, b = k1.grads.get(name), k2.grads.get(name)
            if a is not None and b is not None and not _bitwise_equal(a, b):
                raise HarnessFailure(f"grad[{name}] differs bitwise between two identical runs", case)
    return "ok"


def _explicit_rejection(spec: KernelSpec, case: Case, e: Exception) -> bool:
    """Strided inputs may be rejected with an explicit Python error unless the spec promises to accept them."""
    msg = str(e)
    if "CUDA error" in msg or "illegal memory" in msg.lower() or "device-side assert" in msg:
        raise HarnessFailure(f"kernel crashed the device: {msg}", case) from e
    strided = case.layout != "contiguous" or case.grad_layout != "contiguous"
    return strided and spec.strided == "either" and isinstance(
        e, (AssertionError, ValueError, TypeError, NotImplementedError, RuntimeError))


# ----------------------------------------------------------------------------------------------------------- strategies


def dim_strategy(d: Dim):
    m = d.multiple
    ulo, uhi = -(-d.lo // m), d.hi // m
    special = set(PRIMES) | set(UNALIGNED) | {ulo, uhi}
    for p in range(0, 15):
        special |= {2 ** p - 1, 2 ** p, 2 ** p + 1}
    cands = sorted(v for v in special if ulo <= v <= uhi)
    return st.one_of(st.sampled_from(cands), st.integers(ulo, uhi)).map(lambda u: u * m)


@st.composite
def case_strategy(draw, spec: KernelSpec, *, layouts=("contiguous",), magnitudes=("normal",), grad_layouts=None,
                  mixed=False):
    dims = {k: draw(dim_strategy(v)) for k, v in spec.dims.items()}
    dtype = draw(st.sampled_from(spec.dtypes))
    mx = {}
    if mixed and spec.mixed:
        for name, alts in spec.mixed.items():
            if draw(st.booleans()):
                mx[name] = draw(st.sampled_from(alts))
    variant = {k: draw(st.sampled_from(v)) for k, v in spec.variants.items()}
    layout = draw(st.sampled_from(layouts))
    targets = []
    if layout != "contiguous":
        targets = draw(st.lists(st.sampled_from(spec.layout), min_size=1, unique=True)) if spec.layout else []
        if not targets:
            layout = "contiguous"
    gl = draw(st.sampled_from(grad_layouts)) if (grad_layouts and spec.grads) else "contiguous"
    mags = [m for m in magnitudes if m in spec.magnitudes] or ["normal"]
    mag = draw(st.sampled_from(mags))
    seed = draw(st.integers(0, 2 ** 31 - 1))
    return Case(spec.name, dims, dtype, mx, variant, layout, sorted(targets), gl, mag, seed)


def _settings(n):
    return settings(max_examples=n, deadline=None, print_blob=True, derandomize=False,
                    phases=(Phase.explicit, Phase.reuse, Phase.generate, Phase.target, Phase.shrink),
                    suppress_health_check=list(HealthCheck))


def _fits(spec: KernelSpec, case: Case) -> bool:
    try:
        m = materialize(spec, case)
    except _TooBig:
        return False
    return all(t.numel() <= CFG.max_numel for t in m.inputs.values() if isinstance(t, torch.Tensor))


class _TooBig(Exception):
    pass


def too_big(n: int):
    """Call from ``make_inputs`` to reject a case whose tensors would exceed the harness size cap."""
    if n > CFG.max_numel:
        raise _TooBig()


def corner_cases(spec: KernelSpec, *, layouts=("contiguous",), magnitudes=("normal",), grad_layouts=None,
                 mixed=False, limit: int = 12) -> list:
    """Deterministic cases that always run before the random ones. Hypothesis favours small shapes, so with a few
    examples it can miss bugs that only exist at size: a separate wide-row code path, fp16 accumulation that only
    drifts over thousands of terms. Shapes: every dim at its max, at its min, and odd just under the max (halved
    until the case fits the size cap); dtype, magnitude, layout and variant are swept round-robin over them."""
    def units(d, v):
        return max(-(-d.lo // d.multiple), min(d.hi // d.multiple, v))

    def shape(kind):
        out = {}
        for k, d in spec.dims.items():
            lo, hi = -(-d.lo // d.multiple), d.hi // d.multiple
            u = {"max": hi, "min": lo, "odd": hi - 1 if hi % 2 == 0 and hi - 1 >= lo else hi}[kind]
            out[k] = u * d.multiple
        return out

    mags = [m for m in magnitudes if m in spec.magnitudes] or ["normal"]
    lays = list(layouts) if spec.layout else ["contiguous"]
    gls = list(grad_layouts) if (grad_layouts and spec.grads) else ["contiguous"]
    variants = [dict(zip(spec.variants, vals)) for vals in zip(*[
        [v[i % len(v)] for i in range(max([len(v) for v in spec.variants.values()] or [1]))]
        for v in spec.variants.values()])] or [{}]
    n = min(limit, max(3, len(spec.dtypes), len(mags), len(lays), len(variants)))
    cases = []
    for i in range(n):
        dims = shape(("max", "odd", "min")[i % 3])
        lay = lays[i % len(lays)]
        c = Case(spec.name, dims, spec.dtypes[i % len(spec.dtypes)], {}, variants[i % len(variants)], lay,
                 sorted(spec.layout) if lay != "contiguous" else [], gls[i % len(gls)], mags[i % len(mags)], i)
        for _ in range(64):  # shrink the largest dim until it fits (keeping it odd for the odd shape)
            if _fits(spec, c):
                cases.append(c)
                break
            k = max(c.dims, key=lambda k: c.dims[k] // spec.dims[k].multiple)
            d = spec.dims[k]
            u = c.dims[k] // d.multiple
            if u <= -(-d.lo // d.multiple):
                break
            u = units(d, u // 2)
            if i % 3 == 1 and u % 2 == 0 and u - 1 >= -(-d.lo // d.multiple):
                u -= 1
            c = dataclasses.replace(c, dims={**c.dims, k: u * d.multiple})
    return cases


def run_property(spec: KernelSpec, n: int, **strategy_kw):
    for case in corner_cases(spec, **strategy_kw):
        check_case(spec, case)

    @_settings(n)
    @given(case_strategy(spec, **strategy_kw))
    def prop(case):
        assume(_fits(spec, case))
        note(f"case: {case.to_json()}")
        check_case(spec, case)

    prop()


# ----------------------------------------------------------------------------------------------------------- properties


def prop_boundary(spec: KernelSpec):
    run_property(spec, CFG.max_examples)


def prop_layout(spec: KernelSpec):
    if not spec.layout and not spec.grads:
        import pytest
        pytest.skip("spec has no stride-fuzzable inputs or gradients")
    run_property(spec, CFG.max_examples, layouts=LAYOUTS[1:] if spec.layout else ("contiguous",),
                 grad_layouts=GRAD_LAYOUTS)


def prop_extremes(spec: KernelSpec):
    mags = tuple(m for m in spec.magnitudes if m != "normal")
    if not mags and not spec.mixed:
        import pytest
        pytest.skip("op is not defined for extreme magnitudes or mixed dtypes")
    run_property(spec, CFG.max_examples, magnitudes=mags or ("normal",), mixed=True)


def prop_invalid(spec: KernelSpec):
    """Inputs outside the op's contract must raise; silently returning garbage is a failure."""
    import pytest
    if spec.invalid is None:
        pytest.skip("spec declares no invalid-input contract")

    @_settings(max(4, CFG.max_examples // 4))
    @given(case_strategy(spec))
    def prop(case):
        note(f"case: {case.to_json()}")
        try:
            inputs = spec.invalid(Gen(case))
        except _TooBig:
            assume(False)
        if inputs is None:
            assume(False)
        try:
            spec.fn(**inputs)
            torch.cuda.synchronize()
        except HarnessFailure:
            raise
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "CUDA error" in msg or "illegal memory" in msg.lower():
                raise HarnessFailure(f"invalid input crashed the device instead of raising: {msg}", case) from e
            return
        raise HarnessFailure("invalid input was accepted silently (expected an explicit error)", case)

    prop()


def prop_autograd_compile(spec: KernelSpec):
    """opcheck for torch.library ops; torch.compile'd call (fwd + bwd) vs the fp64 oracle."""
    import pytest
    if spec.op is not None:
        case = case_strategy(spec).example()
        m = materialize(spec, case)
        torch.library.opcheck(spec.op, tuple(m.inputs.values()))
    if not spec.compile:
        pytest.skip(f"torch.compile not applicable: {spec.notes or 'declared by spec'}")
    import torch._dynamo

    def compiled(**kw):
        return torch.compile(spec.fn, dynamic=False)(**kw)

    @_settings(CFG.compile_examples)
    @given(case_strategy(spec))
    def prop(case):
        assume(_fits(spec, case))
        note(f"case: {case.to_json()}")
        torch._dynamo.reset()
        check_case(spec, case, fn=compiled, check_determinism=False)

    prop()


# ----------------------------------------------------------------------------------------------------------- training


def train_parity(spec: KernelSpec, case: Case, steps: int | None = None):
    """50-step AdamW over perturbations of the ``grads`` inputs; loss = mean((out - target)^2) over every output.

    The same initial point and targets are run through the kernel (target dtype), the fp64 oracle and the eager
    baseline (target dtype). Kernel drift from the oracle must stay within ``drift_factor`` x baseline drift,
    or within ``drift_floor_ulps`` ulps of the dtype.
    """
    steps = steps or CFG.drift_steps
    traj = {}
    for impl in ("oracle", "baseline", "kernel"):
        m = materialize(spec, case)
        base_inputs = m.inputs
        ad = torch.float64 if impl == "oracle" else None
        params, fixed = {}, {}
        for k, v in base_inputs.items():
            if k in spec.grads and isinstance(v, torch.Tensor):
                params[k] = torch.zeros(v.shape, dtype=torch.float64 if impl == "oracle" else torch.float32,
                                        device=v.device, requires_grad=True)
            fixed[k] = _upcast(v) if impl == "oracle" else v
        tg = torch.Generator(device="cuda").manual_seed(case.seed + 104729)
        opt = torch.optim.AdamW(list(params.values()), lr=CFG.drift_lr, weight_decay=0.01)
        call = spec.fn if impl == "kernel" else spec.ref_fn
        losses, targets = [], None
        for _ in range(steps):
            kw = dict(fixed)
            for k, p in params.items():
                x0 = fixed[k]
                kw[k] = (x0.to(p.dtype) + p).to(ad or x0.dtype)
            outs = [o for o in _tensors(call(**kw)) if o.is_floating_point()]
            if targets is None:
                targets = [torch.randn(o.shape, generator=tg, device=o.device, dtype=torch.float32) for o in outs]
            # sum / max(1, n): an empty batch contributes 0 (``.mean()`` of nothing is NaN in the harness, not the kernel)
            loss = sum(((o.to(ad or torch.float32) - t.to(ad or torch.float32)) ** 2).sum() / max(1, o.numel())
                       for o, t in zip(outs, targets))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        traj[impl] = (torch.tensor(losses, dtype=torch.float64),
                      {k: p.detach().double() for k, p in params.items()})
    lo, po = traj["oracle"]
    dt = DTYPES[case.dtype]
    floor = CFG.drift_floor_ulps * eps_of(dt)
    for impl in ("kernel",):
        lk, pk = traj[impl]
        lb, pb = traj["baseline"]
        if not torch.isfinite(lk).all():
            raise HarnessFailure(f"training loss became non-finite at step {int((~torch.isfinite(lk)).nonzero()[0])}",
                                 case)
        rel = lambda a: ((a - lo).abs() / lo.abs().clamp_min(1e-12)).max().item()  # noqa: E731
        dk, db = rel(lk), rel(lb)
        if dk > max(CFG.drift_factor * db, floor):
            raise HarnessFailure(f"loss trajectory drift {dk:.3g} vs eager-{case.dtype} {db:.3g} "
                                 f"(allowed {max(CFG.drift_factor * db, floor):.3g}); kernel losses "
                                 f"{lk[[0, steps // 2, -1]].tolist()} oracle {lo[[0, steps // 2, -1]].tolist()}", case)
        for k in po:
            no = po[k].norm().item()
            nk, nb = pk[k].norm().item(), pb[k].norm().item()
            ek = abs(nk - no) / max(no, 1e-12)
            eb = abs(nb - no) / max(no, 1e-12)
            if ek > max(CFG.drift_factor * eb, floor):
                raise HarnessFailure(f"final param norm of '{k}' drifts {ek:.3g} from fp64 (eager-{case.dtype}: "
                                     f"{eb:.3g}); norms kernel={nk:.6g} oracle={no:.6g}", case)


def prop_training(spec: KernelSpec):
    import pytest
    if not spec.train:
        pytest.skip("op has no trainable inputs (no backward)")

    @_settings(max(2, CFG.max_examples // 8))
    @given(case_strategy(spec))
    def prop(case):
        assume(_fits(spec, case))
        note(f"case: {case.to_json()}")
        train_parity(spec, case)

    prop()


# ----------------------------------------------------------------------------------------------------------- pytest glue

PROPERTIES = {
    "boundary": prop_boundary,
    "layout": prop_layout,
    "extremes": prop_extremes,
    "invalid": prop_invalid,
    "autograd_compile": prop_autograd_compile,
    "training": prop_training,
}


def make_tests(specs: list[KernelSpec], namespace: dict):
    """Inject ``test_<property>[spec]`` tests and ``test_replay`` into a test module's namespace."""
    import pytest

    if given is None:
        namespace["test_harness"] = pytest.mark.skip("hypothesis is not installed")(lambda: None)
        return
    by_name = {s.name: s for s in specs}
    assert len(by_name) == len(specs), "duplicate spec names"

    def mk(prop):
        @pytest.mark.parametrize("spec", specs, ids=[s.name for s in specs])
        def test(spec):
            reason = spec.skip_reason()
            if reason:
                pytest.skip(reason)
            prop(spec)
        return test

    for pname, prop in PROPERTIES.items():
        namespace[f"test_{pname}"] = mk(prop)

    def test_replay():
        s = os.environ.get("HARNESS_REPLAY")
        if not s:
            pytest.skip("set HARNESS_REPLAY='<case json>' to replay a failing case")
        case = Case.from_json(s)
        spec = by_name[case.spec]
        if os.environ.get("HARNESS_REPLAY_TRAIN"):
            train_parity(spec, case)
        else:
            check_case(spec, case)

    namespace["test_replay"] = test_replay


@contextlib.contextmanager
def tf32(enabled: bool):
    # new fp32_precision API only: the legacy allow_tf32 getter raises once the new API has been used in-process
    prev = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "tf32" if enabled else "ieee"
    try:
        yield
    finally:
        torch.backends.cuda.matmul.fp32_precision = prev
