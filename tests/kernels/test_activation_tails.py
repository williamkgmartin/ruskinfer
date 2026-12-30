"""Swish / GELU on inputs the kernel fuzzer does not single out: infinities and the negative tail, in fp32."""
import math

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

F64 = torch.float64


def _run(kind, x, up=1.0):
    from freetoken.kernel.triton import activation as A
    f = {"silu": A.silu_and_mul, "gelu": A.gelu_and_mul, "gelu_tanh": A.gelu_tanh_and_mul}[kind]
    x = x.cuda().reshape(1, -1)
    return f(torch.cat([x, torch.full_like(x, up)], 1))[0].cpu()


def _exact(kind, x):
    x = x.to(F64)
    if kind == "gelu":
        return 0.5 * x * torch.erfc(-x * math.sqrt(0.5))
    z = x if kind == "silu" else 2 * math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)
    return x * torch.sigmoid(z)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kind", ["silu", "gelu", "gelu_tanh"])
def test_infinite_and_huge_inputs(kind, dtype):
    big = torch.finfo(dtype).max
    y = _run(kind, torch.tensor([float("inf"), big, -big, 0.0], dtype=dtype))
    assert y[0] == float("inf") and y[1] == big and y[2] == 0 and y[3] == 0


# (lo, hi) stops where the result goes subnormal
@pytest.mark.parametrize("kind,lo,hi", [("silu", -91.0, -1e-3), ("gelu", -12.9, -1e-3), ("gelu_tanh", -10.1, -1e-3),
                                        ("silu", 1e-3, 100.0), ("gelu", 1e-3, 20.0), ("gelu_tanh", 1e-3, 20.0)])
def test_relative_error(kind, lo, hi):
    x = torch.linspace(lo, hi, 400001, dtype=torch.float32)
    e = _exact(kind, x)
    ulp = ((_run(kind, x).to(F64) - e).abs() / e.abs()).max().item() / torch.finfo(torch.float32).eps
    assert ulp <= 8, f"{kind}: {ulp:.1f} eps"


@pytest.mark.parametrize("kind,lo,up", [("silu", -120.0, 2.0 ** 60), ("gelu", -15.0, 2.0 ** 60),
                                        ("gelu_tanh", -11.3, 2.0 ** 60), ("gelu_tanh", -12.5, 2.0 ** 120)])
def test_relative_error_with_large_up(kind, lo, up):
    """act(gate) alone is subnormal at the low end, act(gate) * up is not. Below ``lo`` the second factor goes subnormal too."""
    x = torch.linspace(lo, -1.0, 400001, dtype=torch.float32)
    e = _exact(kind, x) * up
    assert e.abs().min() > torch.finfo(torch.float32).tiny
    ulp = ((_run(kind, x, up).to(F64) - e).abs() / e.abs()).max().item() / torch.finfo(torch.float32).eps
    assert ulp <= 8, f"{kind}: {ulp:.1f} eps"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("kind", ["silu", "gelu", "gelu_tanh"])
def test_huge_gate_and_up_do_not_overflow(kind, dtype):
    """act(gate) is 0 long before gate * up overflows."""
    x = torch.tensor([-200.0, -1e10, -1e36, -1e38], dtype=dtype)
    for up in (1e36, 1e38, -1e38):
        assert (_run(kind, x, up) == 0).all(), up
