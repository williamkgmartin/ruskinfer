"""Kernels that take rows of tokens accept an empty batch, whatever strides torch gives the empty tensor."""

import pytest
import torch

from freetoken.kernel.fla.l2norm import l2norm_fwd
from freetoken.kernel.fla.layernorm_gated import rms_norm_gated
from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid
from freetoken.kernel.triton.norm import fused_add_rmsnorm, gemma_fused_add_rmsnorm, gemma_rmsnorm, rmsnorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _empty(dim, strided):
    x = torch.empty(0, dim, dtype=torch.bfloat16, device="cuda")
    return x.as_strided((0, dim), (1, 0)) if strided else x


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("dim", [1, 2, 1024])
def test_empty_batch(dim, strided):
    x, w = _empty(dim, strided), torch.ones(dim, dtype=torch.bfloat16, device="cuda")
    y = l2norm_fwd(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert l2norm_fwd(x, output_dtype=torch.float32).dtype == torch.float32
    for z in (None, _empty(dim, strided)):
        y = rms_norm_gated(x=x, weight=w, bias=None, z=z, is_rms_norm=True)
        assert y.shape == x.shape and y.dtype == x.dtype
    gate = shared_gate_sigmoid(x, w)
    assert gate.shape == (0,) and gate.dtype == torch.float32
    y = shared_gate_mul_add(x, _empty(dim, strided), gate)
    assert y.shape == x.shape and y.dtype == x.dtype
    for norm, add_norm in ((rmsnorm, fused_add_rmsnorm), (gemma_rmsnorm, gemma_fused_add_rmsnorm)):
        y = norm(x, w)
        assert y.shape == x.shape and y.dtype == x.dtype
        out = _empty(dim, strided)
        assert norm(x, w, out=out) is out
        add_norm(x, _empty(dim, strided), w)
