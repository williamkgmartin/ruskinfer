"""Rows of a verify batch that nobody will read (behind an unlikely draft) cost no experts and change no other row."""

from types import SimpleNamespace

import pytest
import torch
from . import test_cpu_moe as cpu_moe
from .test_offload import _init_tp

from freetoken.core import Batch
from freetoken.layers import moe
from freetoken.layers.moe import OffloadMoELayer
from freetoken.layers.quantization import NoQuantConfig
from freetoken.moe.cpu_executor import CpuMoeExecutor
from freetoken.moe.offload_cache import OffloadMoeCache

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
E, H, I, K, ROWS = 32, 256, 128, 4, 4


def _layer(target, source, slots=40):
    _init_tp()
    layer = OffloadMoELayer(0, E, K, H, I, decode_target=target, quant_config=NoQuantConfig(), prefix="model.layers.0.mlp.experts")
    cache = OffloadMoeCache(
        num_layers=1, num_experts=E, cache_size=slots, device=torch.device("cuda"), decode_target=target,
        quant_format=source.quant_format, layout=layer.quant_method.layout(),
    )
    if target == "cpu":
        cache.cpu_layer_ids = frozenset([0])
    cache.set_bank_sources({k: [t if t.is_pinned() else t.clone().pin_memory() for t in v] for k, v in source.bank_sources.items()})
    if target != "gpu":
        cache.set_cpu_executor(CpuMoeExecutor(
            cache, top_k=K, activation="silu", apply_router_weight_on_input=False, num_threads=4, max_tokens=64, device=torch.device("cuda"),
        ))
    if target == "hybrid":
        cache.hybrid_max_fetch = 1
    layer.offload_cache = cache
    return layer, cache


def _run(layer, x, w, ids, phase="verify"):
    batch = Batch(reqs=[None] * (x.shape[0] // ROWS), phase=phase, rows_per_req=ROWS)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(moe, "get_global_ctx", lambda: SimpleNamespace(batch=batch))
        out = layer._decode_routed(x.clone(), w.clone(), ids.clone())
    torch.cuda.synchronize()  # the caller may drop the layer, whose CPU output buffer the GPU still reads
    return out


@pytest.mark.parametrize("target", ["gpu", "hybrid", "cpu"])
def test_dead_rows_need_no_experts_and_change_no_live_row(target):
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(2 * ROWS, H, generator=g) * 0.1).bfloat16().cuda()
    w = torch.rand(2 * ROWS, K, generator=g).cuda()
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(2 * ROWS)]).int().cuda()
    source = cpu_moe._make_cache(1, E, H, I)
    want = _run(_layer(target, source)[0], x, w, ids)
    live = torch.tensor([1, 1, 0, 0, 1, 0, 0, 0], dtype=torch.bool, device="cuda")
    layer, cache = _layer(target, source)
    cache.live_rows = torch.cat([live, live])  # longer than the batch, as the runner's is
    seen = []
    if target != "cpu":
        ensure = layer._ensure_routed if target == "gpu" else cache.ensure_experts_hybrid
        name, owner = ("_ensure_routed", layer) if target == "gpu" else ("ensure_experts_hybrid", cache)
        find = (lambda a: a[2]) if target == "gpu" else (lambda a: a[1])
        object.__setattr__(owner, name, lambda *a, **kw: (seen.append(find(a).clone()), ensure(*a, **kw))[1])
    on_cpu, executor = [], cache.cpu_executor
    if target != "gpu":
        name = "decode" if target == "cpu" else "decode_submit"
        submit = getattr(executor, name)
        setattr(executor, name, lambda l, x, w, ids: (on_cpu.append(ids.clone()), submit(l, x, w, ids))[1])
    got = _run(layer, x, w, ids)
    assert not got[~live].any()
    assert bool(on_cpu) == (target != "gpu") and all((i[~live] < 0).all() and (i[live] >= 0).any() for i in on_cpu)
    assert (got[live].float() - want[live].float()).abs().max() <= 0.02 * want.float().abs().max()
    for asked in seen:
        assert set(asked.flatten().tolist()) <= set(ids[live].flatten().tolist())
    assert target == "cpu" or seen
    # a decode or a prompt has no such rows, whatever the last verify left there
    plain = _run(layer, x[:ROWS], w[:ROWS], ids[:ROWS], phase="decode")
    assert (plain.float() - want[:ROWS].float()).abs().max() <= 0.02 * want.float().abs().max()


def test_without_live_rows_no_batch_is_needed():
    layer, cache = _layer("gpu", cpu_moe._make_cache(1, E, H, I))
    assert cache.live_rows is None
    x = torch.zeros(1, H, dtype=torch.bfloat16, device="cuda")
    layer._decode_routed(x, torch.ones(1, K, device="cuda"), torch.arange(K, dtype=torch.int32, device="cuda").view(1, K))
