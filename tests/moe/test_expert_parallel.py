"""Expert parallelism: the ranks' partial outputs of one GGUF MoE layer add up to the unsplit layer's, on every compute path."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from freetoken.distributed.peer import expert_range
from freetoken.models.gguf.experts import load_gguf_expert_banks
from freetoken.moe.bench_profile import shared_cpu_row
from freetoken.moe.cpu_executor import CpuMoeExecutor
from freetoken.moe.host_banks import HostResidency
from freetoken.moe.offload_cache import OffloadMoeCache

from test_lora_format import ADAPTER_KV, F32, _write

from .test_unfused_mapped_experts import Q8_0, _ensure_tp1, _load_banks, _make_gguf

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
L, E, H, I, TOPK = 3, 16, 256, 128, 4
PATHS = ["prefill_overlap", "prefill_hit_d2d", "prefill_materialize", "prefill_mapped", "prefill_sparse", "offload", "hybrid", "cpu", "resident", "resident_prefill"]


def test_ranges_cover_every_expert_once():
    for size in (2, 3, 5):
        ids = [i for r in range(size) for i in range(*expert_range(r, size, 256))]
        assert ids == list(range(256))
    for split in ((1, 3), (3, 1), (1, 1000), (1000, 1), (1, 1, 1000)):
        parts = [expert_range(r, len(split), 16, split) for r in range(len(split))]
        assert [i for part in parts for i in range(*part)] == list(range(16)) and all(lo < hi for lo, hi in parts)
    assert expert_range(0, 2, 256, (1, 3)) == (0, 64)
    with pytest.raises(ValueError):
        expert_range(0, 2, 256, (1, 2, 3))


def _layer(layer_id: int, target: str, resident: bool = False):
    from freetoken.layers.moe import MoELayer, OffloadMoELayer
    from freetoken.layers.quantization.configs.gguf import GGUFConfig
    from freetoken.layers.quantization.names import NameMap

    types = {f"blk.{layer_id}.ffn_{p}_exps.weight": Q8_0 for p in ("gate", "up", "down")}
    parts = tuple(f"experts.0.{p}_proj" for p in ("gate", "up", "down"))
    quant = GGUFConfig(
        types, lambda name, _: (f"blk.{layer_id}.ffn_{name.split('.')[-1].removesuffix('_proj')}_exps",),
        name_map=NameMap(packed=(("experts", parts),)),
    )
    if resident:
        return MoELayer(E, TOPK, H, I, layer_id=layer_id, quant_config=quant, prefix=f"model.layers.{layer_id}.mlp.experts")
    return OffloadMoELayer(layer_id, E, TOPK, H, I, decode_target=target, quant_config=quant, prefix=f"model.layers.{layer_id}.mlp.experts")


def _write_expert_adapters(tmp_path) -> list[str]:
    """Two adapters: every expert of every layer, and a sparse one with experts of the first rank only."""
    rng = np.random.default_rng(7)

    def write(name, rank, experts):
        tensors = {}
        for layer in range(L):
            for part, n_in, n_out in (("gate", H, I), ("up", H, I), ("down", I, H)):
                a, b = np.zeros((E, rank, n_in), np.float32), np.zeros((E, n_out, rank), np.float32)
                a[experts] = rng.normal(0, 0.1, (len(experts), rank, n_in))
                b[experts] = rng.normal(0, 0.1, (len(experts), n_out, rank))
                for kind, arr in (("a", a), ("b", b)):
                    tensors[f"blk.{layer}.ffn_{part}_exps.weight.lora_{kind}"] = (F32, arr, arr.tobytes())
        return str(_write(tmp_path / name, dict(ADAPTER_KV), tensors))

    return [write("dense.gguf", 4, list(range(E))), write("sparse.gguf", 2, [0, 3])]


def _attach_adapters(layers, paths, owned, rows):
    """The production loader on bare MoE layers; every row runs both adapters at its own strength."""
    from freetoken import lora
    from freetoken.layers.base import BaseOP, OPList

    class Model(BaseOP):
        def __init__(self):
            self.layers = OPList(layers)

    state = lora.load_adapters(
        Model(), SimpleNamespace(num_layers=0), paths, torch.device("cuda"), max_rows=rows, expert_range=owned,
    )
    state.scales[:, 0] = torch.linspace(0.5, 2.0, rows)
    state.scales[:, 1] = torch.linspace(3.0, 0.0, rows)
    return state


def _run(path, banks, owned, xs, weights, ids, monkeypatch, adapters=None):
    """Every layer's output for each input, on the given compute path with the given experts."""
    from freetoken.core import Context, set_global_ctx  # noqa: F401
    from freetoken.layers import moe

    device = torch.device("cuda")
    if path.startswith("resident"):
        return _run_resident(path, banks, owned, xs, weights, ids, monkeypatch, adapters)
    prefill = path.startswith("prefill")
    target = {"hybrid": "hybrid", "cpu": "cpu"}.get(path, "gpu")
    mapped = path == "prefill_mapped"
    if mapped:
        target = "cpu"
    monkeypatch.setattr(moe, "_SPARSE_PREFILL_MAX_TOKENS", 1024 if path == "prefill_sparse" else 0)
    monkeypatch.setattr(moe, "get_global_ctx", lambda: SimpleNamespace(batch=SimpleNamespace(is_prefill=prefill)))
    cache = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=max((5 if path == "prefill_hit_d2d" else 2) * E, xs[0].shape[0] * TOPK if path == "prefill_sparse" else 0), device=device, quant_format=banks.quant_format, decode_target=target,
        hybrid_max_fetch=1, prefill_overlap=path in ("prefill_overlap", "prefill_hit_d2d"),
        prefill_hit_d2d=path == "prefill_hit_d2d", expert_range=owned,
    )
    if target == "cpu":
        cache.cpu_layer_ids = frozenset(range(L))
    cache.set_bank_sources(
        banks.sources, layer_residency=[HostResidency.PAGEABLE.value] * L if mapped else None,
        layer_tags=banks.layer_tags, row_tail_bytes=banks.row_tail_bytes, split_sources=banks.split_sources,
    )
    cache.reset()
    if target != "gpu":
        cache.set_cpu_executor(CpuMoeExecutor(
            cache, top_k=TOPK, activation="silu", apply_router_weight_on_input=False, num_threads=2, max_tokens=8, device=device,
            layer_formats=[("gguf", {"gate_up_type": Q8_0, "down_type": Q8_0})] * L,
        ))
    layers = [_layer(i, target) for i in range(L)]
    for layer in layers:
        layer.offload_cache, layer.expert_range = cache, owned
    if adapters:
        state = _attach_adapters(layers, adapters, owned, xs[0].shape[0])
        assert state.has_expert_lora
        for layer in layers:
            held = int(layer._expert_lora.zero_slot)
            assert held == (E if owned is None else owned[1] - owned[0]), "a GPU loads the adapters of its own experts only"
    if path == "prefill_hit_d2d":
        # layer 1's experts are cached above the staging buffers: the owned ones become hits
        lo, hi = owned or (0, E)
        monkeypatch.setattr(moe, "get_global_ctx", lambda: SimpleNamespace(batch=SimpleNamespace(is_prefill=False)))
        filler = torch.arange(lo, hi, device=device, dtype=torch.int32)
        cache.usage[: 2 * E] = 1 << 40  # victims come from above the staging slots
        for layer in (0, 2, 1):
            for some in filler.split(TOPK):
                w = torch.ones(1, len(some), device=device)
                cache.ensure_active_experts(layer, some.view(1, -1).clone(), w)
                cache.copy_missing()
        monkeypatch.setattr(moe, "get_global_ctx", lambda: SimpleNamespace(batch=SimpleNamespace(is_prefill=True)))
    out = []
    for step, x in enumerate(xs):
        for layer in layers:
            out.append(layer.routed_forward(x.clone(), weights[step].clone(), ids[step].clone()).float().cpu())
    if path == "prefill_hit_d2d":
        assert cache._prefill_hit_d2d_active and cache.prefill_hit_rows > 0
    return out


def _run_resident(path, banks, owned, xs, weights, ids, monkeypatch, adapters):
    from freetoken.layers import moe
    from freetoken.moe.expert_banks import attach_resident_banks

    monkeypatch.setattr(moe, "get_global_ctx", lambda: SimpleNamespace(batch=SimpleNamespace(is_prefill=path == "resident_prefill")))
    layers = [_layer(i, "gpu", resident=True) for i in range(L)]
    for layer in layers:
        layer.expert_range = owned
    attach_resident_banks(layers, banks)
    if adapters:
        _attach_adapters(layers, adapters, owned, xs[0].shape[0])
    return [
        layer.routed_forward(x.clone(), weights[step].clone(), ids[step].clone()).float().cpu()
        for step, x in enumerate(xs) for layer in layers
    ]


def test_shared_cpu_row_scales_the_full_machine_row():
    rows = {"g:8x4:top2:t12": {"cpu_moe_gbs": 40.0, "pcie_gather_gbs": 10.0}, "g:8x4:top2:t4": {"cpu_moe_gbs": 20.0, "pcie_gather_gbs": 10.0}}
    assert shared_cpu_row(rows, "g:8x4:top2:t6", 2) == {"cpu_moe_gbs": 20.0, "pcie_gather_gbs": 10.0}
    assert shared_cpu_row(rows, "g:8x4:top2:t4", 2) is rows["g:8x4:top2:t4"]
    assert shared_cpu_row(rows, "g:8x4:top2:t6", 1) is None and shared_cpu_row(rows, "other:8x4:top2:t6", 2) is None
    assert rows["g:8x4:top2:t12"]["cpu_moe_gbs"] == 40.0


@pytest.mark.parametrize("path", [p for p in PATHS if p != "cpu"])
@pytest.mark.parametrize("size", [2, 3])
def test_partial_outputs_add_up_with_expert_adapters(tmp_path, monkeypatch, path, size):
    from freetoken import lora

    monkeypatch.setattr(lora, "STATE", None)
    _check_partial_outputs(tmp_path, monkeypatch, path, size, _write_expert_adapters(tmp_path))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("size", [2, 3])
def test_partial_outputs_add_up(tmp_path, monkeypatch, path, size):
    _check_partial_outputs(tmp_path, monkeypatch, path, size)


@pytest.mark.parametrize("path", PATHS)
def test_unequal_shares_add_up(tmp_path, monkeypatch, path):
    _check_partial_outputs(tmp_path, monkeypatch, path, 2, split=(3, 5))


@pytest.mark.parametrize("rows", [65, 200, 384])
def test_sparse_prefill_of_a_longer_prompt_adds_up(tmp_path, monkeypatch, rows):
    """Up to 384 tokens take the slot cache, not whole layers."""
    calls = []
    real = OffloadMoeCache.ensure_active_experts
    monkeypatch.setattr(OffloadMoeCache, "ensure_active_experts", lambda self, *a: calls.append(a[1].shape[0]) or real(self, *a))
    _check_partial_outputs(tmp_path, monkeypatch, "prefill_sparse", 2, rows=rows)
    assert calls == [rows] * (2 * 4 * L)  # both ranks, four inputs


def _check_partial_outputs(tmp_path, monkeypatch, path, size, adapters=None, split=(), rows=None):
    _ensure_tp1()
    _make_gguf(tmp_path / "m.gguf", num_layers=L, H=H, I=I, E=E, seed=3)
    device = torch.device("cuda") if path.startswith("resident") else None
    banks = _load_banks(tmp_path / "m.gguf", L, mapped=path == "prefill_mapped") if device is None else load_gguf_expert_banks(str(tmp_path / "m.gguf"), L, device=device)
    rows = rows or (200 if path in ("resident_prefill", "prefill_overlap", "prefill_hit_d2d", "prefill_materialize", "prefill_mapped") else 4)
    gen = torch.Generator(device="cuda").manual_seed(1)
    xs, weights, ids = [], [], []
    for _ in range(4):
        xs.append(torch.randn(rows, H, device="cuda", generator=gen).to(torch.bfloat16))
        weights.append(torch.rand(rows, TOPK, device="cuda", generator=gen).softmax(-1))
        ids.append(torch.rand(rows, E, device="cuda", generator=gen).topk(TOPK, dim=-1).indices.to(torch.int32))
    ids[1][0] = torch.arange(TOPK, dtype=torch.int32)  # a token whose experts all belong to the first rank

    whole = _run(path, banks, None, xs, weights, ids, monkeypatch, adapters)
    if adapters:
        base = _run(path, banks, None, xs, weights, ids, monkeypatch)
        assert all((a - b).abs().max() > 0.05 * b.abs().max() for a, b in zip(whole, base)), "the adapters change nothing"
    parts = []
    for r in range(size):
        owned = expert_range(r, size, E, split)
        if path != "prefill_mapped":  # each rank's banks hold its own experts only
            banks = load_gguf_expert_banks(str(tmp_path / "m.gguf"), L, expert_range=owned, device=device)
            others = [e for e in range(E) if not owned[0] <= e < owned[1]]
            if device is not None:
                assert all(len(b) == owned[1] - owned[0] for role in ("gate_up", "down") for b in banks.sources[role])
            else:
                assert all(not b[others].any() for role in ("gate_up", "down") for b in banks.sources[role])
        parts.append(_run(path, banks, owned, xs, weights, ids, monkeypatch, adapters))
    for i, want in enumerate(whole):
        got = sum(p[i] for p in parts)
        assert want.abs().max() > 0
        assert all(p[i].abs().max() > 0 for p in parts), "a rank computed nothing"
        if path in ("hybrid", "cpu") and not adapters:  # the CPU returns its part in bf16, and may take other experts than in the unsplit run
            np.testing.assert_allclose(got.numpy(), want.numpy(), atol=0.012 * float(want.abs().max()))
        else:  # the parts are fp32: only the order of an fp32 sum differs, which moves a rounded value by one bf16 step at most
            step = (got.to(torch.bfloat16).view(torch.int16).int() - want.to(torch.bfloat16).view(torch.int16).int()).abs()
            assert (step == 0).float().mean() > 0.999
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=2**-7, atol=1e-5 * float(want.abs().max()))
