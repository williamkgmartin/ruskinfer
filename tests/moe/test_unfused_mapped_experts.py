"""Ship-grade tests for zero-copy unfused page-cache / mmap expert serving (item 4):

1. Zero-copy layout, metadata & edge cases:
   - Pure unfused Q8_0 GGUF (meta merged descriptor, exact mmap offsets, identical slot geometry)
   - Mixed fused + unfused GGUF layers
   - Pure BF16 unfused GGUF (zero-copy mapped) vs F16 unfused GGUF (graceful pageable copy fallback)
   - Scaled unfused GGUF (gguf_scaled with per-expert .scale)
   - Multi-shard split GGUF (gate in shard 1, up + down in shard 2)
   - _check_mapped_fits & stale _cpu_moe ABI fallback
2. Bit-exact CPU MoE executor parity across activations, router-weight placement, batch sizes, -1 routes,
   mixed fused/unfused layers, scaled experts, and BF16 experts
3. MappedLru real page-cache tracking, eviction (mincore == 0), and refault parity across CpuMoeExecutor,
   LockedLayerFetch, and copy_unpinned_rows (full & sparse, verifying zeroed skipped rows)
4. CUDA graph capture + replay + cache rebuild E2E tests:
   - Hybrid decode on unfused mapped GGUF
   - Offload decode (executor=None) + routed-expert LoRA (full & sparse .lora_map) on unfused mapped GGUF
5. Validation / negative tests & planner/engine/locked_fetch integration tests
"""

from __future__ import annotations

import ctypes
import mmap
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from freetoken.kernel import _cpu_moe
from freetoken.models.gguf.experts import _check_mapped_fits, load_gguf_expert_banks
from freetoken.models.gguf.reader import gguf_tensor_index
from freetoken.moe.cpu_executor import CpuMoeExecutor
from freetoken.moe.host_banks import HostResidency, requested_residency
from freetoken.moe.locked_fetch import (
    LockedLayerFetch,
    fetch_plan,
    locked_fetch_max_rows,
    locked_fetch_wanted,
)
from freetoken.moe.offload_cache import OffloadMoeCache, bank_layouts, copy_unpinned_rows
from freetoken.ruskin_serve import ModelSummary, ServeHardware, plan_serve
from freetoken.third_party.gguf import GGMLQuantizationType, quants

PAGE = mmap.PAGESIZE
F32 = 0
F16 = 1
Q8_0 = 8
BF16 = 30
KV_U32, KV_F32, KV_STRING = 4, 6, 8


def _ensure_tp1() -> None:
    from freetoken.distributed import get_tp_info, set_tp_info

    try:
        get_tp_info()
    except RuntimeError:
        set_tp_info(0, 1)


@pytest.fixture(autouse=True)
def _reset_mapped_lru_after_test():
    yield
    if hasattr(_cpu_moe, "mapped_set_budget"):
        _cpu_moe.mapped_set_budget(0)


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _kv_str(k: str, v: str) -> bytes:
    return _s(k) + struct.pack("<I", KV_STRING) + _s(v)


def _kv_u32(k: str, v: int) -> bytes:
    return _s(k) + struct.pack("<II", KV_U32, v)


def _kv_f32(k: str, v: float) -> bytes:
    return _s(k) + struct.pack("<If", KV_F32, float(v))


def _write_gguf(path: Path, tensors: list[tuple[str, list[int], int, bytes]], kvs: list[bytes]) -> None:
    infos, data, off = b"", bytearray(), 0
    for name, dims, t, raw in tensors:
        pad = (-off) % 32
        data += b"\0" * pad
        off += pad
        infos += (
            _s(name)
            + struct.pack("<I", len(dims))
            + b"".join(struct.pack("<Q", d) for d in dims)
            + struct.pack("<IQ", t, off)
        )
        data += raw
        off += len(raw)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    head += b"\0" * ((-len(head)) % 32)
    path.write_bytes(head + bytes(data))


def _q8(arr: np.ndarray) -> np.ndarray:
    return quants.quantize(arr.astype(np.float32), GGMLQuantizationType.Q8_0)


def _make_gguf(
    path: Path,
    *,
    num_layers: int = 4,
    H: int = 64,
    I: int = 32,
    E: int = 8,
    fused_layers: set[int] | None = None,
    scaled: bool = False,
    dtype_mode: str = "q8",  # "q8", "bf16", "f16"
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    fused_layers = fused_layers or set()
    tensors = []
    expected_scales = {}
    for l in range(num_layers):
        g_f = (rng.standard_normal((E, I, H)) * 0.1).astype(np.float32)
        u_f = (rng.standard_normal((E, I, H)) * 0.1).astype(np.float32)
        d_f = (rng.standard_normal((E, H, I)) * 0.1).astype(np.float32)
        if dtype_mode == "q8":
            ty = Q8_0
            g_b, u_b, d_b = _q8(g_f), _q8(u_f), _q8(d_f)
        elif dtype_mode == "bf16":
            ty = BF16
            g_b = torch.from_numpy(g_f).to(torch.bfloat16).view(torch.uint16).numpy()
            u_b = torch.from_numpy(u_f).to(torch.bfloat16).view(torch.uint16).numpy()
            d_b = torch.from_numpy(d_f).to(torch.bfloat16).view(torch.uint16).numpy()
        elif dtype_mode == "f16":
            ty = F16
            g_b, u_b, d_b = g_f.astype(np.float16), u_f.astype(np.float16), d_f.astype(np.float16)
        else:
            raise ValueError(dtype_mode)

        if l in fused_layers:
            gu_b = np.concatenate([g_b, u_b], axis=1)
            tensors.append((f"blk.{l}.ffn_gate_up_exps.weight", [H, 2 * I, E], ty, gu_b.tobytes()))
            if scaled:
                sg = (rng.uniform(0.5, 2.0, size=(E,))).astype(np.float32)
                tensors.append((f"blk.{l}.ffn_gate_up_exps.scale", [E], F32, sg.tobytes()))
                expected_scales[l] = (sg, sg)
        else:
            tensors.append((f"blk.{l}.ffn_gate_exps.weight", [H, I, E], ty, g_b.tobytes()))
            tensors.append((f"blk.{l}.ffn_up_exps.weight", [H, I, E], ty, u_b.tobytes()))
            if scaled:
                sg = (rng.uniform(0.5, 2.0, size=(E,))).astype(np.float32)
                su = (rng.uniform(0.5, 2.0, size=(E,))).astype(np.float32)
                tensors.append((f"blk.{l}.ffn_gate_exps.scale", [E], F32, sg.tobytes()))
                tensors.append((f"blk.{l}.ffn_up_exps.scale", [E], F32, su.tobytes()))
                expected_scales[l] = (sg, su)
        tensors.append((f"blk.{l}.ffn_down_exps.weight", [I, H, E], ty, d_b.tobytes()))
        if scaled:
            sd = (rng.uniform(0.5, 2.0, size=(E,))).astype(np.float32)
            tensors.append((f"blk.{l}.ffn_down_exps.scale", [E], F32, sd.tobytes()))
            expected_scales[l] = (*expected_scales[l], sd)
    _write_gguf(path, tensors, [_kv_str("general.architecture", "qwen4exp")])
    return expected_scales


def _load_banks(path: Path, num_layers: int, *, mapped: bool):
    plan = [HostResidency.PAGEABLE.value] * num_layers if mapped else None
    with requested_residency(plan):
        return load_gguf_expert_banks(str(path), num_layers, mapped=mapped)


def _resident_pages(addr: int, nbytes: int) -> int:
    start = addr & ~(PAGE - 1)
    end = (addr + nbytes + PAGE - 1) & ~(PAGE - 1)
    length = end - start
    libc = ctypes.CDLL(None, use_errno=True)
    vec = (ctypes.c_ubyte * (length // PAGE))()
    assert libc.mincore(ctypes.c_void_p(start), ctypes.c_size_t(length), vec) == 0
    return sum(v & 1 for v in vec)


def _drop_file_cache(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def _wait_resident(addr: int, nbytes: int, timeout: float = 5.0) -> int:
    import time

    start = addr & ~(PAGE - 1)
    end = (addr + nbytes + PAGE - 1) & ~(PAGE - 1)
    want = (end - start) // PAGE
    deadline = time.time() + timeout
    while (n := _resident_pages(addr, nbytes)) < want and time.time() < deadline:
        time.sleep(0.01)
    return n


# ---------------------------------------------------------------------------
# 1. Zero-copy layout, metadata & edge cases
# ---------------------------------------------------------------------------


def test_unfused_q8_is_zero_copy_mapped_with_matching_geometry(tmp_path):
    from freetoken.engine.cache_budget import layer_bank_bytes, layer_slot_bytes
    from freetoken.moe.locked_fetch import staging_bytes

    p = tmp_path / "unfused_q8.gguf"
    _make_gguf(p, num_layers=3, H=64, I=32, E=8)
    ref = _load_banks(p, 3, mapped=False)
    got = _load_banks(p, 3, mapped=True)

    assert got.layer_residency == ["pageable"] * 3
    assert got.split_sources is not None and set(got.split_sources["gate_up"]) == {0, 1, 2}
    assert layer_bank_bytes(got.sources) == layer_bank_bytes(ref.sources)
    assert layer_slot_bytes(got.sources) == layer_slot_bytes(ref.sources)
    assert bank_layouts(got.sources, got.layer_tags) == bank_layouts(ref.sources, ref.layer_tags)
    assert staging_bytes(got.sources, 4) == staging_bytes(ref.sources, 4)

    idx = gguf_tensor_index(str(p))
    file_bytes = p.read_bytes()
    for l in range(3):
        assert got.sources["gate_up"][l].is_meta
        g_t, u_t = got.split_sources["gate_up"][l]
        assert not g_t.is_meta and not u_t.is_meta
        assert not g_t.is_pinned() and not u_t.is_pinned()
        gi = idx[f"blk.{l}.ffn_gate_exps.weight"]
        ui = idx[f"blk.{l}.ffn_up_exps.weight"]
        di = idx[f"blk.{l}.ffn_down_exps.weight"]
        assert g_t.numpy().tobytes() == file_bytes[gi.offset : gi.offset + gi.nbytes]
        assert u_t.numpy().tobytes() == file_bytes[ui.offset : ui.offset + ui.nbytes]
        assert got.sources["down"][l].numpy().tobytes() == file_bytes[di.offset : di.offset + di.nbytes]
        merged = torch.cat([g_t, u_t], dim=1)
        assert torch.equal(merged, ref.sources["gate_up"][l])
        assert torch.equal(got.sources["down"][l], ref.sources["down"][l])


def test_mixed_fused_unfused_and_bf16_and_f16_and_scaled_and_split_shards(tmp_path):
    # Mixed fused (0, 2) and unfused (1, 3)
    p_mix = tmp_path / "mix.gguf"
    _make_gguf(p_mix, num_layers=4, H=64, I=32, E=8, fused_layers={0, 2})
    b_mix = _load_banks(p_mix, 4, mapped=True)
    assert not b_mix.sources["gate_up"][0].is_meta
    assert b_mix.sources["gate_up"][1].is_meta
    assert not b_mix.sources["gate_up"][2].is_meta
    assert b_mix.sources["gate_up"][3].is_meta
    assert set(b_mix.split_sources["gate_up"]) == {1, 3}

    # Pure BF16 unfused -> zero-copy mapped
    p_bf16 = tmp_path / "bf16.gguf"
    _make_gguf(p_bf16, num_layers=2, H=64, I=32, E=4, dtype_mode="bf16")
    b_bf16_ref = _load_banks(p_bf16, 2, mapped=False)
    b_bf16 = _load_banks(p_bf16, 2, mapped=True)
    assert b_bf16.sources["gate_up"][0].is_meta
    assert b_bf16.split_sources is not None and set(b_bf16.split_sources["gate_up"]) == {0, 1}
    assert b_bf16.sources["down"][0].dtype == torch.bfloat16
    assert torch.equal(torch.cat(b_bf16.split_sources["gate_up"][0], dim=1), b_bf16_ref.sources["gate_up"][0])

    # F16 unfused -> graceful fallback to copied pageable BF16 banks
    p_f16 = tmp_path / "f16.gguf"
    _make_gguf(p_f16, num_layers=2, H=32, I=16, E=4, dtype_mode="f16")
    b_f16_ref = _load_banks(p_f16, 2, mapped=False)
    b_f16 = _load_banks(p_f16, 2, mapped=True)
    assert b_f16.split_sources is None
    assert not b_f16.sources["gate_up"][0].is_meta
    assert b_f16.sources["gate_up"][0].dtype == torch.bfloat16
    assert b_f16.layer_residency == ["pageable", "pageable"]
    assert torch.equal(b_f16.sources["gate_up"][0], b_f16_ref.sources["gate_up"][0])

    # Scaled unfused GGUF (gguf_scaled)
    p_sc = tmp_path / "scaled.gguf"
    scales = _make_gguf(p_sc, num_layers=2, H=64, I=32, E=4, scaled=True)
    b_sc_ref = _load_banks(p_sc, 2, mapped=False)
    b_sc = _load_banks(p_sc, 2, mapped=True)
    assert b_sc.quant_format == "gguf_scaled"
    assert b_sc.sources["gate_up"][0].is_meta
    assert torch.equal(b_sc.sources["global"][0], b_sc_ref.sources["global"][0])
    assert np.allclose(b_sc.sources["global"][0][:, 0].numpy(), scales[0][0])
    assert np.allclose(b_sc.sources["global"][0][:, 1].numpy(), scales[0][1])
    assert np.allclose(b_sc.sources["global"][0][:, 2].numpy(), scales[0][2])

    # Multi-shard split GGUF: gate in shard 1, up + down in shard 2
    rng = np.random.default_rng(11)
    H, I, E = 64, 32, 4
    g = _q8(rng.standard_normal((E, I, H)) * 0.1)
    u = _q8(rng.standard_normal((E, I, H)) * 0.1)
    d = _q8(rng.standard_normal((E, H, I)) * 0.1)
    s1 = tmp_path / "split-00001-of-00002.gguf"
    s2 = tmp_path / "split-00002-of-00002.gguf"
    _write_gguf(
        s1,
        [("blk.0.ffn_gate_exps.weight", [H, I, E], Q8_0, g.tobytes())],
        [_kv_str("general.architecture", "qwen4exp"), _kv_u32("split.count", 2)],
    )
    _write_gguf(
        s2,
        [
            ("blk.0.ffn_up_exps.weight", [H, I, E], Q8_0, u.tobytes()),
            ("blk.0.ffn_down_exps.weight", [I, H, E], Q8_0, d.tobytes()),
        ],
        [_kv_str("general.architecture", "qwen4exp"), _kv_u32("split.count", 2)],
    )
    b_split_ref = _load_banks(s1, 1, mapped=False)
    b_split = _load_banks(s1, 1, mapped=True)
    assert b_split.sources["gate_up"][0].is_meta
    assert torch.equal(torch.cat(b_split.split_sources["gate_up"][0], dim=1), b_split_ref.sources["gate_up"][0])
    assert torch.equal(b_split.sources["down"][0], b_split_ref.sources["down"][0])


def test_check_mapped_fits_and_stale_extension_fallback(tmp_path, monkeypatch):
    import builtins
    import io

    p_q8 = tmp_path / "q8.gguf"
    _make_gguf(p_q8, num_layers=2, H=64, I=32, E=8, dtype_mode="q8")
    p_f16 = tmp_path / "f16.gguf"
    _make_gguf(p_f16, num_layers=2, H=64, I=32, E=8, dtype_mode="f16")

    real_open = builtins.open

    def fake_low_mem(file, *args, **kwargs):
        if str(file) == "/proc/meminfo":
            return io.StringIO("MemAvailable:           1024 kB\n")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_low_mem)
    # Quantized unfused GGUF requires 0 copied RAM -> succeeds even with 1 MiB available
    _check_mapped_fits(gguf_tensor_index(str(p_q8)), 2, 0, split_ok=True)
    # With split_ok=False (stale _cpu_moe), must refuse
    with pytest.raises(RuntimeError, match="fuse_experts"):
        _check_mapped_fits(gguf_tensor_index(str(p_q8)), 2, 0, split_ok=False)
    # Non-mappable F16 unfused GGUF still needs conversion copy -> refuses
    with pytest.raises(RuntimeError, match="cannot be zero-copy mapped"):
        _check_mapped_fits(gguf_tensor_index(str(p_f16)), 2, 0, split_ok=True)

    # Stale _cpu_moe fallback inside load_gguf_expert_banks copies instead of using split_sources
    monkeypatch.setattr(builtins, "open", real_open)
    monkeypatch.setattr(_cpu_moe, "supports_split_gate_up", lambda: False)
    b_stale = _load_banks(p_q8, 2, mapped=True)
    assert b_stale.split_sources is None
    assert not b_stale.sources["gate_up"][0].is_meta


# ---------------------------------------------------------------------------
# 2. Bit-exact CPU MoE executor parity
# ---------------------------------------------------------------------------


def _build_cpu_cache_and_executor(
    banks,
    *,
    num_layers: int,
    num_experts: int,
    top_k: int,
    activation: str,
    apply_on_input: bool,
    device: torch.device,
    layer_formats,
    max_tokens: int = 4,
    swiglu_limit: float | None = None,
):
    cache = OffloadMoeCache(
        num_layers=num_layers,
        num_experts=num_experts,
        cache_size=num_experts,
        device=device,
        prefill_overlap=False,
        quant_format=banks.quant_format,
        decode_target="cpu",
    )
    cache.cpu_layer_ids = frozenset(range(num_layers))
    cache.set_bank_sources(
        banks.sources,
        layer_residency=banks.layer_residency or [HostResidency.PAGEABLE.value] * num_layers,
        layer_tags=banks.layer_tags,
        row_tail_bytes=banks.row_tail_bytes,
        split_sources=banks.split_sources,
    )
    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation=activation,
        apply_router_weight_on_input=apply_on_input,
        num_threads=2,
        max_tokens=max_tokens,
        device=device,
        layer_formats=layer_formats,
        swiglu_limit=swiglu_limit,
    )
    cache.set_cpu_executor(ex)
    return cache, ex


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("activation", ["silu", "gelu_tanh", "swiglu_clamp", "swigluoai"])
@pytest.mark.parametrize("apply_on_input", [False, True])
def test_cpu_moe_unfused_mapped_bit_exact_vs_copied(tmp_path, activation, apply_on_input):
    _ensure_tp1()
    H, I, E, L, top_k = 64, 32, 8, 4, 2
    p_mix = tmp_path / f"mix_{activation}_{apply_on_input}.gguf"
    _make_gguf(p_mix, num_layers=L, H=H, I=I, E=E, fused_layers={0, 2}, seed=17)

    b_ref = _load_banks(p_mix, L, mapped=False)
    b_map = _load_banks(p_mix, L, mapped=True)
    assert set(b_map.split_sources["gate_up"]) == {1, 3}

    device = torch.device("cuda")
    fmts = [("gguf", {"gate_up_type": Q8_0, "down_type": Q8_0})] * L
    limit = 7.0 if activation in ("swiglu_clamp", "swigluoai") else None
    _, ex_ref = _build_cpu_cache_and_executor(
        b_ref, num_layers=L, num_experts=E, top_k=top_k, activation=activation,
        apply_on_input=apply_on_input, device=device, layer_formats=fmts, swiglu_limit=limit,
    )
    _, ex_map = _build_cpu_cache_and_executor(
        b_map, num_layers=L, num_experts=E, top_k=top_k, activation=activation,
        apply_on_input=apply_on_input, device=device, layer_formats=fmts, swiglu_limit=limit,
    )

    torch.manual_seed(123)
    for bs, ids_list in [
        (1, [[1, 5]]),
        (4, [[0, 3], [0, 7], [2, 2], [4, -1]]),  # shared experts + duplicate + masked -1 route
    ]:
        x = torch.randn(bs, H, dtype=torch.bfloat16, device=device)
        w = torch.rand(bs, top_k, dtype=torch.float32, device=device)
        ids = torch.tensor(ids_list, dtype=torch.int32, device=device)
        for l in range(L):
            y_ref = ex_ref.decode(l, x, w, ids)
            y_map = ex_map.decode(l, x, w, ids)
            assert torch.isfinite(y_map).all()
            assert torch.equal(y_map, y_ref), f"mismatch layer={l} bs={bs} act={activation} on_in={apply_on_input}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cpu_moe_unfused_scaled_and_bf16_bit_exact(tmp_path):
    _ensure_tp1()
    H, I, E, L, top_k = 64, 32, 6, 2, 2
    device = torch.device("cuda")

    # Scaled unfused GGUF
    p_sc = tmp_path / "scaled.gguf"
    _make_gguf(p_sc, num_layers=L, H=H, I=I, E=E, scaled=True, seed=21)
    b_sc_ref = _load_banks(p_sc, L, mapped=False)
    b_sc_map = _load_banks(p_sc, L, mapped=True)
    fmts_sc = [("gguf_scaled", {"gate_up_type": Q8_0, "down_type": Q8_0})] * L
    _, ex_sc_ref = _build_cpu_cache_and_executor(
        b_sc_ref, num_layers=L, num_experts=E, top_k=top_k, activation="silu",
        apply_on_input=False, device=device, layer_formats=fmts_sc,
    )
    _, ex_sc_map = _build_cpu_cache_and_executor(
        b_sc_map, num_layers=L, num_experts=E, top_k=top_k, activation="silu",
        apply_on_input=False, device=device, layer_formats=fmts_sc,
    )

    # Pure BF16 unfused GGUF
    p_bf = tmp_path / "bf16.gguf"
    _make_gguf(p_bf, num_layers=L, H=H, I=I, E=E, dtype_mode="bf16", seed=22)
    b_bf_ref = _load_banks(p_bf, L, mapped=False)
    b_bf_map = _load_banks(p_bf, L, mapped=True)
    fmts_bf = [("bf16", {})] * L
    _, ex_bf_ref = _build_cpu_cache_and_executor(
        b_bf_ref, num_layers=L, num_experts=E, top_k=top_k, activation="silu",
        apply_on_input=False, device=device, layer_formats=fmts_bf,
    )
    _, ex_bf_map = _build_cpu_cache_and_executor(
        b_bf_map, num_layers=L, num_experts=E, top_k=top_k, activation="silu",
        apply_on_input=False, device=device, layer_formats=fmts_bf,
    )

    torch.manual_seed(99)
    x = torch.randn(2, H, dtype=torch.bfloat16, device=device)
    w = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32, device=device)
    ids = torch.tensor([[1, 4], [2, 5]], dtype=torch.int32, device=device)
    for l in range(L):
        assert torch.equal(ex_sc_map.decode(l, x, w, ids), ex_sc_ref.decode(l, x, w, ids))
        assert torch.equal(ex_bf_map.decode(l, x, w, ids), ex_bf_ref.decode(l, x, w, ids))


# ---------------------------------------------------------------------------
# 3. MappedLru page-cache residency, eviction & copy_unpinned_rows
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mapped_lru_tracks_evicts_and_refaults_unfused_banks(tmp_path):
    _ensure_tp1()
    # Size each expert role (gate, up, down) to >= 4 pages so mincore eviction is unambiguous
    H, I, E, L, top_k = 256, 128, 4, 1, 1
    p = tmp_path / "lru_unfused.gguf"
    _make_gguf(p, num_layers=L, H=H, I=I, E=E, seed=31)
    _drop_file_cache(p)

    b_ref = _load_banks(p, L, mapped=False)
    b_map = _load_banks(p, L, mapped=True)
    device = torch.device("cuda")
    fmts = [("gguf", {"gate_up_type": Q8_0, "down_type": Q8_0})]
    _, ex_ref = _build_cpu_cache_and_executor(
        b_ref, num_layers=L, num_experts=E, top_k=top_k, activation="silu",
        apply_on_input=False, device=device, layer_formats=fmts,
    )
    _, ex_map = _build_cpu_cache_and_executor(
        b_map, num_layers=L, num_experts=E, top_k=top_k, activation="silu",
        apply_on_input=False, device=device, layer_formats=fmts,
    )

    g_t, u_t = b_map.split_sources["gate_up"][0]
    d_t = b_map.sources["down"][0]
    exp_g_bytes = g_t[0].numel() * g_t.element_size()
    exp_u_bytes = u_t[0].numel() * u_t.element_size()
    exp_d_bytes = d_t[0].numel() * d_t.element_size()
    # Budget holds exactly 1 expert (gate + up + down rounded to pages)
    one_exp_budget = sum(((n + PAGE - 1) // PAGE) * PAGE for n in (exp_g_bytes, exp_u_bytes, exp_d_bytes)) + 2 * PAGE

    try:
        _cpu_moe.mapped_set_budget(one_exp_budget)
        x = torch.randn(1, H, dtype=torch.bfloat16, device=device)
        w = torch.ones(1, 1, dtype=torch.float32, device=device)

        # Expert 0 cold: 3 misses (gate, up, down)
        s0 = _cpu_moe.mapped_stats()
        y0_map = ex_map.decode(0, x, w, torch.tensor([[0]], dtype=torch.int32, device=device))
        y0_ref = ex_ref.decode(0, x, w, torch.tensor([[0]], dtype=torch.int32, device=device))
        assert torch.equal(y0_map, y0_ref)
        s1 = _cpu_moe.mapped_stats()
        assert s1["misses"] - s0["misses"] == 3
        assert _wait_resident(g_t.data_ptr(), exp_g_bytes) > 0
        assert _wait_resident(u_t.data_ptr(), exp_u_bytes) > 0
        assert _wait_resident(d_t.data_ptr(), exp_d_bytes) > 0

        # Expert 0 warm: 3 hits, 0 misses
        ex_map.decode(0, x, w, torch.tensor([[0]], dtype=torch.int32, device=device))
        torch.cuda.synchronize()  # decode returns before the CPU has read the expert
        s2 = _cpu_moe.mapped_stats()
        assert s2["hits"] - s1["hits"] == 3 and s2["misses"] - s1["misses"] == 0

        # Expert 1 cold: evicts expert 0's pages and still computes bit-exact output
        y1_map = ex_map.decode(0, x, w, torch.tensor([[1]], dtype=torch.int32, device=device))
        y1_ref = ex_ref.decode(0, x, w, torch.tensor([[1]], dtype=torch.int32, device=device))
        assert torch.equal(y1_map, y1_ref)
        s3 = _cpu_moe.mapped_stats()
        assert s3["evictions"] - s2["evictions"] >= 3

        # Expert 0 again: refaults cleanly with bit-exact output
        y0_again = ex_map.decode(0, x, w, torch.tensor([[0]], dtype=torch.int32, device=device))
        assert torch.equal(y0_again, y0_ref)

        # copy_unpinned_rows sparse & full: zeros skipped rows and matches merged reference bit-for-bit
        _cpu_moe.mapped_set_budget(1 << 40)
        dst_gu = torch.full((E, 2 * I, g_t.shape[2]), 0xAA, dtype=torch.uint8, device=device)
        dst_dn = torch.full((E, H, d_t.shape[2]), 0xAA, dtype=torch.uint8, device=device)
        copy_unpinned_rows([((g_t, u_t), dst_gu), (d_t, dst_dn)], torch.tensor([1, 3]))
        for e in (0, 2):
            assert torch.all(dst_gu[e] == 0) and torch.all(dst_dn[e] == 0)
        for e in (1, 3):
            assert torch.equal(dst_gu[e].cpu(), b_ref.sources["gate_up"][0][e])
            assert torch.equal(dst_dn[e].cpu(), b_ref.sources["down"][0][e])

        copy_unpinned_rows([((g_t, u_t), dst_gu), (d_t, dst_dn)], None)
        assert torch.equal(dst_gu.cpu(), b_ref.sources["gate_up"][0])
        assert torch.equal(dst_dn.cpu(), b_ref.sources["down"][0])
    finally:
        # Drain this test's entries from the process-global LRU so subsequent tests start clean.
        _cpu_moe.mapped_set_budget(0)
        _cpu_moe.mapped_set_budget(1 << 40)


# ---------------------------------------------------------------------------
# 4. CUDA graph capture + replay + cache rebuild E2E tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_e2e_hybrid_unfused_mapped_cuda_graph_and_rebuild(tmp_path):
    _ensure_tp1()
    H, I, E, L, top_k = 64, 32, 8, 2, 2
    p = tmp_path / "hybrid_unfused.gguf"
    _make_gguf(p, num_layers=L, H=H, I=I, E=E, seed=55)

    b_ref = _load_banks(p, L, mapped=False)
    b_map = _load_banks(p, L, mapped=True)
    device = torch.device("cuda")
    cache = OffloadMoeCache(
        num_layers=L,
        num_experts=E,
        cache_size=E,
        device=device,
        prefill_overlap=False,
        quant_format=b_map.quant_format,
        decode_target="hybrid",
    )
    cache.cpu_layer_ids = frozenset(range(L))
    cache.locked_hybrid = frozenset(range(L))
    cache.set_bank_sources(
        b_map.sources,
        layer_residency=b_map.layer_residency,
        layer_tags=b_map.layer_tags,
        row_tail_bytes=b_map.row_tail_bytes,
        split_sources=b_map.split_sources,
    )
    fmts = [("gguf", {"gate_up_type": Q8_0, "down_type": Q8_0})] * L
    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=2,
        max_tokens=2,
        device=device,
        layer_formats=fmts,
    )
    cache.set_cpu_executor(ex)
    plan = fetch_plan(0.5, list(range(L)), lambda: None)
    cache.locked_fetch = LockedLayerFetch(cache, list(range(L)), plan, 2, ex)

    ids = torch.zeros(1, top_k, dtype=torch.int32, device=device)
    weights = torch.tensor([[0.6, 0.4]], dtype=torch.float32, device=device)
    out = {}

    def step():
        slots, _, cpu_ids = cache.ensure_experts_hybrid(1, ids, weights)
        cache.copy_missing()
        out["slots"], out["cpu"] = slots, cpu_ids

    # Warmup, capture, replay
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        step()
    torch.cuda.current_stream().wait_stream(s)
    cache.reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()

    def verify_replay(g, steps):
        for step_i in range(steps):
            chosen = torch.randperm(E)[:top_k].to(torch.int32)
            ids[0].copy_(chosen)
            g.replay()
            torch.cuda.synchronize()
            slots_l, cpu_l = out["slots"][0].tolist(), out["cpu"][0].tolist()
            for e, sl, c in zip(chosen.tolist(), slots_l, cpu_l):
                assert (sl >= 0) != (c >= 0), (step_i, e, sl, c)
                if sl >= 0:
                    for (src_list, _), view in zip(cache.banks, cache.pool_bank_views(1)):
                        want = b_ref.sources["gate_up"][1][e] if src_list[1].is_meta else b_ref.sources["down"][1][e]
                        assert torch.equal(view[sl].cpu(), want)

    verify_replay(graph, 12)
    del graph
    cache.rebuild(12)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    verify_replay(graph, 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("sparse_lora", [False, True])
def test_e2e_offload_unfused_mapped_with_routed_expert_lora_graph(tmp_path, sparse_lora):
    """Exact parity of offload + --moe-mapped-experts (executor=None) + routed-expert LoRA under CUDA graphs."""
    _ensure_tp1()
    import freetoken.lora as ft_lora
    from freetoken.layers.quantization.moe.base import MoEConfig
    from freetoken.layers.quantization.moe.gguf import GgmlMoEKernel, GGUFMoEMethod
    from freetoken.layers.quantization.scheme import gguf_scheme

    H, I, E, L, top_k, r = 64, 32, 8, 2, 2, 4
    p = tmp_path / f"offload_unfused_{sparse_lora}.gguf"
    _make_gguf(p, num_layers=L, H=H, I=I, E=E, seed=77)
    b_ref = _load_banks(p, L, mapped=False)
    b_map = _load_banks(p, L, mapped=True)

    device = torch.device("cuda")
    scheme = gguf_scheme((Q8_0, Q8_0, Q8_0))
    mcfg = MoEConfig(
        hidden=H, intermediate=I, num_experts=E, top_k=top_k,
        activation="silu", apply_router_weight_on_input=False,
        scheme=scheme, strategy="offload", decode_target="gpu",
    )
    kernel = GgmlMoEKernel()
    method = GGUFMoEMethod(mcfg, kernel)

    def make_cache(banks, mapped):
        c = OffloadMoeCache(
            num_layers=L, num_experts=E, cache_size=E, device=device,
            prefill_overlap=False, quant_format=banks.quant_format, decode_target="gpu",
        )
        if mapped:
            c.cpu_layer_ids = frozenset(range(L))
            c.locked_hybrid = frozenset(range(L))
        c.set_bank_sources(
            banks.sources,
            layer_residency=banks.layer_residency if mapped else None,
            layer_tags=banks.layer_tags,
            row_tail_bytes=banks.row_tail_bytes,
            split_sources=banks.split_sources if mapped else None,
        )
        if mapped:
            c.locked_fetch = LockedLayerFetch(c, list(range(L)), {l: (top_k, 1.0) for l in range(L)}, top_k, executor=None)
        return c

    c_ref = make_cache(b_ref, False)
    c_map = make_cache(b_map, True)

    # Attach routed-expert LoRA (full or sparse emap)
    rng = np.random.default_rng(7)
    K_eff = 3 if sparse_lora else E
    emap = torch.full((E,), K_eff, dtype=torch.int32, device=device)
    if sparse_lora:
        emap[1], emap[4], emap[6] = 0, 1, 2
    else:
        emap = torch.arange(E, dtype=torch.int32, device=device)
    A_gu = torch.zeros(K_eff + 1, r, H, dtype=torch.bfloat16, device=device)
    B_gu = torch.zeros(K_eff + 1, 2 * I, r, dtype=torch.bfloat16, device=device)
    A_d = torch.zeros(K_eff + 1, r, I, dtype=torch.bfloat16, device=device)
    B_d = torch.zeros(K_eff + 1, H, r, dtype=torch.bfloat16, device=device)
    A_gu[:K_eff].copy_(torch.from_numpy(rng.standard_normal((K_eff, r, H)).astype(np.float32) * 0.2))
    B_gu[:K_eff].copy_(torch.from_numpy(rng.standard_normal((K_eff, 2 * I, r)).astype(np.float32) * 0.2))
    A_d[:K_eff].copy_(torch.from_numpy(rng.standard_normal((K_eff, r, I)).astype(np.float32) * 0.2))
    B_d[:K_eff].copy_(torch.from_numpy(rng.standard_normal((K_eff, H, r)).astype(np.float32) * 0.2))
    el = ft_lora._ExpertLora(emap=emap, zero_slot=K_eff, A_gu=A_gu, B_gu=B_gu, A_d=A_d, B_d=B_d, r_gu=r, r_d=r)

    class _LayerStub:
        def __init__(self):
            self.layer_id = 0
            self.quant_method = method
            self.activation = "silu"
            self.alpha = 1.0
            self.limit = None
            self.apply_router_weight_on_input = False
            self._expert_lora = el
            self._cur_expert_ids = None

    layer_stub = _LayerStub()
    st = ft_lora.LoraState(1, r, [2.0], max_rows=16, device=device, has_expert_lora=True)
    prev_state = ft_lora.STATE
    ft_lora.STATE = st
    try:
        from freetoken.layers.quantization import ExpertView

        # 1. Verify prefill (sparse materialize + copy_missing + is_prefill=True) matches reference bit-for-bit
        st.scales[:2, 0] = 2.0
        x_p = torch.randn(2, H, dtype=torch.bfloat16, device=device)
        w_p = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32, device=device)
        ids_p = torch.tensor([[1, 4], [2, 6]], dtype=torch.int32, device=device)
        c_map.set_prefill_rows(ids_p)
        c_map.materialize_layer(0)
        c_map.copy_missing()
        c_ref.materialize_layer(0)
        c_ref.copy_missing()
        layer_stub._cur_expert_ids = ids_p
        try:
            v_map = c_map.stage_views(0, 0)
            v_ref = c_ref.stage_views(0, 0)
            y_pref_map = kernel.apply(layer_stub, x_p, w_p, ids_p, ExpertView({"gate_up": v_map[0], "down": v_map[1]}), is_prefill=True)
            y_pref_ref = kernel.apply(layer_stub, x_p, w_p, ids_p, ExpertView({"gate_up": v_ref[0], "down": v_ref[1]}), is_prefill=True)
            assert torch.isfinite(y_pref_map).all()
            assert torch.equal(y_pref_map, y_pref_ref)
        finally:
            layer_stub._cur_expert_ids = None

        # 2. Reset both caches and verify decode under CUDA graph capture + replay across active & zero LoRA scales
        c_map.reset()
        c_ref.reset()
        x = torch.randn(1, H, dtype=torch.bfloat16, device=device)
        w = torch.tensor([[0.6, 0.4]], dtype=torch.float32, device=device)
        ids_map = torch.zeros(1, top_k, dtype=torch.int32, device=device)
        ids_ref = torch.zeros(1, top_k, dtype=torch.int32, device=device)
        orig_ids = torch.zeros(1, top_k, dtype=torch.int32, device=device)
        out_map = torch.empty(1, H, dtype=torch.bfloat16, device=device)

        def run_once(cache, ids_buf, layer_id=0):
            orig_ids.copy_(ids_buf)
            cache.ensure_experts(layer_id, ids_buf)
            cache.copy_missing()
            layer_stub.layer_id = layer_id
            layer_stub._cur_expert_ids = orig_ids
            try:
                views = cache.pool_bank_views(layer_id)
                eview = ExpertView({"gate_up": views[0], "down": views[1]})
                return kernel.apply(layer_stub, x, w, ids_buf, eview, is_prefill=False)
            finally:
                layer_stub._cur_expert_ids = None

        # Warmup & capture CUDA graph for the unfused-mapped offload decode path (layer 0)
        st.scales[0, 0] = 2.0
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            run_once(c_map, ids_map, 0)
        torch.cuda.current_stream().wait_stream(s)
        c_map.reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_map.copy_(run_once(c_map, ids_map, 0))

        # Active LoRA scale (2.0) across multiple routes + evictions
        base_out_14 = None
        for scale_val in (0.0, 2.0):
            st.scales[0, 0] = scale_val
            for step_ids in ([1, 4], [2, 6], [4, 7], [1, 6], [0, 3], [6, 1]):
                ids_t = torch.tensor([step_ids], dtype=torch.int32, device=device)
                ids_map.copy_(ids_t)
                ids_ref.copy_(ids_t)
                graph.replay()
                ref_y = run_once(c_ref, ids_ref, 0)
                torch.cuda.synchronize()
                assert torch.isfinite(out_map).all()
                assert torch.equal(out_map, ref_y), f"offload mapped+LoRA mismatch scale={scale_val} routes={step_ids}"
                if step_ids == [1, 4]:
                    if scale_val == 0.0:
                        base_out_14 = out_map.clone()
                    else:
                        assert (out_map.float() - base_out_14.float()).abs().max().item() > 1e-3

        # Also exercise layer 1 (eager) so 8 slots < 16 total experts forces real cross-layer evictions
        st.scales[0, 0] = 2.0
        ids_t = torch.tensor([[1, 4]], dtype=torch.int32, device=device)
        ids_map.copy_(ids_t)
        ids_ref.copy_(ids_t)
        y1_map = run_once(c_map, ids_map, 1)
        y1_ref = run_once(c_ref, ids_ref, 1)
        assert torch.equal(y1_map, y1_ref)
    finally:
        ft_lora.STATE = prev_state
        _cpu_moe.mapped_set_budget(0)
        _cpu_moe.mapped_set_budget(1 << 40)


# ---------------------------------------------------------------------------
# 5. Negative / validation & planner/engine/locked_fetch integration tests
# ---------------------------------------------------------------------------


def test_split_bank_validation_and_locked_fetch_guards(tmp_path):
    _ensure_tp1()
    H, I, E = 64, 32, 4
    p = tmp_path / "val.gguf"
    _make_gguf(p, num_layers=1, H=H, I=I, E=E)
    b = _load_banks(p, 1, mapped=True)
    g, u = b.split_sources["gate_up"][0]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pinned split layer rejected
    c = OffloadMoeCache(1, E, E, dev, prefill_overlap=False, quant_format="gguf")
    with pytest.raises(ValueError, match="must be unpinned"):
        c.set_bank_sources(b.sources, split_sources=b.split_sources)

    # Meta tensor inside split_sources rejected
    c2 = OffloadMoeCache(1, E, E, dev, prefill_overlap=False, quant_format="gguf")
    c2.cpu_layer_ids = frozenset({0})
    with pytest.raises(ValueError, match="cannot be meta"):
        c2.set_bank_sources(
            b.sources, layer_residency=["pageable"],
            split_sources={"gate_up": {0: (b.sources["gate_up"][0], u)}},
        )

    # Meta source without split_sources rejected
    c3 = OffloadMoeCache(1, E, E, dev, prefill_overlap=False, quant_format="gguf")
    c3.cpu_layer_ids = frozenset({0})
    with pytest.raises(ValueError, match="without a corresponding split_sources"):
        c3.set_bank_sources(b.sources, layer_residency=["pageable"])

    # Non-contiguous split slice rejected
    c4 = OffloadMoeCache(1, E, E, dev, prefill_overlap=False, quant_format="gguf")
    c4.cpu_layer_ids = frozenset({0})
    with pytest.raises(ValueError, match="must be contiguous"):
        c4.set_bank_sources(
            b.sources, layer_residency=["pageable"],
            split_sources={"gate_up": {0: (g[:, :1], u[:, :1])}},
        )

    # Contiguous mismatched split dim rejected
    with pytest.raises(ValueError, match="split dim mismatch"):
        c4.set_bank_sources(
            b.sources, layer_residency=["pageable"],
            split_sources={"gate_up": {0: (g[:, :1].contiguous(), u[:, :1].contiguous())}},
        )

    # C++ LockedFetch rejects invalid src2 / odd row_bytes
    with pytest.raises(ValueError, match="src2"):
        _cpu_moe.LockedFetch([[1]], [[10]], [0], 1, [], False, src2=[[1], [1]])
    with pytest.raises(ValueError, match="positive even row_bytes"):
        _cpu_moe.LockedFetch([[1]], [[9]], [0], 1, [], False, src2=[[1]])

    if torch.cuda.is_available():
        # ensure_experts rejects routes > locked_fetch.max_fetch
        c5 = OffloadMoeCache(1, E, E, torch.device("cuda"), prefill_overlap=False, quant_format="gguf")
        c5.cpu_layer_ids = frozenset({0})
        c5.locked_hybrid = frozenset({0})
        c5.set_bank_sources(b.sources, layer_residency=["pageable"], split_sources=b.split_sources)
        c5.locked_fetch = LockedLayerFetch(c5, [0], {0: (1, 1.0)}, 1, executor=None)
        with pytest.raises(ValueError, match="exceeding locked_fetch staging capacity"):
            c5.ensure_experts(0, torch.tensor([[0, 1]], dtype=torch.int32, device="cuda"))


def test_planner_engine_and_locked_fetch_integration(monkeypatch):
    from freetoken.engine.engine import _check_mapped_experts
    from freetoken.layers.quantization import QuantKind

    monkeypatch.setattr("freetoken.ruskin_serve._has_ggml_cpu", lambda: True)
    monkeypatch.setattr("freetoken.ruskin_serve._has_mapped_split", lambda: True)

    hw_linux_32 = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 30.6, 27.5, is_wsl=False)
    hw_linux_64 = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 64.0, 56.0, is_wsl=False)
    q4_el = ModelSummary(
        "qwen4exp", 29.8, 16.8, 2.3, 10.7,
        has_nextn_mtp=True, has_expert_lora=True, unfused_expert_gb=16.8, lora_ram_gb=2.9,
    )
    monkeypatch.delenv("FREETOKEN_PIN_BUDGET_GB", raising=False)
    monkeypatch.delenv("FREETOKEN_PIN_RESERVE_GB", raising=False)
    # 32 GB native Linux: 16.8 GiB of experts fit under total - 4 - LoRA (23.7) -> pinned offload, not mapped
    p32 = plan_serve("/m/q4.gguf", hw_linux_32, q4_el, lora_paths=["a=/m/a.gguf"])
    assert p32.args[p32.args.index("--moe-strategy") + 1] == "offload"
    assert "--moe-mapped-experts" not in p32.args
    assert "WARNING" not in p32.summary

    # 20 GB host (or a 20 GB cgroup cap) + routed-expert LoRA -> offload + --moe-mapped-experts (0 GiB anon expert RAM)
    hw_linux_20 = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 20.0, 18.0, is_wsl=False)
    p20 = plan_serve("/m/q4.gguf", hw_linux_20, q4_el, lora_paths=["a=/m/a.gguf"])
    assert p20.args[p20.args.index("--moe-strategy") + 1] == "offload"
    assert "--moe-mapped-experts" in p20.args
    assert "zero-copy" in p20.summary
    assert "WARNING" not in p20.summary
    assert "Tip" in p20.summary

    # 64 GB native Linux with ample RAM keeps non-mapped offload
    p64 = plan_serve("/m/q4.gguf", hw_linux_64, q4_el, lora_paths=["a=/m/a.gguf"])
    assert p64.args[p64.args.index("--moe-strategy") + 1] == "offload"
    assert "--moe-mapped-experts" not in p64.args

    # Biased model (gpt-oss) skips mapped
    q4_bias = ModelSummary(
        "gptoss", 29.8, 16.8, 2.3, 0.0,
        has_nextn_mtp=False, has_expert_lora=True, unfused_expert_gb=16.8, lora_ram_gb=2.9, has_expert_bias=True,
    )
    pb = plan_serve("/m/gptoss.gguf", hw_linux_20, q4_bias, lora_paths=["a=/m/a.gguf"])
    assert "--moe-mapped-experts" not in pb.args
    assert "WARNING" in pb.summary

    # _check_mapped_experts accepts offload, hybrid, cpu; rejects fused and --moe-cpu-layers
    gguf_m = SimpleNamespace(kind=QuantKind.GGUF)
    for strat in ("hybrid", "cpu", "offload"):
        cfg = SimpleNamespace(moe_mapped_experts=True, moe_strategy=strat, moe_cpu_layers=None)
        assert _check_mapped_experts(cfg, gguf_m, None) is True
    with pytest.raises(ValueError, match="hybrid, cpu, or offload"):
        _check_mapped_experts(
            SimpleNamespace(moe_mapped_experts=True, moe_strategy="fused", moe_cpu_layers=None), gguf_m, None
        )
    with pytest.raises(ValueError, match="drop --moe-cpu-layers"):
        _check_mapped_experts(
            SimpleNamespace(moe_mapped_experts=True, moe_strategy="offload", moe_cpu_layers="2"), gguf_m, None
        )

    # locked_fetch_wanted & locked_fetch_max_rows for offload + mapped
    offload_cfg = SimpleNamespace(
        moe_strategy="offload",
        moe_mapped_experts=True,
        moe_locked_fetch=-1.0,
        moe_locked_max_fetch=8,
        max_running_req=2,
        cuda_graph_max_bs=4,
        cuda_graph_bs=None,
        decode_rows_per_req=1,
        model_config=SimpleNamespace(num_experts=128, num_experts_per_tok=8),
    )
    assert locked_fetch_wanted(offload_cfg) is True
    assert locked_fetch_max_rows(offload_cfg) == 32
    offload_cfg_unmapped = SimpleNamespace(**{**offload_cfg.__dict__, "moe_mapped_experts": False})
    assert locked_fetch_wanted(offload_cfg_unmapped) is False
