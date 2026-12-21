"""Tests for host-RAM OOM protections in RuskInfer:
1. Host-RAM pin ceiling backstop (total - reserve) + opt-in PSI pressure guard + no-mlock overflow on native Linux
2. O_DIRECT / chunked-pread+DONTNEED GGUF expert bank loading (no reader.data() mmap double-buffer)
3. Streaming LoRA loading directly into target dtype + LoRA host-RAM accounting in plan_serve
4. End-to-end CUDA hybrid test with simulated pin ceiling degrading overflow layers to PAGEABLE
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import freetoken.moe.host_banks as hb
from freetoken.ruskin_serve import ModelSummary, ServeHardware, inspect_model_for_serve, plan_serve

GiB = 1 << 30
Q8_0 = 8  # 32 values per 34-byte block
F16 = 1
F32 = 0


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _write_gguf(path: Path, tensors: list[tuple[str, list[int], int, bytes]], kvs: list[bytes]) -> None:
    infos, data, off = b"", b"", 0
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
    path.write_bytes(head + data)


def _write_lora_gguf(path: Path, arch: str, alpha: float, tensors: dict[str, np.ndarray]) -> None:
    kv = [
        _s("general.architecture") + struct.pack("<I", 8) + _s(arch),
        _s("general.type") + struct.pack("<I", 8) + _s("adapter"),
        _s("adapter.type") + struct.pack("<I", 8) + _s("lora"),
        _s("adapter.lora.alpha") + struct.pack("<If", 6, float(alpha)),
    ]
    packed = [
        (name, list(reversed(arr.shape)), F32, np.ascontiguousarray(arr.astype(np.float32)).tobytes())
        for name, arr in tensors.items()
    ]
    _write_gguf(path, packed, kv)


def _make_unfused_q8_gguf(path: Path, *, num_layers: int = 4, H: int = 64, I: int = 32, E: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    row_gu = (H // 32) * 34
    row_dn = (I // 32) * 34
    tensors = []
    expected = {}
    for l in range(num_layers):
        g = rng.integers(0, 256, size=(E, I, row_gu), dtype=np.uint8)
        u = rng.integers(0, 256, size=(E, I, row_gu), dtype=np.uint8)
        d = rng.integers(0, 256, size=(E, H, row_dn), dtype=np.uint8)
        tensors.extend([
            (f"blk.{l}.ffn_gate_exps.weight", [H, I, E], Q8_0, g.tobytes()),
            (f"blk.{l}.ffn_up_exps.weight", [H, I, E], Q8_0, u.tobytes()),
            (f"blk.{l}.ffn_down_exps.weight", [I, H, E], Q8_0, d.tobytes()),
        ])
        expected[l] = (np.concatenate([g, u], axis=1), d)
    _write_gguf(path, tensors, [_s("general.architecture") + struct.pack("<I", 8) + _s("qwen4exp")])
    return expected


def _make_fused_q8_gguf(path: Path, *, num_layers: int = 2, H: int = 64, I: int = 32, E: int = 8, seed: int = 1):
    rng = np.random.default_rng(seed)
    row_gu = (H // 32) * 34
    row_dn = (I // 32) * 34
    tensors = []
    expected = {}
    for l in range(num_layers):
        gu = rng.integers(0, 256, size=(E, 2 * I, row_gu), dtype=np.uint8)
        d = rng.integers(0, 256, size=(E, H, row_dn), dtype=np.uint8)
        tensors.extend([
            (f"blk.{l}.ffn_gate_up_exps.weight", [H, 2 * I, E], Q8_0, gu.tobytes()),
            (f"blk.{l}.ffn_down_exps.weight", [I, H, E], Q8_0, d.tobytes()),
        ])
        expected[l] = (gu, d)
    _write_gguf(path, tensors, [_s("general.architecture") + struct.pack("<I", 8) + _s("qwen4exp")])
    return expected


def _make_unfused_f16_gguf(path: Path, *, num_layers: int = 2, H: int = 32, I: int = 16, E: int = 4, seed: int = 2):
    rng = np.random.default_rng(seed)
    tensors = []
    expected = {}
    for l in range(num_layers):
        g = rng.standard_normal((E, I, H)).astype(np.float16)
        u = rng.standard_normal((E, I, H)).astype(np.float16)
        d = rng.standard_normal((E, H, I)).astype(np.float16)
        tensors.extend([
            (f"blk.{l}.ffn_gate_exps.weight", [H, I, E], F16, g.tobytes()),
            (f"blk.{l}.ffn_up_exps.weight", [H, I, E], F16, u.tobytes()),
            (f"blk.{l}.ffn_down_exps.weight", [I, H, E], F16, d.tobytes()),
        ])
        expected[l] = (
            torch.from_numpy(np.concatenate([g, u], axis=1)).to(torch.bfloat16),
            torch.from_numpy(d).to(torch.bfloat16),
        )
    _write_gguf(path, tensors, [_s("general.architecture") + struct.pack("<I", 8) + _s("qwen4exp")])
    return expected


# ---------------------------------------------------------------------------
# Fix 1: Host-RAM pin ceiling, pressure guards, no-mlock overflow
# ---------------------------------------------------------------------------


def test_host_pin_ceiling_formula(monkeypatch):
    monkeypatch.delenv("FREETOKEN_PIN_RESERVE_GB", raising=False)
    # total - 4 GiB default reserve
    assert hb.host_pin_ceiling_bytes(ram_total_bytes=32 * GiB) == 28 * GiB
    # LoRA tensors and other pinned host bytes come off the top
    assert hb.host_pin_ceiling_bytes(
        ram_total_bytes=32 * GiB, lora_ram_bytes=int(2.5 * GiB), reserved_bytes=GiB
    ) == int(24.5 * GiB)
    # Reserve is configurable
    monkeypatch.setenv("FREETOKEN_PIN_RESERVE_GB", "8")
    assert hb.host_pin_ceiling_bytes(ram_total_bytes=32 * GiB) == 24 * GiB
    # Never negative; unknown total -> no ceiling
    assert hb.host_pin_ceiling_bytes(ram_total_bytes=6 * GiB, lora_ram_bytes=2 * GiB) == 0
    assert hb.host_pin_ceiling_bytes(ram_total_bytes=0) is None


def test_pin_budget_override_and_resolve(monkeypatch):
    monkeypatch.setattr(hb, "read_mem_total_bytes", lambda: 32 * GiB)
    monkeypatch.delenv("FREETOKEN_PIN_RESERVE_GB", raising=False)
    monkeypatch.delenv("FREETOKEN_PIN_BUDGET_GB", raising=False)
    assert hb.pin_budget_override() == (False, None)
    assert hb.resolve_pin_ceiling_bytes() == 28 * GiB
    monkeypatch.setenv("FREETOKEN_PIN_BUDGET_GB", "12")
    assert hb.pin_budget_override() == (True, 12 * GiB)
    assert hb.resolve_pin_ceiling_bytes() == 12 * GiB
    for v in ("unlimited", "none", "off"):
        monkeypatch.setenv("FREETOKEN_PIN_BUDGET_GB", v)
        assert hb.pin_budget_override() == (True, None)
        assert hb.resolve_pin_ceiling_bytes() is None


def test_check_pin_pressure_psi_only_and_modes(monkeypatch):
    monkeypatch.delenv("FREETOKEN_PIN_PRESSURE_GUARD", raising=False)
    assert hb.pressure_guard_mode() == "warn"
    assert not hb._pressure_guard_enabled()
    # Low MemAvailable alone is not pressure: the loader's own bank fill lowers it
    monkeypatch.setattr(hb, "read_mem_available_bytes", lambda: 1 * GiB)
    monkeypatch.setattr(hb, "read_memory_psi_full_avg10", lambda: 5.0)
    assert hb.check_pin_pressure() is None

    monkeypatch.setattr(hb, "read_memory_psi_full_avg10", lambda: 32.5)
    reason = hb.check_pin_pressure()
    assert reason is not None and "PSI" in reason

    monkeypatch.setenv("FREETOKEN_PIN_PRESSURE_GUARD", "1")
    assert hb.pressure_guard_mode() == "enforce" and hb._pressure_guard_enabled()
    monkeypatch.setenv("FREETOKEN_PIN_PRESSURE_GUARD", "0")
    assert hb.pressure_guard_mode() == "off"
    assert hb.check_pin_pressure() is None


def test_host_bank_lock_skips_mlock_under_pressure_or_ceiling(monkeypatch):
    locked = []
    monkeypatch.setattr(hb, "_os_lock", lambda addr, n: locked.append(n))
    monkeypatch.setattr(hb, "_os_lock_failed", False)
    monkeypatch.setattr(hb, "_os_lock_skip_warned", set())
    monkeypatch.setattr(hb, "_total_pinned_bytes", 0)
    monkeypatch.setattr(hb, "_os_locked_total", 0)
    monkeypatch.setenv("FREETOKEN_PIN_PRESSURE_GUARD", "1")
    monkeypatch.setattr(hb, "read_memory_psi_full_avg10", lambda: 40.0)

    b = hb.HostBank((4096,), torch.uint8)
    b.lock()
    assert locked == []
    assert b.residency is hb.HostResidency.PAGEABLE

    # Clear pressure, enforce tight ceiling via FREETOKEN_PIN_BUDGET_GB
    monkeypatch.setattr(hb, "read_memory_psi_full_avg10", lambda: 0.0)
    monkeypatch.setenv("FREETOKEN_PIN_BUDGET_GB", str(2048 / GiB))
    b.lock()
    assert locked == []
    assert b.residency is hb.HostResidency.PAGEABLE
    assert not hb._os_lock_failed  # must not poison global RLIMIT_MEMLOCK flag

    # With sufficient budget, mlock succeeds
    monkeypatch.setenv("FREETOKEN_PIN_BUDGET_GB", "1")
    b.lock()
    assert locked == [4096]
    assert b.residency is hb.HostResidency.LOCKED


def test_pin_pipeline_ceiling_and_pressure_degrade_atomically(monkeypatch):
    import freetoken.kernel.pinned as pinned

    reg_calls = []
    unreg_calls = []
    monkeypatch.setattr(pinned, "host_register", lambda addr, n: reg_calls.append(addr))
    monkeypatch.setattr(pinned, "host_unregister", lambda addr: unreg_calls.append(addr))
    monkeypatch.setattr(hb, "_total_pinned_bytes", 0)
    monkeypatch.setattr(hb, "_os_locked_total", 0)
    monkeypatch.setattr(hb, "_sim_pinned", 0)
    monkeypatch.delenv("FREETOKEN_SKIP_BANK_PIN", raising=False)
    monkeypatch.setattr(hb, "check_pin_pressure", lambda: None)

    # 4 layers, each layer has two 4096-byte banks (8192 B/layer); cap allows 2 layers (16384 B)
    layers = [
        {"gate_up": hb.HostBank((4096,), torch.uint8), "down": hb.HostBank((4096,), torch.uint8)}
        for _ in range(4)
    ]
    with hb.requested_residency(None, pin_limit_bytes=2 * 8192, allow_degrade=True):
        with hb.PinPipeline(pressure_guard=True) as pins:
            for i, d in enumerate(layers):
                pins(i, d)
        assert pins.layer_residency(4) == ["pinned", "pinned", "pageable", "pageable"]
        assert pins.has_degraded
    assert all(b.residency is hb.HostResidency.PINNED for b in layers[0].values())
    assert all(b.residency is hb.HostResidency.PINNED for b in layers[1].values())
    assert all(b.residency is hb.HostResidency.PAGEABLE for b in layers[2].values())
    assert all(b.residency is hb.HostResidency.PAGEABLE for b in layers[3].values())
    assert len(reg_calls) == 4
    for i in (0, 1):
        for b in layers[i].values():
            b.unpin()

    # allow_degrade=False: unpins already-pinned banks immediately and raises PinFailed
    reg_calls.clear()
    unreg_calls.clear()
    layers2 = [
        {"gate_up": hb.HostBank((4096,), torch.uint8), "down": hb.HostBank((4096,), torch.uint8)}
        for _ in range(3)
    ]
    with pytest.raises(hb.PinFailed, match="Aborted pinning expert banks"):
        with hb.requested_residency(None, pin_limit_bytes=8192, allow_degrade=False):
            with hb.PinPipeline(pressure_guard=True) as pins:
                for i, d in enumerate(layers2):
                    pins(i, d)
    assert len(reg_calls) == 2 and len(unreg_calls) == 2
    assert all(b.residency is hb.HostResidency.PAGEABLE for d in layers2 for b in d.values())


def _pipeline_layers(n):
    return [
        {"gate_up": hb.HostBank((4096,), torch.uint8), "down": hb.HostBank((4096,), torch.uint8)}
        for _ in range(n)
    ]


def _unpin_all(layers):
    for d in layers:
        for b in d.values():
            if b.residency is hb.HostResidency.PINNED:
                b.unpin()


def test_pin_pipeline_default_ceiling_and_unlimited_override(monkeypatch):
    import freetoken.kernel.pinned as pinned

    monkeypatch.setattr(pinned, "host_register", lambda addr, n: None)
    monkeypatch.setattr(pinned, "host_unregister", lambda addr: None)
    monkeypatch.setattr(hb, "_total_pinned_bytes", 0)
    monkeypatch.setattr(hb, "_os_locked_total", 0)
    monkeypatch.setattr(hb, "_sim_pinned", 0)
    monkeypatch.delenv("FREETOKEN_SKIP_BANK_PIN", raising=False)
    monkeypatch.delenv("FREETOKEN_PIN_PRESSURE_GUARD", raising=False)
    monkeypatch.setattr(hb, "read_memory_psi_full_avg10", lambda: 0.0)
    # A host whose total-minus-reserve fits two 8 KiB layers
    monkeypatch.setenv("FREETOKEN_PIN_RESERVE_GB", "0")
    monkeypatch.setattr(hb, "read_mem_total_bytes", lambda: 2 * 8192)

    monkeypatch.delenv("FREETOKEN_PIN_BUDGET_GB", raising=False)
    layers = _pipeline_layers(4)
    with hb.requested_residency(None, allow_degrade=True):
        with hb.PinPipeline() as pins:
            for i, d in enumerate(layers):
                pins(i, d)
        assert pins.layer_residency(4) == ["pinned", "pinned", "pageable", "pageable"]
    _unpin_all(layers)

    # FREETOKEN_PIN_BUDGET_GB=unlimited must disable the ceiling, with the pressure guard in its default mode
    monkeypatch.setenv("FREETOKEN_PIN_BUDGET_GB", "unlimited")
    layers = _pipeline_layers(4)
    with hb.requested_residency(None, allow_degrade=True):
        with hb.PinPipeline() as pins:
            for i, d in enumerate(layers):
                pins(i, d)
        assert pins.layer_residency(4) == ["pinned"] * 4
        assert not pins.has_degraded
    _unpin_all(layers)


def test_pin_pipeline_pressure_warns_by_default_and_stops_when_enforced(monkeypatch):
    import freetoken.kernel.pinned as pinned

    monkeypatch.setattr(pinned, "host_register", lambda addr, n: None)
    monkeypatch.setattr(pinned, "host_unregister", lambda addr: None)
    monkeypatch.setattr(hb, "_total_pinned_bytes", 0)
    monkeypatch.setattr(hb, "_os_locked_total", 0)
    monkeypatch.setattr(hb, "_sim_pinned", 0)
    monkeypatch.delenv("FREETOKEN_SKIP_BANK_PIN", raising=False)
    monkeypatch.setenv("FREETOKEN_PIN_BUDGET_GB", "unlimited")
    monkeypatch.setattr(hb, "read_memory_psi_full_avg10", lambda: 60.0)
    warnings = []
    monkeypatch.setattr(hb.logger, "warning", lambda msg, *a, **k: warnings.append(msg))

    monkeypatch.delenv("FREETOKEN_PIN_PRESSURE_GUARD", raising=False)
    layers = _pipeline_layers(3)
    with hb.requested_residency(None, allow_degrade=True):
        with hb.PinPipeline() as pins:
            for i, d in enumerate(layers):
                pins(i, d)
        assert pins.layer_residency(3) == ["pinned"] * 3
    assert sum("host memory pressure" in w for w in warnings) == 1
    _unpin_all(layers)

    monkeypatch.setenv("FREETOKEN_PIN_PRESSURE_GUARD", "1")
    layers = _pipeline_layers(3)
    with hb.requested_residency(None, allow_degrade=True):
        with hb.PinPipeline() as pins:
            for i, d in enumerate(layers):
                pins(i, d)
        assert pins.layer_residency(3) == ["pageable"] * 3
    _unpin_all(layers)


def test_plan_serve_lora_ram_accounting_and_native_ceiling(monkeypatch):
    monkeypatch.setattr("freetoken.ruskin_serve._has_ggml_cpu", lambda: True)
    hw = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 30.6, 27.5, is_wsl=False)
    q4_el = ModelSummary(
        "qwen4exp", 29.8, 16.8, 2.3, 10.7, has_nextn_mtp=True, has_expert_lora=True, lora_ram_gb=2.9
    )
    monkeypatch.delenv("FREETOKEN_PIN_BUDGET_GB", raising=False)
    monkeypatch.delenv("FREETOKEN_PIN_RESERVE_GB", raising=False)
    # Experts fit under total - 4 - LoRA = 23.7 GiB: plain pinned offload, no pin cap, no mapping
    monkeypatch.setattr("freetoken.ruskin_serve._has_mapped_split", lambda: True)
    plan_el_fits = plan_serve("/m/q4.gguf", hw, q4_el, lora_paths=["a=/m/a.gguf"])
    assert plan_el_fits.args[plan_el_fits.args.index("--moe-strategy") + 1] == "offload"
    assert "--moe-mapped-experts" not in plan_el_fits.args
    assert "FREETOKEN_PIN_BUDGET_GB" not in plan_el_fits.env
    assert "WARNING" not in plan_el_fits.summary

    # Experts past available RAM: routed-expert LoRA uses offload + --moe-mapped-experts (0 GiB anon expert RAM)
    hw_small = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 20.0, 18.0, is_wsl=False)
    plan_el_mapped = plan_serve("/m/q4.gguf", hw_small, q4_el, lora_paths=["a=/m/a.gguf"])
    assert plan_el_mapped.args[plan_el_mapped.args.index("--moe-strategy") + 1] == "offload"
    assert "--moe-mapped-experts" in plan_el_mapped.args
    assert "WARNING" not in plan_el_mapped.summary

    # Without split-mapped (stale _cpu_moe), enforces FREETOKEN_PIN_BUDGET_GB and warns
    monkeypatch.setattr("freetoken.ruskin_serve._has_mapped_split", lambda: False)
    plan_el = plan_serve("/m/q4.gguf", hw_small, q4_el, lora_paths=["a=/m/a.gguf"])
    # 20.0 - 4.0 - 2.9 = 13.1 GiB < 16.8 GiB
    assert plan_el.env["FREETOKEN_PIN_BUDGET_GB"] == "13.10"
    assert "WARNING" in plan_el.summary
    assert "routed-expert LoRA" in plan_el.summary

    # Dense LoRA on native Linux with large LoRA footprint triggers --moe-mapped-experts when experts > avail - 4 - lora
    hw_tight = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 30.6, 22.0, is_wsl=False)
    q4_dense_lora = ModelSummary(
        "qwen4exp", 29.8, 16.8, 2.3, 10.7, has_nextn_mtp=True, has_expert_lora=False, lora_ram_gb=2.9
    )
    # 16.8 > 22.0 - 4.0 - 2.9 = 15.1 -> mapped activates!
    plan_mapped = plan_serve("/m/q4.gguf", hw_tight, q4_dense_lora, lora_paths=["a=/m/a.gguf"])
    assert "--moe-mapped-experts" in plan_mapped.args


def test_inspect_model_for_serve_scans_all_loras(tmp_path):
    model = tmp_path / "m.gguf"
    _make_unfused_q8_gguf(model, num_layers=1, H=64, I=32, E=4)
    rng = np.random.default_rng(0)
    ad1 = tmp_path / "ad1.gguf"
    ad2 = tmp_path / "ad2.gguf"
    # First adapter has expert LoRA; old code broke early and skipped validating/sizing ad2!
    _write_lora_gguf(ad1, "qwen4exp", 8.0, {
        "blk.0.ffn_gate_exps.weight.lora_a": rng.standard_normal((4, 4, 64)),
        "blk.0.ffn_gate_exps.weight.lora_b": rng.standard_normal((4, 32, 4)),
    })
    _write_lora_gguf(ad2, "qwen4exp", 8.0, {
        "blk.0.attn_q.weight.lora_a": rng.standard_normal((4, 64)),
        "blk.0.attn_q.weight.lora_b": rng.standard_normal((64, 4)),
    })
    ms = inspect_model_for_serve(str(model), [str(ad1), str(ad2)])
    assert ms.has_expert_lora is True
    expected_bytes = (4 * 4 * 64 + 4 * 32 * 4 + 4 * 64 + 64 * 4) * 4
    assert abs(ms.lora_ram_gb * GiB - expected_bytes) < 1024

    # Missing second adapter MUST raise even though first adapter had expert LoRA
    with pytest.raises(FileNotFoundError):
        inspect_model_for_serve(str(model), [str(ad1), str(tmp_path / "missing.gguf")])


def test_engine_bank_bytes_and_auto_cpu_layers_native_linux(tmp_path, monkeypatch):
    from freetoken.engine.engine import _bank_bytes, _check_pin_budget, _pin_budget_bytes

    model = tmp_path / "unfused.gguf"
    expected = _make_unfused_q8_gguf(model, num_layers=4, H=64, I=32, E=8)
    expected_total = sum(g.nbytes + d.nbytes for g, d in expected.values())
    cfg = SimpleNamespace(model_path=str(model), model_config=None, moe_cpu_layers=None, moe_strategy="offload")
    assert _bank_bytes(cfg) == expected_total

    monkeypatch.setenv("FREETOKEN_PIN_BUDGET_GB", str((expected_total // 2) / GiB))
    with pytest.raises(ValueError, match="host-RAM pin ceiling"):
        _check_pin_budget(cfg, reserved=0)
    assert _pin_budget_bytes(reserved=0) == pytest.approx(expected_total // 2, abs=4096)


# ---------------------------------------------------------------------------
# Fix 2: O_DIRECT / pread+DONTNEED GGUF expert bank loading
# ---------------------------------------------------------------------------


def test_load_gguf_expert_banks_never_calls_mmap_data(tmp_path, monkeypatch):
    from freetoken.models.gguf.experts import load_gguf_expert_banks
    from freetoken.models.gguf.reader import GgufTensorInfo

    monkeypatch.setenv("FREETOKEN_SKIP_BANK_PIN", "1")
    unfused = tmp_path / "unfused_q8.gguf"
    fused = tmp_path / "fused_q8.gguf"
    f16 = tmp_path / "unfused_f16.gguf"
    exp_u = _make_unfused_q8_gguf(unfused, num_layers=3, H=64, I=32, E=8)
    exp_f = _make_fused_q8_gguf(fused, num_layers=2, H=64, I=32, E=8)
    exp_f16 = _make_unfused_f16_gguf(f16, num_layers=2, H=32, I=16, E=4)

    def _forbid_mmap(self):
        raise AssertionError(f"GgufTensorInfo.data() mmap was called for {self.name}")

    monkeypatch.setattr(GgufTensorInfo, "data", _forbid_mmap)

    b_u = load_gguf_expert_banks(str(unfused), 3)
    for l, (gu, d) in exp_u.items():
        assert np.array_equal(b_u.sources["gate_up"][l].numpy(), gu)
        assert np.array_equal(b_u.sources["down"][l].numpy(), d)

    b_f = load_gguf_expert_banks(str(fused), 2)
    for l, (gu, d) in exp_f.items():
        assert np.array_equal(b_f.sources["gate_up"][l].numpy(), gu)
        assert np.array_equal(b_f.sources["down"][l].numpy(), d)

    b_f16 = load_gguf_expert_banks(str(f16), 2)
    for l, (gu, d) in exp_f16.items():
        assert b_f16.sources["gate_up"][l].dtype == torch.bfloat16
        assert torch.equal(b_f16.sources["gate_up"][l], gu)
        assert torch.equal(b_f16.sources["down"][l], d)


def test_read_range_into_odirect_fallback_pread_fadvise(tmp_path, monkeypatch):
    p = tmp_path / "data.bin"
    payload = np.random.default_rng(123).integers(0, 256, size=200_003, dtype=np.uint8).tobytes()
    p.write_bytes(payload)

    real_open = os.open
    fadvise_calls = []

    def fake_open(path, flags, *args, **kwargs):
        if hasattr(os, "O_DIRECT") and (flags & os.O_DIRECT):
            raise OSError(22, "Invalid argument (simulated tmpfs)")
        return real_open(path, flags, *args, **kwargs)

    real_fadvise = os.posix_fadvise

    def spy_fadvise(fd, offset, length, advice):
        fadvise_calls.append((offset, length, advice))
        return real_fadvise(fd, offset, length, advice)

    monkeypatch.setattr(os, "open", fake_open)
    monkeypatch.setattr(os, "posix_fadvise", spy_fadvise)

    bank = hb.HostBank((200_003,), torch.uint8)
    n = hb.read_range_into(bank.memoryview(), str(p), file_offset=0, nbytes=200_003, chunk=65536, workers=2)
    assert n == 200_003
    assert bytes(bank.memoryview()[:200_003]) == payload
    assert any(advice == os.POSIX_FADV_DONTNEED and length > 0 for _, length, advice in fadvise_calls)


def test_load_gguf_expert_banks_stops_pinning_on_live_pressure(tmp_path, monkeypatch):
    import freetoken.kernel.pinned as pinned
    from freetoken.models.gguf.experts import load_gguf_expert_banks

    monkeypatch.setattr(pinned, "host_register", lambda addr, n: None)
    monkeypatch.setattr(pinned, "host_unregister", lambda addr: None)
    monkeypatch.setattr(hb, "_total_pinned_bytes", 0)
    monkeypatch.setattr(hb, "_os_locked_total", 0)
    monkeypatch.delenv("FREETOKEN_SKIP_BANK_PIN", raising=False)

    model = tmp_path / "p.gguf"
    _make_unfused_q8_gguf(model, num_layers=4, H=64, I=32, E=8)

    calls = {"n": 0}

    def fake_pressure():
        calls["n"] += 1
        return "memory PSI full avg10=40.0% > 25.0%" if calls["n"] >= 3 else None

    monkeypatch.setattr(hb, "check_pin_pressure", fake_pressure)
    monkeypatch.setenv("FREETOKEN_PIN_PRESSURE_GUARD", "1")  # opt-in: the default only warns
    monkeypatch.setenv("FREETOKEN_PIN_BUDGET_GB", "unlimited")
    banks = load_gguf_expert_banks(str(model), 4)
    assert banks.layer_residency is not None
    assert "pageable" in banks.layer_residency
    # Cleanup registered mmaps
    for role in banks.sources:
        for t in banks.sources[role]:
            pass


# ---------------------------------------------------------------------------
# Fix 3: Streaming LoRA loading parity + real adapter inspection
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_streaming_lora_multi_adapter_parity_and_no_bulk_fp32_stage(tmp_path, monkeypatch):
    from freetoken import lora as ft_lora
    from freetoken.models.gguf import tensors as gguf_tensors

    # Spy: float_tensor (which allocates full np.array copy) must never be called by load_adapters
    monkeypatch.setattr(gguf_tensors, "float_tensor", lambda info: (_ for _ in ()).throw(AssertionError("float_tensor called!")))

    H, I, E = 64, 32, 8

    class _FakeLinear:
        def __init__(self, prefix, in_f, out_f):
            self.prefix = prefix
            self.in_features = in_f
            self.out_features = out_f
            self.output_sizes = [out_f]

    class _FakeMoE:
        def __init__(self, layer_id):
            self.layer_id = layer_id
            self.num_experts = E
            self.hidden_size = H
            self.intermediate_size = I

    lin_q = _FakeLinear("model.layers.0.self_attn.qkv_proj", H, 2 * H)
    lin_o = _FakeLinear("model.layers.0.self_attn.o_proj", H, H)
    lin_q.output_sizes = [H, H // 2, H // 2]
    moe0 = _FakeMoE(0)

    # Patch isinstance checks via real lightweight classes isn't needed if we inherit / mock iter_ops
    from freetoken.layers.linear import _LinearTPImpl
    from freetoken.layers.moe import MoELayer

    lin_q.__class__ = type("_Q", (_LinearTPImpl,), {})
    lin_o.__class__ = type("_O", (_LinearTPImpl,), {})
    moe0.__class__ = type("_M", (MoELayer,), {})

    monkeypatch.setattr(
        "freetoken.layers.base.iter_ops",
        lambda model: [lin_q, lin_o, moe0],
    )
    mcfg = SimpleNamespace(
        num_layers=1,
        hidden_size=H,
        linear_attention_group=lambda: None,
        is_linear_layer=lambda i: False,
    )

    rng = np.random.default_rng(42)
    paths = []
    refs = []
    for k, r in enumerate((4, 8, 4, 2)):
        alpha = float(2 * r)
        Aq = rng.standard_normal((r, H)).astype(np.float32) * 0.2
        Bq = rng.standard_normal((H, r)).astype(np.float32) * 0.2
        Ag = rng.standard_normal((2, r, H)).astype(np.float32) * 0.2
        Bg = rng.standard_normal((2, I, r)).astype(np.float32) * 0.2
        Au = Ag.copy()
        Bu = rng.standard_normal((2, I, r)).astype(np.float32) * 0.2
        Ad = rng.standard_normal((2, r, I)).astype(np.float32) * 0.2
        Bd = rng.standard_normal((2, H, r)).astype(np.float32) * 0.2
        emap = np.zeros((E, 2), dtype=np.float32)
        emap[:, 0], emap[:, 1] = 2, 1.0
        emap[1, 0], emap[1, 1] = 0, 0.0
        emap[5, 0], emap[5, 1] = 1, 0.0
        p = tmp_path / f"ad_{k}.gguf"
        _write_lora_gguf(p, "qwen4exp", alpha, {
            "blk.0.attn_q.weight.lora_a": Aq,
            "blk.0.attn_q.weight.lora_b": Bq,
            "blk.0.ffn_gate_exps.weight.lora_a": Ag,
            "blk.0.ffn_gate_exps.weight.lora_b": Bg,
            "blk.0.ffn_gate_exps.weight.lora_map": emap,
            "blk.0.ffn_up_exps.weight.lora_a": Au,
            "blk.0.ffn_up_exps.weight.lora_b": Bu,
            "blk.0.ffn_up_exps.weight.lora_map": emap,
            "blk.0.ffn_down_exps.weight.lora_a": Ad,
            "blk.0.ffn_down_exps.weight.lora_b": Bd,
            "blk.0.ffn_down_exps.weight.lora_map": emap,
        })
        paths.append(str(p))
        refs.append((alpha / r, Aq, Bq, Ag, Bg, Bu, Ad, Bd))

    device = torch.device("cuda")
    try:
        st = ft_lora.load_adapters(object(), mcfg, paths, device, max_rows=32, dtype=torch.bfloat16)
        assert st.n == 4 and st.rank == 8 and st.has_expert_lora is True
        seg = lin_q._lora[0]
        assert seg.A.dtype == torch.bfloat16 and seg.B.dtype == torch.bfloat16
        assert seg.A.is_cuda and seg.B.is_cuda

        x = torch.randn(4, H, device=device, dtype=torch.bfloat16)
        st.scales[:4] = torch.diag(torch.tensor([ref[0] for ref in refs], device=device))
        y = torch.zeros(4, 2 * H, device=device, dtype=torch.bfloat16)
        ft_lora.apply(lin_q, x, y)
        for k, (sc, Aq, Bq, *_) in enumerate(refs):
            want = sc * ((x[k : k + 1].float() @ torch.from_numpy(Aq).to(device).t()) @ torch.from_numpy(Bq).to(device).t())
            got = y[k : k + 1, :H].float()
            assert (got - want).norm() / want.norm() < 2e-2

        el = moe0._expert_lora
        assert el.A_gu.dtype == torch.bfloat16 and el.B_gu.dtype == torch.bfloat16
        assert el.A_d.dtype == torch.bfloat16 and el.B_d.dtype == torch.bfloat16
        ids = torch.tensor([[1, 5], [1, 5], [1, 5], [1, 5]], dtype=torch.int32, device=device)
        h_out = torch.zeros(4, 2, 2 * I, device=device, dtype=torch.bfloat16)
        ft_lora.apply_expert_gu(el, x, h_out, ids, is_prefill=False)
        for k, (sc, _, _, Ag, Bg, Bu, _, _) in enumerate(refs):
            for ki, slot in enumerate((0, 1)):
                ag = torch.from_numpy(Ag[slot]).to(device)
                bg = torch.cat([torch.from_numpy(Bg[slot]).to(device), torch.from_numpy(Bu[slot]).to(device)], dim=0)
                want = sc * ((x[k : k + 1].float() @ ag.t()) @ bg.t())
                got = h_out[k : k + 1, ki].float()
                assert (got - want).norm() / want.norm() < 2e-2
    finally:
        ft_lora.STATE = None


def test_real_overnight_adapters_inspect_size(tmp_path):
    base = Path("/tmp/overnight_20261220")
    adapters = sorted(str(p) for p in base.rglob("*.gguf")) if base.is_dir() else []
    if not adapters:
        pytest.skip("no /tmp/overnight_20261220 adapters present")
    model = tmp_path / "m.gguf"
    _make_unfused_q8_gguf(model, num_layers=1, H=64, I=32, E=4)
    ms = inspect_model_for_serve(str(model), adapters)
    assert ms.lora_ram_gb > 1.0
    assert ms.has_expert_lora is True


# ---------------------------------------------------------------------------
# E2E CUDA test: unfused GGUF loaded under tight pin ceiling -> hybrid decode
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_e2e_unfused_gguf_pin_ceiling_degrades_to_pageable_hybrid(tmp_path, monkeypatch):
    from freetoken.distributed import get_tp_info, set_tp_info
    from freetoken.models.gguf.experts import load_gguf_expert_banks
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.locked_fetch import LockedLayerFetch, fetch_plan
    from freetoken.moe.offload_cache import OffloadMoeCache

    try:
        get_tp_info()
    except RuntimeError:
        set_tp_info(0, 1)

    from freetoken.third_party.gguf import GGMLQuantizationType, quants

    H, I, E, L, top_k = 64, 32, 8, 4, 2
    model = tmp_path / "e2e_unfused.gguf"
    rng = np.random.default_rng(9)
    tensors = []
    for l in range(L):
        g = quants.quantize((rng.standard_normal((E, I, H)) * 0.1).astype(np.float32), GGMLQuantizationType.Q8_0)
        u = quants.quantize((rng.standard_normal((E, I, H)) * 0.1).astype(np.float32), GGMLQuantizationType.Q8_0)
        d = quants.quantize((rng.standard_normal((E, H, I)) * 0.1).astype(np.float32), GGMLQuantizationType.Q8_0)
        tensors.extend([
            (f"blk.{l}.ffn_gate_exps.weight", [H, I, E], Q8_0, g.tobytes()),
            (f"blk.{l}.ffn_up_exps.weight", [H, I, E], Q8_0, u.tobytes()),
            (f"blk.{l}.ffn_down_exps.weight", [I, H, E], Q8_0, d.tobytes()),
        ])
    _write_gguf(model, tensors, [_s("general.architecture") + struct.pack("<I", 8) + _s("qwen4exp")])

    # Measure one layer's page-rounded bank bytes to set a ceiling allowing exactly 2 of 4 layers pinned.
    b_ref = load_gguf_expert_banks(str(model), L)
    per_layer_aligned = sum(
        ((b_ref.sources[r][0].numel() * b_ref.sources[r][0].element_size() + 4095) // 4096) * 4096
        for r in ("gate_up", "down")
    )

    locked_calls = []
    monkeypatch.setattr(hb, "_os_lock", lambda addr, n: locked_calls.append(n))
    monkeypatch.setattr(hb, "_total_pinned_bytes", 0)
    monkeypatch.setattr(hb, "_os_locked_total", 0)
    monkeypatch.setattr(hb, "check_pin_pressure", lambda: None)

    with hb.requested_residency(None, pin_limit_bytes=2 * per_layer_aligned, allow_degrade=True):
        b_cap = load_gguf_expert_banks(str(model), L)

    assert b_cap.layer_residency == ["pinned", "pinned", "pageable", "pageable"]
    assert locked_calls == []  # overflow layers MUST stay PAGEABLE, never mlock'd

    device = torch.device("cuda")
    layer_tags = [((t, "locked") if i >= 2 else t) for i, t in enumerate(b_cap.layer_tags)]

    def _build_cache(banks, cpu_ids, tags):
        cache = OffloadMoeCache(
            num_layers=L,
            num_experts=E,
            cache_size=16,
            device=device,
            prefill_overlap=False,
            quant_format=banks.quant_format,
            decode_target="hybrid",
            pool_sizes=[8, 8] if cpu_ids else [16],
            pool_of_layer=[1 if i in cpu_ids else 0 for i in range(L)] if cpu_ids else [0] * L,
        )
        cache.cpu_layer_ids = frozenset(cpu_ids)
        if cpu_ids:
            cache.locked_hybrid = frozenset(cpu_ids)
        cache.set_bank_sources(banks.sources, layer_residency=banks.layer_residency, layer_tags=tags, row_tail_bytes=banks.row_tail_bytes)
        layer_formats = [("gguf", {"gate_up_type": Q8_0, "down_type": Q8_0})] * L
        ex = CpuMoeExecutor(
            cache,
            top_k=top_k,
            activation="silu",
            apply_router_weight_on_input=False,
            num_threads=2,
            max_tokens=4,
            device=device,
            layer_formats=layer_formats,
        )
        cache.set_cpu_executor(ex)
        if cpu_ids:
            plan = fetch_plan(1.0, sorted(cpu_ids), lambda: None)
            cache.locked_fetch = LockedLayerFetch(cache, sorted(cpu_ids), plan, 2, ex)
        return cache

    cache_cap = _build_cache(b_cap, {2, 3}, layer_tags)
    cache_ref = _build_cache(b_ref, set(), b_ref.layer_tags)

    # Verify both pinned (0, 1) and degraded pageable (2, 3) layers run exact hybrid decode & prefill copy
    torch.manual_seed(7)
    for l in range(L):
        # Prefill materialize + copy_missing (pageable whole-layer copy for layers 2, 3)
        cache_cap.materialize_layer(l)
        cache_cap.copy_missing()
        cache_ref.materialize_layer(l)
        cache_ref.copy_missing()

        # Verify CPU executor outputs match bit-for-bit across pinned and degraded layers
        x = torch.randn(2, H, dtype=torch.bfloat16, device=device)
        w = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32, device=device)
        ids = torch.tensor([[1, 5], [2, 6]], dtype=torch.int32, device=device)
        out_cap = cache_cap.cpu_executor.decode(l, x, w, ids)
        out_ref = cache_ref.cpu_executor.decode(l, x, w, ids)
        assert torch.isfinite(out_cap).all(), f"layer {l} produced non-finite output"
        assert torch.equal(out_cap, out_ref), f"layer {l} mismatch"

    # Reset slot-pool metadata after prefill materialize before testing decode staged fetch
    cache_cap.reset()
    # Also verify staged fetch for degraded pageable layer 2 matches bank rows
    ids_fetch = torch.tensor([[3, 7]], dtype=torch.int32, device=device)
    orig_ids = ids_fetch.clone()
    w_fetch = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
    slots, _, cpu_ids = cache_cap.ensure_experts_hybrid(2, ids_fetch, w_fetch)
    cache_cap.copy_missing()
    torch.cuda.synchronize()
    for e, s, c in zip(orig_ids[0].tolist(), slots[0].tolist(), cpu_ids[0].tolist()):
        assert (s >= 0) != (c >= 0)
        if s >= 0:
            for (src, _), view in zip(cache_cap.banks, cache_cap.pool_bank_views(2)):
                assert torch.equal(view[s].cpu(), src[2][e])
