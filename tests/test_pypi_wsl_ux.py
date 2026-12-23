"""Tests for seamless PyPI packaging, WSL2 driver diagnostics, kernel cache fetching, and arch guards."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

from freetoken import doctor
from freetoken.kernel import cache_fetch, utils as kernel_utils
from freetoken.ruskin_serve import ModelSummary, ServeHardware, plan_serve


# ---------------------------------------------------------------------------
# 1. Doctor CUDA driver mismatch detection & --fix-cuda command generation
# ---------------------------------------------------------------------------


def test_doctor_cuda_mismatch_wsl_r560():
    msg = doctor.diagnose_cuda_mismatch(
        driver_version="566.36",
        driver_max_cuda=(12, 7),
        gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU",
        torch_cuda="13.0",
        wsl=True,
    )
    assert msg is not None
    assert "WSL2" in msg
    assert "566.36" in msg
    assert "12.7" in msg
    assert "13.0" in msg
    assert "r580+" in msg
    assert "ruskinfer doctor --fix-cuda" in msg
    assert "torch==2.14.1+cu126" in msg


def test_doctor_cuda_no_mismatch_when_compatible():
    assert (
        doctor.diagnose_cuda_mismatch(
            driver_version="580.82",
            driver_max_cuda=(13, 0),
            gpu_name="RTX 4060",
            torch_cuda="13.0",
            wsl=True,
        )
        is None
    )
    assert (
        doctor.diagnose_cuda_mismatch(
            driver_version="566.36",
            driver_max_cuda=(12, 7),
            gpu_name="RTX 4060",
            torch_cuda="12.6",
            wsl=True,
        )
        is None
    )


def test_doctor_fix_cuda_command_shape():
    cmd = doctor.build_fix_cuda_command()
    assert "https://download.pytorch.org/whl/cu126" in cmd
    assert "torch==2.14.1+cu126" in cmd
    assert "torchvision>=0.29,<0.30" in cmd


def test_doctor_json_cli(capsys, monkeypatch):
    monkeypatch.setattr(
        doctor,
        "collect_report",
        lambda: {
            "ruskinfer_version": "0.1.0",
            "python": "3.12.3",
            "os": "Linux 6.8",
            "wsl": False,
            "driver": {"version": "580.0", "max_cuda": "13.0", "gpu_name": "L4"},
            "torch": {"installed": True, "version": "2.14.1+cu130", "cuda": "13.0", "cuda_available": True},
            "cuda_mismatch": None,
            "extensions": {"_pinned_tensor": "ok"},
            "accel": {"flashinfer": False, "sgl_kernel": False},
            "nvcc": {"path": None, "version": None},
            "kernel_cache": {"version": "0.1.0", "cuda_major": 13, "active_cache_present": False, "auto_fetch_enabled": True},
        },
    )
    rc = doctor.main(["--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ruskinfer_version"] == "0.1.0"
    assert payload["cuda_mismatch"] is None


# ---------------------------------------------------------------------------
# 2. ruskin-serve WSL2 auto-tuning & kernel cache re-enabled by default
# ---------------------------------------------------------------------------


def test_ruskin_serve_does_not_disable_kernel_cache_by_default():
    hw = ServeHardware("RTX 4090", 24.0, 23.4, 64.0, 56.0, is_wsl=False)
    q4 = ModelSummary("qwen4exp", 29.8, 16.2, 2.0, 10.7, has_nextn_mtp=True, has_expert_lora=False)
    plan = plan_serve("/m/q4.gguf", hw, q4)
    assert "FREETOKEN_DISABLE_KERNEL_CACHE" not in plan.env


def test_ruskin_serve_wsl_auto_moe_cpu_layers(monkeypatch):
    monkeypatch.setattr("freetoken.ruskin_serve._has_ggml_cpu", lambda: True)
    hw_wsl = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 30.6, 22.0, is_wsl=True)
    q4 = ModelSummary("qwen4exp", 29.8, 16.2, 2.0, 10.7, has_nextn_mtp=True, has_expert_lora=False)

    # Hybrid on WSL2 auto-enables --moe-cpu-layers auto.
    plan = plan_serve("/m/q4.gguf", hw_wsl, q4)
    assert "--moe-cpu-layers" in plan.args
    assert plan.args[plan.args.index("--moe-cpu-layers") + 1] == "auto"

    # Explicit user override replaces it cleanly.
    plan_override = plan_serve("/m/q4.gguf", hw_wsl, q4, extra_args=["--moe-cpu-layers", "4"])
    assert plan_override.args.count("--moe-cpu-layers") == 1
    assert plan_override.args[plan_override.args.index("--moe-cpu-layers") + 1] == "4"

    # Explicit --no-moe-cpu-layers drops it.
    plan_disabled = plan_serve("/m/q4.gguf", hw_wsl, q4, extra_args=["--no-moe-cpu-layers"])
    assert "--moe-cpu-layers" not in plan_disabled.args

    # Routed-expert LoRA on WSL2 uses zero-copy mapped offload when split-mapped is supported.
    monkeypatch.setattr("freetoken.ruskin_serve._has_mapped_split", lambda: True)  # CI has no compiled extension
    q4_elora = ModelSummary("qwen4exp", 29.8, 16.2, 2.0, 10.7, has_nextn_mtp=True, has_expert_lora=True)
    plan_el = plan_serve("/m/q4.gguf", hw_wsl, q4_elora, lora_paths=["/m/ad.gguf"])
    assert "--moe-strategy" in plan_el.args and plan_el.args[plan_el.args.index("--moe-strategy") + 1] == "offload"
    assert "--moe-mapped-experts" in plan_el.args
    assert "--moe-cpu-layers" not in plan_el.args

    # When mapped is unavailable (e.g. biased experts), WSL2 tip warns about the ~50% cap.
    q4_elora_bias = ModelSummary(
        "qwen4exp", 29.8, 16.2, 2.0, 10.7, has_nextn_mtp=True, has_expert_lora=True, has_expert_bias=True
    )
    plan_el_b = plan_serve("/m/q4.gguf", hw_wsl, q4_elora_bias, lora_paths=["/m/ad.gguf"])
    assert "--moe-mapped-experts" not in plan_el_b.args
    assert "--moe-cpu-layers" not in plan_el_b.args
    assert "WSL2 tip" in plan_el_b.summary

    # Mapped experts on WSL2 do not emit --moe-cpu-layers auto (engine rejects that combo).
    hw_small_ram = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 16.0, 12.0, is_wsl=True)
    plan_mapped = plan_serve("/m/q4.gguf", hw_small_ram, q4)
    assert "--moe-mapped-experts" in plan_mapped.args
    assert "--moe-cpu-layers" not in plan_mapped.args

    # Native Linux 32 GB box pins all 16.2 GiB of experts: under total - 4 GiB reserve (26.6), no pin cap.
    monkeypatch.delenv("FREETOKEN_PIN_BUDGET_GB", raising=False)
    monkeypatch.delenv("FREETOKEN_PIN_RESERVE_GB", raising=False)
    hw_linux_32 = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 30.6, 22.0, is_wsl=False)
    plan_linux_32 = plan_serve("/m/q4.gguf", hw_linux_32, q4)
    assert "--moe-cpu-layers" not in plan_linux_32.args
    assert "--moe-mapped-experts" not in plan_linux_32.args
    assert "FREETOKEN_PIN_BUDGET_GB" not in plan_linux_32.env
    assert "Pin cap" not in plan_linux_32.summary

    # Native Linux 64 GB box with ample free RAM does not cap pinning.
    hw_linux_64 = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 64.0, 56.0, is_wsl=False)
    plan_linux_64 = plan_serve("/m/q4.gguf", hw_linux_64, q4)
    assert "--moe-cpu-layers" not in plan_linux_64.args
    assert "FREETOKEN_PIN_BUDGET_GB" not in plan_linux_64.env


# ---------------------------------------------------------------------------
# 3. Kernel-cache arch guard matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arches", "cc", "expected"),
    [
        (("8.0", "8.6", "8.9", "9.0", "10.0", "12.0"), (7, 5), False),
        (("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0"), (7, 5), True),
        (("7.5", "8.0", "8.6", "8.9", "9.0"), (7, 5), True),
        (("7.5", "8.0", "8.6", "8.9", "9.0"), (8, 9), True),
        (("7.5", "8.0", "8.6", "8.9", "9.0"), (12, 0), True),  # forward PTX JIT from 9.0
        (("7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0"), (12, 1), True),
        (("8.0", "9.0"), (8, 6), False),  # missing SASS below max arch
        (None, (7, 5), True),
    ],
)
def test_arch_supported_by_cache(arches, cc, expected):
    assert kernel_utils._arch_supported_by_cache(arches, device_cc=cc) is expected


# ---------------------------------------------------------------------------
# 4. package-kernel-bundle.py + cache_fetch.py roundtrip & security checks
# ---------------------------------------------------------------------------


def _load_packager():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ci" / "package-kernel-bundle.py"
    spec = importlib.util.spec_from_file_location("package_kernel_bundle", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_kernel_bundle_pack_merge_fetch_roundtrip(tmp_path, monkeypatch):
    packager = _load_packager()

    # Create a fake jit_cache dir for cu13 and cu12.
    fake_jit = tmp_path / "jit_cache"
    kdir = fake_jit / "freetoken__radix"
    kdir.mkdir(parents=True)
    (kdir / "freetoken__radix.so").write_bytes(b"ELF-fake-kernel")

    release_dir = tmp_path / "release"
    meta13 = packager.pack_bundle(
        out_dir=release_dir,
        jit_cache_dir=fake_jit,
        version="0.1.0",
        cuda_major=13,
        cuda_version="13.0",
        arches=["7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "12.0"],
    )
    meta12 = packager.pack_bundle(
        out_dir=release_dir,
        jit_cache_dir=fake_jit,
        version="0.1.0",
        cuda_major=12,
        cuda_version="12.6",
        arches=["7.5", "8.0", "8.6", "8.9", "9.0"],
    )
    manifest_path = packager.merge_manifests([meta13, meta12], release_dir / "kernels-manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["bundles"].keys()) == {"cu12", "cu13"}
    assert "7.5" in manifest["bundles"]["cu12"]["arches"]
    assert "12.0" in manifest["bundles"]["cu13"]["arches"]

    # Point cache_fetch at file:// release_dir and an isolated XDG_CACHE_HOME.
    xdg_dir = tmp_path / "cache"
    monkeypatch.setenv("FREETOKEN_OFFLINE", "0")
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))
    monkeypatch.setenv("RUSKINFER_KERNEL_CACHE_URL_BASE", release_dir.as_uri())

    fetched = cache_fetch.fetch_kernel_cache(cuda_major=12, version="0.1.0", quiet=True, strict=True)
    assert fetched is not None
    assert (fetched / "freetoken__radix" / "freetoken__radix.so").read_bytes() == b"ELF-fake-kernel"
    meta = cache_fetch.read_cache_meta(fetched)
    assert meta is not None and meta["cuda_major"] == 12
    assert kernel_utils._validate_cache_meta(fetched, "0.1.0", 12) is True
    assert kernel_utils._validate_cache_meta(fetched, "0.1.0", 13) is False

    # Tampered SHA-256 must fail loudly.
    bad_tar = release_dir / manifest["bundles"]["cu13"]["filename"]
    bad_tar.write_bytes(bad_tar.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cache_fetch.fetch_kernel_cache(cuda_major=13, version="0.1.0", quiet=True, strict=True)


def test_cache_fetch_rejects_tar_traversal(tmp_path):
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        payload = b"nope"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="Unsafe archive member"):
        cache_fetch._safe_extract_tar(evil_tar, tmp_path / "dest")


def test_cache_fetch_offline_and_404_graceful(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("FREETOKEN_OFFLINE", "1")
    assert cache_fetch.auto_fetch_enabled() is False
    assert cache_fetch.fetch_kernel_cache(cuda_major=13, version="0.1.0", strict=False) is None

    monkeypatch.setenv("FREETOKEN_OFFLINE", "0")
    monkeypatch.setenv("RUSKINFER_KERNEL_CACHE_URL_BASE", (tmp_path / "missing").as_uri())
    assert cache_fetch.fetch_kernel_cache(cuda_major=13, version="0.1.0", quiet=True, strict=False) is None


def test_package_kernel_bundle_purelib_data_wheel(tmp_path):
    """Setuptools may put generated jit_cache/ under *.data/purelib/freetoken_kernel_cache/."""
    import zipfile

    packager = _load_packager()
    whl_path = tmp_path / "freetoken_kernel_cache-0.1.0+cu126-py3-none-linux_x86_64.whl"
    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr(
            "freetoken_kernel_cache/_build_meta.py",
            '__version__ = "0.1.0+cu126"\nSUPPORTED_ARCHES = (\'7.5\', \'8.0\', \'8.6\', \'8.9\', \'9.0\')\n',
        )
        zf.writestr(
            "freetoken_kernel_cache-0.1.0+cu126.data/purelib/freetoken_kernel_cache/jit_cache/freetoken__radix/freetoken__radix.so",
            b"ELF-purelib-kernel",
        )
    out_dir = tmp_path / "bundles"
    meta_path = packager.pack_bundle(wheel=whl_path, out_dir=out_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["cuda_major"] == 12
    assert meta["version"] == "0.1.0"
    assert meta["arches"] == ["7.5", "8.0", "8.6", "8.9", "9.0"]
    tar_path = out_dir / meta["filename"]
    assert tar_path.is_file()
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
        assert "cache_meta.json" in names
        assert "freetoken__radix/freetoken__radix.so" in names
