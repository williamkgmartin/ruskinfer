"""``ruskinfer doctor``: diagnose GPU/driver/CUDA mismatch (incl. WSL2), extensions, and kernel cache."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

CU126_INDEX_URL = "https://download.pytorch.org/whl/cu126"
CU126_TORCH_SPEC = "torch==2.14.1+cu126"
CU126_TORCHVISION_SPEC = "torchvision>=0.29,<0.30"


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


def _parse_cuda_tuple(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    parts = str(raw).strip().split(".")
    if not parts or not parts[0].isdigit():
        return None
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    return (major, minor)


def _driver_max_cuda_from_libcuda() -> tuple[int, int] | None:
    for soname in ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(soname)
            ver = ctypes.c_int(0)
            if lib.cuDriverGetVersion(ctypes.byref(ver)) == 0 and ver.value > 0:
                major = ver.value // 1000
                minor = (ver.value % 1000) // 10
                return (major, minor)
        except OSError:
            continue
        except Exception:
            continue
    return None


def _nvidia_smi_query() -> tuple[str | None, str | None]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=driver_version,name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None, None
    if not out:
        return None, None
    first = out.splitlines()[0]
    drv, _, name = first.partition(",")
    return (drv.strip() or None), (name.strip() or None)


def probe_driver_cuda() -> tuple[str | None, tuple[int, int] | None, str | None]:
    """Return ``(driver_version, max_cuda_tuple, gpu_name)`` without importing torch."""
    drv, gpu_name = _nvidia_smi_query()
    max_cuda = _driver_max_cuda_from_libcuda()
    return drv, max_cuda, gpu_name


def _torch_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda": None,
        "hip": None,
        "cuda_available": False,
        "device_name": None,
        "capability": None,
        "warning": None,
    }
    try:
        import torch
    except ImportError:
        return info
    info["installed"] = True
    info["version"] = getattr(torch, "__version__", None)
    info["cuda"] = getattr(torch.version, "cuda", None)
    info["hip"] = getattr(torch.version, "hip", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        avail = bool(torch.cuda.is_available())
    info["cuda_available"] = avail
    msgs = []
    for w in caught:
        txt = str(w.message).strip()
        if txt and any(k in txt.lower() for k in ("cuda", "nvidia", "driver")):
            msgs.append(txt)
    if msgs:
        info["warning"] = " ".join(msgs)
    if avail:
        try:
            props = torch.cuda.get_device_properties(0)
            info["device_name"] = props.name
            maj, min_ = torch.cuda.get_device_capability(0)
            info["capability"] = [int(maj), int(min_)]
        except Exception:
            pass
    return info


def diagnose_cuda_mismatch(
    *,
    driver_version: str | None = None,
    driver_max_cuda: tuple[int, int] | None = None,
    gpu_name: str | None = None,
    torch_cuda: str | None = None,
    wsl: bool | None = None,
) -> str | None:
    """Return an actionable message when the NVIDIA driver's max CUDA is older than PyTorch's CUDA."""
    if driver_version is None and driver_max_cuda is None and gpu_name is None:
        driver_version, driver_max_cuda, gpu_name = probe_driver_cuda()
    if torch_cuda is None:
        try:
            import torch

            torch_cuda = getattr(torch.version, "cuda", None)
        except ImportError:
            torch_cuda = None
    if wsl is None:
        wsl = is_wsl()

    torch_tuple = _parse_cuda_tuple(torch_cuda)
    if driver_max_cuda is None or torch_tuple is None:
        return None
    if driver_max_cuda >= torch_tuple:
        return None

    gpu_label = gpu_name or "NVIDIA GPU"
    drv_label = driver_version or "unknown"
    max_cuda_str = f"{driver_max_cuda[0]}.{driver_max_cuda[1]}"
    env_label = "WSL2 (Windows host driver)" if wsl else "this host"
    driver_hint = (
        "Update your Windows NVIDIA driver to r580+ (enables CUDA 13 + `ruskinfer[accel]`)."
        if wsl
        else "Update your NVIDIA driver to r580+ (enables CUDA 13 + `ruskinfer[accel]`)."
    )
    return (
        f"CUDA driver mismatch on {env_label}: detected {gpu_label} with driver {drv_label} "
        f"(max CUDA {max_cuda_str}), but PyTorch was built for CUDA {torch_cuda}.\n"
        f"  Option 1 (recommended): {driver_hint}\n"
        "  Option 2 (keep current driver): Run `ruskinfer doctor --fix-cuda` to switch PyTorch to "
        f"`{CU126_TORCH_SPEC}` (no RuskInfer rebuild required)."
    )


def _check_extensions() -> dict[str, str]:
    out: dict[str, str] = {}
    for mod in (
        "freetoken.kernel._pinned_tensor",
        "freetoken.kernel._cpu_moe",
        "freetoken.kernel._row_store",
    ):
        try:
            __import__(mod)
            out[mod.rsplit(".", 1)[-1]] = "ok"
        except Exception as exc:
            out[mod.rsplit(".", 1)[-1]] = f"error: {exc}"
    try:
        from freetoken.kernel import ggml_cpu

        sel = ggml_cpu.select()
        out["ggml_cpu"] = f"ok ({sel.name})" if sel is not None else "unavailable"
    except Exception as exc:
        out["ggml_cpu"] = f"error: {exc}"
    return out


def _check_optional_accel() -> dict[str, bool]:
    res: dict[str, bool] = {}
    for name in ("flashinfer", "sgl_kernel"):
        try:
            res[name] = importlib.util.find_spec(name) is not None
        except Exception:
            res[name] = False
    return res


def _detect_nvcc() -> dict[str, str | None]:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        sp_nvidia = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia"
        for cand in (sp_nvidia / "cu13" / "bin" / "nvcc", sp_nvidia / "cuda_nvcc" / "bin" / "nvcc"):
            if cand.is_file():
                nvcc = str(cand)
                break
    ver: str | None = None
    if nvcc:
        try:
            proc = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=False, timeout=5)
            for line in proc.stdout.splitlines():
                if "release " in line:
                    ver = line.strip()
                    break
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"path": nvcc, "version": ver}


def collect_report() -> dict[str, Any]:
    from freetoken.kernel.cache_fetch import cache_status
    from freetoken.version import __version__

    wsl = is_wsl()
    drv_ver, drv_max_cuda, gpu_name = probe_driver_cuda()
    torch_inf = _torch_info()
    mismatch = diagnose_cuda_mismatch(
        driver_version=drv_ver,
        driver_max_cuda=drv_max_cuda,
        gpu_name=gpu_name,
        torch_cuda=torch_inf.get("cuda"),
        wsl=wsl,
    )
    torch_major = int(torch_inf["cuda"].split(".")[0]) if torch_inf.get("cuda") else None
    report: dict[str, Any] = {
        "ruskinfer_version": __version__,
        "python": sys.version.split()[0],
        "os": f"{platform.system()} {platform.release()}",
        "wsl": wsl,
        "driver": {
            "version": drv_ver,
            "max_cuda": f"{drv_max_cuda[0]}.{drv_max_cuda[1]}" if drv_max_cuda else None,
            "gpu_name": gpu_name,
        },
        "torch": torch_inf,
        "cuda_mismatch": mismatch,
        "extensions": _check_extensions(),
        "accel": _check_optional_accel(),
        "nvcc": _detect_nvcc(),
        "kernel_cache": cache_status(cuda_major=torch_major),
    }
    return report


def build_fix_cuda_command() -> list[str]:
    uv = shutil.which("uv")
    if uv:
        return [
            uv,
            "pip",
            "install",
            "--python",
            sys.executable,
            "--index-url",
            CU126_INDEX_URL,
            CU126_TORCH_SPEC,
            CU126_TORCHVISION_SPEC,
        ]
    return [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--index-url",
        CU126_INDEX_URL,
        CU126_TORCH_SPEC,
        CU126_TORCHVISION_SPEC,
    ]


def fix_cuda(*, yes: bool = False) -> int:
    drv_ver, drv_max_cuda, gpu_name = probe_driver_cuda()
    if drv_max_cuda is not None and drv_max_cuda[0] < 12:
        print(
            f"Error: detected driver {drv_ver or 'unknown'} (max CUDA {drv_max_cuda[0]}.{drv_max_cuda[1]}), "
            "which is too old for CUDA 12.6 PyTorch. Please update your NVIDIA driver.",
            file=sys.stderr,
        )
        return 1

    cmd = build_fix_cuda_command()
    printable = " ".join(cmd)
    print(f"Planned install ({gpu_name or 'GPU'}, driver {drv_ver or 'unknown'}):")
    print(f"  {printable}")
    if not yes:
        if not sys.stdin.isatty():
            print("Re-run with --yes to apply non-interactively.", file=sys.stderr)
            return 1
        reply = input("Proceed? [y/N] ").strip().lower()
        if reply not in {"y", "yes"}:
            print("Cancelled.")
            return 1
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        return proc.returncode
    check = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"],
        check=False,
    )
    return check.returncode


def _print_report(report: dict[str, Any]) -> None:
    os_label = f"{report['os']} [WSL2]" if report["wsl"] else report["os"]
    print(f"RuskInfer    : {report['ruskinfer_version']} (Python {report['python']}, {os_label})")
    drv = report["driver"]
    t = report["torch"]
    if drv["gpu_name"] or drv["version"]:
        print(f"NVIDIA Driver: {drv['version'] or 'unknown'} (max CUDA {drv['max_cuda'] or 'unknown'}) · {drv['gpu_name'] or 'GPU'}")
    else:
        print("NVIDIA Driver: not detected")
    if t["installed"]:
        status = "CUDA OK" if t["cuda_available"] else "CUDA UNAVAILABLE"
        cap = f" sm_{t['capability'][0]}{t['capability'][1]}" if t["capability"] else ""
        print(f"PyTorch      : {t['version']} (cuda={t['cuda']}, {status}{cap})")
    else:
        print("PyTorch      : not installed")

    if report["cuda_mismatch"]:
        print(f"\nWARNING: {report['cuda_mismatch']}\n")

    ext_str = ", ".join(f"{k}={v}" for k, v in report["extensions"].items())
    print(f"Extensions   : {ext_str}")
    accel_str = ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in report["accel"].items())
    print(f"Accel extras : {accel_str}")
    kc = report["kernel_cache"]
    kc_cuda = f"cu{kc['cuda_major']}" if kc["cuda_major"] is not None else "unknown"
    kc_state = "cached" if kc["active_cache_present"] else ("auto-fetch enabled" if kc["auto_fetch_enabled"] else "not cached (offline/disabled)")
    print(f"Kernel cache : v{kc['version']} ({kc_cuda}) -> {kc_state}")
    nvcc = report["nvcc"]
    print(f"nvcc         : {nvcc['path'] + ' (' + (nvcc['version'] or '') + ')' if nvcc['path'] else 'not found (not needed with prebuilt kernels)'}")


def main(argv: list[str] | None = None, *, prog: str = "ruskinfer doctor") -> int:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Inspect GPU, NVIDIA driver, PyTorch CUDA compatibility, native extensions, and kernel cache.",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    ap.add_argument("--fix-cuda", action="store_true", help="Install CUDA 12.6 PyTorch matching r550-r575 / WSL2 drivers")
    ap.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt for --fix-cuda")
    ns = ap.parse_args(argv)

    if ns.fix_cuda:
        return fix_cuda(yes=ns.yes)

    report = collect_report()
    if ns.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)
    if report["cuda_mismatch"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
