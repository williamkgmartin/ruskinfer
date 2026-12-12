"""CUDA/HIP toolchain/torch consistency checks.

Standalone on purpose: setup.py and the kernel-cache build backend load this
file by path, so it must not import the freetoken package.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess

ALLOW_MISMATCH_ENV = "FREETOKEN_ALLOW_CUDA_MISMATCH"
_TRUE_VALUES = {"1", "true", "yes", "on"}


def _is_rocm() -> bool:
    import torch
    return getattr(torch.version, "hip", None) is not None


def _nvcc_path() -> str | None:
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME:
        return os.path.join(CUDA_HOME, "bin", "nvcc")
    return shutil.which("nvcc")


def use_pip_cuda_toolkit() -> str | None:
    """Point the build env at a pip-installed CUDA toolkit when the system one doesn't fit.

    ``pip install nvidia-cuda-nvcc==13.0.*`` (plus nvidia-nvvm / nvidia-cuda-crt of the
    same version) ships nvcc and headers under ``site-packages/nvidia/cu13``. If the
    user hasn't set CUDA_HOME and the nvcc on PATH is missing or the wrong major for
    torch, export CUDA_HOME/PATH/CPATH to that tree. Returns the root used, if any.
    Must run before torch.utils.cpp_extension is imported (it reads CUDA_HOME once).
    """
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return None
    import importlib.util

    try:
        if _is_rocm():
            return None
        major = torch_cuda_major()
        spec = importlib.util.find_spec("nvidia")
    except ImportError:
        return None
    if major is None or spec is None or not spec.submodule_search_locations:
        return None
    system = shutil.which("nvcc")
    if system is not None:
        release = nvcc_release(system)
        if release is not None and release[0] == major:
            return None
    for base in spec.submodule_search_locations:
        root = os.path.join(base, f"cu{major}")
        if os.path.isfile(os.path.join(root, "bin", "nvcc")):
            os.environ["CUDA_HOME"] = root
            os.environ["PATH"] = os.path.join(root, "bin") + os.pathsep + os.environ.get("PATH", "")
            include = os.path.join(root, "include")
            os.environ["CPATH"] = include + (os.pathsep + os.environ["CPATH"] if os.environ.get("CPATH") else "")
            return root
    return None


def cudart_link_flags() -> list[str]:
    """Linker flags that bind kernels to the selected toolkit's own CUDA runtime.

    tvm-ffi links ``-L$CUDA_HOME/lib64 -lcudart`` ahead of any extra flags, but the pip
    toolkit (nvidia/cu13) keeps its libraries in ``lib/`` and ships only
    ``libcudart.so.<major>``, with no unversioned dev symlink. The bare ``-lcudart`` then
    resolves to whatever system runtime the linker finds (e.g.
    /usr/lib/x86_64-linux-gnu/libcudart.so -> .so.12), loading a second CUDA runtime next
    to torch's. GNU ld searches every ``-L`` directory before its default paths, so a
    shim directory holding ``libcudart.so -> <toolkit>/libcudart.so.<major>`` makes that
    ``-lcudart`` bind the toolkit's runtime. Returns [] when no shim is needed.
    """
    nvcc = _nvcc_path()
    if nvcc is None or os.name == "nt":
        return []
    root = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
    for sub in ("lib64", "lib", os.path.join("targets", "x86_64-linux", "lib")):
        lib = os.path.join(root, sub)
        if not os.path.isdir(lib):
            continue
        if os.path.exists(os.path.join(lib, "libcudart.so")):
            return [f"-L{lib}"] if sub != "lib64" else []
        versioned = sorted(
            (f for f in os.listdir(lib) if re.fullmatch(r"libcudart\.so\.\d+", f)), key=len
        )
        if versioned:
            return [f"-L{_cudart_shim(os.path.join(lib, versioned[0]))}"]
    return []


def _cudart_shim(target: str) -> str:
    import hashlib
    import tempfile

    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    shim = os.path.join(cache, "freetoken", "cudart-link", hashlib.sha256(target.encode()).hexdigest()[:16])
    link = os.path.join(shim, "libcudart.so")
    if os.path.realpath(link) != os.path.realpath(target):
        os.makedirs(shim, exist_ok=True)
        tmp = tempfile.mktemp(prefix=".libcudart.", dir=shim)
        os.symlink(target, tmp)
        os.replace(tmp, link)  # atomic against concurrent builders
    return shim


def nvcc_release(nvcc: str) -> tuple[int, int] | None:
    try:
        proc = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"release (\d+)\.(\d+)", proc.stdout)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def torch_cuda_major() -> int | None:
    import torch

    cuda = getattr(torch.version, "cuda", None)
    return int(cuda.split(".")[0]) if cuda else None


@functools.cache
def check_nvcc_matches_torch() -> None:
    """Refuse to nvcc-compile kernels across CUDA majors.

    nvcc-built binaries link libcudart.so.<nvcc major>; at runtime only the
    torch wheel's own CUDA runtime is guaranteed to be loadable.
    """
    if _is_rocm():
        return  # ROCm uses hipcc, not nvcc
    if os.getenv(ALLOW_MISMATCH_ENV, "").strip().lower() in _TRUE_VALUES:
        return
    torch_major = torch_cuda_major()
    if torch_major is None:
        return
    nvcc = _nvcc_path()
    if nvcc is None:
        return
    release = nvcc_release(nvcc)
    if release is None:
        return
    if release[0] != torch_major:
        import torch

        raise RuntimeError(
            f"nvcc {release[0]}.{release[1]} would build kernels linking "
            f"libcudart.so.{release[0]}, but torch {torch.__version__} ships CUDA "
            f"{torch.version.cuda} (libcudart.so.{torch_major}). Install a CUDA "
            f"{torch_major}.x toolkit, or set {ALLOW_MISMATCH_ENV}=1 to override."
        )
