"""RuskInfer (FreeToken) inference runtime."""

import os
import warnings

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
warnings.filterwarnings("ignore", message=".*deprecated.*", module=r"flashinfer\..*")

from freetoken.version import __version__

__all__ = ["__version__"]


def _setup_cuda_env() -> None:
    # Prefer a pip-installed CUDA toolkit (nvidia-cuda-nvcc) over a mismatched system one,
    # before anything imports torch.utils.cpp_extension or FlashInfer's JIT.
    try:
        from freetoken.kernel._toolchain import use_pip_cuda_toolkit

        use_pip_cuda_toolkit()
    except Exception:  # never block import on toolchain probing
        pass


_setup_cuda_env()
