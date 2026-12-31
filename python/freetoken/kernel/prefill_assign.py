# Added by William Martin (2026) for ruskinfer (Apache-2.0).
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Sequence

import torch

from .utils import load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi import Module

MAX_EXPERTS = 1024  # the kernel keeps four int32 per expert in shared memory


def experts_room(num_experts: int) -> int:
    return next(room for room in (256, 512, MAX_EXPERTS) if num_experts <= room)


@lru_cache(maxsize=None)
def _module(room: int) -> Module:
    args = make_cpp_args(room)
    return load_jit(
        "prefill_assign", *args, cuda_files=["prefill_assign.cuh"], cuda_wrappers=[("launch", f"&PrefillAssign<{args}>::run")]
    )


def prefill_assign_jit(num_experts: int, fields: Sequence[torch.Tensor | int | None], on: torch.Tensor) -> None:
    """Launch the kernel with the fields of ``PrefillAssignParams`` in order (tensors by address) on the GPU of ``on`` (int64 [1])."""
    raw = [0 if f is None else f if isinstance(f, int) else f.data_ptr() for f in fields]
    _module(experts_room(num_experts)).launch(torch.tensor(raw, dtype=torch.int64), on)
