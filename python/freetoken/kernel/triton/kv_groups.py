"""Copy selected fixed-size rows between two pools, one work item per row."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_STEP = 64  # words per vector


@triton.jit
def _copy_rows_kernel(src, dst, src_row, dst_row, take, WORDS: tl.constexpr, STEP: tl.constexpr):
    i = tl.program_id(0)
    if tl.load(take + i):
        s = src + tl.load(src_row + i).to(tl.int64) * WORDS
        d = dst + tl.load(dst_row + i).to(tl.int64) * WORDS
        offs = tl.arange(0, STEP)
        for c in range(0, WORDS, STEP):
            keep = c + offs < WORDS
            tl.store(d + c + offs, tl.load(s + c + offs, mask=keep), mask=keep)


def copy_rows(src: torch.Tensor, dst: torch.Tensor, src_row: torch.Tensor, dst_row: torch.Tensor, take: torch.Tensor) -> None:
    """``dst[dst_row[i]] = src[src_row[i]]`` for every i with ``take[i]``.

    ``src`` and ``dst`` are contiguous ``[rows, ...]`` tensors with the same row shape, a whole number of 4-byte words.
    ``src`` may alias mapped host memory: only taken rows are read. Rows of ``dst_row`` that are taken must be distinct.
    """
    n = int(src_row.numel())
    row_bytes = src[0].numel() * src.element_size()
    assert src.shape[1:] == dst.shape[1:] and src.dtype == dst.dtype and row_bytes % 4 == 0
    assert src.is_contiguous() and dst.is_contiguous() and dst_row.numel() == take.numel() == n
    if n:
        _copy_rows_kernel[(n,)](
            src.view(torch.int32), dst.view(torch.int32), src_row.contiguous(), dst_row.contiguous(), take.contiguous(),
            WORDS=row_bytes // 4, STEP=_STEP, num_warps=2,
        )


__all__ = ["copy_rows"]
