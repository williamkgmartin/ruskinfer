"""Sums a small tensor across GPU processes of one machine, inside CUDA graphs and without a host round trip.

Every rank owns an outbox in shared page-locked host memory. A sum is: publish my part, read the others'. The handshake
is one flag word per (sender, reader), driven by stream memory operations, so the GPU front end does the waiting and no
Python, host callback or GPU-to-GPU link is involved. All flag values are constants, so a captured graph replays it.
"""

from __future__ import annotations

import ctypes
import mmap
import os
from collections.abc import Sequence

import torch

_WAIT_EQ = 0x1  # CU_STREAM_WAIT_VALUE_EQ
_REGISTER_FLAGS = 0x1 | 0x2  # cudaHostRegisterPortable | cudaHostRegisterMapped
_LINE = 64


def expert_range(rank: int, size: int, num_experts: int, split: Sequence[int] = ()) -> tuple[int, int]:
    """The contiguous expert ids ``rank`` owns in every MoE layer; contiguous so a layer's share is one block of each bank.

    ``split``: the ranks' relative shares, for GPUs of different memory; empty for equal ones."""
    weights = list(split) or [1] * size
    if len(weights) != size or min(weights) < 1:
        raise ValueError(f"--expert-split {weights} must be {size} positive numbers")
    if size > num_experts:
        raise ValueError(f"{num_experts} experts cannot be split over {size} GPUs")
    cuts = [sum(weights[:r]) * num_experts // sum(weights) for r in range(size + 1)]
    for r in range(1, size):  # every GPU gets at least one expert
        cuts[r] = min(max(cuts[r], cuts[r - 1] + 1), num_experts - (size - r))
    return cuts[rank], cuts[rank + 1]


def _memop(cuda, name: str):
    fn = getattr(cuda, f"{name}_v2", None) or getattr(cuda, name)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint]
    fn.restype = ctypes.c_int
    return fn


class PhaseTimer:
    """GPU time of each phase of the sums, from CUDA events. A replayed graph has no such events, so only eager sums count."""

    def __init__(self):
        self._marks: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._spare: list[torch.cuda.Event] = []
        self._ms: dict[str, float] = {}
        self._last: torch.cuda.Event | None = None
        self.sums = 0

    def _event(self) -> torch.cuda.Event:
        event = self._spare.pop() if self._spare else torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def start(self) -> None:
        self._last = self._event()
        self.sums += 1

    def mark(self, phase: str) -> None:
        now = self._event()
        self._marks.append((phase, self._last, now))
        self._last = now

    def report(self) -> str | None:
        """Mean microseconds per sum of each phase since the last report; waits for the sums in flight."""
        if not self.sums:
            return None
        self._marks[-1][2].synchronize()
        for phase, begin, end in self._marks:
            self._ms[phase] = self._ms.get(phase, 0.0) + begin.elapsed_time(end)
        self._spare += [event for _, _, event in self._marks]
        line = ", ".join(f"{phase} {ms / self.sums * 1000:.0f} us" for phase, ms in self._ms.items())
        line = f"{self.sums} sums, each: {line}"
        self._marks, self._ms, self.sums = [], {}, 0
        return line


class PeerSum:
    def __init__(self, rank: int, size: int, max_rows: int, width: int, dtype: torch.dtype, device: torch.device, group):
        self.rank, self.size, self.max_rows, self.width, self.dtype, self.device = rank, size, max_rows, width, dtype, device
        cuda = ctypes.CDLL("libcuda.so.1")
        self.timer: PhaseTimer | None = None
        self._write, self._wait = _memop(cuda, "cuStreamWriteValue64"), _memop(cuda, "cuStreamWaitValue64")

        flags = size * size * _LINE
        box = -(-max_rows * width * dtype.itemsize // mmap.PAGESIZE) * mmap.PAGESIZE
        head = -(-flags // mmap.PAGESIZE) * mmap.PAGESIZE
        total = head + size * box
        # rank 0 makes the memory and the others open it through /proc: unlike /dev/shm it has no size limit of its own
        # (Docker gives /dev/shm 64 MB), and it goes away with the last process that maps it
        where = torch.zeros(2, dtype=torch.int64)
        if rank == 0:
            fd = os.memfd_create("ruskinfer-peer-sum")
            os.posix_fallocate(fd, 0, total)
            where = torch.tensor([os.getpid(), fd], dtype=torch.int64)
        group.broadcast(where, root=0).wait()
        if rank != 0:
            fd = os.open("/proc/{}/fd/{}".format(*where.tolist()), os.O_RDWR)
        self._map = mmap.mmap(fd, total)
        group.barrier().wait()  # rank 0's descriptor stays open until everyone has mapped it
        os.close(fd)

        mem = torch.frombuffer(self._map, dtype=torch.uint8)
        self._base = mem.data_ptr()
        rc = torch.cuda.cudart().cudaHostRegister(self._base, total, _REGISTER_FLAGS)
        if int(rc) != 0:
            raise RuntimeError(f"cannot page-lock {total} bytes shared between the GPU processes (cudaHostRegister error {int(rc)})")
        self._boxes = [mem[head + r * box :][: max_rows * width * dtype.itemsize].view(dtype).view(max_rows, width) for r in range(size)]
        group.barrier().wait()

    def close(self) -> None:
        """Call with no sum in flight."""
        if self._base:
            torch.cuda.synchronize(self.device)
            torch.cuda.cudart().cudaHostUnregister(self._base)
            self._base = 0

    def _op(self, fn, sender: int, reader: int, value: int, flags: int) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = fn(stream, self._base + (sender * self.size + reader) * _LINE, value, flags)
        if rc != 0:
            raise RuntimeError(f"CUDA stream memory operation failed (CUresult {rc}); expert parallelism needs driver support for it")

    def sum(self, x: torch.Tensor) -> torch.Tensor:
        """The sum of every rank's ``x``; bit-identical on all of them. Ranks must call it in the same order and shape."""
        if x.shape[0] > self.max_rows:
            return torch.cat([self.sum(part) for part in x.split(self.max_rows)])
        parts = self.gather(x)
        # floating-point addition is not associative: every rank adds in rank order
        out = parts[0].float() if self.size > 2 and self.dtype.is_floating_point else parts[0]
        for part in parts[1:]:
            out = out + part
        return out.to(self.dtype)

    def gather(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Every rank's ``x``, in rank order."""
        rows = x.shape[0]
        assert x.shape == (rows, self.width) and x.dtype == self.dtype, (x.shape, x.dtype, self.width, self.dtype)
        if rows > self.max_rows:
            chunks = [self.gather(part) for part in x.split(self.max_rows)]
            return [torch.cat(parts) for parts in zip(*chunks)]
        peers = [r for r in range(self.size) if r != self.rank]
        timer = None if torch.cuda.is_current_stream_capturing() else self.timer
        if timer:
            timer.start()
        for r in peers:
            self._op(self._wait, self.rank, r, 0, _WAIT_EQ)  # r has read my previous part
        if timer:
            timer.mark("wait for reader")
        self._boxes[self.rank][:rows].copy_(x, non_blocking=True)
        for r in peers:
            self._op(self._write, self.rank, r, 1, 0)
        if timer:
            timer.mark("send")
        parts = []
        for r in range(self.size):
            if r == self.rank:
                parts.append(x)
                continue
            self._op(self._wait, r, self.rank, 1, _WAIT_EQ)
            if timer:
                timer.mark("wait for peer")
            part = torch.empty_like(x)
            part.copy_(self._boxes[r][:rows], non_blocking=True)
            self._op(self._write, r, self.rank, 0, 0)
            if timer:
                timer.mark("receive")
            parts.append(part)
        return parts
