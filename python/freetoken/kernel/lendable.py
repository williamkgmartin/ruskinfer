# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
"""A GPU buffer whose tail can give its memory back to the driver and get memory again at the same address.

Whatever holds the buffer's address (CUDA graphs, copy plans) stays valid; the tail must not be touched while it is lent, and
its contents are lost. Uses the CUDA virtual memory calls, NVIDIA only."""

from __future__ import annotations

import ctypes as C
import sys
import weakref
from functools import lru_cache

import torch

PAGE = 2 << 20  # what the driver maps GPU memory in
_OUT_OF_MEMORY = 2
_DEVICE, _PINNED, _READ_WRITE = 1, 1, 3


class _Location(C.Structure):
    _fields_ = [("type", C.c_int), ("id", C.c_int)]


class _AllocationProp(C.Structure):
    _fields_ = [("type", C.c_int), ("handle_types", C.c_int), ("location", _Location), ("win32", C.c_void_p), ("usage", C.c_ubyte * 8)]


class _AccessDesc(C.Structure):
    _fields_ = [("location", _Location), ("flags", C.c_int)]


@lru_cache(maxsize=1)
def _driver() -> C.CDLL:
    return C.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")


def _call(name: str, *args) -> None:
    code = getattr(_driver(), name)(*args)
    if code == _OUT_OF_MEMORY:
        raise torch.OutOfMemoryError(f"CUDA out of memory in {name}")
    if code:
        raise RuntimeError(f"{name} failed with CUDA error {code}")


def _unmap(ptr: int, nbytes: int) -> None:
    _call("cuMemUnmap", C.c_uint64(ptr), C.c_size_t(nbytes))


def _free(device: int, ptr: int, size: int, mapped: dict[int, int]) -> None:
    torch.cuda.synchronize(device)
    for offset, nbytes in mapped.items():
        _unmap(ptr + offset, nbytes)
    mapped.clear()
    _call("cuMemAddressFree", C.c_uint64(ptr), C.c_size_t(size))


class LendableBuffer:
    """``nbytes`` zeroed bytes on ``device`` (``tensor``), of which those from about ``keep`` on can be lent. The memory goes
    when this object does, so it must outlive every view of ``tensor``."""

    def __init__(self, nbytes: int, keep: int, device: torch.device) -> None:
        assert 0 < keep <= nbytes
        self._location = _Location(_DEVICE, torch.device(device).index if torch.device(device).index is not None else torch.cuda.current_device())
        self._size = -(-nbytes // PAGE) * PAGE
        self._keep = -(-keep // PAGE) * PAGE
        address = C.c_uint64()
        _call("cuMemAddressReserve", C.byref(address), C.c_size_t(self._size), C.c_size_t(0), C.c_uint64(0), C.c_uint64(0))
        self._ptr = address.value
        self._mapped: dict[int, int] = {}  # offset -> bytes
        self.free = weakref.finalize(self, _free, self._location.id, self._ptr, self._size, self._mapped)
        self.free.atexit = False  # the driver is going away with the process
        try:
            self._map(0, self._keep)
            self.restore()
            where = torch.device("cuda", self._location.id)
            storage = torch._C._construct_storage_from_data_pointer(self._ptr, where, self._size)
            self.tensor = torch.empty(0, dtype=torch.uint8, device=where).set_(storage, 0, (nbytes,)).zero_()
            torch.cuda.synchronize(where)  # lend() may come next, and unmapping memory that is being zeroed breaks the context
        except BaseException:
            self.free()
            raise

    @property
    def lendable_bytes(self) -> int:
        return self._size - self._keep

    @property
    def mapped_bytes(self) -> int:
        return sum(self._mapped.values())

    @property
    def lent(self) -> bool:
        return self.lendable_bytes > 0 and self._keep not in self._mapped

    def _map(self, offset: int, nbytes: int) -> None:
        ptr = C.c_uint64(self._ptr + offset)
        prop, handle = _AllocationProp(type=_PINNED, location=self._location), C.c_uint64()
        _call("cuMemCreate", C.byref(handle), C.c_size_t(nbytes), C.byref(prop), C.c_uint64(0))
        try:
            _call("cuMemMap", ptr, C.c_size_t(nbytes), C.c_size_t(0), handle, C.c_uint64(0))
        finally:
            _call("cuMemRelease", handle)  # the mapping keeps the memory
        self._mapped[offset] = nbytes
        access = _AccessDesc(self._location, _READ_WRITE)
        _call("cuMemSetAccess", ptr, C.c_size_t(nbytes), C.byref(access), C.c_size_t(1))

    def lend(self) -> None:
        """Give the tail's memory to the driver. No GPU work may still use the tail."""
        if self.lendable_bytes and not self.lent:
            _unmap(self._ptr + self._keep, self.lendable_bytes)
            del self._mapped[self._keep]

    def restore(self) -> None:
        """Map memory behind the tail again, with undefined contents; raises OutOfMemoryError, and stays lent, if there is none."""
        if self.lendable_bytes and self._keep not in self._mapped:
            self._map(self._keep, self.lendable_bytes)


@lru_cache(maxsize=None)
def lending_works(device: torch.device) -> bool:
    """Whether this driver and torch build can do it, tried on two pages."""
    from freetoken.utils import is_rocm

    if torch.device(device).type != "cuda" or is_rocm():
        return False
    try:
        buffer = LendableBuffer(2 * PAGE, PAGE, device)
        buffer.lend()
        buffer.restore()
        buffer.tensor.fill_(1)
        ok = int(buffer.tensor[-1]) == 1
        buffer.free()
        return ok
    except (OSError, AttributeError, RuntimeError):
        return False
