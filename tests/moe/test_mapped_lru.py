"""cpu_moe/mapped_lru.h: expert-granular residency of file-mapped banks (--moe-mapped-experts).

The LRU is process-global, so each test registers a fresh file and reads deltas of the counters."""

import mmap

import numpy as np
import pytest
import torch

_cpu_moe = pytest.importorskip("freetoken.kernel._cpu_moe")
if not hasattr(_cpu_moe, "mapped_register"):
    pytest.skip("extension predates mapped_register; rebuild it", allow_module_level=True)

PAGE = mmap.PAGESIZE


def _bank(tmp_path, rows: int, row_bytes: int) -> torch.Tensor:
    """A file-mapped [rows, row_bytes] bank, registered with the LRU."""
    import os

    path = tmp_path / "bank.bin"
    np.arange(rows * row_bytes, dtype=np.uint32).astype(np.uint8).tofile(path)
    fd = os.open(path, os.O_RDONLY)
    os.fsync(fd)  # clean pages, like a model file's: DONTNEED skips dirty ones
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # start cold
    os.close(fd)
    bank = torch.from_numpy(np.memmap(path, dtype=np.uint8, mode="r", shape=(rows, row_bytes)))
    _cpu_moe.mapped_register(bank.data_ptr(), bank.numel(), os.open(path, os.O_RDONLY), 0)
    return bank


def _delta(before: dict, after: dict) -> dict:
    return {k: after[k] - before[k] for k in ("hits", "misses", "evictions")}


def test_touch_reads_whole_rows_and_evicts_coldest_past_budget(tmp_path):
    row = 4 * PAGE
    bank = _bank(tmp_path, 8, row)
    _cpu_moe.mapped_set_budget(3 * row)
    s0 = _cpu_moe.mapped_stats()
    _cpu_moe.mapped_touch_rows(bank.data_ptr(), row, torch.tensor([0, 1, 2]))
    assert _wait_resident(bank.data_ptr(), 3 * row) == 3 * row // PAGE  # reads in flight are not droppable: let them land
    _cpu_moe.mapped_touch_rows(bank.data_ptr(), row, torch.tensor([0]))  # 0 becomes most recent
    _cpu_moe.mapped_touch_rows(bank.data_ptr(), row, torch.tensor([3]))  # evicts 1, the coldest
    s1 = _cpu_moe.mapped_stats()
    assert _delta(s0, s1) == {"hits": 1, "misses": 4, "evictions": 1}
    assert s1["bytes"] <= s1["budget"]
    # the evicted row really left the page cache (dropped, not just forgotten), the others stay
    assert _resident_pages(bank.data_ptr() + row, row) == 0
    assert _wait_resident(bank.data_ptr() + 3 * row, row) == row // PAGE
    _cpu_moe.mapped_touch_rows(bank.data_ptr(), row, torch.tensor([1]))  # 1 was evicted: a miss again, evicting 2
    s2 = _cpu_moe.mapped_stats()
    assert _delta(s1, s2) == {"hits": 0, "misses": 1, "evictions": 1}
    # the data is untouched by paging out: the mapping refaults it from the file
    assert torch.equal(bank[1], torch.from_numpy(np.arange(row, 2 * row, dtype=np.uint32).astype(np.uint8)))


def test_unregistered_memory_is_never_tracked(tmp_path):
    anon = torch.zeros(4, 2 * PAGE, dtype=torch.uint8)
    s0 = _cpu_moe.mapped_stats()
    _cpu_moe.mapped_touch_rows(anon.data_ptr(), 2 * PAGE, torch.tensor([0, 1, 2, 3]))
    assert _delta(s0, _cpu_moe.mapped_stats()) == {"hits": 0, "misses": 0, "evictions": 0}


def _resident_pages(addr: int, nbytes: int) -> int:
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    vec = (ctypes.c_ubyte * (nbytes // PAGE))()
    assert libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes), vec) == 0
    return sum(v & 1 for v in vec)


def _trim(path, addr: int, file_off: int, nbytes: int) -> None:
    """What kernel reclaim does to a cached range: unmap it and drop it from the page cache."""
    import ctypes
    import os

    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes), 4) == 0  # MADV_DONTNEED
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, file_off, nbytes, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def _wait_resident(addr: int, nbytes: int, timeout: float = 5.0) -> int:
    import time

    deadline = time.time() + timeout
    while (n := _resident_pages(addr, nbytes)) < nbytes // PAGE and time.time() < deadline:
        time.sleep(0.01)
    return n


def test_hit_on_a_trimmed_range_requeues_it(tmp_path):
    row = 8 * PAGE
    bank = _bank(tmp_path, 2, row)
    _cpu_moe.mapped_set_budget(1 << 40)
    _cpu_moe.mapped_touch_rows(bank.data_ptr(), row, torch.tensor([0]))
    assert _wait_resident(bank.data_ptr(), row) == row // PAGE  # the miss queued the whole row
    s0 = _cpu_moe.mapped_stats()
    _cpu_moe.mapped_touch_rows(bank.data_ptr(), row, torch.tensor([0]))  # resident: a plain hit
    s1 = _cpu_moe.mapped_stats()
    assert s1["hits"] - s0["hits"] == 1 and s1["repairs"] == s0["repairs"]
    # the kernel trims the cached row behind the LRU's back
    _trim(tmp_path / "bank.bin", bank.data_ptr(), 0, row)
    assert _resident_pages(bank.data_ptr(), row) == 0
    _cpu_moe.mapped_touch_rows(bank.data_ptr(), row, torch.tensor([0]))
    s2 = _cpu_moe.mapped_stats()
    assert s2["hits"] - s1["hits"] == 1 and s2["repairs"] - s1["repairs"] == 1
    assert _wait_resident(bank.data_ptr(), row) == row // PAGE  # requeued whole, before any fault
    assert torch.equal(bank[0], torch.from_numpy(np.arange(row, dtype=np.uint32).astype(np.uint8)))
