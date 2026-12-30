"""Reusable pinned host-bank primitives shared by the fast expert-load paths.

Two ideas the parallel read of the original checkpoint and FTW (read a repacked
contiguous cache) paths both rely on:

* **pin-after-fill** -- allocate the bank as a *lazy* anonymous ``mmap`` (no pages
  resident, instant), fill it with real data, and only THEN ``cudaHostRegister`` it.
  Registering already-resident pages just page-locks them; registering a lazy mmap first
  faults+zero-fills every page (~137 GiB -> ~47 s for DSV4) and that zero-fill is then
  immediately overwritten by the read. So pin-after-fill removes a whole redundant pass.
* **chunked multi-threaded O_DIRECT** -- DMA straight from disk into the (page-aligned)
  bank, bypassing the page cache, with many concurrent ``preadv`` on one fd (scales to the
  device's queue-depth ceiling even for a single file).

The mmaps are held for the process lifetime (the banks live as long as the offload cache).
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import mmap
import os
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)

_BLK = 4096  # O_DIRECT alignment (page size)
_GiB = 1 << 30


def _read_cgroup_pair(lim_p: str | Path, cur_p: str | Path) -> tuple[int, int | None] | None:
    try:
        raw = Path(lim_p).read_text().strip()
    except OSError:
        return None
    if not raw.isdigit():
        return None
    limit = int(raw)
    if not (0 < limit < (1 << 50)):
        return None
    cur = None
    try:
        c_raw = Path(cur_p).read_text().strip()
        if c_raw.isdigit():
            # the group is charged for the page cache of the files it read, which the kernel drops on demand
            cur = max(0, int(c_raw) - _reclaimable_bytes(Path(cur_p).with_name("memory.stat")))
    except OSError:
        pass
    return limit, cur


def _reclaimable_bytes(stat: Path) -> int:
    try:
        rows = dict(line.split() for line in stat.read_text().splitlines())
    except (OSError, ValueError):
        return 0
    prefix = "total_" if "total_inactive_file" in rows else ""  # v1 lists the subtree's sums as total_*
    return sum(int(rows.get(f"{prefix}{k}", 0)) for k in ("inactive_file", "active_file"))


def _read_cgroup_memory_bytes() -> tuple[int | None, int | None]:
    best_lim: int | None = None
    best_cur: int | None = None

    def _consider(pair: tuple[int, int | None] | None) -> None:
        nonlocal best_lim, best_cur
        if pair is None:
            return
        lim, cur = pair
        if best_lim is None or lim < best_lim:
            best_lim, best_cur = lim, cur

    try:
        cg_text = Path("/proc/self/cgroup").read_text()
    except OSError:
        cg_text = ""

    v2_root = Path("/sys/fs/cgroup")
    v1_root = Path("/sys/fs/cgroup/memory")
    for line in cg_text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, rel_raw = parts
        rel = rel_raw.lstrip("/")
        if controllers == "":
            cur_dir = (v2_root / rel) if rel else v2_root
            while True:
                _consider(_read_cgroup_pair(cur_dir / "memory.max", cur_dir / "memory.current"))
                if cur_dir == v2_root or cur_dir.parent == cur_dir:
                    break
                cur_dir = cur_dir.parent
        elif "memory" in controllers.split(","):
            cur_dir = (v1_root / rel) if rel else v1_root
            while True:
                _consider(_read_cgroup_pair(cur_dir / "memory.limit_in_bytes", cur_dir / "memory.usage_in_bytes"))
                if cur_dir == v1_root or cur_dir.parent == cur_dir:
                    break
                cur_dir = cur_dir.parent

    _consider(_read_cgroup_pair("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"))
    _consider(_read_cgroup_pair("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"))
    return best_lim, best_cur


def _read_meminfo_bytes(key: str) -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(f"{key}:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1]) * 1024
    except OSError:
        pass
    return None


def read_mem_total_bytes() -> int | None:
    """Host total RAM in bytes, clamped by finite cgroup v2/v1 limits."""
    total = _read_meminfo_bytes("MemTotal")
    cg_lim, _ = _read_cgroup_memory_bytes()
    if cg_lim is not None:
        return min(total, cg_lim) if (total is not None and total > 0) else cg_lim
    return total


def read_mem_available_bytes() -> int | None:
    """Host available RAM in bytes, clamped by finite cgroup v2/v1 headroom."""
    avail = _read_meminfo_bytes("MemAvailable")
    cg_lim, cg_cur = _read_cgroup_memory_bytes()
    if cg_lim is not None:
        if cg_cur is not None:
            cg_avail = max(0, cg_lim - cg_cur)
        else:
            cg_avail = cg_lim
        return min(avail, cg_avail) if avail is not None else cg_avail
    return avail


def read_memory_psi_full_avg10() -> float | None:
    """Linux memory PSI ``full avg10`` percentage, or ``None`` if unavailable."""
    try:
        with open("/proc/pressure/memory") as f:
            for line in f:
                if line.startswith("full "):
                    for tok in line.split():
                        if tok.startswith("avg10="):
                            return float(tok.split("=", 1)[1])
    except (OSError, ValueError):
        pass
    return None


_DEFAULT_PIN_RESERVE_GB = 4.0


def pin_reserve_bytes() -> int:
    """Host RAM the default pin ceiling leaves unpinned: ``FREETOKEN_PIN_RESERVE_GB`` (default 4 GiB)."""
    env = os.environ.get("FREETOKEN_PIN_RESERVE_GB", "").strip()
    try:
        gb = float(env) if env else _DEFAULT_PIN_RESERVE_GB
    except ValueError:
        gb = _DEFAULT_PIN_RESERVE_GB
    return max(0, int(gb * _GiB))


def host_pin_ceiling_bytes(
    *,
    ram_total_bytes: int | None = None,
    lora_ram_bytes: int = 0,
    reserved_bytes: int = 0,
    reserve_bytes: int | None = None,
) -> int | None:
    """Default page-locked host-RAM ceiling: ``total - reserve - lora - reserved`` (``None`` when total RAM is unknown).

    ``total`` is MemTotal clamped by any finite cgroup limit, so inside a ``systemd-run -p MemoryMax=`` unit the unit's
    cap is the budget. Expert banks occupy host RAM whether they are pinned or pageable, so a lower ceiling saves no
    memory: it only moves layers to the slower CPU executor. The ceiling is therefore a backstop that keeps pinning
    from claiming the last ``reserve`` bytes the OS and the process's own pageable memory need."""
    total = read_mem_total_bytes() if ram_total_bytes is None else ram_total_bytes
    if total is None or total <= 0:
        return None
    reserve = pin_reserve_bytes() if reserve_bytes is None else reserve_bytes
    return max(0, total - reserve - lora_ram_bytes - reserved_bytes)


def pin_budget_override() -> tuple[bool, int | None]:
    """``FREETOKEN_PIN_BUDGET_GB``: ``(True, bytes)`` for a number, ``(True, None)`` for ``unlimited``/``none``/``off``,
    ``(False, None)`` when unset or unparsable."""
    env = os.environ.get("FREETOKEN_PIN_BUDGET_GB", "").strip()
    if not env:
        return False, None
    if env.lower() in ("none", "unlimited", "off"):
        return True, None
    try:
        return True, max(0, int(float(env) * _GiB))
    except ValueError:
        logger.warning(f"ignoring FREETOKEN_PIN_BUDGET_GB={env!r}: expected GiB or 'unlimited'")
        return False, None


def resolve_pin_ceiling_bytes(*, reserved_bytes: int = 0, lora_ram_bytes: int = 0) -> int | None:
    """The pin ceiling in force: the ``FREETOKEN_PIN_BUDGET_GB`` override if set, else :func:`host_pin_ceiling_bytes`."""
    is_set, cap = pin_budget_override()
    if is_set:
        return cap
    return host_pin_ceiling_bytes(reserved_bytes=reserved_bytes, lora_ram_bytes=lora_ram_bytes)


def pressure_guard_mode() -> str:
    """``FREETOKEN_PIN_PRESSURE_GUARD``: ``warn`` (default) logs memory pressure seen while pinning; ``1``/``on``/``enforce``
    stops pinning (remaining layers stay pageable, or the load aborts where it cannot degrade); ``0``/``off`` skips the check."""
    v = os.environ.get("FREETOKEN_PIN_PRESSURE_GUARD", "warn").strip().lower()
    if v in ("0", "false", "no", "off"):
        return "off"
    if v in ("1", "true", "yes", "on", "enforce"):
        return "enforce"
    return "warn"


def _pressure_guard_enabled() -> bool:
    """Whether memory pressure stops pinning (opt-in ``enforce`` mode)."""
    return pressure_guard_mode() == "enforce"


def check_pin_pressure(*, psi_limit: float | None = None) -> str | None:
    """Return a human-readable reason when memory PSI ``full avg10`` exceeds ``FREETOKEN_PIN_PSI_FULL_AVG10`` (default 25%).

    MemAvailable is deliberately not checked: the loader's own bank fill lowers it, and pinning a filled bank adds no
    memory, so a MemAvailable floor would degrade layers without relieving anything."""
    if pressure_guard_mode() == "off":
        return None
    if psi_limit is None:
        try:
            psi_limit = float(os.environ.get("FREETOKEN_PIN_PSI_FULL_AVG10", "25.0"))
        except ValueError:
            psi_limit = 25.0
    psi = read_memory_psi_full_avg10()
    if psi is not None and psi > psi_limit:
        return f"memory PSI full avg10={psi:.1f}% > {psi_limit:.1f}%"
    return None


_pin_lock = threading.Lock()
_total_pinned_bytes = 0
_os_locked_total = 0  # bytes locked so far; the OS lock ceiling is a per-process quota
_os_lock_failed = False  # sticky: once over quota, later (bigger-total) locks fail too
_os_lock_skip_warned: set[str] = set()


def nonreclaimable_bytes() -> int:
    """Total host bytes currently page-locked via ``cudaHostRegister``/``cudaHostAlloc`` or ``mlock``."""
    with _pin_lock:
        return _total_pinned_bytes + _os_locked_total


class PinFailed(RuntimeError):
    """cudaHostRegister refused a bank: the host is out of pinnable RAM or over its pin quota."""


class HostResidency(str, Enum):
    """Residency class of a host bank layer.

    Only PINNED (cudaHostRegister'd) memory can feed the GPU movement paths; LOCKED (mlock'd, no device address) and PAGEABLE layers must decode on the CPU executor.
    The non-pinned classes exist for hosts that cap CUDA pin quota (WSL/WDDM: ~half of RAM).
    """

    PINNED = "pinned"
    LOCKED = "locked"
    PAGEABLE = "pageable"
    # filled but not settled: probe_pin settles the layer after the load (--moe-cpu-layers auto finds the pin limit)
    DEFERRED = "deferred"


# FREETOKEN_SIMULATE_PIN_CAP_GB fails pins past that many GiB, like a driver pin quota (WSL/WDDM), to exercise the pin probe on hosts without one
_sim_pinned = 0


def _sim_pin_cap() -> int | None:
    value = os.environ.get("FREETOKEN_SIMULATE_PIN_CAP_GB")
    return int(float(value) * 2**30) if value else None


def charge_pin(nbytes: int) -> None:
    """Count ``nbytes`` against the simulated pin cap; raise PinFailed past it (no-op without the cap)."""
    global _sim_pinned
    cap = _sim_pin_cap()
    if cap is None:
        return
    if _sim_pinned + nbytes > cap:
        raise PinFailed(f"simulated pin cap {cap / 2**30:.1f} GiB reached")
    _sim_pinned += nbytes


def refund_pin(nbytes: int) -> None:
    global _sim_pinned
    if _sim_pin_cap() is not None:
        _sim_pinned -= nbytes


_DEFAULT_CHUNK = 8 << 20

# Hold the mmaps for the process lifetime; the offload cache reads from these banks forever.
_LIVE_BUFFERS: list[mmap.mmap] = []

def _env_born_pinned() -> bool | None:
    """``FREETOKEN_BANK_CUDA_ALLOC`` tri-state: unset -> ``None`` (default applies), else the parsed boolean."""
    v = os.environ.get("FREETOKEN_BANK_CUDA_ALLOC", "").strip().lower()
    if not v:
        return None
    return v in ("1", "true", "yes", "on")


def born_pinned_default() -> bool:
    """Whether PINNED serving banks use cudaHostAlloc instead of mmap + register-after-fill.

    Off by default: registered mmaps already read at the PCIe roofline and lazy mmaps commit pages only on fill. ``FREETOKEN_BANK_CUDA_ALLOC`` overrides."""
    env = _env_born_pinned()
    if env is not None:
        return env
    return False


class HostBank:
    """A page-aligned host buffer + its torch view, page-locked on demand: allocate -> fill -> ``pin()``/``lock()``.

    * ``"mmap"`` (default) -- lazy anonymous mmap; pages materialize on fill, then ``pin()`` registers or ``lock()`` OS-locks it.
    * ``"cuda"`` -- cudaHostAlloc, born pinned+mapped; ``pin()``/``lock()``/``release()`` are no-ops and it never takes LOCKED. See :func:`born_pinned_default`.

    The buffer is rounded up to the O_DIRECT block; ``tensor`` views exactly ``nbytes``. ``backing=None`` follows ``FREETOKEN_BANK_CUDA_ALLOC``."""

    __slots__ = ("tensor", "addr", "nbytes", "_buf", "_pinned", "_locked", "_span")

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype,
                 *, backing: str | None = None):
        if backing is None:
            plan = _requested_residency
            # a plan with non-pinned labels vetoes born-pinned: cudaHostAlloc spends the pin quota the plan exists to save
            born = _env_born_pinned() and (plan is None or not plan.has_unpinned)
            backing = "cuda" if born else "mmap"
        assert backing in ("mmap", "cuda"), backing
        elsize = torch.empty((), dtype=dtype).element_size()
        self.nbytes = math.prod(shape) * elsize
        asize = ((self.nbytes + _BLK - 1) // _BLK) * _BLK
        if backing == "cuda":
            from freetoken.kernel.pinned import alloc_pinned_tensor

            # direct-IO readers need page alignment, but cudaHostAlloc only guarantees ~512 in practice
            # over-allocate one block and carve the aligned window; the numpy slice keeps the pinned storage alive via .base
            raw = alloc_pinned_tensor(asize + _BLK, dtype=torch.uint8)  # cudaMallocHost
            raw.zero_()  # keep the anonymous-mmap guarantee: unwritten regions stay zero
            off = (-raw.data_ptr()) % _BLK
            self._buf = raw.numpy()[off:off + asize]
            self.addr = raw.data_ptr() + off
            assert self.addr % _BLK == 0
            self._pinned = True  # born pinned+mapped; pin() is a no-op
            with _pin_lock:
                global _total_pinned_bytes
                _total_pinned_bytes += asize
        else:
            self._buf = mmap.mmap(-1, asize)  # lazy: address space only, no resident pages yet
            _LIVE_BUFFERS.append(self._buf)
            self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self._buf))
            self._pinned = False
        self.tensor = torch.frombuffer(self._buf, dtype=dtype, count=self.nbytes // elsize).view(*shape)
        self._locked = False
        self._span = (0, asize)

    def use_rows(self, lo: int, hi: int) -> None:
        """Only rows [lo, hi) are ever filled and read: page-lock just their pages, and leave the rest unbacked."""
        assert not self._locked
        if self._pinned:
            return  # born pinned: the whole buffer is committed already
        row = self.nbytes // self.tensor.shape[0]
        self._span = (lo * row // _BLK * _BLK, -(-hi * row // _BLK) * _BLK)

    @property
    def pin_bytes(self) -> int:
        """What ``pin()`` page-locks."""
        return self._span[1] - self._span[0]

    @property
    def residency(self) -> HostResidency:
        if self._pinned:
            return HostResidency.PINNED
        if self._locked:
            return HostResidency.LOCKED
        return HostResidency.PAGEABLE

    def memoryview(self) -> memoryview:
        return memoryview(self._buf)

    def pin(self) -> None:
        """cudaHostRegister the (now-filled) buffer -- pin-after-fill.

        ``FREETOKEN_SKIP_BANK_PIN=1`` makes this a no-op for CPU-only tooling (the FTW converter); never set it when serving, the GPU paths need registered banks."""
        if self._pinned:
            return
        if os.environ.get("FREETOKEN_SKIP_BANK_PIN", "").strip().lower() in ("1", "true", "yes", "on"):
            return
        from freetoken.kernel.pinned import host_register

        charge_pin(self.pin_bytes)
        try:
            host_register(self.addr + self._span[0], self.pin_bytes)
        except RuntimeError as exc:
            refund_pin(self.pin_bytes)
            raise PinFailed(f"cudaHostRegister failed for {self.pin_bytes / 2**30:.1f} GiB") from exc
        self._pinned = True
        with _pin_lock:
            global _total_pinned_bytes
            _total_pinned_bytes += self.pin_bytes

    def unpin(self) -> None:
        """Undo ``pin()`` on an mmap bank; its pages stay resident (born-pinned banks cannot unpin)."""
        if not self._pinned or not isinstance(self._buf, mmap.mmap):
            return
        from freetoken.kernel.pinned import host_unregister

        host_unregister(self.addr + self._span[0])
        refund_pin(self.pin_bytes)
        with _pin_lock:
            global _total_pinned_bytes
            _total_pinned_bytes = max(0, _total_pinned_bytes - self.pin_bytes)
        self._pinned = False

    def release(self) -> None:
        """Drop the resident pages; the address space stays valid, the contents become undefined.

        For buffers that are done being read (the converter). No-op for born-pinned banks: registered pages cannot be dropped."""
        if self._pinned:
            return
        self._buf.madvise(mmap.MADV_DONTNEED)

    def lock(self) -> None:
        """mlock the (now-filled) buffer: resident without CUDA pin quota, but with no device address, so the GPU cannot gather its rows.

        Lock after fill, or the lazy mmap faults+zero-fills every page. A failed lock (RLIMIT_MEMLOCK), active pin ceiling, or memory pressure leaves the bank PAGEABLE, which every consumer treats the same."""
        if self._locked or self._pinned:  # cudaHostRegister already page-locks
            return
        global _os_lock_failed
        if _os_lock_failed:
            return  # the quota is exhausted for good; skip the syscall spam
        nbytes = self.pin_bytes
        reason = check_pin_pressure() if _pressure_guard_enabled() else None
        if reason is None:
            ceiling = resolve_pin_ceiling_bytes()
            cur = nonreclaimable_bytes()
            if ceiling is not None and cur + nbytes > ceiling:
                reason = (
                    f"non-reclaimable RAM {(cur + nbytes) / _GiB:.2f} GiB exceeds "
                    f"host ceiling {ceiling / _GiB:.2f} GiB"
                )
        if reason is not None:
            key = "pressure" if "PSI" in reason else "ceiling"
            if key not in _os_lock_skip_warned:
                _os_lock_skip_warned.add(key)
                logger.warning(f"skipping mlock and leaving bank PAGEABLE: {reason}")
            return
        try:
            _os_lock(self.addr + self._span[0], nbytes)
        except (OSError, ImportError) as exc:
            _os_lock_failed = True
            logger.warning(f"bank lock failed; leaving this and later banks pageable: {exc}")
            return
        self._locked = True


def _os_lock(addr: int, nbytes: int) -> None:
    global _os_locked_total
    import resource

    # grow the soft RLIMIT_MEMLOCK (defaults to a few MiB); the hard limit needs privilege, past it mlock fails below
    want = _os_locked_total + nbytes + (256 << 20)
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY and soft < want:
        new_soft = want if hard == resource.RLIM_INFINITY else min(want, hard)
        if new_soft > soft:
            try:
                resource.setrlimit(resource.RLIMIT_MEMLOCK, (new_soft, hard))
            except (OSError, ValueError):
                pass  # keep the old limit; mlock below reports the real ceiling
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes)):
        err = ctypes.get_errno()
        raise OSError(
            err,
            f"mlock({nbytes / 2**30:.1f} GiB): {os.strerror(err)} "
            f"(RLIMIT_MEMLOCK / `ulimit -l` caps OS-locked bytes; raise it or "
            f"shrink --moe-cpu-layers)",
        )
    with _pin_lock:
        _os_locked_total += nbytes


def alloc_banks(specs: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> dict[str, HostBank]:
    """Allocate (lazy, unpinned) host banks from ``{name: (shape, dtype)}``."""
    return {name: HostBank(shape, dtype) for name, (shape, dtype) in specs.items()}


class _ResidencyPlan:
    """Per-layer ``HostResidency`` labels, ambiently visible to the bank settle points.

    Installed by ``load_expert_banks`` around the provider dispatch so every loader honors --moe-cpu-layers without a new parameter in each signature. ``applied`` flips once a settle point consults the plan."""

    __slots__ = ("labels", "applied", "has_unpinned", "actual", "deferred", "pin_limit_bytes", "allow_degrade")

    def __init__(
        self,
        labels: list[str] | None,
        *,
        pin_limit_bytes: int | None = None,
        allow_degrade: bool = True,
    ):
        self.labels = None if labels is None else list(labels)
        self.applied = False
        self.has_unpinned = any(r != HostResidency.PINNED.value for r in self.labels) if self.labels is not None else False
        self.actual: dict[int, str] = {}
        # DEFERRED layers' filled banks, for probe_pin
        self.deferred: dict[int, list[HostBank]] = {}
        self.pin_limit_bytes = pin_limit_bytes
        self.allow_degrade = allow_degrade

    def residency_for(self, layer_id: int) -> str:
        if self.labels is None:
            return HostResidency.PINNED.value
        self.applied = True
        return self.labels[layer_id]

    def record(self, layer_id: int, achieved: str) -> None:
        """One pageable bank downgrades the whole layer (a failed lock settles PAGEABLE)."""
        if self.actual.get(layer_id) != HostResidency.PAGEABLE.value:
            self.actual[layer_id] = achieved


_requested_residency: _ResidencyPlan | None = None


@contextlib.contextmanager
def requested_residency(
    labels: list[str] | None,
    *,
    pin_limit_bytes: int | None = None,
    allow_degrade: bool = True,
):
    """Install the ambient per-layer residency plan for the enclosed bank load (``None`` = no plan, everything pins)."""
    global _requested_residency
    if labels is None and pin_limit_bytes is None and allow_degrade is True:
        yield None
        return
    plan = _ResidencyPlan(labels, pin_limit_bytes=pin_limit_bytes, allow_degrade=allow_degrade)
    prev, _requested_residency = _requested_residency, plan
    try:
        yield plan
    finally:
        _requested_residency = prev


def _settle(bank: HostBank, residency: str) -> None:
    """Route a filled bank to its residency class (PAGEABLE = leave the plain mmap)."""
    if residency == HostResidency.PINNED.value:
        bank.pin()
    elif residency == HostResidency.LOCKED.value:
        bank.lock()


def pin_banks(banks: dict[str, HostBank | list[HostBank] | dict[int, HostBank]]) -> None:
    """Settle every bank after it has been filled -- pin-after-fill by default.
    List-valued entries (indexed by layer id) and dict-valued ones (layer id -> bank) are per-layer and honor the ambient :func:`requested_residency` plan; scalar banks always pin."""
    plan = _requested_residency
    for bank in banks.values():
        if isinstance(bank, (list, dict)):
            for layer_id, layer_bank in bank.items() if isinstance(bank, dict) else enumerate(bank):
                residency = (
                    HostResidency.PINNED.value if plan is None
                    else plan.residency_for(layer_id)
                )
                if residency == HostResidency.DEFERRED.value:
                    plan.deferred.setdefault(layer_id, []).append(layer_bank)
                    continue
                _settle(layer_bank, residency)
                if plan is not None and residency == HostResidency.LOCKED.value:
                    plan.record(layer_id, layer_bank.residency.value)
        else:
            bank.pin()


def _wddm() -> bool:
    return sys.platform == "win32" or (hasattr(os, "uname") and "microsoft" in os.uname().release.lower())


def pin_capped() -> bool:
    """Whether CUDA pinning is known to be capped: WDDM (WSL and native Windows), or FREETOKEN_SIMULATE_PIN_CAP_GB."""
    return _wddm() or _sim_pin_cap() is not None


def _probe_margin() -> int:
    """FREETOKEN_PIN_PROBE_MARGIN_GB, else 3 GiB under WDDM (WSL and native Windows)."""
    return int(float(os.environ.get("FREETOKEN_PIN_PROBE_MARGIN_GB", "3" if _wddm() else "0")) * 2**30)


def probe_pin(plan: _ResidencyPlan, num_layers: int, margin_bytes: int | None = None) -> list[str]:
    """Settle the DEFERRED layers: pin middle layers first until a pin fails or host ceiling/pressure hits; returns each layer's residency.

    On WDDM / simulated pin-cap hosts, overflow layers are OS-locked when safe; on native Linux or under memory pressure, overflow layers stay PAGEABLE (never mlock'd).
    After a refusal, the last pinned layers give back at least ``margin_bytes`` (default ``_probe_margin()``)."""
    if margin_bytes is None:
        margin_bytes = _probe_margin()
    capped = pin_capped()
    ceiling = None
    if not capped:
        ceiling = plan.pin_limit_bytes if plan.pin_limit_bytes is not None else resolve_pin_ceiling_bytes()
    # per-layer decode miss rates are U-shaped, so the head and tail layers are the ones left unpinned
    order = sorted(plan.deferred, key=lambda l: (abs(l - (num_layers - 1) / 2), l))
    pinned: list[int] = []
    pinned_bytes = 0
    refused = None
    stopped_by_pressure = False
    for layer in order:
        banks = plan.deferred[layer]
        layer_bytes = sum(b.pin_bytes for b in banks if not b._pinned)
        pressure_reason = check_pin_pressure() if (not capped and _pressure_guard_enabled()) else None
        if pressure_reason is not None:
            logger.warning(f"pin probe: stopping at layer {layer} ({pressure_reason}); leaving remaining layers PAGEABLE")
            stopped_by_pressure = True
            break
        if not capped and ceiling is not None and pinned_bytes + layer_bytes > ceiling:
            logger.warning(
                f"pin probe: stopping at layer {layer} (host pin ceiling {ceiling / _GiB:.2f} GiB reached); "
                f"leaving remaining layers PAGEABLE"
            )
            break
        try:
            for bank in banks:
                bank.pin()
        except PinFailed as exc:
            for bank in banks:
                bank.unpin()
            refused = exc
            break
        pinned.append(layer)
        pinned_bytes += layer_bytes
    if refused is not None:
        freed = 0
        while pinned and freed < margin_bytes:
            layer = pinned.pop()
            for bank in plan.deferred[layer]:
                freed += bank.pin_bytes if bank._pinned else 0
                bank.unpin()
    labels = [HostResidency.PINNED.value] * num_layers
    kept = set(pinned)
    lock_overflow = capped and not stopped_by_pressure
    for layer, banks in plan.deferred.items():
        if layer in kept:
            continue
        if lock_overflow:
            for bank in banks:
                bank.lock()
            labels[layer] = (
                HostResidency.LOCKED.value if all(b.residency is HostResidency.LOCKED for b in banks) else HostResidency.PAGEABLE.value
            )
        else:
            labels[layer] = HostResidency.PAGEABLE.value
    return labels


class PinPipeline:
    """Settle (pin or lock) filled banks while other banks are still being read.

    cudaHostRegister is driver-serialized, so one background thread drains a queue and submitters never block: load time ~= max(read, settle).
    LOCKED banks mlock on the same thread (the quota bookkeeping in ``_os_lock`` is not thread-safe).
    Enforces a hard host-RAM pin ceiling and live memory-pressure checks between layers so pinning cannot trigger ``systemd-oomd``.
    A clean context-manager exit drains the queue and re-raises the first settle failure.
    """

    def __init__(
        self,
        *,
        pin_limit_bytes: int | None = None,
        allow_degrade: bool | None = None,
        pressure_guard: bool | None = None,
    ) -> None:
        plan = _requested_residency
        if allow_degrade is None:
            allow_degrade = True if plan is None else plan.allow_degrade
        self._allow_degrade = bool(allow_degrade)
        skip_pin = os.environ.get("FREETOKEN_SKIP_BANK_PIN", "").strip().lower() in ("1", "true", "yes", "on")
        if pressure_guard is None:
            pressure_guard = _pressure_guard_enabled() and not skip_pin
        self._pressure_guard = bool(pressure_guard)
        self._pressure_warn = not self._pressure_guard and not skip_pin and pressure_guard_mode() == "warn"
        self._pressure_warned = False

        if pin_limit_bytes is not None:
            limit = pin_limit_bytes
        elif plan is not None and plan.pin_limit_bytes is not None:
            limit = plan.pin_limit_bytes
        else:
            is_set, env_cap = pin_budget_override()
            if is_set:
                limit = env_cap  # None = unlimited
            elif skip_pin:
                limit = None
            else:
                ceiling = host_pin_ceiling_bytes()
                limit = None if ceiling is None else max(0, ceiling - nonreclaimable_bytes())
        self._pin_limit_bytes = limit

        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._exc: BaseException | None = None
        self._pinned_banks: list[HostBank] = []
        self._pinned_bytes = 0
        self._actual: dict[int, str] = {}
        self._degraded_layers: set[int] = set()
        self._stop_reason: str | None = None
        self._stop_lock = threading.Lock()
        self._aborted = False
        # the current device is thread-local: a fresh thread sits on device 0 and cudaHostRegister would build its context there -- carry the creator's (bound) device into the worker
        self._device = torch.cuda.current_device() if torch.cuda.is_available() else None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def aborted(self) -> bool:
        with self._stop_lock:
            return self._aborted

    @property
    def has_degraded(self) -> bool:
        with self._stop_lock:
            return bool(self._degraded_layers)

    @property
    def degraded_reason(self) -> str | None:
        with self._stop_lock:
            return self._stop_reason

    def stop_pinning(self, reason: str) -> None:
        """Stop pinning remaining layers due to external memory pressure detection."""
        with self._stop_lock:
            if self._stop_reason is None:
                self._stop_reason = reason
                if not self._allow_degrade:
                    self._aborted = True
            elif not self._allow_degrade and not self._aborted:
                self._aborted = True

    def layer_residency(self, num_layers: int) -> list[str]:
        """Return achieved per-layer residency labels after ``wait()``."""
        with self._stop_lock:
            return [self._actual.get(i, HostResidency.PINNED.value) for i in range(num_layers)]

    def _abort_and_unpin(self, layer_id: int | None, reason: str) -> None:
        for b in self._pinned_banks:
            try:
                b.unpin()
            except Exception:
                pass
        self._pinned_banks.clear()
        self._pinned_bytes = 0
        where = f" at layer {layer_id}" if layer_id is not None else ""
        msg = (
            f"Aborted pinning expert banks{where} before OOM ({reason}); "
            f"free host RAM, reduce LoRA adapters, use dense-only LoRA, "
            f"or set FREETOKEN_PIN_BUDGET_GB to override"
        )
        with self._stop_lock:
            self._stop_reason = self._stop_reason or reason
            self._aborted = True
        self._exc = PinFailed(msg)

    def _degrade_layer(self, layer_id: int | None, plan, reason: str) -> None:
        with self._stop_lock:
            first = layer_id not in self._degraded_layers and not self._degraded_layers
            if self._stop_reason is None:
                self._stop_reason = reason
            if layer_id is not None:
                self._degraded_layers.add(layer_id)
                self._actual[layer_id] = HostResidency.PAGEABLE.value
        if first:
            logger.warning(
                f"stopping expert pinning at layer {layer_id} ({reason}); "
                f"leaving layer {layer_id} and remaining layers PAGEABLE on CPU executor"
            )
        if plan is not None and layer_id is not None:
            plan.record(layer_id, HostResidency.PAGEABLE.value)

    def _check_stop_for_bytes(self, add_bytes: int) -> str | None:
        with self._stop_lock:
            if self._stop_reason is not None:
                return self._stop_reason
        if self._pin_limit_bytes is not None and self._pinned_bytes + add_bytes > self._pin_limit_bytes:
            return f"host pin ceiling ({self._pin_limit_bytes / _GiB:.2f} GiB) reached"
        if self._pressure_guard:
            return check_pin_pressure()
        if self._pressure_warn and not self._pressure_warned:
            reason = check_pin_pressure()
            if reason is not None:
                self._pressure_warned = True
                logger.warning(
                    f"host memory pressure while pinning expert banks ({reason}); pinning continues "
                    f"(FREETOKEN_PIN_PRESSURE_GUARD=1 leaves the remaining layers pageable instead)"
                )
        return None

    def _run_layer(self, layer_id: int, layer_banks: list[HostBank], residency: str, plan) -> None:
        if residency == HostResidency.DEFERRED.value:
            for bank in layer_banks:
                plan.deferred.setdefault(layer_id, []).append(bank)
            return
        if residency == HostResidency.PAGEABLE.value:
            with self._stop_lock:
                self._actual[layer_id] = HostResidency.PAGEABLE.value
            return
        if residency == HostResidency.LOCKED.value:
            for bank in layer_banks:
                _settle(bank, residency)
            achieved = (
                HostResidency.LOCKED.value
                if all(b.residency is HostResidency.LOCKED for b in layer_banks)
                else HostResidency.PAGEABLE.value
            )
            with self._stop_lock:
                self._actual[layer_id] = achieved
            if plan is not None:
                plan.record(layer_id, achieved)
            return

        # PINNED: enforce ceiling + live memory pressure atomically per layer
        layer_bytes = sum(b.pin_bytes for b in layer_banks if not b._pinned)
        reason = self._check_stop_for_bytes(layer_bytes)
        if reason is not None:
            if self._allow_degrade:
                self._degrade_layer(layer_id, plan, reason)
            else:
                self._abort_and_unpin(layer_id, reason)
            return

        pinned_this_layer: list[HostBank] = []
        try:
            for bank in layer_banks:
                if not bank._pinned:
                    bank.pin()
                    pinned_this_layer.append(bank)
        except PinFailed as exc:
            for b in pinned_this_layer:
                try:
                    b.unpin()
                except Exception:
                    pass
            if self._allow_degrade:
                self._degrade_layer(layer_id, plan, str(exc))
            else:
                self._abort_and_unpin(layer_id, str(exc))
            return

        self._pinned_banks.extend(pinned_this_layer)
        self._pinned_bytes += sum(b.pin_bytes for b in pinned_this_layer)
        with self._stop_lock:
            self._actual[layer_id] = HostResidency.PINNED.value

    def _run(self) -> None:
        if self._device is not None:
            torch.cuda.set_device(self._device)
        while True:
            item = self._q.get()
            if item is None:
                return
            if self._exc is not None:
                continue  # drain without settling after a failure
            tag = item[0]
            try:
                if tag == "layer":
                    _, layer_id, layer_banks, residency, plan = item
                    self._run_layer(layer_id, layer_banks, residency, plan)
                else:
                    _, bank, residency, plan, layer_id = item
                    if residency == HostResidency.DEFERRED.value:
                        plan.deferred.setdefault(layer_id, []).append(bank)
                        continue
                    if residency == HostResidency.PINNED.value:
                        add_bytes = 0 if bank._pinned else bank.pin_bytes
                        reason = self._check_stop_for_bytes(add_bytes)
                        if reason is not None:
                            if self._allow_degrade:
                                self._degrade_layer(layer_id, plan, reason)
                            else:
                                self._abort_and_unpin(layer_id, reason)
                            continue
                        was_pinned = bank._pinned
                        try:
                            _settle(bank, residency)
                        except PinFailed as exc:
                            if self._allow_degrade:
                                self._degrade_layer(layer_id, plan, str(exc))
                            else:
                                self._abort_and_unpin(layer_id, str(exc))
                            continue
                        if not was_pinned and bank._pinned:
                            self._pinned_banks.append(bank)
                            self._pinned_bytes += bank.pin_bytes
                        if layer_id is not None:
                            with self._stop_lock:
                                self._actual[layer_id] = HostResidency.PINNED.value
                    else:
                        _settle(bank, residency)
                        if plan is not None and residency == HostResidency.LOCKED.value:
                            plan.record(layer_id, bank.residency.value)
            except BaseException as exc:  # surfaced by wait()/__exit__
                self._exc = exc

    def submit(self, bank: HostBank, residency: str = HostResidency.PINNED.value,
               plan=None, layer_id: int | None = None) -> None:
        self._q.put(("bank", bank, residency, plan, layer_id))

    def __call__(self, layer_id: int, banks: dict[str, HostBank]) -> None:
        """Layer-completion sink: atomically queue every bank of the completed layer at its ambient :func:`requested_residency` label."""
        plan = _requested_residency
        residency = (
            HostResidency.PINNED.value if (plan is None or plan.labels is None) else plan.residency_for(layer_id)
        )
        self._q.put(("layer", layer_id, list(banks.values()), residency, plan))

    def _join(self) -> None:
        self._q.put(None)
        self._thread.join()

    def wait(self) -> None:
        self._join()
        if self._aborted and self._exc is None:
            self._abort_and_unpin(None, self._stop_reason or "memory pressure")
        if self._exc is not None:
            raise self._exc

    def __enter__(self) -> "PinPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self._join()  # no thread leak; the in-flight exception wins
            return
        self.wait()


class LayerCompletionTracker:
    """Fire a sink once per layer, when all of that layer's writes have landed.

    ``note(layer_id)`` is called after each write; at ``expected_per_layer``
    notes the layer's banks are handed to ``on_layer(layer_id, {name: bank})``
    exactly once. Thread-safe (shard-driven loaders write layers from many
    threads in arbitrary order).
    """

    def __init__(
        self,
        expected_per_layer: int,
        banks: dict[str, list],
        on_layer,
    ) -> None:
        assert expected_per_layer > 0
        self._expected = expected_per_layer
        self._banks = banks
        self._on_layer = on_layer
        self._counts: dict[int, int] = {}
        self._lock = threading.Lock()

    def note(self, layer_id: int) -> None:
        with self._lock:
            n = self._counts.get(layer_id, 0) + 1
            self._counts[layer_id] = n
            fire = n == self._expected
        if fire:
            self._on_layer(layer_id, {name: per[layer_id] for name, per in self._banks.items()})


def read_file_into(buf: memoryview | mmap.mmap, path: str, *, workers: int = 8,
                   chunk: int = _DEFAULT_CHUNK, drop_cache: bool = True) -> int:
    """Chunked multi-threaded O_DIRECT read of the whole file ``path`` into ``buf``
    (page-aligned). Returns the file size. The buffer must be >= the rounded-up file size."""
    size = os.path.getsize(path)
    if drop_cache:
        try:
            fd0 = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd0, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd0)
        except OSError:
            pass
    mv = buf if isinstance(buf, memoryview) else memoryview(buf)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    offs = list(range(0, size, chunk))

    def rd(o):
        want = min(chunk, len(mv) - o)
        want = min(want, ((size - o + _BLK - 1) // _BLK) * _BLK)
        os.preadv(fd, [mv[o:o + want]], o)

    try:
        if len(offs) <= 1:
            for o in offs:
                rd(o)
        else:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(rd, offs))
    finally:
        os.close(fd)
    return size


def _preadv_all(fd: int, dst: memoryview, offset: int, need: int) -> None:
    """preadv into ``dst`` until ``need`` bytes have landed; O_DIRECT may return a short count."""
    done = 0
    while done < need:
        if done % _BLK:  # a continuation read has to stay block-aligned on both sides
            raise OSError(f"unaligned short O_DIRECT read: {done} of {need} bytes at {offset}")
        got = os.preadv(fd, [dst[done:]], offset + done)
        if got <= 0:
            raise OSError(f"short O_DIRECT read: {done} of {need} bytes at {offset}")
        done += got


def _pread_all(fd: int, dst: memoryview, offset: int, need: int) -> None:
    """pread into ``dst`` until ``need`` bytes have landed (buffered fallback when O_DIRECT is unavailable)."""
    done = 0
    while done < need:
        chunk_bytes = os.pread(fd, need - done, offset + done)
        if not chunk_bytes:
            raise OSError(f"short pread: {done} of {need} bytes at {offset}")
        dst[done:done + len(chunk_bytes)] = chunk_bytes
        done += len(chunk_bytes)


def read_range_into(buf: memoryview | mmap.mmap, path: str, *, file_offset: int, nbytes: int,
                    dest_offset: int = 0, workers: int = 8, chunk: int = _DEFAULT_CHUNK,
                    drop_cache: bool = True) -> int:
    """Chunked multi-threaded O_DIRECT read of ``path[file_offset : file_offset + nbytes]`` into ``buf`` at ``dest_offset``. Returns ``nbytes``.

    Byte-range counterpart of :func:`read_file_into`, for one tensor inside a shard. O_DIRECT needs the file offset AND the destination address block-aligned at the same time, which only holds when the two share their offset mod 4096 -- a safetensors data offset practically never lines up with the tensor's slot in the bank. Chunks that do line up DMA straight into ``buf``; the rest DMA into a page-aligned bounce (source window rounded out to whole blocks) and are copied into place, which also covers the unaligned head and tail. Falls back to chunked ``pread`` + immediate ``POSIX_FADV_DONTNEED`` when ``O_DIRECT`` is unsupported by the filesystem.
    """
    if nbytes == 0:
        return 0
    mv = (buf if isinstance(buf, memoryview) else memoryview(buf)).cast("B")
    if dest_offset + nbytes > len(mv):
        raise ValueError(f"destination holds {len(mv)} bytes, need {dest_offset + nbytes}")
    base = ctypes.addressof(ctypes.c_char.from_buffer(mv))
    if drop_cache:
        try:
            fd0 = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd0, file_offset, nbytes, os.POSIX_FADV_DONTNEED)
            os.close(fd0)
        except OSError:
            pass
    use_direct = hasattr(os, "O_DIRECT") and hasattr(os, "preadv")
    fd = None
    if use_direct:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        except OSError:
            use_direct = False
    if fd is None:
        fd = os.open(path, os.O_RDONLY)
    scratch = threading.local()

    def rd_direct(i: int) -> None:
        n = min(chunk, nbytes - i)
        src, dst = file_offset + i, dest_offset + i
        if src % _BLK == 0 and (base + dst) % _BLK == 0 and n % _BLK == 0:
            _preadv_all(fd, mv[dst:dst + n], src, n)
            return
        head = src % _BLK
        span = ((head + n + _BLK - 1) // _BLK) * _BLK
        bounce = getattr(scratch, "buf", None)
        if bounce is None or len(bounce) < span:
            bounce = scratch.buf = mmap.mmap(-1, span)  # anonymous mmaps are page-aligned
        bmv = memoryview(bounce)
        _preadv_all(fd, bmv[:span], src - head, head + n)
        mv[dst:dst + n] = bmv[head:head + n]

    def rd_buffered(i: int) -> None:
        n = min(chunk, nbytes - i)
        src, dst = file_offset + i, dest_offset + i
        _pread_all(fd, mv[dst:dst + n], src, n)
        try:
            os.posix_fadvise(fd, src, n, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass

    rd = rd_direct if use_direct else rd_buffered
    try:
        offs = list(range(0, nbytes, chunk))
        if len(offs) <= 1 or workers <= 1:
            for o in offs:
                rd(o)
        else:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(rd, offs))
    finally:
        os.close(fd)
    return nbytes


__all__ = [
    "HostBank",
    "HostResidency",
    "LayerCompletionTracker",
    "PinFailed",
    "PinPipeline",
    "alloc_banks",
    "born_pinned_default",
    "check_pin_pressure",
    "host_pin_ceiling_bytes",
    "pin_budget_override",
    "pin_reserve_bytes",
    "pressure_guard_mode",
    "resolve_pin_ceiling_bytes",
    "nonreclaimable_bytes",
    "pin_banks",
    "read_file_into",
    "read_mem_available_bytes",
    "read_mem_total_bytes",
    "read_memory_psi_full_avg10",
    "read_range_into",
    "requested_residency",
]
