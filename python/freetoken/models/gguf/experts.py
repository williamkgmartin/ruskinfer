# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
"""Routed-expert banks straight from a GGUF's ``blk.N.ffn_{gate,up,down}_exps`` tensors, in their packed ggml rows: pinned host banks for the offload cache, or device banks for resident experts.

Each layer keeps its own ggml types, so each layer gets its own bank shapes: ``gate_up`` [E, 2I, row_bytes] (expert e's gate rows, then its up rows) and ``down`` [E, H, row_bytes]; a layer whose gate_up and down are both float (BF16 / F16 / F32) loads and runs bf16 ([E, 2I, H] and [E, H, I], the fused MoE's dtype), while a mixed float/quant layer keeps the float half in the file's own dtype, as main does.
A GGUF that stores ``ffn_gate_up_exps`` (gemma4) already holds the gate_up rows in that order.
When NVFP4 experts carry per-expert ``.scale`` tensors, every layer also gets ``global`` [E, 4] fp32: the (gate, up, down, 1) weight_scale_2, 1 where a tensor has none.
gpt-oss files carry per-expert gate / up / down biases; every layer then also gets ``gate_up_bias`` [E, 2I] and ``down_bias`` [E, H] bf16 rows, so the bias follows the expert through the slot cache like its weights do."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import mmap
import os
import threading

import torch

from freetoken.layers.quantization import QuantKind
from freetoken.layers.quantization.ggml_types import float_dtype, has_expert_scales, mmq_tail_bytes, pad_rows, type_name
from freetoken.utils import init_logger

from .reader import GgufTensorInfo, gguf_tensor_index
from .tensors import _from_readonly_numpy, float_tensor, weight_scale

logger = init_logger(__name__)


def _expert_rows(info: GgufTensorInfo) -> torch.Tensor:
    """[E, rows, row_bytes] packed ggml rows, or an [E, rows, K] view in the file's float dtype; the
    bank allocation that copies decides bf16 (a whole-layer float layer) or the file's dtype (a mixed one)."""
    k, rows, experts = info.ne
    raw = _from_readonly_numpy(info.data()).view(experts, rows, info.nbytes // (experts * rows))
    dtype = float_dtype(info.ggml_type)
    return raw if dtype is None else raw.view(dtype)


def _expert_tensor_spec(info: GgufTensorInfo) -> tuple[tuple[int, int, int], torch.dtype]:
    """``((E, rows, last_dim), file_dtype)`` computed purely from GGUF metadata without touching ``info.data()``."""
    k, rows, experts = info.ne
    dtype = float_dtype(info.ggml_type)
    if dtype is None:
        return (experts, rows, info.nbytes // (experts * rows)), torch.uint8
    return (experts, rows, k), dtype


_READ_CHUNK_BYTES = 8 << 20
_BLK = 4096


def _get_scratch_mmap(
    scratch_pool: threading.local,
    scratch_list: list[mmap.mmap],
    scratch_lock: threading.Lock,
    min_bytes: int,
) -> mmap.mmap:
    """Reusable page-aligned anonymous mmap buffer (closed in load_gguf_expert_banks finally)."""
    aligned = ((min_bytes + _BLK - 1) // _BLK) * _BLK
    buf = getattr(scratch_pool, "buf", None)
    if buf is not None and len(buf) >= aligned:
        return buf
    buf = mmap.mmap(-1, aligned)
    scratch_pool.buf = buf
    with scratch_lock:
        scratch_list.append(buf)
    return buf


def _read_part_into_bank(
    info: GgufTensorInfo,
    dst_bank: torch.Tensor,
    *,
    col_offset: int,
    file_shape: tuple[int, int, int],
    file_dtype: torch.dtype,
    read_range_into,
    scratch_pool: threading.local,
    scratch_list: list[mmap.mmap],
    scratch_lock: threading.Lock,
    copy_pool: ThreadPoolExecutor | None,
    expert_range: tuple[int, int] | None = None,
    first_row: int = 0,
) -> None:
    """Stream one GGUF expert tensor into ``dst_bank[:, col_offset : col_offset + rows]`` via chunked O_DIRECT reads.

    ``first_row``: the expert in ``dst_bank``'s row 0. Never touches ``info.data()`` (the GGUF mmap), avoiding double-buffering in the page cache during weight load.
    """
    experts, rows_p, last_dim = file_shape
    elsize = torch.empty((), dtype=file_dtype).element_size()
    exp_bytes = rows_p * last_dim * elsize
    assert exp_bytes * experts == info.nbytes, (info.name, exp_bytes * experts, info.nbytes)
    if experts == 0 or exp_bytes == 0:
        return
    chunk_experts = max(1, _READ_CHUNK_BYTES // exp_bytes)
    first, last = expert_range or (0, experts)
    ranges = [(e0, min(e0 + chunk_experts, last)) for e0 in range(first, last, chunk_experts)]

    def _read_chunk(e0: int, e1: int) -> None:
        count = e1 - e0
        nbytes = count * exp_bytes
        file_off = info.offset + e0 * exp_bytes
        scratch = _get_scratch_mmap(scratch_pool, scratch_list, scratch_lock, nbytes)
        read_range_into(scratch, info.path, file_offset=file_off, nbytes=nbytes, workers=1, drop_cache=True)
        view = torch.frombuffer(scratch, dtype=file_dtype, count=nbytes // elsize).view(count, rows_p, last_dim)
        with torch.inference_mode():
            dst_bank[e0 - first_row : e1 - first_row, col_offset : col_offset + rows_p].copy_(view)

    if copy_pool is not None and len(ranges) > 1:
        futures = [copy_pool.submit(_read_chunk, e0, e1) for e0, e1 in ranges]
        for fut in futures:
            fut.result()
    else:
        for e0, e1 in ranges:
            _read_chunk(e0, e1)


def _row_span(nbytes: int, experts: int, expert_range: tuple[int, int] | None) -> tuple[int, int]:
    """(offset, size) in bytes of the owned experts within one expert tensor."""
    lo, hi = expert_range or (0, experts)
    row = nbytes // experts
    return lo * row, (hi - lo) * row


def _drop_page_cache(info: GgufTensorInfo) -> None:
    try:
        fd = os.open(info.path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, info.offset, info.nbytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _device_bank(shape: tuple[int, ...], ggml_type: int, k: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """An [E, rows, row] device bank; a zero row follows the last one when ggml's MMQ tiles read past it."""
    experts, rows, row = shape
    flat = torch.empty(experts * rows + pad_rows(ggml_type, k), row, dtype=dtype, device=device)
    flat[experts * rows :].zero_()
    return flat[: experts * rows].view(shape)


def resident_expert_bank(info: GgufTensorInfo, device: torch.device) -> torch.Tensor:
    """One stacked ``[E, rows, K]`` expert tensor as a resident device bank, in its packed ggml rows."""
    rows = _expert_rows(info)
    bank = _device_bank(tuple(rows.shape), info.ggml_type, info.ne[0], rows.dtype, device)
    bank.copy_(rows)
    return bank


def _expert_scales(gate_up: list[GgufTensorInfo], down: GgufTensorInfo, experts: int) -> torch.Tensor:
    """[E, 4] fp32 (gate, up, down, 1) weight_scale_2 of one layer's experts."""
    gate, up = gate_up if len(gate_up) == 2 else (gate_up[0], gate_up[0])
    out = torch.ones(experts, 4, dtype=torch.float32)
    for col, info in enumerate((gate, up, down)):
        s = weight_scale(info)
        if s is None:
            continue
        if s.numel() != experts:
            raise NotImplementedError(f"{info.name}: {s.numel()} scales for {experts} experts")
        out[:, col] = s
    return out


def _cpu_moe_supports_split_gate_up() -> bool:
    """Whether the compiled ``_cpu_moe`` extension serves zero-copy split ``(gate, up)`` banks."""
    try:
        from freetoken.kernel import _cpu_moe

        return bool(getattr(_cpu_moe, "supports_split_gate_up", lambda: False)())
    except ImportError:
        return False


def _is_mappable_layer(gu_type: int, down_type: int) -> bool:
    """Whether a layer's on-disk dtype layout matches the runtime bank dtype without conversion."""
    gu_dt = float_dtype(gu_type)
    dn_dt = float_dtype(down_type)
    if gu_dt is None and dn_dt is None:
        return True
    return gu_dt is torch.bfloat16 and dn_dt is torch.bfloat16


def _mapped_layer(index, blk: str, down: GgufTensorInfo, *, split_ok: bool):
    """Zero-copy mmap views for one MoE layer, or ``None`` when the layer must be copied.

    Returns either:
    - ``("merged", gate_up_info, (gate_up_t, gate_up_info), (down_t, down))`` for fused ``ffn_gate_up_exps``
    - ``("split", (gate_info, up_info), (gate_t, gate_info), (up_t, up_info), (down_t, down))`` for unfused
      ``ffn_gate_exps`` + ``ffn_up_exps`` when ``split_ok`` is True
    """
    gu_name = f"{blk}.ffn_gate_up_exps.weight"
    gate_up = index.get(gu_name)
    if gate_up is not None:
        if not _is_mappable_layer(gate_up.ggml_type, down.ggml_type):
            return None
        return ("merged", gate_up, (_expert_rows(gate_up), gate_up), (_expert_rows(down), down))
    if not split_ok:
        return None
    gate = index.get(f"{blk}.ffn_gate_exps.weight")
    up = index.get(f"{blk}.ffn_up_exps.weight")
    if gate is None or up is None:
        return None
    if gate.ggml_type != up.ggml_type:
        raise NotImplementedError(f"{blk}: gate and up experts have different ggml types")
    if not _is_mappable_layer(gate.ggml_type, down.ggml_type):
        return None
    return ("split", (gate, up), (_expert_rows(gate), gate), (_expert_rows(up), up), (_expert_rows(down), down))


_MAPPED_FDS: dict[str, int] = {}  # one read-only fd per shard, open for the process's life: the LRU drops pages through it


def register_mapped_bank(bank: torch.Tensor, info: GgufTensorInfo) -> None:
    """Hand a file-mapped bank (tensor ``info`` of its shard) to the CPU executor's expert-granular residency LRU
    (cpu_moe/mapped_lru.h), which reads and drops each expert's rows whole. FREETOKEN_MOE_PREFETCH=0 leaves residency to
    the kernel's page cache."""
    if os.environ.get("FREETOKEN_MOE_PREFETCH", "1") == "0":
        return
    from freetoken.kernel import _cpu_moe

    fd = _MAPPED_FDS.get(info.path)
    if fd is None:
        fd = _MAPPED_FDS[info.path] = os.open(info.path, os.O_RDONLY)
    _cpu_moe.mapped_register(bank.data_ptr(), bank.numel() * bank.element_size(), fd, info.offset)


def _check_mapped_fits(index, num_layers: int, first_layer: int, *, split_ok: bool) -> None:
    """Refuse a mapped load whose non-mappable layers (copied into host RAM) cannot fit what the host has free, before reading any."""
    copied = 0
    for l in range(num_layers):
        blk = f"blk.{first_layer + l}"
        down = index[f"{blk}.ffn_down_exps.weight"]
        gu = index.get(f"{blk}.ffn_gate_up_exps.weight")
        if gu is not None:
            if not _is_mappable_layer(gu.ggml_type, down.ggml_type):
                copied += gu.nbytes + down.nbytes
            continue
        gate = index[f"{blk}.ffn_gate_exps.weight"]
        up = index[f"{blk}.ffn_up_exps.weight"]
        if not (split_ok and gate.ggml_type == up.ggml_type and _is_mappable_layer(gate.ggml_type, down.ggml_type)):
            copied += gate.nbytes + up.nbytes + down.nbytes
    if copied == 0:
        return
    try:
        with open("/proc/meminfo") as f:
            avail = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        return
    if copied > avail - 4 * 2**30:
        hint = (
            "fuse them in the file first: python -m freetoken.models.gguf.fuse_experts <every shard>"
            if not split_ok
            else "rebuild _cpu_moe or serve a quantized/BF16 GGUF"
        )
        raise RuntimeError(
            f"--moe-mapped-experts: {copied / 2**30:.1f} GiB of experts cannot be zero-copy mapped and must be copied "
            f"into host RAM ({avail / 2**30:.1f} GiB available); {hint}"
        )


def load_gguf_expert_banks(
    model_path: str, num_layers: int, *, first_layer: int = 0, dummy: bool = False, device: torch.device | None = None, mapped: bool = False,
    expert_range: tuple[int, int] | None = None,
):
    """``ExpertBanks`` with one bank per (layer, role): pinned host banks for the offload cache, filled from the file via O_DIRECT (no mmap double-buffer) and pinned while later layers load, or resident banks on ``device``.

    ``mapped`` (--moe-mapped-experts): a layer whose file layout is the bank layout keeps zero-copy views of the file
    mmap, which the page cache backs (no host RAM is committed for it); any other layer is copied into a bank under the
    ambient residency plan. Every layer is then labeled PAGEABLE, so the cache serves them through the CPU executor.

    ``expert_range``: fill and page-lock only these experts' rows of the host banks; the other rows are never backed. A
    device bank holds just these rows."""
    from freetoken.moe.expert_banks import ExpertBanks
    from freetoken.moe.host_banks import HostBank, HostResidency, PinPipeline, check_pin_pressure, read_range_into

    index = gguf_tensor_index(model_path)
    scaled = has_expert_scales({name: info.ggml_type for name, info in index.items()})
    # gpt-oss: a bias tensor per expert and role; other families ship none
    biased = f"blk.{first_layer}.ffn_gate_exps.bias" in index
    roles = ("gate_up", "down", "global") if scaled else ("gate_up", "down")
    roles += ("gate_up_bias", "down_bias") if biased else ()
    sources: dict[str, list[torch.Tensor]] = {role: [] for role in roles}
    split_sources: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    tails: dict[str, list[int]] = {role: [] for role in roles}
    tags = []
    if mapped and (device is not None or dummy or biased):
        raise NotImplementedError("--moe-mapped-experts serves host banks of real, unbiased GGUF experts")
    mapped_bytes = n_mapped = n_mapped_split = 0
    split_ok = _cpu_moe_supports_split_gate_up() if mapped else False
    if mapped:
        _check_mapped_fits(index, num_layers, first_layer, split_ok=split_ok)
    workers = min(8, os.cpu_count() or 4) if (device is None and not dummy) else 1
    scratch_pool = threading.local()
    scratch_list: list[mmap.mmap] = []
    scratch_lock = threading.Lock()
    try:
        with (PinPipeline() if device is None else contextlib.nullcontext()) as pins, (
            ThreadPoolExecutor(max_workers=workers) if workers > 1 else contextlib.nullcontext()
        ) as copy_pool:
            for layer in range(num_layers):
                if device is None and not mapped and not dummy:
                    if pins.aborted:
                        break
                    pressure = check_pin_pressure() if pins._pressure_guard else None
                    if pressure is not None:
                        pins.stop_pinning(pressure)
                        if pins.aborted:
                            break
                blk = f"blk.{first_layer + layer}"
                down = index[f"{blk}.ffn_down_exps.weight"]
                mv = _mapped_layer(index, blk, down, split_ok=split_ok) if mapped else None
                if mv is not None:
                    kind = mv[0]
                    if kind == "merged":
                        _, gate_info, (gu_bank, gu_info), (dn_bank, dn_info) = mv
                        tags.append(("ggml", type_name(gate_info.ggml_type), type_name(down.ggml_type)))
                        tails["gate_up"].append(mmq_tail_bytes(gate_info.ggml_type, gate_info.ne[0]))
                        tails["down"].append(mmq_tail_bytes(down.ggml_type, down.ne[0]))
                        sources["gate_up"].append(gu_bank)
                        sources["down"].append(dn_bank)
                        mapped_bytes += gu_bank.numel() * gu_bank.element_size() + dn_bank.numel() * dn_bank.element_size()
                        register_mapped_bank(gu_bank, gu_info)
                        register_mapped_bank(dn_bank, dn_info)
                        if scaled:
                            experts = gu_bank.shape[0]
                            tails["global"].append(0)
                            g_host = HostBank((experts, 4), torch.float32)
                            g_host.tensor.copy_(_expert_scales([gate_info], down, experts))
                            sources["global"].append(g_host.tensor)
                    else:
                        _, (gate_info, up_info), (g_bank, g_info), (u_bank, u_info), (dn_bank, dn_info) = mv
                        tags.append(("ggml", type_name(gate_info.ggml_type), type_name(down.ggml_type)))
                        tails["gate_up"].append(mmq_tail_bytes(gate_info.ggml_type, gate_info.ne[0]))
                        tails["down"].append(mmq_tail_bytes(down.ggml_type, down.ne[0]))
                        experts = g_bank.shape[0]
                        meta_gu = torch.empty(
                            (experts, g_bank.shape[1] + u_bank.shape[1], g_bank.shape[2]),
                            dtype=g_bank.dtype,
                            device="meta",
                        )
                        sources["gate_up"].append(meta_gu)
                        sources["down"].append(dn_bank)
                        split_sources.setdefault("gate_up", {})[layer] = (g_bank, u_bank)
                        mapped_bytes += (
                            g_bank.numel() * g_bank.element_size()
                            + u_bank.numel() * u_bank.element_size()
                            + dn_bank.numel() * dn_bank.element_size()
                        )
                        register_mapped_bank(g_bank, g_info)
                        register_mapped_bank(u_bank, u_info)
                        register_mapped_bank(dn_bank, dn_info)
                        if scaled:
                            tails["global"].append(0)
                            g_host = HostBank((experts, 4), torch.float32)
                            g_host.tensor.copy_(_expert_scales([gate_info, up_info], down, experts))
                            sources["global"].append(g_host.tensor)
                        n_mapped_split += 1
                    n_mapped += 1
                    continue
                if f"{blk}.ffn_gate_up_exps.weight" in index:
                    gate = index[f"{blk}.ffn_gate_up_exps.weight"]
                    parts = [gate]
                else:
                    gate, up = index[f"{blk}.ffn_gate_exps.weight"], index[f"{blk}.ffn_up_exps.weight"]
                    if gate.ggml_type != up.ggml_type:
                        raise NotImplementedError(f"{blk}: gate and up experts have different ggml types")
                    parts = [gate, up]
                tags.append(("ggml", type_name(gate.ggml_type), type_name(down.ggml_type)))
                tails["gate_up"].append(mmq_tail_bytes(gate.ggml_type, gate.ne[0]))
                tails["down"].append(mmq_tail_bytes(down.ggml_type, down.ne[0]))
                if scaled:
                    tails["global"].append(0)
                if biased:
                    tails["gate_up_bias"].append(0)
                    tails["down_bias"].append(0)
                # a whole-layer float layer runs the bf16 fused MoE; a mixed float/quant layer keeps the float half's own dtype
                pure_float = float_dtype(gate.ggml_type) is not None and float_dtype(down.ggml_type) is not None
                part_specs = [_expert_tensor_spec(info) for info in parts]
                down_shape, file_down_dtype = _expert_tensor_spec(down)
                experts = part_specs[0][0][0]
                gate_up_shape = (experts, sum(s[0][1] for s in part_specs), part_specs[0][0][2])
                gu_dtype, down_dtype = (torch.bfloat16, torch.bfloat16) if pure_float else (part_specs[0][1], file_down_dtype)
                lo, hi = expert_range or (0, experts)
                if device is None:
                    host = {"gate_up": HostBank(gate_up_shape, gu_dtype), "down": HostBank(down_shape, down_dtype)}
                    if scaled:
                        host["global"] = HostBank((experts, 4), torch.float32)
                    if expert_range is not None:
                        for role in ("gate_up", "down"):
                            host[role].use_rows(*expert_range)
                    banks = {role: bank.tensor for role, bank in host.items()}
                else:
                    held = hi - lo
                    banks = {
                        "gate_up": _device_bank((held, *gate_up_shape[1:]), gate.ggml_type, gate.ne[0], gu_dtype, device),
                        "down": _device_bank((held, *down_shape[1:]), down.ggml_type, down.ne[0], down_dtype, device),
                    }
                    if scaled:
                        banks["global"] = torch.empty(held, 4, dtype=torch.float32, device=device)
                if scaled:
                    scales = _expert_scales(parts, down, experts)
                    banks["global"].copy_(scales if device is None else scales[lo:hi])
                if biased:
                    missing = [f"{blk}.ffn_{p}_exps.bias" for p in ("gate", "up", "down") if f"{blk}.ffn_{p}_exps.bias" not in index]
                    if missing:
                        raise NotImplementedError(f"{model_path}: {', '.join(missing)}: the per-expert biases ship on every layer of a gpt-oss file")
                    # gpt-oss per-expert biases: gate|up as one [E, 2I] row block, down as [E, H]
                    gate_b, up_b, down_b = (
                        float_tensor(index[f"{blk}.ffn_{p}_exps.bias"]).to(torch.bfloat16) for p in ("gate", "up", "down")
                    )
                    gate_up_bias, down_bias = torch.cat([gate_b, up_b], dim=1), down_b
                    for role, rows_bias in (("gate_up_bias", gate_up_bias), ("down_bias", down_bias)):
                        if rows_bias.shape[0] != experts:
                            raise NotImplementedError(f"{blk}.{role}: {tuple(rows_bias.shape)} for {experts} experts")
                        if device is None:
                            host[role] = HostBank(tuple(rows_bias.shape), torch.bfloat16)
                            banks[role] = host[role].tensor
                        else:
                            rows_bias = rows_bias[lo:hi]
                            banks[role] = torch.empty_like(rows_bias, device=device)
                        banks[role].copy_(rows_bias)
                if dummy:
                    own = slice(lo, hi) if device is None else slice(None)
                    banks["gate_up"][own].zero_()
                    banks["down"][own].zero_()
                    if biased:
                        banks["gate_up_bias"].zero_()
                        banks["down_bias"].zero_()
                elif device is None:
                    # Direct O_DIRECT reads (with pread+DONTNEED fallback) bypass reader.data() mmap completely.
                    if len(parts) == 1 and gu_dtype == part_specs[0][1]:
                        skip, size = _row_span(parts[0].nbytes, experts, expert_range)
                        read_range_into(
                            host["gate_up"].memoryview(), parts[0].path,
                            file_offset=parts[0].offset + skip, nbytes=size, dest_offset=skip,
                            workers=workers, drop_cache=True,
                        )
                    else:
                        col = 0
                        for info, (p_shape, p_dtype) in zip(parts, part_specs):
                            _read_part_into_bank(
                                info, banks["gate_up"], col_offset=col,
                                file_shape=p_shape, file_dtype=p_dtype,
                                read_range_into=read_range_into,
                                scratch_pool=scratch_pool, scratch_list=scratch_list, scratch_lock=scratch_lock,
                                copy_pool=copy_pool, expert_range=expert_range,
                            )
                            col += p_shape[1]
                    if down_dtype == file_down_dtype:
                        skip, size = _row_span(down.nbytes, experts, expert_range)
                        read_range_into(
                            host["down"].memoryview(), down.path,
                            file_offset=down.offset + skip, nbytes=size, dest_offset=skip,
                            workers=workers, drop_cache=True,
                        )
                    else:
                        _read_part_into_bank(
                            down, banks["down"], col_offset=0,
                            file_shape=down_shape, file_dtype=file_down_dtype,
                            read_range_into=read_range_into,
                            scratch_pool=scratch_pool, scratch_list=scratch_list, scratch_lock=scratch_lock,
                            copy_pool=copy_pool, expert_range=expert_range,
                        )
                else:
                    col = 0
                    for info, (p_shape, p_dtype) in zip(parts, part_specs):
                        _read_part_into_bank(
                            info, banks["gate_up"], col_offset=col,
                            file_shape=p_shape, file_dtype=p_dtype,
                            read_range_into=read_range_into,
                            scratch_pool=scratch_pool, scratch_list=scratch_list, scratch_lock=scratch_lock,
                            copy_pool=copy_pool, expert_range=expert_range, first_row=lo,
                        )
                        col += p_shape[1]
                    _read_part_into_bank(
                        down, banks["down"], col_offset=0,
                        file_shape=down_shape, file_dtype=file_down_dtype,
                        read_range_into=read_range_into,
                        scratch_pool=scratch_pool, scratch_list=scratch_list, scratch_lock=scratch_lock,
                        copy_pool=copy_pool, expert_range=expert_range, first_row=lo,
                    )
                if device is None:
                    pins(layer, host)
                for role, bank in banks.items():
                    sources[role].append(bank)
    finally:
        for buf in scratch_list:
            try:
                buf.close()
            except Exception:
                pass
    total = 0
    for role, ts in sources.items():
        sp_role = split_sources.get(role, {})
        for l_idx, t in enumerate(ts):
            if l_idx in sp_role:
                g_t, u_t = sp_role[l_idx]
                total += g_t.numel() * g_t.element_size() + u_t.numel() * u_t.element_size()
            else:
                total += t.numel() * t.element_size()
    if mapped:
        split_note = f" ({n_mapped_split} unfused split gate/up)" if n_mapped_split else ""
        logger.info_rank0(
            f"GGUF expert banks: {num_layers} layers, {total / 2**30:.1f} GiB; {mapped_bytes / 2**30:.1f} GiB in {n_mapped} layers "
            f"mapped from the file{split_note} (page cache), {(total - mapped_bytes) / 2**30:.1f} GiB copied to host RAM"
        )
    else:
        logger.info_rank0(f"GGUF expert banks: {num_layers} layers, {total / 2**30:.1f} GiB {'on ' + str(device) if device is not None else 'in host RAM'}")
    layer_residency = (
        [HostResidency.PAGEABLE.value] * num_layers
        if mapped
        else (pins.layer_residency(num_layers) if device is None and pins.has_degraded else None)
    )
    # the _bias formats are the gguf layouts plus the per-expert bias bank rows (_BANK_SCHEMAS)
    return ExpertBanks(
        ("gguf_scaled" if scaled else "gguf") + ("_bias" if biased else ""), sources, kind=QuantKind.GGUF, kernel="ggml", layout=None,
        layer_tags=tags, row_tail_bytes=tails, layer_residency=layer_residency, split_sources=split_sources or None,
    )



__all__ = ["load_gguf_expert_banks", "resident_expert_bank"]
