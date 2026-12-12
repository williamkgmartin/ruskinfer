# Modified by William Martin-Gleason (2026) for ruskin-infer (Apache-2.0).
"""Routed-expert banks straight from a GGUF's ``blk.N.ffn_{gate,up,down}_exps`` tensors, in their packed ggml rows: pinned host banks for the offload cache, or device banks for resident experts.

Each layer keeps its own ggml types, so each layer gets its own bank shapes: ``gate_up`` [E, 2I, row_bytes] (expert e's gate rows, then its up rows) and ``down`` [E, H, row_bytes]; a layer whose gate_up and down are both float (BF16 / F16 / F32) loads and runs bf16 ([E, 2I, H] and [E, H, I], the fused MoE's dtype), while a mixed float/quant layer keeps the float half in the file's own dtype, as main does.
A GGUF that stores ``ffn_gate_up_exps`` (gemma4) already holds the gate_up rows in that order.
When NVFP4 experts carry per-expert ``.scale`` tensors, every layer also gets ``global`` [E, 4] fp32: the (gate, up, down, 1) weight_scale_2, 1 where a tensor has none.
gpt-oss files carry per-expert gate / up / down biases; every layer then also gets ``gate_up_bias`` [E, 2I] and ``down_bias`` [E, H] bf16 rows, so the bias follows the expert through the slot cache like its weights do."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import os

import torch

from freetoken.layers.quantization import QuantKind
from freetoken.layers.quantization.ggml_types import float_dtype, has_expert_scales, mmq_tail_bytes, pad_rows, type_name
from freetoken.utils import init_logger

from .reader import GgufTensorInfo, gguf_tensor_index
from .tensors import float_tensor, weight_scale

logger = init_logger(__name__)


def _expert_rows(info: GgufTensorInfo) -> torch.Tensor:
    """[E, rows, row_bytes] packed ggml rows, or an [E, rows, K] view in the file's float dtype; the
    bank allocation that copies decides bf16 (a whole-layer float layer) or the file's dtype (a mixed one)."""
    k, rows, experts = info.ne
    raw = torch.from_numpy(info.data()).view(experts, rows, info.nbytes // (experts * rows))
    dtype = float_dtype(info.ggml_type)
    return raw if dtype is None else raw.view(dtype)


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


def _mapped_layer(index, blk: str, gate_up_name: str, down: GgufTensorInfo) -> dict[str, tuple[torch.Tensor, GgufTensorInfo]] | None:
    """The layer's banks as zero-copy views of the file mmap (with their tensors), or None when its file layout is not
    the bank layout. Only a merged ``ffn_gate_up_exps`` of quantized rows matches ``gate_up [E, 2I, row]`` byte for byte
    (see fuse_experts)."""
    gate_up = index.get(gate_up_name)
    if gate_up is None or float_dtype(gate_up.ggml_type) is not None or float_dtype(down.ggml_type) is not None:
        return None
    return {"gate_up": (_expert_rows(gate_up), gate_up), "down": (_expert_rows(down), down)}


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


def _check_mapped_fits(index, num_layers: int, first_layer: int) -> None:
    """Refuse a mapped load whose unfused layers (copied into host RAM) cannot fit what the host has free, before reading any."""
    copied = sum(
        index[f"blk.{first_layer + l}.ffn_{p}_exps.weight"].nbytes
        for l in range(num_layers)
        if f"blk.{first_layer + l}.ffn_gate_up_exps.weight" not in index
        for p in ("gate", "up", "down")
    )
    try:
        with open("/proc/meminfo") as f:
            avail = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        return
    if copied > avail - 4 * 2**30:
        raise RuntimeError(
            f"--moe-mapped-experts: {copied / 2**30:.1f} GiB of experts are stored as separate gate/up tensors and must be copied "
            f"into host RAM ({avail / 2**30:.1f} GiB available); fuse them in the file first: "
            f"python -m freetoken.models.gguf.fuse_experts <every shard>"
        )


def load_gguf_expert_banks(
    model_path: str, num_layers: int, *, first_layer: int = 0, dummy: bool = False, device: torch.device | None = None, mapped: bool = False,
):
    """``ExpertBanks`` with one bank per (layer, role): pinned host banks for the offload cache, filled from the file and pinned while later layers load, or resident banks on ``device``.

    ``mapped`` (--moe-mapped-experts): a layer whose file layout is the bank layout keeps zero-copy views of the file
    mmap, which the page cache backs (no host RAM is committed for it); any other layer is copied into a bank under the
    ambient residency plan. Every layer is then labeled PAGEABLE, so the cache serves them through the CPU executor."""
    from freetoken.moe.expert_banks import ExpertBanks
    from freetoken.moe.host_banks import HostBank, HostResidency, PinPipeline

    index = gguf_tensor_index(model_path)
    scaled = has_expert_scales({name: info.ggml_type for name, info in index.items()})
    # gpt-oss: a bias tensor per expert and role; other families ship none
    biased = f"blk.{first_layer}.ffn_gate_exps.bias" in index
    roles = ("gate_up", "down", "global") if scaled else ("gate_up", "down")
    roles += ("gate_up_bias", "down_bias") if biased else ()
    sources: dict[str, list[torch.Tensor]] = {role: [] for role in roles}
    tails: dict[str, list[int]] = {role: [] for role in roles}
    tags = []
    if mapped and (device is not None or dummy or scaled or biased):
        raise NotImplementedError("--moe-mapped-experts serves host banks of real, unscaled, unbiased GGUF experts")
    mapped_bytes = n_mapped = 0
    if mapped:
        _check_mapped_fits(index, num_layers, first_layer)
    workers = min(8, os.cpu_count() or 4) if (device is None and not dummy) else 1
    with (PinPipeline() if device is None else contextlib.nullcontext()) as pins, (
        ThreadPoolExecutor(max_workers=workers) if workers > 1 else contextlib.nullcontext()
    ) as copy_pool:
        for layer in range(num_layers):
            blk = f"blk.{first_layer + layer}"
            down = index[f"{blk}.ffn_down_exps.weight"]
            views = _mapped_layer(index, blk, f"{blk}.ffn_gate_up_exps.weight", down) if mapped else None
            if views is not None:
                gate = index[f"{blk}.ffn_gate_up_exps.weight"]
                tags.append(("ggml", type_name(gate.ggml_type), type_name(down.ggml_type)))
                tails["gate_up"].append(mmq_tail_bytes(gate.ggml_type, gate.ne[0]))
                tails["down"].append(mmq_tail_bytes(down.ggml_type, down.ne[0]))
                for role, (bank, info) in views.items():
                    sources[role].append(bank)
                    mapped_bytes += bank.numel() * bank.element_size()
                    register_mapped_bank(bank, info)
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
            rows = [_expert_rows(info) for info in parts]
            d = _expert_rows(down)
            gate_up_shape = (rows[0].shape[0], sum(r.shape[1] for r in rows), rows[0].shape[2])
            experts = rows[0].shape[0]
            gu_dtype, down_dtype = (torch.bfloat16, torch.bfloat16) if pure_float else (rows[0].dtype, d.dtype)
            if device is None:
                host = {"gate_up": HostBank(gate_up_shape, gu_dtype), "down": HostBank(tuple(d.shape), down_dtype)}
                if scaled:
                    host["global"] = HostBank((experts, 4), torch.float32)
                banks = {role: bank.tensor for role, bank in host.items()}
            else:
                banks = {
                    "gate_up": _device_bank(gate_up_shape, gate.ggml_type, gate.ne[0], gu_dtype, device),
                    "down": _device_bank(tuple(d.shape), down.ggml_type, down.ne[0], down_dtype, device),
                }
                if scaled:
                    banks["global"] = torch.empty(experts, 4, dtype=torch.float32, device=device)
            if scaled:
                banks["global"].copy_(_expert_scales(parts, down, experts))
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
                        banks[role] = torch.empty_like(rows_bias, device=device)
                    banks[role].copy_(rows_bias)
            if dummy:
                banks["gate_up"].zero_()
                banks["down"].zero_()
                if biased:
                    banks["gate_up_bias"].zero_()
                    banks["down_bias"].zero_()
            else:
                if copy_pool is not None and experts >= workers * 2:
                    step = (experts + workers - 1) // workers

                    def _copy_chunk(e0: int, e1: int) -> None:
                        with torch.inference_mode():
                            col = 0
                            for r in rows:
                                banks["gate_up"][e0:e1, col : col + r.shape[1]].copy_(r[e0:e1])
                                col += r.shape[1]
                            banks["down"][e0:e1].copy_(d[e0:e1])

                    futures = [
                        copy_pool.submit(_copy_chunk, e0, min(e0 + step, experts))
                        for e0 in range(0, experts, step)
                    ]
                    for fut in futures:
                        fut.result()
                else:
                    start = 0
                    for r in rows:
                        banks["gate_up"][:, start : start + r.shape[1]].copy_(r)
                        start += r.shape[1]
                    banks["down"].copy_(d)
                for info in (*parts, down):
                    _drop_page_cache(info)
            if device is None:
                pins(layer, host)
            for role, bank in banks.items():
                sources[role].append(bank)
    total = sum(t.numel() * t.element_size() for ts in sources.values() for t in ts)
    if mapped:
        logger.info_rank0(
            f"GGUF expert banks: {num_layers} layers, {total / 2**30:.1f} GiB; {mapped_bytes / 2**30:.1f} GiB in {n_mapped} layers "
            f"mapped from the file (page cache), {(total - mapped_bytes) / 2**30:.1f} GiB copied to host RAM"
        )
    else:
        logger.info_rank0(f"GGUF expert banks: {num_layers} layers, {total / 2**30:.1f} GiB {'on ' + str(device) if device is not None else 'in host RAM'}")
    # the _bias formats are the gguf layouts plus the per-expert bias bank rows (_BANK_SCHEMAS)
    return ExpertBanks(
        ("gguf_scaled" if scaled else "gguf") + ("_bias" if biased else ""), sources, kind=QuantKind.GGUF, kernel="ggml", layout=None,
        layer_tags=tags, row_tail_bytes=tails, layer_residency=[HostResidency.PAGEABLE.value] * num_layers if mapped else None,
    )



__all__ = ["load_gguf_expert_banks", "resident_expert_bank"]
