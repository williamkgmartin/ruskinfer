# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
"""``ruskin-serve``: hardware-aware CLI for serving GGUF MoE models (Qwen4-35B, Inkling 2 Mini, Qwen3.5/3.6) with LoRA.

Inspects the model GGUF and local GPU/RAM (respecting cgroup limits) to choose optimal VRAM residency vs
hybrid/offload caching, PLE RAM cache size, native MTP speculative decoding, and unified presets
(``standard``, ``fast``, ``turbo``) matching ``ruskin`` across 8 GB -> 80+ GB GPUs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path


GiB = 1 << 30

# K + V of Qwen4-35B-A3B: 10 sparse-attention layers, 2 heads x 256, bf16 (its index keys are 3% more)
_QWEN4_KV_BYTES_PER_TOKEN = 10 * 2 * 2 * 256 * 2
_LONG_CONTEXT = 131072  # what coding agents want

# Legacy names: --quality values, and `exact`, the name of `standard` up to 0.1.1
_PRESET_ALIASES = {
    "lossless": "standard",
    "tight": "fast",
    "exact": "standard",
    "standard": "standard",
    "fast": "fast",
    "turbo": "turbo",
}


@dataclass(frozen=True)
class ServeHardware:
    gpu_name: str
    vram_total_gb: float
    vram_free_gb: float
    ram_total_gb: float
    ram_avail_gb: float
    is_wsl: bool = False
    cpu_threads: int = 0  # 0: unknown
    # with several GPUs, each one's (free, total) VRAM in rank order; the fields above describe the one with the least free
    gpu_vram_gb: tuple[tuple[float, float], ...] = ()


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


def _cuda_available_quiet() -> tuple[bool, str]:
    import torch

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        avail = bool(torch.cuda.is_available())
    msgs: list[str] = []
    for w in caught:
        txt = str(w.message).strip()
        if txt and ("cuda" in txt.lower() or "nvidia" in txt.lower() or "driver" in txt.lower()):
            txt = re.sub(r"\s*\(Triggered internally at [^)]+\)\s*$", "", txt).strip()
            if txt not in msgs:
                msgs.append(txt)
    return avail, " ".join(msgs)


def _extract_flag_arg(extra_args: list[str] | tuple[str, ...], *flags: str) -> str | None:
    """Return the last value passed for any of ``flags`` in forwarded engine args without consuming it."""
    val: str | None = None
    flag_set = set(flags)
    it = iter(extra_args)
    for tok in it:
        if tok in flag_set:
            val = next(it, None)
        elif tok.startswith("--") and "=" in tok:
            name, rest = tok.split("=", 1)
            if name in flag_set:
                val = rest
    return val.strip() if val else None


def _extract_gpu_arg(extra_args: list[str] | tuple[str, ...]) -> str | None:
    """Return the value of ``--gpu`` from forwarded engine args without consuming it."""
    return _extract_flag_arg(extra_args, "--gpu")


def _parallel_sizes(extra_args: list[str] | tuple[str, ...]) -> tuple[int, int]:
    """(pipeline, expert) parallel sizes from forwarded engine args, 1 when absent (the engine's parser rejects bad values)."""
    def size(*flags: str) -> int:
        val = _extract_flag_arg(extra_args, *flags)
        return int(val) if val is not None and val.isdigit() and int(val) > 0 else 1

    return size("--pipeline-parallel-size", "--pp-size"), size("--expert-parallel-size", "--ep-size")


def _parallel_devices(gpu_arg: str | None, size: int) -> list[int]:
    """The torch CUDA index of each GPU process: the ``--gpu`` entries, else the first ``size`` GPUs."""
    if gpu_arg:
        return [_resolve_cuda_device_index(entry.strip()) for entry in gpu_arg.split(",")]
    import torch

    return list(range(min(size, max(1, torch.cuda.device_count()))))


def _resolve_cuda_device_index(gpu_arg: str | None) -> int:
    """Best-effort map of a ``--gpu`` index or UUID prefix to a torch CUDA device index."""
    if not gpu_arg:
        return 0
    import torch

    count = torch.cuda.device_count()
    if count <= 1:
        return 0
    if gpu_arg.isdigit():
        idx = int(gpu_arg)
        return idx if 0 <= idx < count else 0
    needle = gpu_arg.lower()
    if needle.startswith("gpu-"):
        needle = needle[4:]
    for idx in range(count):
        uuid = str(getattr(torch.cuda.get_device_properties(idx), "uuid", "")).lower()
        if uuid and (uuid.startswith(needle) or f"gpu-{uuid}".startswith(gpu_arg.lower())):
            return idx
    return 0


def detect_serve_hardware(device: int = 0) -> ServeHardware:
    ram_total = ram_avail = 0.0
    try:
        with open("/proc/meminfo") as f:
            info = {}
            for line in f:
                k, _, rest = line.partition(":")
                parts = rest.split()
                if parts:
                    info[k] = int(parts[0]) * 1024
        ram_total = info.get("MemTotal", 0) / GiB
        ram_avail = info.get("MemAvailable", 0) / GiB
    except OSError:
        pass
    cg_lim, cg_cur = _read_cgroup_memory_bytes()
    if cg_lim is not None:
        ram_total = min(ram_total, cg_lim / GiB) if ram_total > 0 else cg_lim / GiB
        if cg_cur is not None:
            ram_avail = min(ram_avail, max(0.0, (cg_lim - cg_cur) / GiB))
        else:
            ram_avail = min(ram_avail, ram_total)
    from freetoken.doctor import is_wsl as _is_wsl

    wsl = _is_wsl()
    avail, _ = _cuda_available_quiet()
    if not avail:
        return ServeHardware("CPU", 0.0, 0.0, ram_total, ram_avail, is_wsl=wsl)
    import torch

    props = torch.cuda.get_device_properties(device)
    free_b, total_b = torch.cuda.mem_get_info(device)
    threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 0
    return ServeHardware(props.name, total_b / GiB, free_b / GiB, ram_total, ram_avail, is_wsl=wsl, cpu_threads=threads)


@dataclass(frozen=True)
class ModelSummary:
    arch: str
    total_gb: float
    expert_gb: float
    dense_gb: float
    ple_gb: float
    has_nextn_mtp: bool
    has_expert_lora: bool
    # experts of layers not stored as merged ffn_gate_up_exps (still zero-copy mapped when _cpu_moe supports split gate/up)
    unfused_expert_gb: float = 0.0
    # total size of requested LoRA adapter tensors (accounted for in host-RAM / pin-ceiling planning)
    lora_ram_gb: float = 0.0
    # gpt-oss per-expert biases (not supported by --moe-mapped-experts)
    has_expert_bias: bool = False
    # decoder layers with experts, without the MTP draft's; 0 when unknown
    num_layers: int = 0
    # sibling mtp.safetensors sidecar discovered next to an inkling2_loop GGUF
    dspark_draft_path: str | None = None
    # context length the model was trained for; 0 when unknown (a hub id whose config is not local)
    context_length: int = 0


def _split_lora_spec(spec: str) -> tuple[str | None, str]:
    if "=" in spec and not os.path.exists(os.path.expanduser(spec)):
        name, path = spec.split("=", 1)
        return name.strip(), os.path.abspath(os.path.expanduser(path))
    return None, os.path.abspath(os.path.expanduser(spec))


def _looks_like_local_path(spec: str) -> bool:
    s = spec.strip()
    return (
        s.startswith(("/", "./", "../", "~"))
        or s.lower().endswith(".gguf")
        or os.sep in s and s.count("/") != 1
    )


def _hf_context_length(model_dir: str) -> int:
    try:
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
        for section in (config.get("text_config") or {}, config):
            if positions := section.get("max_position_embeddings"):
                return int(positions)
    except (OSError, ValueError, TypeError, AttributeError):
        pass  # the engine reports a bad checkpoint better than the planner can
    return 0


def inspect_model_for_serve(model_path: str, lora_paths: list[str] | None = None) -> ModelSummary:
    from freetoken.models.gguf.reader import gguf_architecture, gguf_context_length, gguf_tensor_index, is_gguf_path

    expanded_model = os.path.expanduser(model_path)
    if _looks_like_local_path(model_path) and not os.path.exists(expanded_model):
        raise FileNotFoundError(f"Model path not found: {model_path}")

    has_expert_lora = False
    lora_bytes = 0
    for spec in lora_paths or ():
        _, lp = _split_lora_spec(spec)
        if not os.path.isfile(lp):
            raise FileNotFoundError(f"LoRA adapter file not found: {lp} (expected a .gguf path or 'name=path')")
        idx = gguf_tensor_index(lp)
        lora_bytes += sum(info.nbytes for info in idx.values())
        if not has_expert_lora and any("_exps.weight.lora_" in k for k in idx):
            has_expert_lora = True
    lora_ram_gb = lora_bytes / GiB

    if not is_gguf_path(expanded_model):
        return ModelSummary("hf", 0.0, 0.0, 0.0, 0.0, False, has_expert_lora, lora_ram_gb=lora_ram_gb,
                            context_length=_hf_context_length(expanded_model))

    arch = gguf_architecture(expanded_model)
    idx = gguf_tensor_index(expanded_model)
    total_b = sum(info.nbytes for info in idx.values())
    expert_b = sum(info.nbytes for name, info in idx.items() if "_exps." in name)
    ple_b = idx["per_layer_token_embd.weight"].nbytes if "per_layer_token_embd.weight" in idx else 0
    dense_b = total_b - expert_b - ple_b
    has_nextn = any(".nextn.eh_proj.weight" in name for name in idx)
    fused = {name.split(".")[1] for name in idx if name.endswith(".ffn_gate_up_exps.weight")}
    unfused_b = sum(info.nbytes for name, info in idx.items() if "_exps." in name and name.split(".")[1] not in fused)
    has_expert_bias = any(".ffn_gate_exps.bias" in name for name in idx)
    dspark_draft_path: str | None = None
    if arch == "inkling2_loop":
        sibling = os.path.join(os.path.dirname(os.path.abspath(expanded_model)), "mtp.safetensors")
        if os.path.isfile(sibling):
            dspark_draft_path = sibling
    return ModelSummary(
        arch=arch,
        total_gb=total_b / GiB,
        expert_gb=expert_b / GiB,
        dense_gb=dense_b / GiB,
        ple_gb=ple_b / GiB,
        has_nextn_mtp=has_nextn,
        has_expert_lora=has_expert_lora,
        unfused_expert_gb=unfused_b / GiB,
        lora_ram_gb=lora_ram_gb,
        has_expert_bias=has_expert_bias,
        num_layers=len({name.split(".")[1] for name in idx if "_exps." in name} - {name.split(".")[1] for name in idx if ".nextn." in name}),
        dspark_draft_path=dspark_draft_path,
        context_length=gguf_context_length(expanded_model),
    )


def _has_ggml_cpu() -> bool:
    try:
        from freetoken.kernel import ggml_cpu

        return ggml_cpu.select() is not None
    except Exception:
        return False


def _has_mapped_split() -> bool:
    try:
        from freetoken.kernel import _cpu_moe

        return bool(getattr(_cpu_moe, "supports_split_gate_up", lambda: False)())
    except Exception:
        return False


# Flags that take no value (boolean switches) among those emitted by plan_serve.
_PLANNER_BOOL_FLAGS = frozenset({
    "--enable-timings-report",
    "--moe-cache-auto",
    "--moe-prefill-hit-d2d",
    "--lora-init-without-apply",
})

# Repeatable flags emitted by plan_serve that should never be dropped when user adds more.
_PLANNER_REPEATABLE_FLAGS = frozenset({"--lora"})

# Map user passthrough flags (aliases or negations / mutually-exclusive overrides) to the
# planner-emitted flag name(s) they supersede.
_FLAG_OVERRIDES: dict[str, tuple[str, ...]] = {
    "--max-extend-length": ("--max-prefill-length",),
    "--max-running-req": ("--max-running-requests",),
    "--moe-backend": ("--moe-strategy",),
    "--moe-cache-size": ("--moe-cache-auto",),
    "--moe-cache-rate": ("--moe-cache-auto",),
    "--moe-cache-mem": ("--moe-cache-auto",),
    "--no-moe-cache-auto": ("--moe-cache-auto",),
    "--no-moe-cpu-layers": ("--moe-cpu-layers",),
    "--no-moe-prefill-hit-d2d": ("--moe-prefill-hit-d2d",),
    "--no-enable-timings-report": ("--enable-timings-report",),
    "--model": ("--model-path",),
    "--kv-reserve-tokens": ("--kv-reserve-min-tokens",),
    "--spec-algo": ("--speculative-algorithm",),
    "--spec-num-steps": ("--speculative-num-steps",),
    "--spec-draft-model": ("--speculative-draft-model-path",),
}


def _merge_extra_args(planned: list[str], extra: list[str]) -> list[str]:
    """Append ``extra`` passthrough flags while dropping any planner flag the user overrode."""
    if not extra:
        return list(planned)
    overridden: set[str] = set()
    for tok in extra:
        if not tok.startswith("--"):
            continue
        flag = tok.split("=", 1)[0]
        if flag in _PLANNER_REPEATABLE_FLAGS:
            continue
        overridden.add(flag)
        for target in _FLAG_OVERRIDES.get(flag, ()):
            overridden.add(target)
        if flag.startswith("--no-"):
            overridden.add("--" + flag[5:])

    merged: list[str] = []
    i = 0
    while i < len(planned):
        tok = planned[i]
        if tok.startswith("--"):
            flag = tok.split("=", 1)[0]
            has_inline_val = "=" in tok
            is_bool = flag in _PLANNER_BOOL_FLAGS
            step = 1 if (has_inline_val or is_bool or i + 1 >= len(planned)) else 2
            if flag in overridden:
                i += step
                continue
            merged.extend(planned[i : i + step])
            i += step
        else:
            merged.append(tok)
            i += 1
    merged.extend(extra)
    return merged


@dataclass
class ServePlan:
    args: list[str]
    env: dict[str, str]
    summary: str


# KV cache and state of Qwen3.5 / Qwen4 (bf16): 0.16 GiB for 8K tokens
_QWEN_KV_BYTES_PER_TOKEN = 21 << 10
# on 4 threads, 2 GPU processes that share the experts with the CPU ran at half the speed of fetching every miss, and 1 at 3/4
_MIN_HYBRID_THREADS = 6


def _proportional_counts(weights: list[float], total: int) -> list[int]:
    """``total`` split in proportion to ``weights``, at least 1 each."""
    ideal = [w * total / sum(weights) for w in weights]
    counts = [max(1, int(x)) for x in ideal]
    while sum(counts) < total:
        i = max(range(len(counts)), key=lambda i: ideal[i] - counts[i])
        counts[i] += 1
    while sum(counts) > total:
        counts[counts.index(max(counts))] -= 1
    return counts


def plan_serve(
    model_path: str,
    hw: ServeHardware,
    ms: ModelSummary,
    *,
    lora_paths: list[str] | None = None,
    lora_init_without_apply: bool = False,
    preset: str = "standard",
    quality: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_seq_len: int | None = None,
    mtp: bool | None = None,
    kv_dtype: str = "auto",
    extra_args: list[str] | None = None,
) -> ServePlan:
    """``hw`` describes one GPU; with several (``--pipeline-parallel-size`` / ``--expert-parallel-size`` in ``extra_args``), the smallest,
    and ``hw.gpu_vram_gb`` all of them: when they differ, each gets experts or layers in proportion to what it can hold, if
    that keeps every expert in VRAM."""
    stages, sharers = _parallel_sizes(extra_args or ())
    if sharers > 1 and _PRESET_ALIASES.get(preset, preset) != "standard":
        raise SystemExit("ruskin-serve: --expert-parallel-size needs --preset standard (the others route by one GPU's cache)")
    if stages > 1:
        if mtp or _extract_flag_arg(extra_args or (), "--speculative-algorithm", "--spec-algo"):
            raise SystemExit("ruskin-serve: speculative decoding does not support --pipeline-parallel-size yet")
        mtp = False
    if quality is not None:
        # Backward-compat mapping: lossless -> standard, tight -> fast, fast -> turbo
        preset = {"lossless": "standard", "tight": "fast", "fast": "turbo"}.get(quality, quality)
    preset = _PRESET_ALIASES.get(preset, preset)
    assert preset in ("standard", "fast", "turbo"), f"unknown preset {preset!r}"
    lora_paths = list(lora_paths or ())

    # 1. Decide MoE strategy & memory budget across 8 GB -> 80+ GB GPUs
    vram_avail = hw.vram_free_gb if hw.vram_free_gb > 0 else hw.vram_total_gb
    memory_ratio = 0.90 if vram_avail <= 10.0 else 0.92
    if vram_avail <= 10.0:
        max_extend = 2048
    elif vram_avail <= 24.0:
        max_extend = 4096
    else:
        max_extend = 8192
    if max_seq_len is None:
        resolved_max_seq_len = 65536  # coding agents need a long context
        if ms.context_length > 0:
            resolved_max_seq_len = min(resolved_max_seq_len, ms.context_length)
        elif vram_avail <= 24.0:
            # the engine refuses a context beyond the model's, so do not guess high
            resolved_max_seq_len = 16640 if vram_avail <= 12.0 else 32768
    else:
        resolved_max_seq_len = max_seq_len
    explicit_ctx = _extract_flag_arg(extra_args or (), "--max-seq-len-override")
    if explicit_ctx is not None and explicit_ctx.isdigit():
        resolved_max_seq_len = int(explicit_ctx)
    usable_vram = (
        min(vram_avail, hw.vram_total_gb * memory_ratio)
        if hw.vram_total_gb > 0
        else vram_avail * memory_ratio
    )

    gpus = max(stages, sharers)
    usable_per_gpu = [usable_vram] * gpus
    fixed_split = _extract_flag_arg(extra_args or (), "--pipeline-split" if stages > 1 else "--expert-split")
    uneven = False
    if gpus > 1 and len(hw.gpu_vram_gb) == gpus and fixed_split is None and (sharers > 1 or ms.num_layers >= stages):
        usable = [min(free, total * memory_ratio) for free, total in hw.gpu_vram_gb]
        if max(usable) > 1.1 * min(usable):
            usable_per_gpu, uneven = usable, True

    # 2. Speculative decoding (native blk.40 MTP on Qwen4, DSpark mtp.safetensors on Inkling 2 Mini)
    explicit_spec_algo = _extract_flag_arg(extra_args or (), "--speculative-algorithm", "--spec-algo")
    explicit_draft_path = _extract_flag_arg(extra_args or (), "--speculative-draft-model-path", "--spec-draft-model")
    use_mtp = False
    if explicit_spec_algo is not None and explicit_spec_algo != "mtp":
        use_mtp = False
    elif mtp is not False and ms.arch == "qwen4exp" and (ms.has_nextn_mtp or explicit_draft_path is not None):
        if (vram_avail - ms.dense_gb) >= 3.0:
            use_mtp = True

    kv_floor_gb = 1.6 if ms.arch in ("qwen4exp", "qwen35moe") else 1.5
    use_dspark = False
    if ms.arch == "inkling2_loop" and mtp is not False and explicit_spec_algo in (None, "dspark"):
        explicit_dspark = explicit_draft_path is not None
        auto_dspark_cand = explicit_draft_path is None and ms.dspark_draft_path is not None
        fits_resident_with_dspark = (ms.expert_gb > 0) and (
            (ms.dense_gb + ms.expert_gb + kv_floor_gb + 1.5 + 0.7 + 0.3 * len(lora_paths)) <= usable_vram
        )
        if explicit_dspark and (vram_avail - ms.dense_gb) >= 3.0:
            use_dspark = True
        elif auto_dspark_cand and (fits_resident_with_dspark or mtp is True):
            use_dspark = True

    share_kv_gb = min(kv_floor_gb, max(0.4, resolved_max_seq_len * _QWEN_KV_BYTES_PER_TOKEN / GiB))

    def expert_split_fits(mtp_gb: float) -> bool:
        """--expert-parallel-size: each GPU's share of the experts next to its copy of the dense weights. Their KV cache for
        the whole context replaces the floor, which would keep a share out of a 16 GB card that holds it with room to spare."""
        other_gb = ms.dense_gb + share_kv_gb + 1.5 + mtp_gb + 0.3 * len(lora_paths)
        return ms.expert_gb <= sum(max(0.0, gb - other_gb) for gb in usable_per_gpu)

    if sharers > 1 and use_mtp and mtp is None and expert_split_fits(0.0) and not expert_split_fits(0.6):
        use_mtp = False  # experts that never leave the GPU are worth more than drafts
    extra_gb = 1.5 + (0.6 if use_mtp else 0.0) + (0.7 if use_dspark else 0.0) + (0.3 * len(lora_paths))
    # a pipeline splits the layers and their KV over the GPUs; the runtime overhead repeats on each
    fits_resident = (ms.expert_gb > 0) and (
        expert_split_fits(0.6 if use_mtp else 0.0) if sharers > 1
        else ms.dense_gb + ms.expert_gb + kv_floor_gb <= sum(max(0.0, gb - extra_gb) for gb in usable_per_gpu)
    )
    if uneven and not fits_resident:
        # Shares by memory cache more experts, but every layer waits for the GPU with the most work: on T4s held to 8 and
        # 16 GB they were no faster than even shares. They pay only when no expert has to be fetched any more.
        usable_per_gpu, uneven = [usable_vram] * gpus, False
    # the share of all experts that the GPUs' caches hold together (an underestimate: the reserves are generous)
    if stages > 1:
        room = [max(0.0, gb - extra_gb) for gb in usable_per_gpu]
        cached_gb = max(0.0, sum(room) - ms.dense_gb - kv_floor_gb)
    else:
        room = [max(0.0, gb - ms.dense_gb - share_kv_gb - extra_gb) for gb in usable_per_gpu]
        cached_gb = sum(max(0.0, gb - (kv_floor_gb - share_kv_gb)) for gb in room)
    cached_share = cached_gb / ms.expert_gb if ms.expert_gb > 0 else 0.0
    split_args: list[str] = []
    if uneven and sum(room) > 0:
        if stages > 1:
            counts = _proportional_counts(room, ms.num_layers)
            split_args = ["--pipeline-split", ",".join(map(str, counts))]
        else:
            split_args = ["--expert-split", ",".join(map(str, _proportional_counts(room, 100)))]
    mtp_steps = 2 if (preset == "turbo" or fits_resident) else 1

    # Native-Linux pin ceiling (matches engine._pin_budget_bytes / host_banks.host_pin_ceiling_bytes): total RAM (cgroup-
    # clamped) less a reserve and the LoRA tensors. Pinned or pageable, banks take the same RAM, so this is a backstop only.
    from freetoken.moe.host_banks import pin_budget_override, pin_reserve_bytes

    budget_set, budget_bytes = pin_budget_override()
    if budget_set:
        pin_ceiling_gb = None if budget_bytes is None else budget_bytes / GiB
    elif hw.is_wsl and hw.ram_total_gb > 0:
        # WSL2's CUDA caps pinning near half of RAM; engine._pin_budget_bytes budgets 40%
        pin_ceiling_gb = max(0.0, hw.ram_total_gb * 0.40 - ms.lora_ram_gb)
    elif hw.ram_total_gb > 0:
        pin_ceiling_gb = max(0.0, hw.ram_total_gb - pin_reserve_bytes() / GiB - ms.lora_ram_gb)
    else:
        pin_ceiling_gb = None

    # Zero-copy mapped experts (page cache): works for both fused and unfused gate/up GGUFs without committing anon RAM.
    # - Without expert LoRA: activates on hybrid when experts exceed available RAM less headroom + LoRA.
    # - With routed-expert LoRA: activates on offload (fetching routed rows through pinned staging) when experts exceed
    #   the safe host-RAM pin ceiling or available RAM, keeping exact routed-expert LoRA with zero pinned expert banks.
    mapped = False
    if ms.expert_gb > 0 and not fits_resident and not ms.has_expert_bias:
        if not ms.has_expert_lora:
            mapped = _has_ggml_cpu() and ms.expert_gb > hw.ram_avail_gb - 4.0 - ms.lora_ram_gb
        else:
            mapped = _has_mapped_split() and (
                (pin_ceiling_gb is not None and ms.expert_gb > pin_ceiling_gb)
                or ms.expert_gb > hw.ram_avail_gb - 4.0 - ms.lora_ram_gb
            )
    if ms.expert_gb == 0.0:
        moe_strategy = None
    elif fits_resident:
        moe_strategy = "fused"
    elif ms.has_expert_lora:
        # Routed-expert LoRA runs on GPU offload decode so every route gets its exact LoRA delta
        moe_strategy = "offload"
    elif mapped:
        moe_strategy = "hybrid"
    else:
        moe_strategy = "hybrid" if _has_ggml_cpu() else "offload"
        if (gpus > 1 and cached_share >= 0.2) or 0 < hw.cpu_threads < _MIN_HYBRID_THREADS * gpus:
            # few misses, or a CPU too small to help every GPU: hybrid's CPU round trip per layer costs more than fetching them
            moe_strategy = "offload"
    # Two drafts, all verified: 4-12% faster decode on English text and about even on 14 other languages, on an RTX 4060 Laptop.
    # A third draft is slower on those languages. Not measured with several GPUs; mapped experts read more from disk per draft.
    verify_all_drafts = False
    own_strategy = _extract_flag_arg(extra_args or (), "--moe-strategy", "--moe-backend") or moe_strategy
    own_mapped = mapped or any(a.split("=")[0] == "--moe-mapped-experts" for a in extra_args or ())
    if ms.arch == "qwen4exp" and own_strategy == moe_strategy == "hybrid" and not own_mapped and gpus == 1 and preset != "turbo":
        mtp_steps = 2
        verify_all_drafts = use_mtp and _extract_flag_arg(extra_args or (), "--speculative-num-steps", "--spec-num-steps") is None

    # Where K and V live, and the default context that allows: 128K where it costs few expert slots, else 64K.
    # Qwen4's sparse attention reads a few thousand tokens per step, so its K/V can stay in host RAM; at 64K and below the
    # GPU is still the faster place for them.
    explicit_storage = _extract_flag_arg(extra_args or (), "--kv-storage")
    explicit_pool = _extract_flag_arg(extra_args or (), "--num-tokens", "--num-pages", "--kv-reserve-tokens") is not None
    kv_on_host = explicit_storage == "host"
    if ms.arch == "qwen4exp" and not explicit_pool and gpus == 1:  # neither was measured with several GPUs
        default_ctx = max_seq_len is None and explicit_ctx is None
        ctx = min(_LONG_CONTEXT, ms.context_length) if default_ctx else resolved_max_seq_len
        kv_gb = ctx * _QWEN4_KV_BYTES_PER_TOKEN / GiB
        spare_vram = usable_vram - ms.dense_gb - extra_gb  # shared by the experts and KV
        # GPU memory K/V in host RAM still takes: one layer's window, and a cache of ~2,050 tokens per decode row
        requests = int(_extract_flag_arg(extra_args or (), "--max-running-requests") or (1 if vram_avail <= 10.0 else 4))
        steps = int(_extract_flag_arg(extra_args or (), "--speculative-num-steps", "--spec-num-steps") or mtp_steps) if use_mtp else 0
        cache_tokens = max(8192, requests * (1 + steps) * 2052)
        host_vram_gb = kv_gb / 10 + cache_tokens * _QWEN4_KV_BYTES_PER_TOKEN / GiB
        host_ok = (
            explicit_storage in (None, "host") and kv_dtype == "auto" and moe_strategy in ("hybrid", "offload") and not mapped
            and not hw.is_wsl  # WSL2 caps pinned memory, which the experts need
            and host_vram_gb <= kv_gb / 2
            # the server's processes take ~3 GB more, and ~3 GB must stay free for the rest of the machine
            and kv_gb <= hw.ram_avail_gb - ms.expert_gb - ms.lora_ram_gb - 6.0
        )
        # Reading K/V from host RAM costs ~10% decode speed at equal expert slots, so the slots it frees must be worth more.
        # On a T4 with 10.5 GB free (K/V would take 48%) host RAM was 6% faster, with 12 GB (37%) the two tied, with 14 GB
        # the GPU was 9% faster. Without host RAM, half is what the engine allows a default context (KV_TARGET_SHARE).
        if fits_resident:
            on_gpu = kv_gb <= spare_vram - ms.expert_gb
        else:
            on_gpu = kv_gb <= spare_vram * (0.4 if host_ok else 0.5)
        if ctx > 65536 and (host_ok or (on_gpu and not kv_on_host)):
            resolved_max_seq_len, kv_on_host = ctx, kv_on_host or not on_gpu

    # 3. Build server CLI args
    args = [
        "--model-path", os.path.abspath(os.path.expanduser(model_path)),
        "--host", host,
        "--port", str(port),
        "--memory-ratio", f"{memory_ratio:.2f}",
        "--max-prefill-length", str(max_extend),
        "--max-seq-len-override", str(resolved_max_seq_len),
        "--enable-timings-report",
    ]
    if max_extend < 8192 and _extract_flag_arg(extra_args or (), "--max-prefill-length", "--max-extend-length") is None:
        args += ["--max-long-prefill-length", "8192"]  # ignored unless the experts are offloaded to one GPU's host
    if vram_avail <= 10.0:
        args += ["--max-running-requests", "1", "--cuda-graph-max-bs", "1"]
    elif vram_avail <= 18.0:
        args += ["--max-running-requests", "4", "--cuda-graph-max-bs", "4"]

    resolved_kv = kv_dtype
    if kv_dtype and kv_dtype != "auto":
        args += ["--kv-cache-dtype", kv_dtype]
    elif ms.arch == "inkling2_loop" and vram_avail <= 12.0 and preset != "standard":
        # Inkling 2 Mini has 48 KV visits; int8 KV keeps long context spacious in fast/turbo on 8-12 GB GPUs
        resolved_kv = "int8_per_token_head"
        args += ["--kv-cache-dtype", resolved_kv]
    else:
        resolved_kv = "bf16"
    if kv_on_host:
        resolved_kv += " in host RAM"
        if explicit_storage is None:
            args += ["--kv-storage", "host"]

    if _extract_flag_arg(extra_args or (), "--num-tokens", "--num-pages") is None:
        # --moe-cache-auto gives the experts all VRAM but this reserve, so it bounds the longest request. All requests and
        # the prefix cache share it, hence never under the engine's default. Passed for every strategy: the engine can still
        # pick an offload strategy (HF checkpoints, a user's --moe-strategy), and without the auto cache it has no effect.
        args += ["--kv-reserve-tokens", str(max(8192, resolved_max_seq_len))]
        if max_seq_len is None and explicit_ctx is None:
            # a context nobody asked for must not cost much decode speed: let the engine lower it to this
            args += ["--kv-reserve-min-tokens", str(max(8192, min(16640, resolved_max_seq_len)))]

    env: dict[str, str] = {}
    pin_cap_applied_gb: float | None = None
    pin_cap_warning = False

    if moe_strategy is not None:
        args += ["--moe-strategy", moe_strategy]
        if mapped:
            args += ["--moe-mapped-experts"]
        if moe_strategy in ("hybrid", "offload"):
            args += ["--moe-cache-auto"]
            if not mapped:
                if not ms.has_expert_lora:
                    if hw.is_wsl:
                        # WSL2 caps CUDA pinned host memory near half of system RAM.
                        args += ["--moe-cpu-layers", "auto"]
                    elif pin_ceiling_gb is not None and ms.expert_gb > pin_ceiling_gb:
                        # Native Linux: experts past total RAM less the reserve; leave the overflow layers pageable.
                        args += ["--moe-cpu-layers", "auto"]
                        env["FREETOKEN_PIN_BUDGET_GB"] = f"{pin_ceiling_gb:.2f}"
                        pin_cap_applied_gb = pin_ceiling_gb
                elif not fits_resident and not hw.is_wsl and pin_ceiling_gb is not None and ms.expert_gb > pin_ceiling_gb:
                    env["FREETOKEN_PIN_BUDGET_GB"] = f"{pin_ceiling_gb:.2f}"
                    pin_cap_warning = True
            if vram_avail >= 7.0:
                args += ["--moe-prefill-hit-d2d"]

    args += split_args
    if use_mtp:
        args += ["--speculative-algorithm", "mtp", "--speculative-num-steps", str(mtp_steps)]
    elif use_dspark:
        args += ["--speculative-algorithm", "dspark"]
        if explicit_draft_path is None and ms.dspark_draft_path is not None:
            args += ["--speculative-draft-model-path", ms.dspark_draft_path]

    for spec in lora_paths:
        name, lp = _split_lora_spec(spec)
        args += ["--lora", f"{name}={lp}" if name else lp]
    if lora_init_without_apply and lora_paths:
        args += ["--lora-init-without-apply"]

    # 4. Environment variables (PLE cache + unified presets)
    if ms.ple_gb > 0:
        expert_anon_gb = 0.0 if (fits_resident or mapped) else ms.expert_gb
        ram_after = hw.ram_avail_gb - expert_anon_gb - ms.lora_ram_gb - 3.0
        if not mapped and ram_after >= ms.ple_gb / 2:
            # the free RAM is the table's cache: the OS keeps what fits and takes it back when something else needs it
            args += ["--ple-backend", "cached"]
        else:
            args += ["--ple-backend", "disk"]
            env["FREETOKEN_PLE_CACHE_MB"] = "256" if hw.ram_total_gb >= 28.0 else "128"
    if vram_avail <= 12.0 and not fits_resident:
        args += ["--embed-weights", "host"]

    if extra_args:
        args = _merge_extra_args(args, list(extra_args))

    ctx_note = ""
    kv_min = _extract_flag_arg(args, "--kv-reserve-min-tokens")
    if "--moe-cache-auto" in args and kv_min is not None and kv_min.isdigit() and int(kv_min) < resolved_max_seq_len:
        ctx_note = " (less if its KV cache costs too much)"

    if preset == "fast" and moe_strategy in ("hybrid", "offload"):
        env["FREETOKEN_MOE_CACHE_BIAS"] = "0.30"
        if use_mtp:
            env["FREETOKEN_MTP_TOP_K"] = "4"
    elif preset == "turbo":
        if moe_strategy in ("hybrid", "offload"):
            env["FREETOKEN_MOE_CACHE_BIAS"] = "0.50"
            env["FREETOKEN_MOE_MISS_PRUNE_W"] = "0.12"
            env["FREETOKEN_MOE_MISS_PRUNE_MIN_K"] = "2"
        if use_mtp:
            env["FREETOKEN_MTP_TOP_K"] = "4"
            env["FREETOKEN_SPEC_RELAX_LOGP"] = "0.35"
        if ms.arch == "qwen4exp":
            env["FREETOKEN_QSA_TOPK"] = "1024"
    if verify_all_drafts:
        env["FREETOKEN_SPEC_MIN_CONFIDENCE"] = "0"

    lora_note = ""
    if lora_paths:
        if ms.has_expert_lora:
            kind = "routed+dense" if fits_resident else "routed+dense (offload)"
        else:
            kind = "dense"
        lora_note = f" | lora={len(lora_paths)} ({kind})"

    if use_dspark:
        spec_label = "dspark=on (draft)" if explicit_draft_path is not None else "dspark=on"
    elif use_mtp:
        spec_label = f"mtp=K={mtp_steps} (draft)" if (not ms.has_nextn_mtp and explicit_draft_path) else f"mtp=K={mtp_steps}"
    else:
        spec_label = "mtp=off"
    summary = (
        f"Hardware : {f'{max(stages, sharers)} x ' if max(stages, sharers) > 1 else ''}{hw.gpu_name} ({hw.vram_free_gb:.1f}/{hw.vram_total_gb:.1f} GiB VRAM, "
        f"{hw.ram_avail_gb:.1f}/{hw.ram_total_gb:.1f} GiB RAM)\n"
        f"Model    : arch={ms.arch} | total={ms.total_gb:.1f} GiB (experts={ms.expert_gb:.1f}, "
        f"dense={ms.dense_gb:.1f}" + (f", PLE={ms.ple_gb:.1f}" if ms.ple_gb else "") + ")\n"
        f"Strategy : moe={moe_strategy or 'dense'} | preset={preset} | ctx={resolved_max_seq_len}{ctx_note} | kv={resolved_kv} | "
        f"{spec_label}{lora_note}{f' | split={split_args[1]}' if split_args else ''}\n"
        f"Endpoint : http://{host}:{port}/v1"
    )
    if mapped:
        unfused_note = f", {ms.unfused_expert_gb:.1f} GiB unfused gate/up" if ms.unfused_expert_gb > 0 else ""
        summary += f"\nExperts  : {ms.expert_gb:.1f} GiB mapped zero-copy from the file (page cache{unfused_note})"
        if ms.unfused_expert_gb > 0:
            summary += (
                "\nTip      : optional: fuse gate/up in-place for single-read prefetch via "
                "`python -m freetoken.models.gguf.fuse_experts <every shard>`"
            )
    if pin_cap_applied_gb is not None:
        summary += f"\nPin cap  : {pin_cap_applied_gb:.1f} GiB host-RAM ceiling (overflow layers stay pageable on CPU)"
    if pin_cap_warning:
        summary += (
            f"\nWARNING  : {ms.expert_gb:.1f} GiB of experts exceeds the {pin_ceiling_gb:.1f} GiB host-RAM pin ceiling "
            f"(with {ms.lora_ram_gb:.1f} GiB LoRA), and routed-expert LoRA requires pinned GPU offload. "
            "Free host RAM, load fewer adapters, use dense-only LoRA, or set FREETOKEN_PIN_BUDGET_GB to override."
        )
    if not mapped and hw.is_wsl and ms.has_expert_lora and hw.ram_total_gb > 0 and ms.expert_gb > hw.ram_total_gb * 0.45:
        summary += (
            "\nWSL2 tip : WSL2 caps CUDA pinned memory near ~50% of RAM, and routed-expert LoRA pins expert banks. "
            "Raise `memory=` in %USERPROFILE%\\.wslconfig or use a dense-only LoRA adapter if pinning fails."
        )
    return ServePlan(args=args, env=env, summary=summary)


def _format_cmd(plan: ServePlan) -> str:
    env_str = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(plan.env.items()))
    arg_str = " ".join(shlex.quote(a) for a in plan.args)
    return f"{env_str} ruskin-serve {arg_str}".strip()


def _run_serve_main(argv: list[str] | None = None, *, prog: str = "ruskin-serve") -> None:
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    warnings.filterwarnings("ignore", message=".*deprecated.*", module=r"flashinfer\..*")
    from freetoken.version import __version__

    ap = argparse.ArgumentParser(
        prog=prog,
        description="Hardware-aware low-VRAM MoE inference server with GGUF LoRA support (Qwen4-35B, Inkling 2 Mini, Qwen3.5)",
    )
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("model", nargs="?", default="", help="Path to GGUF file (shard 1 for split GGUFs) or Hugging Face checkpoint")
    ap.add_argument("--model", "--model-path", dest="model_flag", default="", help=argparse.SUPPRESS)
    ap.add_argument("--lora", action="append", default=[], help="GGUF LoRA adapter path or 'name=path' (repeatable)")
    ap.add_argument("--lora-init-without-apply", action="store_true", help="Serve base model by default; activate adapters via OpenAI model name or 'lora' field")
    ap.add_argument("--preset", default="standard", type=lambda p: "standard" if p in ("exact", "lossless") else p,
                    choices=["standard", "fast", "turbo"],
                    help="standard (every routed expert, verified speculation), fast (prefers experts already on the GPU), turbo (max decode tok/s)")
    ap.add_argument("--quality", default=None, choices=["lossless", "tight", "fast"],
                    help=argparse.SUPPRESS)  # legacy alias for --preset
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-seq-len", type=int, default=None,
                    help="Max context length (default: 131072 for Qwen4 where the GPU, or host RAM for its KV cache, has room, else 65536; up to the model's own limit; lowered towards 16640 where its KV cache would take over half of the memory it shares with the expert cache)")
    ap.add_argument("--kv-cache-dtype", default="auto")
    ap.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable native MTP speculative decoding")
    ap.add_argument("--plan", "--dry-run", dest="dry_run", action="store_true", help="Print resolved plan and exit without serving")
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        ap.print_help()
        return
    ns, extra = ap.parse_known_args(raw)
    model_path = ns.model or ns.model_flag
    if not model_path:
        ap.print_help()
        raise SystemExit(2)

    cuda_ok, cuda_warn = _cuda_available_quiet()
    gpus = max(_parallel_sizes(extra))
    if cuda_ok and gpus > 1:
        # plan for the GPU with the least free memory: an even share has to fit there
        found = [detect_serve_hardware(device=i) for i in _parallel_devices(_extract_gpu_arg(extra), gpus)]
        hw = replace(min(found, key=lambda h: h.vram_free_gb), gpu_vram_gb=tuple((h.vram_free_gb, h.vram_total_gb) for h in found))
    else:
        hw = detect_serve_hardware(device=_resolve_cuda_device_index(_extract_gpu_arg(extra)) if cuda_ok else 0)
    ms = inspect_model_for_serve(model_path, ns.lora)
    plan = plan_serve(
        model_path,
        hw,
        ms,
        lora_paths=ns.lora,
        lora_init_without_apply=ns.lora_init_without_apply,
        preset=ns.preset,
        quality=ns.quality,
        host=ns.host,
        port=ns.port,
        max_seq_len=ns.max_seq_len,
        mtp=ns.mtp,
        kv_dtype=ns.kv_cache_dtype,
        extra_args=extra,
    )
    print(plan.summary, flush=True)
    if ns.dry_run:
        print(f"Command  : {_format_cmd(plan)}")
        if not cuda_ok and cuda_warn:
            print(f"CUDA note: {cuda_warn}", file=sys.stderr)
        return
    if not cuda_ok:
        from freetoken.doctor import diagnose_cuda_mismatch

        mismatch = diagnose_cuda_mismatch()
        if mismatch:
            print(f"Error: {mismatch}", file=sys.stderr)
        else:
            detail = f" {cuda_warn}" if cuda_warn else ""
            print(
                f"Error: CUDA GPU not detected.{detail} Check `nvidia-smi` and run `ruskinfer doctor`.",
                file=sys.stderr,
            )
        raise SystemExit(1)

    import torch

    for k, v in plan.env.items():
        os.environ.setdefault(k, v)
    # Auto-discover pip-installed CUDA toolkit inside the active venv (cu13 or cuda_nvcc for cu12)
    venv_bin = Path(sys.prefix) / "bin"
    if venv_bin.is_dir():
        os.environ["PATH"] = f"{venv_bin}:{os.environ.get('PATH', '')}"
    sp_nvidia = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia"
    torch_cuda = getattr(torch.version, "cuda", None) or ""
    torch_major = torch_cuda.split(".")[0] if torch_cuda else "13"
    if torch_major == "13":
        cu_dir = sp_nvidia / "cu13"
        if (cu_dir / "bin" / "nvcc").is_file() and "CUDA_HOME" not in os.environ:  # runtime wheels alone leave cu13/ without nvcc
            os.environ["CUDA_HOME"] = str(cu_dir)
            os.environ["PATH"] = f"{cu_dir / 'bin'}:{os.environ.get('PATH', '')}"
    elif torch_major == "12":
        nvcc_dir = sp_nvidia / "cuda_nvcc"
        if (nvcc_dir / "bin" / "nvcc").is_file() and not shutil.which("nvcc"):
            os.environ["PATH"] = f"{nvcc_dir / 'bin'}:{os.environ.get('PATH', '')}"

    from freetoken.kernel.utils import _kernel_cache_dir

    # Peek at cache availability without forcing a slow network fetch just to print a hint
    # (the real load path handles auto-fetch once when kernels are first requested).
    cache_disabled = os.environ.get("FREETOKEN_DISABLE_KERNEL_CACHE", "").strip().lower() in {"1", "true", "yes", "on"}
    if cache_disabled:
        cache_dir = None
    else:
        old_af = os.environ.get("RUSKINFER_AUTO_FETCH_KERNELS")
        os.environ["RUSKINFER_AUTO_FETCH_KERNELS"] = "0"
        try:
            cache_dir = _kernel_cache_dir()
        except Exception:
            cache_dir = None
        finally:
            if old_af is None:
                os.environ.pop("RUSKINFER_AUTO_FETCH_KERNELS", None)
            else:
                os.environ["RUSKINFER_AUTO_FETCH_KERNELS"] = old_af

    if cache_dir is None:
        nvcc = shutil.which("nvcc")
        if cache_disabled:
            if nvcc:
                print(f"Note     : Kernel cache disabled; JIT-compiling CUDA kernels on first launch (~2-7 min using {nvcc}; cached afterward).", flush=True)
            else:
                install_hint = (
                    '`uv pip install "nvidia-cuda-nvcc==13.0.*" "nvidia-nvvm==13.0.*" "nvidia-cuda-crt==13.0.*" "nvidia-cuda-cccl==13.0.*"` or system CUDA 13'
                    if torch_major == "13"
                    else "system `nvidia-cuda-toolkit` / CUDA 12.x toolkit"
                )
                print(
                    f"WARNING  : `FREETOKEN_DISABLE_KERNEL_CACHE=1` and `nvcc` (CUDA {torch_major} toolkit) was not found on PATH. "
                    f"JIT compilation requires a CUDA {torch_major} toolkit matching PyTorch CUDA {torch_cuda or torch_major} ({install_hint}).",
                    file=sys.stderr,
                    flush=True,
                )
        elif not nvcc:
            print(
                f"Note     : Prebuilt cu{torch_major} kernel cache not yet downloaded locally; "
                "RuskInfer will auto-fetch it on first kernel load (or run `ruskinfer cache fetch`).",
                flush=True,
            )

    from freetoken.server import launch_server

    launch_server(argv=plan.args, prog=prog)


def main(argv: list[str] | None = None, *, prog: str = "ruskin-serve") -> None:
    try:
        _run_serve_main(argv, prog=prog)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        if os.environ.get("RUSKIN_DEBUG", "").strip() not in ("", "0"):
            raise
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
