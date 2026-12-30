"""Pipeline stages: one process per GPU, each owning a contiguous block of decoder layers.

A stage runs on a ``ModelConfig`` that describes only its own layers, renumbered from 0, so the KV pools, the GDN state
pool and the expert cache need no notion of stages. ``ModelConfig.stage`` keeps the global position for the few places
that name checkpoint tensors: quant lookups, the weight reader and the expert banks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterable, Iterator, Sequence

import torch

if TYPE_CHECKING:
    from .config import ModelConfig

_LAYER_KEY = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_FIRST_ONLY = ("model.embed_tokens.",)
_LAST_ONLY = ("model.norm.", "model.hyper_connection_mixer.", "lm_head.")
SUPPORTED_MODEL_TYPES = ("qwen3_5", "qwen3_5_moe", "qwen4_exp")


@dataclass(frozen=True)
class StageSpec:
    rank: int
    size: int
    first_layer: int
    end_layer: int
    total_layers: int
    # columns of the activation passed between stages
    width: int

    @property
    def is_first(self) -> bool:
        return self.rank == 0

    @property
    def is_last(self) -> bool:
        return self.rank == self.size - 1


def layer_offset(config: ModelConfig) -> int:
    return config.stage.first_layer if config.stage is not None else 0


def is_first_stage(config: ModelConfig) -> bool:
    return config.stage is None or config.stage.is_first


def is_last_stage(config: ModelConfig) -> bool:
    return config.stage is None or config.stage.is_last


def stage_bounds(num_layers: int, size: int, split: Sequence[int] = ()) -> list[tuple[int, int]]:
    """``[first, end)`` per stage: the layer counts in ``split``, or an even split with the extra layers on the last stages (the first one also holds the embeddings)."""
    if split:
        counts = [int(n) for n in split]
        if len(counts) != size:
            raise ValueError(f"--pipeline-split has {len(counts)} entries for {size} pipeline stages")
        if min(counts) < 1 or sum(counts) != num_layers:
            raise ValueError(f"--pipeline-split {counts} must be positive layer counts that sum to {num_layers}")
    else:
        base, extra = divmod(num_layers, size)
        counts = [base + (rank >= size - extra) for rank in range(size)]
        if base == 0:
            raise ValueError(f"{num_layers} layers cannot be split over {size} pipeline stages")
    bounds, first = [], 0
    for n in counts:
        bounds.append((first, first + n))
        first += n
    return bounds


def slice_model_config(config: ModelConfig, rank: int, size: int, split: Sequence[int] = ()) -> ModelConfig:
    """``config`` reduced to stage ``rank`` of ``size``, layers renumbered from 0."""
    if config.model_type not in SUPPORTED_MODEL_TYPES:
        raise NotImplementedError(
            f"--pipeline-parallel-size supports {', '.join(SUPPORTED_MODEL_TYPES)}, not {config.model_type}"
        )
    if config.tie_word_embeddings:
        raise NotImplementedError("--pipeline-parallel-size does not support tied word embeddings yet")
    if config.moe_layer_order or config.num_kv_layers or config.kv_shared_layers or config.window_states:
        raise NotImplementedError("--pipeline-parallel-size needs a model that runs each layer once with its own KV")
    first, end = stage_bounds(config.num_layers, size, split)[rank]

    def local(ids: Iterable[int]) -> tuple[int, ...]:
        return tuple(i - first for i in ids if first <= i < end)

    groups = []
    for group in config.attention_groups:
        ids = local(group.layer_ids)
        if not ids:
            raise ValueError(f"pipeline stage {rank} (layers {first}-{end - 1}) has no {group.name!r} attention layer; use fewer stages")
        changes = {"layer_ids": ids}
        if getattr(group, "num_index_layers", 0):
            changes["num_index_layers"] = len(ids)
        groups.append(replace(group, **changes))

    width, qwen4_args, slot_states = config.hidden_size, config.qwen4_args, config.slot_states
    if qwen4_args is not None:
        width = config.hidden_size * qwen4_args.hc_count
        # the n-gram table is hashed from the token ids and its context rolls once per step, so it lives on one stage
        ple = tuple(qwen4_args.ple_layer_ids)
        ple_end = stage_bounds(config.num_layers, size, split)[0][1]
        if any(i >= ple_end for i in ple):
            raise ValueError(f"the PLE layers {ple} must be on the first pipeline stage; give it at least {max(ple) + 1} layers")
        qwen4_args = replace(qwen4_args, ple_layer_ids=local(ple))
        slot_states = tuple(replace(s, layer_ids=local(s.layer_ids)) for s in slot_states) if rank == 0 else ()
    elif slot_states:
        raise NotImplementedError(f"--pipeline-parallel-size does not support {config.model_type}'s slot states")

    return replace(
        config,
        num_layers=end - first,
        first_k_dense_replace=max(0, min(config.first_k_dense_replace, end) - first),
        attention_groups=tuple(groups),
        qwen4_args=qwen4_args,
        slot_states=slot_states,
        stage=StageSpec(rank, size, first, end, config.num_layers, width),
    )


def stage_weights(weights: Iterable[tuple[str, torch.Tensor]], stage: StageSpec | None) -> Iterator[tuple[str, torch.Tensor]]:
    """The stage's own tensors under its local layer numbers."""
    if stage is None:
        yield from weights
        return
    for name, tensor in weights:
        m = _LAYER_KEY.match(name)
        if m is not None:
            layer = int(m.group(1))
            if stage.first_layer <= layer < stage.end_layer:
                yield f"model.layers.{layer - stage.first_layer}.{m.group(2)}", tensor
        elif name.startswith(_FIRST_ONLY):
            if stage.is_first:
                yield name, tensor
        elif name.startswith(_LAST_ONLY):
            if stage.is_last:
                yield name, tensor
        else:
            yield name, tensor
