"""Inkling 2 Mini (``inkling2_loop``) from a llama.cpp GGUF: config from metadata, tensor names, and converter transforms undone.

llama.cpp's converter stores:
- all four short convolutions (both SWA static convs and global dynamic convs' static taps) as ``[C, K]`` with
  oldest tap first (``ggml_ssm_conv`` order); FreeToken's ``short_conv`` expects ``[C, K]`` fp32 indexed by backward lag
  (lag 0 = current row), so ``.flip(-1).float().contiguous()``.
- ``attn_rel_bias`` transposed as ``[rel_extent, d_rel]``; FreeToken's ``rel_proj`` is ``[d_rel, rel_extent]``.
- ``loop_msg_query`` per loop layer ``[4, H]`` in ``(q, k, v, mlp)`` order; FreeToken stacks them as ``[num_loop_layers, 4, H]``.
- ``ffn_gate_up_exps`` already de-interleaved as ``[E, 2I, H]`` (gate rows then up rows), with optional per-expert
  NVFP4 ``.scale`` tensors loaded by ``freetoken.models.gguf.experts.load_gguf_expert_banks``.
"""

from __future__ import annotations

import re
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Iterator

import torch

from freetoken.models.gguf.config import routed_expert_count
from freetoken.models.gguf.reader import GgufTensorInfo, gguf_tensor_index
from freetoken.models.gguf.tensors import check_scales, dequantized_tensor, fused, matrix, table_matrix

from .config import parse_config

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig
    from freetoken.models.gguf.config import GgufConfigShim

_TOP_LEAVES: dict[str, tuple[str, ...]] = {
    "model.llm.embed_tokens": ("token_embd",),
    "lm_head": ("output",),
}
_LAYER_LEAVES: dict[str, tuple[str, ...]] = {
    "self_attn.q_proj": ("attn_q",),
    "self_attn.rel_proj": ("attn_rel",),
    "self_attn.gate_proj": ("attn_gate",),
    "self_attn.sink_proj": ("attn_sink_proj",),
    "self_attn.k_proj": ("attn_k",),
    "self_attn.k_conv_proj": ("attn_k_conv_proj",),
    "self_attn.v_proj": ("attn_v",),
    "self_attn.v_conv_proj": ("attn_v_conv_proj",),
    "self_attn.o_proj": ("attn_output",),
    "mlp.experts.0.gate_proj": ("ffn_gate_exps",),
    "mlp.experts.0.up_proj": ("ffn_up_exps",),
    "mlp.experts.0.down_proj": ("ffn_down_exps",),
}
_LAYER_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.(.+)$")


def _block_tensors(blk: str, leaf: str, tensors: dict[str, int]) -> tuple[str, ...]:
    """GGUF tensor names (without ``.weight``) for one block's leaf; merged ``ffn_gate_up_exps`` serves gate & up."""
    if leaf in ("mlp.experts.0.gate_proj", "mlp.experts.0.up_proj") and f"{blk}.ffn_gate_up_exps.weight" in tensors:
        return (f"{blk}.ffn_gate_up_exps",)
    names = _LAYER_LEAVES.get(leaf, ())
    if leaf in ("self_attn.k_conv_proj", "self_attn.v_conv_proj"):
        # Only global layers carry dynamic conv tap projections; SWA layers omit them.
        return tuple(f"{blk}.{t}" for t in names if f"{blk}.{t}.weight" in tensors or f"{blk}.{t}" in tensors)
    return tuple(f"{blk}.{t}" for t in names)


def to_gguf(name: str, tensors: dict[str, int]) -> tuple[str, ...]:
    """Checkpoint module name -> GGUF tensor name(s) (without ``.weight``)."""
    if name in _TOP_LEAVES:
        return _TOP_LEAVES[name]
    m = _LAYER_RE.match(name)
    if m is None:
        return ()
    return _block_tensors(f"blk.{m.group(1)}", m.group(2), tensors)


def _uniform(val: Any, indices: list[int], label: str) -> int:
    if not isinstance(val, list):
        return int(val)
    picked = {int(val[i]) for i in indices}
    if len(picked) != 1:
        raise NotImplementedError(f"inkling2_loop GGUF: non-uniform {label} ({sorted(picked)}) is not served")
    return next(iter(picked))


def _check_supported(shim: GgufConfigShim, index: dict[str, GgufTensorInfo], n_experts: int) -> None:
    if any(k.startswith("prism.hadamard.") for k in shim.metadata):
        raise NotImplementedError(f"{shim.model_path}: Hadamard-rotated (prism) GGUF weights are not supported")
    if shim.tie_word_embeddings:
        raise NotImplementedError(f"{shim.model_path}: tied embeddings are not supported for inkling2_loop")
    check_scales(shim.model_path)
    for name, info in index.items():
        if name.endswith(".ffn_gate_up_exps.weight") and info.ne[-1] != n_experts:
            raise NotImplementedError(
                f"{shim.model_path}: {name} carries {info.ne[-1]} experts but expert_count says {n_experts}"
            )


def parse_gguf_config(shim: GgufConfigShim) -> ModelConfig:
    md = shim.metadata
    arch = shim.model_type

    def kv(key: str):
        return md[f"{arch}.{key}"]

    index = gguf_tensor_index(shim.model_path)
    num_layers = int(kv("block_count"))
    n_experts = routed_expert_count(shim.model_path, kv("expert_count"), index)
    _check_supported(shim, index, n_experts)

    swa_pattern = [bool(x) for x in kv("attention.sliding_window_pattern")]
    if len(swa_pattern) != num_layers:
        raise ValueError(f"{shim.model_path}: sliding_window_pattern has {len(swa_pattern)} entries for {num_layers} layers")
    local_ids = [i for i, s in enumerate(swa_pattern) if s]
    global_ids = [i for i, s in enumerate(swa_pattern) if not s]
    all_ids = list(range(num_layers))

    head_count = kv("attention.head_count")
    head_count_kv = kv("attention.head_count_kv")
    num_heads = _uniform(head_count, global_ids or all_ids, "attention.head_count")
    num_kv_heads = _uniform(head_count_kv, global_ids or all_ids, "attention.head_count_kv")
    swa_num_heads = _uniform(head_count, local_ids or all_ids, "swa attention.head_count")
    swa_num_kv_heads = _uniform(head_count_kv, local_ids or all_ids, "swa attention.head_count_kv")

    head_dim = int(kv("attention.key_length"))
    swa_head_dim = int(md.get(f"{arch}.attention.key_length_swa", head_dim))
    if int(md.get(f"{arch}.attention.value_length", head_dim)) != head_dim:
        raise NotImplementedError(f"{shim.model_path}: key_length != value_length is not served")

    inter = _uniform(kv("expert_feed_forward_length"), all_ids, "expert_feed_forward_length")
    vocab_size = int(md.get(f"{arch}.vocab_size", shim.vocab_size))
    if vocab_size != int(shim.vocab_size):
        raise ValueError(f"{shim.model_path}: vocab_size {vocab_size} != token_embd rows {shim.vocab_size}")

    text = SimpleNamespace(
        num_hidden_layers=num_layers,
        local_layer_ids=local_ids,
        hidden_size=int(kv("embedding_length")),
        loop_config={
            "core_start": int(kv("loop.start")),
            "core_end": int(kv("loop.end")),
            "num_passes": int(kv("loop.count")),
            "gate_rank": int(kv("loop.gate_rank")),
            "is_varloop": bool(md.get(f"{arch}.loop.varying", False)),
        },
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        swa_num_attention_heads=swa_num_heads,
        swa_num_key_value_heads=swa_num_kv_heads,
        swa_head_dim=swa_head_dim,
        sliding_window_size=int(kv("attention.sliding_window")),
        d_rel=int(kv("attention.relative_length")),
        rel_extent=int(kv("attention.relative_extent")),
        log_scaling_n_floor=int(kv("attention.log_scale_floor")),
        log_scaling_alpha=float(kv("attention.log_scale_alpha")),
        qk_l2_clip_threshold=float(kv("attention.qk_clip")),
        rel_l2_clip_threshold=float(kv("attention.relative_clip")),
        sconv_kernel_size=int(kv("shortconv.l_cache")),
        mlp_gate_softcap=float(kv("activation.situ_beta")),
        mlp_up_softcap=float(kv("activation.situ_linear_beta")),
        route_scale=float(md.get(f"{arch}.expert_weights_scale", 1.0)),
        unpadded_vocab_size=int(kv("vocab_size_unpadded")),
        n_layers_per_attn_res_block=int(kv("attn_res.block_size")),
        vocab_size=vocab_size,
        model_max_length=int(kv("context_length")),
        rms_norm_eps=float(kv("attention.layer_norm_rms_epsilon")),
        intermediate_size=inter,
        moe_intermediate_size=inter,
        n_routed_experts=n_experts,
        num_experts_per_tok=int(kv("expert_used_count")),
        final_logit_softcapping=float(md.get(f"{arch}.final_logit_softcapping", 30.0)),
    )
    hf_like = SimpleNamespace(
        text_config=text,
        model_type="inkling2_loop",
        architectures=list(shim.architectures),
        vision_config=None,
    )
    return replace(parse_config(hf_like), expert_quant="gguf")


def _conv_lag_taps(info: GgufTensorInfo) -> torch.Tensor:
    """GGUF ``[C, K]`` oldest-tap-first -> FreeToken ``[C, K]`` fp32 indexed by backward lag (lag 0 = current)."""
    return dequantized_tensor(info).flip(-1).float().contiguous()


def iter_gguf_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool,
    include_non_moe: bool,
    include_vision: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Dense weights from an ``inkling2_loop`` GGUF; routed experts load via ``load_gguf_expert_banks``."""
    from freetoken.distributed import get_tp_info
    from freetoken.utils import cached_load_hf_config

    if get_tp_info().size > 1:
        raise NotImplementedError("Inkling 2 Mini GGUF weight loading supports TP=1 only")
    if include_moe_experts:
        raise NotImplementedError("Inkling 2 Mini experts load as expert banks, not as dense weights")
    if not include_non_moe:
        return

    config = parse_gguf_config(cached_load_hf_config(model_path))
    args = config.inkling2_args
    index = gguf_tensor_index(model_path)
    H = args.hidden_size
    q_dim = args.num_heads * args.head_dim

    def t(name: str) -> GgufTensorInfo:
        return index[name if name in index else f"{name}.weight"]

    target_dt = torch.get_default_dtype()

    def bf(info: GgufTensorInfo) -> torch.Tensor:
        return dequantized_tensor(info).to(target_dt)

    emb = t("token_embd")
    yield from fused("model.embed_tokens", [emb], [table_matrix(emb)], H)
    yield "model.embed_norm.weight", bf(t("token_embd_norm"))
    out = t("output")
    yield from fused("lm_head", [out], [table_matrix(out)[: args.unpadded_vocab_size]], H)
    yield "model.norm", bf(t("output_norm")).view(1, -1)
    yield "model.final_query", dequantized_tensor(t("output_res_query")).float().view(1, H)
    yield "model.message_queries", torch.stack(
        [dequantized_tensor(t(f"blk.{l}.loop_msg_query")).float() for l in range(args.loop_start, args.loop_end)]
    ).contiguous()

    for layer in range(args.num_layers):
        blk = f"blk.{layer}"
        pre = f"model.layers.{layer}"
        is_swa = args.is_swa(layer)
        if layer > 0:
            yield f"{pre}.attention_input", dequantized_tensor(t(f"{blk}.attn_res_query")).float().view(-1, H)
        yield f"{pre}.mlp_input", dequantized_tensor(t(f"{blk}.ffn_res_query")).float().view(1, H)

        if is_swa:
            yield f"{pre}.input_norm.weight", bf(t(f"{blk}.attn_norm"))
        else:
            yield f"{pre}.qkv_input_norm", torch.stack([bf(t(f"{blk}.attn_{k}_inp_norm")) for k in "qkv"])
        yield f"{pre}.mlp_norm", bf(t(f"{blk}.ffn_norm")).view(1, -1)

        yield f"{pre}.attn_conv", _conv_lag_taps(t(f"{blk}.attn_post_conv"))
        yield f"{pre}.mlp_conv", _conv_lag_taps(t(f"{blk}.ffn_post_conv"))

        sa = f"{pre}.self_attn"
        q_infos = [t(f"{blk}.{g}") for g in ("attn_q", "attn_rel", "attn_gate", "attn_sink_proj")]
        yield from fused(f"{sa}.q_side", q_infos, [matrix(i) for i in q_infos], H)
        k_infos = [t(f"{blk}.attn_k")] + ([] if is_swa else [t(f"{blk}.attn_k_conv_proj")])
        yield from fused(f"{sa}.k_side", k_infos, [matrix(i) for i in k_infos], H)
        v_infos = [t(f"{blk}.attn_v")] + ([] if is_swa else [t(f"{blk}.attn_v_conv_proj")])
        yield from fused(f"{sa}.v_side", v_infos, [matrix(i) for i in v_infos], H)
        o_info = t(f"{blk}.attn_output")
        yield from fused(f"{sa}.o_proj", [o_info], [matrix(o_info)], q_dim)

        yield f"{sa}.q_scale", bf(t(f"{blk}.attn_q_clip"))
        yield f"{sa}.rel_scale", bf(t(f"{blk}.attn_rel_clip"))
        yield f"{sa}.rel_proj", bf(t(f"{blk}.attn_rel_bias")).t().contiguous()
        yield f"{sa}.k_conv", _conv_lag_taps(t(f"{blk}.attn_k_conv"))
        yield f"{sa}.v_conv", _conv_lag_taps(t(f"{blk}.attn_v_conv"))

        yield f"{pre}.mlp.router_weight", bf(t(f"{blk}.ffn_gate_inp"))
        bias_key = f"{blk}.exp_probs_b.bias"
        if bias_key in index:
            yield f"{pre}.mlp.router_bias", dequantized_tensor(index[bias_key]).float()
        else:
            yield f"{pre}.mlp.router_bias", torch.zeros(config.num_experts, dtype=torch.float32)

        if args.is_loop(layer):
            yield f"{pre}.attn_gates.down", torch.stack([bf(t(f"{blk}.loop_{k}_ctrl_down")) for k in ("q", "k", "v")])
            yield f"{pre}.attn_gates.up", torch.stack(
                [
                    torch.cat([bf(t(f"{blk}.loop_{k}_ctrl_forget")), bf(t(f"{blk}.loop_{k}_ctrl_gain"))])
                    for k in ("q", "k", "v")
                ]
            )
            yield f"{pre}.mlp_gate.down", bf(t(f"{blk}.loop_ffn_ctrl_down")).unsqueeze(0)
            yield f"{pre}.mlp_gate.up", torch.cat(
                [bf(t(f"{blk}.loop_ffn_ctrl_forget")), bf(t(f"{blk}.loop_ffn_ctrl_gain"))]
            ).unsqueeze(0)


__all__ = ["iter_gguf_weights", "parse_gguf_config", "to_gguf"]
