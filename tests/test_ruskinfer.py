"""End-to-end verification tests for ruskinfer:
1. ruskin-serve hardware auto-planner across 8 GB -> 32 GB GPUs (Qwen4-35B & Inkling 2 Mini)
2. Inkling 2 Mini GGUF loader + dense & routed-expert (full & sparse .lora_map) LoRA parity
3. Qwen4-35B GGUF dense (GDN + QSA + PLE + shared MoE) + routed-expert (full & sparse) LoRA verification
"""

from __future__ import annotations

import dataclasses
import os
import struct
import sys
from pathlib import Path
from typing import Sequence

os.environ.setdefault("FREETOKEN_DISABLE_KERNEL_CACHE", "1")
_vbin = Path(sys.prefix) / "bin"
if _vbin.is_dir():
    os.environ["PATH"] = f"{_vbin}:{os.environ.get('PATH', '')}"
_cu13 = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia" / "cu13"
if _cu13.is_dir() and "CUDA_HOME" not in os.environ:
    os.environ["CUDA_HOME"] = str(_cu13)
    os.environ["PATH"] = f"{_cu13 / 'bin'}:{os.environ.get('PATH', '')}"

import numpy as np
import pytest
import torch

from freetoken import lora as ft_lora
from freetoken.ruskin_serve import ModelSummary, ServeHardware, plan_serve
from freetoken.third_party.gguf import GGMLQuantizationType, quants

KV_U32, KV_F32, KV_BOOL, KV_STRING, KV_ARRAY = 4, 6, 7, 8, 9
F32, Q8_0 = int(GGMLQuantizationType.F32), int(GGMLQuantizationType.Q8_0)


def _ensure_tp1() -> None:
    from freetoken.distributed import get_tp_info, set_tp_info

    try:
        get_tp_info()
    except RuntimeError:
        set_tp_info(0, 1)


def _kv_field(value: object) -> tuple[int, bytes]:
    if isinstance(value, str):
        b = value.encode()
        return KV_STRING, struct.pack("<Q", len(b)) + b
    if isinstance(value, float):
        return KV_F32, struct.pack("<f", value)
    if isinstance(value, bool):
        return KV_BOOL, bytes([int(value)])
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], bool):
            return KV_ARRAY, struct.pack("<IQ", KV_BOOL, len(value)) + bytes(int(v) for v in value)
        return KV_ARRAY, struct.pack("<IQ", KV_U32, len(value)) + b"".join(struct.pack("<I", int(v)) for v in value)
    return KV_U32, struct.pack("<I", int(value))


def _write_gguf(
    path: Path,
    arch: str,
    kv: dict[str, object],
    tensors: dict[str, tuple[int, tuple[int, ...], bytes]],
    *,
    raw_keys: bool = False,
) -> None:
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv) + 1))

    def field(name: str, vtype: int, payload: bytes) -> None:
        key = name.encode()
        out.extend(struct.pack("<Q", len(key)) + key + struct.pack("<I", vtype) + payload)

    field("general.architecture", KV_STRING, struct.pack("<Q", len(arch)) + arch.encode())
    for name, value in kv.items():
        full_k = name if (raw_keys or name.startswith(("general.", "adapter.", "tokenizer."))) else f"{arch}.{name}"
        field(full_k, *_kv_field(value))

    data = bytearray()
    infos = []
    for name, (ggml_type, ne, raw) in tensors.items():
        infos.append((name, ggml_type, ne, len(data)))
        data += raw
        data += b"\0" * (-len(data) % 32)
    for name, ggml_type, ne, offset in infos:
        nb = name.encode()
        out += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(ne))
        out += b"".join(struct.pack("<Q", d) for d in ne) + struct.pack("<IQ", ggml_type, offset)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(out + data)


# ---------------------------------------------------------------------------
# 1. ruskin-serve hardware auto-planner tests
# ---------------------------------------------------------------------------

def test_ruskin_serve_planner_scaling(monkeypatch):
    monkeypatch.setattr("freetoken.ruskin_serve._has_ggml_cpu", lambda: True)
    hw8 = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 30.6, 22.0)
    hw24 = ServeHardware("RTX 4090", 24.0, 23.4, 64.0, 56.0)

    q4 = ModelSummary("qwen4exp", 29.8, 16.2, 2.0, 10.7, has_nextn_mtp=True, has_expert_lora=False)
    p8 = plan_serve("/m/q4.gguf", hw8, q4, quality="lossless")
    assert "--moe-strategy" in p8.args and p8.args[p8.args.index("--moe-strategy") + 1] == "hybrid"
    assert "--ple-backend" in p8.args and "--embed-weights" in p8.args
    assert "--speculative-algorithm" in p8.args and p8.args[p8.args.index("--speculative-num-steps") + 1] == "1"
    assert p8.env["FREETOKEN_PLE_CACHE_MB"] == "256"

    p8_fast = plan_serve("/m/q4.gguf", hw8, q4, quality="fast")
    assert p8_fast.args[p8_fast.args.index("--speculative-num-steps") + 1] == "2"
    assert p8_fast.env["FREETOKEN_MOE_CACHE_BIAS"] == "0.50"
    assert p8_fast.env["FREETOKEN_SPEC_RELAX_LOGP"] == "0.35"
    assert p8_fast.env["FREETOKEN_QSA_TOPK"] == "1024"

    q4_elora = ModelSummary("qwen4exp", 29.8, 16.2, 2.0, 10.7, has_nextn_mtp=True, has_expert_lora=True)
    p8_el = plan_serve("/m/q4.gguf", hw8, q4_elora, lora_paths=["/m/ad.gguf"])
    assert p8_el.args[p8_el.args.index("--moe-strategy") + 1] == "offload"
    assert "--lora" in p8_el.args

    p24 = plan_serve("/m/q4.gguf", hw24, q4)
    assert p24.args[p24.args.index("--moe-strategy") + 1] == "fused"
    assert "--ple-backend" not in p24.args
    assert "--embed-weights" not in p24.args

    ink = ModelSummary("inkling2_loop", 17.6, 14.5, 2.3, 0.0, has_nextn_mtp=False, has_expert_lora=False)
    pi8 = plan_serve("/m/ink.gguf", hw8, ink, preset="exact")
    assert pi8.args[pi8.args.index("--moe-strategy") + 1] == "hybrid"
    assert "--kv-cache-dtype" not in pi8.args  # exact preset stays genuinely lossless (bf16 KV)
    pi8_fast = plan_serve("/m/ink.gguf", hw8, ink, preset="fast")
    assert "--kv-cache-dtype" in pi8_fast.args
    pi24 = plan_serve("/m/ink.gguf", hw24, ink)
    assert pi24.args[pi24.args.index("--moe-strategy") + 1] == "fused"


def test_openai_model_name_lora_routing_and_radix_isolation():
    """Verify standard OpenAI model: '<adapter-name>' routing and adapter-isolated radix keys."""
    from types import SimpleNamespace
    from freetoken.core import SamplingParams
    from freetoken.scheduler.cache import CacheManager
    from freetoken.server.openai_api import _with_lora

    state = SimpleNamespace(
        config=SimpleNamespace(
            lora_paths=("/tmp/a.gguf", "/tmp/b.gguf"),
            lora_names=("qwen4-sft", "inkling-sft"),
            lora_init_without_apply=False,
        )
    )
    sp_a = _with_lora(SimpleNamespace(model="qwen4-sft"), SamplingParams(), state)
    assert sp_a.lora == ((0, 1.0),)
    sp_b = _with_lora(SimpleNamespace(model="inkling-sft"), SamplingParams(), state)
    assert sp_b.lora == ((1, 1.0),)
    sp_base = _with_lora(SimpleNamespace(model="base"), SamplingParams(), state)
    assert sp_base.lora == ()

    # Adapter-isolated radix keys: same tokens with different LoRA configs must diverge at position 0
    cm = CacheManager.__new__(CacheManager)
    cm.radix_lookahead = False
    cm._lora_tags = {}
    ids = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    k_base = cm._keys(ids, 4, lora=())
    k_a1 = cm._keys(ids, 4, lora=((0, 1.0),))
    k_a2 = cm._keys(ids, 4, lora=((0, 1.0),))
    # Msgpack deserializes nested tuples as list-of-lists over ZMQ between FrontendAPI and Scheduler
    k_a3 = cm._keys(ids, 4, lora=[[0, 1.0]])
    k_b = cm._keys(ids, 4, lora=((1, 1.0),))
    assert torch.equal(k_a1, k_a2)
    assert torch.equal(k_a1, k_a3)
    assert int(k_a1[0]) != int(k_base[0]) and int(k_a1[0]) != int(k_b[0])
    assert int(k_a1[0]) < 0 and int(k_b[0]) < 0

    # Merged gate_up expert scales on both NVFP4 and requantized non-NVFP4 (e.g. Inkling 2 Mini UD-Q3_K_XL)
    from freetoken.layers.quantization.ggml_types import NVFP4, has_expert_scales

    assert has_expert_scales({
        "blk.0.ffn_gate_up_exps.weight": 17,  # IQ2_XS
        "blk.0.ffn_gate_up_exps.scale": 0,    # F32
        "blk.0.ffn_down_exps.weight": NVFP4,
        "blk.0.ffn_down_exps.scale": 0,
    }) is True


# ---------------------------------------------------------------------------
# 2. Inkling 2 Mini GGUF loader + dense & routed-expert LoRA verification
# ---------------------------------------------------------------------------

def _make_inkling2_gguf_drel16(path: Path, seed: int = 17) -> dict:
    """Create a valid ``inkling2_loop`` GGUF matching upstream Triton kernel constraints (d_rel=16, head_dim=64)."""
    rng = np.random.default_rng(seed)
    n_layers = 6
    block_size = 2
    loop_start, loop_end, loop_count = 2, 4, 3
    H = 128
    n_heads = 4
    n_kv_heads = 2
    head_dim = 64
    d_rel = 16
    rel_extent = 32
    conv_k = 4
    gate_rank = 16
    n_experts = 8
    top_k = 2
    inter = 64
    vocab = 128
    unpadded_vocab = 96
    swa_pattern = [True, False, True, False, True, False]

    kv = {
        "block_count": n_layers,
        "embedding_length": H,
        "context_length": 256,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "attention.sliding_window_pattern": swa_pattern,
        "attention.head_count": n_heads,
        "attention.head_count_kv": n_kv_heads,
        "attention.key_length": head_dim,
        "attention.value_length": head_dim,
        "attention.sliding_window": 16,
        "attention.relative_length": d_rel,
        "attention.relative_extent": rel_extent,
        "attention.log_scale_floor": 8,
        "attention.log_scale_alpha": 0.2,
        "attention.qk_clip": 10.0,
        "attention.relative_clip": 5.0,
        "shortconv.l_cache": conv_k,
        "loop.start": loop_start,
        "loop.end": loop_end,
        "loop.count": loop_count,
        "loop.gate_rank": gate_rank,
        "attn_res.block_size": block_size,
        "expert_count": n_experts,
        "expert_used_count": top_k,
        "expert_feed_forward_length": inter,
        "activation.situ_beta": 4.0,
        "activation.situ_linear_beta": 25.0,
        "expert_weights_scale": 1.5,
        "vocab_size_unpadded": unpadded_vocab,
        "final_logit_softcapping": 30.0,
    }
    tensors: dict[str, tuple[int, tuple[int, ...], bytes]] = {}

    def add_f32(name: str, shape: tuple[int, ...], scale: float = 0.08):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        tensors[name] = (F32, tuple(reversed(shape)), arr.tobytes())

    def add_q8(name: str, shape: tuple[int, ...], scale: float = 0.08):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        q = quants.quantize(arr, GGMLQuantizationType.Q8_0)
        tensors[name] = (Q8_0, tuple(reversed(shape)), q.tobytes())

    add_q8("token_embd.weight", (vocab, H), 0.15)
    add_f32("token_embd_norm.weight", (H,), 0.1)
    add_q8("output.weight", (vocab, H), 0.1)
    add_f32("output_norm.weight", (H,), 0.1)
    add_f32("output_res_query.weight", (1, H), 0.1)

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    for l in range(n_layers):
        blk = f"blk.{l}"
        is_swa = swa_pattern[l]
        if l > 0:
            add_f32(f"{blk}.attn_res_query.weight", (1 if is_swa else 3, H))
        add_f32(f"{blk}.ffn_res_query.weight", (1, H))
        if is_swa:
            add_f32(f"{blk}.attn_norm.weight", (H,))
        else:
            for k in "qkv":
                add_f32(f"{blk}.attn_{k}_inp_norm.weight", (H,))
        add_f32(f"{blk}.ffn_norm.weight", (H,))
        add_f32(f"{blk}.attn_post_conv.weight", (H, conv_k), 0.2)
        add_f32(f"{blk}.ffn_post_conv.weight", (H, conv_k), 0.2)
        add_q8(f"{blk}.attn_q.weight", (q_dim, H))
        add_q8(f"{blk}.attn_k.weight", (kv_dim, H))
        add_q8(f"{blk}.attn_v.weight", (kv_dim, H))
        add_q8(f"{blk}.attn_output.weight", (H, q_dim))
        add_q8(f"{blk}.attn_rel.weight", (n_heads * d_rel, H))
        add_q8(f"{blk}.attn_gate.weight", (q_dim, H))
        add_f32(f"{blk}.attn_sink_proj.weight", (n_heads, H))
        if not is_swa:
            add_f32(f"{blk}.attn_k_conv_proj.weight", (n_kv_heads * conv_k, H))
            add_f32(f"{blk}.attn_v_conv_proj.weight", (n_kv_heads * conv_k, H))
        add_f32(f"{blk}.attn_q_clip.weight", (n_heads, head_dim), 0.2)
        add_f32(f"{blk}.attn_rel_clip.weight", (n_heads, d_rel), 0.2)
        add_f32(f"{blk}.attn_rel_bias.weight", (16 if is_swa else rel_extent, d_rel), 0.1)
        add_f32(f"{blk}.attn_k_conv.weight", (kv_dim, conv_k), 0.2)
        add_f32(f"{blk}.attn_v_conv.weight", (kv_dim, conv_k), 0.2)
        add_f32(f"{blk}.ffn_gate_inp.weight", (n_experts, H), 0.2)
        add_f32(f"{blk}.exp_probs_b.bias", (n_experts,), 0.05)
        add_q8(f"{blk}.ffn_gate_up_exps.weight", (n_experts, 2 * inter, H), 0.08)
        add_q8(f"{blk}.ffn_down_exps.weight", (n_experts, H, inter), 0.08)
        if loop_start <= l < loop_end:
            add_f32(f"{blk}.loop_msg_query.weight", (4, H))
            for gk in ("q", "k", "v", "ffn"):
                add_f32(f"{blk}.loop_{gk}_ctrl_down.weight", (gate_rank, 2 * H))
                add_f32(f"{blk}.loop_{gk}_ctrl_forget.weight", (H, gate_rank))
                add_f32(f"{blk}.loop_{gk}_ctrl_gain.weight", (H, gate_rank))

    _write_gguf(path, "inkling2_loop", kv, tensors)
    return dict(n_layers=n_layers, H=H, q_dim=q_dim, kv_dim=kv_dim, n_heads=n_heads, d_rel=d_rel, n_experts=n_experts, inter=inter)


def _write_lora_gguf(path: Path, arch: str, alpha: float, tensors: dict[str, np.ndarray]) -> None:
    packed = {
        name: (F32, tuple(reversed(arr.shape)), np.ascontiguousarray(arr.astype(np.float32)).tobytes())
        for name, arr in tensors.items()
    }
    _write_gguf(
        path,
        arch,
        {"general.type": "adapter", "adapter.type": "lora", "adapter.lora.alpha": float(alpha)},
        packed,
        raw_keys=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_inkling2_gguf_load_and_lora_dense_and_expert(tmp_path: Path):
    """Verify Inkling 2 Mini GGUF config/weights/expert-banks load cleanly, AND dense + routed-expert LoRA
    (both full and sparse .lora_map) apply exact deltas on Inkling2Attention and GgmlMoEKernel."""
    from freetoken.models.gguf.config import build_gguf_shim
    from freetoken.models.gguf.experts import load_gguf_expert_banks
    from freetoken.models.inkling2 import Inkling2LoopForCausalLM, iter_gguf_weights, parse_gguf_config
    from freetoken.models.register import checkpoint_quant_config, get_model_spec

    _ensure_tp1()
    gguf_path = tmp_path / "ink2_mini.gguf"
    dims = _make_inkling2_gguf_drel16(gguf_path)

    # 1. Config + GGUF quantization + dense weight loading
    shim = build_gguf_shim(str(gguf_path))
    assert shim.architectures == ["Inkling2LoopGGUFForCausalLM"]
    spec = get_model_spec(shim.architectures[0])
    mcfg = dataclasses.replace(parse_gguf_config(shim), quant=checkpoint_quant_config(str(gguf_path), shim, spec))
    assert mcfg.expert_quant == "gguf"
    assert mcfg.num_layers == dims["n_layers"]

    device = torch.device("cuda")
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Inkling2LoopForCausalLM(mcfg)
        sd = {k: v.to(device) for k, v in iter_gguf_weights(str(gguf_path), device, include_moe_experts=False, include_non_moe=True)}
        model.load_state_dict(sd)
        banks = load_gguf_expert_banks(str(gguf_path), mcfg.num_layers, device=device)
    finally:
        torch.set_default_dtype(prev_dt)

    # 2. Build both FULL and SPARSE (.lora_map) GGUF LoRA adapters covering dense attn + routed experts
    rng = np.random.default_rng(99)
    r_dense, r_exp = 4, 4
    alpha = 8.0
    scale = alpha / r_dense
    H, qo, rel_dim, E, I = dims["H"], dims["q_dim"], dims["n_heads"] * dims["d_rel"], dims["n_experts"], dims["inter"]

    Aq = rng.standard_normal((r_dense, H)).astype(np.float32) * 0.2
    Bq = rng.standard_normal((qo, r_dense)).astype(np.float32) * 0.2
    Ar = rng.standard_normal((r_dense, H)).astype(np.float32) * 0.2
    Br = rng.standard_normal((rel_dim, r_dense)).astype(np.float32) * 0.2
    Ag = rng.standard_normal((r_dense, H)).astype(np.float32) * 0.2
    Bg = rng.standard_normal((qo, r_dense)).astype(np.float32) * 0.2
    Ao = rng.standard_normal((r_dense, qo)).astype(np.float32) * 0.2
    Bo = rng.standard_normal((H, r_dense)).astype(np.float32) * 0.2

    chosen = [1, 4]
    A_gu_k = rng.standard_normal((len(chosen), r_exp, H)).astype(np.float32) * 0.2
    B_gu_k = rng.standard_normal((len(chosen), 2 * I, r_exp)).astype(np.float32) * 0.2
    A_d_k = rng.standard_normal((len(chosen), r_exp, I)).astype(np.float32) * 0.2
    B_d_k = rng.standard_normal((len(chosen), H, r_exp)).astype(np.float32) * 0.2

    full_A_gu = np.zeros((E, r_exp, H), dtype=np.float32)
    full_B_gu = np.zeros((E, 2 * I, r_exp), dtype=np.float32)
    full_A_d = np.zeros((E, r_exp, I), dtype=np.float32)
    full_B_d = np.zeros((E, H, r_exp), dtype=np.float32)
    for j, e in enumerate(chosen):
        full_A_gu[e], full_B_gu[e] = A_gu_k[j], B_gu_k[j]
        full_A_d[e], full_B_d[e] = A_d_k[j], B_d_k[j]

    emap = np.zeros((E, 2), dtype=np.float32)
    emap[:, 0], emap[:, 1] = len(chosen), 1.0
    for j, e in enumerate(chosen):
        emap[e, 0], emap[e, 1] = j, 0.0

    base_dense = {
        "blk.0.attn_q.weight.lora_a": Aq, "blk.0.attn_q.weight.lora_b": Bq,
        "blk.0.attn_rel.weight.lora_a": Ar, "blk.0.attn_rel.weight.lora_b": Br,
        "blk.0.attn_gate.weight.lora_a": Ag, "blk.0.attn_gate.weight.lora_b": Bg,
        "blk.0.attn_output.weight.lora_a": Ao, "blk.0.attn_output.weight.lora_b": Bo,
    }
    full_lora_path = tmp_path / "ink_lora_full.gguf"
    _write_lora_gguf(full_lora_path, "inkling2_loop", alpha, {
        **base_dense,
        "blk.0.ffn_gate_up_exps.weight.lora_a": full_A_gu,
        "blk.0.ffn_gate_up_exps.weight.lora_b": full_B_gu,
        "blk.0.ffn_down_exps.weight.lora_a": full_A_d,
        "blk.0.ffn_down_exps.weight.lora_b": full_B_d,
    })
    sparse_lora_path = tmp_path / "ink_lora_sparse.gguf"
    _write_lora_gguf(sparse_lora_path, "inkling2_loop", alpha, {
        **base_dense,
        "blk.0.ffn_gate_up_exps.weight.lora_a": np.concatenate([A_gu_k, np.zeros((2, r_exp, H), np.float32)]),
        "blk.0.ffn_gate_up_exps.weight.lora_b": np.concatenate([B_gu_k, np.zeros((2, 2 * I, r_exp), np.float32)]),
        "blk.0.ffn_gate_up_exps.weight.lora_map": emap,
        "blk.0.ffn_down_exps.weight.lora_a": np.concatenate([A_d_k, np.zeros((2, r_exp, I), np.float32)]),
        "blk.0.ffn_down_exps.weight.lora_b": np.concatenate([B_d_k, np.zeros((2, H, r_exp), np.float32)]),
        "blk.0.ffn_down_exps.weight.lora_map": emap,
    })

    # 3. Verify dense q_side & o_proj LoRA + routed-expert LoRA (full vs sparse + zero-scale base parity)
    from freetoken.layers.quantization import ExpertView

    L0 = model.model.layers.op_list[0]
    eview0 = ExpertView({"gate_up": banks.sources["gate_up"][0], "down": banks.sources["down"][0]})
    x = torch.randn(4, H, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        q_base = L0.self_attn.q_side.forward(x).clone()
        ids = torch.tensor([[1, 4], [0, 3], [4, 0], [1, 2]], dtype=torch.int32, device=device)
        wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3], [0.8, 0.2]], dtype=torch.float32, device=device)
        moe_base = L0.mlp.experts.quant_method.apply(
            x, wts, ids, eview0,
            layer=L0.mlp.experts, is_prefill=False,
        ).clone()

    outputs = {}
    try:
        for tag, lp in (("full", full_lora_path), ("sparse", sparse_lora_path)):
            st = ft_lora.load_adapters(model, mcfg, [str(lp)], device, max_rows=64, dtype=torch.bfloat16)
            assert st.has_expert_lora is True
            st.scales[:4, 0] = torch.tensor([scale, 0.0, scale, 0.5 * scale], device=device)
            with torch.no_grad():
                q_ad = L0.self_attn.q_side.forward(x)
                assert torch.equal(q_ad[1], q_base[1])
                want_dq = scale * ((x[0:1].float() @ torch.from_numpy(Aq).to(device).t()) @ torch.from_numpy(Bq).to(device).t())
                got_dq = (q_ad[0:1, :qo] - q_base[0:1, :qo]).float()
                assert (got_dq - want_dq).norm() / want_dq.norm() < 2e-2

                L0.mlp.experts._cur_expert_ids = ids
                try:
                    moe_ad = L0.mlp.experts.quant_method.apply(
                        x, wts, ids, eview0,
                        layer=L0.mlp.experts, is_prefill=False,
                    )
                finally:
                    L0.mlp.experts._cur_expert_ids = None
                assert torch.equal(moe_ad[1], moe_base[1])
                assert (moe_ad[0] - moe_base[0]).abs().max().item() > 1e-3
                outputs[tag] = (q_ad.clone(), moe_ad.clone())

        assert torch.equal(outputs["full"][0], outputs["sparse"][0])
        assert torch.equal(outputs["full"][1], outputs["sparse"][1])
    finally:
        ft_lora.STATE = None


# ---------------------------------------------------------------------------
# 3. Qwen4-35B LoRA mapping & real-GGUF adapter verification
# ---------------------------------------------------------------------------

QWEN4_GGUF = os.environ.get(
    "RUSKIN_QWEN4_GGUF",
    os.path.expanduser("~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
)


@pytest.mark.skipif(not torch.cuda.is_available() or not os.path.exists(QWEN4_GGUF), reason="requires CUDA and local Qwen4 GGUF")
def test_qwen4_lora_plan_and_load_real_gguf(tmp_path: Path):
    """Verify Qwen4-35B GGUF LoRA loading (GDN attn_qkv_gate with untile, ssm_out, QSA, PLE, shared MoE,
    and routed-expert sparse LoRA) directly on the real Qwen4-35B model architecture."""
    from freetoken.layers.rotary import set_rope_device
    from freetoken.models.gguf.config import build_gguf_shim
    from freetoken.models.qwen4_exp import Qwen4ExpForCausalLM, parse_gguf_config
    from freetoken.models.register import checkpoint_quant_config, get_model_spec

    _ensure_tp1()
    set_rope_device(torch.device("cuda"))
    shim = build_gguf_shim(QWEN4_GGUF)
    spec = get_model_spec(shim.architectures[0])
    mcfg = dataclasses.replace(parse_gguf_config(shim), quant=checkpoint_quant_config(QWEN4_GGUF, shim, spec))

    with torch.device("meta"):
        model = Qwen4ExpForCausalLM(mcfg)

    rng = np.random.default_rng(7)
    r = 4
    H = mcfg.hidden_size
    g = mcfg.linear_attention_group()
    qkvz_out = 2 * g.num_key_heads * g.key_head_dim + 2 * g.num_value_heads * g.value_head_dim
    v_dim = g.num_value_heads * g.value_head_dim
    q_dim = 2 * mcfg.num_qo_heads * mcfg.head_dim
    kv_dim = mcfg.num_kv_heads * mcfg.head_dim
    ple_in = mcfg.qwen4_args.ple_embed_dim
    stream = mcfg.qwen4_args.hc_count * H
    I = mcfg.moe_intermediate_size
    E = mcfg.num_experts

    emap = np.zeros((E, 2), dtype=np.float32)
    emap[:, 0], emap[:, 1] = 2, 1.0
    emap[5, 0], emap[5, 1] = 0, 0.0
    emap[19, 0], emap[19, 1] = 1, 0.0

    ad_path = tmp_path / "qwen4_all_targets.gguf"
    _write_lora_gguf(ad_path, "qwen4exp", 16.0, {
        "blk.0.attn_qkv_gate.weight.lora_a": rng.standard_normal((r, H)),
        "blk.0.attn_qkv_gate.weight.lora_b": rng.standard_normal((qkvz_out, r)),
        "blk.0.ssm_out.weight.lora_a": rng.standard_normal((r, v_dim)),
        "blk.0.ssm_out.weight.lora_b": rng.standard_normal((H, r)),
        "blk.0.ffn_gate_shexp.weight.lora_a": rng.standard_normal((r, H)),
        "blk.0.ffn_gate_shexp.weight.lora_b": rng.standard_normal((I, r)),
        "blk.0.ffn_up_shexp.weight.lora_a": rng.standard_normal((r, H)),
        "blk.0.ffn_up_shexp.weight.lora_b": rng.standard_normal((I, r)),
        "blk.0.ffn_down_shexp.weight.lora_a": rng.standard_normal((r, I)),
        "blk.0.ffn_down_shexp.weight.lora_b": rng.standard_normal((H, r)),
        "blk.1.ple_key.weight.lora_a": rng.standard_normal((r, ple_in)),
        "blk.1.ple_key.weight.lora_b": rng.standard_normal((stream, r)),
        "blk.1.ple_value.weight.lora_a": rng.standard_normal((r, ple_in)),
        "blk.1.ple_value.weight.lora_b": rng.standard_normal((H, r)),
        "blk.3.attn_q.weight.lora_a": rng.standard_normal((r, H)),
        "blk.3.attn_q.weight.lora_b": rng.standard_normal((q_dim, r)),
        "blk.3.attn_k.weight.lora_a": rng.standard_normal((r, H)),
        "blk.3.attn_k.weight.lora_b": rng.standard_normal((kv_dim, r)),
        "blk.3.attn_v.weight.lora_a": rng.standard_normal((r, H)),
        "blk.3.attn_v.weight.lora_b": rng.standard_normal((kv_dim, r)),
        "blk.3.attn_output.weight.lora_a": rng.standard_normal((r, mcfg.num_qo_heads * mcfg.head_dim)),
        "blk.3.attn_output.weight.lora_b": rng.standard_normal((H, r)),
        "blk.3.ffn_gate_exps.weight.lora_a": rng.standard_normal((4, r, H)),
        "blk.3.ffn_gate_exps.weight.lora_b": rng.standard_normal((4, I, r)),
        "blk.3.ffn_gate_exps.weight.lora_map": emap,
        "blk.3.ffn_up_exps.weight.lora_a": rng.standard_normal((4, r, H)),
        "blk.3.ffn_up_exps.weight.lora_b": rng.standard_normal((4, I, r)),
        "blk.3.ffn_up_exps.weight.lora_map": emap,
        "blk.3.ffn_down_exps.weight.lora_a": rng.standard_normal((4, r, I)),
        "blk.3.ffn_down_exps.weight.lora_b": rng.standard_normal((4, H, r)),
        "blk.3.ffn_down_exps.weight.lora_map": emap,
    })

    device = torch.device("cuda")
    try:
        st = ft_lora.load_adapters(model, mcfg, [str(ad_path)], device, max_rows=128, dtype=torch.bfloat16)
        assert st.n == 1 and st.has_expert_lora is True
        assert hasattr(model.model.layers.op_list[0].linear_attn.in_proj_qkvz, "_lora")
        assert hasattr(model.model.layers.op_list[0].linear_attn.out_proj, "_lora")
        assert hasattr(model.model.layers.op_list[1].ple.key_proj, "_lora")
        assert hasattr(model.model.layers.op_list[1].ple.value_proj, "_lora")
        assert hasattr(model.model.layers.op_list[3].self_attn.qkv_proj, "_lora")
        assert hasattr(model.model.layers.op_list[3].mlp.experts, "_expert_lora")
        el = model.model.layers.op_list[3].mlp.experts._expert_lora
        assert el.zero_slot == 2
        assert el.emap[5].item() == 0 and el.emap[19].item() == 1 and el.emap[0].item() == 2
    finally:
        ft_lora.STATE = None


def test_spec_relax_logp_guards_stochastic_batches(monkeypatch):
    """Regression test: FREETOKEN_SPEC_RELAX_LOGP must only relax greedy rows, never all-stochastic batches."""
    from freetoken.engine.sample import BatchSamplingArgs
    from freetoken.spec import rejection

    class _FakeSampler:
        def sample_verify(self, logits, args, drafts):
            # Force target != draft so only relaxation can accept
            return torch.zeros(logits.shape[0], dtype=torch.int64, device=logits.device)

    monkeypatch.setattr(rejection, "_SPEC_RELAX_LOGP", 0.5)
    # 2 requests, k=2 drafts -> 2 * 3 = 6 rows, vocab=4; token 1 is within 0.1 logit of argmax token 0
    logits = torch.tensor([[10.0, 9.9, 0.0, 0.0]] * 6, dtype=torch.float32)
    drafts = torch.tensor([[1, 1], [1, 1]], dtype=torch.int64)

    # All-stochastic batch (temperatures set, greedy_mask=None): MUST NOT relax
    args_stoch = BatchSamplingArgs(temperatures=torch.tensor([0.7, 0.7]), greedy_mask=None)
    out_s, emit_s = rejection.reject(logits, drafts, args_stoch, _FakeSampler())
    assert emit_s.tolist() == [0, 0]
    assert out_s[:, :2].tolist() == [[0, 0], [0, 0]]

    # All-greedy batch (temperatures=None): SHOULD relax
    args_greedy = BatchSamplingArgs(temperatures=None, greedy_mask=None)
    out_g, emit_g = rejection.reject(logits, drafts, args_greedy, _FakeSampler())
    assert emit_g.tolist() == [2, 2]
    assert out_g[:, :2].tolist() == [[1, 1], [1, 1]]

    # Mixed batch (row 0 greedy, row 1 stochastic): ONLY row 0 relaxes
    args_mix = BatchSamplingArgs(temperatures=torch.tensor([1.0, 0.7]), greedy_mask=torch.tensor([True, False]))
    out_m, emit_m = rejection.reject(logits, drafts, args_mix, _FakeSampler())
    assert emit_m.tolist() == [2, 0]
    assert out_m[0, :2].tolist() == [1, 1]
    assert out_m[1, :2].tolist() == [0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_expert_lora_prefill_matches_decode_and_handles_pruned_ids():
    """Regression test: prefill slot-loop expert LoRA matches decode bmm and ignores -1 pruned ids."""
    torch.manual_seed(123)
    device = torch.device("cuda")
    T, k, H, I, r, E, K_eff = 128, 4, 64, 32, 4, 16, 3
    emap = torch.full((E,), K_eff, dtype=torch.int32, device=device)
    emap[2], emap[7], emap[11] = 0, 1, 2
    A_gu = torch.zeros(K_eff + 1, r, H, dtype=torch.bfloat16, device=device)
    B_gu = torch.zeros(K_eff + 1, 2 * I, r, dtype=torch.bfloat16, device=device)
    A_d = torch.zeros(K_eff + 1, r, I, dtype=torch.bfloat16, device=device)
    B_d = torch.zeros(K_eff + 1, H, r, dtype=torch.bfloat16, device=device)
    A_gu[:K_eff].normal_(0, 0.2)
    B_gu[:K_eff].normal_(0, 0.2)
    A_d[:K_eff].normal_(0, 0.2)
    B_d[:K_eff].normal_(0, 0.2)
    el = ft_lora._ExpertLora(emap=emap, zero_slot=K_eff, A_gu=A_gu, B_gu=B_gu, A_d=A_d, B_d=B_d, r_gu=r, r_d=r)
    st = ft_lora.LoraState(1, r, [2.0], max_rows=T, device=device, has_expert_lora=True)
    st.scales[:T, 0] = torch.linspace(0.0, 2.0, T, device=device)

    x = torch.randn(T, H, dtype=torch.bfloat16, device=device)
    inter = torch.randn(T, k, I, dtype=torch.bfloat16, device=device)
    orig_ids = torch.randint(0, E, (T, k), dtype=torch.int32, device=device)
    orig_ids[:, -1] = -1  # pruned routes

    prev_state = ft_lora.STATE
    ft_lora.STATE = st
    try:
        h_pref = torch.zeros(T, k, 2 * I, dtype=torch.bfloat16, device=device)
        h_dec = torch.zeros_like(h_pref)
        ft_lora.apply_expert_gu(el, x, h_pref, orig_ids, is_prefill=True)
        ft_lora.apply_expert_gu(el, x, h_dec, orig_ids, is_prefill=False)
        assert (h_pref.float() - h_dec.float()).abs().max().item() < 2e-2
        assert torch.all(h_pref[:, -1] == 0)

        y_pref = torch.zeros(T, k, H, dtype=torch.bfloat16, device=device)
        y_dec = torch.zeros_like(y_pref)
        ft_lora.apply_expert_down(el, inter, y_pref, orig_ids, is_prefill=True)
        ft_lora.apply_expert_down(el, inter, y_dec, orig_ids, is_prefill=False)
        assert (y_pref.float() - y_dec.float()).abs().max().item() < 2e-2
        assert torch.all(y_pref[:, -1] == 0)
    finally:
        ft_lora.STATE = prev_state


def test_ruskin_serve_extra_args_override_defaults():
    hw8 = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 30.6, 22.0)
    q4 = ModelSummary("qwen4exp", 29.8, 16.2, 2.0, 10.7, has_nextn_mtp=True, has_expert_lora=False)
    p = plan_serve("/m/q4.gguf", hw8, q4, extra_args=["--embed-weights", "gpu", "--ple-backend", "ram"])
    assert p.args[-4:] == ["--embed-weights", "gpu", "--ple-backend", "ram"]


def test_ruskin_serve_vram_tier_scaling_and_l4_summary(monkeypatch):
    monkeypatch.setattr("freetoken.ruskin_serve._has_ggml_cpu", lambda: True)
    hw8 = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 30.6, 22.0)
    hw_l4 = ServeHardware("NVIDIA L4", 22.0, 21.6, 53.0, 48.0)
    hw24 = ServeHardware("RTX 4090", 24.0, 23.4, 64.0, 56.0)
    hw80 = ServeHardware("NVIDIA A100-SXM4-80GB", 80.0, 79.0, 128.0, 110.0)
    q4 = ModelSummary("qwen4exp", 29.8, 16.2, 2.0, 10.7, has_nextn_mtp=True, has_expert_lora=False)
    ink_elora = ModelSummary("inkling2_loop", 17.6, 14.5, 2.3, 0.0, has_nextn_mtp=False, has_expert_lora=True)

    p8 = plan_serve("/m/q4.gguf", hw8, q4)
    assert p8.args[p8.args.index("--max-seq-len-override") + 1] == "16640"
    assert p8.args[p8.args.index("--max-prefill-length") + 1] == "2048"

    # 22 GiB L4 auto-selects hybrid + cache-auto + prefill-hit-d2d for Qwen4-35B
    p_l4 = plan_serve("/m/q4.gguf", hw_l4, q4, lora_paths=["qwen4-sft=/m/ad.gguf"])
    assert p_l4.args[p_l4.args.index("--moe-strategy") + 1] == "hybrid"
    assert "--moe-cache-auto" in p_l4.args
    assert "--moe-prefill-hit-d2d" in p_l4.args
    assert p_l4.args[p_l4.args.index("--max-seq-len-override") + 1] == "32768"

    # 24 GiB GPU running resident fused with routed-expert LoRA should not claim "(offload)"
    p24_el = plan_serve("/m/ink.gguf", hw24, ink_elora, lora_paths=["ink=/m/ad.gguf"])
    assert p24_el.args[p24_el.args.index("--moe-strategy") + 1] == "fused"
    assert p24_el.args[p24_el.args.index("--max-seq-len-override") + 1] == "32768"
    assert "offload" not in p24_el.summary

    # 80 GiB GPU scales context and prefill chunk size up cleanly
    p80 = plan_serve("/m/q4.gguf", hw80, q4)
    assert p80.args[p80.args.index("--moe-strategy") + 1] == "fused"
    assert p80.args[p80.args.index("--max-seq-len-override") + 1] == "65536"
    assert p80.args[p80.args.index("--max-prefill-length") + 1] == "8192"


def test_anthropic_messages_lora_routing():
    """Verify Anthropic /v1/messages routes LoRA adapters by model name or 'base'."""
    from types import SimpleNamespace
    from freetoken.server.anthropic_api import convert_anthropic_to_genspec
    from freetoken.server.anthropic_models import AnthropicMessage, AnthropicMessagesRequest

    state = SimpleNamespace(
        config=SimpleNamespace(
            lora_paths=("/tmp/a.gguf", "/tmp/b.gguf"),
            lora_names=("qwen4-sft", "inkling-sft"),
            lora_init_without_apply=False,
        )
    )
    msg = [AnthropicMessage(role="user", content="hi")]
    spec_a = convert_anthropic_to_genspec(
        AnthropicMessagesRequest(model="qwen4-sft", messages=msg, max_tokens=32),
        {},
        state=state,
    )
    assert spec_a.sampling_params.lora == ((0, 1.0),)

    spec_b = convert_anthropic_to_genspec(
        AnthropicMessagesRequest(model="inkling-sft", messages=msg, max_tokens=32),
        {},
        state=state,
    )
    assert spec_b.sampling_params.lora == ((1, 1.0),)

    spec_base = convert_anthropic_to_genspec(
        AnthropicMessagesRequest(model="base", messages=msg, max_tokens=32),
        {},
        state=state,
    )
    assert spec_base.sampling_params.lora == ()


def test_ruskin_serve_extract_gpu_arg():
    """Verify --gpu index / UUID extraction for multi-GPU hardware probing."""
    from freetoken.ruskin_serve import _extract_gpu_arg

    assert _extract_gpu_arg([]) is None
    assert _extract_gpu_arg(["--gpu", "1"]) == "1"
    assert _extract_gpu_arg(["--foo", "bar", "--gpu=GPU-9e8d7c6b"]) == "GPU-9e8d7c6b"
    assert _extract_gpu_arg(["--gpu", "0", "--gpu", "2"]) == "2"


def test_ruskin_serve_planner_maps_experts_past_ram(monkeypatch):
    """Experts larger than host RAM (Qwen3.8-Flash-Next: 46.8 GiB on a 30 GiB box) serve from the file mmap."""
    import freetoken.ruskin_serve as rs

    monkeypatch.setattr(rs, "_has_ggml_cpu", lambda: True)
    hw8 = ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 30.6, 26.0)
    qfn = ModelSummary("qwen4exp", 77.9, 46.8, 4.2, 26.8, has_nextn_mtp=False, has_expert_lora=False, unfused_expert_gb=1.0)
    p = plan_serve("/m/qfn.gguf", hw8, qfn)
    assert p.args[p.args.index("--moe-strategy") + 1] == "hybrid" and "--moe-mapped-experts" in p.args
    assert "--ple-backend" in p.args and "WARNING" not in p.summary
    # nothing fused yet: the plan still maps, and says to fuse first
    p = plan_serve("/m/qfn.gguf", hw8, dataclasses.replace(qfn, unfused_expert_gb=46.8))
    assert "--moe-mapped-experts" in p.args and "fuse_experts" in p.summary
    # experts that fit RAM keep the copied banks
    q4 = ModelSummary("qwen4exp", 29.8, 16.2, 2.0, 10.7, has_nextn_mtp=True, has_expert_lora=False)
    assert "--moe-mapped-experts" not in plan_serve("/m/q4.gguf", ServeHardware("RTX 4060 Laptop", 8.0, 7.6, 30.6, 22.0), q4).args


def test_ruskin_serve_rejects_missing_local_model_and_lora(tmp_path, capsys):
    """Nonexistent local GGUF or LoRA paths fail cleanly with exit code 1 (no silent arch=hf or raw traceback)."""
    from freetoken.ruskin_serve import inspect_model_for_serve, main as serve_main

    with pytest.raises(FileNotFoundError, match="Model path not found"):
        inspect_model_for_serve("/nonexistent/model.gguf")
    with pytest.raises(FileNotFoundError, match="LoRA adapter file not found"):
        inspect_model_for_serve("org/hf-model-id", ["sft=/nonexistent/adapter.gguf"])

    with pytest.raises(SystemExit) as ei:
        serve_main(["/nonexistent/model.gguf", "--plan"])
    assert ei.value.code == 1
    assert "Error: Model path not found" in capsys.readouterr().err


def test_ruskinfer_ctl_accepts_server_alias():
    from freetoken.control_cli import _build_parser

    ns = _build_parser("ruskinfer ctl").parse_args(["--server", "http://127.0.0.1:9000", "health"])
    assert ns.base_url == "http://127.0.0.1:9000"
    assert ns.command == "health"
