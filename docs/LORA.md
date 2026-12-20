# Serving Ruskin LoRA Adapters in RuskInfer

**RuskInfer** (`ruskinfer`) loads GGUF LoRA adapters exported by `ruskin train` / `ruskin export` directly on top of quantized GGUF base weights without merging:
- **`adapter.gguf`**: auto-exported by `ruskin train` when `--expert-lora-k 0` (attention + shared expert; also loads in mainline `llama.cpp` via `--lora`), or produced with full `[E, r, in]` expert tensors via `ruskin export <run_dir>`.
- **`adapter_sparse.gguf`**: auto-exported by `ruskin train --expert-lora-k K` (or `ruskin export <run_dir> --sparse-experts`), storing only adapted experts plus a compact `.lora_map` index for RuskInfer. The format is a Ruskin extension, versioned by the `ruskin.lora_map.version` key (files without it are version 1); RuskInfer refuses a newer version than it supports, and llama.cpp refuses `.lora_map` adapters.

---

## Supported Adapter Modules

### Qwen4-35B-A3B & Qwen3.8-Flash-Next (`qwen4exp`)
| Module Group | GGUF Adapter Tensor Names | Notes |
|---|---|---|
| GatedDeltaNet (GDN linear layers) | `blk.{i}.attn_qkv_gate`, `blk.{i}.ssm_out` | Untiles V/Z rows on load to match GDN internal layout |
| Qwen Sparse Attention (QSA full attention) | `blk.{i}.attn_{q,k,v,output}` | Applied directly on fused `qkv_proj` and `o_proj` |
| Per-Layer Embedding (L1) | `blk.1.ple_{key,value}` | Applied on `ple.key_proj` and `ple.value_proj` |
| Shared Expert | `blk.{i}.ffn_{gate,up,down}_shexp` | Applied on fused `gate_up_proj` and `down_proj` |
| Routed Experts | `blk.{i}.ffn_{gate,up,down}_exps` (+ optional `.lora_map`) | Compacted to GPU-resident active experts; applied before SiLU and after Down |

### Inkling 2 Mini (`inkling2_loop`)
| Module Group | GGUF Adapter Tensor Names | Notes |
|---|---|---|
| Attention | `blk.{i}.attn_{q,k,v,output,rel,gate}` | Applied on fused `q_side`, `k_side`, `v_side`, and `o_proj` across all 3 loop passes |
| Routed Experts | `blk.{i}.ffn_gate_up_exps`, `blk.{i}.ffn_down_exps` (+ optional `.lora_map`) | Applied before SiTU softcapped SwiGLU and after NVFP4 weight-scale-2 on Down |

### Qwen3.5 / 3.6 / 3-Next / 3-MoE
- **Qwen3.5 / 3.6 / 3-Next**: Full dense GDN (`attn_qkv`, `attn_gate`, `ssm_out`), attention (`attn_{q,k,v,output}`), shared expert (`ffn_*_shexp`), and routed expert (`ffn_*_exps`) LoRA support.
- **Qwen3-MoE (`qwen3moe`)**: Attention (`attn_{q,k,v,output}`) and routed expert (`ffn_*_exps`) LoRA support.

---

## Multi-Adapter & Per-Request Selection

Load one or more adapters at server startup:
```bash
ruskin-serve model.gguf \
  --lora adapter_code=adapter_code.gguf \
  --lora adapter_chat=adapter_chat.gguf \
  --lora-init-without-apply
```

- Adapter IDs are `0, 1, ...` in CLI flag order, and named adapters are selectable via OpenAI `"model": "adapter_code"` or `"model": "base"`.
- Without `--lora-init-without-apply`, requests that omit `"lora"` apply all loaded adapters at scale `1.0` (matching `llama-server`).
- With `--lora-init-without-apply`, requests default to the unadapted base model unless they specify `"model": "<name>"` or `"lora": [{"id": 0, "scale": 1.0}]`.
- Requests targeting different adapters (or `"lora": []`) share batches; radix prefix caching stays active and isolates cached prefixes by adapter signature.

---

## Routed-Expert LoRA Notes

- Both full (`[E, r, in]`) and sparse (`ruskin export --sparse-experts` with `.lora_map [E, 2]`) GGUF adapters compact down to only non-zero adapted experts (`K_eff + 1` rows including a zero row for CUDA-graph-safe fixed-shape decode).
- When any loaded adapter includes routed-expert LoRA (`_exps`), `ruskin-serve` selects `--moe-strategy offload` (or `fused` when experts fit in VRAM) so every routed expert executes on the GPU with its exact LoRA delta.
