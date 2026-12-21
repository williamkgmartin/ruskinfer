# Supported Models

**RuskInfer** (`ruskinfer`) supports the GGUF architectures in the first table below, with native **Ruskin GGUF LoRA** serving (dense and routed-expert adapters). Ruskin GGUF LoRA adapters apply to **GGUF** base checkpoints; see [docs/LORA.md](LORA.md) for adapted modules per architecture.

> **Not yet supported:** the codebase also contains model code inherited from upstream [FreeToken](https://github.com/FlashML-org/FreeToken) for many other architectures (second table below, plus direct Hugging Face checkpoints). These are **not yet supported** in RuskInfer: they may load and serve, but they are not tested here, have no Ruskin LoRA support, and bug reports for them may be closed. For these models, use upstream FreeToken.

---

## Supported GGUF Architectures

Pass a local `.gguf` file to `ruskin-serve` (for a split GGUF, pass the first shard `*-00001-of-0000N.gguf` with the remaining shards beside it):

| GGUF Architecture | Models | Ruskin GGUF LoRA Support |
|---|---|---|
| `qwen4exp` | Qwen4-35B-A3B, Qwen3.8-Flash-Next | **Yes** (dense + PLE + shared + routed experts) |
| `inkling2_loop` | Inkling 2 Mini | **Yes** (attention + routed experts) |
| `qwen35moe` | Qwen3.5 / Qwen3.6 MoE (35B, 122B, 397B) | **Yes** (GatedDeltaNet + attention + shared + routed experts) |
| `qwen3next` | Qwen3-Next-80B-A3B | **Yes** (GatedDeltaNet + attention + shared + routed experts) |
| `qwen3moe` | Qwen3-30B-A3B | **Yes** (attention + routed experts) |

## Upstream Architectures (Not Yet Supported)

Inherited from upstream FreeToken, untested in RuskInfer, base model only (no Ruskin LoRA):

| GGUF Architecture | Models |
|---|---|
| `qwen35`, `qwen3` | Qwen3.5 / 3.6 / 3.8 / 3 dense |
| `qwen3vlmoe`, `qwen3vl` | Qwen3-VL |
| `qwen2`, `llama` | Qwen2 / 2.5, Llama, Mistral |
| `gemma4` | Gemma-4 |
| `glm4moe`, `glm5-next` | GLM-4.5 / 4.6 / 4.7, GLM-5.3-Flash |
| `deepseek4`, `deepseek41` | DeepSeek-V4 / V4.1 Flash and Pro |
| `minimax-m2`, `minimax-m3` | MiniMax-M2, MiniMax-M3 |
| `muse-glimmer`, `gpt-oss`, `flint`, `ricursive` | Muse-Glimmer, gpt-oss, Flint, Ripple-65B |

---

## MoE strategies

`ruskin-serve` (`ruskinfer serve`) runs a hardware planner automatically:
- **`fused`**: Experts stay resident on GPU when VRAM holds the model (for example, Inkling 2 Mini on 22+ GiB GPUs, or Qwen4-35B on 24–32+ GiB GPUs).
- **`hybrid`**: Splits expert misses across PCIe DMA and CPU compute simultaneously. Run `ruskinfer bench bw --model <checkpoint>` once per machine and model to calibrate the split.
- **`offload`**: Experts reside in host RAM with an LRU cache on GPU; misses stream over PCIe. Selected automatically when serving routed-expert LoRA adapters (`_exps`) on non-resident GPUs.
- **Mapped LRU (`--moe-mapped-experts`)**: Selected automatically when routed experts exceed host RAM (such as 77.9 GiB Qwen3.8-Flash-Next on 32 GB RAM), streaming experts zero-copy from the GGUF mmap.

When overriding manually via `--moe-strategy {auto,fused,offload,cpu,hybrid}`, low-level `auto` resolves dense models to `fused` and MoE models to `offload`.

### Unified-memory GPUs (GB10 / DGX Spark)
On unified-memory hosts where GPU and CPU share DRAM, low-level `auto` resolves MoE models to `fused` (except DeepSeek-V4, which stays on `offload`).

### Hosts that cap pinned memory (WSL)
WSL2 caps CUDA pinned memory near half of system RAM. With `--moe-cpu-layers auto`, RuskInfer loads expert banks and pins layers from the middle out until CUDA refuses a pin, keeping remaining layers OS-locked and staging misses into a small pinned buffer. Override via `FREETOKEN_PIN_BUDGET_GB` if needed.

### Host-RAM pin ceiling (native Linux)
Expert banks are loaded with O_DIRECT reads, so a model's experts do not also sit in the page cache during load. Pinning a bank takes no extra RAM, so on native Linux the only default limit is a backstop: page-locked bytes stay below total RAM (clamped by any cgroup limit, such as a `systemd-run -p MemoryMax=` unit) minus `FREETOKEN_PIN_RESERVE_GB` (default 4) and the LoRA tensors. Layers over the ceiling stay pageable and decode on the CPU executor.

- `FREETOKEN_PIN_BUDGET_GB=<GiB>` sets the ceiling explicitly; `FREETOKEN_PIN_BUDGET_GB=unlimited` removes it.
- `FREETOKEN_PIN_PRESSURE_GUARD`: `warn` (default) logs when memory PSI `full avg10` passes `FREETOKEN_PIN_PSI_FULL_AVG10` (default 25%) while pinning; `1` stops pinning at that point (remaining layers stay pageable, or the load aborts when they cannot); `0` skips the check.

### NVLink-C2C Hosts (GH200 / GB200)
On ~450 GB/s coherent host links, set `FREETOKEN_H2D_BLOCKS_PER_BANK=32` with `--moe-strategy offload` and re-run `ruskinfer bench bw` to saturate the gather bandwidth.

---

## Model-Specific Serving Notes

- **Qwen4-35B-A3B (`qwen4exp`)**: Supports native `blk.40` Multi-Token Prediction (MTP) speculative decoding and a 2-way hot-row RAM cache for the 10.7 GiB per-layer embedding (PLE) table. On 22 GiB GPUs (Colab L4), `ruskin-serve` selects `hybrid`; on 24–32+ GiB GPUs, it selects `fused`.
- **Qwen3.8-Flash-Next (`qwen4exp`)**: The `UD-IQ3_XXS` GGUF stores a 26.8 GiB PLE table (streamed from disk when RAM is constrained) and 46.8 GiB of routed experts (served via `--moe-mapped-experts` when experts exceed host RAM).
- **Inkling 2 Mini (`inkling2_loop`)**: Runs 12 middle decoder layers three times per token (48 logical KV layers, 40 with a 1024-token sliding window). `ruskin-serve` selects `fused` automatically on 22+ GiB GPUs (about 18 GiB resident) and enables `--kv-cache-dtype int8_per_token_head` under `--preset fast` on ≤ 12 GiB GPUs (`fp8_per_token_head` / `int8_per_token_head` store 1.9× the tokens of BF16). Supports **DSpark** speculative decoding via `--spec-algo dspark --spec-draft-model <path-to-mtp.safetensors>` (auto-enabled on resident `fused` GPUs when `mtp.safetensors` sits beside the GGUF; opt-in via `--mtp` or explicit `--spec-draft-model` on `hybrid`/`offload`). Tensor parallelism (`--tp > 1`) is disabled for this architecture.
- **Multimodal GGUF input (not yet supported)**: The upstream vision families (Qwen3-VL) accept image input via a separate `llama.cpp` `mmproj-*.gguf` file placed beside the model or passed with `--mmproj` (pass `--text-model-only` to skip the vision encoder).
- **Upstream Hugging Face checkpoints (not yet supported)**: RuskInfer also inherits FreeToken's direct HF safetensors / FP8 / NVFP4 serving support (Qwen3.5/3.6/3.8, Qwen4, Inkling 2 Mini, DeepSeek-V4/V4.1, GLM-4.7/5.2/5.3, Gemma-4, gpt-oss, MiniMax-M2.5/M3, Muse-Glimmer, Flint, Ripple-65B) and optional `ruskinfer checkpoint` pre-conversion; run `scripts/checkpoint_diagnose/diagnose.py` or `scripts/gguf_check/` to inspect unfamiliar checkpoints.
