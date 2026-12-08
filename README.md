# ruskin-infer

**Low-VRAM Mixture-of-Experts (MoE) inference engine with native GGUF LoRA serving (dense + routed-expert adapters) for Qwen4-35B-A3B, Inkling 2 Mini, and Qwen3.5/3.6 — scaling automatically from 8 GB laptops to 24–80 GB GPUs.**

`ruskin-infer` is a fork of [FreeToken](https://github.com/FlashML-org/FreeToken) built to pair seamlessly with [`ruskin`](https://github.com/williamkgmartin/ruskin) (the standalone low-VRAM MoE LoRA trainer):

```bash
ruskin train ... --out runs/qwen4_sft        # trains & auto-exports adapter.gguf
ruskin-serve model.gguf --lora qwen4-sft=runs/qwen4_sft/adapter.gguf
```

---

## Highlights

- **First-class daily drivers (end-to-end with `ruskin` LoRA adapters)**:
  - **Qwen4-35B-A3B (`qwen4exp`)** — GGUF trunk + 2-way `RowStore` PLE hot-row RAM cache + parallel GGUF expert loader + sparse short-prompt prefill + native `blk.40` MTP speculative decoding + full LoRA support (`attn_qkv_gate`, `ssm_out`, `attn_{q,k,v,output}`, `ple_{key,value}`, `ffn_*_shexp`, and routed experts `ffn_*_exps`).
  - **Inkling 2 Mini (`inkling2_loop`)** — native `inkling2_loop` GGUF loader (merged `ffn_gate_up_exps` + NVFP4 `.scale` + `inkling2` tokenizer) + hybrid/offload/resident MoE + INT8/FP8 per-token-head KV cache + full LoRA support (`attn_{q,k,v,output,rel,gate}` and routed experts `ffn_gate_up_exps` + `ffn_down_exps`).
- **Standard OpenAI / vLLM adapter routing + adapter-aware radix prefix caching**:
  - Pass `--lora my-adapter=runs/qwen4_sft/adapter.gguf` and select it from any stock OpenAI client or agent tool (`opencode`, `pi`, Cursor) with `"model": "my-adapter"` (and `"model": "base"` for the unadapted model). Adapters are automatically advertised in `/v1/models`.
  - Radix prefix caching stays **enabled** with `--lora` (isolated per adapter signature so repeated agent turns keep sub-second follow-up TTFT without cross-adapter contamination).
  - Power-user per-request mixing via `"lora": [{"id": 0, "scale": 1.0}]` (or `"lora": []`) is also supported while staying CUDA-graph capturable.
- **Unified preset vocabulary with `ruskin`**:
  - `--preset exact` (default) — mathematically lossless decode & verify (full BF16 KV).
  - `--preset fast` — near-lossless with exact greedy verify (enables INT8 KV on Inkling ≤ 12 GB VRAM).
  - `--preset turbo` — maximum decode tok/s (`MTP K=2`, cache bias, miss pruning).

> **Routed-expert LoRA trade-off**: Adapters trained with `--expert-lora-k` (dense or `--sparse-experts` `.lora_map`) force the GPU `offload` strategy instead of CPU+GPU `hybrid` so every routed expert receives its exact LoRA delta. This trades some decode throughput for extra task capacity compared to attention/shared-only LoRA.

---

## Verified Performance (Qwen4-35B-A3B on 8 GB RTX 4060 Laptop + 32 GB RAM)

Measured on `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, 30 GiB incl. 11.5 GB PLE shard, `ctx=16640`):

| Engine / Mode | Short TTFT | Short Decode | `ctx_4096` PP / Dec | `ctx_16384` PP / Dec |
|---|---:|---:|---:|---:|
| Tuned `llama.cpp` (`-cmoe 4200M`, lossless) | 0.50–0.55 s | 50.9 tok/s | 1,123 / 46.2 tok/s | 1,228 / 44.5 tok/s |
| **`ruskin-serve --preset exact`** (native MTP `K=1`) | **0.49–0.53 s** | **72.8 tok/s** | **1,696 / 68.7 tok/s** | **1,680 / 65.4 tok/s** |
| **`ruskin-serve --preset fast`** (exact verify) | 0.50 s | **79–80 tok/s** | **1,674 / 74.6 tok/s** | **1,657 / 77.3 tok/s** |
| **`ruskin-serve --preset turbo`** (`MTP K=2`) | 0.50 s | **80–91 tok/s** (113 peak) | **1,717 / 93.3 tok/s** | **1,707 / 82–84 tok/s** |

*Desktop GPUs with 24–32+ GB VRAM automatically run with `--moe-strategy fused` (100% GPU-resident, zero PCIe expert streaming).*

---

## Quickstart

### 1. Install

Requires **Linux** (or **WSL2**), **Python 3.11+**, **NVIDIA GPU (Turing / Ampere / Ada / Hopper / Blackwell, compute capability ≥ 7.5, 8 GB+ VRAM; Turing `sm_75` uses automatic FP16 fallback)**, and a **CUDA toolkit (`nvcc`)** matching your PyTorch CUDA major version for extension builds and first-launch custom kernel JIT compilation (~1–3 min once, cached afterward).

**CUDA 13 driver (`r580+`, including Google Colab — enables `[accel]` native kernels):**
```bash
git clone https://github.com/williamkgmartin/ruskin-infer.git
cd ruskin-infer
uv venv && source .venv/bin/activate
# Optional if system nvcc is missing or older than CUDA 13:
# uv pip install nvidia-cuda-nvcc-cu13
# Set RUSKIN_NATIVE_ARCH=1 for fast single-host builds (e.g. Colab L4: builds host CPU ISA + local GPU SM only)
RUSKIN_NATIVE_ARCH=1 uv pip install --no-build-isolation -e ".[accel]"
```

**Google Colab (CUDA 13.0 + `torch 2.14.1+cu130` + `nvcc 13.0` + `uv` preinstalled):**
```bash
git clone https://github.com/williamkgmartin/ruskin-infer.git /content/ruskin-infer
uv pip install --system -q "setuptools>=77" wheel ninja
RUSKIN_NATIVE_ARCH=1 uv pip install --system --no-build-isolation -e "/content/ruskin-infer[accel]"
# For non-resident RAM streaming (--moe-strategy hybrid), calibrate CPU vs PCIe split once per GPU/model:
ft bench bw --model /path/to/model.gguf
```

**CUDA 12.x driver (`r550–r575`, common on Windows/WSL2 and older Linux hosts — uses pure-Triton + ggml-cuda core):**
```bash
# Ensure system CUDA 12 toolkit + ninja are installed:
# sudo apt-get install -y nvidia-cuda-toolkit ninja-build
git clone https://github.com/williamkgmartin/ruskin-infer.git
cd ruskin-infer
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1+cu126" "torchvision>=0.29,<0.30"
uv pip install "setuptools>=77" wheel ninja
# On Ubuntu 26.04 (gcc 15), pass CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13 for nvcc 12.4
RUSKIN_NATIVE_ARCH=1 uv pip install --no-build-isolation --no-sources -e .
```
*(Co-installs cleanly in the same environment as `ruskin`, so `ruskin serve` works directly.)*

### 2. Inspect the auto-tuned serving plan

```bash
ruskin-serve /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --plan
ruskin-serve /path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf --lora inkling-sft=runs/inkling2/adapter_sparse.gguf --plan
```

### 3. Serve with OpenAI-compatible API

```bash
# Qwen4-35B-A3B (lossless exact preset + native blk.40 MTP + named LoRA adapter)
ruskin-serve /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --lora qwen4-sft=/path/to/runs/qwen4_sft/adapter.gguf \
  --port 8000

# Inkling 2 Mini with sparse routed-expert LoRA adapter
ruskin-serve /path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --lora inkling-sft=/path/to/runs/inkling2/adapter_sparse.gguf \
  --preset fast \
  --port 8000
```

### 4. Query via standard OpenAI `model` name (or per-request `lora`)

```bash
# Works with any stock OpenAI client / agent tool (routes to adapter "qwen4-sft")
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-sft",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# Use "model": "base" to query the exact unadapted base model in the same server
```

---

## Documentation & Testing

- [LoRA Serving Guide](docs/LORA.md) — dense + routed-expert adapters, sparse `.lora_map` format, per-request mixing, and supported modules per architecture.

```bash
pytest -v tests/test_ruskin_infer.py
```

## License

Apache-2.0 (inherited from upstream [FreeToken](https://github.com/FlashML-org/FreeToken)) — see [LICENSE](LICENSE).
