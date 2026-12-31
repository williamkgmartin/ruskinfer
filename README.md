<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/williamkgmartin/ruskinfer/main/docs/assets/ruskinfer-logo-dark.svg">
    <img alt="RuskInfer" src="https://raw.githubusercontent.com/williamkgmartin/ruskinfer/main/docs/assets/ruskinfer-logo-light.svg" height="110">
  </picture>
</h1>

**Low-VRAM Mixture-of-Experts (MoE) inference engine with native GGUF LoRA serving (dense and routed-expert adapters) for Qwen4-35B-A3B, Inkling 2 Mini, and Qwen3.5/3.6 — scaling automatically from 6–8 GB laptops to 24–80 GB GPUs.**

**RuskInfer** (`ruskinfer`) is a fork of [FreeToken](https://github.com/FlashML-org/FreeToken) built as the companion serving runtime for **[Ruskin](https://github.com/williamkgmartin/ruskin)** (`ruskin`):

```bash
ruskin train ... --out runs/qwen4_sft        # trains & auto-exports adapter.gguf
ruskin-serve model.gguf --lora qwen4-sft=runs/qwen4_sft/adapter.gguf --lora-init-without-apply
```

> **Scope**: RuskInfer is built to serve Ruskin GGUF LoRA adapters (dense and sparse routed-expert) and run Qwen4 and Inkling 2 on 6–24+ GB consumer GPUs. For general-purpose MoE serving without Ruskin LoRA support, see upstream [FreeToken](https://github.com/FlashML-org/FreeToken).
>
> **Supported models**: `qwen4exp` (Qwen4-35B-A3B, Qwen3.8-Flash-Next), `inkling2_loop` (Inkling 2 Mini), `qwen35moe` (Qwen3.5/3.6 MoE), `qwen3next`, and `qwen3moe`. The other architectures in the codebase (Gemma-4, GLM, DeepSeek-V4, MiniMax, gpt-oss, Llama/Mistral, Qwen dense/VL, and others) are inherited from upstream FreeToken and are **not yet supported** in RuskInfer: they may load, but they are untested here and issues with them may be closed. See [docs/models.md](docs/models.md).

---

## Quickstart

### 1. Install

Requires **Linux** (or **WSL2**), **Python 3.11+**, and an **NVIDIA GPU (Turing `sm_75` through Blackwell `sm_120`, 6–8 GB+ VRAM; Turing `sm_75` uses FP16 fallback)**. Prebuilt runtime wheels and CUDA 12 / CUDA 13 kernel bundles require **no `nvcc` and no local compile**.

*(The package exposes the `ruskin-serve` and `ruskinfer` CLI entrypoints on top of the forked `freetoken` Python package, and co-installs in the same environment as `ruskin` via `pip install "ruskin[serve]"`.)*

**CUDA 13 driver (`r580+`, including Google Colab — recommended):**
```bash
pip install ruskinfer
```

`pip install ruskinfer` is the complete server. The optional extra `pip install "ruskinfer[accel]"` adds `flashinfer` and `sglang-kernel`, which replace some of RuskInfer's own kernels: attention in models with ordinary full attention, norms, activations, rotary embedding and sampling. Qwen4's sparse attention does not use them. You need it for `--attention-backend fi`, `fa` or `trtllm`, and for NVFP4 models on Blackwell GPUs' native FP4 path. It is not a CUDA compiler, and a source build needs one (see below).

**WSL2 / older Linux (`r550–r575`, CUDA 12.x drivers):**
```bash
# Install CUDA 12.6 PyTorch first, then the same ruskinfer PyPI wheel:
uv pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1+cu126" "torchvision>=0.29,<0.30"
uv pip install ruskinfer
# Already ran `pip install ruskinfer` and hit a driver mismatch? Run:
ruskinfer doctor --fix-cuda
```
RuskInfer's runtime wheel is CUDA-major-agnostic (no hard `libcudart.so.N` link) and automatically fetches matching SHA-256-verified `cu12` or `cu13` prebuilt kernels on first launch (cached in `~/.cache/ruskinfer/kernels/`). For offline or Docker builds, pre-warm with `ruskinfer cache fetch`. On WSL2, `ruskin-serve` also auto-enables `--moe-cpu-layers auto` to handle WSL2's ~50% pinned-memory cap.

**Google Colab (L4 or Free-Tier T4 — CUDA 13.0 + `torch 2.14.1+cu130` preinstalled):**
```bash
uv pip install --system -q ruskinfer
ruskinfer doctor
# For RAM-streamed hybrid serving, calibrate CPU vs. PCIe split once per GPU/model:
ruskinfer bench bw --model /path/to/model.gguf
```

<details>
<summary>Build from source (development / custom CUDA toolkits)</summary>

**CUDA 13 driver (`r580+`):**
```bash
git clone https://github.com/williamkgmartin/ruskinfer.git
cd ruskinfer
uv venv && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu130 "torch>=2.14,<2.15"
uv pip install "setuptools>=77" wheel ninja
# If system nvcc is absent or older than 13.x (`nvcc --version`), install the matching 13.0 pip toolkit:
uv pip install "nvidia-cuda-nvcc==13.0.*" "nvidia-nvvm==13.0.*" "nvidia-cuda-crt==13.0.*" "nvidia-cuda-cccl==13.0.*"
RUSKIN_NATIVE_ARCH=1 uv pip install --no-build-isolation -e ".[accel]"
```

**CUDA 12.x driver (`r550–r575`):**
```bash
git clone https://github.com/williamkgmartin/ruskinfer.git
cd ruskinfer
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1+cu126" "torchvision>=0.29,<0.30"
uv pip install "setuptools>=77" wheel ninja
RUSKIN_NATIVE_ARCH=1 uv pip install --no-build-isolation -e .
```

To force local `nvcc` kernel JIT instead of prebuilt bundles, set `FREETOKEN_DISABLE_KERNEL_CACHE=1`.
</details>

### 2. Inspect the serving plan

```bash
ruskin-serve /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --plan
ruskin-serve /path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf --lora inkling-sft=runs/inkling2/adapter_sparse.gguf --plan
```

### 3. Serve with OpenAI & Anthropic APIs

```bash
# Qwen4-35B-A3B (standard preset + native Multi-Token Prediction + named LoRA adapter)
ruskin-serve /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --lora qwen4-sft=/path/to/runs/qwen4_sft/adapter.gguf \
  --lora-init-without-apply \
  --port 8000

# Inkling 2 Mini with sparse routed-expert LoRA adapter (auto-exported by `ruskin train --expert-lora-k`)
ruskin-serve /path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --lora inkling-sft=/path/to/runs/inkling2/adapter_sparse.gguf \
  --lora-init-without-apply \
  --preset fast \
  --port 8000
```

> **Adapter activation default**: With `--lora-init-without-apply`, requests default to the unadapted base model unless they specify `"model": "<adapter-name>"` or an explicit `"lora"` field. Omitting `--lora-init-without-apply` applies all loaded adapters at scale `1.0` to requests that omit `"lora"` (matching `llama-server`).

### 4. Query by OpenAI `model` name (or per-request `lora`)

```bash
# Routes to adapter "qwen4-sft" from any standard OpenAI client or agent tool
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-sft",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# Pass "model": "base" to query the unadapted base model on the same server
```

---

## Key Capabilities

- **Native GGUF LoRA serving for Ruskin architectures** (see [docs/LORA.md](docs/LORA.md) for adapted tensor lists):
  - **Qwen4-35B-A3B & Qwen3.8-Flash-Next (`qwen4exp`)** — GGUF trunk, 2-way per-layer embedding (PLE) hot-row RAM cache, parallel GGUF expert loader, sparse short-prompt prefill, native Multi-Token Prediction (MTP) speculative decoding for both embedded `nextn` (`blk.40`) and standalone/sidecar `mtp.*` packs (via `--spec-draft-model`, `K=2`), and full dense + routed-expert LoRA support.
  - **Inkling 2 Mini (`inkling2_loop`)** — native looped GGUF loader (including NVFP4 per-expert scales and `inkling2` tokenizer), hybrid/offload/resident MoE, INT8/FP8 per-token-head KV cache, DSpark speculative decoding via the `mtp.safetensors` sidecar (auto-discovered next to the GGUF; auto-enabled on resident GPU setups, opt-in via `--mtp` or `--spec-draft-model` on hybrid/offload), and attention + routed-expert LoRA support.
  - **Qwen3.5 / 3.6 / 3-Next / 3-MoE** — full GatedDeltaNet (GDN), attention, shared expert, and routed expert LoRA support.
- **OpenAI & Anthropic adapter routing with adapter-isolated prefix caching**:
  - Pass `--lora my-adapter=runs/qwen4_sft/adapter.gguf` and select it from any OpenAI or Anthropic (`/v1/messages`) client or agent tool (`opencode`, `pi`, Claude Code, Cursor) using `"model": "my-adapter"` (or `"model": "base"`). Loaded adapters are listed in `/v1/models`.
  - Radix prefix caching stays active with `--lora` and isolates cached prefixes per adapter signature so multi-turn agent sessions retain sub-second follow-up Time-To-First-Token (TTFT).
  - Per-request mixing via `"lora": [{"id": 0, "scale": 1.0}]` (or `"lora": []`) stays CUDA-graph capturable.
- **Three serving presets**:
  - `--preset standard` (default) — every routed expert, full-precision KV cache, and speculative tokens verified against the model's own output (BF16 KV, native MTP with `K=2` drafts, `K=1` on `offload`, with experts read from disk or on several GPUs, and Inkling 2 Mini DSpark on resident GPUs when `mtp.safetensors` is present).
  - `--preset fast` — prefers experts already on the GPU (`FREETOKEN_MOE_CACHE_BIAS=0.30`) on hybrid/offload setups, which changes the output: about 3x the KL divergence of `standard` (see [Benchmarks](#benchmarks)). INT8 KV on Inkling ≤ 12 GiB VRAM.
  - `--preset turbo` (**experimental, lossy**) — a stronger cache bias (`0.50`), skipped low-weight experts and looser draft acceptance. Its KL divergence is about 6x that of `standard`, before counting the draft acceptance.

> **Routed-expert LoRA trade-off**: Adapters trained with `ruskin train --expert-lora-k` (dense or `--sparse-experts` `.lora_map`) run on the GPU `offload` strategy (or `fused` when experts fit in VRAM) so every routed expert receives its exact LoRA delta, trading some decode throughput on hybrid setups for higher task capacity.

---

## Benchmarks

### 1. Qwen4-35B-A3B — RTX 4060 Laptop (8 GB VRAM, 32 GB RAM)

Qwen4-35B-A3B (`UD-IQ4_XS`, 29.8 GiB) on held-out prompts: 44 chat prompts, 9 of about 4K tokens and 9 of about 16K. Time to first token (TTFT) and decode speed are medians over the prompts, one request at a time, December 2026, with a 32K context unless noted. The `ruskin-serve` defaults are medians over two runs; the other rows are one run each. KLD is the KL divergence from `llama.cpp` run one token at a time (lower is closer), on 6,120 positions of WikiText, measured apart from the speeds (`fast` and `turbo` with a 16K context).

| Engine | Chat TTFT / decode | 4K TTFT / decode | 16K TTFT / decode | KLD |
|---|---:|---:|---:|---:|
| `llama.cpp`, tuned, MTP¹ | 0.81 s / 65.7 tok/s | 4.34 s / 56.4 tok/s | 16.70 s / 63.0 tok/s | 0.023² |
| **`ruskin-serve`** (default: `standard`, 128K context) | **0.28 s / 77.1 tok/s** | **2.29 s / 73.0 tok/s** | **8.04 s / 70.0 tok/s** | 0.031 |
| **`ruskin-serve --max-seq-len 32768`** | **0.26 s / 83.4 tok/s** | **2.02 s / 77.7 tok/s** | **7.65 s / 77.6 tok/s** | 0.031 |
| `--max-seq-len 32768 --preset fast` | 0.27 s / 92.9 tok/s | 1.99 s / 86.4 tok/s | 7.55 s / 87.2 tok/s | 0.088 |
| `--max-seq-len 32768 --preset turbo` (experimental) | 0.26 s / 97.3 tok/s | 1.88 s / 92.0 tok/s | 7.06 s / 97.5 tok/s | 0.173³ |

¹ *`-ngl 99 -cmoe -b 2048 -ub 2048 --moe-cache-mib 2600 --moe-cache-cpu-share 0.75 --spec-type draft-mtp --spec-draft-n-max 3`, the fastest of the settings we tried on separate prompts.*
² *`llama.cpp` with batches of 512 against itself one token at a time: rounding alone, so the floor for this test.*
³ *Leaves out the looser draft acceptance, so the real difference may be larger.*

With the 128K default, the KV cache of Qwen4 stays in host RAM. A context of 65,536 or less keeps it in VRAM; 32,768 is about 8% faster here. The KLD of the default was measured at 32K.

For mostly English text, `--speculative-num-steps 3` with a smaller draft head (`--speculative-token-map`), `--memory-ratio 0.95` and `--max-seq-len 32768` reaches 91 tok/s in chat (83 without the first three) at the KLD of `standard`. It is slower than the default in many other languages.

GPUs with 24–32+ GB VRAM select `--moe-strategy fused` automatically (100% GPU-resident).

### 2. Qwen3.8-Flash-Next — RTX 4060 Laptop (model 2.7× larger than RAM)

`unsloth/Qwen3.8-Flash-Next-GGUF` (`UD-IQ3_XXS`, 77.9 GiB on disk: 46.8 GiB routed experts, 26.8 GiB PLE table) on 8 GB VRAM / 32 GB RAM under `MemoryMax=24G`. Experts stream zero-copy from the fused GGUF mmap (`--moe-mapped-experts`, selected automatically when experts exceed RAM) through an expert-granular LRU, with the PLE table on disk. Cold start, `bs=1`, `gsm8k` prompts, natural stop at ≤ 512 tokens (TPOT = Time Per Output Token):

| Configuration | Decode | Median TPOT | Mean TTFT |
|---|---:|---:|---:|
| Page cache only, whole-layer prefill copies | 2.23 tok/s | 450 ms | 59.1 s |
| **Default** (expert LRU + sparse prefill + dense pages dropped after load, 15.3 GiB budget) | **6.28 tok/s** | **161 ms** | **9.3 s** |

Most active experts stream off NVMe at this RAM ratio; 6.28 tok/s is usable for checking a Qwen3.8-Flash-Next adapter locally, while interactive serving requires higher RAM capacity.

### 3. Google Colab L4 — 22.0 GiB VRAM, 53.0 GiB RAM, Ada `sm_89` 72W

End-to-end LoRA serving with Ruskin-trained GGUF adapters (`128` output tokens, OpenAI `"model": "base"` vs. `"model": "<adapter>"` routing on the same server instance):

| Model + Adapter | Strategy | Short Prompt (`~65–72` in) | Long Prompt (`~1.8k` in) PP / Dec | Startup |
|---|---|---|---|---|
| **Inkling 2 Mini** (`UD-Q4_K_XL`, 16.4 GiB) + `inkling-sft` (39.1 MB) | `fused` (100% GPU, auto) | Base: `0.295 s` TTFT, **42.0 tok/s**<br>LoRA: `0.244 s` TTFT, **41.9 tok/s** | Base: **1,611 / 40.5 tok/s**<br>LoRA: **1,980 / 40.4 tok/s** | `88.1 s` warm *(~6.5m 1st JIT)* |
| **Qwen4-35B-A3B** (`UD-IQ4_XS`, 29.8 GiB) + `qwen4-sft` (73.7 MB)² | `hybrid` (auto) | Base: **37.1 tok/s**<br>LoRA: `0.983 s` TTFT, **40.8 tok/s** | Base: **723 / 49.4 tok/s**<br>LoRA: **2,347 / 57.0 tok/s** | `162.2 s` *(76s load + 86s JIT)* |

² *On the `hybrid` Qwen4-35B run, Base requests ran first on a cold expert/OS page cache, and LoRA requests followed immediately on the warmed cache—which accounts for the higher LoRA prefill/decode throughput. On 100% GPU-resident Inkling 2 Mini, Base and LoRA decode matched (`42.0` vs. `41.9 tok/s`), confirming near-zero LoRA decode overhead.*

- **Automatic strategy on 22 GiB L4**: `ruskin-serve` (`ruskinfer serve`) selects `hybrid` (`--moe-cache-auto --moe-prefill-hit-d2d`) for `Qwen4-35B-A3B` on 22 GiB cards and `fused` on 24–32+ GB GPUs.
- **Health polling**: When scripting startup, poll `/health` until `status == "ok"` before sending `/v1/chat/completions` requests.

---

## Known Limitations

- **Platforms.** Linux or WSL2 with an NVIDIA GPU (Turing `sm_75` through Blackwell `sm_120`). Prebuilt wheels cover x86_64 with Python 3.11–3.13; other platforms must build from source. Windows native, macOS and AMD ROCm are unsupported. PyTorch is pinned to `2.14.x`.
- **Supported models only.** Only the architectures listed under *Supported models* above are tested. The other architectures inherited from FreeToken may load, but they are untested here.
- **Models larger than RAM are slow.** When experts stream from NVMe, decode drops to single-digit tok/s (6.28 tok/s for Qwen3.8-Flash-Next on 32 GB RAM). Qwen3.5-397B cannot be served at interactive speed on an 8 GB VRAM / 32 GB RAM machine, even though Ruskin can train it there.
- **`--preset standard` matches the GGUF closely, not bit for bit.** Its KL divergence from `llama.cpp` is 0.031, where `llama.cpp` with another batch size differs from itself by 0.023. The quantized kernels are ggml's, so activations are rounded to int8 inside each matrix product, on both CPU and GPU. `fast` also biases routing toward experts already on the GPU, and `turbo` also prunes low-weight expert misses, so their outputs can differ further from the base model's.
- **Routed-expert LoRA costs decode speed on hybrid setups.** Adapters with routed-expert LoRA run on the `offload` or `fused` strategy so every expert gets its exact delta.
- **First launch is slow.** The first run downloads prebuilt kernel bundles and JIT-compiles some kernels, which can take several minutes (about 6.5 minutes on a Colab L4). Later launches reuse the cache.

---

## Documentation & Testing

- [LoRA Serving Guide](docs/LORA.md) — dense and routed-expert adapters, sparse `.lora_map` format, per-request mixing, and supported modules per architecture.
- [Supported Models](docs/models.md) — supported architectures with Ruskin GGUF LoRA, and the upstream FreeToken architectures that are not yet supported.
- [CLI Reference](docs/cli.md) — full `ruskinfer` / `ruskin-serve` flags, server tuning, and benchmarking.

```bash
pytest -v tests/test_ruskinfer.py
```

## License

Apache-2.0 (forked from upstream [FreeToken](https://github.com/FlashML-org/FreeToken)) — see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
