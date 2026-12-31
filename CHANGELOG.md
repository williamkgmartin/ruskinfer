# Changelog

All notable changes to **RuskInfer** (`ruskinfer`) are documented in this file.

## [Unreleased]

## [0.2.1] - 2026-12-30

### Added
- `--kv-storage host` keeps the K/V of compressed sparse attention (Qwen4) in pinned host RAM. Each step copies the token groups it attends to into a small GPU cache, so a long context no longer displaces experts from GPU memory. The attention output is bit-identical to K/V on the GPU.
- `logprobs` on `/v1/completions` (0 to 20 alternatives) and `logprobs` / `top_logprobs` on `/v1/chat/completions`, streamed or not, also with speculative decoding. The values come from the model's raw logits, before temperature, penalties, top-k and top-p. Chat requests used to ignore the fields silently.
- Experimental multi-GPU serving for Qwen3.5 and Qwen4 GGUFs, text only, with LoRA adapters. Tested on two Tesla T4s with Qwen4-35B, and with several processes sharing one GPU.
  - `--expert-parallel-size N` splits every layer's experts over N GPUs, which compute their shares at the same time. Works with speculative decoding.
  - `--pipeline-parallel-size N` splits the layers over N GPUs, and `--pipeline-split` sets the layers per GPU. The GPUs take turns within a step. No speculative decoding yet.
  - A share of the experts that fits stays in VRAM (`--moe-strategy fused` with `--expert-parallel-size`), and the GPUs split the output head too.
  - GPUs of different sizes: `ruskin-serve` gives each experts or layers in proportion to what it can hold when that keeps every expert in VRAM. `--expert-split` sets the expert shares by hand.
- `--ple-backend cached`: the n-gram table of Qwen4 is read through the page cache and loaded into it in the background, so the kernel can take the memory back. `ruskin-serve` picks it when at least half the table fits in the RAM that the experts leave.
- `scripts/bench_multi_gpu.py` compares one GPU, split experts and split layers; `--vram-gb` holds the GPUs to a smaller card's memory, all alike or each to its own (`8,16`). `FREETOKEN_STEP_TRACE` records a kernel-level trace of decode or prefill steps.

### Changed
- New flag `--max-long-prefill-length`: prompts longer than one `--max-prefill-length` chunk run in larger chunks, on memory that the expert cache lends for as long as they are read. `ruskin-serve` sets it to 8192 on GPUs with up to 24 GB of free VRAM. With Qwen4-35B-A3B on an 8 GB RTX 4060 Laptop, time to first token falls from 9.5 to 7.0 s at 15,000 tokens and from 2.5 to 2.0 s at 4,000. Single NVIDIA GPU, `offload` or `hybrid`; ignored elsewhere.
- `ruskin-serve` defaults to a 65,536-token context, a length coding agents can work in (was 16,640 on GPUs with up to 12 GB of available VRAM and 32,768 up to 24 GB). Where the model's own limit cannot be read the old defaults stay. The default is lowered towards 16,640 where its KV cache would take more than half of the memory it shares with the expert cache, and it stays within the model's own context length. `--max-seq-len` is not subject to that limit. On prompts of 500 and 4,000 tokens, Qwen4-35B-A3B on an 8 GB RTX 4060 Laptop decodes about 8% slower at 65,536 than with the old 8,192-token reserve (about 3% at 32,768); other models were not measured.
- `ruskin-serve` serves Qwen4 with a 131,072-token context by default where the GPU has room for its KV cache, or host RAM does (`--kv-storage host`, about 2.5 GiB); otherwise the default above applies. On an RTX 4060 Laptop (8 GB) short prompts decode at 62 to 72 tok/s, and at 53 tok/s after a 100,000-token prompt.
- New engine flag `--kv-reserve-min-tokens`, which makes `--kv-reserve-tokens` such a target.
- Source checkouts compile kernels from a copy of `csrc` in `~/.cache/freetoken/kernel-src`, named after its contents, so several git worktrees share one build instead of each compiling ggml for about 3.5 minutes. An edited source still gets a new build. `FREETOKEN_DISABLE_SHARED_KERNEL_SRC=1` compiles in place, which keeps rebuilds incremental while you work on a kernel. Installed packages are unaffected.
- Short prompts load only the experts they route to with `hybrid` and `offload`, instead of streaming every expert over PCIe: up to 384 tokens (was 64), and up to 1,536 where the CPU helps (`hybrid` with a `ruskinfer bench bw` profile, no expert LoRA, no `--expert-parallel-size`). With `hybrid` the CPU also computes the missing experts that few tokens use, a prompt no longer evicts the experts its own later layers need, and the experts recent prompts used most are copied before each layer runs. On an RTX 4060 Laptop with Qwen4-35B-A3B IQ4_XS, time to first token is 0.23 s at 77 tokens (was 1.19), 0.47 s at 366 (was 1.25) and 0.65 s at 808 (was 1.30). `FREETOKEN_SPARSE_PREFILL_MAX_TOKENS` still sets the limit, and `ruskin-serve` no longer overrides the default.
- MTP with experts outside VRAM (`offload`, `hybrid`, `cpu`; not with Gemma 4's assistant) no longer spends experts on drafts that are unlikely to be accepted: rows behind a draft prefix with an estimated probability below 0.3 load and compute none. The output distribution does not change. `FREETOKEN_SPEC_MIN_CONFIDENCE=0` verifies every draft as before.
- `--preset turbo` is now labelled experimental: its KL divergence from `llama.cpp` is about 6 times that of `standard`, and that of `fast` about 3 times (Qwen4, new table in the README).
- `ruskin-serve` drafts 2 tokens per step for Qwen4 in `hybrid` (was 1) and verifies both. On an RTX 4060 Laptop decode is 4-12% faster on English text, depending on prompt length and context size, and about even on average over 14 other languages. It keeps 1 where the experts are read from disk. A third draft, or a smaller draft head (`--speculative-token-map`), is faster still on English but slower on other languages.
- `--ple-backend cached` with speculative decoding starts reading the next token's n-gram rows while the drafts are computed.
- Prompts of Qwen4 with `--ple-backend disk` or `cached` read the n-gram table in the background while the first layers run.
- On one GPU the page cache of a GGUF's weights is dropped once they are loaded, which leaves more of it to the n-gram table. A restart reads the weights from disk again.
- Turing GPUs (RTX 20 series, T4): faster prefill of Qwen3.5 and Qwen4. The linear-attention state kernel uses 8 warps there, and sparse attention over short contexts runs as dense fp32 products with a mask. A T4 reads a 1,659-token prompt at about 980 tok/s with Qwen4-35B-A3B IQ4_XS. Newer GPUs run the same code as before.
- `ruskin-serve` fetches missing experts instead of computing them on the CPU (`--moe-strategy offload`) when several GPUs cache a fifth of them or more, and when there are fewer than 6 CPU threads per GPU.
- Each server process releases the parsed GGUF header after start-up, about 0.8 GiB of RAM per process for Qwen4-35B.

### Fixed
- An out-of-memory error while the CPU computes experts can no longer leave its result to the next step.
- Reading a GGUF file no longer creates an object per vocabulary entry and merge. For Qwen4 that saves about 790 MB of RAM and several seconds of start-up in each server process.
- `ruskin-serve` now reserves KV cache for the whole context it announces. It announced 16,640 tokens or more but kept room for 8,192, so longer prompts were refused with `prompt is too long`. The reserve takes expert-cache slots; `--kv-reserve-tokens 8192` gives the old split.
- The VRAM kept free for prefill counts Qwen4's four residual streams and fp16's extra buffers. Turing GPUs with 10 to 12 GB of VRAM free ran out on prompts of several thousand tokens, failed that request and continued with a smaller cache.
- A KV reserve above 8,192 tokens that does not fit next to the smallest expert cache now shrinks, with a warning, instead of stopping the start-up.
- `/v1/models` and `/v1/stats` report the longest request (prompt + output) the engine accepts, also after a cache rebuild, instead of the configured ceiling.
- Gated delta rule prefill (Qwen3.5, Qwen4) keeps its intermediates in fp32 and sums the gates in fp64, instead of rounding them to the model's 16-bit dtype. The relative error of the recurrent state goes from 4e-3 to 2e-7 (bf16, 4096 tokens). Outputs change slightly. The kernel takes 2.9x as long and a third more scratch memory; Qwen4-35B-A3B on an 8 GB GPU gets its first token under 1% later.
- ggml quantized matmuls no longer return inf when the sum of 32 neighbouring activations exceeds 65504 (Q4_0, Q4_1, Q5_0, Q5_1; Q2_K, Q4_K and Q5_K at larger batches). Results for ordinary activations change by rounding at most.
- RMS norm, L2 norm, gated RMS norm and the shared-expert gate accept an empty batch.
- Swish and GELU no longer return 0 for very negative gates (GELU below about -13) where the product with the other half is still a normal number, nor NaN where that product overflows.
- MoE routers with renormalised weights no longer shrink them when all selected scores are tiny (sum below about 1e-12).
- A short prompt no longer waits for the expert-cache kernel to compile: prefill makes the same caching decisions without it (DeepSeek-V4's own short-prompt path still uses the kernel). With an empty kernel cache, the first prompt (34 tokens) took 2.6 instead of 27.2 s on the same laptop, one run each; other kernels still compile on first use.
- Sparse attention of Qwen4 failed on Turing GPUs with more shared memory requested than they have.
- With `--expert-parallel-size` or `--pipeline-parallel-size`, a GPU that runs out of memory stops the server with an error. Recovering alone would leave the GPUs out of step.
- The general attention kernels asked for up to 128 KB of shared memory on Turing GPUs, which have 64 KB: prefill failed at head sizes of 128 and more (e.g. Gemma), and so did speculative decoding with a quantized KV cache at 384 and more.
- `--ple-backend disk` and `cached` hung on Turing GPUs when a captured graph held more than about 6000 kernels. Qwen4-35B, with about 2800, was not affected.
- In a container, `ruskin-serve` counted reclaimable page cache as used memory and planned for too little RAM.

## [0.2.0] - 2026-12-23

### Added
- DSpark speculative decoding for Inkling 2 Mini from the `mtp.safetensors` sidecar: found next to the GGUF and on by default when the model fits in VRAM, opt-in with `--mtp` or `--spec-draft-model` otherwise.
- Zero-copy `--moe-mapped-experts` for GGUFs that store `ffn_gate_exps` / `ffn_up_exps` separately: the bf16 and gguf CPU kernels, locked fetch and mapped LRU read both halves in place (`_cpu_moe.supports_split_gate_up()`; a stale build fails with a rebuild hint). Mapped experts also serve `--moe-strategy offload` with routed-expert LoRA, fetching rows through pinned staging.
- Native-Linux page-locked RAM backstop: pinning stops at total RAM (cgroup-clamped) less `FREETOKEN_PIN_RESERVE_GB` (default 4) and LoRA tensors; layers past it stay pageable on the CPU executor. `FREETOKEN_PIN_BUDGET_GB=<GiB>|unlimited` overrides it. `FREETOKEN_PIN_PRESSURE_GUARD` (`warn` by default, `1` to stop pinning, `0` off) watches memory PSI while pinning.
- `ruskin-serve` counts LoRA adapter size in its host-RAM planning.

### Changed
- **`--preset exact` is now `--preset standard`** in `ruskin-serve`. The quantized kernels are ggml's: they round activations to int8 inside each matrix product, as llama.cpp does, so "exact" and "lossless" promised too much. Nothing changes in the computation, and `exact` still works as an alias.
- GGUF expert banks fill with chunked O_DIRECT reads (pread + `POSIX_FADV_DONTNEED` fallback) instead of the reader's mmap, so experts no longer sit in the page cache and in the banks at once. Loading Inkling 2 Mini (11.4 GiB of experts) in a 26 GB unit: peak memory 25.9 → 20.2 GB, no swap, bank fill ~4x faster.
- LoRA adapters stream one module/layer at a time straight into the serving dtype on the device (no bulk fp32 host staging), and the adapter files' page cache is dropped after loading.

### Fixed
- `ruskin-serve` in a virtual environment that holds CUDA 13 runtime wheels but no `nvcc` no longer hides the system's CUDA toolkit from FlashInfer, which failed at start-up with `nvcc: not found`.

## [0.1.1] - 2026-12-20

### Fixed
- Unpinned yanked `apache-tvm-ffi==0.1.13.post3` to `apache-tvm-ffi>=0.1.16,<0.2` in `ruskinfer`, `freetoken-kernel-cache`, CI, and manylinux release builds so `uv pip install ruskinfer` / `pip install ruskinfer` resolves cleanly.
- Published GitHub Release `v0.1.1` with `kernels-manifest.json` and prebuilt `cu12`/`cu13` kernel cache bundles alongside PyPI runtime wheels.

### Added
- Sparse expert LoRA `ruskin.lora_map.version` compatibility check and README Known Limitations section (landed on `main` after `0.1.0`).

## [0.1.0] - 2026-12-12

### Added
- **Hardware-aware serving CLI (`ruskin-serve` / `ruskinfer serve`)**: auto-detects GPU VRAM, host RAM (full cgroup v2/v1 hierarchy for Docker, Kubernetes, and `systemd-run`), and GGUF model layout to choose optimal `fused` / `hybrid` / `offload` / mapped-LRU strategy, context length (`--max-seq-len`), PLE RAM cache sizing, and `--preset {exact,fast,turbo}` inference profiles.
- **Zero-copy mapped expert LRU & `fuse_experts`**: serves models larger than host RAM (e.g., 78 GiB Qwen3.8-Flash-Next on an 8 GB VRAM / 32 GB RAM laptop) directly from file mmap with expert-granular LRU (`--moe-mapped-experts`), sparse prefill, and OOM recovery.
- **Native GGUF LoRA serving (dense + routed experts)**:
  - **Qwen4-35B-A3B (`qwen4exp`)**: GDN (`attn_qkv_gate`, `ssm_out`), QSA (`attn_{q,k,v,output}`), PLE (`ple_{key,value}`), shared expert (`ffn_*_shexp`), and routed experts (`ffn_*_exps`).
  - **Inkling 2 Mini (`inkling2_loop`)**: attention (`attn_{q,k,v,output,rel,gate}`) and routed experts (`ffn_gate_up_exps`, `ffn_down_exps`).
  - **Qwen3.5 / 3.6 / 3-Next / 3-MoE**: dense GDN/attention, shared expert, and routed experts.
  - Full and `--sparse-experts` (`.lora_map`) adapter compaction for CUDA-graph-safe decode.
  - OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic (`/v1/messages`) adapter routing via `"model": "<adapter-name>"` / `"model": "base"`, plus per-request `"lora"` mixing and adapter-isolated radix prefix caching.
- **Inkling 2 Mini GGUF loader (`inkling2_loop`)**: merged `ffn_gate_up_exps` + optional NVFP4 `.scale` tensors and `inkling2` tokenizer.
- **Qwen4-35B-A3B performance & compatibility**: parallel GGUF expert loader, 2-way `RowStore` PLE hot-row RAM cache, sparse short-prompt prefill, native `blk.40` MTP speculative decoding, `sm_89` shared-memory guard, and `Q4_K`/`Q5_K` `dm` scaling fix.
- **Broader GPU & CUDA support**: Turing (`sm_75`) automatic FP16 fallback, CUDA 12.x build/JIT compatibility, and `RUSKIN_NATIVE_ARCH=1` single-host fast builds.
- **OSS release hygiene**: Apache-2.0 `NOTICE` and `THIRD_PARTY_LICENSES`, `SECURITY.md`, `CONTRIBUTING.md`, GitHub Actions CPU test CI (Python 3.11–3.13), and issue/PR templates.
