# Changelog

All notable changes to **RuskInfer** (`ruskinfer`) are documented in this file.

## [Unreleased]

### Added
- Experimental multi-GPU serving for Qwen3.5 and Qwen4 GGUFs, text only, with LoRA adapters. Tested on two Tesla T4s with Qwen4-35B, and with several processes sharing one GPU.
  - `--expert-parallel-size N` splits every layer's experts over N GPUs, which compute their shares at the same time. Works with speculative decoding.
  - `--pipeline-parallel-size N` splits the layers over N GPUs, and `--pipeline-split` sets the layers per GPU. The GPUs take turns within a step. No speculative decoding yet.
  - A share of the experts that fits stays in VRAM (`--moe-strategy fused` with `--expert-parallel-size`), and the GPUs split the output head too.
  - GPUs of different sizes: `ruskin-serve` gives each experts or layers in proportion to what it can hold when that keeps every expert in VRAM. `--expert-split` sets the expert shares by hand.
- `--ple-backend cached`: the n-gram table of Qwen4 is read through the page cache and loaded into it in the background, so the kernel can take the memory back. `ruskin-serve` picks it when at least half the table fits in the RAM that the experts leave.
- `scripts/bench_multi_gpu.py` compares one GPU, split experts and split layers; `--vram-gb` holds the GPUs to a smaller card's memory, all alike or each to its own (`8,16`). `FREETOKEN_STEP_TRACE` records a kernel-level trace of decode or prefill steps.

### Changed
- Turing GPUs (RTX 20 series, T4): prefill of Qwen3.5 and Qwen4 is about 2.6x faster. The linear-attention kernels use tile shapes that do not spill registers there, and sparse attention over short contexts runs as dense fp32 products with a mask. Newer GPUs run the same code as before.
- `ruskin-serve` fetches missing experts instead of computing them on the CPU (`--moe-strategy offload`) when several GPUs cache a fifth of them or more, and when there are fewer than 6 CPU threads per GPU.
- Each server process releases the parsed GGUF header after start-up, about 0.8 GiB of RAM per process for Qwen4-35B.

### Fixed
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
