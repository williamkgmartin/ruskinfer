# Changelog

All notable changes to **RuskInfer** (`ruskinfer`) are documented in this file.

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
