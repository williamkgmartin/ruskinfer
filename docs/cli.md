# CLI reference

```
ruskinfer <command> [args]
```

| Command | Purpose |
|---|---|
| `ruskinfer serve` (alias: `ruskin-serve`) | Start the hardware-aware API server with auto-tuned MoE offload & LoRA (OpenAI `/v1/*`, Anthropic `/v1/messages`, Responses) |
| `ruskinfer shell` | Chat with a server in the terminal |
| `ruskinfer ctl` | Query and manage a running server over HTTP |
| `ruskinfer launch` | Configure and launch a coding agent against a server |
| `ruskinfer checkpoint` | Convert an HF checkpoint to the FTW fast-load format |
| `ruskinfer bench bw` | Benchmark CPU vs PCIe bandwidth to calibrate hybrid MoE decode |
| `ruskinfer bench serve` | Benchmark prefill / decode speed of a running server through its API |

`ruskinfer --version` prints the installed version (torch-free; nightly wheels carry a
`+g<sha>` build stamp, tagged releases a bare version). Every command supports
`--help`.

> **Note**: `ruskin-serve` / `ruskinfer serve` takes a positional `<model>` path plus `--preset {standard,fast,turbo}` and `--lora`, auto-tuning VRAM/MoE/context flags and forwarding any extra engine flags below to the underlying server (`python -m freetoken.server.launch`).

## ruskinfer serve / ruskin-serve

```bash
ruskin-serve <path-or-hf-id> [--lora name=adapter.gguf] [--preset standard|fast|turbo] [engine options]
# or invoke the low-level engine server directly without auto-tuning:
python -m freetoken.server.launch --model <path-or-hf-id> [options]
```

`--model` is the only required flag — dtype, attention backend, MoE backend,
MoE cache size, KV capacity, CUDA-graph sizes and the tool-call/reasoning
parsers all resolve automatically from the checkpoint and the GPU.

### Model

| Flag | Default | Meaning |
|---|---|---|
| `--model-path`, `--model` | required | Local dir, HF repo id, a `.gguf` file, or an FTW dir (auto-detected) |
| `--served-model-name` | basename of `--model` | Model id reported by `/v1/models` |
| `--hf-overrides` | — | JSON object applied to the checkpoint's config as vLLM's `--hf-overrides`: a nested config section updates key by key, any other value is replaced whole. A YaRN `rope_parameters` override serves `original_max_position_embeddings * factor` positions |

### Server & runtime

| Flag | Default | Meaning |
|---|---|---|
| `--host` | 127.0.0.1 | Bind address |
| `--port` | 8000 (`ruskin-serve` / `ruskinfer serve`), 1919 (`freetoken.server.launch`) | Bind port (client subcommands below default to `:1919`; pass `--server` / `--base-url http://127.0.0.1:8000` or start the server with `--port 1919`) |
| `--api-key` | `$FREETOKEN_API_KEY`, else off | Require the key on every route except `/health`, as `Authorization: Bearer <key>` or `x-api-key: <key>`; other requests get a 401 |
| `--gpu` | GPU 0 | GPU to run on: a UUID from `nvidia-smi -L` or an `nvidia-smi` index; see [below](#choosing-a-gpu) |
| `--expert-parallel-size`, `--ep-size` | 1 | Split every layer's experts over this many GPUs; see [below](#several-gpus) |
| `--pipeline-parallel-size`, `--pp-size` | 1 | Split the model's layers over this many GPUs; see [below](#several-gpus) |
| `--expert-split` | even | Relative share of the experts per GPU as `N,N,...`, first GPU first |
| `--pipeline-split` | even | Layers per GPU as `N,N,...`, first GPU first |
| `--max-running-requests` | 4 | Max concurrently running requests |
| `--max-output-tokens` | 32768 | Default output budget for requests that omit one |
| `--max-seq-len-override` | from checkpoint | Max sequence length |
| `--max-prefill-length` | 8192 | Chunked-prefill chunk size in tokens; with offloaded experts see [performance/prefill.md](performance/prefill.md) |
| `--max-long-prefill-length` | 0 (off) | Chunk size while more than `--max-prefill-length` prompt tokens are waiting (one long prompt or several), on memory borrowed from the expert cache ([details](performance/prefill.md#copy-bound-cut-the-pcie-time)). `ruskin-serve` sets 8192 on GPUs with up to 24 GB of free VRAM, unless you pass `--max-prefill-length` |
| `--cuda-graph-max-bs`, `--graph` | = max running requests | Max batch size captured as CUDA graphs |
| `--decode-log-interval` | 40 | Scheduler status line every N decode steps |

### Choosing a GPU

For example, a machine with an RTX 5090 and an RTX 3060 Ti:

```console
$ nvidia-smi -L
GPU 0: NVIDIA GeForce RTX 3060 Ti (UUID: GPU-2f3a9b1c-8d7e-4a05-b6c1-0e5f9a3d7b42)
GPU 1: NVIDIA GeForce RTX 5090 (UUID: GPU-9e8d7c6b-5a49-4f13-8207-c1b0a4e6d3f5)
```

```bash
ruskin-serve <model> --gpu 1             # by nvidia-smi index -- the 5090
ruskin-serve <model> --gpu GPU-9e8d7c6b  # the same card by UUID (a unique prefix is enough)
```

### Several GPUs

Experimental: tested on two Tesla T4s, with their full memory and held to 8 GB each. Both modes serve Qwen3.5 and Qwen4 GGUFs, text only, with `--lora` adapters of any kind, and cannot be combined.

**Split experts.** `--expert-parallel-size N` gives each of N GPUs an equal share of every layer's experts:

```bash
ruskin-serve <model.gguf> --expert-parallel-size 2              # the first two GPUs
ruskin-serve <model.gguf> --expert-parallel-size 2 --gpu 0,2    # pick the GPUs
```

- The GPUs compute their shares at the same time and add the results once per MoE layer, through host RAM. No NVLink, NCCL or peer-to-peer support is needed.
- Each GPU also holds its own copy of the dense weights and the KV cache, so the VRAM left for experts is what gets pooled.
- When its share fits, each GPU keeps it in VRAM (`--moe-strategy fused`). Otherwise the GPUs cache what they can and fetch the rest from RAM (`offload`); `hybrid` lets the CPU compute some of the misses, which pays only with many CPU cores per GPU and few cached experts. `ruskin-serve` chooses.
- GPUs of different sizes get even shares, unless shares in proportion to their memory keep every expert in VRAM. Set your own with `--expert-split 1,3`.
- The GPUs also split the output head, unless you load a LoRA adapter (`--lora`).
- Each process loads only its own experts into RAM, and the CPU cores are divided between them.
- Works with speculative decoding. A routed-expert adapter is loaded only on the GPU that owns the expert; other adapters are copied to every GPU. Needs `--preset standard`: the other presets route by one GPU's cache.
- To see where the exchange spends its time, set `FREETOKEN_PEER_TIMING=1` and pass `--cuda-graph-max-bs 0`: the decode log then shows the mean time per sum spent sending, waiting for the other GPU and receiving. Decoding is slower without CUDA graphs, so do not read throughput from such a run.

**Split layers.** `--pipeline-parallel-size N` gives each of N GPUs a contiguous block of the model's layers, with that block's experts, expert cache and KV:

```bash
ruskin-serve <model.gguf> --pipeline-parallel-size 2                           # the first two GPUs, half the layers each
ruskin-serve <model.gguf> --pipeline-parallel-size 2 --gpu 1,0                 # which GPU takes the first block
ruskin-serve <model.gguf> --pipeline-parallel-size 2 --pipeline-split 24,16    # more layers on the first GPU
```

- It pools VRAM, not compute: the GPUs take turns on each step. It helps when experts do not fit on one card, because fewer of them are fetched over PCIe or computed on the CPU. A model that already fits on one GPU does not get faster.
- With one request at a time it is about as fast as splitting the experts. Compare both on your machine with `scripts/bench_multi_gpu.py`.
- Activations cross between GPUs through host RAM, so no NVLink, NCCL or peer-to-peer support is needed.
- Speculative decoding is not supported yet; `ruskin-serve` turns it off.
- KV capacity and the request limit are the smallest any stage can hold. `ruskin-serve` gives cards of different sizes layers in proportion to their memory when that keeps every expert in VRAM; set your own with `--pipeline-split`.

### KV cache & memory

| Flag | Default | Meaning |
|---|---|---|
| `--memory-ratio` | 0.9 | Fraction of free VRAM the engine may use (weights + MoE cache + KV) |
| `--num-pages` / `--num-tokens` | auto | KV capacity override in pages / tokens (mutually exclusive; auto sizes from VRAM left after weights and MoE cache) |
| `--ple-backend` | disk | Where the n-gram table of Qwen4 (10.7 GiB for 35B) is read from. `pinned` locks all of it in RAM. `cached` reads it through the page cache and loads it there in the background, so the kernel can take the memory back. `disk` reads each row from disk past the page cache. `ruskin-serve` picks `cached` when at least half the table fits in RAM next to the experts |
| `--embed-weights` | gpu | Where the input token embedding tables live. `host` keeps them in pinned host RAM and each lookup reads its rows over PCIe, so their VRAM goes to the expert cache and KV. A table tied to the LM head stays on the GPU, and `host` is refused when there is no other table; Gemma-4 E2B / E4B's per-layer table is the one that moves, the way those models fit an 8 GB GPU |
| `--online-quant` | — | Convert the Linear layers and input embedding tables that the checkpoint stores in bf16 at load. `df11` compresses them losslessly to about 11 bits per weight and decodes them bit-for-bit on use: about 30% less VRAM for those weights, at the cost of a decode per use. Layers the checkpoint quantizes, the LM head, a table tied to it, vision encoders and layers whose weight the model reads directly are left as they are, and so are tables under TP > 1; refused when no layer qualifies |
| `--online-quant-modules` | all | Limit `--online-quant` to these modules: comma-separated checkpoint module names or glob patterns, e.g. `model.layers.*.self_attn,model.embed_tokens` (`model.language_model.layers.*` where the checkpoint nests the text model); a name also covers the modules under it, and one that selects no convertible layer is refused. A fused layer (`qkv_proj`) must be covered in all of its checkpoint parts |
| `--page-size` | 1 | KV page size; DSV4 forces 128, the TRTLLM backend needs 16/32/64, SWA models require 1 |
| `--cache-type` | radix | `radix` (prefix reuse; SWA/GDN-aware variants picked automatically) or `naive` |
| `--attention-backend`, `--attn` | auto | `trtllm`/`fi`/`fa`/`triton`/`dsv4_sparse`/`dsa`; `prefill,decode` pair allowed; auto picks per model + GPU |
| `--kv-cache-dtype` | auto | How K and V are stored. `auto` keeps the compute dtype. `fp8_per_token_head` (e4m3) and `int8_per_token_head` store 8 bits per element plus one fp32 scale per token and head (two per MLA latent row, for ckv and kpe), about half the KV memory. The `triton`, `qsa_sparse`, `m3_sparse` and `dsa` backends read them; `auto` picks one of these. They need `--dtype bfloat16` and no tensor parallelism. An `mtp` draft stores its KV in the same format. DeepSeek-V4 stores only `fp8_ds_mla` (window and compressed KV as e4m3 with one ue8m0 scale per 64 channels and bf16 rope, 584 B per row; indexer keys as MXFP4, 68 B) and DeepSeek-V4.1 only `nvfp4_ds_mla` (window KV as MXFP8, compressed KV as NVFP4, indexer keys as MXFP4); the names follow vLLM, and `auto` picks them on those models |

### MoE offload

See [models.md](models.md#moe-strategies) for what each strategy does, [performance/prefill.md](performance/prefill.md) for prefill speed, and [performance/decode.md](performance/decode.md) for decode speed.

| Flag | Default | Meaning |
|---|---|---|
| `--moe-strategy` | auto | `fused`/`offload`/`cpu`/`hybrid`; auto → offload; fused on unified-memory GPUs (GB10), see [models.md](models.md#unified-memory-gpus-gb10--dgx-spark). `--moe-backend` is the deprecated old spelling |
| `--quant-backend` | auto | Kernel per quantized layer type, `layer[.kind]=name` entries: `linear=marlin,moe=b12x` or `moe.nvfp4=triton`. A layer-level entry applies to every kind whose table lists the name |
| `--nvfp4-backend` | — | Deprecated: stands in for `--quant-backend moe.nvfp4=<marlin\|b12x\|triton>` (`flashinfer` means b12x); cannot be combined with `--quant-backend` |
| `--moe-cache-size` / `--moe-cache-rate` / `--moe-cache-mem` / `--moe-cache-auto` | auto | GPU expert-cache size as slots / fraction of all experts / memory such as `12GiB` / sized from free VRAM (mutually exclusive; auto is enabled by default for offload-family strategies) |
| `--moe-cache-scope` | unified | `unified`: one LRU pool of slots per expert quant (quant type and bank layout), so all MoE layers share one pool when they share a quant format; `per-layer`: each layer has its own pool. `per-layer` does not combine with `--moe-strategy cpu` or `--moe-cpu-layers` |
| `--moe-cache-split` | equal | How the pools share the slots: `equal` (in proportion to their layer counts), or `profile:<path>`: every pool keeps `top_k` slots and the rest go to the most used experts in the profile's per-layer expert counts. With `offload`, a pool smaller than the expert count lowers `--max-running-requests` to its slots / top_k |
| `--kv-storage` | gpu (`ruskin-serve`: host for a long Qwen4 context that would displace experts) | `host` keeps K/V in pinned host RAM behind a GPU cache of the token groups that decode reads. Qwen4 only, bf16, one NVIDIA GPU. See [decode](performance/decode.md#kv-in-host-ram) |
| `--kv-reserve-tokens` | 8192 (`ruskin-serve`: the context length, if larger) | KV tokens reserved before `--moe-cache-auto` fills experts, and so the longest prompt + output when experts take the rest. A reserve above 8192 that does not fit shrinks with a warning |
| `--kv-reserve-min-tokens` | off (`ruskin-serve`: 16640, unless you set the context) | Makes `--kv-reserve-tokens` a target: it is lowered, with a warning, to half of the expert + KV memory, but not below this many tokens (or 8192 if even those do not fit) |
| `--moe-cpu-threads` | physical cores | CPU worker threads for the cpu/hybrid executor |
| `--moe-cpu-layers` | all on GPU | With `offload`/`hybrid`: which MoE layers decode on CPU (`3,7,11`, a count, a fraction, or `auto`). `auto` is for hosts that cap CUDA pinned memory (Windows/WSL): it pins layers from the middle out until CUDA refuses one and OS-locks the rest (`FREETOKEN_PIN_BUDGET_GB` and FTW checkpoints lock from a size estimate instead), see [models.md](models.md#hosts-that-cap-pinned-memory-wsl); every value needs an expert format the CPU executor serves (bf16, fp8_block, mxfp8, nvfp4, mxfp4, GGUF on x86 CPUs, except gpt-oss GGUF files whose per-expert biases decode on the GPU only) |
| `--moe-hybrid-max-fetch` | auto | With `hybrid`: max experts fetched over PCIe per layer per step; rest computed on CPU |
| `--moe-locked-fetch` | auto | With `hybrid` and locked layers: share of a locked layer's misses fetched per step into its GPU slots through pinned staging. Auto takes p / (2p + c) from the `ruskinfer bench bw` row of the layer's kind (at most 1 per step without a row); 0 = locked layers decode on CPU only |
| `--moe-locked-max-fetch` | 8 | Most experts a locked layer fetches per step; sizes the staging (that many rows of the widest expert, per bank) |
| `--moe-collect-stats` | off | Log decode MoE stats with each decode log line: hit rate, and per layer-step the misses, experts fetched and experts computed on CPU, for pinned, locked and CPU-only layers |
| `--moe-prefill-hit-d2d` | off | Prefill: copy cache-hit experts device-side, stream only misses (CUDA >= 13) |
| `--disable-moe-prefill-overlap` | overlap on | Disable the two-buffer prefill copy overlap |

### Speculative decoding

| Flag | Default | Meaning |
|---|---|---|
| `--speculative-algorithm`, `--spec-algo` | off | Draft method. `mtp` drafts with the checkpoint's multi-token-prediction layer: Qwen3.5 / Qwen3.6 HF or GGUF checkpoints, and Qwen3.8-Flash-Next HF or GGUF; Gemma-4 (dense, E2B / E4B and MoE) keeps no draft in the target file and drafts from an `mtp-*.gguf` assistant sidecar (architecture `gemma4-assistant`) given with `--speculative-draft-model-path` / `--spec-draft-model`. `dflash` drafts a block of tokens per step with a DFlash 2 draft checkpoint over the target's layer outputs, for the Qwen3.5 / Qwen3.6 / Qwen3.8 family and Qwen3.8-Flash-Next: `incoai/Qwen3.8-27B-DFlash2` for Qwen3.8-27B, `incoai/Qwen3.6-35B-A3B-DFlash2` for Qwen3.6-35B-A3B, `incoai/Qwen3.8-Flash-Next-DFlash2` for Qwen3.8-Flash-Next (or its GGUF release, `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`, as BF16, Q4_K_M, Q5_K_M, Q6_K or Q8_0) |
| `--speculative-num-steps`, `--spec-num-steps` | the method's default (3 for `mtp`, the draft's `block_size` - 1 for `dflash`); `ruskin-serve` passes 2, or 1 with `offload`, with experts read from disk or with several GPUs (2 with `--preset turbo`) | Draft tokens per decode step, 1 to 8 for `mtp`; 1 to the draft's `block_size` - 1 for `dflash` |
| `--speculative-draft-model-path`, `--spec-draft-model` | the target checkpoint | Where the draft weights load from. A Qwen3.8-Flash-Next target also takes a Strata MTP pack (a GGUF that keeps the checkpoint's `mtp.*` tensors under their HF names), and a Qwen3.8-Flash-Next GGUF target needs one; a Qwen3.5 / Qwen3.6 GGUF target drafts from its own `nextn` MTP block (the block llama.cpp keeps after the last decoder layer), or from an `mtp-*.gguf` sidecar of the same model (unsloth's `MTP/` releases) given here; for `mtp`, a separate checkpoint folder is an HF-target option, read with the target's quantization config, and a GGUF target refuses a folder draft. `dflash` requires it: the DFlash 2 draft checkpoint (bf16 safetensors with its `config.json`, or a local `.gguf` from `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`, served natively at its BF16, Q4_K_M, Q5_K_M, Q6_K or Q8_0 types), whose `target_layer_ids`, hidden size and vocabulary must match the target (`num_target_layers` too, when the checkpoint records it; only the HF checkpoint does) |
| `--speculative-token-map`, `--spec-token-map` | off | `mtp` only. A file of distinct little-endian int32 token ids (`python scripts/make_token_map.py MODEL` writes one): the draft computes its logits over those LM head rows alone, from a copy made at startup whose size is logged. That VRAM comes out of the expert cache when `--moe-cache-auto` sizes it (the default for hybrid and offload without a cache size), and out of the KV cache otherwise. The target still verifies over the whole vocabulary, so the output distribution does not depend on the file, only the acceptance rate does. A tied or block-FP8 LM head is refused |

Speculative decoding needs `--tp 1` and runs without overlap scheduling; a target with sliding-window KV is served only by the Gemma-4 assistant, which reads the target's cache through a read-only view; every other target with sliding-window KV is refused at startup, and so is every target with DSV4 window-tier KV. The Gemma-4 assistant keeps no KV of its own: it reads the target's cache, so it adds nothing to the KV budget and its weights cost about 149 MiB for the E4B draft, about 425-428 MiB for the 12b and 26B-A4B Q8_0 ones. `mtp` refuses an FTW checkpoint as the draft source, since FTW drops the `mtp.*` tensors, and a Qwen3.5 / Qwen3.6 GGUF converted without its MTP layer (llama.cpp `--no-mtp`) when no `mtp-*.gguf` sidecar is given: such a trunk has no draft of its own to read, while a `--no-mtp` trunk plus a sidecar works (the trunk config's shapes, the sidecar's weights).

`dflash` keeps the draft's context in a per-request ring of the draft's sliding window (2048 positions for the released drafts) and, on a hybrid GDN target, in a window on the GDN state slots, so a prefix-cache hit restores it with the GDN snapshot; the window adds `(window + 64) x hidden` activation-dtype bytes to every GDN slot (`/v1/cache/status` counts them). A target without GDN layers needs `--cache-type naive`. DFlash v1 drafts are refused, and so is a quantized safetensors draft: the GGUF release is the quantized path. A quantized GGUF draft loads its linear weights at the file's own ggml types (Q4_K_M, Q5_K_M, Q6_K or Q8_0) and dequantizes only the selector codebooks and the K/V context copy; a BF16/F16/F32 GGUF loads floats throughout. With sampling, the drafts are drawn from the draft's own distribution over its top-16 candidates and verified by rejection sampling against the target's distribution, so the output distribution is the target's.

### API behaviour

| Flag | Default | Meaning |
|---|---|---|
| `--sampling-defaults` | model | Fill unspecified sampling params from the checkpoint's `generation_config.json` (`none` = framework defaults) |
| `--tool-call-parser` | auto | Tool-call format; auto-inferred from the model family |
| `--reasoning-parser` | auto | Splits chain-of-thought into `reasoning_content`; auto-inferred; `off` disables |
| `--enable-cache-report` | off | Report prefix-cache hits in each response's usage block |
| `--enable-timings-report` | off | Attach a llama.cpp-shaped per-request `timings` object to responses |
| `--anthropic-inline-system` | auto | Placement of late Anthropic system instructions: `auto`, `preserve`, or `fold` |

**Logprobs.** `/v1/completions` takes `logprobs` (0 to 20 alternatives per token) and `/v1/chat/completions` takes
`logprobs: true` with `top_logprobs` (0 to 20), in OpenAI's response layouts; chat entries also carry the token `id`,
as llama.cpp's do. The values are the log-softmax of the model's raw logits, before temperature, penalties, top-k and
top-p. There is one entry per generated token except the final EOS, so chat entries include reasoning and tool-call
tokens, and tokens of a matched stop string that the text leaves out. On streams a chunk carries the tokens committed
since the previous chunk, which can run ahead of its text when text is held back. For a token that holds
only part of a character, `token` is `U+FFFD` and `bytes` has its bytes (null if the vocabulary does not spell them). `echo` (prompt logprobs) is not supported.

With `--enable-timings-report` every chat completion, completion and Responses response
also carries a llama.cpp-shaped `timings` object next to `usage` (`cache_n`, `prompt_n`,
`prompt_ms`, `prompt_per_token_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`,
`predicted_per_token_ms`, `predicted_per_second`, plus `queue_ms` as a FreeToken
extension and `draft_n` / `draft_n_accepted` under speculative decoding), so frontends
like llama-swap and Open Web UI show per-request prefill/decode rates. All spans are
measured in the scheduler: `queue_ms` covers admission to the first prefill chunk,
`prompt_ms` the first chunk to the first sampled token (chunk gaps included),
`predicted_ms` the first to the last committed token; `prompt_n` counts only the
evaluated tokens and the decode rates divide by `predicted_n - 1`, as in llama.cpp. On
streams the object rides the final chunk; a multi-prompt `/v1/completions` request
reports the first prompt's spans, as llama.cpp does. `/v1/messages` never carries it
(llama.cpp emits no timings there either). A streaming chat completion, completion or
Responses request may set the llama.cpp top-level body field `"timings_per_token": true`
to carry the block with growing values on every chunk that follows an ack: text and
reasoning deltas, tool-argument fragments, and the finish chunk (or the usage chunk
with `include_usage`). Without the server flag the field is ignored.

### Image input

Experimental. Needs a checkpoint whose family registers a vision encoder ([models.md](models.md#image-input) lists them and how each one
maps the flags below); a request carrying images is rejected otherwise. Images are accepted on all three protocols (OpenAI `image_url`,
Anthropic `image` blocks, Responses `input_image`) as an http(s) URL or base64. Images inside a tool
result (an Anthropic `tool_result` block from Claude Code's Read, a Responses `function_call_output`
from Codex's view_image) are moved to the user turn that follows the tool message, as vLLM does,
because chat templates render tool messages as plain text.
`GET /v1/stats` reports what the server accepts as `model.input_modalities` (`["text"]` or `["text", "image"]`),
so a client can gate its attachment controls without reading the checkpoint config.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--text-model-only` | off | Serve a multimodal checkpoint text-only: no encoder tower is built (its VRAM goes to the KV/expert pools) and every multimodal input is rejected. Same as `--mm-disable` with every encoder kind |
| `--mm-disable` | none | Encoder towers to leave unbuilt (`vision`, `audio`); every input they would serve is rejected |
| `--mmproj` | found next to the model | GGUF models only: the llama.cpp vision tower file (`mmproj-*.gguf`), see [Image input](models.md#image-input). Without it, FreeToken takes a `*mmproj*.gguf` that fits the model (output width, tower type, image tokens) from the model file's own folder, BF16 before F32, F16 and quantized files. With none, or with files of several models it cannot tell apart, the model serves text only; a repo that keeps each quant in a subfolder and the mmproj at the top needs `--mmproj`. The log names the file it loads |
| `--mm-encoder-weights` | host | Where the encoder tower's block weights live. `host` streams them from pinned host banks two blocks at a time behind the compute, so the GPU holds two blocks instead of the whole tower; small images pay the copy time, large ones hide it behind the compute. `gpu` keeps them resident. An encoder without a block stack stays resident either way |
| `--image-min-tokens`, `--image-max-tokens` | processor defaults | Per-image token budget: the image processor resizes every image to take between these many tokens, converted to the family's own units by its processor. A family with fixed budgets honors the maximum only and refuses one below its smallest budget at start-up |
| `--mm-processor-kwargs` | none | JSON object of extra keyword arguments for the checkpoint's image processor call, for knobs the token budget does not cover; applied after the budget, so an explicit key wins |
| `--mm-embed-cache-device` | cpu | Where encoded image embeddings live between prefill chunks. `cpu` keeps them out of the VRAM budget; `cuda` skips the copy back |
| `--allowed-media-domains` | any | Comma-separated hostname allowlist for image URLs; requests for other domains are rejected with a 400. Empty allows any domain |
| `--allowed-local-media-path` | off | Directory `file://` image refs may be read from; unset rejects local files |

## ruskinfer shell

```bash
ruskinfer shell                                    # attach to a running server
ruskinfer shell --model ~/models/Qwen3.6-35B-A3B   # serve + chat in one process
```

- Attach mode talks to `--server URL` (default `http://127.0.0.1:1919`; pass `--server http://127.0.0.1:8000` for default `ruskin-serve`)
- `--api-key KEY` (default `$FREETOKEN_API_KEY`) attaches to a server started with `--api-key`; with `--model` the shell uses that server's own key
- `/help` inside the shell lists the commands (`/think`, `/cache`, `/reset`).

## ruskinfer ctl

```bash
ruskinfer ctl [--base-url http://127.0.0.1:1919] [--api-key KEY] [--timeout 10] [--json] <subcommand>
```

`--api-key` defaults to `$FREETOKEN_API_KEY`. Pass `--base-url http://127.0.0.1:8000` when targeting a default `ruskin-serve` instance.

| Subcommand | Endpoint | Purpose |
|---|---|---|
| `health` | `GET /health` | Server status, model, load progress |
| `stats` | `GET /v1/stats` | Throughput, latency, VRAM, pool occupancy, accepted input modalities |
| `generate [prompt] [--max-tokens N] [--ignore-eos]` | `POST /generate` | Raw completion smoke test (no chat template) |
| `cache` | `GET /v1/cache/status` | Cache pool table |
| `cache --moe N \| --kv N \| --mamba N \| --swa N [--wait 300]` | `POST /v1/cache/rebuild` | Live pool resizing without a restart (`k`/`m` suffixes; `--kv`/`--swa` in tokens) |
| `requests [--since N] [--limit N]` | `GET /v1/requests` | Recent request ring |

## ruskinfer launch

```bash
ruskinfer launch {claude,codex,dsh,hermes,openclaw,opencode} [options] [-- <agent args>]
```

Discovers the served model via `/v1/models`, writes the agent's provider
config, installs the agent CLI if missing, then launches it. Cloud API keys
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, …) are cleared from the child
environment so the agent cannot silently fall back to a paid endpoint.
When `/v1/stats` reports `image` among `model.input_modalities`, the written
config declares the model image-capable, which Codex, OpenCode, OpenClaw and
dsh require before their image tools and attachments send anything; Claude
Code and Hermes need no declaration.

| Flag | Meaning |
|---|---|
| `--server URL` | Server to point the agent at (default `http://127.0.0.1:1919`; pass `http://127.0.0.1:8000` for default `ruskin-serve`) |
| `--api-key KEY` | Key of a server started with `--api-key` (default `$FREETOKEN_API_KEY`). The agent gets it in its environment; Hermes and OpenClaw keep it in their config files |
| `--dry-run` | Print the planned config changes and command, touch nothing |
| `-y`, `--yes` | Approve install/config prompts |
| `--config` | Configure without launching |
| `--install-only` | Just install the agent CLI (needs no server) |
| `--force-reinstall` | Re-run the agent installer |
| `-- <args>` | Forwarded verbatim to the agent |

## ruskinfer checkpoint

```bash
ruskinfer checkpoint --model <hf_dir> --out <ftw_dir> [--dtype bfloat16] [--moe-backend offload] [--quant-backend moe.nvfp4=b12x] [--shard-gib 8] [--gpu <uuid-or-index>]
```

Converts an HF safetensors checkpoint to FTW, FreeToken's self-contained
fast-load format; point `ruskin-serve` at the output dir. MoE experts are
always packed into expert banks, which serve the fused and the offload
strategies alike (DeepSeek-V4 experts serve offload only);
`--moe-backend` is kept for compatibility. See the FTW caveats in
[models.md](models.md#notes); FTW files from older builds can be repaired with
[scripts/ftw_hotfix.py](../scripts/ftw_hotfix.py) instead of reconverting.

## ruskinfer bench bw

```bash
ruskinfer bench bw --model /path/to/model.gguf   # every MoE layer kind of a checkpoint (GGUF or HF)
ruskinfer bench bw                               # canonical geometry per expert format
ruskinfer bench bw --gpu 1                       # a specific GPU (UUID or nvidia-smi index, as for ruskin-serve)
```

Measures host-RAM vs PCIe bandwidth with the real cpu/offload MoE kernels and writes one
row per MoE layer kind, which `ruskin-serve <model> --moe-strategy hybrid --moe-hybrid-max-fetch -1` reads
to split each layer's misses.

- One profile per GPU, at `~/.cache/freetoken/benchbw/<gpu-uuid>.json`; a profile from other
  hardware or another profile version is ignored.
- A row's key is the layer's CPU format and options, expert shape, top_k and CPU worker
  threads; a layer without an exact row keeps a fetch cap of 1. Bench with the same
  `--cpu-threads` as the server's `--moe-cpu-threads`.
- Each run replaces the rows it benched and keeps the others.
- What to measure: `--model` (checkpoint paths or presets), `--dtype`, `--formats`, `--isa`.
- `--threshold` (default 2.0) sets each row's `recommended`: hybrid when CPU bandwidth beats
  PCIe by that factor.

On NVLink-C2C hosts, see [models.md](models.md#nvlink-c2c-hosts-gh200--gb200)
for `FREETOKEN_H2D_BLOCKS_PER_BANK` if `PCIe-gather` sits well below the linear H2D ceiling.

## ruskinfer bench serve

```bash
ruskin-serve <path> --enable-cache-report --enable-timings-report [options]   # in one terminal
ruskinfer bench serve --workload aime --save main.json                     # in another
```

The standard end-to-end speed number for PRs and issues. It only sends requests to a running
server (`--base-url`, default `http://127.0.0.1:1919`; pass `--base-url http://127.0.0.1:8000` for default `ruskin-serve`); how the server is launched is part of
the report. `--backend` picks the endpoint, with the names `vllm bench serve` uses: `openai`
(default) sends the raw prompt to `/v1/completions`, `openai-chat` sends it as a user message to
`/v1/chat/completions`, so the chat template applies. Without the template a reasoning model
may not stop on its own, so `aime` / `gsm8k` outputs tend to run to `--output-len`.

Launch requirements:

- `--enable-cache-report --enable-timings-report`.
- The default `--cache-type radix`. The bench flushes the prefix cache before each batch, so no
  batch reuses an earlier one; requests in the same batch can still share the chat-template
  prefix, which the hit warning reports.
- A single-GPU server: the prefix-cache flush is not supported under `--tp` > 1.
- `--moe-strategy hybrid`: run `ruskinfer bench bw --model <same checkpoint>` first. Without its row a
  layer fetches at most 1 expert per step and hybrid looks slow.
- MoE offload / hybrid: state the expert-cache size (`--moe-cache-size` or `--moe-cache-rate`).
- One server on an otherwise idle GPU. For an A/B, launch both sides with the same flags.

Workloads (`--workload`):

| Workload | Prompts | Output |
|---|---|---|
| `aime` (default) | AIME 2025 problems | natural stop, `--output-len` cap (default 2048) |
| `gsm8k` | GSM8K test questions | natural stop, `--output-len` cap (default 2048) |
| `random` | random token ids decoded to text, `--input-len` tokens (default 8192) | exactly `--output-len` tokens (default 128) |

Use `aime` / `gsm8k` for decode on MoE offload / hybrid and with speculative decoding: expert
routing and draft acceptance depend on real text. `random` suits prefill and fused MoE, and warns
on a MoE model.

- `--bs` requests are sent at once (default 1; 4 covers multi-request use). `--num-prompts`
  (default 10 x bs) prompts in dataset order, the same set on every run (AIME has 30 problems,
  so larger runs repeat them in later batches). One warmup batch runs first.
- `--ignore-eos` makes `aime` / `gsm8k` generate exactly `--output-len` tokens.
- Sampling is the checkpoint's recommendation (the server's default); `--save` records it.
- `--dataset-path` reads a local jsonl instead of the download (`problem` field for aime,
  `question` for gsm8k).
- `random` decodes token ids with the model's tokenizer, read from the server's model path
  (`/v1/models`); pass `--tokenizer` when the bench runs on another machine.

Metrics:

- Prefill and decode tok/s are the server's per-request `timings` (`prompt_per_second`,
  `predicted_per_second`, the llama.cpp definitions), averaged over requests as llama.cpp's
  speed-bench does. Prefill counts only tokens not served from the prefix cache.
- Prefill tok/s depends on the prompt length: `aime` / `gsm8k` prompts are a few hundred tokens,
  so their prefill is mostly fixed cost. Measure prefill with `random --input-len 8192` (or
  16k / 32k), and always report the input length with the number. A prompt longer than the
  server's `--max-extend-tokens` (default 8192) prefills in more than one step, so 8192 tokens
  plus the chat template (`openai-chat`) is slower per token than 8192 raw tokens.
- With speculative decoding: acceptance rate and acceptance length (tokens per verify step).

Latencies are measured at the client and follow `vllm bench serve`: TTFT, TPOT, ITL in ms,
`output_throughput`. TPOT is the decode time per token (1000 / TPOT is a decode tok/s too);
ITL is the gap between streamed chunks, whose tail shows stalls.
`--save` writes the summary, the run settings and every request's numbers as JSON.
For an A/B, run the same command against both servers and compare the two results.

