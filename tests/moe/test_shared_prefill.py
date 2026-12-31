"""Short prompts whose missing experts the GPU and the CPU share, through the real layer."""

import pytest
import torch
from . import test_cpu_moe as cpu_moe
from . import test_cpu_moe_fp8_block as fp8_block
from .test_offload import _init_tp

from freetoken.layers.moe import OffloadMoELayer, can_share_prefill
from freetoken.layers.quantization import NoQuantConfig, QuantBackend, QuantConfig, set_quant_backend
from freetoken.moe.cpu_executor import CpuMoeExecutor
from freetoken.moe.offload_cache import OffloadMoeCache

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
L, E, H, I, K = 4, 32, 256, 128, 4


def _config(fmt):
    if fmt == "bf16":
        return NoQuantConfig()
    if fmt == "fp8_block":
        return QuantConfig.from_hf({"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}})
    if fmt == "nvfp4":
        set_quant_backend(QuantBackend.parse("moe.nvfp4=triton"))
    return QuantConfig.from_hf({"quantization_config": {"quant_method": "modelopt", "quant_algo": fmt.upper(), "ignore": ["lm_head"]}})


def _banks(fmt):
    make = {
        "bf16": cpu_moe._make_cache, "mxfp8": cpu_moe._make_mxfp8_cache, "nvfp4": cpu_moe._make_nvfp4_cache,
        "fp8_block": fp8_block._make_fp8_block_cache,
    }[fmt]
    source = make(L, E, H, I)
    return source.quant_format, {k: [t if t.is_pinned() else t.clone().pin_memory() for t in v] for k, v in source.bank_sources.items()}


def _layers(fmt, quant_format, banks, share, lora=(), overlap=False, slots=100, lendable=0):
    _init_tp()
    config = _config(fmt)
    layers = [
        OffloadMoELayer(l, E, K, H, I, decode_target="hybrid", quant_config=config, prefix=f"model.layers.{l}.mlp.experts") for l in range(L)
    ]
    cache = OffloadMoeCache(
        num_layers=L, num_experts=E, cache_size=slots, device=torch.device("cuda"), decode_target="hybrid", quant_format=quant_format,
        layout=layers[0].quant_method.layout(), prefill_overlap=overlap,
        lendable_slots=lendable,
    )
    cache.set_bank_sources(banks)
    for l in lora:
        layers[l]._expert_lora = object()  # the bf16 kernel ignores it: the output must not change
    if share and can_share_prefill(layers, cache):  # as the engine does
        cache.prefill_cpu_cost = [(0.2, 0.02)] * L
    cache.set_cpu_executor(CpuMoeExecutor(
        cache, top_k=K, activation="silu", apply_router_weight_on_input=False, num_threads=4, max_tokens=1536, device=torch.device("cuda"),
    ))
    for layer in layers:
        layer.offload_cache = cache
    return layers, cache


def _inputs(tokens, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(tokens)]).int().cuda()
    return (torch.randn(tokens, H, generator=g) * 0.1).bfloat16().cuda(), torch.rand(tokens, K, generator=g).cuda(), ids


def _error(got, want):
    assert torch.isfinite(got).all()
    return float((got.float() - want.float()).abs().max() / want.float().abs().max())


@pytest.mark.parametrize("sgl", [True, False])
@pytest.mark.parametrize("fmt", ["bf16", "nvfp4", "mxfp8", "fp8_block"])
def test_the_shared_output_is_the_gpus(monkeypatch, fmt, sgl):
    """The CPU and GPU kernels of a format differ by rounding (up to 0.06 for FP8 blocks); a lost, doubled or uninitialized
    route is an error of order 1."""
    from freetoken.kernel import backend

    if not sgl:
        monkeypatch.setattr(backend, "is_sgl_kernel_installed", lambda: False)  # an optional dependency
    elif not backend.is_sgl_kernel_installed():
        pytest.skip("sgl_kernel is not installed")
    source = _banks(fmt)
    (shared, cache), (alone, _) = (_layers(fmt, *source, share) for share in (True, False))
    assert cache.prefill_cpu_cost is not None
    submitted, submit = [], cache.cpu_executor.decode_submit
    monkeypatch.setattr(cache.cpu_executor, "decode_submit", lambda l, x, w, ids: (submitted.append(int((ids >= 0).sum())), submit(l, x, w, ids))[1])
    for i, tokens in enumerate((20, 300, 20, 300)):
        for l in range(L):
            x, w, ids = _inputs(tokens, 10 * i + l)
            junk = torch.full((tokens * K * H * 2,), 7.0, device="cuda", dtype=torch.bfloat16)
            del junk  # memory the kernels are handed next does not happen to be zero
            got = shared[l]._prefill_routed(x.clone(), w.clone(), ids.clone())
            assert _error(got, alone[l]._prefill_routed(x.clone(), w.clone(), ids.clone())) < 0.15, (tokens, l)
    assert min(submitted[:L]) > 0 and max(submitted[L : 2 * L]) > 0  # the CPU had a share at both lengths, until all was cached


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("lora", [(), (0,), (2,), (1, 3), (3,)])
def test_all_layers_of_a_prompt_load_their_experts_the_same_way(lora, overlap):
    """Expert LoRA on some layers only: were they to stream while the others load single experts, each would overwrite the
    other's slots."""
    source = _banks("bf16")
    layers, cache = _layers("bf16", *source, True, lora, overlap)
    assert (cache.prefill_cpu_cost is None) == bool(lora)
    alone, _ = _layers("bf16", *source, False)
    for i, tokens in enumerate((1000, 300, 1000, 20, 1000)):
        for l in range(L):
            x, w, ids = _inputs(tokens, 10 * i + l)
            assert _error(layers[l]._prefill_routed(x.clone(), w.clone(), ids.clone()), alone[l]._prefill_routed(x.clone(), w.clone(), ids.clone())) < 0.05
    assert int(cache.usage.max()) < 1 << 40
    held = cache.id_of_slot.tolist()
    for slot, i in enumerate(held):
        if i >= 0:
            assert torch.equal(cache.pool_bank_views(0)[0][slot].cpu(), source[1]["gate_up"][i // E][i % E]), slot


def test_only_kernels_that_skip_the_cpus_routes_share_between_formats():
    source = _banks("bf16")
    layers, cache = _layers("bf16", *source, False)
    assert can_share_prefill(layers, cache)
    cache.layer_layout = [0, 1, 0, 1]  # slot 0 may hold bytes of another format, which are no valid floats here
    assert not can_share_prefill(layers, cache)
    layers[1].expert_range = (0, 16)
    cache.layer_layout = [0] * L
    assert not can_share_prefill(layers, cache)


@pytest.mark.parametrize("where", ["copy_missing", "end_sparse_prefill", "output"])
def test_a_prompt_that_fails_waits_for_the_cpu(monkeypatch, where):
    """Otherwise the CPU's late end would pass for the end of the next step's work."""
    source = _banks("bf16")
    layers, cache = _layers("bf16", *source, True)
    alone, _ = _layers("bf16", *source, False)
    x, w, ids = _inputs(1500, 0)
    for step in range(5):
        with monkeypatch.context() as m, pytest.raises(torch.OutOfMemoryError):
            def fail(*a, **kw):
                raise torch.OutOfMemoryError("injected")

            if where == "output":
                make = torch.empty_like
                m.setattr(torch, "empty_like", lambda t, **kw: fail() if t.shape == x.shape else make(t, **kw))
            else:
                m.setattr(cache, where, fail)
            # every miss on the CPU: long enough to outlast the start of the next step
            m.setattr(cache, "prefill_cpu_cost", [(1e-3, 0.0)] * L)
            cache.reset()
            layers[0]._prefill_routed(x.clone(), w.clone(), ids.clone())
        cache.reset()  # as the scheduler does
        y, v, few = _inputs(4, step + 1)
        got = layers[1]._prefill_routed(y.clone(), v.clone(), few.clone())
        assert _error(got, alone[1]._prefill_routed(y.clone(), v.clone(), few.clone())) < 0.05, step


@pytest.mark.parametrize("where", ["copy_missing", "gemm"])
def test_a_decode_that_fails_waits_for_the_cpu(monkeypatch, where):
    source = _banks("bf16")
    layers, cache = _layers("bf16", *source, True)
    alone, _ = _layers("bf16", *source, False)
    cache.hybrid_max_fetch = 0  # every miss on the CPU
    x, w, ids = _inputs(1500, 0)

    def fail(*a, **kw):
        raise torch.OutOfMemoryError("injected")

    for step in range(5):
        cache.reset()
        with monkeypatch.context() as m, pytest.raises(torch.OutOfMemoryError):
            if where == "gemm":
                m.setattr(type(layers[0]), "_expert_gemm", fail)
            else:
                m.setattr(cache, where, fail)
            layers[0]._decode_routed(x.clone(), w.clone(), ids.clone())
        cache.reset()  # as the scheduler does
        y, v, few = _inputs(64, step + 1)
        got = layers[1]._decode_routed(y.clone(), v.clone(), few.clone())
        assert _error(got, alone[1]._prefill_routed(y.clone(), v.clone(), few.clone())) < 0.05, step
