"""Expert slots that lend their memory to long prompt chunks."""

import contextlib
from types import SimpleNamespace

import pytest
import torch
from .test_shared_prefill import E, _banks, _error, _inputs, _layers

from freetoken.engine.cache_budget import plan_slot_lending, prefill_activation_reserve_bytes
from freetoken.kernel import lendable
from freetoken.kernel.lendable import PAGE, LendableBuffer, lending_works
from freetoken.scheduler.scheduler import Scheduler

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available() or not lending_works(torch.device("cuda")), reason="needs CUDA memory remapping")
SLOTS, LENT = 400, 300  # enough for whole pages of each bank


@needs_gpu
def test_a_lent_tail_frees_memory_and_returns_at_its_address():
    device = torch.device("cuda")
    buffer = LendableBuffer(65 * PAGE, PAGE + 1, device)
    head, tail = buffer.tensor[: 2 * PAGE], buffer.tensor[2 * PAGE :]
    assert buffer.lendable_bytes == 63 * PAGE and not buffer.tensor.any()
    head.fill_(7)
    out = torch.zeros(2, dtype=torch.int64, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out[0], out[1] = head.sum(), tail.sum()
    torch.cuda.synchronize()
    before, address = torch.cuda.mem_get_info()[0], buffer.tensor.data_ptr()
    buffer.lend()
    assert buffer.lent and torch.cuda.mem_get_info()[0] - before == 63 * PAGE
    buffer.lend()
    buffer.restore()
    buffer.restore()
    assert not buffer.lent and buffer.tensor.data_ptr() == address and torch.cuda.mem_get_info()[0] == before
    tail.fill_(1)
    graph.replay()
    assert out.tolist() == [7 * 2 * PAGE, 63 * PAGE]
    buffer.lend()
    buffer.free()
    buffer.free()
    assert torch.cuda.mem_get_info()[0] - before == 65 * PAGE


@needs_gpu
@pytest.mark.parametrize("fmt", ["bf16", "nvfp4"])
def test_long_prompts_and_decode_are_right_around_a_loan(fmt):
    source = _banks(fmt)
    layers, cache = _layers(fmt, *source, False, overlap=True, slots=SLOTS, lendable=LENT)
    plain, _ = _layers(fmt, *source, False, overlap=True, slots=SLOTS)
    assert cache.can_lend and not cache.slots_lent
    first = SLOTS - LENT

    def same(run, tokens, seed):
        for l in range(len(layers)):
            x, w, ids = _inputs(tokens, seed + l)
            got = getattr(layers[l], run)(x.clone(), w.clone(), ids.clone())
            assert _error(got, getattr(plain[l], run)(x.clone(), w.clone(), ids.clone())) < 0.06, (run, l)

    for round_ in range(3):
        same("_prefill_routed", 300, 10 * round_)  # loads every expert, into the last slots too
        same("_decode_routed", 8, 10 * round_ + 5)
        torch.cuda.synchronize()
        assert (cache.slot_for_id >= first).any()
        cache.lend_slots()
        assert cache.slots_lent and not (cache.slot_for_id >= first).any() and (cache.id_of_slot[first:] == -1).all()
        kept = cache.slot_for_id.flatten()
        held = (kept >= 0).nonzero().flatten()
        assert (cache.id_of_slot[kept[held].long()] == held).all()  # both tables still agree
        same("_prefill_routed", 2000, 10 * round_ + 7)  # past every short-prompt limit: streams the layers
        cache.restore_slots()
        assert not cache.slots_lent


@needs_gpu
def test_a_loan_that_cannot_be_returned_can_be_retried(monkeypatch):
    layers, cache = _layers("bf16", *_banks("bf16"), False, slots=SLOTS, lendable=LENT)
    cache.lend_slots()
    call = lendable._call

    def full(name, *args):
        if name == "cuMemCreate":
            raise torch.OutOfMemoryError("injected")
        call(name, *args)

    with monkeypatch.context() as m, pytest.raises(torch.OutOfMemoryError):
        m.setattr(lendable, "_call", full)
        cache.restore_slots()
    assert cache.slots_lent
    cache.reset()  # what the scheduler does after an OutOfMemoryError
    cache.restore_slots()
    assert not cache.slots_lent
    layers[0]._decode_routed(*_inputs(4, 0))


@needs_gpu
def test_a_rebuild_ends_the_loan_and_keeps_two_layers_of_slots():
    layers, cache = _layers("bf16", *_banks("bf16"), False, slots=SLOTS, lendable=LENT)
    cache.lend_slots()
    cache.rebuild(LENT + 2 * E)
    assert cache.can_lend and not cache.slots_lent
    cache.rebuild(LENT + 2 * E - 1)
    assert not cache.can_lend and not cache.slots_lent
    layers[0]._decode_routed(*_inputs(4, 0))


def _scheduler(can_lend=True, lendable_slots=8, base=100, long=400, cap=None, moe=True):
    calls = []
    cache = SimpleNamespace(can_lend=can_lend, lendable_slots=lendable_slots, slots_lent=False)

    def switch(lent):
        cache.slots_lent = lent
        calls.append("lend" if lent else "restore")

    cache.lend_slots, cache.restore_slots = lambda: switch(True), lambda: switch(False)
    return SimpleNamespace(
        config=SimpleNamespace(max_extend_tokens=base, max_long_extend_tokens=long), cache_manager=SimpleNamespace(prefill_chunk_budget=cap),
        engine=SimpleNamespace(moe_offload_cache=cache if moe else None, stream=None),
    ), calls


@pytest.mark.parametrize("kwargs, tokens", [
    ({}, 400), ({"cap": 250}, 250), ({"cap": 50}, 50), ({"long": 0}, 100), ({"moe": False}, 100),
    ({"can_lend": False, "lendable_slots": 0}, 400),  # enough memory without a loan
    ({"can_lend": False}, 100),  # a rebuild left too few slots
])
def test_the_largest_chunk(kwargs, tokens):
    assert Scheduler._max_chunk(_scheduler(**kwargs)[0]) == tokens


def test_slots_are_lent_by_the_tokens_a_batch_computes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    scheduler, calls = _scheduler()

    def run(phase, *lens):
        Scheduler._lend_slots(scheduler, SimpleNamespace(is_prefill=phase == "prefill", reqs=[SimpleNamespace(extend_len=n) for n in lens]))
        return scheduler.engine.moe_offload_cache.slots_lent

    assert [run("prefill", 100), run("prefill", 60, 40), run("decode", 1)] == [False] * 3 and calls == []
    assert run("prefill", 60, 41) and run("prefill", 400) and calls == ["lend"]
    assert not run("prefill", 100) and calls == ["lend", "restore"]  # the short rest of a long prompt
    assert run("prefill", 400) and not run("verify", 4) and calls == ["lend", "restore"] * 2


def _config():
    args = SimpleNamespace(hc_count=4)
    return SimpleNamespace(
        max_extend_tokens=2048, memory_ratio=0.95, dtype=torch.bfloat16, cuda_graph_bs=None, cuda_graph_max_bs=1, max_running_req=1,
        model_config=SimpleNamespace(hidden_size=2048, moe_intermediate_size=512, num_experts=256, num_experts_per_tok=8, is_moe=True, qwen4_args=args))


def test_the_loan_covers_what_the_larger_chunk_needs():
    config, free, slot = _config(), int(7.5 * 2**30), 1_800_000
    tokens, slots = plan_slot_lending(config, free, 8192, slot, 1385)
    base = prefill_activation_reserve_bytes(config, free, 0.95)
    config.max_extend_tokens = 8192
    need = prefill_activation_reserve_bytes(config, free, 0.95) - base
    assert tokens == 8192 and need < slots * slot < need + (10 << 20)
    config.max_extend_tokens = 2048
    fewer = plan_slot_lending(config, free, 8192, slot, 400)
    assert 2048 < fewer[0] < 8192 and fewer[0] % 1024 == 0 and 0 < fewer[1] <= 400
    assert plan_slot_lending(config, free, 8192, slot, 5) == (0, 0)
    assert plan_slot_lending(config, free, 2048, slot, 1385) == (0, 0)
    assert plan_slot_lending(config, 80 << 30, 8192, slot, 1385) == (8192, 0)  # the usual headroom is enough
