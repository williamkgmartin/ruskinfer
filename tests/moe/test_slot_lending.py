"""Expert slots that lend their memory to long prompt chunks."""

import contextlib
import subprocess
import sys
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
def test_a_new_buffer_can_be_lent_at_once():
    """Its zero-fill must not still be running: writing to unmapped memory breaks the CUDA context, so this has its own process."""
    code = f"""
import time, torch
from freetoken.kernel.lendable import PAGE, LendableBuffer
torch.zeros(1 << 20, device="cuda").fill_(1)  # loads the fill kernel, so that the next one starts immediately
torch.cuda.synchronize()
buffer = LendableBuffer({1000 * PAGE}, PAGE, torch.device("cuda"))
buffer.lend()
time.sleep(0.2)
buffer.restore()
torch.cuda.synchronize()
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]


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


@needs_gpu
@pytest.mark.parametrize("tokens", [40, 300])
def test_a_short_chunk_streams_while_slots_are_lent(tokens):
    """--max-prefill-length may be below the limit under which a prompt loads single experts into any slot."""
    source = _banks("bf16")
    layers, cache = _layers("bf16", *source, True, overlap=True, slots=SLOTS, lendable=LENT)
    plain, _ = _layers("bf16", *source, False, overlap=True, slots=SLOTS)
    cache.lend_slots()
    for l in range(len(layers)):
        x, w, ids = _inputs(tokens, l)
        got = layers[l]._prefill_routed(x.clone(), w.clone(), ids.clone())
        assert _error(got, plain[l]._prefill_routed(x.clone(), w.clone(), ids.clone())) < 0.06
    with pytest.raises(AssertionError, match="lent"):  # not a GPU fault
        layers[0]._decode_routed(*_inputs(4, 0))


@needs_gpu
def test_the_pad_behind_the_last_slot_is_zero_again():
    from freetoken.moe.offload_cache import OffloadMoeCache

    rows, tail, slots, experts = 4096, 512, 2048, 16
    sources = {"gate_up": [torch.ones(experts, 1, rows, dtype=torch.uint8).pin_memory()], "down": [torch.ones(experts, 1, rows, dtype=torch.uint8).pin_memory()]}
    cache = OffloadMoeCache(num_layers=1, num_experts=experts, cache_size=slots, device=torch.device("cuda"), lendable_slots=slots - 2 * experts)
    cache.set_bank_sources(sources, row_tail_bytes={k: [tail] for k in sources})
    cache.lend_slots()
    dirty = cache._lendable[0].restore

    def restore():
        dirty()
        cache.banks[0][1].fill_(9)  # the driver promises nothing about new memory

    cache._lendable[0].restore = restore
    cache.restore_slots()
    assert not cache.banks[0][1][slots * rows : slots * rows + tail].any()


_SERVE = """
import json, sys, torch
from freetoken.core import SamplingParams
from freetoken.engine import cache_budget
from freetoken.llm import LLM
from freetoken.scheduler.scheduler import Scheduler

model, lent = sys.argv[1], int(sys.argv[2])
cache_budget.plan_slot_lending = lambda config, free, wanted, slot, spare: (wanted, lent)  # a tiny model fits any chunk
batches = []  # (prompt tokens computed or 0, slots lent) of every batch that runs
prepare = Scheduler._prepare_batch
def record(self, batch):
    tokens = sum(r.extend_len for r in batch.reqs) if batch.is_prefill else 0
    batches.append((tokens, self.engine.moe_offload_cache.slots_lent))
    return prepare(self, batch)
Scheduler._prepare_batch = record
llm = LLM(model_path=model, dtype=torch.bfloat16, use_dummy_weight=True, max_running_req=2, moe_strategy="offload", moe_cache_size=400,
          attention_backend="qsa_sparse", cuda_graph_max_bs=2, max_extend_tokens=64, max_long_extend_tokens=128)
cache = llm.engine.moe_offload_cache
ids = torch.randint(1000, 90000, (300,), generator=torch.Generator().manual_seed(0)).tolist()
def ask(prompt, n):
    return llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True))[0]["token_ids"]
out = {"budget": llm.prefill_budget, "short": ask(ids[:20], 8)}
out["long"] = ask(ids, 12)             # 128 + 128 + 44
out["cached"] = ask(ids + [5, 6], 4)
out["last"] = ask(ids[100:], 1)        # 128 + 72, and nothing follows
out["idle_lent"] = cache.slots_lent
out["bytes"] = llm._gpu_mem_bytes() - torch.cuda.memory_reserved()
llm.rebuild_cache(num_pages=llm.engine.num_pages - 1)
out["rebuilt_lent"] = cache.slots_lent
out["again"] = ask(ids, 12)
out["batches"] = batches
json.dump(out, open(sys.argv[3], "w"))
"""


@needs_gpu
def test_a_server_lends_for_long_prompts_only(tmp_path):
    import importlib.util
    import json
    import os
    import subprocess
    import sys

    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    path = os.path.join(os.path.dirname(__file__), "..", "spec", "test_verify_contract.py")
    spec = importlib.util.spec_from_file_location("_verify_contract", path)
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    model = contract._tiny_model(str(tmp_path / "model"), "qwen4_exp")
    words = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1}, unk_token="<unk>"))
    PreTrainedTokenizerFast(tokenizer_object=words, unk_token="<unk>", eos_token="<eos>").save_pretrained(model)

    def serve(lent):
        out = tmp_path / f"{lent}.json"
        run = subprocess.run([sys.executable, "-c", _SERVE, model, str(lent), str(out)], capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stderr[-3000:]
        return json.loads(out.read_text())

    lending, plain = serve(336), serve(0)
    assert lending["budget"] == plain["budget"] == 128
    assert not any(lent for _, lent in plain["batches"]) and not plain["idle_lent"]
    assert all(lent == (tokens > 64) for tokens, lent in lending["batches"]), lending["batches"]
    computed = [tokens for tokens, _ in lending["batches"]]
    assert computed == [tokens for tokens, _ in plain["batches"]] and {0, 20, 128, 44} <= set(computed), computed
    assert lending["idle_lent"] and not lending["rebuilt_lent"] and lending["bytes"] > 0
    for key in ("short", "long", "cached", "last", "again"):
        assert lending[key] == plain[key], key
