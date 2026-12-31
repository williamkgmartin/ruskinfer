"""Log-probabilities of generated tokens: computed from the raw logits, only for the requests that asked, and mapped to the right request and row."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

from freetoken.core import Req, SamplingParams
from freetoken.engine.engine import Engine, ForwardOutput
from freetoken.engine.sample import MIN_LOGPROB, BatchSamplingArgs, Sampler
from freetoken.message import DetokenizeMsg
from freetoken.scheduler.scheduler import Scheduler
from freetoken.spec.runner import SpecRunner

VOCAB = 32
CPU = torch.device("cpu")


def _sampler(device=CPU):
    return Sampler(device=device, vocab_size=VOCAB)


def _reference(logits, tokens):
    lp = torch.log_softmax(logits.double(), dim=-1)
    return lp, lp.gather(1, tokens.unsqueeze(1)).squeeze(1)


def test_off_by_default_costs_nothing():
    args = BatchSamplingArgs(temperatures=None)
    assert SamplingParams().logprobs is None
    # logits=None: the logits are not even touched
    assert _sampler().token_logprobs(None, args, None) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width", [1, 3])
def test_rows_belong_to_the_requests_that_asked(dtype, width):
    """Requests 0 and 2 of three ask, for different counts; each gets its own rows, whether decode has one per request or a verify k+1."""
    torch.manual_seed(0)
    logits = (4 * torch.randn(3 * width, VOCAB)).to(dtype)
    tokens = torch.randint(VOCAB, (3 * width,))
    lp, chosen = _reference(logits, tokens)
    out = _sampler().token_logprobs(logits, BatchSamplingArgs(temperatures=None, logprobs={0: 2, 2: 5}), tokens, width)

    assert out.entries(1, [7]) is None
    for req, n in ((0, 2), (2, 5)):
        rows = range(req * width, (req + 1) * width)
        entries = out.entries(req, tokens[list(rows)].tolist())
        assert len(entries) == width
        for row, (token, got, top) in zip(rows, entries, strict=True):
            assert token == int(tokens[row])
            assert got == pytest.approx(float(chosen[row]), abs=1e-5)
            assert len(top) == n
            assert [p for _, p in top] == pytest.approx(lp[row].topk(n).values.tolist(), abs=1e-5)
            assert all(p == pytest.approx(float(lp[row, i]), abs=1e-5) for i, p in top)


def test_a_verify_reports_only_the_committed_rows():
    logits = torch.randn(3, VOCAB)
    out = _sampler().token_logprobs(logits, BatchSamplingArgs(temperatures=None, logprobs={0: 1}), torch.tensor([3, 4, 5]), 3)
    assert [e[0] for e in out.entries(0, [3, 4])] == [3, 4]


def test_zero_alternatives_and_masked_tokens():
    logits = torch.zeros(1, VOCAB)
    logits[0, 5] = float("-inf")
    out = _sampler().token_logprobs(logits, BatchSamplingArgs(temperatures=None, logprobs={0: 0}), torch.tensor([5]))
    assert out.entries(0, [5]) == [[5, MIN_LOGPROB, []]]  # finite, so the reply is valid JSON


def test_prepare_collects_the_requests():
    reqs = [SimpleNamespace(sampling_params=SamplingParams(logprobs=n), can_decode=True) for n in (None, 0, 4)]
    assert _sampler().prepare(SimpleNamespace(reqs=reqs)).logprobs == {1: 0, 2: 4}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_penalties_and_temperature_do_not_change_the_reported_values():
    """The values describe the model, not the sampler: a penalty that flips the greedy choice, or a temperature, leaves them alone."""
    device = torch.device("cuda")
    torch.manual_seed(3)
    logits = torch.randn(1, VOCAB, device=device)
    before = logits.clone()
    counts = torch.zeros(VOCAB, dtype=torch.int32, device=device)
    counts[logits.argmax()] = 1
    for temperatures in (None, torch.full((1,), 0.3, device=device)):
        args = BatchSamplingArgs(temperatures=temperatures, penalties=[(0, counts.clone(), 2.0, 2.0)], logprobs={0: 3})
        sampler = _sampler(device)
        token = sampler.sample(logits, args)
        out = sampler.token_logprobs(logits, args, token)
        torch.cuda.synchronize()
        _, chosen = _reference(before, token.long())
        assert out.entries(0, token.tolist())[0][1] == pytest.approx(float(chosen[0]), abs=1e-5)


def test_drain_attaches_entries_to_the_reply_of_the_right_request():
    """The verify drain cuts the entries at the committed count, which a stop can make shorter than the accepted one."""
    replies = []
    reqs = [SimpleNamespace(aborted=False, cached_len=0, table_idx=i, input_ids=torch.zeros(1), prompt_len=0,
                            sampling_params=SamplingParams(logprobs=n), commit_pending=lambda n: None,
                            stats=SimpleNamespace(stamp_token=lambda now: None, draft_n=0, draft_n_accepted=0))
            for i, n in enumerate((None, 1))]
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    logits = torch.randn(6, VOCAB)
    lp = _sampler().token_logprobs(logits, BatchSamplingArgs(temperatures=None, logprobs={1: 1}), tokens.flatten(), 3)
    output = SimpleNamespace(next_tokens_gpu=tokens, next_tokens_cpu=tokens, emitted_cpu=torch.tensor([2, 2]), logprobs=lp)

    def commit(req, toks):  # request 1 stops after two of its three tokens
        toks = toks.tolist()[: 2 if req is reqs[1] else 3]
        return SimpleNamespace(next_tokens=toks, finished=False, logprobs=None), len(toks)

    stub = SimpleNamespace(
        config=SimpleNamespace(decode_rows_per_req=3), device=CPU, token_pool=torch.zeros(2, 8, dtype=torch.int64),
        cache_manager=SimpleNamespace(rollback_tail=lambda *a: None),
        engine=SimpleNamespace(commit_verify=lambda *a: None), _commit_tokens=commit,
    )
    Scheduler._drain_verify(stub, SimpleNamespace(reqs=reqs), output, replies, set())
    assert replies[0].logprobs is None
    assert [e[0] for e in replies[1].logprobs] == [4, 5]
    assert replies[1].logprobs[1][1] == pytest.approx(float(torch.log_softmax(logits[4], -1)[5]), abs=1e-5)


def _mixed_batch(width):
    """Two requests, of which only the second asks; distinct logits per row."""
    logits = 4 * torch.randn(2 * width, VOCAB, generator=torch.Generator().manual_seed(5))
    return logits, BatchSamplingArgs(temperatures=None, logprobs={1: 2})


@pytest.fixture
def cpu_events(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda stream: None))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)


def test_a_decode_step_reports_its_own_rows(cpu_events):
    logits, args = _mixed_batch(1)
    batch = SimpleNamespace(reqs=[SimpleNamespace(complete_one=lambda: None)] * 2, size=2, is_prefill=False, mm_gather_plan=None)
    padded = torch.cat([logits, torch.randn(2, VOCAB)])  # a captured graph's logits can have more rows than the batch
    engine = SimpleNamespace(stream=None, spec=None, sampler=_sampler(), forward_logits=lambda b: padded, stage_link=None,
                             agree_tokens=lambda t: t)
    out = Engine.forward_batch(engine, batch, args)
    (token, lp, _), = out.logprobs.entries(1, out.next_tokens_cpu[1:2].tolist())
    assert token == int(logits[1].argmax())
    assert lp == pytest.approx(float(torch.log_softmax(logits[1], -1).max()), abs=1e-5)


def test_a_verify_step_reports_its_own_rows(cpu_events):
    logits, args = _mixed_batch(3)
    best = logits.argmax(-1).view(2, 3)
    ids = torch.cat([torch.zeros(2, 1, dtype=torch.int64), best[:, :2]], dim=1)  # every draft is right
    runner = SimpleNamespace(
        k=2, _live=None, _host=torch.zeros(3, 4, dtype=torch.int64), feature_sink=lambda b: None,
        engine=SimpleNamespace(stream=None, sampler=_sampler(), forward_logits=lambda b: logits, agree_tokens=lambda t: t),
        proposer=SimpleNamespace(post_verify=lambda *a: None), _proposal=SimpleNamespace(draft_support_probs=None),
    )
    out = SpecRunner.verify_step(runner, SimpleNamespace(size=2, input_ids=ids.flatten()), args)
    assert out.emitted_cpu.tolist() == [2, 2]
    entries = out.logprobs.entries(1, out.next_tokens_cpu[1].tolist())
    assert [e[0] for e in entries] == best[1].tolist()
    assert [e[1] for e in entries] == pytest.approx(torch.log_softmax(logits[3:], -1).max(-1).values.tolist(), abs=1e-5)


def test_a_decode_drain_gives_the_entries_to_the_request_that_asked():
    logits, args = _mixed_batch(1)
    tokens = logits.argmax(-1)
    stats = SimpleNamespace(stamp_token=lambda now: None)
    reqs = [Req(input_ids=torch.zeros(1, dtype=torch.int32), table_idx=i, cached_len=0, output_len=4, uid=i,
                sampling_params=SamplingParams(), cache_handle=None) for i in range(2)]
    for req in reqs:
        req.stats = stats
    sent = []
    stub = SimpleNamespace(
        cache_manager=SimpleNamespace(lazy_free_region=contextlib.nullcontext), finished_reqs=set(), send_result=sent.extend,
        _commit_tokens=lambda req, t: (DetokenizeMsg(uid=req.uid, next_tokens=t.tolist(), finished=False), 1),
        status_reporter=SimpleNamespace(report_batch=lambda *_, **__: None), _kv_usage_pages=lambda: (0, 0),
        _mamba_slot_usage=lambda: None, _swa_token_usage=lambda: None, _gpu_mem_bytes=lambda: 0,
        decode_manager=SimpleNamespace(running_reqs=reqs), prefill_manager=SimpleNamespace(pending_list=[]),
        config=SimpleNamespace(page_size=1),
    )
    output = ForwardOutput(tokens, tokens, SimpleNamespace(synchronize=lambda: None),
                           _sampler().token_logprobs(logits, args, tokens))
    batch = SimpleNamespace(phase="decode", reqs=reqs, is_prefill=False, size=2)
    Scheduler._process_last_data(stub, (SimpleNamespace(batch=batch), output))
    assert [m.logprobs is None for m in sent] == [True, False]
    assert sent[1].logprobs[0][:2] == [int(tokens[1]), pytest.approx(float(torch.log_softmax(logits[1], -1).max()), abs=1e-5)]
