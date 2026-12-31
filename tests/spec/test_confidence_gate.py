"""SpecRunner's confidence gate: which rows a verify computes, and that it commits nothing read from the others."""

from types import SimpleNamespace

import pytest
import torch

from freetoken.spec import runner as R
from freetoken.spec.proposer import SpecProposal

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
K, VOCAB = 3, 16


def _runner(monkeypatch, proposal, logits, gate=0.3, offload=True, slots=8, gives=True):
    from freetoken.engine.sample import Sampler

    monkeypatch.setattr(R, "_MIN_CONFIDENCE", gate)
    device = torch.device("cuda")
    r = object.__new__(R.SpecRunner)
    r.config = SimpleNamespace(max_running_req=2, cuda_graph_max_bs=4, cuda_graph_bs=None, spec_slot_states=())
    r.device, r.k, r._proposal, r._live, r._live_rows = device, K, None, None, None
    r.proposer = SimpleNamespace(
        gives_confidence=gives,
        propose=lambda *a: proposal, attach=lambda ctx: None, feature_sink=lambda b: None, post_verify=lambda *a: seen.append(a[2].tolist()))
    seen = r.redrafted = []
    engine = SimpleNamespace(
        moe_offload_cache=SimpleNamespace(live_rows=None, cache_size=slots, num_layers=2, num_experts=8) if offload else None, linear_state_pool=None, page_table=None, num_pages=0,
        device=device, stream=torch.cuda.current_stream(), dummy_req=None, kv_cache=None, agree_tokens=lambda t: t,
        forward_logits=lambda b: logits, sampler=Sampler(device=device, vocab_size=VOCAB))
    r.attach(engine)
    return r, engine


def _step(r, drafts):
    from freetoken.engine.sample import BatchSamplingArgs

    bs = len(drafts)
    pool = torch.zeros(4, 32, dtype=torch.int32, device="cuda")
    reqs = [SimpleNamespace(table_idx=i, cached_len=5 + i) for i in range(bs)]
    r.propose_into(reqs, pool)
    ids = torch.stack([pool[i, 5 + i : 6 + i + K] for i in range(bs)])
    assert ids[:, 1:].tolist() == drafts
    out = r.verify_step(SimpleNamespace(size=bs, input_ids=ids.flatten()), BatchSamplingArgs(temperatures=None))
    out.copy_done_event.synchronize()
    return out.next_tokens_cpu.tolist(), out.emitted_cpu.tolist()


def _logits(rows):
    return torch.nn.functional.one_hot(torch.tensor(rows, device="cuda"), VOCAB).float() * 20


def test_a_verify_commits_only_what_its_live_rows_say(monkeypatch):
    drafts = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    proposal = SpecProposal(
        torch.tensor(drafts, device="cuda"),
        # chances of the whole prefix: .9 .45 .36 | .9 .27 .27 | .2 .2 .2
        confidence=torch.tensor([[0.9, 0.5, 0.8], [0.9, 0.3, 1.0], [0.2, 1.0, 1.0]], device="cuda"))
    # every draft is right, and so are the rows that were not computed: none of those may count
    r, engine = _runner(monkeypatch, proposal, _logits([1, 2, 3, 10, 4, 5, 6, 11, 7, 8, 9, 12]))
    out, emitted = _step(r, drafts)
    live = engine.moe_offload_cache.live_rows.view(-1, K + 1).tolist()
    assert live[:3] == [[True] * 4, [True, True, False, False], [True, False, False, False]]
    assert live[3:] and all(row == [True, False, False, False] for row in live[3:])  # padding requests
    assert emitted == [3, 1, 0]
    assert [o[: e + 1] for o, e in zip(out, emitted)] == [[1, 2, 3, 10], [4, 5], [7]]
    assert r.redrafted == [[3, 1, 0]]  # the next drafts start from a live row


def test_a_wrong_draft_still_ends_the_step_first(monkeypatch):
    proposal = SpecProposal(torch.tensor([[1, 2, 3]], device="cuda"), confidence=torch.full((1, K), 0.99, device="cuda"))
    r, _ = _runner(monkeypatch, proposal, _logits([1, 9, 3, 10]))
    out, emitted = _step(r, [[1, 2, 3]])
    assert emitted == [1] and out[0][:2] == [1, 9]


@pytest.mark.parametrize("why", ["off", "no offload", "no confidence", "all experts cached"])
def test_every_draft_is_verified_without_a_gate(monkeypatch, why):
    confidence = None if why == "no confidence" else torch.zeros(1, K, device="cuda")
    r, engine = _runner(
        monkeypatch, SpecProposal(torch.tensor([[1, 2, 3]], device="cuda"), confidence=confidence), _logits([1, 2, 3, 10]),
        gate=0.0 if why == "off" else 0.3, offload=why != "no offload",
        slots=16 if why == "all experts cached" else 8, gives=why != "no confidence")
    assert r._live_rows is None and not r.proposer.with_confidence
    out, emitted = _step(r, [[1, 2, 3]])
    assert emitted == [3] and out == [[1, 2, 3, 10]]
    rows = getattr(engine.moe_offload_cache, "live_rows", None)
    assert rows is None or rows.all()


@pytest.mark.parametrize("hot", [False, True])
def test_mtp_reports_the_probability_of_its_argmax(hot):
    from freetoken.spec.mtp.proposer import MTPProposer

    logits = torch.randn(5, VOCAB, device="cuda", dtype=torch.bfloat16)
    ids = torch.randperm(100, device="cuda")[:VOCAB] if hot else None
    p = SimpleNamespace(with_confidence=True, hot_ids=ids, lm_head=SimpleNamespace(logits=lambda h: h), draft=SimpleNamespace(head_input=lambda h: h))
    token, chance = MTPProposer._draft_token(p, logits)
    best = logits.argmax(-1)
    assert token.tolist() == (best if ids is None else ids[best]).tolist()
    assert chance.tolist() == pytest.approx(logits.float().softmax(-1).max(-1).values.tolist(), abs=1e-5)
    p.with_confidence = False
    again, ones = MTPProposer._draft_token(p, logits)
    assert again.tolist() == token.tolist() and ones.tolist() == [1.0] * 5
