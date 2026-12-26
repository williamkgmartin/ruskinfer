"""Logprobs from the detokenizer to the OpenAI wire formats, streamed and not."""

from __future__ import annotations

import json

import pytest
from freetoken.core import SamplingParams
from freetoken.message import BaseFrontendMsg, BaseTokenizerMsg, DetokenizeMsg, TokenizeMsg, UserReply
from freetoken.server.openai_api import (
    ChatCompletionRequest,
    CompletionRequest,
    handle_chat_completion,
    handle_completion,
    stream_chat_completion_chunks,
    stream_completion_chunks,
)
from freetoken.tokenizer.detokenize import DetokenizeManager

from .test_openai_api import FakeState, run

EOS = 9
PIECES = {1: "Hel", 2: "lo", 3: "\ufffd", 4: "\ufffd", 5: "é", EOS: "<eos>"}


class _Tokenizer:
    eos_token_id = EOS

    def decode(self, ids):
        return "".join(PIECES[i] for i in ids)

    def batch_decode(self, batch):
        return [self.decode(ids) for ids in batch]


def _entry(token, logprob=-0.5, top=()):
    return {"id": 1, "token": token, "bytes": list(token.encode()), "logprob": logprob,
            "top_logprobs": [{"id": 1, "token": t, "bytes": None, "logprob": p} for t, p in top]}


def _chat(**kw):
    return ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}], **kw)


async def _collect(chunks):
    out = []
    async for raw in chunks:
        payload = raw.decode().removeprefix("data: ").strip()
        if payload != "[DONE]":
            out.append(json.loads(payload))
    return out


def test_entries_survive_the_wire():
    raw = [[1, -0.25, [[1, -0.25], [2, -1.5]]]]
    msg = BaseTokenizerMsg.decoder(BaseTokenizerMsg.encoder(DetokenizeMsg(uid=1, next_tokens=[1], finished=False, logprobs=raw)))
    assert msg.logprobs == raw
    reply = UserReply(uid=1, incremental_output="", finished=False, logprobs=[_entry("a", top=[("a", -0.5)])])
    assert BaseFrontendMsg.decoder(BaseFrontendMsg.encoder(reply)).logprobs == reply.logprobs
    req = TokenizeMsg(uid=1, text="x", sampling_params=SamplingParams(logprobs=0))
    assert BaseTokenizerMsg.decoder(BaseTokenizerMsg.encoder(req)).sampling_params.logprobs == 0


def test_detokenizer_describes_tokens_and_drops_only_the_terminal_eos():
    dm = DetokenizeManager(_Tokenizer())
    entries = [[1, -0.1, [[1, -0.1], [3, -2.0]]], [EOS, -0.2, []]]
    got = dm.logprob_entries(DetokenizeMsg(uid=1, next_tokens=[1, EOS], finished=True, logprobs=entries))
    assert [(e["id"], e["token"], e["bytes"], e["logprob"]) for e in got] == [(1, "Hel", list(b"Hel"), -0.1)]
    assert got[0]["top_logprobs"][1] == {"id": 3, "token": "\ufffd", "bytes": None, "logprob": -2.0}
    running = dm.logprob_entries(DetokenizeMsg(uid=1, next_tokens=[EOS], finished=False, logprobs=[[EOS, -0.2, []]]))
    assert [e["id"] for e in running] == [EOS]  # ignore_eos: an EOS inside the text is a token like any other
    assert dm.logprob_entries(DetokenizeMsg(uid=1, next_tokens=[1], finished=False)) is None


def _replies():
    # the second reply commits a token whose text is held back; the terminal one releases it
    return [
        UserReply(uid=42, incremental_output="Hel", finished=False, logprobs=[_entry("Hel", top=[("Hel", -0.5), ("H", -1.0)])]),
        UserReply(uid=42, incremental_output="", finished=False, logprobs=[_entry("lo")]),
        UserReply(uid=42, incremental_output="lo!", finished=True, finish_reason="length", logprobs=[_entry("!")]),
    ]


def test_chat_returns_the_entries():
    state = FakeState(_replies())
    resp = run(handle_chat_completion(_chat(logprobs=True, top_logprobs=2), None, state, {}))
    assert state.sent.sampling_params.logprobs == 2
    assert [e["token"] for e in resp["choices"][0]["logprobs"]["content"]] == ["Hel", "lo", "!"]


@pytest.mark.parametrize("kw", [{}, {"logprobs": False}])
def test_chat_without_logprobs_is_unchanged(kw):
    state = FakeState([UserReply(uid=42, incremental_output="hi", finished=True)])
    resp = run(handle_chat_completion(_chat(**kw), None, state, {}))
    assert state.sent.sampling_params.logprobs is None
    assert "logprobs" not in resp["choices"][0]


def test_chat_stream_carries_every_entry_once_in_order():
    chunks = run(_collect(stream_chat_completion_chunks(42, _chat(stream=True, logprobs=True), FakeState(_replies()))))
    carried = [e["token"] for c in chunks for ch in c["choices"] if ch.get("logprobs") for e in ch["logprobs"]["content"]]
    assert carried == ["Hel", "lo", "!"]


def test_chat_stream_puts_entries_without_text_on_the_finish_chunk():
    replies = [UserReply(uid=42, incremental_output="", finished=True, finish_reason="stop", logprobs=[_entry("x")])]
    chunks = run(_collect(stream_chat_completion_chunks(42, _chat(stream=True, logprobs=True), FakeState(replies))))
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert [e["token"] for e in chunks[-1]["choices"][0]["logprobs"]["content"]] == ["x"]


def test_completion_uses_the_legacy_layout():
    state = FakeState(_replies())
    resp = run(handle_completion(CompletionRequest(model="m", prompt="p", logprobs=2), None, state, {}))
    assert state.sent.sampling_params.logprobs == 2
    assert resp["choices"][0]["logprobs"] == {
        "tokens": ["Hel", "lo", "!"],
        "token_logprobs": [-0.5, -0.5, -0.5],
        "top_logprobs": [{"Hel": -0.5, "H": -1.0}, {}, {}],
        "text_offset": [0, 3, 5],
    }
    off = run(handle_completion(CompletionRequest(model="m", prompt="p"), None, FakeState(_replies()), {}))
    assert off["choices"][0]["logprobs"] is None


def test_completion_keeps_the_likeliest_of_alternatives_with_the_same_text():
    replies = [UserReply(uid=42, incremental_output="x", finished=True, logprobs=[_entry("x", top=[("\ufffd", -1.0), ("\ufffd", -3.0)])])]
    resp = run(handle_completion(CompletionRequest(model="m", prompt="p", logprobs=2), None, FakeState(replies), {}))
    assert resp["choices"][0]["logprobs"]["top_logprobs"] == [{"\ufffd": -1.0}]


def test_completion_stream_continues_the_text_offsets():
    req = CompletionRequest(model="m", prompt="p", stream=True, logprobs=0)
    chunks = run(_collect(stream_completion_chunks(42, req, FakeState(_replies()))))
    blocks = [c["choices"][0]["logprobs"] for c in chunks if c["choices"] and c["choices"][0]["logprobs"]]
    assert [t for b in blocks for t in b["tokens"]] == ["Hel", "lo", "!"]
    assert [o for b in blocks for o in b["text_offset"]] == [0, 3, 5]


@pytest.mark.parametrize("kw", [{"logprobs": True, "top_logprobs": 21}, {"logprobs": True, "top_logprobs": -1},
                                {"top_logprobs": 3}, {"logprobs": False, "top_logprobs": 0}])
def test_bad_chat_requests_are_rejected(kw):
    resp = run(handle_chat_completion(_chat(**kw), None, FakeState([]), {}))
    assert resp.status_code == 400 and json.loads(resp.body)["error"]["param"] == "top_logprobs"


@pytest.mark.parametrize("n", [-1, 21])
def test_bad_completion_requests_are_rejected(n):
    resp = run(handle_completion(CompletionRequest(model="m", prompt="p", logprobs=n), None, FakeState([]), {}))
    assert resp.status_code == 400
