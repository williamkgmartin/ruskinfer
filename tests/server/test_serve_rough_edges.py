from __future__ import annotations

import io
import json
import urllib.error
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from freetoken.daemon.proxy import ServeProbe
from freetoken.message import UserReply
from freetoken.ruskin_serve import ModelSummary, ServeHardware, plan_serve
from freetoken.server.api_models import ChatCompletionRequest, CompletionRequest
from freetoken.server.control_api import register_control_routes
from freetoken.server.openai_api import register_openai_routes
from freetoken.server.supervisor import LoadProgress


def test_health_returns_503_during_loading_and_error_and_200_when_ok():
    app = FastAPI(version="0.1.0")
    lp = LoadProgress(desc="Loading weights", done_bytes=100, total_bytes=1000)
    state = SimpleNamespace(
        instance_id="inst-1",
        fatal_error=None,
        maintenance_state="loading",
        load_progress=lp,
        ready_at=None,
        config=SimpleNamespace(served_model_name="Qwen4-35B"),
    )
    register_control_routes(app, lambda: state)
    client = TestClient(app)

    r_loading = client.get("/health")
    assert r_loading.status_code == 503
    assert r_loading.headers.get("retry-after") == "5"
    body = r_loading.json()
    assert body["status"] == "loading"
    assert body["phase"] == "weights"
    assert body["progress"] == {"done_bytes": 100, "total_bytes": 1000}

    state.maintenance_state = "serving"
    r_ok = client.get("/health")
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "ok"

    state.fatal_error = "worker exited"
    r_err = client.get("/health")
    assert r_err.status_code == 503
    assert r_err.json()["status"] == "error"


def test_daemon_proxy_preserves_loading_doc_on_503():
    payload = json.dumps({
        "status": "loading",
        "phase": "weights",
        "progress": {"done_bytes": 50, "total_bytes": 500},
    }).encode("utf-8")

    def opener(url, timeout):
        raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, io.BytesIO(payload))

    probe = ServeProbe(opener=opener)
    doc = probe.health(8000)
    assert doc["reachable"] is True
    assert doc["status"] == "loading"
    assert doc["phase"] == "weights"
    assert doc["progress"] == {"doneBytes": 50, "totalBytes": 500}


def test_plan_serve_deduplicates_overridden_passthrough_flags():
    hw = ServeHardware("RTX 4060 Laptop", 8.0, 7.8, 30.0, 24.0)
    ms = ModelSummary("qwen4exp", 28.0, 20.0, 4.0, 4.0, True, False)

    plan = plan_serve(
        "/models/qwen4.gguf",
        hw,
        ms,
        preset="fast",
        extra_args=[
            "--memory-ratio", "0.7",
            "--max-prefill-length", "4096",
            "--max-running-requests", "4",
            "--cuda-graph-max-bs", "4",
            "--moe-cache-size", "1024",
        ],
    )
    assert plan.args.count("--memory-ratio") == 1
    assert plan.args[plan.args.index("--memory-ratio") + 1] == "0.7"
    assert plan.args.count("--max-prefill-length") == 1
    assert plan.args[plan.args.index("--max-prefill-length") + 1] == "4096"
    assert plan.args.count("--max-running-requests") == 1
    assert plan.args[plan.args.index("--max-running-requests") + 1] == "4"
    assert plan.args.count("--cuda-graph-max-bs") == 1
    assert plan.args[plan.args.index("--cuda-graph-max-bs") + 1] == "4"
    # --moe-cache-size supersedes --moe-cache-auto
    assert "--moe-cache-auto" not in plan.args
    assert "--moe-cache-size" in plan.args

    # Alias --max-extend-length=3072 drops planner's --max-prefill-length
    plan_alias = plan_serve("/models/qwen4.gguf", hw, ms, extra_args=["--max-extend-length=3072"])
    assert "--max-prefill-length" not in plan_alias.args
    assert "--max-extend-length=3072" in plan_alias.args


class _FakeState:
    def __init__(self, served_name: str):
        self.maintenance_state = "serving"
        self.config = SimpleNamespace(
            served_model_name=served_name,
            model_path=f"/models/{served_name}.gguf",
            reasoning_parser=None,
            tool_call_parser="llama3",
            max_output_tokens=128,
            enable_cache_report=False,
            enable_timings_report=False,
            lora_paths=(),
            lora_names=(),
            lora_init_without_apply=False,
        )
        self._uid = 0

    def new_user(self) -> int:
        self._uid += 1
        return self._uid

    async def send_one(self, _msg) -> None:
        return None

    async def wait_for_ack(self, uid: int):
        yield UserReply(
            uid=uid,
            incremental_output="hello",
            finished=True,
            finish_reason="stop",
            prompt_tokens_delta=3,
            completion_tokens_delta=1,
        )


def test_chat_and_completions_default_missing_model_to_served_model():
    assert ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}]).model is None
    assert CompletionRequest(prompt="hi").model is None

    app = FastAPI()
    state = _FakeState("Qwen4-35B-A3B")
    register_openai_routes(app, lambda: state, lambda: {})
    client = TestClient(app)

    r_chat = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_chat.status_code == 200
    assert r_chat.json()["model"] == "Qwen4-35B-A3B"
    assert r_chat.json()["choices"][0]["message"]["content"] == "hello"

    r_cmpl = client.post(
        "/v1/completions",
        json={"prompt": "hi"},
    )
    assert r_cmpl.status_code == 200
    assert r_cmpl.json()["model"] == "Qwen4-35B-A3B"
    assert r_cmpl.json()["choices"][0]["text"] == "hello"
