from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import torch

from freetoken.core import Batch, Req, ReqStats, SamplingParams
from freetoken.engine.cache_budget import prefill_activation_reserve_bytes
from freetoken.message import ErrorReplyMsg, UserMsg
from freetoken.moe.offload_kernels import _retry_triton_oom
from freetoken.scheduler.cache import CacheManager
from freetoken.scheduler.decode import DecodeManager
from freetoken.scheduler.prefill import ChunkedReq, PrefillManager
from freetoken.scheduler.scheduler import OUT_OF_MEMORY_CODE, ForwardInput, Scheduler
from freetoken.scheduler.table import TableManager
from freetoken.server.args import parse_args
from freetoken.server.generation import OUT_OF_MEMORY, GenerationError
from freetoken.server.openai_api import _reply_error_response
from freetoken.utils.torch_utils import is_cuda_oom


def test_is_cuda_oom_classification():
    assert is_cuda_oom(RuntimeError("Triton Error [CUDA]: out of memory"))
    assert is_cuda_oom(RuntimeError("CUDA error: out of memory"))
    assert is_cuda_oom(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    assert not is_cuda_oom(RuntimeError("shape mismatch"))
    assert not is_cuda_oom(ValueError("out of memory"))


def test_retry_triton_oom_empties_cache_and_retries(monkeypatch):
    calls = {"n": 0, "emptied": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.__setitem__("emptied", calls["emptied"] + 1))

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Triton Error [CUDA]: out of memory")
        return "ok"

    assert _retry_triton_oom(flaky) == "ok"
    assert calls == {"n": 2, "emptied": 1}


def test_prefill_activation_reserve_scales_with_prefill_and_graphs():
    mc = SimpleNamespace(
        hidden_size=2048,
        moe_intermediate_size=512,
        num_experts=256,
        num_experts_per_tok=8,
        is_moe=True,
    )
    baseline_8gb = int(7.8 * (1 << 30))
    cfg_default = SimpleNamespace(
        max_extend_tokens=2048,
        cuda_graph_max_bs=1,
        cuda_graph_bs=None,
        max_running_req=1,
        dtype=torch.bfloat16,
        model_config=mc,
    )
    cfg_heavy = SimpleNamespace(
        max_extend_tokens=6144,
        cuda_graph_max_bs=6,
        cuda_graph_bs=None,
        max_running_req=6,
        dtype=torch.bfloat16,
        model_config=mc,
    )
    # Default 8 GB config fits inside the implicit 10% headroom -> 0 extra reserve
    assert prefill_activation_reserve_bytes(cfg_default, baseline_8gb, 0.90) == 0
    # Heavy 6144 prefill + bs=6 graphs needs substantial extra reserve on 8 GB
    heavy_res = prefill_activation_reserve_bytes(cfg_heavy, baseline_8gb, 0.90)
    assert heavy_res > (400 << 20)
    # 24 GB GPU has plenty of implicit 8% headroom for 4096 prefill + bs=4
    cfg_24gb = SimpleNamespace(
        max_extend_tokens=4096,
        cuda_graph_max_bs=4,
        cuda_graph_bs=None,
        max_running_req=4,
        dtype=torch.bfloat16,
        model_config=mc,
    )
    assert prefill_activation_reserve_bytes(cfg_24gb, int(23.5 * (1 << 30)), 0.92) == 0


@pytest.mark.parametrize("dtype,tokens,peak_mib", [
    (torch.bfloat16, 2048, 346), (torch.bfloat16, 4096, 692), (torch.float16, 2048, 427), (torch.float16, 4096, 855),
])
@pytest.mark.parametrize("free_gib,ratio", [(7.6, 0.90), (10.28, 0.92), (11.8, 0.92)])
def test_headroom_covers_the_measured_prefill_peak(dtype, tokens, peak_mib, free_gib, ratio):
    """Peaks of 12-13K-token prompts on Qwen4-35B-A3B with MTP. A 4096-token chunk in fp16 ran out of VRAM on a T4 limited to
    10.5 and 12 GB: after three CUDA graphs (140 MiB) and 50 MiB of untracked buffers, 780 MiB were left."""
    mc = SimpleNamespace(hidden_size=2048, moe_intermediate_size=512, num_experts=256, num_experts_per_tok=8, is_moe=True,
                         qwen4_args=SimpleNamespace(hc_count=4))
    cfg = SimpleNamespace(max_extend_tokens=tokens, cuda_graph_max_bs=4, cuda_graph_bs=None, max_running_req=4,
                          dtype=dtype, model_config=mc)
    baseline = int(free_gib * (1 << 30))
    headroom = prefill_activation_reserve_bytes(cfg, baseline, ratio) + (1 - ratio) * baseline
    allocator_slack = 70  # MiB the caching allocator held above the peak
    assert headroom >= (peak_mib + allocator_slack + 190) * (1 << 20)


def test_oom_error_response_returns_503():
    resp = _reply_error_response("CUDA out of memory", OUT_OF_MEMORY)
    assert resp.status_code == 503
    assert resp.headers.get("retry-after") == "2"
    err = GenerationError("oom", code=OUT_OF_MEMORY)
    assert err.server_fault
    assert err.overloaded


def _make_oom_scheduler():
    num_pages = 64
    page_size = 1
    max_running = 4
    page_table = torch.zeros((max_running + 1, 128), dtype=torch.int32)
    cm = CacheManager(num_pages, page_size, page_table, "radix")
    tm = TableManager(max_running, page_table)
    dm = DecodeManager(page_size)
    pm = PrefillManager(cm, tm, dm)

    sent = []
    rebuilt = []

    sched = Scheduler.__new__(Scheduler)
    sched.device = torch.device("cpu")
    sched.cache_manager = cm
    sched.table_manager = tm
    sched.decode_manager = dm
    sched.prefill_manager = pm
    sched.spec = None
    sched.finished_reqs = set()
    sched._pending_abort_acks = set()
    sched._abort_tombstones = {}
    sched._last_data = None
    sched._pending_rebuild = None
    sched._pending_oom_shrink = False
    sched._scheduling_batch = None
    sched._pending_flush = None
    sched.prefill_budget = 4096
    sched.config = SimpleNamespace(
        page_size=page_size,
        tp_info=SimpleNamespace(size=1, rank=0),
        lockstep=False,
    )
    moe = SimpleNamespace(cache_size=1000, num_experts=256, reset=lambda: None)
    sched.engine = SimpleNamespace(
        encoder_cache=None,
        moe_offload_cache=moe,
        rebuild_teardown_started=False,
    )
    sched.send_result = lambda msgs: sent.extend(msgs)
    sched._log_cache_geometry = lambda event: None

    def fake_rebuild_cache(*, moe_cache_size=None, **kw):
        rebuilt.append(moe_cache_size)
        moe.cache_size = moe_cache_size

    sched.rebuild_cache = fake_rebuild_cache
    return sched, sent, rebuilt


def test_scheduler_normal_loop_recovers_from_triton_oom_and_shrinks_cache():
    sched, sent, rebuilt = _make_oom_scheduler()
    prompt = torch.arange(1, 21, dtype=torch.int32)
    sched.prefill_manager.add_one_req(
        UserMsg(uid=42, input_ids=prompt, sampling_params=SamplingParams(max_tokens=8))
    )

    sched.receive_msg = lambda blocking=False, timeout_ms=None: []
    sched._restore_linear_states = lambda batch: None
    sched._process_last_data = lambda data: None
    sched._report_prompt_admissions = lambda batch: None

    def prepare(batch):
        sched.cache_manager.allocate_paged(batch.reqs)
        return ForwardInput(batch=batch, sample_args=None, input_tuple=None, write_tuple=None)

    sched._prepare_batch = prepare

    def oom_forward(_fi):
        raise RuntimeError("Triton Error [CUDA]: out of memory")

    sched._forward = oom_forward

    # Iteration 1: forward OOMs, fails uid 42 with 503 code, frees pages, lowers prefill_budget
    sched.normal_loop()
    assert len(sent) == 1
    assert isinstance(sent[0], ErrorReplyMsg)
    assert sent[0].uid == 42
    assert sent[0].code == OUT_OF_MEMORY_CODE
    assert sched.table_manager.available_size == 4
    assert sched.prefill_budget == 2048
    assert sched._pending_oom_shrink is True
    # Every page must be returned cleanly without leaking or corrupting the prefix cache
    sched.cache_manager.check_integrity()
    assert len(sched.cache_manager.free_slots) == 64

    # Iteration 2: scheduler is idle -> automatically shrinks MoE cache from 1000 -> 850
    sched.normal_loop()
    assert sched._pending_oom_shrink is False
    assert rebuilt == [850]
    assert sched.engine.moe_offload_cache.cache_size == 850


def test_oom_inside_prepare_batch_before_allocation_keeps_page_accounting():
    """Regression (2026-12-10): the OOM fires in _prepare_batch before allocate_paged, so the
    failed batch (taken from _scheduling_batch) never got pages. The discard must not free any."""
    sched, sent, _ = _make_oom_scheduler()
    sched.prefill_manager.add_one_req(
        UserMsg(uid=43, input_ids=torch.arange(1, 21, dtype=torch.int32), sampling_params=SamplingParams(max_tokens=8))
    )
    sched.receive_msg = lambda blocking=False, timeout_ms=None: []
    sched._restore_linear_states = lambda batch: None
    sched._process_last_data = lambda data: None
    sched._report_prompt_admissions = lambda batch: None

    def prepare(batch):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 128.00 MiB")

    sched._prepare_batch = prepare
    sched.normal_loop()
    assert len(sent) == 1 and sent[0].code == OUT_OF_MEMORY_CODE
    assert len(sched.cache_manager.free_slots) == 64
    sched.cache_manager.check_integrity()


def test_oom_after_complete_one_frees_only_allocated_pages():
    """The 2026-12-10 incident: forward_batch runs complete_one() (device_len += 1) and THEN the
    sampler OOMs. Freeing to page_ceil(device_len) returned one page the request never got."""
    sched, sent, _ = _make_oom_scheduler()
    sched.prefill_manager.add_one_req(
        UserMsg(uid=44, input_ids=torch.arange(1, 21, dtype=torch.int32), sampling_params=SamplingParams(max_tokens=8))
    )
    sched.receive_msg = lambda blocking=False, timeout_ms=None: []
    sched._restore_linear_states = lambda batch: None
    sched._process_last_data = lambda data: None
    sched._report_prompt_admissions = lambda batch: None

    def prepare(batch):
        sched.cache_manager.allocate_paged(batch.reqs)
        return ForwardInput(batch=batch, sample_args=None, input_tuple=None, write_tuple=None)

    def forward_then_sampler_oom(fi):
        for req in fi.batch.reqs:
            req.complete_one()
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 128.00 MiB")

    sched._prepare_batch = prepare
    sched._forward = forward_then_sampler_oom
    sched.normal_loop()
    assert len(sent) == 1 and sent[0].code == OUT_OF_MEMORY_CODE
    assert len(sched.cache_manager.free_slots) == 64  # was 65 before the fix
    assert len(set(sched.cache_manager.free_slots.tolist())) == 64
    sched.cache_manager.check_integrity()


@pytest.mark.parametrize("where", ["prepare", "forward"])
def test_oom_on_one_of_several_gpu_processes_stops_the_server(where):
    """The other processes are inside the same step: one that dropped it alone would read their next exchange as this one's."""
    sched, sent, _ = _make_oom_scheduler()
    sched.config.tp_info, sched.config.lockstep = SimpleNamespace(size=2, rank=1), True
    sched.tp_cpu_group = SimpleNamespace(broadcast=lambda t, root: SimpleNamespace(wait=lambda: None))
    sched.prefill_manager.add_one_req(
        UserMsg(uid=45, input_ids=torch.arange(1, 21, dtype=torch.int32), sampling_params=SamplingParams(max_tokens=8))
    )
    sched.receive_msg = lambda blocking=False, timeout_ms=None: []
    sched._restore_linear_states = lambda batch: None
    sched._process_last_data = lambda data: None
    sched._report_prompt_admissions = lambda batch: None

    def oom(_):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 128.00 MiB")

    def prepare(batch):
        sched.cache_manager.allocate_paged(batch.reqs)
        return ForwardInput(batch=batch, sample_args=None, input_tuple=None, write_tuple=None)

    sched._prepare_batch = oom if where == "prepare" else prepare
    sched._forward = oom
    with pytest.raises(RuntimeError, match="GPU process 1 ran out of VRAM"):
        sched.normal_loop()
    assert not sent and sched.prefill_budget == 4096


def test_prefill_hold_batches_by_reqs_tokens_and_timeout():
    page_table = torch.zeros((5, 128), dtype=torch.int32)
    cm = CacheManager(64, 1, page_table, "radix")
    tm = TableManager(4, page_table)
    dm = DecodeManager(1)

    # Disabled by default
    pm_default = PrefillManager(cm, tm, dm)
    pm_default.add_one_req(UserMsg(uid=1, input_ids=torch.arange(10, dtype=torch.int32), sampling_params=SamplingParams(max_tokens=4)))
    assert pm_default.hold_remaining_s(4096) is None

    # Hold until 3 reqs arrive or 1000ms elapses
    pm = PrefillManager(cm, tm, dm, min_reqs=3, min_tokens=0, max_wait_ms=1000.0)
    t0 = 100.0
    for uid in (1, 2):
        pm.add_one_req(UserMsg(uid=uid, input_ids=torch.arange(10, dtype=torch.int32), sampling_params=SamplingParams(max_tokens=4)))
        pm.pending_list[-1].stats.enqueued_at = t0
    rem = pm.hold_remaining_s(4096, now=t0 + 0.2)
    assert rem is not None and abs(rem - 0.8) < 1e-6

    # Timeout expires -> releases immediately
    assert pm.hold_remaining_s(4096, now=t0 + 1.05) is None

    # 3rd req arrives -> releases immediately when >= 3 slots available
    pm.add_one_req(UserMsg(uid=3, input_ids=torch.arange(10, dtype=torch.int32), sampling_params=SamplingParams(max_tokens=4)))
    pm.pending_list[-1].stats.enqueued_at = t0 + 0.1
    assert pm.hold_remaining_s(4096, now=t0 + 0.2) is None

    # If only 1 table slot is free (3 decoding), keep holding so decode can free slots
    s1, s2, s3 = tm.allocate(), tm.allocate(), tm.allocate()
    assert tm.available_size == 1
    assert pm.hold_remaining_s(4096, now=t0 + 0.2) is not None
    tm.free(s1)
    tm.free(s2)
    tm.free(s3)

    # Token-threshold holding
    pm_tok = PrefillManager(cm, tm, dm, min_reqs=1, min_tokens=3000, max_wait_ms=1000.0)
    pm_tok.add_one_req(UserMsg(uid=10, input_ids=torch.arange(1500, dtype=torch.int32), sampling_params=SamplingParams(max_tokens=4)))
    pm_tok.pending_list[-1].stats.enqueued_at = t0
    assert pm_tok.hold_remaining_s(4096, now=t0 + 0.1) is not None
    pm_tok.add_one_req(UserMsg(uid=11, input_ids=torch.arange(1600, dtype=torch.int32), sampling_params=SamplingParams(max_tokens=4)))
    pm_tok.pending_list[-1].stats.enqueued_at = t0 + 0.1
    assert pm_tok.hold_remaining_s(4096, now=t0 + 0.1) is None


def test_prefill_hold_scheduler_polls_with_timeout_and_allows_decode():
    sched, _sent, _rebuilt = _make_oom_scheduler()
    sched.prefill_manager.min_reqs = 3
    sched.prefill_manager.max_wait_ms = 500.0
    sched.prefill_manager.add_one_req(
        UserMsg(uid=1, input_ids=torch.arange(1, 11, dtype=torch.int32), sampling_params=SamplingParams(max_tokens=4))
    )

    recv_calls = []
    sched.receive_msg = lambda blocking=False, timeout_ms=None: (recv_calls.append((blocking, timeout_ms)) or [])
    sched._restore_linear_states = lambda batch: None
    sched._process_last_data = lambda data: None
    sched._report_prompt_admissions = lambda batch: None
    sched._prepare_batch = lambda batch: ForwardInput(batch=batch, sample_args=None, input_tuple=None, write_tuple=None)
    forwarded = []
    sched._forward = lambda fi: forwarded.append(fi.batch.phase)

    # Idle with 1 pending req (< 3): blocks with finite timeout_ms and does NOT launch prefill
    sched.normal_loop()
    assert len(recv_calls) == 1
    assert recv_calls[0][0] is True
    assert recv_calls[0][1] is not None and 1 <= recv_calls[0][1] <= 500
    assert forwarded == []

    # With a running decode req, scheduler does NOT block and runs decode while holding prefill
    dec_req = Req(
        input_ids=torch.arange(1, 6, dtype=torch.int32),
        table_idx=sched.table_manager.allocate(),
        cached_len=4,
        output_len=8,
        uid=99,
        cache_handle=None,
        sampling_params=SamplingParams(max_tokens=8),
    )
    sched.decode_manager.running_reqs.add(dec_req)
    sched.normal_loop()
    assert recv_calls[1] == (False, None)
    assert forwarded == ["decode"]


def test_prefill_hold_cli_args(tmp_path):
    cfg, _ = parse_args([
        "--model-path", str(tmp_path),
        "--dtype", "float16",
        "--prefill-batch-min-reqs", "3",
        "--prefill-batch-min-tokens", "4096",
        "--prefill-batch-max-wait-ms", "1500",
    ])
    assert cfg.prefill_batch_min_reqs == 3
    assert cfg.prefill_batch_min_tokens == 4096
    assert cfg.prefill_batch_max_wait_ms == 1500.0
