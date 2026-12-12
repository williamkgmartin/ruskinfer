"""OOM discard frees only the pages a request owns (incident 2026-12-10: an OOM raised inside
_prepare_batch before allocate_paged made discard_req free the never-allocated page of the next
chunk -> free_pages(1025) > num_pages(1024) -> the next /v1/cache/flush killed the scheduler)."""

from types import SimpleNamespace

import pytest
import torch

import freetoken.scheduler.cache as cache_mod
from freetoken.core import Req
from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.scheduler.cache import CacheManager

if try_get_tp_info() is None:
    set_tp_info(rank=0, size=1)

PS, NUM_PAGES = 4, 16


def _manager():
    return CacheManager(NUM_PAGES, PS, torch.zeros(2, 128, dtype=torch.int32), "radix")


def _chunks(cm, prompt_len=9, first=8):
    """Chunk 1 [0, first) allocated and run; chunk 2 is the next Req object over the same row,
    like PrefillManager builds them (4096 + 1 tokens in the incident)."""
    ids = torch.arange(1, prompt_len + 1, dtype=torch.int32)
    pending = SimpleNamespace(input_ids=ids, input_len=prompt_len, sampling_params=None)
    handle = cm.match_req(pending).cuda_handle
    cm.lock(handle)
    c1 = Req(input_ids=ids[:first], table_idx=0, cached_len=0, output_len=4, uid=7,
             sampling_params=SimpleNamespace(), cache_handle=handle, prompt_len=prompt_len)
    cm.allocate_paged([c1])
    c2 = Req(input_ids=ids, table_idx=0, cached_len=first, output_len=4, uid=7,
             sampling_params=SimpleNamespace(), cache_handle=handle)
    return c1, c2


def test_oom_before_allocate_frees_only_owned_pages():
    cm = _manager()
    _, c2 = _chunks(cm)
    assert len(cm.free_slots) == NUM_PAGES - 2
    cm.discard_req(c2)  # OOM hit _prepare_batch before allocate_paged(c2)
    assert len(cm.free_slots) == NUM_PAGES  # was NUM_PAGES + 1 before the fix
    cm.check_integrity()


def test_oom_after_allocate_frees_new_page_too():
    cm = _manager()
    _, c2 = _chunks(cm)
    cm.allocate_paged([c2])
    assert len(cm.free_slots) == NUM_PAGES - 3 and c2.kv_alloc_len == 3 * PS
    cm.discard_req(c2)  # OOM in the forward
    assert len(cm.free_slots) == NUM_PAGES
    assert len(set(cm.free_slots.tolist())) == NUM_PAGES  # no page twice
    cm.check_integrity()


def test_oom_inside_allocate_paged_returns_its_pages(monkeypatch):
    cm = _manager()
    _, c2 = _chunks(cm)

    def boom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (pinned page-table copy)")

    monkeypatch.setattr(cache_mod, "_write_page_table", boom)
    with pytest.raises(torch.OutOfMemoryError):
        cm.allocate_paged([c2])
    assert len(cm.free_slots) == NUM_PAGES - 2 and c2.kv_alloc_len == 0
    cm.discard_req(c2)
    assert len(cm.free_slots) == NUM_PAGES
    cm.check_integrity()


def test_backend_death_exits_nonzero(monkeypatch):
    import freetoken.server.api_server as api

    killed = []
    monkeypatch.setattr(api.os, "kill", lambda pid, sig: killed.append(sig))
    api._BACKEND_DIED.clear()
    api._exit_after_backend_death(0.0).join(timeout=5)
    assert killed and api._BACKEND_DIED.is_set() and api.BACKEND_DEATH_EXIT_CODE != 0
    api._BACKEND_DIED.clear()
