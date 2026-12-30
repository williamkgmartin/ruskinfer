"""QSAKVCache tiers (paged K/V, compressed index slab, pending ring, scratch).

Pins the three things the QSA kernels and the startup budget both depend on: the compressed
slab is a 1/index_ratio shadow of the K/V pages with the scratch rows behind it, the ring and
scratch are fixed (concurrency-sized) and priced apart from the per-token slider, and the K/V
slabs cover the sparse layers only. The PLE conv history rides the GDN slots, so it must
follow every slot operation and show up in the state-pool byte account.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.attention import AttnType
from freetoken.kvcache.base import spec_kv_bytes_per_token
from freetoken.kvcache.qsa_pool import QSAKVCache
from freetoken.models.config import KVCacheGroupSpec

DEV = torch.device("cpu")

# Qwen3.8-Flash-Next: 48 layers, every 4th is QSA; 2 kv heads x 256, indexer 128 wide, ratio 4.
FULL_LAYER_IDS = tuple(range(3, 48, 4))
REAL_KV_BYTES = 2 * 256 * 2 * 2 * 12
REAL_INDEX_BYTES = 128 * 12 * 2 // 4


@pytest.fixture(autouse=True)
def _tp(monkeypatch):
    from freetoken.distributed.info import DistributedInfo

    monkeypatch.setattr(
        "freetoken.kvcache.mha_pool.get_tp_info",
        lambda: DistributedInfo(rank=0, size=1),
    )


def _pool(num_pages=4, page_size=64, index_ratio=4, num_req_slots=4, ring_capacity=None):
    return QSAKVCache(
        num_kv_heads=2,
        num_layers=8,
        head_dim=64,
        num_pages=num_pages,
        page_size=page_size,
        dtype=torch.bfloat16,
        device=DEV,
        index_head_dim=32,
        num_index_layers=4,
        index_ratio=index_ratio,
        num_req_slots=num_req_slots,
        ring_capacity=ring_capacity,
        layer_ids=(1, 3, 5, 7),
    )


def _spec(*, index_ratio=4, attn_type=AttnType.QSA, num_kv_heads=2, head_dim=64,
          index_head_dim=32, num_index_layers=4, layer_ids=(1, 3, 5, 7)):
    return KVCacheGroupSpec(
        name="full",
        layer_ids=layer_ids,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=None,
        index_head_dim=index_head_dim,
        num_index_layers=num_index_layers,
        index_ratio=index_ratio,
        attn_type=attn_type,
    )


def _config(spec, *, page_size=64, max_running_req=3):
    mc = SimpleNamespace(num_layers=8, has_swa_attention=False, has_linear_attention=True, model_is_mrope=False)
    mc.kv_cache_group_specs = lambda: (spec,)
    return SimpleNamespace(
        model_config=mc,
        page_size=page_size,
        dtype=torch.bfloat16,
        tp_info=SimpleNamespace(size=1), shard_size=1,
        max_running_req=max_running_req,
    )


# --------------------------------------------------------------------- slab / ring geometry


def test_slab_ring_and_scratch_shapes():
    pool = _pool(num_pages=4)
    # 4 pages x 64 tokens / ratio 4 = 64 shadow rows, then one scratch row per request slot
    assert pool.cmp_scratch_base == 64
    assert pool.cmp_k_cache(0).shape == (64 + 4, 32)
    assert pool.cmp_k_cache(3).shape == (64 + 4, 32)
    assert pool.pending_ring(0).shape == (4, QSAKVCache.ring_capacity_for(4), 32)
    assert pool.cmp_k_cache(0).abs().sum().item() == 0.0
    assert pool.k_cache(1).shape == (4, 64, 2, 64)


def test_kv_slabs_cover_sparse_layers_only():
    # Copying the BSA branch (no layer_ids) would back all 8 model layers instead of 4.
    pool = _pool()
    assert pool._kv_buffer.shape[1] == 4
    pool.k_cache(7)
    with pytest.raises(KeyError):
        pool.k_cache(0)


def test_ring_capacity_and_ratio_are_parameters():
    pool = _pool(num_pages=8, index_ratio=2, num_req_slots=3, ring_capacity=6)
    assert pool.index_ratio == 2 and pool.ring_capacity == 6
    assert pool.cmp_scratch_base == 8 * 64 // 2
    assert pool.pending_ring(0).shape == (3, 6, 32)


def test_ring_capacity_formula_and_floor():
    assert QSAKVCache.ring_capacity_for(4) == 4
    assert QSAKVCache.ring_capacity_for(8) == 8
    assert QSAKVCache.ring_capacity_for(4, num_speculative_tokens=3) == 8
    with pytest.raises(ValueError, match="ring_capacity"):
        _pool(ring_capacity=2, index_ratio=4)


def test_group_must_not_straddle_a_page():
    with pytest.raises(ValueError, match="divisible"):
        _pool(page_size=6, index_ratio=4)


def test_index_slab_needs_a_two_byte_dtype():
    with pytest.raises(AssertionError, match="2 bytes"):
        QSAKVCache(
            num_kv_heads=2, num_layers=8, head_dim=64, num_pages=4, page_size=64,
            dtype=torch.float32, device=DEV, index_head_dim=32, num_index_layers=4,
            index_ratio=4, num_req_slots=4, layer_ids=(1, 3, 5, 7),
        )


def test_shadow_row_is_shared_by_a_whole_group():
    pool = _pool()
    cmp = pool.cmp_k_cache(2)
    row = torch.randn(32, dtype=torch.bfloat16)
    for slot in (64, 65, 66, 67):
        assert slot // pool.index_ratio == 16
    cmp[16] = row
    assert torch.equal(pool.cmp_k_cache(2)[16], row)
    # the other sparse layers keep their own rows
    assert pool.cmp_k_cache(1)[16].abs().sum().item() == 0.0


def test_rebuild_resizes_every_tier_and_keeps_identity():
    pool = _pool(num_pages=4)
    ident = id(pool)
    pool.rebuild(16)
    assert id(pool) == ident
    assert pool.k_cache(1).shape == (16, 64, 2, 64)
    assert pool.cmp_scratch_base == 16 * 64 // 4
    assert pool.cmp_k_cache(0).shape == (16 * 64 // 4 + 4, 32)
    assert pool.pending_ring(3).shape == (4, pool.ring_capacity, 32)
    assert pool._kv_buffer.shape[1] == 4  # sparse-layer slabs survive the resize
    pool.k_cache(7)


# ------------------------------------------------------------------------------ budgeting


def test_spec_bytes_per_token_divides_the_index_slab():
    spec = _spec(num_kv_heads=2, head_dim=256, index_head_dim=128, num_index_layers=12,
                 layer_ids=FULL_LAYER_IDS)
    config = _config(spec)
    assert spec_kv_bytes_per_token(spec, config) == REAL_KV_BYTES + REAL_INDEX_BYTES
    assert spec_kv_bytes_per_token(spec, config) == 24576 + 768

    # BSA/DSA keep one index row per token (ratio 1)
    bsa = _spec(num_kv_heads=2, head_dim=256, index_head_dim=128, num_index_layers=12,
                layer_ids=FULL_LAYER_IDS, index_ratio=1, attn_type=AttnType.BSA)
    assert spec_kv_bytes_per_token(bsa, config) == REAL_KV_BYTES + 128 * 12 * 2


def test_kv_cost_prices_ring_and_scratch_as_fixed():
    spec = _spec()
    config = _config(spec, max_running_req=3)
    per_page, fixed, page_tokens, min_reserve = QSAKVCache.kv_cost(config)
    assert per_page == spec_kv_bytes_per_token(spec, config) * 64
    assert page_tokens == 64 and min_reserve == 0
    row = 32 * 4 * 2
    assert fixed == 4 * row * (QSAKVCache.ring_capacity_for(4) + 1)


def test_unit_bytes_matches_the_cost_model():
    spec = _spec()
    config = _config(spec)
    pool = _pool()
    kv_bytes, swa_bytes = pool.unit_bytes()
    assert swa_bytes == 0
    # the scratch rows and the ring must NOT inflate the per-token slider
    assert kv_bytes == spec_kv_bytes_per_token(spec, config)
    assert kv_bytes * 64 == QSAKVCache.kv_cost(config)[0]


def test_resolve_pool_class_and_factory():
    from freetoken.kvcache import create_kvcache_pool, resolve_pool_class

    spec = _spec()
    mc = SimpleNamespace(
        model_is_mrope=False,
        num_layers=8, has_swa_attention=False, has_linear_attention=True,
        num_kv_heads=2, head_dim=64, dsv4_args=None,
    )
    mc.kv_cache_group_specs = lambda: (spec,)
    assert resolve_pool_class(mc) is QSAKVCache

    pool = create_kvcache_pool(
        mc, num_pages=4, page_size=64, dtype=torch.bfloat16, device=DEV, num_req_slots=4
    )
    assert isinstance(pool, QSAKVCache)
    assert pool._kv_buffer.shape[1] == 4  # not the model's 8 layers
    assert pool.cmp_k_cache(0).shape == (4 * 64 // 4 + 4, 32)

    with pytest.raises(ValueError, match="num_req_slots"):
        create_kvcache_pool(mc, num_pages=4, page_size=64, dtype=torch.bfloat16, device=DEV)


# ------------------------------------------------------------------------------- K/V in host RAM


def _host_config(**kw):
    config = _config(_spec(), max_running_req=1)
    config.model_config.qwen4_args = SimpleNamespace(index_budget=2048)
    config.kv_storage, config.kv_reserve_tokens, config.num_page_override = "host", 4096, None
    for name, value in kw.items():
        setattr(config, name, value)
    return config


def test_host_slots_hold_every_group_of_a_step(monkeypatch):
    monkeypatch.delenv("FREETOKEN_QSA_TOPK", raising=False)
    assert QSAKVCache.host_slots_for(_host_config(kv_storage="gpu")) == 0
    assert QSAKVCache.host_slots_for(_host_config()) == 2048
    assert QSAKVCache.host_slots_for(_host_config(decode_rows_per_req=5)) == 3072  # 5 x 513 groups
    assert QSAKVCache.host_slots_for(_host_config(max_running_req=4, decode_rows_per_req=2)) == 5120
    assert QSAKVCache.host_slots_for(_host_config(cuda_graph_max_bs=8)) == 5120  # a graph wider than the running requests


def test_growing_host_pages_is_checked_against_host_ram(monkeypatch):
    from freetoken.kvcache.base import CacheRebuildRejected

    config = _host_config(memory_ratio=0.9)
    monkeypatch.setattr(QSAKVCache.__mro__[1], "validate_rebuild", lambda self, *a, **kw: None)
    monkeypatch.setattr("freetoken.moe.host_banks.read_mem_available_bytes", lambda: 3 << 30)
    page = QSAKVCache.host_bytes_per_token(config) * 64
    live = object.__new__(QSAKVCache)
    live.group_cache = object()
    room = (1 << 30) // page
    live.validate_rebuild(config, num_pages=10 + room, current_num_pages=10)
    live.validate_rebuild(config, num_pages=5, current_num_pages=10)
    live.validate_rebuild(config, num_pages=None, current_num_pages=10)
    with pytest.raises(CacheRebuildRejected, match="host RAM"):
        live.validate_rebuild(config, num_pages=11 + room, current_num_pages=10)


def test_host_kv_cost_keeps_one_layer_on_the_gpu():
    gpu, host = _host_config(kv_storage="gpu"), _host_config()
    kv = QSAKVCache.host_bytes_per_token(host)
    assert kv == 2 * 2 * 64 * 2 * 4  # K and V, 2 heads, head_dim 64, bf16, 4 layers
    saved = QSAKVCache.kv_cost(gpu)[0] - QSAKVCache.kv_cost(host)[0]
    assert saved == 64 * (kv * 3 // 4 - 4)  # less one int32 per group and layer


def test_gpu_memory_does_not_size_host_pages():
    assert QSAKVCache.solve_num_pages(_host_config(), 1 << 34) == 4096 // 64
    assert QSAKVCache.solve_num_pages(_host_config(num_page_override=100), 1 << 34) == 100


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_host_pool_matches_its_cost_and_rebuilds():
    pool = QSAKVCache(num_kv_heads=2, num_layers=8, head_dim=64, num_pages=8, page_size=64, dtype=torch.bfloat16,
                      device=torch.device("cuda"), index_head_dim=32, num_index_layers=4, index_ratio=4, num_req_slots=4,
                      layer_ids=(1, 3, 5, 7), host_slots=16)
    config = _host_config()
    assert pool.unit_bytes()[0] * 64 == QSAKVCache.kv_cost(config)[0]
    assert pool._host.is_pinned() and not pool._kv_buffer.any()
    cache, k = pool.group_cache, torch.randn(64, 2, 64, dtype=torch.bfloat16, device="cuda")
    loc = torch.arange(64, 128, dtype=torch.int32, device="cuda")
    pool.store_kv(k.flatten(1), -k.flatten(1), loc, 3)
    for _ in range(3):  # each round evicts the one before
        for lo in (64, 96):
            want = torch.arange(lo, lo + 32, dtype=torch.int32, device="cuda")[None]
            ck, cv, table = cache.fetch(1, want)
            rows = table[0, want[0].long() // 4].long()
            assert (rows >= 0).all()
            assert torch.equal(ck[rows, want[0].long() % 4], k[want[0].long() - 64])
            assert torch.equal(cv[rows, want[0].long() % 4], -k[want[0].long() - 64])
    pool.store_kv((k + 1).flatten(1), k.flatten(1), loc, 3)  # rewritten slots must not be served from the cache
    ck, _, table = cache.fetch(1, loc[:8][None])
    assert torch.equal(ck[table[0, loc[:8].long() // 4].long(), loc[:8].long() % 4], (k + 1)[:8])
    pool.rebuild(4)
    assert pool._host.shape[2] == 4 and pool.group_cache is not cache and pool.group_cache.num_groups == 64


def test_host_storage_is_rejected_where_unsupported(monkeypatch):
    from freetoken.engine import engine as engine_module
    from freetoken.kvcache.format import NONE

    monkeypatch.setattr("freetoken.kernel.backend.is_rocm", lambda: False)
    monkeypatch.setattr(engine_module, "resolve_pool_class", lambda mc: QSAKVCache)

    def check(**kw):
        config = _host_config(**{"kv_format": NONE, "kv_cache_dtype": "auto", **kw})
        engine_module._validate_kv_storage(config, config.model_config)

    check()
    with pytest.raises(ValueError, match="compute dtype"):
        check(kv_format=SimpleNamespace(quantized=True), kv_cache_dtype="int8_per_token_head")
    with pytest.raises(ValueError, match="one NVIDIA GPU"):
        check(tp_info=SimpleNamespace(size=2))
    monkeypatch.setattr("freetoken.kernel.backend.is_rocm", lambda: True)
    with pytest.raises(ValueError, match="one NVIDIA GPU"):
        check()
    monkeypatch.setattr(engine_module, "resolve_pool_class", lambda mc: QSAKVCache.__mro__[1])
    with pytest.raises(ValueError, match="sparse attention"):
        check()
    check(kv_storage="gpu")


def test_adjust_config_checks_the_kv_storage():
    import inspect

    from freetoken.engine import engine as engine_module

    assert "_validate_kv_storage(config, model_config)" in inspect.getsource(engine_module._adjust_config)


def test_host_kv_counts_against_the_pin_budget(monkeypatch):
    from freetoken.engine import engine as engine_module

    monkeypatch.setattr(engine_module, "resolve_pool_class", lambda mc: QSAKVCache)
    per_token = QSAKVCache.host_bytes_per_token(_host_config())
    assert engine_module._host_kv_bytes(_host_config(kv_storage="gpu")) == 0
    assert engine_module._host_kv_bytes(_host_config()) == (4096 + 64) * per_token
    assert engine_module._host_kv_bytes(_host_config(num_page_override=10)) == (640 + 64) * per_token


def test_auto_cache_keeps_host_pages_at_the_reserve(monkeypatch):
    from freetoken.engine import engine as engine_module

    monkeypatch.setattr(engine_module, "state_pool_bytes", lambda config: 0)
    engine = engine_module.Engine.__new__(engine_module.Engine)
    engine._weights_bytes, engine._baseline_free, engine._pool_cls = 0, 1 << 30, QSAKVCache
    engine._spec_budget = lambda config: (0, 0)
    config = _host_config(memory_ratio=1.0, moe_prefill_overlap=False, kv_reserve_tokens=16384)
    config.model_config.num_experts, config.model_config.num_moe_layers = 4, 2
    banks = SimpleNamespace(sources={"w": [torch.zeros(4, 100, dtype=torch.uint8)] * 2})  # all 8 experts fit many times
    assert engine._resolve_auto_moe_cache_size(config, banks)[1] == 16384 // 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_create_kv_pool_honours_the_storage():
    from freetoken.kvcache import create_kv_pool

    for storage in ("gpu", "host"):
        config = _host_config(kv_storage=storage)
        mc = config.model_config
        mc.num_kv_heads, mc.head_dim, mc.dsv4_args = 2, 64, None
        pool = create_kv_pool(config, 4, torch.device("cuda"), torch.bfloat16)
        assert (pool.group_cache is not None) == (storage == "host")


def test_group_cache_serves_current_rows_under_random_rewrites_and_evictions(monkeypatch):
    """Includes a group that is rewritten, cached again in another slot, and then outlives its stale slot."""
    import random

    import freetoken.kernel.triton.kv_groups as kv_groups
    from freetoken.kvcache.host_kv import GroupCache

    def copy_rows(src, dst, src_row, dst_row, take):
        assert len(dst_row[take].unique()) == int(take.sum())
        dst[dst_row[take]] = src[src_row[take]]

    monkeypatch.setattr(kv_groups, "copy_rows", copy_rows)
    for seed in range(60):
        r = random.Random(seed)
        torch.manual_seed(seed)
        ratio, pages, rows, blocks = r.choice([1, 2, 4, 8]), r.randint(2, 20), r.randint(1, 4), r.randint(1, 12)
        n, width = pages * 64, blocks * ratio + ratio - 1
        slots = GroupCache.groups_per_step(rows, width, ratio) + r.choice([0, 0, r.randint(1, 40)])
        k = torch.randn(1, pages, 64, 1, 2)
        v = torch.randn_like(k)
        cache = GroupCache(k, v, slots, ratio, DEV)
        k_rows, v_rows = k.view(n, 1, 2), v.view(n, 1, 2)
        for _ in range(100):
            if r.random() < 0.6:
                loc = torch.randint(0, n, (r.randint(1, 3 * ratio),))
                k_rows[loc], v_rows[loc] = torch.randn(len(loc), 1, 2), torch.randn(len(loc), 1, 2)
                cache.invalidate(0, loc.to(torch.int32))
            want = torch.full((rows, width), -1, dtype=torch.int32)
            for row in want:
                among = n // ratio if r.random() < 0.5 else min(n // ratio, blocks * 2)
                whole = torch.randperm(among)[: r.randint(0, blocks)]
                partial = r.randrange(n // ratio) * ratio + torch.arange(r.randint(0, ratio - 1))
                tokens = torch.cat([(whole[:, None] * ratio + torch.arange(ratio)).flatten(), partial])
                row[: len(tokens)] = tokens.to(torch.int32)
            ck, cv, table = cache.fetch(0, want)
            slot = want[want >= 0].long()
            cached = table[0, slot // ratio].long()
            assert (cached >= 0).all(), f"seed {seed}: a group of this step is not resident"
            assert torch.equal(ck[cached, slot % ratio], k_rows[slot]) and torch.equal(cv[cached, slot % ratio], v_rows[slot])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_pool_uses_the_claimed_memory():
    from freetoken.engine.engine import _host_kv_bytes
    from freetoken.kvcache import create_kv_pool, host_kv

    config = _host_config(kv_reserve_tokens=250)
    mc = config.model_config
    mc.num_kv_heads, mc.head_dim, mc.dsv4_args = 2, 64, None
    for pages, reused in ((4, True), (5, False)):  # 250 tokens are 4 pages; a pool that needs more allocates its own
        host_kv.claim_host_kv(_host_kv_bytes(config))
        claimed = host_kv._claimed[0].data_ptr()
        pool = create_kv_pool(config, pages, torch.device("cuda"), torch.bfloat16)
        assert not reused or pool._host.data_ptr() == claimed
        assert not host_kv._claimed and pool._host.is_pinned() and not pool._kv_buffer.any()
        assert pool._host.shape[2] == pages + 1
