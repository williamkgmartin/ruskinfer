"""Early expert fetches of short prompts: what the GPU reads is always the right expert, whatever was guessed."""

import pytest
import torch

from freetoken.moe.offload_cache import OffloadMoeCache
from freetoken.moe.prefill_prefetch import RESERVED, PrefillPrefetch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
L, E, ROW = 6, 32, 64
_reads = []


def _cache(slots=160):
    """Every value of expert e of layer l is l * E + e, in pinned host banks."""
    cache = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=slots, device=torch.device("cuda"))
    value = torch.arange(L * E, dtype=torch.float32).view(L * E, 1, 1)
    bank = lambda rows: [value.expand(-1, rows, ROW)[l * E : (l + 1) * E].clone().pin_memory() for l in range(L)]
    cache.set_bank_sources({"gate_up": bank(32), "down": bank(16)})
    if not (PrefillPrefetch.usable(cache) and cache._resolve_batch_memcpy()):
        pytest.skip("no batched copies here")
    return cache


def _layer(cache, layer, experts, slow_gpu=False):
    """One layer of a short prompt; returns how many experts it had to fetch itself."""
    ids = torch.tensor(experts, dtype=torch.int32, device="cuda").view(-1, 1)
    slots = ids.clone()
    cache.begin_sparse_prefill(layer, ids.shape[0])
    cache.ensure_experts_prefill(layer, slots)
    cache.copy_missing()
    if slow_gpu:
        torch.cuda._sleep(20_000_000)
    # stands in for the GEMM: reads the slots on the main stream, before their next use is launched
    read = [bank[slots.long().view(-1)].float() for bank in cache.pool_bank_views(layer)]
    fetched = None if slow_gpu else int(cache.num_indices)  # reading it waits for the GPU
    cache.end_sparse_prefill(layer)
    _reads.append([(got, (layer * E + ids).float().view(-1, 1, 1).expand_as(got), layer) for got in read])
    if layer == L - 1 or not slow_gpu:
        while _reads:
            for got, want, at in _reads.pop():
                assert torch.equal(got, want), at
    return fetched


def _consistent(cache):
    """slot_for_id and id_of_slot are inverse to each other, and every listed slot holds its expert."""
    cache.prefill_prefetch.stream.synchronize()
    ids = cache.id_of_slot.long()
    listed = ids >= 0
    assert torch.equal(cache.slot_for_id.view(-1)[ids[listed]].long(), listed.nonzero().flatten())
    assert int((cache.slot_for_id >= 0).sum()) == int(listed.sum())
    for bank in cache.pool_bank_views(0):
        held = bank[listed].float()
        assert torch.equal(held, ids[listed].float().view(-1, 1, 1).expand_as(held))


@pytest.fixture(autouse=True)
def _many_guesses(monkeypatch):
    from freetoken.moe import prefill_prefetch

    monkeypatch.setattr(prefill_prefetch, "_PER_TOKEN", 0.5)


def test_every_layer_reads_its_own_experts():
    """Prompts with shifting favourites over a cache that evicts all the time; right and wrong guesses both occur."""
    cache, gen = _cache(), torch.Generator().manual_seed(0)
    for prompt in range(20):
        tokens = (12, 60, 200)[prompt % 3]
        for layer in range(L):
            skew = torch.rand(E, generator=torch.Generator().manual_seed(layer + prompt // 6)) ** 6
            _layer(cache, layer, torch.multinomial(skew, tokens, replacement=True, generator=gen).tolist())
        assert not (cache.usage == RESERVED).any() and not cache.prefill_prefetch.active
        _consistent(cache)


@pytest.mark.parametrize("slow", ["copies", "gemm"])
def test_copies_and_gemms_wait_for_each_other(monkeypatch, slow):
    """Early copies that take longer than a layer must land before it reads them, and must not overwrite the slots of a layer
    whose GEMM is still queued."""
    if slow == "copies":
        fetch = PrefillPrefetch.fetch

        def late(self, layer_id):
            with torch.cuda.stream(self.stream):
                torch.cuda._sleep(20_000_000)
            fetch(self, layer_id)

        monkeypatch.setattr(PrefillPrefetch, "fetch", late)
    cache = _cache()
    for prompt in range(4):
        for layer in range(L):
            _layer(cache, layer, [(e + 5 * prompt) % E for e in range(24)], slow_gpu=slow == "gemm")
    _consistent(cache)


def test_the_experts_of_earlier_prompts_are_fetched_early():
    """The same prompt again after its experts were evicted: from layer 1 on, nothing is left to fetch."""
    cache = _cache(slots=64)
    favourites = list(range(12)) * 2
    first = [_layer(cache, layer, favourites) for layer in range(L)]
    assert first == [12] * L
    cache.reset()
    assert [_layer(cache, layer, favourites) for layer in range(L)] == [12] + [0] * (L - 1)


@pytest.mark.parametrize("reset", [False, True])
def test_a_prompt_that_fails_halfway_leaves_no_wrong_expert(reset):
    cache = _cache()
    for layer in range(L):
        _layer(cache, layer, list(range(24)))
    for stop in range(1, L):
        for layer in range(stop):  # never reaches the last layer
            _layer(cache, layer, list(range(8, 32)))
        assert cache.prefill_prefetch.active
        if reset:
            cache.reset()
            assert not cache.prefill_prefetch.active
        # decode steps meanwhile: they must not be given a slot an early copy still writes to
        for layer in range(L):
            ids = torch.arange(4, dtype=torch.int32, device="cuda").view(1, 4)
            slots = ids.clone()
            cache.ensure_experts(layer, slots)
            cache.copy_missing()
            for bank in cache.pool_bank_views(layer):
                assert torch.equal(bank[slots.long()[0], 0, 0].float(), (layer * E + ids[0]).float()), (stop, layer)
        for layer in range(L):
            _layer(cache, layer, list(range(24)))
        assert not (cache.usage == RESERVED).any()
        _consistent(cache)


def test_a_dropped_cache_frees_its_memory_at_once():
    """No reference cycle: the garbage collector would free the GPU memory at any later moment, also inside a graph capture."""
    import gc
    import weakref

    cache = _cache()
    _layer(cache, 0, [1, 2])
    gone = weakref.ref(cache)
    gc.disable()
    try:
        del cache
        assert gone() is None
    finally:
        gc.enable()
