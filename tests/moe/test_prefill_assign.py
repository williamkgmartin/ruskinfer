"""The assignment of a short prompt's experts: the kernel against the tensor-op version, and the rules both follow."""

import pytest
import torch

from freetoken.moe import offload_kernels
from freetoken.moe.offload_cache import OffloadMoeCache
from freetoken.moe.prefill_prefetch import RESERVED

STATE = ("slot_for_id", "id_of_slot", "usage", "step", "num_indices")


def _cache(L, E, slots, device="cuda", pools=None, cost=None):
    split = dict(pool_of_layer=[i % len(pools) for i in range(L)], pool_sizes=pools) if pools else {}
    cache = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=slots, device=torch.device(device), **split)
    if cost is not None:
        cache.prefill_cpu_cost = [cost] * L
    return cache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("E,slots,pools", [
    (32, 32, None), (32, 40, None), (32, 700, None), (256, 1601, None), (256, 300, None), (300, 2000, None),
    (900, 1000, None), (32, 128, [96, 32]), (32, 137, [64, 40, 33]),
])
@pytest.mark.parametrize("cost", [None, (0.36, 0.21), (3.0, 1.0), (0.01, 0.0)])
def test_kernel_matches_the_tensor_ops(E, slots, pools, cost):
    """Over prompts, decode-like steps and early fetches, every state tensor, the copy plan and the routes are equal."""
    L = 5
    a, b = (_cache(L, E, slots, pools=pools, cost=cost) for _ in range(2))
    pop = [torch.zeros(L, E, device="cuda") for _ in range(2)]
    gen = torch.Generator().manual_seed(E + slots)
    for prompt in range(12):
        tokens = (1, 5, 40, 300, 1000)[prompt % 5]
        skew = torch.rand(E, generator=gen) ** (1 + prompt % 3 * 4)
        held = torch.empty(0, dtype=torch.long)
        if pools is None and prompt % 2 and slots > E + 8:  # some slots set aside, holding this layer's early fetches
            held = torch.randperm(slots, generator=gen)[:8].cuda()
            for c in (a, b):
                old = c.id_of_slot[held]
                c.slot_for_id.view(-1)[old[old >= 0].long()] = -1
                c.id_of_slot[held], c.usage[held] = -1, RESERVED
        for layer in range(L):
            ids = torch.multinomial(skew.expand(tokens, E), 4, generator=gen).int().cuda()
            w = torch.rand(tokens, 4, generator=gen).cuda()
            early = None
            if held.numel():
                free = (a.slot_for_id[layer] < 0).nonzero().flatten()[:8]
                early = (free.int(), held[: free.numel()].int())
            position = a.next_sparse_prefill_position(layer)
            costs = None if cost is None else tuple(round(x * 1024) for x in (*cost, 0.03 * tokens))
            got, want = ids.clone(), ids.clone()
            args = lambda p: (w if cost else None, bool(prompt % 3 == 0), position, costs or (0, 0, 0), p[layer], early)
            r = offload_kernels._assign_prefill_kernel(a, layer, got, *args(pop[0]))
            s = offload_kernels._assign_prefill_ops(b, layer, want, *args(pop[1]))
            where = (prompt, layer)
            assert torch.equal(got, want), where
            for name in STATE:
                assert torch.equal(getattr(a, name), getattr(b, name)), (*where, name)
            n = int(a.num_indices)
            for name in ("evict_slots", "src_indices"):
                assert torch.equal(getattr(a, name)[:n], getattr(b, name)[:n]), (*where, name)
            torch.testing.assert_close(pop[0], pop[1], rtol=1e-5, atol=0)
            if cost is not None:
                assert torch.equal(r.gpu_w, s.gpu_w) and torch.equal(r.cpu_ids, s.cpu_ids), where
        for c in (a, b):
            c.usage[held] = 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))])
def test_a_prompt_does_not_evict_the_layers_still_to_come(device):
    """Each layer needs 8 of 32 experts and half the experts of every layer are cached. The prompt needs more slots than there are: with
    plain LRU the first layers would throw out the cached experts of the last ones and nothing would hit."""
    L, E = 8, 32
    cache = _cache(L, E, 48, device)
    ask = lambda layer, experts: torch.tensor([experts], dtype=torch.int32, device=device)
    for layer in range(L):
        cache.ensure_experts_prefill(layer, ask(layer, [0, 1, 2, 3]))
    missed = []
    for layer in range(L):
        ids = ask(layer, [0, 1, 2, 3, *range(4 + layer, 16 + layer)])
        want = ids + layer * E
        cache.ensure_experts_prefill(layer, ids)
        missed.append(int(cache.num_indices))
        assert torch.equal(cache.id_of_slot[ids.long()], want)
    assert missed == [12] * L


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))])
def test_the_cpu_takes_the_experts_with_the_fewest_tokens(device):
    """Experts 0..7 have 1, 1, 2, 2, 20, 20, 20, 20 tokens. At 0.25 fetches per expert and 0.25 per further token the CPU
    is done with the first four after 1.5 fetches; a 20-token expert would take it 5 more."""
    cache = _cache(1, 8, 16, device, cost=(0.25, 0.25))
    per = [1, 1, 2, 2, 20, 20, 20, 20]
    ids = torch.tensor([e for e, n in enumerate(per) for _ in range(n)], dtype=torch.int32, device=device).view(-1, 2)
    w = torch.rand(ids.shape, device=device)
    slots = ids.clone()
    routes = cache.ensure_experts_prefill(0, slots, w)
    cpu = ids < 4
    assert int(cache.num_indices) == 4 and sorted(cache.src_indices[:4].tolist()) == [4, 5, 6, 7]
    assert torch.equal(routes.cpu_ids, torch.where(cpu, ids, -1))
    assert torch.equal(routes.gpu_w, torch.where(cpu, 0, w)) and torch.equal(slots < 0, cpu)
    assert torch.equal(cache.id_of_slot[slots[~cpu].long()], ids[~cpu])
