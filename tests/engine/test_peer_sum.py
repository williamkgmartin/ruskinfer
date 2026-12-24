"""PeerSum between processes sharing one GPU: eager, chunked and replayed from a CUDA graph."""

from __future__ import annotations

import socket
import time
from datetime import timedelta

import pytest
import torch
import torch.multiprocessing as mp

ROWS, WIDTH = 32, 64


def _part(rank: int, step: int, rows: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1000 * step + rank)
    return torch.randn(rows, WIDTH, generator=gen).to(torch.bfloat16)


def _want(size: int, step: int, rows: int) -> torch.Tensor:
    return sum(_part(r, step, rows).float() for r in range(size)).to(torch.bfloat16)


def _worker(rank: int, size: int, port: int) -> None:
    from freetoken.distributed.peer import PeerSum, PhaseTimer

    torch.distributed.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size, timeout=timedelta(seconds=60)
    )
    device = torch.device("cuda")
    peer = PeerSum(rank, size, ROWS, WIDTH, torch.bfloat16, device, torch.distributed.group.WORLD)
    peer.timer = PhaseTimer()
    for step, rows in enumerate((1, ROWS, 3, 2 * ROWS + 5)):
        assert torch.equal(peer.sum(_part(rank, step, rows).to(device)).cpu(), _want(size, step, rows))

    for rows in (2, ROWS + 3):
        got = peer.gather(_part(rank, 9, rows).to(device))
        assert all(torch.equal(got[r].cpu(), _part(r, 9, rows)) for r in range(size))

    line = peer.timer.report()
    assert line.startswith("9 sums, each: wait for reader") and all(p in line for p in ("send", "wait for peer", "receive")), line
    assert peer.timer.report() is None

    # two dependent sums per replay, as consecutive layers are; ranks reach them at different times
    x = torch.zeros(4, WIDTH, dtype=torch.bfloat16, device=device)
    graph = torch.cuda.CUDAGraph()
    peer.sum(peer.sum(x))
    with torch.cuda.graph(graph):
        out = peer.sum(peer.sum(x) * (rank + 1))
    for step in range(20):
        if step % 5 == rank:
            time.sleep(0.02)
        x.copy_(_part(rank, step, 4))
        graph.replay()
        first = _want(size, step, 4)
        want = sum((first * (r + 1)).float() for r in range(size)).to(torch.bfloat16)
        assert torch.equal(out.cpu(), want), step
    peer.close()
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("size", [2, 3])
def test_peer_sum(size):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(size, port), nprocs=size)
