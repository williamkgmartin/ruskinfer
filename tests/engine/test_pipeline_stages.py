"""Pipeline stages: the layer split, the weight routing and the host-staged transfer between processes."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.multiprocessing as mp

from freetoken.models.qwen4_exp.config import parse_config
from freetoken.models.stage import slice_model_config, stage_bounds, stage_weights

from models.qwen4_exp.common import toy_hf_config


@pytest.mark.parametrize("layers,size,split,want", [
    (40, 2, (), [(0, 20), (20, 40)]),
    (41, 2, (), [(0, 20), (20, 41)]),
    (10, 3, (5, 3, 2), [(0, 5), (5, 8), (8, 10)]),
])
def test_stage_bounds(layers, size, split, want):
    assert stage_bounds(layers, size, split) == want


@pytest.mark.parametrize("size,split", [(2, (3,)), (2, (4, 5)), (2, (0, 8)), (9, ())])
def test_stage_bounds_rejects_bad_splits(size, split):
    with pytest.raises(ValueError):
        stage_bounds(8, size, split)


def test_stages_cover_every_layer_once():
    config = parse_config(toy_hf_config(8))
    stages = [slice_model_config(config, rank, 2) for rank in range(2)]
    for group in config.attention_groups:
        seen = []
        for s in stages:
            local = next(g for g in s.attention_groups if g.name == group.name)
            assert all(0 <= i < s.num_layers for i in local.layer_ids)
            assert not local.__dict__.get("num_index_layers") or local.num_index_layers == len(local.layer_ids)
            seen += [i + s.stage.first_layer for i in local.layer_ids]
        assert tuple(seen) == tuple(group.layer_ids)
    assert stages[0].slot_states and not stages[1].slot_states
    assert stages[0].qwen4_args.ple_layer_ids == (1,) and stages[1].qwen4_args.ple_layer_ids == ()


def test_ple_layer_must_be_on_the_first_stage():
    with pytest.raises(ValueError):
        slice_model_config(parse_config(toy_hf_config(8)), 0, 2, (1, 7))


def test_stage_weights_routes_each_tensor_once():
    config = parse_config(toy_hf_config(8))
    names = ["model.embed_tokens.weight", "lm_head.weight", "model.hyper_connection_mixer.hc_norm.weight"]
    names += [f"model.layers.{i}.mlp.gate.weight" for i in range(8)]
    got = [[n for n, _ in stage_weights(((n, None) for n in names), slice_model_config(config, r, 2).stage)] for r in range(2)]
    local = [f"model.layers.{i}.mlp.gate.weight" for i in range(4)]
    assert got[0] == ["model.embed_tokens.weight", *local]
    assert got[1] == ["lm_head.weight", "model.hyper_connection_mixer.hc_norm.weight", *local]


def _link_worker(rank: int, size: int, port: int, device: str) -> None:
    from freetoken.distributed.pipeline import StageLink

    torch.distributed.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size, timeout=timedelta(seconds=60)
    )
    link = StageLink(rank, size, 16, torch.bfloat16, torch.device(device), torch.distributed.group.WORLD)
    assert link.agree_min(10 + rank, 20 - rank) == [10, 20 - (size - 1)]
    for rows in (3, 300, 1):  # the staging buffer grows, then is reused
        want = (torch.arange(rows * 16) % 100).view(rows, 16).to(torch.bfloat16)  # small enough to stay exact
        x = want.to(device) if link.is_first else link.recv_hidden(rows)
        assert torch.equal(x.cpu(), want + rank)
        if not link.is_last:
            link.send_hidden(x + 1)
        tokens = link.share_tokens(torch.arange(rows, device=device) if link.is_last else None, rows)
        assert tokens.tolist() == list(range(rows))
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize("size", [2, 3])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))])
def test_link_between_processes(size, device):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_link_worker, args=(size, port, device), nprocs=size)


def _plan(extra, *, experts=7.0, vram=8.0, threads=16, ram=60.0, gpus=(), **kwargs):
    from freetoken.ruskin_serve import ModelSummary, ServeHardware, plan_serve

    hw = ServeHardware("RTX 2070 SUPER", vram, vram - 0.2, 64.0, ram, cpu_threads=threads, gpu_vram_gb=tuple((gb - 0.2, gb) for gb in gpus))
    ms = ModelSummary("qwen4exp", experts + 5.0, experts, 2.0, 3.0, has_nextn_mtp=True, has_expert_lora=False, num_layers=40)
    return plan_serve("m.gguf", hw, ms, extra_args=extra, **kwargs)


def _flag(plan, name):
    return plan.args[plan.args.index(name) + 1] if name in plan.args else None


def test_serve_plan_pools_vram_over_the_stages():
    one, two = _plan([]), _plan(["--pipeline-parallel-size", "2"])
    strategy = lambda plan: plan.args[plan.args.index("--moe-strategy") + 1]  # noqa: E731
    assert strategy(one) != "fused" and strategy(two) == "fused"
    assert "--speculative-algorithm" not in two.args
    assert two.args[two.args.index("--pipeline-parallel-size") + 1] == "2"
    assert "2 x RTX 2070 SUPER" in two.summary


def test_serve_plan_for_expert_parallelism():
    # a share that fits stays on its GPU; otherwise misses are fetched, unless the caches hold only a few of the experts
    for kwargs, want in (
        ({"experts": 5.0}, "fused"), ({"experts": 7.0}, "offload"), ({"experts": 50.0}, "hybrid"),
        ({"experts": 50.0, "threads": 4}, "offload"),  # 2 threads per GPU cannot compute experts in time
    ):
        assert _flag(_plan(["--expert-parallel-size", "2"], **kwargs), "--moe-strategy") == want, kwargs
    assert _flag(_plan([], threads=4), "--moe-strategy") == "offload"
    assert _flag(_plan([], threads=0), "--moe-strategy") == "hybrid"
    plan = _plan(["--expert-parallel-size", "2"])
    assert "--speculative-algorithm" in plan.args and "2 x RTX 2070 SUPER" in plan.summary
    with pytest.raises(SystemExit):
        _plan(["--ep-size=2"], preset="fast")


def test_serve_plan_keeps_split_experts_resident_over_drafts():
    two_16gb = {"experts": 18.4, "vram": 15.0, "max_seq_len": 32768}
    auto = _plan(["--expert-parallel-size", "2"], **two_16gb)
    assert _flag(auto, "--moe-strategy") == "fused" and "--speculative-algorithm" not in auto.args
    asked = _plan(["--expert-parallel-size", "2"], mtp=True, **two_16gb)
    assert _flag(asked, "--moe-strategy") == "offload" and "--speculative-algorithm" in asked.args
    short = _plan(["--expert-parallel-size", "2"], **{**two_16gb, "max_seq_len": 8192})
    assert _flag(short, "--moe-strategy") == "fused" and "--speculative-algorithm" in short.args


def test_serve_plan_for_unequal_gpus():
    ep, pp = ["--expert-parallel-size", "2"], ["--pipeline-parallel-size", "2"]
    for extra, flag, total in ((ep, "--expert-split", 100), (pp, "--pipeline-split", 40)):
        assert _flag(_plan(extra, gpus=(8.0, 8.0)), flag) is None
        assert _flag(_plan(extra, experts=9.0, gpus=(15.0, 15.5), vram=15.0), flag) is None
        plans = [_plan(extra, gpus=g, experts=9.0) for g in ((8.0, 16.0), (16.0, 8.0))]
        small_first, large_first = ([int(n) for n in _flag(p, flag).split(",")] for p in plans)
        assert small_first == large_first[::-1] and sum(small_first) == total and 0 < small_first[0] < total / 2
        # the large card makes room for what the small one cannot hold
        assert all(_flag(p, "--moe-strategy") == "fused" for p in plans)
        # one's own split stays, and is planned for as if every GPU were the small one
        assert _plan([*extra, flag, "20,20"], gpus=(8.0, 16.0), experts=9.0).args.count(flag) == 1
        # with experts left to fetch, shares by memory were no faster
        assert _flag(_plan(extra, gpus=(8.0, 16.0), experts=17.0), flag) is None
    assert _flag(_plan(ep, experts=9.0, gpus=(8.0, 8.0)), "--moe-strategy") == "offload"


def test_serve_plan_ngram_table_backend():
    assert _flag(_plan([], ram=60.0), "--ple-backend") == "cached"
    assert _flag(_plan([], ram=11.0), "--ple-backend") == "disk"  # the experts leave no room for it
    assert _flag(_plan([], ram=9.0), "--ple-backend") == "disk"  # mapped experts need the page cache


@pytest.mark.parametrize("flag", ["--expert-parallel-size", "--pipeline-parallel-size"])
def test_serve_plan_passes_adapters_on(flag):
    plan = _plan([flag, "2"], lora_paths=["a.gguf"])
    assert "--lora" in plan.args and plan.args[plan.args.index(flag) + 1] == "2"


@pytest.mark.parametrize("kwargs", [{"mtp": True}])
def test_serve_plan_rejects_unsupported_pipeline_features(kwargs):
    with pytest.raises(SystemExit):
        _plan(["--pp-size=2"], **kwargs)


@pytest.mark.parametrize("kw", [{"pipeline_size": 2}, {"expert_parallel_size": 2}])
def test_kv_in_host_ram_needs_one_gpu(kw):
    from freetoken.distributed import DistributedInfo
    from freetoken.engine.config import EngineConfig

    with pytest.raises(ValueError, match="--kv-storage host"):
        EngineConfig(model_path="m", tp_info=DistributedInfo(0, 2), dtype=torch.bfloat16, kv_storage="host", **kw)
