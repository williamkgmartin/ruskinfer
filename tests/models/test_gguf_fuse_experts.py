"""fuse_experts: in-place gate+up -> ffn_gate_up_exps rewrite of a GGUF shard (layout, offsets, crash resume)."""

import json
import shutil
import struct

import numpy as np
import torch
import pytest

from freetoken.models.gguf import fuse_experts as fx

Q8_0 = 8  # 32 values per 34-byte block
F32 = 0
K, I, E = 64, 4, 4  # hidden, intermediate rows, experts
ROW = (K // 32) * 34


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _write(path, tensors, kvs):
    """tensors: list of (name, dims, type, bytes); kvs: list of raw KV bytes (key included)."""
    infos, data, off = b"", b"", 0
    for name, dims, t, raw in tensors:
        pad = (-off) % 32
        data += b"\0" * pad
        off += pad
        infos += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", t, off)
        data += raw
        off += len(raw)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    head += b"\0" * ((-len(head)) % 32)
    path.write_bytes(head + data)


def _model(path, rng):
    def exps(rows):
        return rng.integers(0, 256, size=E * rows * ROW, dtype=np.uint8).tobytes()

    t = {
        "blk.0.ffn_down_exps.weight": ([64, K, E], Q8_0, rng.integers(0, 256, size=E * K * 68, dtype=np.uint8).tobytes()),
        "blk.0.ffn_gate_exps.weight": ([K, I, E], Q8_0, exps(I)),
        "blk.0.ffn_up_exps.weight": ([K, I, E], Q8_0, exps(I)),
        "blk.0.attn_norm.weight": ([K], F32, np.arange(K, dtype=np.float32).tobytes()),
        # layer 1: gate and up not adjacent (norm in between) -> left alone
        "blk.1.ffn_gate_exps.weight": ([K, I, E], Q8_0, exps(I)),
        "blk.1.attn_norm.weight": ([K], F32, np.ones(K, dtype=np.float32).tobytes()),
        "blk.1.ffn_up_exps.weight": ([K, I, E], Q8_0, exps(I)),
    }
    kvs = [
        _s("general.architecture") + struct.pack("<I", 8) + _s("qwen4exp"),
        _s("split.tensors.count") + struct.pack("<IH", 2, 7),
    ]
    _write(path, [(n, d, ty, raw) for n, (d, ty, raw) in t.items()], kvs)
    return t


def _tensor_bytes(path, name):
    from freetoken.third_party.gguf import GGUFReader

    r = GGUFReader(str(path))
    (t,) = [t for t in r.tensors if t.name == name]
    return np.asarray(t.data).tobytes(), [int(x) for x in t.shape], r


def test_fuse_rewrites_layout_in_place(tmp_path):
    rng = np.random.default_rng(0)
    p = tmp_path / "m.gguf"
    t = _model(p, rng)
    size, before = p.stat().st_size, fx.read_header(str(p))
    assert fx.fuse_shard(str(p), log=lambda *_: None) == 1
    assert p.stat().st_size == size
    after = fx.read_header(str(p))
    assert after.data_offset == before.data_offset
    names = [x.name for x in after.tensors]
    assert "blk.0.ffn_gate_up_exps.weight" in names and "blk.0.ffn_up_exps.weight" not in names
    assert "blk.1.ffn_gate_exps.weight" in names and "blk.1.ffn_up_exps.weight" in names
    fused, shape, _ = _tensor_bytes(p, "blk.0.ffn_gate_up_exps.weight")
    assert shape == [K, 2 * I, E]
    g = np.frombuffer(t["blk.0.ffn_gate_exps.weight"][2], np.uint8).reshape(E, -1)
    u = np.frombuffer(t["blk.0.ffn_up_exps.weight"][2], np.uint8).reshape(E, -1)
    assert fused == np.concatenate([g, u], axis=1).tobytes()
    # every other tensor kept its bytes
    for name in ("blk.0.ffn_down_exps.weight", "blk.0.attn_norm.weight", "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight"):
        assert _tensor_bytes(p, name)[0] == t[name][2], name
    assert fx.verify_shard(str(p), log=lambda *_: None)
    # a second run is a no-op
    assert fx.fuse_shard(str(p), log=lambda *_: None) == 0


def test_freetoken_index_reads_fused_rows(tmp_path):
    from freetoken.models.gguf.experts import _expert_rows
    from freetoken.models.gguf.reader import gguf_tensor_index

    rng = np.random.default_rng(1)
    p = tmp_path / "m.gguf"
    t = _model(p, rng)
    fx.fuse_shard(str(p), log=lambda *_: None)
    rows = _expert_rows(gguf_tensor_index(str(p))["blk.0.ffn_gate_up_exps.weight"])
    assert tuple(rows.shape) == (E, 2 * I, ROW)
    gate = np.frombuffer(t["blk.0.ffn_gate_exps.weight"][2], np.uint8).reshape(E, I, ROW)
    assert (rows[:, :I].numpy() == gate).all()


def test_split_tensor_count_updated(tmp_path):
    rng = np.random.default_rng(2)
    p = tmp_path / "m.gguf"
    _model(p, rng)
    assert fx.main([str(p)]) == 0
    _, _, r = _tensor_bytes(p, "blk.0.attn_norm.weight")
    assert int(r.fields["split.tensors.count"].parts[-1][0]) == 6


def test_interrupted_layer_needs_pristine_copy(tmp_path):
    rng = np.random.default_rng(3)
    p = tmp_path / "m.gguf"
    t = _model(p, rng)
    pristine = tmp_path / "pristine"
    pristine.mkdir()
    shutil.copy(p, pristine / "m.gguf")
    # simulate a crash mid-write: hashes recorded, layer marked writing, its bytes half-overwritten
    h = fx.read_header(str(p))
    (gate, _, nbytes), = fx.fusable_layers(h).values()
    off = h.data_offset + gate.offset
    import hashlib

    orig = p.read_bytes()[off : off + 2 * nbytes]
    journal = {"data_offset": h.data_offset, "layers": {"0": {"offset": off, "nbytes": 2 * nbytes, "experts": E, "state": "writing",
                                                              "sha256": hashlib.sha256(orig).hexdigest()}}}
    (tmp_path / "m.gguf.fuse-journal.json").write_text(json.dumps(journal))
    with open(p, "r+b") as f:
        f.seek(off)
        f.write(b"\xff" * nbytes)
    with pytest.raises(RuntimeError, match="interrupted"):
        fx.fuse_shard(str(p), log=lambda *_: None)
    assert fx.fuse_shard(str(p), restore_from=str(pristine), log=lambda *_: None) == 1
    fused, _, _ = _tensor_bytes(p, "blk.0.ffn_gate_up_exps.weight")
    g = np.frombuffer(t["blk.0.ffn_gate_exps.weight"][2], np.uint8).reshape(E, -1)
    u = np.frombuffer(t["blk.0.ffn_up_exps.weight"][2], np.uint8).reshape(E, -1)
    assert fused == np.concatenate([g, u], axis=1).tobytes()


def _bank_model(path, rng, layers=2):
    """Q8_0 experts with H=64, I=32, E=4 on ``layers`` MoE layers; gate/up back to back so every layer fuses."""
    H, I2 = 64, 32
    tensors = []
    for l in range(layers):
        gu = lambda: rng.integers(0, 256, size=E * I2 * (H // 32) * 34, dtype=np.uint8).tobytes()
        tensors += [
            (f"blk.{l}.ffn_down_exps.weight", [I2, H, E], Q8_0, rng.integers(0, 256, size=E * H * 34, dtype=np.uint8).tobytes()),
            (f"blk.{l}.ffn_gate_exps.weight", [H, I2, E], Q8_0, gu()),
            (f"blk.{l}.ffn_up_exps.weight", [H, I2, E], Q8_0, gu()),
        ]
    _write(path, tensors, [_s("general.architecture") + struct.pack("<I", 8) + _s("qwen4exp")])


def _load(path, mapped):
    from freetoken.models.gguf.experts import load_gguf_expert_banks
    from freetoken.moe.host_banks import HostResidency, requested_residency

    plan = [HostResidency.PAGEABLE.value] * 2 if mapped else None
    with requested_residency(plan):
        return load_gguf_expert_banks(str(path), 2, mapped=mapped)


def test_mapped_banks_match_copied_banks(tmp_path):
    rng = np.random.default_rng(4)
    orig, fused = tmp_path / "orig.gguf", tmp_path / "fused.gguf"
    _bank_model(orig, rng)
    shutil.copy(orig, fused)
    fx.fuse_shard(str(fused), log=lambda *_: None)
    ref, got = _load(orig, mapped=False), _load(fused, mapped=True)
    assert got.layer_residency == ["pageable", "pageable"]
    for role in ("gate_up", "down"):
        for a, b in zip(ref.sources[role], got.sources[role]):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert torch.equal(a, b), role
    # zero copy: the mapped gate_up bank is a view of the file, at the fused tensor's offset
    from freetoken.models.gguf.reader import gguf_tensor_index

    info = gguf_tensor_index(str(fused))["blk.1.ffn_gate_up_exps.weight"]
    assert got.sources["gate_up"][1].numpy().tobytes() == fused.read_bytes()[info.offset : info.offset + info.nbytes]
    assert not got.sources["gate_up"][1].is_pinned()


def test_mapped_copies_unfused_layers(tmp_path):
    rng = np.random.default_rng(5)
    p = tmp_path / "m.gguf"
    _bank_model(p, rng)
    ref, got = _load(p, mapped=False), _load(p, mapped=True)  # unfused quantized layers zero-copy map via split_sources
    assert got.layer_residency == ["pageable", "pageable"]
    assert got.split_sources is not None and set(got.split_sources["gate_up"]) == {0, 1}
    for l in range(2):
        assert got.sources["gate_up"][l].is_meta
        g_t, u_t = got.split_sources["gate_up"][l]
        assert not g_t.is_pinned() and not u_t.is_pinned()
        assert torch.equal(torch.cat([g_t, u_t], dim=1), ref.sources["gate_up"][l])
        assert torch.equal(got.sources["down"][l], ref.sources["down"][l])
