"""CPU tests for the adapter GGUF format RuskInfer reads: the ``ruskin.lora_map.version`` gate and F16/BF16 adapter
tensors (``ruskin export --dtype``) decoded to the exact values written. Application on a model is test_ruskinfer.py."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from freetoken import lora as ft_lora
from freetoken.models.gguf.reader import gguf_tensor_index, load_gguf_metadata
from freetoken.models.gguf.tensors import table_matrix

F32, F16, BF16 = 0, 1, 30
KV_U32, KV_F32, KV_STRING = 4, 6, 8


def _write(path: Path, kv: dict[str, object], tensors: dict[str, tuple[int, np.ndarray, bytes]]) -> Path:
    """Minimal GGUF v3 writer (independent of gguf-py): ``tensors`` maps name -> (ggml type, numpy-order array, raw)."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for name, value in kv.items():
        key = name.encode()
        out += struct.pack("<Q", len(key)) + key
        if isinstance(value, str):
            out += struct.pack("<IQ", KV_STRING, len(value)) + value.encode()
        elif isinstance(value, float):
            out += struct.pack("<If", KV_F32, value)
        else:
            out += struct.pack("<II", KV_U32, value)
    data = bytearray()
    infos = []
    for name, (ggml_type, arr, raw) in tensors.items():
        infos.append((name, ggml_type, tuple(reversed(arr.shape)), len(data)))
        data += raw + b"\0" * (-len(raw) % 32)
    for name, ggml_type, ne, offset in infos:
        nb = name.encode()
        out += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(ne))
        out += b"".join(struct.pack("<Q", d) for d in ne) + struct.pack("<IQ", ggml_type, offset)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(bytes(out + data))
    return path


def _bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bf16 bit patterns (finite inputs)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


ADAPTER_KV = {"general.architecture": "qwen3moe", "general.type": "adapter", "adapter.type": "lora", "adapter.lora.alpha": 8.0}


@pytest.mark.parametrize("version", [None, 1])
def test_lora_map_version_accepted(tmp_path, version):
    kv = dict(ADAPTER_KV)
    if version is not None:
        kv[ft_lora.LORA_MAP_VERSION_KEY] = version
    p = _write(tmp_path / "a.gguf", kv, {})
    meta = load_gguf_metadata(str(p))
    assert ft_lora.check_lora_map_version(str(p), meta) == 1


@pytest.mark.parametrize("bad", [0, ft_lora.LORA_MAP_VERSION + 1, 99, "1.5", None])
def test_lora_map_version_refused(bad):
    meta = {ft_lora.LORA_MAP_VERSION_KEY: bad}
    with pytest.raises(ValueError, match="lora_map|map version"):
        ft_lora.check_lora_map_version("a.gguf", meta)


def test_lora_map_version_key_matches_ruskin_export():
    """The key and version RuskInfer reads must be the ones ``ruskin export`` writes (when ruskin is installed)."""
    export = pytest.importorskip("ruskin.export")
    assert ft_lora.LORA_MAP_VERSION_KEY == export.LORA_MAP_VERSION_KEY
    assert ft_lora.LORA_MAP_VERSION == export.LORA_MAP_VERSION


def test_f16_bf16_adapter_tensors_decode_exactly(tmp_path):
    rng = np.random.default_rng(0)
    a = (rng.standard_normal((4, 16)) * 0.3).astype(np.float32)
    b = (rng.standard_normal((8, 4)) * 0.3).astype(np.float32)
    e = (rng.standard_normal((3, 4, 16)) * 0.3).astype(np.float32)  # a routed-expert lora_a [E, r, in]
    f16 = a.astype(np.float16)
    bf = _bf16_bits(b)
    bf_e = _bf16_bits(e)
    p = _write(tmp_path / "a.gguf", ADAPTER_KV, {
        "blk.0.attn_q.weight.lora_a": (F16, a, f16.tobytes()),
        "blk.0.attn_q.weight.lora_b": (BF16, b, bf.tobytes()),
        "blk.0.ffn_gate_exps.weight.lora_a": (BF16, e, bf_e.tobytes()),
        "blk.0.ffn_down_exps.weight.lora_a": (F32, e, e.tobytes()),
    })
    idx = gguf_tensor_index(str(p))
    got_a = table_matrix(idx["blk.0.attn_q.weight.lora_a"]).float().numpy()
    got_b = table_matrix(idx["blk.0.attn_q.weight.lora_b"]).float().numpy()
    got_e = table_matrix(idx["blk.0.ffn_gate_exps.weight.lora_a"]).float().numpy()
    got_f = table_matrix(idx["blk.0.ffn_down_exps.weight.lora_a"]).float().numpy()
    np.testing.assert_array_equal(got_a, f16.astype(np.float32))
    np.testing.assert_array_equal(got_b, (bf.astype(np.uint32) << 16).view(np.float32))
    np.testing.assert_array_equal(got_e, (bf_e.astype(np.uint32) << 16).view(np.float32).reshape(e.shape))
    np.testing.assert_array_equal(got_f, e)
    assert np.abs(got_b - b).max() <= np.abs(b).max() * 2.0**-8  # rounded, not garbage
