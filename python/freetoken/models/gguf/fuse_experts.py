"""Fuse a GGUF's routed-expert ``ffn_gate_exps`` + ``ffn_up_exps`` into llama.cpp's merged ``ffn_gate_up_exps``, in place.

Why: freetoken's expert banks hold each expert's gate rows then its up rows (``gate_up [E, 2I, row]``). A file that already
stores that layout can be served straight from its mmap (``--moe-mapped-experts``): the page cache, not a host-RAM copy,
holds the hot experts, so a model whose experts exceed RAM still serves. llama.cpp and ruskin read the merged tensor too.

How: per layer whose gate and up tensors sit back to back in one shard with one ggml type, the two tensors' bytes
(``gate [E, I, row]`` then ``up [E, I, row]``) are rewritten in the same byte range as ``[E, 2I, row]``, then the header
renames gate to ``ffn_gate_up_exps`` with ``ne = (K, 2I, E)`` and drops the up entry. A padding KV keeps the header the
same length, so every tensor offset and the data section stay where they were. Layers that cannot be fused (split across
shards, mixed types) are left as they are; the loaders handle both forms per layer.

Crash safety: before any byte moves, ``<shard>.fuse-journal.json`` records each layer's sha256 of the original bytes;
each layer is marked ``writing`` then ``done`` after an fsync, and the header is rewritten last. Re-running resumes:
``done`` layers are checked against their recorded hash, a ``writing`` layer is reported (restore it from a pristine copy
with ``--restore-from``). ``--verify`` re-reads every fused layer, de-interleaves it and checks the original hash.

    python -m freetoken.models.gguf.fuse_experts SHARD.gguf [SHARD.gguf ...] [--restore-from DIR] [--verify]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from dataclasses import dataclass

_GGUF_MAGIC = b"GGUF"
# GGUF value type -> struct format of a scalar (strings and arrays are handled apart)
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9
PAD_KEY = "freetoken.header_pad"
FUSED_KEY = "freetoken.fused_gate_up_exps"
_EXPS = re.compile(r"^blk\.(\d+)\.ffn_(gate|up)_exps\.weight$")


@dataclass
class TensorInfo:
    name: str
    dims: list[int]
    ggml_type: int
    offset: int  # relative to the data section


@dataclass
class Header:
    version: int
    kvs: list[tuple[str, bytes]]  # (key, raw bytes of the whole KV entry, key included)
    tensors: list[TensorInfo]
    header_end: int
    data_offset: int
    alignment: int


class _Cursor:
    def __init__(self, f):
        self.f = f

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        return self.read(self.u64()).decode("utf-8")

    def skip_value(self, vtype: int) -> object:
        if vtype in _SCALAR:
            return struct.unpack(_SCALAR[vtype], self.read(struct.calcsize(_SCALAR[vtype])))[0]
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            itype, n = self.u32(), self.u64()
            if itype in _SCALAR:
                self.read(n * struct.calcsize(_SCALAR[itype]))
            else:
                for _ in range(n):
                    self.skip_value(itype)
            return None
        raise ValueError(f"unknown GGUF value type {vtype}")


def read_header(path: str) -> Header:
    with open(path, "rb") as f:
        c = _Cursor(f)
        if c.read(4) != _GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file")
        version = c.u32()
        if version < 2:
            raise ValueError(f"{path}: GGUF v{version} is not supported")
        n_tensors, n_kv = c.u64(), c.u64()
        kvs, alignment = [], 32
        for _ in range(n_kv):
            start = f.tell()
            key = c.string()
            vtype = c.u32()
            value = c.skip_value(vtype)
            if key == "general.alignment":
                alignment = int(value)
            end = f.tell()
            f.seek(start)
            kvs.append((key, f.read(end - start)))
        tensors = []
        for _ in range(n_tensors):
            name = c.string()
            dims = [c.u64() for _ in range(c.u32())]
            ggml_type, offset = c.u32(), c.u64()
            tensors.append(TensorInfo(name, dims, ggml_type, offset))
        header_end = f.tell()
    return Header(version, kvs, tensors, header_end, -(-header_end // alignment) * alignment, alignment)


def _string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_string(key: str, value: str) -> bytes:
    return _string(key) + struct.pack("<I", _STRING) + _string(value)


def _kv_u32_array(key: str, values: list[int]) -> bytes:
    return _string(key) + struct.pack("<IIQ", _ARRAY, 4, len(values)) + b"".join(struct.pack("<I", v) for v in values)


def _tensor_info(t: TensorInfo) -> bytes:
    return _string(t.name) + struct.pack("<I", len(t.dims)) + b"".join(struct.pack("<Q", d) for d in t.dims) + struct.pack("<IQ", t.ggml_type, t.offset)


def build_header(h: Header, kvs: list[tuple[str, bytes]], tensors: list[TensorInfo]) -> bytes:
    """The header bytes for ``kvs`` + ``tensors``, padded with a PAD_KEY string so it ends exactly at ``h.data_offset``."""
    kvs = [(k, raw) for k, raw in kvs if k != PAD_KEY]

    def assemble(extra: list[bytes]) -> bytes:
        body = b"".join(raw for _, raw in kvs) + b"".join(extra)
        return (
            _GGUF_MAGIC
            + struct.pack("<IQQ", h.version, len(tensors), len(kvs) + len(extra))
            + body
            + b"".join(_tensor_info(t) for t in tensors)
        )

    bare = assemble([_kv_string(PAD_KEY, "")])
    room = h.data_offset - len(bare)
    if room < 0:
        raise ValueError(f"the rewritten header is {-room} bytes longer than the original; cannot keep the data offset")
    out = assemble([_kv_string(PAD_KEY, " " * room)])
    assert len(out) == h.data_offset, (len(out), h.data_offset)
    return out


def _type_row_bytes(ggml_type: int, k: int) -> int:
    from freetoken.layers.quantization.ggml_types import row_bytes

    return row_bytes(ggml_type, k)


def fusable_layers(h: Header) -> dict[int, tuple[TensorInfo, TensorInfo, int]]:
    """layer -> (gate, up, bytes of one of them) for gate/up pairs that sit back to back with one type."""
    by = {}
    for t in h.tensors:
        m = _EXPS.match(t.name)
        if m:
            by[(int(m.group(1)), m.group(2))] = t
    out = {}
    for (layer, role), gate in sorted(by.items()):
        if role != "gate" or (layer, "up") not in by:
            continue
        up = by[(layer, "up")]
        if gate.ggml_type != up.ggml_type or gate.dims != up.dims or len(gate.dims) != 3:
            continue
        k, rows, experts = gate.dims
        nbytes = experts * rows * _type_row_bytes(gate.ggml_type, k)
        if up.offset != gate.offset + nbytes:
            continue
        out[layer] = (gate, up, nbytes)
    return out


def _journal_path(path: str) -> str:
    return path + ".fuse-journal.json"


def _load_journal(path: str) -> dict:
    try:
        with open(_journal_path(path)) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _save_journal(path: str, journal: dict) -> None:
    tmp = _journal_path(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(journal, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, _journal_path(path))


def _pread(fd: int, n: int, off: int) -> bytes:
    chunks, done = [], 0
    while done < n:
        b = os.pread(fd, min(n - done, 1 << 30), off + done)
        if not b:
            raise OSError(f"short read at {off + done}")
        chunks.append(b)
        done += len(b)
    return b"".join(chunks)


def _pwrite(fd: int, data, off: int) -> None:
    view, done = memoryview(data), 0
    while done < len(view):
        done += os.pwrite(fd, view[done:], off + done)


def _interleave(gate: bytes, up: bytes, experts: int):
    import numpy as np

    g = np.frombuffer(gate, dtype=np.uint8).reshape(experts, -1)
    u = np.frombuffer(up, dtype=np.uint8).reshape(experts, -1)
    return np.ascontiguousarray(np.concatenate([g, u], axis=1))


def _deinterleave_hash(fused: bytes, experts: int) -> str:
    import numpy as np

    f = np.frombuffer(fused, dtype=np.uint8).reshape(experts, -1)
    half = f.shape[1] // 2
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(f[:, :half]).tobytes())
    h.update(np.ascontiguousarray(f[:, half:]).tobytes())
    return h.hexdigest()


def fuse_shard(path: str, *, restore_from: str | None = None, log=print) -> int:
    """Fuse every fusable layer of one shard in place; returns the number of layers fused (0 when already done)."""
    h = read_header(path)
    journal = _load_journal(path)
    if any(k == FUSED_KEY for k, _ in h.kvs):
        log(f"{os.path.basename(path)}: already fused ({len(journal.get('layers', {}))} layers)")
        return 0
    pairs = fusable_layers(h)
    if not pairs:
        log(f"{os.path.basename(path)}: no gate/up pair to fuse")
        return 0
    layers = journal.setdefault("layers", {})
    journal["data_offset"] = h.data_offset
    fd = os.open(path, os.O_RDWR)
    try:
        # phase 0: record every layer's original hash before any byte moves (resume keeps the recorded ones)
        for layer, (gate, _, nbytes) in pairs.items():
            entry = layers.setdefault(str(layer), {})
            if "sha256" not in entry:
                entry.update(offset=h.data_offset + gate.offset, nbytes=2 * nbytes, experts=gate.dims[2], state="pending",
                             sha256=hashlib.sha256(_pread(fd, 2 * nbytes, h.data_offset + gate.offset)).hexdigest())
        _save_journal(path, journal)
        # phase 1: rewrite each layer's bytes
        for layer, (gate, _, nbytes) in pairs.items():
            entry = layers[str(layer)]
            off, experts = entry["offset"], entry["experts"]
            if entry["state"] == "done":
                continue
            if entry["state"] == "writing":
                if restore_from is None:
                    raise RuntimeError(
                        f"{path}: layer {layer} was interrupted mid-write; rerun with --restore-from DIR holding a pristine copy"
                    )
                pristine = os.path.join(restore_from, os.path.basename(path))
                pfd = os.open(pristine, os.O_RDONLY)
                try:
                    original = _pread(pfd, 2 * nbytes, off)
                finally:
                    os.close(pfd)
                if hashlib.sha256(original).hexdigest() != entry["sha256"]:
                    raise RuntimeError(f"{pristine}: layer {layer} does not match the recorded original hash")
                log(f"layer {layer}: restored from {pristine}")
            else:
                original = _pread(fd, 2 * nbytes, off)
                if hashlib.sha256(original).hexdigest() != entry["sha256"]:
                    raise RuntimeError(f"{path}: layer {layer} changed since its hash was recorded")
            fused = _interleave(original[:nbytes], original[nbytes:], experts)
            entry["state"] = "writing"
            _save_journal(path, journal)
            _pwrite(fd, fused, off)
            os.fsync(fd)
            if _deinterleave_hash(_pread(fd, 2 * nbytes, off), experts) != entry["sha256"]:
                raise RuntimeError(f"{path}: layer {layer} read back wrong after the write")
            entry["state"] = "done"
            _save_journal(path, journal)
            log(f"layer {layer}: fused ({2 * nbytes / 2**20:.0f} MiB)")
        # phase 2: the header, last
        drop = {f"blk.{layer}.ffn_up_exps.weight" for layer in pairs}
        tensors = []
        for t in h.tensors:
            if t.name in drop:
                continue
            m = _EXPS.match(t.name)
            if m and m.group(2) == "gate" and int(m.group(1)) in pairs:
                k, rows, experts = t.dims
                t = TensorInfo(f"blk.{m.group(1)}.ffn_gate_up_exps.weight", [k, 2 * rows, experts], t.ggml_type, t.offset)
            tensors.append(t)
        kvs = list(h.kvs) + [(FUSED_KEY, _kv_u32_array(FUSED_KEY, sorted(pairs)))]
        header = build_header(h, kvs, tensors)
        _pwrite(fd, header, 0)
        os.fsync(fd)
    finally:
        os.close(fd)
    journal["header"] = "done"
    _save_journal(path, journal)
    check = read_header(path)
    assert check.data_offset == h.data_offset and len(check.tensors) == len(h.tensors) - len(pairs)
    log(f"{os.path.basename(path)}: fused {len(pairs)} layers, {len(h.tensors)} -> {len(check.tensors)} tensors")
    return len(pairs)


def verify_shard(path: str, log=print) -> bool:
    """Re-read every fused layer, de-interleave it and check the hash recorded before the rewrite."""
    journal = _load_journal(path)
    ok = True
    fd = os.open(path, os.O_RDONLY)
    try:
        for layer, entry in sorted(journal.get("layers", {}).items(), key=lambda kv: int(kv[0])):
            got = _deinterleave_hash(_pread(fd, entry["nbytes"], entry["offset"]), entry["experts"])
            good = entry["state"] == "done" and got == entry["sha256"]
            ok &= good
            if not good:
                log(f"layer {layer}: MISMATCH ({entry['state']})")
    finally:
        os.close(fd)
    log(f"{os.path.basename(path)}: {len(journal.get('layers', {}))} fused layers {'verified' if ok else 'FAILED'}")
    return ok


def set_split_tensor_count(path: str, count: int) -> None:
    """Rewrite ``split.tensors.count`` in place (same width), for llama.cpp's split loader."""
    with open(path, "r+b") as f:
        c = _Cursor(f)
        c.read(4)
        c.u32()
        _, n_kv = c.u64(), c.u64()
        for _ in range(n_kv):
            key = c.string()
            vtype = c.u32()
            if key == "split.tensors.count":
                fmt = _SCALAR[vtype]
                f.write(struct.pack(fmt, count))
                return
            c.skip_value(vtype)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("shards", nargs="+", help="every shard of the model (the split count is updated across them)")
    ap.add_argument("--restore-from", help="directory holding pristine copies of the shards, for an interrupted layer")
    ap.add_argument("--verify", action="store_true", help="only verify already fused shards")
    args = ap.parse_args(argv)
    if args.verify:
        return 0 if all(verify_shard(p) for p in args.shards) else 1
    for p in args.shards:
        fuse_shard(p, restore_from=args.restore_from)
    total = sum(len(read_header(p).tensors) for p in args.shards)
    for p in args.shards:
        if any(k == "split.tensors.count" for k, _ in read_header(p).kvs):
            set_split_tensor_count(p, total)
    print(f"split.tensors.count = {total}")
    return 0 if all(verify_shard(p) for p in args.shards if _load_journal(p)) else 1


if __name__ == "__main__":
    sys.exit(main())
