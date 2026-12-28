"""The compact GGUF reader returns what gguf-py's reader returns, without an object per vocabulary entry."""

import struct

import pytest

from freetoken.models.gguf.reader import _compact_reader
from freetoken.third_party.gguf import GGUFReader, GGUFValueType as T


def _text(s: bytes) -> bytes:
    return struct.pack("<Q", len(s)) + s


def _array(kind: T, n: int, body: bytes) -> bytes:
    return struct.pack("<IQ", int(kind), n) + body


def _file(path, *fields):
    blob = b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields))
    for name, kind, body in fields:
        blob += _text(name) + struct.pack("<I", int(kind)) + body
    path.write_bytes(blob + b"\0" * 64)
    return str(path)


WORDS = [b"a", b"", "\u0120caf\u00e9".encode(), b"x" * 300]


def _sample(path):
    return _file(
        path,
        (b"general.architecture", T.STRING, _text(b"test")),
        (b"words", T.ARRAY, _array(T.STRING, 4, b"".join(map(_text, WORDS)))),
        (b"one", T.ARRAY, _array(T.STRING, 1, _text(b"only"))),
        (b"none", T.ARRAY, _array(T.STRING, 0, b"")),
        (b"kinds", T.ARRAY, _array(T.INT32, 3, struct.pack("<3i", 1, -2, 3))),
        (b"scores", T.ARRAY, _array(T.FLOAT32, 2, struct.pack("<2f", 0.5, -1.0))),
        (b"flags", T.ARRAY, _array(T.BOOL, 2, b"\1\0")),
        (b"nested", T.ARRAY, _array(T.ARRAY, 2, _array(T.INT32, 1, struct.pack("<i", 7)) + _array(T.INT32, 1, struct.pack("<i", 8)))),
        (b"nested words", T.ARRAY, _array(T.ARRAY, 2, _array(T.STRING, 2, _text(b"ab") + _text(b"c")) + _array(T.STRING, 1, _text(b"d")))),
        (b"count", T.UINT32, struct.pack("<I", 9)),
    )


def test_same_contents_as_gguf_py(tmp_path):
    path = _sample(tmp_path / "m.gguf")
    want = {k: (f.offset, f.contents()) for k, f in GGUFReader(path).fields.items()}
    reader = _compact_reader(path)
    got = {k: (f.offset, f.contents()) for k, f in reader.fields.items()}
    assert got == want and list(got) == list(want)
    assert got["words"][1] == [w.decode() for w in WORDS] and got["one"][1] == ["only"]
    assert got["nested words"][1] == ["ab", "c", "d"]


def test_no_object_per_entry(tmp_path):
    n = 5000
    path = _file(tmp_path / "m.gguf", (b"words", T.ARRAY, _array(T.STRING, n, _text(b"tok") * n)),
                 (b"kinds", T.ARRAY, _array(T.INT32, n, bytes(4 * n))))
    fields = _compact_reader(path).fields
    assert len(fields["words"]) < 10 and len(fields["kinds"].parts) < 10
    assert fields["words"].contents() == ["tok"] * n


@pytest.mark.parametrize("body", [
    _array(T.STRING, 2, _text(b"ok") + struct.pack("<Q", 1 << 40)),  # a length past the end of the file
    _array(T.STRING, 1000, _text(b"ok")),                             # fewer strings than announced
    _array(T.INT32, 1000, bytes(8)),
])
def test_damaged_arrays_are_refused(tmp_path, body):
    with pytest.raises(ValueError):
        _compact_reader(_file(tmp_path / "m.gguf", (b"words", T.ARRAY, body)))
