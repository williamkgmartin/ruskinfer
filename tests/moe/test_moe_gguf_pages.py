"""Dropping the page cache of the loaded GGUF tensors must spare the n-gram table, which is read from it while serving."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from freetoken.engine import engine
from freetoken.models.gguf import reader


@pytest.mark.parametrize("table", [None, (0, 4096), (8192, 20000), (30000, 40960), (0, 40960)])
def test_only_the_table_stays_cached(tmp_path, monkeypatch, table):
    path, size = tmp_path / "m.gguf", 40960
    path.write_bytes(bytes(size))
    tensors = [SimpleNamespace(name="blk.0.ffn_down_exps.weight", data_offset=100, n_bytes=50)]
    if table:
        tensors.append(SimpleNamespace(name="per_layer_token_embd.weight", data_offset=np.uint64(table[0]), n_bytes=np.uint64(table[1] - table[0])))
    fake = SimpleNamespace(data=np.memmap(path, mode="r"), tensors=tensors)
    monkeypatch.setattr(reader, "_reader", lambda p: fake)
    monkeypatch.setattr(reader, "gguf_split_paths", lambda p: [str(path)])
    dropped = np.zeros(size, dtype=bool)

    def fadvise(fd, offset, length, advice):
        assert advice == os.POSIX_FADV_DONTNEED and length > 0  # 0 would drop the rest of the file, table included
        dropped[offset : offset + length] = True

    monkeypatch.setattr(os, "posix_fadvise", fadvise)
    engine._drop_loaded_gguf_pages("m.gguf")
    kept = np.zeros(size, dtype=bool)
    if table:
        kept[slice(*table)] = True
    assert np.array_equal(dropped, ~kept)
