"""benchmarks/score_forced.py: the file format it shares with llama-perplexity."""

import importlib.util
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

_spec = importlib.util.spec_from_file_location("score_forced", Path(__file__).parents[2] / "benchmarks" / "score_forced.py")
score_forced = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score_forced)


def test_a_packed_row_decodes_to_the_log_softmax():
    logits = 3 * torch.randn(1001, generator=torch.Generator().manual_seed(1))
    logits[7] = -100.0  # below the 16-nat range: clamped to its floor
    (scale, low), steps = score_forced.pack_row(logits, 1001)
    want = torch.log_softmax(logits.double(), -1).numpy()
    assert np.abs(steps * float(scale) + low - np.maximum(want, want.max() - 16)).max() < 2e-4


@pytest.mark.parametrize("n_vocab", [99, 101])
def test_another_vocabulary_is_refused(n_vocab):
    with pytest.raises(RuntimeError, match="vocabulary"):
        score_forced.pack_row(torch.zeros(100), n_vocab)


def test_tokens_are_read_by_chunk(tmp_path):
    path = tmp_path / "base.bin"
    path.write_bytes(b"_logits_" + struct.pack("<Iii", 4, 10, 2) + np.arange(8, dtype="<i4").tobytes() + b"rows")
    n_vocab, tokens = score_forced.read_tokens(str(path))
    assert n_vocab == 10 and tokens.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
