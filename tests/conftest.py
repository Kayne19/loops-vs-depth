import json

import numpy as np
import pytest

VOCAB = 97


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    pattern = np.arange(VOCAB, dtype=np.uint16)
    tokens = {}
    for split, n in [("train", 50_000), ("val", 5_000), ("test", 5_000)]:
        noisy = np.tile(pattern, n // VOCAB + 1)[:n].copy()
        flip = rng.random(n) < 0.1
        noisy[flip] = rng.integers(0, VOCAB, flip.sum())
        noisy.tofile(tmp_path / f"{split}.bin")
        tokens[split] = n
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": VOCAB, "tokens": tokens, "tokenizer": "gpt2"}))
    return tmp_path
