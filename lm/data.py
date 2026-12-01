"""Batches from a prepared token directory (see lm/prepare_data.py)."""

import json
from pathlib import Path

import numpy as np
import torch


class TokenData:
    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.vocab_size: int = self.meta["vocab_size"]
        self._data = {s: np.memmap(self.dir / f"{s}.bin", dtype=np.uint16, mode="r") for s in self.meta["tokens"]}

    def tokens(self, split: str) -> np.ndarray:
        return self._data[split]

    def train_batches(self, seed: int, step: int, batch_size: int, micro_batch: int, seq_len: int, device):
        """The step's batch_size random windows, drawn from (seed, step) alone and
        yielded micro_batch at a time. Every run with the same seed trains on the same
        windows in the same order whatever its micro_batch, and a resumed run replays
        exactly what an uninterrupted run would have seen."""
        data = self._data["train"]
        starts = np.random.default_rng([seed, step]).integers(0, len(data) - seq_len - 1, size=batch_size)
        for i in range(0, batch_size, micro_batch):
            yield _to_xy(np.stack([data[s : s + seq_len + 1] for s in starts[i : i + micro_batch]]), device)

    def eval_batches(self, split: str, n_tokens: int, batch: int, seq_len: int, device):
        """Consecutive non-overlapping windows from the start of the split: the same
        tokens in the same order for every model."""
        data = self._data[split]
        window = seq_len + 1
        n_windows = min(n_tokens // seq_len, (len(data) - 1) // window)
        if n_windows == 0:
            raise ValueError(f"{split} split has fewer than {window} tokens")
        for i in range(0, n_windows, batch):
            rows = [data[j * window : (j + 1) * window] for j in range(i, min(i + batch, n_windows))]
            yield _to_xy(np.stack(rows), device)


def _to_xy(rows: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.from_numpy(rows.astype(np.int64))
    if torch.device(device).type == "cuda":
        t = t.pin_memory().to(device, non_blocking=True)
    return t[:, :-1], t[:, 1:]
