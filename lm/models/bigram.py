"""A one-layer bigram model. It exists so the data, training, and evaluation
pipeline can be tested end to end before any real architecture is written, and as
a sanity floor: every real model should beat its validation loss quickly."""

import torch.nn.functional as F
from torch import nn

from .base import LanguageModel, LMOutput, TiedEmbedding


class Bigram(LanguageModel):
    def __init__(self, vocab_size: int, max_seq_len: int, total_steps: int, d_model: int = 64, dropout: float = 0.0):
        super().__init__()
        self.embed = TiedEmbedding(vocab_size, d_model)
        self.hidden = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, idx):
        h = self.embed(idx)
        h = h + self.dropout(F.gelu(self.hidden(h)))
        return LMOutput(logits=self.embed.logits(h))
