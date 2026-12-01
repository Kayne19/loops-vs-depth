from .base import LanguageModel, LMOutput, ParamReport
from .bigram import Bigram
from .looped import LoopedTransformer

MODELS: dict[str, type[LanguageModel]] = {
    "bigram": Bigram,
    "recurrent": LoopedTransformer,
}


PAD_MULTIPLE = 64
"""Embedding and output rows are rounded up to this multiple so the matmuls tile
evenly on tensor cores. The extra rows are never targets, so training pushes their
logits down; generation masks them out (see evaluate.generate)."""


def padded_vocab(vocab_size: int) -> int:
    return -(-vocab_size // PAD_MULTIPLE) * PAD_MULTIPLE


def build_model(model_table: dict, vocab_size: int, max_seq_len: int, total_steps: int) -> LanguageModel:
    """Build from a config's [model] table: `name` picks the class, every other key
    is passed to its __init__ along with `vocab_size`, `max_seq_len` and `total_steps`
    (so a model can schedule by fraction of training). `vocab_size` is the real
    vocabulary; the model's logits are wider, padded to a multiple of PAD_MULTIPLE."""
    kwargs = dict(model_table)
    name = kwargs.pop("name")
    if name not in MODELS:
        raise SystemExit(f"unknown model {name!r}; available: {sorted(MODELS)}")
    return MODELS[name](vocab_size=padded_vocab(vocab_size), max_seq_len=max_seq_len, total_steps=total_steps, **kwargs)
