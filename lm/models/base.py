"""The contract every architecture in this project implements.

The training loop, evaluator, optimizer factory, and analysis code only rely on
what is defined here, so any block design you build plugs in unchanged.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class LMOutput:
    logits: torch.Tensor
    """(batch, seq, padded_vocab) next-token logits. The last columns are padding
    that never appears as a target; see PAD_MULTIPLE in lm/models/__init__.py."""

    aux_loss: torch.Tensor | None = None
    """Added to the cross-entropy loss before backward, e.g. an MoE load-balancing
    or router z-loss term. Already weighted: the trainer adds it as-is. It is computed
    per micro-batch, so a batch-level term such as a Switch-style balance loss
    depends on micro_batch. Keep it per-sequence, or move batch-level state to
    end_of_step()."""

    stats: dict[str, torch.Tensor] = field(default_factory=dict)
    """Diagnostics logged at every log step, e.g. per-expert token fractions or the
    number of recurrent iterations used. Scalars and small vectors only; values
    are detached and averaged across micro-batches by the trainer."""


@dataclass(frozen=True)
class ParamReport:
    """Three different notions of "model size". MoE and depth recurrence pull them apart,
    and a fair comparison needs to say which one is being held equal."""

    total: int
    """Unique trainable parameters stored in memory."""

    active: int
    """Unique parameters a single token touches in a forward pass.
    MoE: shared params + top-k experts. Dense and recurrent: same as total."""

    compute: int
    """Parameters a token is multiplied through, counting reuse.
    Recurrent: a shared block looped r times counts r times.
    Training FLOPs per token ~= 6 * (compute - embedding) + attention terms."""

    embedding: int
    """Token embedding (and untied output head) parameters, so reports can quote
    non-embedding sizes as the scaling-law literature does."""


class LanguageModel(nn.Module):
    """Subclass this and add the class to MODELS in lm/models/__init__.py. Select it in
    a config with `[model] name = "..."`; every other key in [model] is passed to
    __init__ as a keyword argument, along with `vocab_size`, `max_seq_len` and
    `total_steps`. The `vocab_size` a model receives is already padded to a multiple
    of 64, so its logits are wider than the tokenizer's vocabulary.

    Under Muon, these stay on AdamW: parameters of nn.Embedding and TiedEmbedding
    modules, AdamWLinear modules (use it for MoE routers) and IndexerLinear modules
    (use it for sparse-attention indexers, so `optim.index_lr` reaches them), any
    parameter whose name contains `lm_head`, and all 1D parameters.
    Every other parameter with ndim >= 2 goes to Muon, including stacked expert
    weights shaped (num_experts, a, b). A learned position table declared as a bare
    nn.Parameter would go to Muon too; use nn.Embedding for it instead.

    For a tied head, use TiedEmbedding and call its `logits(h)`. The trainer calls
    `end_of_step()` once per optimizer step, under no_grad.
    """

    dense_selection: bool | None = None
    """Whether the next forward attends densely (True) or through sparse selection (False).
    None for a model with no selection."""

    dense_warmup_steps: float = 0
    """Steps of dense selection from the start; math.inf when selection never goes sparse."""

    def forward(self, idx: torch.Tensor) -> LMOutput:
        raise NotImplementedError

    def end_of_step(self) -> None:
        """Called once per optimizer step, after every micro-batch's forward and
        backward and before the optimizer step, whatever micro_batch is. A model with
        batch-level state (e.g. an aux-free MoE bias updated from expert counts)
        updates it here, so the result does not depend on how the step was split.
        Accumulate such counts in forward only when `self.training` is true, because
        evaluation runs forward between steps. Reset the counts in this method."""

    def start_micro_batch(self, seed: int, step: int, first_sequence: int, batch_size: int) -> None:
        """Called before each training forward with the run's seed, the step, the index of the
        micro-batch's first sequence within the step's `batch_size`, and that batch size. A model
        whose forward varies by sequence derives it from these, not from call order, so the
        result does not depend on micro_batch. Set plain Python values: torch.compile
        specializes on them."""

    def eval_variants(self) -> list[str]:
        """Names of extra ways to evaluate the model, e.g. at another recurrence depth. The
        trainer evaluates each once, after the final step."""
        return []

    def set_eval_variant(self, name: str | None) -> None:
        """Select one of `eval_variants()` for the next evaluation forwards; None is the default."""

    def param_report(self) -> ParamReport:
        """Default for models where every parameter is used exactly once per token.
        Override for MoE (active < total) and recurrence (compute > total)."""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        embedding = sum(
            p.numel()
            for name, p in self.named_parameters()
            if p.requires_grad and is_embedding_or_head(self, name)
        )
        return ParamReport(total=total, active=total, compute=total, embedding=embedding)


class AdamWLinear(nn.Linear):
    """A Linear that stays on AdamW under Muon. Use it for MoE routers: they are 2D but
    Muon is the wrong update rule for them."""


class IndexerLinear(AdamWLinear):
    """The chunk indexer's projections: AdamW under Muon, at `optim.index_lr` when set."""


class TiedEmbedding(nn.Embedding):
    """Token embedding that doubles as the output head, so input and output share one
    matrix. Call `logits(h)` for the head. A model using it has no lm_head module."""

    def __init__(self, num_embeddings: int, embedding_dim: int, **kwargs):
        super().__init__(num_embeddings, embedding_dim, **kwargs)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, std=0.02)  # N(0,1) would make tied logits huge

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.weight)


def kept_on_adamw(model: nn.Module, param_name: str) -> bool:
    """Under Muon, these stay on AdamW: embeddings, the output head, and AdamWLinear."""
    return isinstance(_owner(model, param_name), AdamWLinear) or is_embedding_or_head(model, param_name)


def is_indexer(model: nn.Module, param_name: str) -> bool:
    return isinstance(_owner(model, param_name), IndexerLinear)


def is_embedding_or_head(model: nn.Module, param_name: str) -> bool:
    return isinstance(_owner(model, param_name), nn.Embedding) or "lm_head" in param_name


def _owner(model: nn.Module, param_name: str) -> nn.Module:
    return model.get_submodule(param_name.rpartition(".")[0])
