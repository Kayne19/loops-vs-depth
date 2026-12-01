"""Prelude, a recurrent core, then coda.

    tokens -> embedding -> dense prelude -> core (looped) -> dense coda -> RMSNorm -> tied head

Every layout is this hybrid of dense prelude/coda blocks and MoE-with-selection core
blocks; `placement`, `n_core` and `n_passes` set how the core runs:

- `grouped`: the whole core [R1..Rn] runs n_passes times. n_passes=1 is the no-loop
  baseline (parameter-matched with n_core=8, FLOP-matched with n_core=24).
- `two_groups`: [R1..R(n/2)] runs n_passes times, then [R(n/2+1)..Rn] runs n_passes times.

The layout is compiled once into a schedule: one entry per pass, naming the blocks to run
and the injection gate to apply first, if any. Within a group, each pass's output is the
next pass's input. Input injection: before each pass after the first (or every pass,
with inject_first_pass), the prelude output h0 is added back through a learned
per-channel gate that starts at zero, so injection is off at init. Each group and
injected pass has its own gate.

Core blocks share weights across passes. The depth used for residual-init scaling counts
effective layers (passes unrolled), on purpose: a looped core is as deep as its unrolled
version for gradient flow. Prelude (4) and coda (2) are asymmetric by design.

Token selection uses every eligible chunk for the first `dense_warmup_frac` of training
(`total_steps` comes from the trainer) and the indexer's top-k afterwards. A run continued
with `init_from` inherits the source run's step count and skips the warmup. The core needs
a sequence length that is a multiple of chunk_size. Training requires it outright, since
pad tokens would enter the expert counts and balance loss. In eval the sequence is
right-padded to a multiple of GENERATION_BUCKET and the padding dropped from the logits;
causality makes this exact, and the coarse bucket keeps the attention kernel from
recompiling for every new prompt length during generation.

Random pass counts (`pass_weights`): `pass_weights[k-1]` is the share of training sequences that run k passes.
"""

import dataclasses
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .base import LanguageModel, LMOutput, ParamReport, TiedEmbedding
from .core import AUX_TERMS, CoreBlock, MoEConfig, SelectionConfig
from .dense import DenseBlock, RMSNorm, rope_tables

PLACEMENTS = ("grouped", "two_groups")
GENERATION_BUCKET = 64
PASS_BLOCK = 2
PASS_PLAN_TAG = 0x9A55


def build_schedule(n_core: int, n_passes: int, placement: str, inject_first_pass: bool) -> list[tuple[int | None, list[int]]]:
    """One (gate index or None, block indices) entry per pass, in execution order."""
    if placement == "grouped":
        groups = [list(range(n_core))]
    elif placement == "two_groups":
        if n_core % 2:
            raise ValueError("two_groups needs an even n_core")
        groups = [list(range(n_core // 2)), list(range(n_core // 2, n_core))]
    else:
        raise ValueError(f"placement must be one of {PLACEMENTS}, got {placement!r}")
    schedule, gates = [], 0
    for group in groups:
        for p in range(n_passes):
            injected = inject_first_pass or p > 0
            schedule.append((gates if injected else None, group))
            gates += injected
    return schedule


def apportion(weights: list[float], n: int) -> list[int]:
    quotas = [w * n for w in weights]
    counts = [int(q + 1e-9) for q in quotas]
    by_remainder = sorted(range(len(weights)), key=lambda k: -round(quotas[k] - counts[k], 9))
    for k in by_remainder[: n - sum(counts)]:
        counts[k] += 1
    return counts


def pass_plan(weights: list[float], batch_size: int, seed: int, step: int) -> np.ndarray:
    if batch_size % PASS_BLOCK:
        raise ValueError(f"random pass counts need batch_size to be a multiple of {PASS_BLOCK}, got {batch_size}")
    blocks = np.repeat(np.arange(1, len(weights) + 1), apportion(weights, batch_size // PASS_BLOCK))
    np.random.default_rng([seed, step, PASS_PLAN_TAG]).shuffle(blocks)
    return np.repeat(blocks, PASS_BLOCK)


class LoopedTransformer(LanguageModel):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        total_steps: int,
        d_model: int = 768,
        n_heads: int = 6,
        head_dim: int = 128,
        dense_hidden: int = 2048,
        n_prelude: int = 4,
        n_core: int = 8,
        n_passes: int = 3,
        n_coda: int = 2,
        placement: str = "grouped",
        rope_base: float = 100_000.0,
        inject_first_pass: bool = False,
        chunk_size: int = 4,
        window: int = 128,
        index_topk: int = 64,
        index_heads: int = 4,
        index_dim: int = 32,
        index_loss_weight: float = 1.0,
        n_routed: int = 24,
        top_k: int = 4,
        expert_hidden: int = 256,
        n_shared: int = 1,
        shared_hidden: int = 256,
        bias_rate: float = 1e-3,
        balance_weight: float = 1e-4,
        z_weight: float = 1e-3,
        dense_warmup_frac: float = 0.05,
        grad_checkpoint: bool = False,
        pass_weights: list[float] | None = None,
    ):
        super().__init__()
        if pass_weights is not None and (
            len(pass_weights) < n_passes or min(pass_weights) < 0 or abs(sum(pass_weights) - 1) > 1e-6
        ):
            raise ValueError(f"pass_weights must be non-negative, sum to 1 and have at least n_passes={n_passes} entries, got {pass_weights}")
        self.n_passes, self.chunk_size = n_passes, chunk_size
        self.pass_weights = None if pass_weights is None else list(pass_weights)
        self.max_passes = n_passes if pass_weights is None else len(pass_weights)
        self.mean_passes = n_passes if pass_weights is None else sum((k + 1) * w for k, w in enumerate(pass_weights))
        self._schedule = build_schedule(n_core, self.max_passes, placement, inject_first_pass)
        self.variants = {} if pass_weights is None else {f"passes{k}": k for k in range(1, self.max_passes + 1)}
        self.train_passes = self.eval_passes = n_passes
        self.train_load_div, self.train_pass_scales = float(n_passes), (1.0,) * self.max_passes
        # A warmup covering every step means selection never goes sparse, including
        # evaluations after the last step, when steps_done equals total_steps.
        warmup_steps = round(dense_warmup_frac * total_steps)
        self.dense_warmup_steps = math.inf if warmup_steps >= total_steps else warmup_steps
        self.grad_checkpoint = grad_checkpoint
        self.steps_done = 0
        # forward reads this bool, never steps_done: torch.compile specializes on Python
        # scalars, and a per-step counter in the graph would recompile every step.
        self.dense_selection = self.steps_done < self.dense_warmup_steps

        self.eval_bucket = -(-GENERATION_BUCKET // chunk_size) * chunk_size
        padded_len = -(-max_seq_len // self.eval_bucket) * self.eval_bucket
        cos, sin = rope_tables(padded_len, head_dim, rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.embed = TiedEmbedding(vocab_size, d_model)
        self.prelude = nn.ModuleList(DenseBlock(d_model, n_heads, head_dim, dense_hidden) for _ in range(n_prelude))
        attn = SelectionConfig(n_heads, head_dim, chunk_size, window, index_topk, index_heads, index_dim, index_loss_weight)
        moe = MoEConfig(n_routed, top_k, expert_hidden, n_shared, shared_hidden, bias_rate, balance_weight, z_weight)
        self.core = nn.ModuleList(CoreBlock(d_model, attn, moe) for _ in range(n_core))
        self.coda = nn.ModuleList(DenseBlock(d_model, n_heads, head_dim, dense_hidden) for _ in range(n_coda))
        self.final_norm = RMSNorm(d_model)
        n_gates = sum(gate is not None for gate, _ in self._schedule)
        self.inject_gates = nn.ParameterList(nn.Parameter(torch.zeros(d_model)) for _ in range(n_gates))

        # GPT-style init: 0.02 for every Linear, residual outputs scaled by effective depth.
        depth = n_prelude + n_core * n_passes + n_coda
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        for block in [*self.prelude, *self.core, *self.coda]:
            for weight in block.residual_weights():
                nn.init.normal_(weight, std=0.02 / (2 * depth) ** 0.5)

    def schedule_for(self, passes: int) -> list[tuple[int | None, list[int]]]:
        return [entry for j, entry in enumerate(self._schedule) if j % self.max_passes < passes]

    @property
    def schedule(self) -> list[tuple[int | None, list[int]]]:
        return self.schedule_for(self.train_passes if self.training else self.eval_passes)

    def start_micro_batch(self, seed: int, step: int, first_sequence: int, batch_size: int) -> None:
        if self.pass_weights is None:
            return
        plan = pass_plan(self.pass_weights, batch_size, seed, step)
        self.train_passes = int(plan[first_sequence])
        self.train_load_div = float(plan.mean())
        self.train_pass_scales = tuple(batch_size / n if (n := int((plan > p).sum())) else 0.0 for p in range(self.max_passes))

    def eval_variants(self) -> list[str]:
        return list(self.variants)

    def set_eval_variant(self, name: str | None) -> None:
        self.eval_passes = self.n_passes if name is None else self.variants[name]

    def get_extra_state(self):
        return {"steps_done": self.steps_done}

    def set_extra_state(self, state):
        self.steps_done = int(state["steps_done"])
        self.dense_selection = self.steps_done < self.dense_warmup_steps

    def forward(self, idx: torch.Tensor) -> LMOutput:
        t = idx.size(1)
        if self.training:
            if t % self.chunk_size:
                raise ValueError(f"training sequences must be a multiple of chunk_size={self.chunk_size}, got {t}")
            if self.pass_weights is not None and PASS_BLOCK % idx.size(0):
                raise ValueError(f"random pass counts need micro_batch to divide {PASS_BLOCK}, got {idx.size(0)}")
            pad = 0
        else:
            pad = -t % self.eval_bucket
            idx = F.pad(idx, (0, pad))
        cos, sin = self.cos[: t + pad], self.sin[: t + pad]
        x = self.embed(idx)
        for block in self.prelude:
            x = block(x, cos, sin)
        h0 = x

        dense_selection = self.dense_selection
        terms = x.new_zeros(len(AUX_TERMS), dtype=torch.float32)
        stats: dict[str, torch.Tensor] = {}
        calls = [0] * len(self.core)
        passes = self.train_passes if self.training else self.eval_passes
        schedule = self.schedule_for(passes)
        planned = self.pass_weights is not None and self.training
        load_div = self.train_load_div if planned else passes
        for gate, blocks in schedule:
            if gate is not None:
                x = x + self.inject_gates[gate] * h0
            for i in blocks:
                block = self.core[i]
                if self.grad_checkpoint and self.training:
                    x, block_terms, counts = checkpoint(block, x, cos, sin, dense_selection, use_reentrant=False)
                else:
                    x, block_terms, counts = block(x, cos, sin, dense_selection)
                terms = terms + block_terms
                if self.training:
                    # Accumulated here, not inside the block: a checkpointed block's forward
                    # runs again during backward and would count every token twice.
                    block.moe.counts += counts
                slots = x.size(0) * x.size(1) * block.moe.cfg.top_k
                stats[f"core{i}_load"] = stats.get(f"core{i}_load", 0) + counts / slots / load_div
                pass_load = counts / slots
                stats[f"core{i}_pass{calls[i]}_load"] = pass_load * self.train_pass_scales[calls[i]] if planned else pass_load
                calls[i] += 1
        n_calls = sum(len(blocks) for _, blocks in schedule)
        aux = (terms * self.core[0].aux_weights).sum()   # every core block shares the same configs
        for name, term in zip(AUX_TERMS, (terms / n_calls).unbind()):
            stats[name] = term
        for block in self.coda:
            x = block(x, cos, sin)
        logits = self.embed.logits(self.final_norm(x))
        return LMOutput(logits=logits[:, :t], aux_loss=aux, stats=stats)

    @torch.no_grad()
    def end_of_step(self) -> None:
        for block in self.core:
            block.end_of_step()
        self.steps_done += 1
        self.dense_selection = self.steps_done < self.dense_warmup_steps

    def param_report(self) -> ParamReport:
        base = super().param_report()
        inactive = sum(block.moe.inactive_params() for block in self.core)
        active = base.total - inactive
        core_active = sum(p.numel() for p in self.core.parameters()) - inactive
        return dataclasses.replace(base, active=active, compute=active + round((self.mean_passes - 1) * core_active))
