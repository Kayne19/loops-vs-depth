"""Optimizers and learning-rate schedule.

`adamw`: every parameter uses AdamW. Weight decay applies only to tensors with ndim >= 2.
`muon`: hidden matrices use Muon; embeddings, lm_head, AdamWLinear modules (routers, indexers), and all 1D parameters use AdamW,
at `adamw_lr` when set and at the shared `lr` otherwise. Under either optimizer the chunk indexer's projections take
`index_lr` when set. Every group follows the same warmup and decay multiplier.

Muon (Jordan et al. 2024, https://kellerjordan.github.io/posts/muon/) replaces each
matrix's momentum with its nearest semi-orthogonal matrix. torch.optim.Muon accepts
only 2D tensors, so this module carries a small Muon that orthogonalizes each matrix
in a stacked (..., rows, cols) tensor independently; MoE expert weights stored as
one (num_experts, a, b) parameter are treated as num_experts separate matrices.

The update is scaled by 0.2 * sqrt(max(rows, cols)), the rule from Moonlight (Liu et
al. 2025, https://arxiv.org/abs/2502.16982). It gives Muon updates the same RMS as
typical AdamW updates, so both optimizers share one learning rate and one weight
decay, and the scale does not depend on which way round a matrix is stored.
"""

import math

import torch
from torch import nn

from .config import OptimConfig
from .models.base import is_indexer, kept_on_adamw


@torch.no_grad()
def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate U V^T of each trailing (rows, cols) matrix with the quintic iteration
    from the Muon reference implementation. Batched over leading dimensions."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    if transposed:
        x = x.mT
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float, momentum: float, weight_decay: float, nesterov: bool = True, ns_steps: int = 5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - group["momentum"])
                update = p.grad.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                update = newton_schulz(update, group["ns_steps"])
                update *= 0.2 * max(p.size(-2), p.size(-1)) ** 0.5
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])


def build_optimizers(model: nn.Module, cfg: OptimConfig) -> tuple[dict[str, torch.optim.Optimizer], dict[str, list[str]]]:
    """Returns the optimizers by name ("adamw", and "muon" when present) and which parameter names each one owns, so the routing
    is written to the run log and can be checked rather than assumed."""
    muon, adam_index, adam_decay, adam_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if cfg.name == "muon" and p.ndim >= 2 and not kept_on_adamw(model, name):
            muon.append((name, p))
        elif cfg.index_lr is not None and is_indexer(model, name):
            adam_index.append((name, p))
        elif p.ndim >= 2:
            adam_decay.append((name, p))
        else:
            adam_no_decay.append((name, p))

    adam_groups = [
        dict(params=[p for _, p in adam_decay], weight_decay=cfg.weight_decay),
        dict(params=[p for _, p in adam_no_decay], weight_decay=0.0),
    ]
    if adam_index:
        adam_groups.append(dict(params=[p for _, p in adam_index], weight_decay=cfg.weight_decay, lr=cfg.index_lr))
    fused = all(p.is_cuda for _, p in adam_decay + adam_no_decay + adam_index)
    adam_lr = cfg.lr if cfg.adamw_lr is None else cfg.adamw_lr
    optimizers: dict[str, torch.optim.Optimizer] = {"adamw": torch.optim.AdamW(adam_groups, lr=adam_lr, betas=cfg.betas, fused=fused)}
    if muon:
        optimizers["muon"] = Muon([p for _, p in muon], lr=cfg.lr, momentum=cfg.muon_momentum, weight_decay=cfg.weight_decay)
    for opt in optimizers.values():
        for g in opt.param_groups:
            g["peak_lr"] = g["lr"]

    routing = {
        "muon": [n for n, _ in muon],
        "adamw_decay": [n for n, _ in adam_decay],
        "adamw_no_decay": [n for n, _ in adam_no_decay],
        "adamw_index": [n for n, _ in adam_index],
    }
    return optimizers, routing


def lr_multiplier(step: int, total_steps: int, cfg: OptimConfig) -> float:
    """Linear warmup, then cosine decay to min_lr_frac of the peak."""
    warmup = max(1, int(cfg.warmup_frac * total_steps))
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress))


def set_lr(optimizers: dict[str, torch.optim.Optimizer], multiplier: float) -> None:
    for opt in optimizers.values():
        for g in opt.param_groups:
            g["lr"] = g["peak_lr"] * multiplier
