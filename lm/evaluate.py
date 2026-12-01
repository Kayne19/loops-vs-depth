"""Loss computation shared with training, and evaluation of a finished run.

The test split is only read when asked for explicitly. Use val for every model and
hyperparameter decision, and run test once per final configuration:

    uv run python -m lm.evaluate runs/<run_name> --split test
"""

import argparse
import json
import math
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F

from .config import TrainConfig, from_dict
from .data import TokenData
from .evidence import EvalEvidence, stderr_of_batch_losses
from .models import LanguageModel, LMOutput, build_model

PROMPT_TOKENS = 32
EVAL_BATCH = 1
"""Fixed rather than tied to micro_batch, so validation loss cannot depend on which
GPU computed it."""


def forward_loss(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, LMOutput]:
    """Mean next-token cross-entropy in nats, plus the model's full output. Training
    compiles this whole function, so the compiler can fuse the float32 upcast into
    the cross-entropy instead of materializing a float copy of the logits."""
    with torch.autocast(x.device.type, dtype=dtype, enabled=dtype != torch.float32):
        out = model(x)
    return F.cross_entropy(out.logits.float().flatten(0, 1), y.flatten()), out


@torch.no_grad()
def evaluate_loss(loss_fn, model: LanguageModel, data: TokenData, split: str, n_tokens: int, batch: int, seq_len: int, device, dtype: torch.dtype) -> EvalEvidence:
    """Token-weighted mean cross-entropy over a fixed slice of a split, with the evidence for it."""
    was_training = model.training
    model.eval()
    losses, sizes = [], []
    for x, y in data.eval_batches(split, n_tokens, batch, seq_len, device):
        ce, _ = loss_fn(model, x, y, dtype)
        losses.append(ce.double())
        sizes.append(y.numel())
    model.train(was_training)
    batch_losses = torch.stack(losses).tolist()
    return EvalEvidence(
        split=split,
        loss=sum(loss * n for loss, n in zip(batch_losses, sizes)) / sum(sizes),
        stderr=stderr_of_batch_losses(batch_losses, sizes),
        n_batches=len(sizes),
        n_tokens=sum(sizes),
        dense_selection=model.dense_selection,
        dtype=str(dtype).removeprefix("torch."),
        batch_losses=tuple(batch_losses),
    )


def load_run(run_dir: Path, device) -> tuple[LanguageModel, TrainConfig, TokenData, int]:
    cfg = from_dict(json.loads((run_dir / "config.json").read_text()))
    data = TokenData(cfg.data_dir)
    model = build_model(cfg.model, data.vocab_size, cfg.seq_len, cfg.total_steps)
    ckpt = torch.load(run_dir / "ckpt.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    step = ckpt["progress"]["step"] if "progress" in ckpt else ckpt["step"]
    return model.to(device), cfg, data, step


@torch.no_grad()
def generate(model: LanguageModel, prompt: torch.Tensor, max_new_tokens: int, max_seq_len: int, temperature: float, generator: torch.Generator, vocab_size: int) -> torch.Tensor:
    """Sampling without a KV cache: recomputes the full context each step. Slow but
    makes no assumption about the architecture's internals. Samples only from the
    real vocabulary, dropping the padding columns at the end of the logits."""
    idx = prompt
    for _ in range(max_new_tokens):
        logits = model(idx[:, -max_seq_len:]).logits[:, -1, :vocab_size].float()
        probs = torch.softmax(logits / temperature, dim=-1)
        idx = torch.cat([idx, torch.multinomial(probs, 1, generator=generator)], dim=1)
    return idx


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--tokens", type=int, default=None, help="default: the whole split")
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--sample-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.8)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, data, step = load_run(a.run_dir, device)
    dtype = getattr(torch, cfg.dtype)
    n_tokens = a.tokens or len(data.tokens(a.split))
    ev = evaluate_loss(forward_loss, model, data, a.split, n_tokens, EVAL_BATCH, cfg.seq_len, device, dtype)
    result = {"split": a.split, "step": step, f"{a.split}_perplexity": math.exp(ev.loss), **ev.record(a.split)}

    if a.samples:
        enc = tiktoken.get_encoding(data.meta["tokenizer"])
        gen = torch.Generator(device=device).manual_seed(cfg.seed)
        first_batch, _ = next(data.eval_batches(a.split, a.samples * cfg.seq_len, a.samples, cfg.seq_len, device))
        prompts = first_batch[:, :PROMPT_TOKENS]
        out = generate(model.eval(), prompts, a.sample_tokens, cfg.seq_len, a.temperature, gen, data.vocab_size)
        result["samples"] = [
            {"prompt": enc.decode(row[:PROMPT_TOKENS].tolist()), "continuation": enc.decode(row[PROMPT_TOKENS:].tolist())}
            for row in out
        ]

    out_path = a.run_dir / f"eval_{a.split}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
