"""Replace a finished run's final validation loss with a dense re-evaluation of its last checkpoint.

Runs trained before commit "Looped model: a warmup covering every step never switches to
sparse selection" evaluated their last step through sparse selection when the dense warmup
covered the whole run. The recorded value stays under `final_val_loss_as_trained`.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> uv run python -m lm.correct_final_val <run_dir>...
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch

from .evaluate import EVAL_BATCH, evaluate_loss, forward_loss, load_run
from .evidence import FINAL_VAL_WINDOWS, write_windows
from .rundir import read_jsonl


def correct(run_dir: Path, device: str) -> dict | None:
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    if "final_val_loss_as_trained" in summary:
        return summary
    model, cfg, data, _ = load_run(run_dir, device)
    if model.dense_warmup_steps != math.inf:
        print(f"{run_dir.name}: selection goes sparse by design, nothing to correct")
        return None
    evidence = evaluate_loss(forward_loss, model, data, "val", cfg.eval_tokens, EVAL_BATCH, cfg.seq_len, device, getattr(torch, cfg.dtype))
    old_final, old_best = summary["final_val_loss"], summary["best_val_loss"]
    if old_best < old_final:
        earlier_best = old_best
    else:
        earlier_best = min((r["val_loss"] for r in read_jsonl(run_dir / "metrics.jsonl") if "val_loss" in r and r["step"] < summary["steps"]), default=math.inf)
    summary["final_val_loss_as_trained"] = old_final
    summary.update(evidence.record("final_val"))
    summary["best_val_loss"] = min(evidence.loss, earlier_best)
    write_windows(run_dir / FINAL_VAL_WINDOWS, evidence)
    tmp = summary_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, summary_path)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", type=Path)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for run_dir in a.run_dirs:
        s = correct(run_dir, device)
        if s:
            print(f"{run_dir.name}: final {s['final_val_loss']:.4f} (as trained {s['final_val_loss_as_trained']:.4f}) best {s['best_val_loss']:.4f}")


if __name__ == "__main__":
    main()
