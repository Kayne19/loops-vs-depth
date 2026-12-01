"""Train one configuration on one GPU.

    uv run python -m lm.train configs/grouped.toml
    uv run python -m lm.train configs/grouped.toml optim.name='"muon"' seed=1 run_name='"grouped-muon-s1"'

Everything a run produces lives in runs/<run_name>/:
    config.json    resolved config (overrides applied)
    env.json       package versions, GPU, host, git commit, dataset meta
    params.json    ParamReport and which optimizer owns each parameter
    metrics.jsonl  one JSON record per log step and per eval
    ckpt.pt        latest checkpoint; rerunning the same command resumes from it
    snapshots/     step<N>.pt model weights every snapshot_interval steps, for analysis
    sessions.jsonl GPU, micro_batch, and starting step of every session, since a
                   run may resume on a different card
    final_val_windows.json  per-window losses of the final evaluation, for paired run comparisons
    summary.json   written when training finishes. mean_tokens_per_s averages the whole run,
                   warmup and compile included. steady_tokens_per_s covers only the last
                   session's windows with `timing_warmup` false, on that session's steady_gpu at
                   steady_micro_batch.

Rerunning an interrupted run resumes from ckpt.pt. Batches and the torch RNG are
both reseeded from (seed, step), so with the same micro_batch the resumed run sees
the same data and the same dropout or routing noise as an uninterrupted one; results
match up to GPU floating-point nondeterminism.
"""

import argparse
import json
import platform
import socket
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .config import TrainConfig, from_dict, load_config, training_identity
from .data import TokenData
from .evaluate import EVAL_BATCH, evaluate_loss, forward_loss
from .evidence import FINAL_VAL_WINDOWS, EvalEvidence, write_windows
from .models import build_model
from .optim import build_optimizers, lr_multiplier, set_lr
from .rundir import append_jsonl, atomic_torch_save, lock_run_dir, release_run_dir, truncate_metrics

THROUGHPUT_WARMUP_STEPS = 3
"""A logging window that includes any of a session's first steps measures compilation and cache warmup, not steady speed."""


@dataclass
class Progress:
    step: int = 0
    elapsed: float = 0.0
    """Training seconds, excluding evaluation."""
    best_val: float = float("inf")
    last_val: float = float("nan")


def train(cfg: TrainConfig, stop_at_step: int | None = None) -> dict | None:
    try:
        return _train(cfg, stop_at_step)
    finally:
        release_run_dir(cfg.run_dir)


def _train(cfg: TrainConfig, stop_at_step: int | None) -> dict | None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, cfg.dtype)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data = TokenData(cfg.data_dir)
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.model, data.vocab_size, cfg.seq_len, cfg.total_steps).to(device)
    optimizers, routing = build_optimizers(model, cfg.optim)
    progress = _open_run(cfg, model, optimizers, routing, data, device)

    total_steps = cfg.total_steps
    if progress.step >= total_steps:
        return json.loads((cfg.run_dir / "summary.json").read_text())
    session = {
        "start_step": progress.step,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid) if device == "cuda" else None,
        "host": socket.gethostname(),
        "micro_batch": cfg.micro_batch,
        "compile": cfg.compile,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    append_jsonl(cfg.run_dir / "sessions.jsonl", session)
    end_step = min(total_steps, stop_at_step or total_steps)
    session_start = progress.step
    steady_steps, steady_s = 0, 0.0
    loss_fn = torch.compile(forward_loss) if cfg.compile else forward_loss
    if cfg.compile and model.eval_variants():
        # Every variant is another specialization of forward_loss. Past the default limit of 8,
        # dynamo warns once and runs each new specialization uncompiled.
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 32)
    metrics_path = cfg.run_dir / "metrics.jsonl"
    model.train()

    last_eval: EvalEvidence | None = None
    selection, selection_changed = model.dense_selection, False
    sums: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros((), device=device))
    window_steps, window_start = 0, time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for step in range(progress.step, end_step):
        torch.manual_seed(int(np.random.default_rng([cfg.seed, step]).integers(2**62)))
        lr_mult = lr_multiplier(step, total_steps, cfg.optim)
        set_lr(optimizers, lr_mult)
        if model.dense_selection != selection:   # the dense to sparse switch recompiles the first step after it
            selection, selection_changed = model.dense_selection, True
        for i, (x, y) in enumerate(data.train_batches(cfg.seed, step, cfg.batch_size, cfg.micro_batch, cfg.seq_len, device)):
            model.start_micro_batch(cfg.seed, step, i * cfg.micro_batch, cfg.batch_size)
            ce, out = loss_fn(model, x, y, dtype)
            aux = out.aux_loss if out.aux_loss is not None else torch.zeros((), device=device)
            ((ce + aux) / cfg.grad_accum).backward()
            sums["train_loss"] += ce.detach() / cfg.grad_accum
            sums["aux_loss"] += aux.detach().float() / cfg.grad_accum
            for k, v in out.stats.items():
                sums[f"stat/{k}"] = sums[f"stat/{k}"] + torch.as_tensor(v, device=device).detach().float() / cfg.grad_accum
        with torch.no_grad():
            model.end_of_step()
        group_norms = {name: _grad_norm(opt) for name, opt in optimizers.items()}
        grad_norm = torch.linalg.vector_norm(torch.stack(list(group_norms.values())))
        torch.nn.utils.clip_grads_with_norm_(model.parameters(), cfg.optim.grad_clip, grad_norm)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        window_steps += 1
        done = step + 1

        if done % cfg.log_interval == 0 or done == total_steps:
            record = {k: (v / window_steps).tolist() for k, v in sums.items()}
            if not np.isfinite(record["train_loss"]):
                raise FloatingPointError(f"train loss is {record['train_loss']} at step {done}")
            telemetry = gpu_telemetry(device)   # before the clock stops, so its cost counts in the window
            window_time = time.perf_counter() - window_start
            progress.elapsed += window_time
            warmup = done - window_steps < session_start + THROUGHPUT_WARMUP_STEPS or selection_changed
            tokens_per_s = window_steps * cfg.tokens_per_step / window_time
            if not warmup:
                steady_steps, steady_s = steady_steps + window_steps, steady_s + window_time
            append_jsonl(metrics_path, {
                "step": done,
                "tokens": done * cfg.tokens_per_step,
                **record,
                "lr_mult": lr_mult,
                "grad_norm": grad_norm.item(),
                **{f"grad_norm_{label}": norm.item() for label, norm in group_norms.items()},
                "tokens_per_s": tokens_per_s,
                "window_steps": window_steps,
                "window_s": window_time,
                "timing_warmup": warmup,
                "elapsed_s": progress.elapsed,
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0,
                **telemetry,
            })
            print(f"step {done}/{total_steps} loss {record['train_loss']:.4f} {tokens_per_s:,.0f} tok/s")
            sums.clear()
            window_steps, window_start, selection_changed = 0, time.perf_counter(), False

        # Final eval is tied to total_steps, not end_step, so --stop-at-step does not
        # add an off-schedule eval point to the curve.
        if done % cfg.eval_interval == 0 or done == total_steps:
            eval_start = time.perf_counter()
            last_eval = evaluate_loss(loss_fn, model, data, "val", cfg.eval_tokens, EVAL_BATCH, cfg.seq_len, device, dtype)
            progress.last_val = last_eval.loss
            progress.best_val = min(progress.best_val, progress.last_val)
            append_jsonl(metrics_path, {"step": done, "tokens": done * cfg.tokens_per_step, **last_eval.record("val"), "elapsed_s": progress.elapsed})
            print(f"step {done} {last_eval}")
            window_start += time.perf_counter() - eval_start

        if _snapshot_due(cfg.snapshot_interval, done, total_steps):
            write_start = time.perf_counter()
            _save_snapshot(cfg, model, done)
            window_start += time.perf_counter() - write_start

        if done % cfg.ckpt_interval == 0 or done == end_step:
            write_start = time.perf_counter()
            unlogged = write_start - window_start
            _save_checkpoint(cfg, model, optimizers, Progress(done, progress.elapsed + unlogged, progress.best_val, progress.last_val))
            window_start += time.perf_counter() - write_start

    if end_step < total_steps:
        return None
    summary = {
        **last_eval.record("final_val"),
        "best_val_loss": progress.best_val,
        "steps": total_steps,
        "tokens": total_steps * cfg.tokens_per_step,
        "train_time_s": progress.elapsed,
        "mean_tokens_per_s": total_steps * cfg.tokens_per_step / progress.elapsed,
        "steady_tokens_per_s": steady_steps * cfg.tokens_per_step / steady_s if steady_s else None,
        "steady_gpu": session["gpu"],
        "steady_micro_batch": session["micro_batch"],
    }
    (cfg.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_windows(cfg.run_dir / FINAL_VAL_WINDOWS, last_eval)
    if model.eval_variants():
        summary["val_by_variant"] = _evaluate_variants(cfg, model, loss_fn, data, device, dtype, progress.elapsed)
        (cfg.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _evaluate_variants(cfg: TrainConfig, model, loss_fn, data: TokenData, device: str, dtype: torch.dtype, elapsed: float) -> dict[str, float]:
    losses = {}
    try:
        for name in model.eval_variants():
            model.set_eval_variant(name)
            losses[name] = evaluate_loss(loss_fn, model, data, "val", cfg.eval_tokens, EVAL_BATCH, cfg.seq_len, device, dtype).loss
            row = {"step": cfg.total_steps, "tokens": cfg.total_steps * cfg.tokens_per_step, "val_variant": name, "val_variant_loss": losses[name], "elapsed_s": elapsed}
            append_jsonl(cfg.run_dir / "metrics.jsonl", row)
            print(f"step {cfg.total_steps} val {name} {losses[name]:.4f}")
    finally:
        model.set_eval_variant(None)
    return losses


def _open_run(cfg: TrainConfig, model, optimizers, routing: dict, data: TokenData, device: str) -> Progress:
    """Resume from the run directory's checkpoint, or start the run fresh. A fresh
    start overwrites any files left by an attempt that crashed before its first
    checkpoint."""
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_run_dir(run_dir)
    ckpt_path = run_dir / "ckpt.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        if training_identity(from_dict(ckpt["identity"])) != training_identity(cfg):   # a field added since fills in its default
            raise SystemExit(f"{run_dir} holds a run with a different training config; pick a new run_name or delete it")
        model.load_state_dict(ckpt["model"])
        for name, opt in optimizers.items():
            opt.load_state_dict(ckpt["optimizers"][name])
        progress = Progress(**ckpt["progress"])
        truncate_metrics(run_dir / "metrics.jsonl", progress.step)
        print(f"resuming {cfg.run_name} at step {progress.step}")
        return progress

    (run_dir / "metrics.jsonl").unlink(missing_ok=True)
    if cfg.init_from:
        init = torch.load(Path(cfg.init_from) / "ckpt.pt", map_location=device, weights_only=True)
        model.load_state_dict(init["model"])
    report = asdict(model.param_report())
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (run_dir / "env.json").write_text(json.dumps(environment(data.meta, device), indent=2))
    (run_dir / "params.json").write_text(json.dumps({"report": report, "optimizer_routing": routing}, indent=2))
    print(json.dumps(report, indent=2))
    print({k: len(v) for k, v in routing.items()}, "tensors per optimizer (names in params.json)")
    return Progress()


def _save_checkpoint(cfg: TrainConfig, model, optimizers, progress: Progress) -> None:
    atomic_torch_save(cfg.run_dir / "ckpt.pt", {
        "model": model.state_dict(),
        "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()},
        "progress": asdict(progress),
        "identity": training_identity(cfg),
    })


def _snapshot_due(interval: int, done: int, total_steps: int) -> bool:
    """Every `interval` steps, and five times as often before the first one, where the
    weights move fastest."""
    if interval <= 0 or done >= total_steps:
        return False
    return done % interval == 0 or (done < interval and done % max(1, interval // 5) == 0)


def _grad_norm(opt: torch.optim.Optimizer) -> torch.Tensor:
    grads = [p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None]
    return torch.nn.utils.get_total_norm(grads)


def _save_snapshot(cfg: TrainConfig, model, done: int) -> None:
    atomic_torch_save(cfg.run_dir / "snapshots" / f"step{done:06d}.pt", {"step": done, "tokens": done * cfg.tokens_per_step, "model": model.state_dict()})


def gpu_telemetry(device: str) -> dict:
    """Power, temperature and SM clock, queried by uuid so it reads the training card, not nvidia-smi index 0."""
    if device != "cuda":
        return {}
    uuid = torch.cuda.get_device_properties(0).uuid
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,clocks.sm", "--format=csv,noheader,nounits", f"--id=GPU-{uuid}"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout
        power, temp, clock = (float(v) for v in out.strip().split(","))
    except (subprocess.SubprocessError, OSError, ValueError):
        return {}
    return {"gpu_power_w": power, "gpu_temp_c": temp, "gpu_sm_mhz": clock}


def environment(dataset_meta: dict, device: str) -> dict:
    import importlib.metadata as md

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit, dirty = None, None
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {p: md.version(p) for p in ("torch", "numpy", "tiktoken", "datasets")},
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "git_commit": commit,
        "git_dirty": dirty,
        "dataset": dataset_meta,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("overrides", nargs="*", help="section.key=value, values in TOML syntax")
    p.add_argument("--stop-at-step", type=int, default=None, help="checkpoint and exit early; rerun to continue")
    a = p.parse_args()
    summary = train(load_config(a.config, a.overrides), a.stop_at_step)
    if summary:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
