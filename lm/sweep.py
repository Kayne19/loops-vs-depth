"""Hyperparameter sweeps: expand a TOML grid into training runs and deal them to this machine's GPUs.

    uv run python -m lm.sweep run configs/sweeps/lr.toml
    uv run python -m lm.sweep report configs/sweeps/lr.toml

A spec names a base config, a run-name prefix, the GPUs to use (nvidia-smi index -> the
micro_batch that fits that card), `[shared]` overrides for every job, and one or more
`[[grid]]` tables. Each grid is the cartesian product of its keys; the jobs are the
union of all grids in order. A run's name is the prefix plus one part per grid key:
a string value as is, a number or bool as <leaf key><value>, e.g. sweep-lr-muon-lr0.0006.

`run` checks every job's config before launching anything, then starts one lm.train
subprocess per GPU and gives each card its next job as it frees up. Output goes to
<run_dir>/train.log. A failed job is recorded and the queue continues.

Rerunning is safe. A job's status comes from its run directory: `done` if summary.json
exists (skipped), `partial` if ckpt.pt exists (lm.train resumes it), else `fresh`. If
config.json holds a different training config than the spec now resolves to, the status
is `conflict` and `run` refuses to start anything.
Ctrl-C, SIGTERM or SIGHUP stop the children; rerun to resume. Two runners must not share
a GPU: lm.train refuses a run directory another process holds, but nothing stops two
runners from crowding one card.

`report` prints one row per job from the run directories, finished or not.
"""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
import tomllib
from collections import deque
from dataclasses import dataclass
from enum import Enum
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

from .config import TrainConfig, from_dict, load_config, training_identity
from .evidence import FINAL_VAL_WINDOWS, NOISE_NOTE, compare, read_windows
from .rundir import read_jsonl

POLL_SECONDS = 5.0


@dataclass(frozen=True)
class Job:
    run_name: str
    overrides: dict[str, Any]
    """micro_batch is added per GPU at launch."""
    point: dict[str, Any]


@dataclass(frozen=True)
class SweepSpec:
    base: Path
    gpus: dict[str, int]
    """nvidia-smi index -> micro_batch for that card."""
    jobs: list[Job]


class Status(Enum):
    DONE = "done"
    PARTIAL = "partial"
    FRESH = "fresh"
    CONFLICT = "conflict"


def status_of(run_dir: Path, cfg: TrainConfig) -> Status:
    saved = run_dir / "config.json"
    if saved.exists() and training_identity(from_dict(json.loads(saved.read_text()))) != training_identity(cfg):
        return Status.CONFLICT
    if (run_dir / "summary.json").exists():
        return Status.DONE
    return Status.PARTIAL if (run_dir / "ckpt.pt").exists() else Status.FRESH


def override_args(overrides: dict[str, Any]) -> list[str]:
    """`key=value` strings with TOML-literal values, the form lm.train takes."""
    args = []
    for key, value in overrides.items():
        if not isinstance(value, (str, int, float, bool)):
            raise SystemExit(f"{key}: sweep values must be strings, numbers or bools, got {value!r}")
        args.append(f"{key}={json.dumps(value)}")
    return args


def _name_part(key: str, value: Any) -> str:
    if isinstance(value, str):
        return value
    return f"{key.rsplit('.', 1)[-1]}{value:g}"


def load_spec(path: str | Path) -> SweepSpec:
    raw = tomllib.loads(Path(path).read_text())
    missing = {"base", "prefix", "gpus", "grid"} - raw.keys()
    if missing:
        raise SystemExit(f"{path}: missing {sorted(missing)}")
    unknown = raw.keys() - {"base", "prefix", "out_root", "shared", "gpus", "grid"}
    if unknown:
        raise SystemExit(f"{path}: unknown keys {sorted(unknown)}")
    if not raw["gpus"] or not all(k.isdigit() and isinstance(v, int) for k, v in raw["gpus"].items()):
        raise SystemExit(f"{path}: [gpus] must map nvidia-smi indices to integer micro_batch values")

    fixed = dict(raw.get("shared", {}))
    if "out_root" in raw:
        fixed["out_root"] = raw["out_root"]
    jobs = []
    for grid in raw["grid"]:
        keys = list(grid)
        axes = [v if isinstance(v, list) else [v] for v in grid.values()]
        for values in product(*axes):
            point = dict(zip(keys, values))
            run_name = "-".join([raw["prefix"], *(_name_part(k, v) for k, v in point.items())])
            jobs.append(Job(run_name, {**fixed, **point, "run_name": run_name}, point))

    names = [j.run_name for j in jobs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise SystemExit(f"{path}: duplicate run names {duplicates}")
    return SweepSpec(Path(raw["base"]), raw["gpus"], jobs)


def preflight(spec: SweepSpec) -> list[TrainConfig]:
    """Validate every job at every micro_batch, so a bad key fails before any run directory exists; return the first GPU's config."""
    first_mb, *other_mbs = spec.gpus.values()
    configs = []
    for job in spec.jobs:
        args = override_args(job.overrides)
        configs.append(load_config(spec.base, [*args, f"micro_batch={first_mb}"]))
        for mb in other_mbs:
            load_config(spec.base, [*args, f"micro_batch={mb}"])
    return configs


def _say(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


class _Terminated(Exception):
    def __init__(self, code: int):
        self.code = code


def run(spec: SweepSpec, poll_seconds: float = POLL_SECONDS) -> list[str]:
    configs = preflight(spec)
    statuses = [status_of(cfg.run_dir, cfg) for cfg in configs]
    conflicts = [job.run_name for job, status in zip(spec.jobs, statuses) if status is Status.CONFLICT]
    if conflicts:
        raise SystemExit(f"{conflicts}: the run directory holds a different training config; pick a new prefix or delete it")
    pending = deque()
    outcomes: list[str] = []
    failed: list[str] = []
    for job, cfg, status in zip(spec.jobs, configs, statuses):
        if status is Status.DONE:
            outcomes.append(f"{job.run_name}: skipped (done)")
            _say(f"skip {job.run_name}: done")
        else:
            pending.append((job, cfg, status))

    def terminate(signum, frame):
        raise _Terminated(128 + signum)

    previous = {sig: signal.signal(sig, terminate) for sig in (signal.SIGTERM, signal.SIGHUP)}
    idle = list(spec.gpus)
    running: dict[str, tuple[subprocess.Popen, Job, float]] = {}
    try:
        while pending or running:
            while pending and idle:
                gpu = idle.pop(0)
                job, cfg, status = pending.popleft()
                running[gpu] = (_launch(spec, job, cfg, status, gpu), job, time.monotonic())
            time.sleep(poll_seconds)
            for gpu, (proc, job, started) in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                del running[gpu]
                idle.append(gpu)
                if code == 0:
                    outcomes.append(f"{job.run_name}: ok")
                else:
                    outcomes.append(f"{job.run_name}: failed (exit {code})")
                    failed.append(job.run_name)
                _say(f"finish gpu {gpu} {job.run_name} exit {code} in {(time.monotonic() - started) / 3600:.2f} h")
    except (KeyboardInterrupt, _Terminated) as e:
        for proc, _, _ in running.values():
            proc.terminate()
        for proc, _, _ in running.values():
            proc.wait()
        _say("interrupted; rerun the same command to resume")
        raise SystemExit(130 if isinstance(e, KeyboardInterrupt) else e.code)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    for line in outcomes:
        _say(line)
    return failed


def _launch(spec: SweepSpec, job: Job, cfg: TrainConfig, status: Status, gpu: str) -> subprocess.Popen:
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "lm.train", str(spec.base), *override_args(job.overrides), f"micro_batch={spec.gpus[gpu]}"]
    _say(f"start gpu {gpu} {job.run_name} ({status.value})")
    with (cfg.run_dir / "train.log").open("ab") as log:
        # CUDA numbers devices fastest-first by default, nvidia-smi by PCI slot; pin the
        # PCI order so a [gpus] index means the card nvidia-smi shows under that index.
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"}
        return subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)


def report(spec: SweepSpec) -> pd.DataFrame:
    rows, windows = [], []
    for job, cfg in zip(spec.jobs, preflight(spec)):
        run_dir = cfg.run_dir
        metrics = read_jsonl(run_dir / "metrics.jsonl")
        vals = [r["val_loss"] for r in metrics if "val_loss" in r]
        summary = _read_json(run_dir / "summary.json")
        nan = math.nan
        elapsed = summary.get("train_time_s", metrics[-1].get("elapsed_s", nan) if metrics else nan)
        rows.append({
            "run": job.run_name,
            **job.point,
            "status": status_of(run_dir, cfg).value,
            "step": metrics[-1]["step"] if metrics else 0,
            "total_steps": cfg.total_steps,
            "last_val_loss": vals[-1] if vals else nan,
            "final_val_loss": summary.get("final_val_loss", nan),
            "final_val_loss_stderr": summary.get("final_val_loss_stderr", nan),
            "best_val_loss": summary.get("best_val_loss", nan),
            "mean_tokens_per_s": summary.get("mean_tokens_per_s", nan),
            "steady_tokens_per_s": summary.get("steady_tokens_per_s", nan),
            "train_hours": elapsed / 3600,
            "gpu": ", ".join(dict.fromkeys(s["gpu"] for s in read_jsonl(run_dir / "sessions.jsonl") if s["gpu"])),
        })
        windows.append(read_windows(run_dir / FINAL_VAL_WINDOWS))
    table = pd.DataFrame(rows)
    table["vs_best"] = versus_best(table, windows)
    return table


def versus_best(table: pd.DataFrame, windows: list[list[float] | None]) -> list[str]:
    if table.final_val_loss.isna().all():
        return [""] * len(table)
    best = int(table.final_val_loss.argmin())
    top = table.iloc[best]
    out = []
    for i, row in enumerate(table.itertuples()):
        if pd.isna(row.final_val_loss):
            out.append("")
        elif i == best:
            out.append("best")
        else:
            out.append(compare(top.final_val_loss, top.final_val_loss_stderr, row.final_val_loss, row.final_val_loss_stderr, windows[best], windows[i]).gap)
    return out


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("spec")
    a = p.parse_args()
    spec = load_spec(a.spec)
    if a.command == "run":
        failed = run(spec)
        raise SystemExit(1 if failed else 0)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(report(spec))
    print(f"vs_best: gap to the best run's final_val_loss; {NOISE_NOTE}.")


if __name__ == "__main__":
    main()
