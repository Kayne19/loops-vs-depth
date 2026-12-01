"""Usage:
    uv run python -m lm.export_results
"""

import json
import re
import shutil
from pathlib import Path

import numpy as np

from .rundir import read_jsonl

REPORTED_RUNS = [
    "main-param-matched",
    "main-grouped",
    "main-two_groups",
    "main-flop-matched",
    "main-random-grouped",
    "main9b-grouped",
    "main9b-flop-matched",
    *(f"sweep-lr-{opt}-lr{lr}" for opt in ("adamw", "muon") for lr in ("0.0003", "0.0006", "0.0012", "0.0024")),
    "sweep-lr-muon-lr0.0048",
    "sweep-lr-muon-lr0.0024-seed1",
    "sweep-adamw-lr-adamw_lr0.0012",
    "sweep-adamw-lr-adamw_lr0.0048",
]
COPIED_FILES = ["config.json", "params.json"]
MACHINE_KEYS = {"host", "gpu_uuid"}
METRIC_KEYS = {"step", "tokens", "elapsed_s", "tokens_per_s", "train_loss", "val_loss", "val_loss_stderr", "val_variant", "val_variant_loss"}
PASS_LOAD = re.compile(r"stat/core\d+_pass\d+_load")
EXPERT_LOAD_STEPS = 500


def without_machine_keys(record: dict) -> dict:
    return {k: v for k, v in record.items() if k not in MACHINE_KEYS}


def final_expert_load(rows: list[dict]) -> dict[str, list[float]]:
    logged = [row for row in rows if any(PASS_LOAD.fullmatch(key) for key in row)][-EXPERT_LOAD_STEPS:]
    if not logged:
        return {}
    return {key: np.mean([row[key] for row in logged], axis=0).tolist() for key in logged[-1] if PASS_LOAD.fullmatch(key)}


def export(runs_root: Path, out_root: Path) -> None:
    missing = [name for name in REPORTED_RUNS if not (runs_root / name / "config.json").exists()]
    if missing:
        raise SystemExit(f"no run directory under {runs_root}/ for: {', '.join(missing)}. results/ already holds the exported files.")
    for name in REPORTED_RUNS:
        src, dst = runs_root / name, out_root / "runs" / name
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True)
        for path in [*(src / f for f in COPIED_FILES), *src.glob("summary.json"), *sorted(src.glob("eval_*.json"))]:
            shutil.copy2(path, dst / path.name)
        env = json.loads((src / "env.json").read_text())
        (dst / "env.json").write_text(json.dumps(without_machine_keys(env), indent=2) + "\n")
        sessions = [without_machine_keys(s) for s in read_jsonl(src / "sessions.jsonl")]
        (dst / "sessions.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sessions))
        rows = read_jsonl(src / "metrics.jsonl")
        (dst / "metrics.jsonl").write_text("".join(json.dumps({k: v for k, v in row.items() if k in METRIC_KEYS}) + "\n" for row in rows))
        loads = final_expert_load(rows)
        if loads:
            (dst / "expert_load.json").write_text(json.dumps(loads))
    data_dir = Path(json.loads((runs_root / REPORTED_RUNS[0] / "config.json").read_text())["data_dir"])
    shutil.copy2(data_dir / "meta.json", out_root / "fineweb-edu-meta.json")


if __name__ == "__main__":
    export(Path("runs"), Path("results"))
