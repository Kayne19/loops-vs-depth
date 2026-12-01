import fcntl
import json
import os
from pathlib import Path
from typing import IO

_LOCKS: dict[Path, IO] = {}
"""Open lock files, kept for the process lifetime: the flock lasts as long as the file is open."""


def lock_run_dir(run_dir: Path) -> None:
    f = (run_dir / ".lock").open("w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise SystemExit(f"another process is training {run_dir}")
    _LOCKS[run_dir.resolve()] = f


def release_run_dir(run_dir: Path) -> None:
    lock = _LOCKS.pop(run_dir.resolve(), None)
    if lock:
        lock.close()


def is_sft_run(run_dir: Path) -> bool:
    return (run_dir / "sft.json").exists()


def read_jsonl(path: Path) -> list[dict]:
    """Records of a jsonl file; a missing file is empty and a line torn by a crash mid-write is skipped."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(compact(record)) + "\n")


def compact(value):
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, list):
        return [compact(v) for v in value]
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    return value


def truncate_metrics(path: Path, step: int) -> None:
    if not path.exists():
        return
    kept = [r for r in read_jsonl(path) if r["step"] <= step]
    path.write_text("".join(json.dumps(r) + "\n" for r in kept))


def atomic_torch_save(path: Path, payload: dict) -> None:
    import torch

    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
