import json
import math
import signal
import subprocess
import sys
import time
from dataclasses import asdict

import pytest

from lm.config import load_config
from lm.sweep import Status, load_spec, override_args, preflight, report, run, status_of
from lm.train import train

STEPS = 20


def write_spec(tmp_path, data_dir, *grids):
    (tmp_path / "base.toml").write_text(f"""
run_name = "base"
data_dir = "{data_dir}"
out_root = "{tmp_path / 'runs'}"
seq_len = 32
batch_size = 16
max_tokens = {32 * 16 * STEPS}
eval_interval = 10
eval_tokens = 1024
log_interval = 5
ckpt_interval = 5
compile = false
dtype = "float32"

[model]
name = "bigram"
d_model = 32
""")
    spec = tmp_path / "sweep.toml"
    spec.write_text(f"""
base = "{tmp_path / 'base.toml'}"
prefix = "sweep-t"

[gpus]
0 = 8
1 = 16

{"".join(grids)}""")
    return spec


GRID = """
[[grid]]
"optim.name" = ["adamw", "muon"]
"optim.lr" = [3e-2, 1e-2]
"""
FAILING_GRID = """
[[grid]]
seed = [7]
data_dir = ["missing"]
"""
POINT_GRID = """
[[grid]]
seed = 1
"optim.lr" = 2e-2
"""


def run_dirs(tmp_path):
    return {p.name: p for p in (tmp_path / "runs").iterdir()}


def sessions(run_dir):
    return (run_dir / "sessions.jsonl").read_text().splitlines()


def test_grids_expand_to_named_jobs_in_order(tmp_path, data_dir):
    spec = load_spec(write_spec(tmp_path, data_dir, GRID, POINT_GRID))
    assert [j.run_name for j in spec.jobs] == [
        "sweep-t-adamw-lr0.03",
        "sweep-t-adamw-lr0.01",
        "sweep-t-muon-lr0.03",
        "sweep-t-muon-lr0.01",
        "sweep-t-seed1-lr0.02",
    ]
    assert spec.jobs[1].overrides == {"optim.name": "adamw", "optim.lr": 1e-2, "run_name": "sweep-t-adamw-lr0.01"}
    assert spec.jobs[4].overrides == {"seed": 1, "optim.lr": 2e-2, "run_name": "sweep-t-seed1-lr0.02"}
    assert spec.gpus == {"0": 8, "1": 16}
    assert override_args(spec.jobs[4].overrides) == ["seed=1", "optim.lr=0.02", 'run_name="sweep-t-seed1-lr0.02"']


def test_duplicate_run_names_are_rejected(tmp_path, data_dir):
    with pytest.raises(SystemExit, match="sweep-t-seed1"):
        load_spec(write_spec(tmp_path, data_dir, POINT_GRID, POINT_GRID))


def test_unknown_key_fails_before_any_run_directory_exists(tmp_path, data_dir):
    spec = load_spec(write_spec(tmp_path, data_dir, GRID, '[[grid]]\n"optim.lrr" = [1e-3]\n'))
    with pytest.raises(SystemExit):
        run(spec)
    assert not (tmp_path / "runs").exists()


def test_run_is_idempotent_and_survives_a_failing_job(tmp_path, data_dir):
    spec = load_spec(write_spec(tmp_path, data_dir, GRID, FAILING_GRID))
    good = [j.run_name for j in spec.jobs[:4]]

    assert run(spec, poll_seconds=0.2) == ["sweep-t-seed7-missing"]
    dirs = run_dirs(tmp_path)
    for name in good:
        assert (dirs[name] / "summary.json").exists()
        assert len(sessions(dirs[name])) == 1
        assert (dirs[name] / "train.log").stat().st_size > 0
    assert not (dirs["sweep-t-seed7-missing"] / "summary.json").exists()

    run(spec, poll_seconds=0.2)
    assert all(len(sessions(dirs[name])) == 1 for name in good)

    # FRESH path: no checkpoint left, so the runner retrains only this run.
    (dirs[good[2]] / "summary.json").unlink()
    (dirs[good[2]] / "ckpt.pt").unlink()
    run(spec, poll_seconds=0.2)
    assert [len(sessions(dirs[name])) for name in good] == [1, 1, 2, 1]


def test_runner_resumes_a_partial_run_and_uses_the_spec_micro_batches(tmp_path, data_dir):
    spec = load_spec(write_spec(tmp_path, data_dir, GRID))
    job = spec.jobs[1]
    cfg = load_config(spec.base, [*override_args(job.overrides), f"micro_batch={spec.gpus['0']}"])
    train(cfg, stop_at_step=STEPS // 2)
    assert status_of(cfg.run_dir, cfg) is Status.PARTIAL

    assert run(spec, poll_seconds=0.2) == []
    dirs = run_dirs(tmp_path)
    for name, path in dirs.items():
        assert (path / "summary.json").exists()
        assert len(sessions(path)) == (2 if name == job.run_name else 1)
        for line in sessions(path):
            assert json.loads(line)["micro_batch"] in spec.gpus.values()


def test_changed_spec_conflicts_with_existing_runs(tmp_path, data_dir):
    path = write_spec(tmp_path, data_dir, GRID)
    run(load_spec(path), poll_seconds=0.2)
    before = {name: sessions(d) for name, d in run_dirs(tmp_path).items()}

    base = tmp_path / "base.toml"
    base.write_text(base.read_text().replace(f"max_tokens = {32 * 16 * STEPS}", f"max_tokens = {32 * 16 * (STEPS + 10)}"))
    changed = load_spec(path)
    with pytest.raises(SystemExit, match="sweep-t-adamw-lr0.03"):
        run(changed, poll_seconds=0.2)
    assert {name: sessions(d) for name, d in run_dirs(tmp_path).items()} == before
    assert (report(changed).status == "conflict").all()


def test_report_describes_every_job(tmp_path, data_dir):
    spec = load_spec(write_spec(tmp_path, data_dir, GRID, FAILING_GRID))
    run(spec, poll_seconds=0.2)
    table = report(spec).set_index("run")

    assert len(table) == 5
    done = table.drop("sweep-t-seed7-missing")
    assert (done.status == "done").all()
    assert (done.step == STEPS).all() and (done.total_steps == STEPS).all()
    assert all(math.isfinite(v) for v in done.final_val_loss)
    assert done.gpu.str.len().gt(0).all()
    assert sorted(set(done["optim.name"])) == ["adamw", "muon"] and sorted(set(done["optim.lr"])) == [0.01, 0.03]

    failed = table.loc["sweep-t-seed7-missing"]
    assert failed.status == "fresh" and failed.step == 0 and failed.total_steps == STEPS
    assert failed.seed == 7 and math.isnan(failed.final_val_loss)


def test_status_is_derived_from_the_run_directory(tmp_path, data_dir):
    cfg = preflight(load_spec(write_spec(tmp_path, data_dir, GRID)))[0]
    run_dir = tmp_path / "dir"
    run_dir.mkdir()
    assert status_of(tmp_path / "nope", cfg) is Status.FRESH
    (run_dir / "ckpt.pt").touch()
    assert status_of(run_dir, cfg) is Status.PARTIAL
    (run_dir / "summary.json").write_text(json.dumps({}))
    assert status_of(run_dir, cfg) is Status.DONE
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg)))
    assert status_of(run_dir, cfg) is Status.DONE
    (run_dir / "config.json").write_text(json.dumps({**asdict(cfg), "seed": cfg.seed + 1}))
    assert status_of(run_dir, cfg) is Status.CONFLICT


def test_sigterm_stops_the_children_and_exits_143(tmp_path, data_dir):
    spec_path = write_spec(tmp_path, data_dir, GRID)
    runner = subprocess.Popen([sys.executable, "-m", "lm.sweep", "run", str(spec_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 60
    while not list((tmp_path / "runs").glob("*/train.log")) and time.monotonic() < deadline:
        time.sleep(0.2)
    runner.send_signal(signal.SIGTERM)
    assert runner.wait(timeout=60) == 143
    assert subprocess.run(["pgrep", "-f", f"{tmp_path}/base.toml"], capture_output=True).returncode == 1
