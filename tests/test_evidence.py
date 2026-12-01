import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from lm.data import TokenData
from lm.evaluate import EVAL_BATCH, evaluate_loss, forward_loss
from lm.evidence import EvalEvidence, compare
from lm.models import MODELS, build_model
from lm.models.bigram import Bigram
from lm.sweep import versus_best
from lm.train import train
from tests.conftest import VOCAB
from tests.test_pipeline import DENSE, LOOPED_SMALL, SPARSE, STEPS, make_config, read_metrics

SEQ = 64
WINDOWS = 6
BIGRAM = {"name": "bigram", "d_model": 32}


def evaluate(model, data_dir, batch=EVAL_BATCH):
    return evaluate_loss(forward_loss, model.eval().requires_grad_(False), TokenData(data_dir), "val", SEQ * WINDOWS, batch, SEQ, "cpu", torch.float32)


def looped_at(steps_done, data_dir, **over):
    model = build_model(dict(LOOPED_SMALL, **over), VOCAB, SEQ, STEPS)
    model.set_extra_state({"steps_done": steps_done})
    return evaluate(model, data_dir)


def window_losses(model, data_dir, batch):
    return [forward_loss(model, x, y, torch.float32)[0].item() for x, y in TokenData(data_dir).eval_batches("val", SEQ * WINDOWS, batch, SEQ, "cpu")]


def test_eval_evidence_reports_the_selection_that_executed_not_the_configured_warmup(data_dir):
    assert looped_at(STEPS, data_dir, **DENSE).dense_selection is True
    assert looped_at(STEPS, data_dir, dense_warmup_frac=0.5).dense_selection is False
    assert looped_at(0, data_dir, **SPARSE).dense_selection is False
    assert looped_at(0, data_dir, dense_warmup_frac=0.5).dense_selection is True


def test_eval_evidence_has_no_selection_for_a_model_without_one(data_dir):
    assert evaluate(build_model(BIGRAM, VOCAB, SEQ, STEPS), data_dir).dense_selection is None


def test_eval_evidence_counts_what_was_scored_and_its_noise(data_dir):
    model = build_model(BIGRAM, VOCAB, SEQ, STEPS)
    ev = evaluate(model, data_dir)
    assert (ev.n_batches, ev.n_tokens, ev.dtype, ev.split) == (WINDOWS, WINDOWS * SEQ, "float32", "val")
    with torch.no_grad():
        losses = window_losses(model, data_dir, 1)
    assert list(ev.batch_losses) == pytest.approx(losses)
    assert ev.loss == pytest.approx(np.mean(losses))
    assert ev.stderr == pytest.approx(np.std(losses, ddof=1) / math.sqrt(WINDOWS), rel=1e-6)


def test_a_short_last_batch_counts_for_fewer_tokens_in_the_loss_and_its_noise(data_dir):
    model = build_model(BIGRAM, VOCAB, SEQ, STEPS)
    per_window = evaluate(model, data_dir)
    batched = evaluate(model, data_dir, batch=4)
    assert batched.loss == pytest.approx(per_window.loss)
    x = np.array(batched.batch_losses)
    w = np.array([4, 2]) / 6
    assert batched.stderr == pytest.approx(math.sqrt(np.sum(w**2 * (x - w @ x) ** 2) * 2))


def test_a_single_batch_has_no_noise_estimate(data_dir):
    model = build_model(BIGRAM, VOCAB, SEQ, STEPS)
    ev = evaluate_loss(forward_loss, model, TokenData(data_dir), "val", SEQ, 1, SEQ, "cpu", torch.float32)
    assert ev.n_batches == 1 and ev.stderr is None


def test_an_unpaired_gap_under_twice_the_combined_stderr_is_within_noise():
    assert compare(3.0, 0.03, 3.05, 0.04).stderr == pytest.approx(0.05)
    assert compare(3.0, 0.03, 3.099, 0.04).verdict == "within unpaired noise"
    assert compare(3.0, 0.03, 3.101, 0.04).verdict == "outside unpaired noise"
    assert compare(3.0, 0.03, 2.899, 0.04).verdict == "outside unpaired noise"
    assert compare(3.0, 0.03, 2.901, 0.04).verdict == "within unpaired noise"


def test_missing_or_non_finite_values_are_unknown_noise_never_a_significant_gap():
    for a, a_se, b, b_se in [(3.0, None, 4.0, 0.01), (3.0, 0.01, 4.0, None), (3.0, None, 4.0, None), (3.0, math.nan, 4.0, 0.01), (math.nan, 0.01, 4.0, 0.01), (3.0, 0.01, math.inf, 0.01)]:
        c = compare(a, a_se, b, b_se)
        assert c.verdict == "noise unknown" and c.stderr is None
    assert compare(3.0, None, 4.0, None).gap.startswith("noise unknown")


def correlated_runs(n=200, gap=0.01, seed=0):
    rng = np.random.default_rng(seed)
    difficulty = rng.normal(3.0, 0.5, n)
    a = difficulty + rng.normal(0, 0.02, n)
    b = difficulty + gap + rng.normal(0, 0.02, n)
    return a, b


def unpaired_compare(a, b, **windows):
    se = lambda w: np.std(w, ddof=1) / math.sqrt(len(w))
    return compare(a.mean(), se(a), b.mean(), se(b), **windows)


def test_a_small_consistent_gap_is_outside_paired_noise_but_within_unpaired_noise():
    a, b = correlated_runs()
    unpaired = unpaired_compare(a, b)
    paired = unpaired_compare(a, b, a_windows=a.tolist(), b_windows=b.tolist())
    assert unpaired.verdict == "within unpaired noise" and not unpaired.paired
    assert paired.verdict == "outside noise" and paired.paired
    assert paired.stderr < unpaired.stderr / 5
    assert unpaired.gap.startswith("within unpaired noise") and paired.gap.startswith("outside noise")


def test_windows_that_do_not_line_up_fall_back_to_the_unpaired_bound():
    a, b = correlated_runs()
    assert not unpaired_compare(a, b[:-1], a_windows=a.tolist(), b_windows=b[:-1].tolist()).paired
    assert not unpaired_compare(a, b, a_windows=a.tolist(), b_windows=None).paired
    stale = (b + 0.5).tolist()
    assert not compare(a.mean(), 0.03, b.mean(), 0.03, a_windows=a.tolist(), b_windows=stale).paired


def test_sweep_rows_are_compared_against_the_best_run():
    a, b = correlated_runs()
    table = pd.DataFrame({
        "final_val_loss": [a.mean(), b.mean(), a.mean() + 0.5, math.nan, a.mean() + 0.2],
        "final_val_loss_stderr": [0.035, 0.035, 0.03, math.nan, None],
    })
    paired = versus_best(table, [a.tolist(), b.tolist(), None, None, None])
    unpaired = versus_best(table, [None] * 5)
    gap = f"({b.mean() - a.mean():+.4f})"
    assert paired[:2] == ["best", f"outside noise {gap}"]
    assert unpaired[:2] == ["best", f"within unpaired noise {gap}"]
    assert paired[2:] == unpaired[2:] == ["outside unpaired noise (+0.5000)", "", "noise unknown (+0.2000)"]


class Switching(Bigram):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_extra_state({"steps_done": 0})

    def get_extra_state(self):
        return {"steps_done": self.steps_done}

    def set_extra_state(self, state):
        self.steps_done = state["steps_done"]
        self.dense_selection = self.steps_done < 12

    def end_of_step(self):
        self.set_extra_state({"steps_done": self.steps_done + 1})


def test_trainer_flags_warmup_windows_per_session_and_writes_flat_evidence(tmp_path, data_dir, monkeypatch):
    monkeypatch.setitem(MODELS, "bigram", Switching)
    cfg = make_config(tmp_path, data_dir)
    assert train(cfg, stop_at_step=15) is None
    summary = train(cfg)
    records = read_metrics(cfg)
    windows = [r for r in records if "window_s" in r]

    assert {r["step"] for r in windows if r["timing_warmup"]} == {5, 15, 20}
    assert all(r["window_steps"] == 5 for r in windows)
    assert all(r["tokens_per_s"] == pytest.approx(r["window_steps"] * cfg.tokens_per_step / r["window_s"], rel=1e-4) for r in windows)

    steady = [r for r in windows if not r["timing_warmup"]]
    assert [r["step"] for r in steady] == [10, 25, 30, 35, 40]
    last_session = [r for r in steady if r["step"] > 15]
    expected = sum(r["window_steps"] for r in last_session) * cfg.tokens_per_step / sum(r["window_s"] for r in last_session)
    assert summary["steady_tokens_per_s"] == pytest.approx(expected, rel=1e-4)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    assert (summary["steady_gpu"], summary["steady_micro_batch"]) == (gpu, cfg.micro_batch)

    val = [r for r in records if "val_loss" in r][-1]
    n_windows = cfg.eval_tokens // cfg.seq_len
    assert val["step"] == 40 and val["val_n_tokens"] == n_windows * cfg.seq_len and val["val_dense_selection"] is False
    assert summary["final_val_loss"] == pytest.approx(val["val_loss"], rel=1e-5)
    assert (summary["final_val_n_tokens"], summary["final_val_dense_selection"]) == (val["val_n_tokens"], False)
    assert not any(isinstance(v, (dict, list)) for v in [*summary.values(), *records[0].values(), *val.values()])

    saved = json.loads((cfg.run_dir / "final_val_windows.json").read_text())
    assert len(saved) == n_windows and np.mean(saved) == pytest.approx(summary["final_val_loss"])


def test_a_run_with_no_steady_window_still_gets_its_summary(tmp_path, data_dir):
    cfg = make_config(tmp_path, data_dir, "log_interval=40")
    summary = train(cfg)
    assert summary["steady_tokens_per_s"] is None and summary["final_val_loss"] > 0
    assert json.loads((cfg.run_dir / "summary.json").read_text())["steady_tokens_per_s"] is None


def test_the_eval_log_line_names_the_noise_and_the_mode_that_ran():
    ev = EvalEvidence("val", 3.2145, 0.0041, 976, 3_998_720, False, "bfloat16", ())
    assert str(ev) == "val 3.2145 (se 0.0041, 976 batches, 3,998,720 tok; sparse, bfloat16)"
