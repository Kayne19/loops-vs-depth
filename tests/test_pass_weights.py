import hashlib
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lm.models import MODELS, build_model
from lm.models.bigram import Bigram
from lm.models.looped import PASS_BLOCK, apportion, pass_plan
from lm.train import train
from tests.conftest import VOCAB
from tests.test_pipeline import DENSE, DEV, GPU, LOOPED_SMALL, SPARSE, STEPS, looped, make_config, read_metrics, tokens

TARGET = [0.10, 0.15, 0.40, 0.35]
QUARTERS = [0.25] * 4
"""On a step of 8 sequences (4 blocks): one block each of 1, 2, 3 and 4 passes, 2.5 on average."""


def test_default_model_is_unchanged():
    """Pinned against the code before pass_weights existed: keys, shapes, parameter report,
    forward numerics and stats of a default-config model."""
    torch.manual_seed(1)
    model = build_model(dict(LOOPED_SMALL, **DENSE), VOCAB, 64, STEPS)
    state = model.state_dict()
    signature = ";".join(f"{k}{tuple(v.shape) if hasattr(v, 'shape') else v}" for k, v in state.items())
    assert (len(state), hashlib.sha256(signature.encode()).hexdigest()[:16]) == (67, "22155ff5f7671878")
    report = model.param_report()
    assert (report.total, report.active, report.compute) == (52268, 39980, 76356)
    assert not model.eval_variants()

    idx = torch.randint(0, VOCAB, (2, 64), generator=torch.Generator().manual_seed(2))
    for mode, aux, index_kl in (("train", 0.8877273797988892, 0.144633), ("eval", 0.019931387156248093, 0.0)):
        with torch.no_grad():
            out = getattr(model, mode)()(idx)
        assert out.logits.double().sum().item() == pytest.approx(95.45547631913689, rel=1e-4)
        assert out.logits.double().pow(2).sum().item() == pytest.approx(270.0869830945558, rel=1e-4)
        assert out.aux_loss.item() == pytest.approx(aux, rel=1e-4)
        assert sorted(out.stats) == sorted(
            ["balance", "index_kl", "z", *(f"core{i}_load" for i in range(2)), *(f"core{i}_pass{p}_load" for i in range(2) for p in range(3))]
        )
        assert out.stats["index_kl"].item() == pytest.approx(index_kl, abs=1e-5)
        assert out.stats["balance"].item() == pytest.approx(1.001771, rel=1e-4)


def test_apportion_and_plan_for_the_target_weights():
    assert apportion(TARGET, 64) == [6, 10, 26, 22]
    plan = pass_plan(TARGET, 128, seed=0, step=5)
    assert np.bincount(plan)[1:].tolist() == [12, 20, 52, 44]
    assert plan.mean() == 3.0
    assert (plan.reshape(-1, PASS_BLOCK) == plan.reshape(-1, PASS_BLOCK)[:, :1]).all()


@pytest.mark.parametrize("weights", [[1.0], [0.5, 0.5], [0.0, 0.0, 1.0], [0.3, 0.3, 0.4], [0.1] * 10])
@pytest.mark.parametrize("n", [1, 7, 64])
def test_apportion_always_sums_to_n(weights, n):
    counts = apportion(weights, n)
    assert sum(counts) == n and all(abs(c - w * n) < 1 for c, w in zip(counts, weights))


def test_plan_depends_only_on_seed_and_step():
    a = pass_plan(TARGET, 128, 3, 11)
    assert np.array_equal(a, pass_plan(TARGET, 128, 3, 11))
    assert not np.array_equal(a, pass_plan(TARGET, 128, 3, 12))
    assert not np.array_equal(a, pass_plan(TARGET, 128, 4, 11))
    assert all(sorted(pass_plan(TARGET, 128, 0, s)) == sorted(a) for s in range(5))


def test_plan_rejects_a_batch_that_is_not_whole_blocks():
    with pytest.raises(ValueError, match="multiple of"):
        pass_plan(TARGET, 7, 0, 0)


@pytest.mark.parametrize("weights", [[0.5, 0.5], [0.5, 0.4, 0.2], [0.5, 0.6, -0.1], [1.0, 0.0]])
def test_pass_weights_are_validated(weights):
    with pytest.raises(ValueError, match="pass_weights"):
        looped(pass_weights=weights)


def test_the_micro_batch_must_lie_inside_a_block():
    model = looped(**DENSE, pass_weights=QUARTERS).train()
    with pytest.raises(ValueError, match="micro_batch"):
        model(tokens(4, 64))


def test_hook_gives_every_micro_batch_its_blocks_pass_count():
    model = looped(**DENSE, pass_weights=QUARTERS)
    plan = pass_plan(QUARTERS, 8, 7, 3)
    for micro_batch in (1, 2):
        seen = []
        for first in range(0, 8, micro_batch):
            model.start_micro_batch(7, 3, first, 8)
            seen += [model.train_passes] * micro_batch
        assert seen == plan.tolist()


def test_without_pass_weights_the_hook_changes_nothing():
    model = looped(**DENSE).train()
    x = tokens(2, 64)
    with torch.no_grad():
        before = model(x)
        model.start_micro_batch(0, 0, 0, 8)
        after = model(x)
    assert torch.equal(before.logits, after.logits)
    assert before.stats.keys() == after.stats.keys() and all(torch.equal(before.stats[k], after.stats[k]) for k in before.stats)


def test_zero_one_hot_weights_reproduce_the_default_model():
    """A plan that always runs n_passes must be the default model."""
    torch.manual_seed(1)
    default = looped(**DENSE).train()
    torch.manual_seed(1)
    planned = looped(**DENSE, pass_weights=[0.0, 0.0, 1.0]).train()
    assert default.state_dict().keys() == planned.state_dict().keys()
    x = tokens(2, 64)
    planned.start_micro_batch(0, 0, 0, 4)
    with torch.no_grad():
        a, b = default(x), planned(x)
    assert torch.equal(a.logits, b.logits) and torch.equal(a.aux_loss, b.aux_loss)
    assert a.stats.keys() == b.stats.keys()
    assert all(torch.allclose(a.stats[k], b.stats[k]) for k in a.stats)


def _raw_stats(model, x, first, batch):
    """A micro-batch's stats with no step-level rescaling: what the model computed from its own passes."""
    model.start_micro_batch(7, 3, first, batch)
    k = model.train_passes
    model.train_load_div, model.train_pass_scales = float(k), (1.0,) * model.max_passes
    with torch.no_grad():
        return k, model(x).stats


def _planned_step(micro_batch, batch=8):
    """One step as the trainer runs it: stats summed over micro-batches and divided by their number."""
    torch.manual_seed(1)
    model = looped(**DENSE, pass_weights=QUARTERS).train()
    x = tokens(batch, 64)
    sums, accum = {}, batch // micro_batch
    with torch.no_grad():
        for first in range(0, batch, micro_batch):
            model.start_micro_batch(7, 3, first, batch)
            for k, v in model(x[first : first + micro_batch]).stats.items():
                sums[k] = sums.get(k, 0) + torch.as_tensor(v, device=DEV).float() / accum
    return model, x, sums


@pytest.mark.parametrize("micro_batch", [1, 2])
def test_stats_are_means_over_what_actually_ran(micro_batch):
    model, x, sums = _planned_step(micro_batch)
    fresh = looped(**DENSE, pass_weights=QUARTERS).train()
    fresh.load_state_dict(model.state_dict())
    raw = [_raw_stats(fresh, x[first : first + micro_batch], first, 8) for first in range(0, 8, micro_batch)]
    total_applications = sum(k for k, _ in raw)
    for i in range(len(model.core)):
        weighted = sum(k * s[f"core{i}_load"] for k, s in raw) / total_applications
        assert torch.allclose(sums[f"core{i}_load"], weighted, atol=1e-6)
        for p in range(model.max_passes):
            ran = [s[f"core{i}_pass{p}_load"] for k, s in raw if k > p]
            assert torch.allclose(sums[f"core{i}_pass{p}_load"], torch.stack(ran).mean(0), atol=1e-6)


def test_a_step_does_not_depend_on_micro_batch_under_random_pass_counts():
    (m1, _, s1), (m2, _, s2) = _planned_step(1), _planned_step(2)
    assert all(torch.equal(a.moe.counts, b.moe.counts) for a, b in zip(m1.core, m2.core))
    assert s1.keys() == s2.keys()
    assert all(torch.allclose(s1[k], s2[k], atol=1e-6) for k in s1)
    with torch.no_grad():
        m1.end_of_step(), m2.end_of_step()
    assert all(torch.equal(a.moe.bias, b.moe.bias) for a, b in zip(m1.core, m2.core))
    assert any(b.moe.bias.abs().sum() > 0 for b in m1.core)


@GPU
def test_gradients_do_not_depend_on_micro_batch_under_random_pass_counts():
    torch.manual_seed(0)
    idx = tokens(8, 65)
    x, y = idx[:, :-1], idx[:, 1:]

    def step(micro_batch):
        torch.manual_seed(1)
        model = looped(**DENSE, pass_weights=QUARTERS).train()
        for first in range(0, 8, micro_batch):
            model.start_micro_batch(7, 3, first, 8)
            out = model(x[first : first + micro_batch])
            ce = F.cross_entropy(out.logits.flatten(0, 1), y[first : first + micro_batch].flatten())
            ((ce + out.aux_loss) * micro_batch / 8).backward()
        return {n: p.grad for n, p in model.named_parameters()}

    g1, g2 = step(1), step(2)
    for n in g1:
        if g1[n] is None:
            assert g2[n] is None
            continue
        assert (g1[n] - g2[n]).norm() / g1[n].norm().clamp_min(1e-12) < 1e-3, n


@GPU
def test_compiled_training_with_random_pass_counts_stays_compiled(monkeypatch):
    """Each pass count is a specialization of the compiled step. Once every count has been
    compiled, further steps must reuse them."""
    import torch._dynamo
    from lm.evaluate import forward_loss

    torch._dynamo.reset()
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 32)
    model = looped(**SPARSE, pass_weights=QUARTERS)
    loss_fn = torch.compile(forward_loss)
    idx = tokens(8, 65)

    def step(n):
        for first in range(0, 8, 2):
            model.start_micro_batch(0, n, first, 8)
            ce, out = loss_fn(model, idx[first : first + 2, :-1], idx[first : first + 2, 1:], torch.bfloat16)
            (ce + out.aux_loss).backward()
        with torch.no_grad():
            model.end_of_step()
        model.zero_grad(set_to_none=True)

    step(0)
    step(1)  # as in test_compiled_training_steps_do_not_recompile, the block-mask cache may cost one more
    monkeypatch.setattr(torch._dynamo.config, "error_on_recompile", True)
    for n in range(2, 5):
        step(n)


def test_a_gate_only_matters_when_its_pass_ran():
    model = looped(**DENSE, pass_weights=QUARTERS).eval()
    assert len(model.inject_gates) == 3
    x = tokens(1, 64)
    with torch.no_grad():
        for g in model.inject_gates:
            g.normal_(0, 0.5)
        for passes in range(1, 5):
            model.set_eval_variant(f"passes{passes}")
            base = model(x).logits
            for j, gate in enumerate(model.inject_gates):  # grouped: gate j feeds pass j + 1
                saved = gate.clone()
                gate += 1.0
                moved = not torch.allclose(model(x).logits, base)
                gate.copy_(saved)
                assert moved == (j + 1 < passes), (passes, j)


def test_two_groups_run_the_same_number_of_passes_in_both_groups():
    model = looped(**DENSE, placement="two_groups", pass_weights=QUARTERS).eval()
    assert len(model.inject_gates) == 6
    for k in range(1, 5):
        assert [blocks for _, blocks in model.schedule_for(k)] == [[0]] * k + [[1]] * k
    assert [gate for gate, _ in model.schedule_for(2)] == [None, 0, None, 3]


def test_eval_variants_leave_the_default_evaluation_alone():
    model = looped(**DENSE, pass_weights=QUARTERS).eval()
    assert model.eval_variants() == ["passes1", "passes2", "passes3", "passes4"]
    x = tokens(1, 64)
    with torch.no_grad():
        for g in model.inject_gates:
            g.normal_(0, 0.5)
        default = model(x).logits
        out = {}
        for name in model.eval_variants():
            model.set_eval_variant(name)
            out[name] = model(x)
        model.set_eval_variant(None)
        restored = model(x).logits
    assert torch.equal(default, out["passes3"].logits) and torch.equal(default, restored)
    assert not torch.allclose(default, out["passes1"].logits) and not torch.allclose(default, out["passes4"].logits)
    assert "core0_pass3_load" in out["passes4"].stats and "core0_pass1_load" not in out["passes1"].stats
    with pytest.raises(KeyError):
        model.set_eval_variant("passes5")


def test_param_report_compute_uses_the_mean_pass_count():
    """Weights averaging 2 passes cost what a fixed 2-pass model costs beyond its active parameters."""
    two = build_model(dict(LOOPED_SMALL, n_passes=2), VOCAB, 64, STEPS).param_report()
    report = build_model(dict(LOOPED_SMALL, n_passes=1, pass_weights=[0.5, 0.0, 0.5]), VOCAB, 64, STEPS).param_report()
    assert report.compute - report.active == two.compute - two.active
    assert report.total - two.total == LOOPED_SMALL["d_model"]  # one more gate: passes 2 and 3 against pass 2


class _Variants(Bigram):
    """A Bigram that records the trainer's calls and scales its logits by the chosen variant."""

    calls: list = []
    variant_log: list = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scale = 1.0

    def start_micro_batch(self, seed, step, first_sequence, batch_size):
        self.calls.append((seed, step, first_sequence, batch_size))

    def eval_variants(self):
        return ["a", "b"]

    def set_eval_variant(self, name):
        self.variant_log.append(name)
        self.scale = {None: 1.0, "a": 0.5, "b": 2.0}[name]

    def forward(self, idx):
        out = super().forward(idx)
        out.logits = out.logits * self.scale
        return out


def test_trainer_evaluates_each_variant_once_after_the_last_step(tmp_path, data_dir, monkeypatch):
    monkeypatch.setitem(MODELS, "bigram", _Variants)
    monkeypatch.setattr(_Variants, "calls", [])
    monkeypatch.setattr(_Variants, "variant_log", [])
    cfg = make_config(tmp_path, data_dir)
    summary = train(cfg)
    rows = read_metrics(cfg)
    variant_rows = [r for r in rows if "val_variant" in r]
    assert [r["val_variant"] for r in variant_rows] == ["a", "b"]
    assert all(r["step"] == cfg.total_steps and "val_loss" not in r and set(r) == {"step", "tokens", "val_variant", "val_variant_loss", "elapsed_s"} for r in variant_rows)
    assert [r["step"] for r in rows if "val_loss" in r] == [20, 40]
    assert summary["val_by_variant"] == {r["val_variant"]: pytest.approx(r["val_variant_loss"], rel=1e-5) for r in variant_rows}
    assert json.loads((cfg.run_dir / "summary.json").read_text())["val_by_variant"].keys() == {"a", "b"}
    assert len({r["val_variant_loss"] for r in variant_rows} | {summary["final_val_loss"]}) == 3
    assert _Variants.variant_log == ["a", "b", None]
    assert _Variants.calls[:2] == [(0, 0, 0, 16), (0, 0, 8, 16)]
    assert len(_Variants.calls) == 2 * cfg.total_steps


def test_a_failing_variant_evaluation_leaves_a_finished_run(tmp_path, data_dir, monkeypatch):
    class Failing(_Variants):
        def set_eval_variant(self, name):
            if name == "b":
                raise RuntimeError("variant b cannot run")
            super().set_eval_variant(name)

    monkeypatch.setitem(MODELS, "bigram", Failing)
    cfg = make_config(tmp_path, data_dir)
    with pytest.raises(RuntimeError, match="variant b"):
        train(cfg)
    on_disk = json.loads((cfg.run_dir / "summary.json").read_text())
    assert "val_by_variant" not in on_disk
    assert train(make_config(tmp_path, data_dir)) == on_disk


def test_a_resumed_run_asks_for_the_same_plans(tmp_path, data_dir, monkeypatch):
    monkeypatch.setitem(MODELS, "bigram", _Variants)
    monkeypatch.setattr(_Variants, "variant_log", [])
    monkeypatch.setattr(_Variants, "calls", [])
    train(make_config(tmp_path, data_dir, 'run_name="full"'))
    whole = list(_Variants.calls)
    monkeypatch.setattr(_Variants, "calls", [])
    split = make_config(tmp_path, data_dir, 'run_name="split"')
    train(split, stop_at_step=13)
    train(make_config(tmp_path, data_dir, 'run_name="split"'))
    assert _Variants.calls == whole


def test_a_default_run_has_no_variant_keys(tmp_path, data_dir):
    cfg = make_config(tmp_path, data_dir)
    summary = train(cfg)
    assert "val_by_variant" not in summary
    assert not any("val_variant" in r for r in read_metrics(cfg))
