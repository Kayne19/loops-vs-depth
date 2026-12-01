import fcntl
import json
import math
import subprocess

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from lm.config import OptimConfig, load_config
from lm.data import TokenData
from lm.models import MODELS, build_model, padded_vocab
from lm.models.bigram import Bigram
from lm.optim import Muon, build_optimizers, newton_schulz
from lm.prepare_data import assign_split
from lm.train import train
from tests.conftest import VOCAB


def make_config(tmp_path, data_dir, *overrides, model=None):
    model_table = "\n".join(f"{k} = {json.dumps(v)}" for k, v in (model or {"name": "bigram", "d_model": 32}).items())
    path = tmp_path / "cfg.toml"
    path.write_text(f"""
run_name = "smoke"
data_dir = "{data_dir}"
out_root = "{tmp_path / 'runs'}"
seq_len = 32
batch_size = 16
micro_batch = 8
max_tokens = {32 * 16 * 40}
eval_interval = 20
eval_tokens = 1024
log_interval = 5
ckpt_interval = 10
compile = false
dtype = "float32"

[optim]
name = "muon"
lr = 3e-3

[model]
{model_table}
""")
    return load_config(path, overrides)


def read_metrics(cfg):
    return [json.loads(line) for line in (cfg.run_dir / "metrics.jsonl").read_text().splitlines()]


def test_split_is_deterministic_and_proportional():
    keys = [str(i) for i in range(20_000)]
    splits = [assign_split(k, 5, 5) for k in keys]
    assert splits == [assign_split(k, 5, 5) for k in keys]
    counts = {s: splits.count(s) for s in ("train", "val", "test")}
    assert 50 < counts["val"] < 150 and 50 < counts["test"] < 150


def test_eval_batches_identical_across_calls(data_dir):
    data = TokenData(data_dir)
    a = [x for x, _ in data.eval_batches("val", 1024, 4, 32, "cpu")]
    b = [x for x, _ in data.eval_batches("val", 1024, 4, 32, "cpu")]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    x, y = next(data.eval_batches("val", 1024, 4, 32, "cpu"))
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_newton_schulz_orthogonalizes_each_stacked_matrix():
    g = torch.randn(4, 64, 32)
    batched = newton_schulz(g)
    for i in range(4):
        assert torch.allclose(batched[i], newton_schulz(g[i]), atol=1e-2)
        singular_values = torch.linalg.svdvals(batched[i].float())
        assert singular_values.min() > 0.5 and singular_values.max() < 1.5


def test_muon_step_size_does_not_depend_on_matrix_orientation():
    torch.manual_seed(0)
    g = torch.randn(64, 256)
    steps = []
    for weight, grad in [(torch.zeros(64, 256), g), (torch.zeros(256, 64), g.T.contiguous())]:
        p = torch.nn.Parameter(weight)
        p.grad = grad
        Muon([p], lr=1.0, momentum=0.0, weight_decay=0.0, nesterov=False).step()
        steps.append(p.detach().pow(2).mean().sqrt().item())
    assert steps[0] == pytest.approx(steps[1], rel=1e-3)


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_training_reduces_loss(tmp_path, data_dir, optimizer):
    # The tied bigram starts at ln(vocab) and needs a larger step to show learning here.
    cfg = make_config(tmp_path, data_dir, f'optim.name="{optimizer}"', "optim.lr=3e-2")
    summary = train(cfg)
    train_losses = [r["train_loss"] for r in read_metrics(cfg) if "train_loss" in r]
    assert train_losses[-1] < train_losses[0] - 1.0
    assert summary["final_val_loss"] < np.log(VOCAB)


def test_resume_matches_uninterrupted_run_with_dropout(tmp_path, data_dir):
    full = make_config(tmp_path, data_dir, 'run_name="full"', "model.dropout=0.3")
    train(full)
    split = make_config(tmp_path, data_dir, 'run_name="split"', "model.dropout=0.3")
    assert train(split, stop_at_step=13) is None
    train(split)

    a = torch.load(full.run_dir / "ckpt.pt", weights_only=True)["model"]
    b = torch.load(split.run_dir / "ckpt.pt", weights_only=True)["model"]
    assert all(torch.allclose(a[k], b[k]) for k in a)
    assert [r["step"] for r in read_metrics(full)] == [r["step"] for r in read_metrics(split)]


def test_micro_batch_splits_the_same_step_data(data_dir):
    data = TokenData(data_dir)
    whole = [x for x, _ in data.train_batches(0, 5, 16, 16, 32, "cpu")]
    pieces = [x for x, _ in data.train_batches(0, 5, 16, 4, 32, "cpu")]
    assert torch.equal(whole[0], torch.cat(pieces))


def test_micro_batch_may_change_on_resume(tmp_path, data_dir):
    reference = make_config(tmp_path, data_dir, 'run_name="reference"', "micro_batch=8")
    train(reference)
    switched = make_config(tmp_path, data_dir, 'run_name="switched"', "micro_batch=8")
    train(switched, stop_at_step=13)
    train(make_config(tmp_path, data_dir, 'run_name="switched"', "micro_batch=4"))

    a = torch.load(reference.run_dir / "ckpt.pt", weights_only=True)["model"]
    b = torch.load(switched.run_dir / "ckpt.pt", weights_only=True)["model"]
    # Muon orthogonalizes in bfloat16, so float32 summation-order differences drift
    # by a small fraction of the weight scale; the tolerance allows for that.
    assert all(torch.allclose(a[k], b[k], atol=1e-4) for k in a)
    sessions = [json.loads(l)["micro_batch"] for l in (switched.run_dir / "sessions.jsonl").read_text().splitlines()]
    assert sessions == [8, 4]


def test_batch_settings_are_validated(tmp_path, data_dir):
    for bad in ("micro_batch=0", "micro_batch=-8", "batch_size=12", "max_tokens=10"):
        with pytest.raises(SystemExit):
            make_config(tmp_path, data_dir, bad)


def test_resume_survives_a_torn_metrics_line_and_a_logging_change(tmp_path, data_dir):
    cfg = make_config(tmp_path, data_dir)
    train(cfg, stop_at_step=10)
    with (cfg.run_dir / "metrics.jsonl").open("a") as f:
        f.write('{"step": 1')
    assert train(make_config(tmp_path, data_dir, "log_interval=4")) is not None


def test_crash_before_first_checkpoint_does_not_lock_the_run(tmp_path, data_dir):
    crashing = make_config(tmp_path, data_dir, "seq_len=60000", "max_tokens=2000000")
    with pytest.raises(ValueError):
        train(crashing)
    assert (crashing.run_dir / "config.json").exists()
    assert train(make_config(tmp_path, data_dir)) is not None


def test_override_values_must_be_toml(tmp_path, data_dir):
    with pytest.raises(SystemExit):
        make_config(tmp_path, data_dir, "optim.name=muon")


def test_param_routing_keeps_embeddings_and_head_on_adamw():
    model = build_model({"name": "bigram", "d_model": 32}, VOCAB, 32, 10)
    _, routing = build_optimizers(model, OptimConfig(name="muon"))
    assert routing["muon"] == ["hidden.weight"]
    assert routing["adamw_decay"] == ["embed.weight"]  # tied: lm_head shares embed's weight


def test_adamw_linear_stays_on_adamw_under_muon():
    from lm.models.base import AdamWLinear

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Module()])
            self.blocks[0].moe = nn.Module()
            self.blocks[0].moe.router = AdamWLinear(8, 4, bias=False)
            self.blocks[0].hidden = nn.Linear(8, 8, bias=False)
            self.lm_head = nn.Linear(8, 4, bias=False)

    _, routing = build_optimizers(Toy(), OptimConfig(name="muon"))
    assert set(routing["adamw_decay"]) == {"blocks.0.moe.router.weight", "lm_head.weight"}
    assert routing["muon"] == ["blocks.0.hidden.weight"]


def test_index_lr_gives_indexer_projections_their_own_adamw_group():
    from lm.models.base import IndexerLinear

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.idx_q = IndexerLinear(8, 4, bias=False)
            self.attn.hidden = nn.Linear(8, 8, bias=False)

    for name in ("muon", "adamw"):
        toy = Toy()
        optimizers, routing = build_optimizers(toy, OptimConfig(name=name, lr=1e-3, index_lr=3e-4))
        assert routing["adamw_index"] == ["attn.idx_q.weight"]
        assert "attn.idx_q.weight" not in routing["muon"] + routing["adamw_decay"]
        peak_by_param = {id(p): g["peak_lr"] for g in optimizers["adamw"].param_groups for p in g["params"]}
        assert peak_by_param.pop(id(toy.attn.idx_q.weight)) == 3e-4
        assert set(peak_by_param.values()) <= {1e-3}
    optimizers, routing = build_optimizers(Toy(), OptimConfig(name="muon", lr=1e-3))
    assert routing["adamw_index"] == [] and len(optimizers["adamw"].param_groups) == 2   # old checkpoints resume with two groups


def test_adamw_lr_applies_only_to_the_adamw_side_under_muon():
    model = build_model({"name": "bigram", "d_model": 32}, VOCAB, 32, 10)
    optimizers, _ = build_optimizers(model, OptimConfig(name="muon", lr=1e-3, adamw_lr=2e-4))
    adamw, muon = optimizers["adamw"], optimizers["muon"]
    assert {g["peak_lr"] for g in adamw.param_groups} == {2e-4}
    assert {g["peak_lr"] for g in muon.param_groups} == {1e-3}
    shared = build_optimizers(model, OptimConfig(name="adamw", lr=1e-3))[0]["adamw"]
    assert {g["peak_lr"] for g in shared.param_groups} == {1e-3}
    with pytest.raises(SystemExit):
        OptimConfig(name="adamw", adamw_lr=2e-4)


def test_end_of_step_sees_the_whole_step_and_only_training_forwards(tmp_path, data_dir, monkeypatch):
    seen = []

    class Counting(Bigram):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tokens = 0

        def forward(self, idx):
            if self.training:
                self.tokens += idx.numel()
            return super().forward(idx)

        def end_of_step(self):
            seen.append(self.tokens)
            self.tokens = 0

    monkeypatch.setitem(MODELS, "bigram", Counting)
    cfg = make_config(tmp_path, data_dir, "micro_batch=2")
    train(cfg)
    assert len(seen) == cfg.total_steps
    assert set(seen) == {cfg.batch_size * cfg.seq_len}



def test_logits_span_the_padded_vocab():
    from lm.models import padded_vocab

    assert padded_vocab(50257) == 50304
    assert padded_vocab(64) == 64
    model = build_model({"name": "bigram", "d_model": 16}, VOCAB, 32, 10)
    logits = model(torch.zeros(2, 4, dtype=torch.long)).logits
    assert logits.shape[-1] == 128  # VOCAB=97 padded to the next multiple of 64


def test_sampling_never_emits_padding_ids():
    from lm.evaluate import generate

    model = build_model({"name": "bigram", "d_model": 16}, VOCAB, 32, 10)
    prompt = torch.zeros(256, 1, dtype=torch.long)
    out = generate(model.eval(), prompt, 4, 32, 1.0, torch.Generator().manual_seed(0), VOCAB)
    assert int(out[:, 1:].max()) < VOCAB


GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention on CPU raises whenever parameters require grad")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STEPS = 100

LOOPED_SMALL = {"name": "recurrent", "d_model": 32, "n_heads": 2, "head_dim": 16, "dense_hidden": 64,
                "n_prelude": 1, "n_core": 2, "n_passes": 3, "n_coda": 1, "chunk_size": 2, "window": 8,
                "index_topk": 4, "index_heads": 2, "index_dim": 8, "n_routed": 6, "top_k": 2,
                "expert_hidden": 16, "n_shared": 1, "shared_hidden": 16, "dense_warmup_frac": 0.0}
SPARSE, DENSE = {"dense_warmup_frac": 0.0}, {"dense_warmup_frac": 1.0}


def looped(**over):
    return build_model(dict(LOOPED_SMALL, **over), VOCAB, 64, STEPS).to(DEV)


def tokens(*shape):
    return torch.randint(0, VOCAB, shape, device=DEV)


def assert_causal(model):
    idx = tokens(2, 32)
    base = model(idx).logits
    changed = idx.clone()
    changed[:, 20:] = (changed[:, 20:] + 1) % VOCAB
    after = model(changed).logits
    assert torch.allclose(base[:, :20], after[:, :20], atol=1e-4)
    assert not torch.allclose(base[:, 20:], after[:, 20:])


@GPU
@pytest.mark.parametrize("mode", [SPARSE, DENSE])
@pytest.mark.parametrize("placement", ["grouped", "two_groups"])
def test_looped_is_causal(mode, placement):
    assert_causal(looped(placement=placement, **mode).eval())


@GPU
def test_looped_pads_for_generation_and_refuses_odd_lengths_in_training():
    model = looped().eval()
    assert model(tokens(1, 3)).logits.shape == (1, 3, padded_vocab(VOCAB))
    with pytest.raises(ValueError):
        model.train()(tokens(1, 3))
    model.train()(tokens(1, 6))  # a multiple of chunk_size=2 trains without padding


def test_a_fully_dense_run_stays_dense_after_its_last_step():
    """The final eval runs after steps_done reaches total_steps and must still be dense."""
    dense = build_model(dict(LOOPED_SMALL, **DENSE), VOCAB, 64, STEPS)
    dense.set_extra_state({"steps_done": STEPS})
    assert dense.dense_selection
    half = build_model(dict(LOOPED_SMALL, dense_warmup_frac=0.5), VOCAB, 64, STEPS)
    half.set_extra_state({"steps_done": STEPS // 2 - 1})
    assert half.dense_selection
    half.set_extra_state({"steps_done": STEPS // 2})
    assert not half.dense_selection


def test_param_report_counts_passes_and_selected_experts_exactly():
    three = build_model(LOOPED_SMALL, VOCAB, 64, STEPS)
    once = build_model(dict(LOOPED_SMALL, n_passes=1), VOCAB, 64, STEPS)
    two_groups = build_model(dict(LOOPED_SMALL, placement="two_groups"), VOCAB, 64, STEPS)
    d = LOOPED_SMALL["d_model"]
    r3, r1, r2g = three.param_report(), once.param_report(), two_groups.param_report()
    assert r1.compute == r1.active < r1.total
    assert r3.total - r1.total == 2 * d  # two injection gates
    assert r2g.total - r3.total == 2 * d  # a second group adds its own two gates
    inactive = sum(b.moe.inactive_params() for b in three.core)
    core_active = sum(p.numel() for p in three.core.parameters()) - inactive
    assert r3.active == r3.total - inactive
    assert r3.compute == r3.active + 2 * core_active
    assert r2g.compute - r2g.active == r3.compute - r3.active


@pytest.mark.parametrize("device, autocast, compiled, tol", [
    ("cpu", False, False, 1e-5),
    ("cpu", True, False, 3e-2),
    ("cpu", False, True, 1e-5),
    ("cpu", True, True, 3e-2),
    pytest.param("cuda", True, False, 3e-2, marks=GPU),
])
def test_selected_experts_match_running_every_expert(device, autocast, compiled, tol):
    from lm.models.core import MoEConfig, MoEFFN

    torch.manual_seed(0)
    moe = MoEFFN(32, MoEConfig(6, 2, 16, 1, 16, 1e-3, 1e-4, 1e-3)).to(device)
    moe.bias[0] = -1e9  # expert 0 is never selected: an empty group for the grouped matmul
    x = torch.randn(2, 32, 32, device=device, requires_grad=True)
    params = [x, moe.w_gate_up, moe.w_down]

    def run():
        forward = torch.compile(moe, backend="aot_eager") if compiled else moe
        with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
            out, _, counts = forward(x)
        return out.float(), torch.autograd.grad(out.float().square().sum(), params), counts

    out, grads, counts = run()
    assert (counts == 0).any()
    moe._experts_grouped = lambda flat, topi, topw, counts: moe._experts_dense(flat, topi, topw)
    autocast = compiled = False
    ref, ref_grads, ref_counts = run()
    assert torch.equal(counts, ref_counts)
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    assert rel(out, ref) < tol
    for g, r in zip(grads, ref_grads):
        assert rel(g, r) < tol


@GPU
def test_moe_counts_every_routed_slot_and_end_of_step_resets_them():
    model = looped()
    model(tokens(2, 64))
    counts = [int(block.moe.counts.sum()) for block in model.core]
    assert counts == [2 * 64 * LOOPED_SMALL["top_k"] * LOOPED_SMALL["n_passes"]] * 2
    before = [block.moe.bias.clone() for block in model.core]
    with torch.no_grad():
        model.end_of_step()
    assert all(int(block.moe.counts.sum()) == 0 for block in model.core)
    assert model.steps_done == 1
    assert any(not torch.equal(b, block.moe.bias) for b, block in zip(before, model.core))


@GPU
def test_eval_forwards_do_not_touch_routing_counts():
    model = looped().eval()
    model(tokens(2, 32))
    assert all(int(block.moe.counts.sum()) == 0 for block in model.core)


@GPU
@pytest.mark.parametrize("placement", ["grouped", "two_groups"])
def test_looped_backward_reaches_every_parameter(placement):
    model = looped(placement=placement)
    idx = tokens(2, 64)
    out = model(idx)
    (F.cross_entropy(out.logits.flatten(0, 1), idx.flatten()) + out.aux_loss).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert missing == []


@GPU
def test_looped_step_does_not_depend_on_micro_batch():
    """The balance loss is per sequence and the aux-free bias reads counts summed over
    the step, so splitting a step into micro-batches must give the same gradients,
    counts and bias. Compared before the optimizer so Adam cannot amplify fp noise."""
    torch.manual_seed(0)
    idx = tokens(4, 65)
    x, y = idx[:, :-1], idx[:, 1:]  # 64 tokens, a multiple of chunk_size

    def step(micro_batch):
        torch.manual_seed(1)
        model = looped(**DENSE).train()
        for i in range(0, 4, micro_batch):
            out = model(x[i:i + micro_batch])
            ce = F.cross_entropy(out.logits.flatten(0, 1), y[i:i + micro_batch].flatten())
            ((ce + out.aux_loss) * micro_batch / 4).backward()
        counts = [b.moe.counts.clone() for b in model.core]
        with torch.no_grad():
            model.end_of_step()
        return {n: p.grad for n, p in model.named_parameters()}, counts, [b.moe.bias.clone() for b in model.core]

    g1, c1, b1 = step(1)
    g2, c2, b2 = step(2)
    for n in g1:
        rel = (g1[n] - g2[n]).norm() / g1[n].norm().clamp_min(1e-12)
        assert rel < 1e-3, (n, rel.item())  # fp32 reduction-order noise; a real dependence is O(1)
    assert all(torch.equal(a, b) for a, b in zip(c1, c2))
    assert all(torch.equal(a, b) for a, b in zip(b1, b2))


LOOPED_TRAIN = ("seq_len=64", "batch_size=4", "micro_batch=2", f"max_tokens={64 * 4 * 6}", "ckpt_interval=2", "eval_interval=100",
                "eval_tokens=256", 'optim.name="adamw"', "optim.lr=1e-3")


@GPU
def test_looped_resume_across_the_warmup_boundary_matches_an_uninterrupted_run(tmp_path, data_dir):
    """Six steps with a three-step dense warmup. Stopping at step 2 and resuming must
    restore steps_done, so the switch to sparse selection happens at the same step."""
    model = dict(LOOPED_SMALL, dense_warmup_frac=0.5)
    ref = make_config(tmp_path, data_dir, 'run_name="ref"', *LOOPED_TRAIN, model=model)
    split = make_config(tmp_path, data_dir, 'run_name="split"', *LOOPED_TRAIN, model=model)
    train(ref)
    train(split, stop_at_step=2)
    train(make_config(tmp_path, data_dir, 'run_name="split"', *LOOPED_TRAIN, model=model))
    a = torch.load(ref.run_dir / "ckpt.pt", weights_only=True)["model"]
    b = torch.load(split.run_dir / "ckpt.pt", weights_only=True)["model"]
    assert a["_extra_state"] == b["_extra_state"] == {"steps_done": 6}
    assert all(torch.allclose(a[k], b[k], atol=1e-4) for k in a if k != "_extra_state")
    assert any(a[k].abs().sum() > 0 for k in a if k.endswith("moe.bias"))


@GPU
@pytest.mark.parametrize("dense", [True, False])
def test_selective_attention_matches_a_dense_softmax_reference(dense, monkeypatch):
    """Window, chunk eligibility, top-k selection and the sink, checked against a plain
    masked softmax over [tokens | chunks | sink]. Causal tests cannot catch a wrong
    selection or an off-by-one chunk boundary; this does, in forward and gradients."""
    import torch._dynamo
    from lm.models.core import NEG, SelectionConfig, SelectiveAttention
    from lm.models.dense import apply_rope, rope_tables

    # train() turns TF32 on for the whole process; the fused kernel must be rebuilt in
    # full fp32 for a 1e-5 comparison to mean anything.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch._dynamo.reset()
    torch.manual_seed(0)
    b, t, d, h, hd, c, w, k = 2, 64, 32, 2, 16, 2, 8, 4
    m = SelectiveAttention(d, SelectionConfig(h, hd, c, w, k, 2, 8, 1.0)).to(DEV).train()
    with torch.no_grad():
        m.sink.copy_(torch.randn(h) * 2)
    cos, sin = (x.to(DEV) for x in rope_tables(t, hd, 1e4))
    x = torch.randn(b, t, d, device=DEV, requires_grad=True)

    def reference(x):
        n = t // c
        q = apply_rope(m.q_norm(m.q(x).view(b, t, h, hd).transpose(1, 2)), cos, sin)
        v = m.kv(x).unsqueeze(1)
        kk = apply_rope(m.k_norm(v), cos, sin)
        win = F.pad(x, (0, 0, c, 0)).unfold(1, 2 * c, c).transpose(-1, -2)
        j = torch.arange(n, device=DEV)
        tok = j[:, None] * c - c + torch.arange(2 * c, device=DEV)[None]
        pool = (m.pool(win).squeeze(-1) + m.pool_pos).masked_fill((tok < 0)[None], NEG)
        pooled = (pool.softmax(-1).unsqueeze(-1) * win).sum(-2)
        vc = m.ckv(pooled).unsqueeze(1)
        last = j * c + c - 1
        kc = apply_rope(m.k_norm(vc), cos[last], sin[last])
        scores = (q @ torch.cat([kk, kc], 2).transpose(-1, -2)) * hd ** -0.5          # (b, h, t, t + n)
        pos = torch.arange(t, device=DEV)
        token_ok = (pos[None] <= pos[:, None]) & (pos[:, None] - pos[None] < w)
        eligible = last[None] <= pos[:, None] - w
        chunk_ok = eligible[None].expand(b, t, n)
        if not dense:
            iq = m.idx_q(x.detach()).view(b, t, 2, 8)
            ik = m.idx_k(pooled.detach()).view(b, n, 2, 8)
            iw = m.idx_w(x.detach())
            logits = torch.einsum("bth,bthn->btn", iw, F.relu(torch.einsum("bthd,bnhd->bthn", iq, ik))).masked_fill(~eligible, NEG)
            chunk_ok = chunk_ok & torch.zeros(b, t, n, dtype=torch.bool, device=DEV).scatter(2, logits.topk(k, -1).indices, True)
        allowed = torch.cat([token_ok[None].expand(b, t, t), chunk_ok], 2)[:, None]
        scores = scores.masked_fill(~allowed, float("-inf"))
        sink = m.sink.view(1, h, 1, 1).expand(b, h, t, 1)
        p = torch.cat([scores, sink], -1).softmax(-1)[..., :-1]
        return m.o((p @ torch.cat([v, vc], 2)).transpose(1, 2).reshape(b, t, h * hd))

    g = torch.randn(b, t, d, device=DEV)
    y, *_ = m(x, cos, sin, dense)
    (gx,) = torch.autograd.grad((y * g).sum(), x)
    y_ref = reference(x)
    (gx_ref,) = torch.autograd.grad((y_ref * g).sum(), x)
    assert torch.allclose(y, y_ref, atol=1e-5), (y - y_ref).abs().max().item()
    assert ((gx - gx_ref).norm() / gx_ref.norm()).item() < 1e-4


@GPU
def test_sparse_attention_inside_a_compiled_graph_matches_eager():
    """The trainer's whole-model compile nests flex attention and its score_mod inside a
    larger inductor graph. At the real attention shape in bf16 that path produced an
    output 48% off and a gradient 2x too large when the captured selection buffer was a
    scatter output (the standalone kernel was fine), which the fp32 reference test above,
    eager outside the kernel, cannot see. bf16 noise here is about 5e-3 on the output and
    9e-3 on the gradient."""
    import torch._dynamo
    from lm.models.core import SelectionConfig, SelectiveAttention
    from lm.models.dense import rope_tables

    torch._dynamo.reset()
    torch.manual_seed(0)
    b, t, d = 1, 4096, 256
    m = SelectiveAttention(d, SelectionConfig(6, 128, 4, 128, 64, 4, 32, 1.0)).to(DEV).train()
    cos, sin = (r.to(DEV) for r in rope_tables(t, 128, 1e5))
    x = torch.randn(b, t, d, device=DEV)
    g = torch.randn(b, t, d, device=DEV)

    def forward(fn):
        xin = x.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, _ = fn(xin, cos, sin, dense_selection=False)
        (gx,) = torch.autograd.grad((y.float() * g).sum(), xin)
        return y.detach().float(), gx

    y_eager, gx_eager = forward(m)
    compiled = torch.compile(m, dynamic=False)
    y_comp, gx_comp = forward(compiled)
    assert ((y_comp - y_eager).norm() / y_eager.norm()).item() < 3e-2
    assert ((gx_comp - gx_eager).norm() / gx_eager.norm()).item() < 3e-2

    # Gradient checkpointing traces the block into the outer graph a second way; the
    # int8-buffer attempt at this fix passed the case above and crashed here.
    from torch.utils.checkpoint import checkpoint

    def checkpointed(xin, cos, sin, dense_selection):
        return checkpoint(m, xin, cos, sin, dense_selection, use_reentrant=False)

    y_ck, gx_ck = forward(torch.compile(checkpointed, dynamic=False))
    assert ((y_ck - y_eager).norm() / y_eager.norm()).item() < 3e-2
    assert ((gx_ck - gx_eager).norm() / gx_eager.norm()).item() < 3e-2

    # Eval (no grad) lowers differently; the same attempt raised a layout assertion there.
    m.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y_eager = m(x, cos, sin, dense_selection=False)[0].float()
        y_comp = compiled(x, cos, sin, dense_selection=False)[0].float()
    assert ((y_comp - y_eager).norm() / y_eager.norm()).item() < 3e-2


@GPU
def test_compiled_training_steps_do_not_recompile(monkeypatch):
    """A per-step Python counter read in forward would make torch.compile specialize on
    its value and recompile every step, then fall back to eager at the recompile limit."""
    import torch._dynamo
    from lm.evaluate import forward_loss

    torch._dynamo.reset()
    model = looped(**SPARSE)
    loss_fn = torch.compile(forward_loss)
    idx = tokens(2, 65)

    def step():
        ce, out = loss_fn(model, idx[:, :-1], idx[:, 1:], torch.bfloat16)
        (ce + out.aux_loss).backward()
        with torch.no_grad():
            model.end_of_step()
        model.zero_grad(set_to_none=True)

    step()  # compiles
    step()  # the shared block-mask cache gained its key during step 1; one recompile is allowed here
    monkeypatch.setattr(torch._dynamo.config, "error_on_recompile", True)
    for _ in range(3):
        step()
    assert model.steps_done == 5


def test_aux_loss_is_the_weighted_sum_of_the_logged_terms():
    weights = {"index_loss_weight": 0.7, "balance_weight": 0.03, "z_weight": 0.002}
    model = looped(**DENSE, **weights).train()
    n_calls = sum(len(blocks) for _, blocks in model.schedule)
    with torch.no_grad():
        out = model(tokens(2, 64))
    s = out.stats
    assert all(torch.isfinite(s[k]) for k in ("index_kl", "balance", "z"))
    weighted = weights["index_loss_weight"] * s["index_kl"] + weights["balance_weight"] * s["balance"] + weights["z_weight"] * s["z"]
    assert out.aux_loss.item() == pytest.approx(n_calls * weighted.item(), rel=1e-4)
    with torch.no_grad():
        assert model.eval()(tokens(2, 64)).stats["index_kl"] == 0


def test_per_pass_loads_split_the_mean_load():
    for placement in ("grouped", "two_groups"):
        model = looped(**DENSE, placement=placement).train()
        with torch.no_grad():
            s = model(tokens(2, 64)).stats
        for i in range(len(model.core)):
            passes = torch.stack([s[f"core{i}_pass{p}_load"] for p in range(model.n_passes)])
            assert torch.allclose(passes.sum(-1), torch.ones(model.n_passes, device=DEV), atol=1e-5)
            assert torch.allclose(passes.mean(0), s[f"core{i}_load"], atol=1e-6)
        assert f"core0_pass{model.n_passes}_load" not in s


def test_grad_norms_split_by_optimizer(tmp_path, data_dir):
    muon = make_config(tmp_path, data_dir, 'run_name="m"', 'optim.name="muon"')
    train(muon)
    for r in (r for r in read_metrics(muon) if "grad_norm" in r):
        assert r["grad_norm"] ** 2 == pytest.approx(r["grad_norm_adamw"] ** 2 + r["grad_norm_muon"] ** 2, rel=1e-3)
    adamw = make_config(tmp_path, data_dir, 'run_name="a"', 'optim.name="adamw"')
    train(adamw)
    for r in (r for r in read_metrics(adamw) if "grad_norm" in r):
        assert "grad_norm_muon" not in r
        assert r["grad_norm_adamw"] == pytest.approx(r["grad_norm"], rel=1e-5)


def test_env_records_whether_the_tree_was_dirty(tmp_path, data_dir, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    for args in (["init", "-q"], ["add", "tracked.txt"], ["commit", "-qm", "init"]):
        if args[0] == "add":
            (repo / "tracked.txt").write_text("x")
        subprocess.run([*git, *args], cwd=repo, check=True)
    monkeypatch.chdir(repo)

    def git_dirty(run_name):
        cfg = make_config(tmp_path, data_dir, f'run_name="{run_name}"', "max_tokens=1024")
        train(cfg)
        return json.loads((cfg.run_dir / "env.json").read_text())["git_dirty"]

    assert git_dirty("clean") is False
    (repo / "untracked.txt").write_text("y")
    assert git_dirty("dirty") is True


def test_tiny_grad_clip_still_trains(tmp_path, data_dir):
    cfg = make_config(tmp_path, data_dir, 'optim.name="muon"', "optim.grad_clip=1e-3")
    train(cfg)
    records = [r for r in read_metrics(cfg) if "grad_norm" in r]
    assert records and all(r["grad_norm"] > 1e-3 and math.isfinite(r["train_loss"]) for r in records)


def test_gpu_telemetry_is_logged_on_cuda_and_absent_on_cpu(tmp_path, data_dir, monkeypatch):
    fields = ("gpu_power_w", "gpu_temp_c", "gpu_sm_mhz")
    if torch.cuda.is_available():
        cfg = make_config(tmp_path, data_dir, 'run_name="gpu"', "max_tokens=5120", "log_interval=5")
        train(cfg)
        records = [r for r in read_metrics(cfg) if "train_loss" in r]
        assert records and all(r["gpu_power_w"] > 0 and 10 < r["gpu_temp_c"] < 110 and r["gpu_sm_mhz"] > 0 for r in records)
        assert json.loads((cfg.run_dir / "sessions.jsonl").read_text().splitlines()[0])["gpu_uuid"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = make_config(tmp_path, data_dir, 'run_name="cpu"', "max_tokens=5120", "log_interval=5")
    train(cfg)
    assert all(f not in r for r in read_metrics(cfg) for f in fields)
    assert json.loads((cfg.run_dir / "sessions.jsonl").read_text().splitlines()[0])["gpu_uuid"] is None


def test_snapshots_are_written_on_schedule_and_survive_a_resume(tmp_path, data_dir):
    cfg = make_config(tmp_path, data_dir, "snapshot_interval=20")
    train(cfg, stop_at_step=20)
    snaps = cfg.run_dir / "snapshots"
    first = {p.name: p.stat().st_mtime_ns for p in snaps.glob("*.pt")}
    assert sorted(first) == [f"step{n:06d}.pt" for n in (4, 8, 12, 16, 20)]
    train(make_config(tmp_path, data_dir, "snapshot_interval=20"))
    assert sorted(p.name for p in snaps.glob("*")) == sorted(first)
    assert all((snaps / name).stat().st_mtime_ns == mtime for name, mtime in first.items())

    snap = torch.load(snaps / "step000020.pt", weights_only=True)
    assert snap["step"] == 20 and snap["tokens"] == 20 * cfg.tokens_per_step
    model = build_model(cfg.model, TokenData(cfg.data_dir).vocab_size, cfg.seq_len, cfg.total_steps)
    model.load_state_dict(snap["model"])
    x = tokens(2, 8).cpu()
    assert torch.isfinite(F.cross_entropy(model(x).logits.flatten(0, 1), x.flatten()))


def test_a_run_directory_is_trained_by_one_process_at_a_time(tmp_path, data_dir):
    cfg = make_config(tmp_path, data_dir, "max_tokens=1024")
    cfg.run_dir.mkdir(parents=True)
    with (cfg.run_dir / ".lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit, match="another process"):
            train(cfg)
    assert train(cfg) is not None
