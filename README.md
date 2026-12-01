# Loops vs. Depth: Weight Sharing in Small Mixture-of-Experts Language Models

CSCI 167 deep learning project, Kayne Hughes, California State University, Fresno.

At a fixed training budget, how much of the benefit of a deeper network can a small language model get by re-running the same blocks several times instead of adding new ones? Every model here is a hybrid of dense blocks around a core of mixture-of-experts blocks, trained from scratch on FineWeb-Edu for next-token prediction. The baseline runs its eight core blocks once, two looped versions run them three times, and a deeper model runs 24 distinct core blocks at the same compute per token as the looped ones. The report and slides are submitted separately; this repository holds the code and the saved results behind them.

| Run | Core layout | Total params | Train tokens | Val loss | Test loss |
|---|---|---|---|---|---|
| `main-param-matched` (baseline) | 8 blocks x 1 | 205.4M | 4B | 2.9613 | 2.9573 |
| `main-grouped` | 8 blocks x 3 | 205.4M | 4B | 2.8901 | 2.8860 |
| `main-two_groups` | 4 blocks x 3, then 4 blocks x 3 | 205.4M | 4B | 2.8915 | 2.8871 |
| `main-random-grouped` | 8 blocks x 1-4, random | 205.4M | 4B | 2.9047 | 2.9006 |
| `main-flop-matched` | 24 blocks x 1 | 466.8M | 4B | 2.8179 | 2.8133 |
| `main9b-grouped` | 8 blocks x 3 | 205.4M | 9.09B | 2.8044 | 2.7994 |
| `main9b-flop-matched` | 24 blocks x 1 | 466.8M | 9.09B | 2.7325 | 2.7270 |

Loss is cross-entropy in nats per token. Validation is the first 4M tokens of the validation split; test is the whole test split (20.7M tokens, standard error 0.004). Each configuration was trained once, with seed 0.

## What is in the repository

- `lm/`: data preparation, the models, the trainer, the sweep runner, evaluation, and the retrieval analysis.
- `configs/`: one TOML file per layout. `configs/sweeps/` holds the exact run specifications behind every reported run.
- `results/`: the small saved results of every reported run (`results/runs/`) and the retrieval measurement (`results/retrieval-4b/`).
- `notebooks/analysis.ipynb`: rebuilds every table and figure in the report from `results/`, with its outputs saved.
- `figures/`: the figures in the report, as the notebook writes them.
- `tests/`: CPU tests for the data pipeline, optimizer, training, resume and sweep runner.

Not included: the tokenized data (`data/`, rebuilt by `lm.prepare_data`), and the run directories (`runs/`, about 29 GB of checkpoints, weight snapshots and full step logs).

## Setup

Requires an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). The CUDA 12.8 PyTorch wheels support both Ampere (RTX 3090) and Blackwell (RTX 5080) cards.

```bash
uv sync                      # installs the exact versions pinned in uv.lock
uv run pytest -q tests       # under a minute on CPU; checks data, optimizer, training, resume
```

## Data

```bash
uv run python -m lm.prepare_data --out data/fineweb-edu --train-tokens 4e9 --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
```

[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (Penedo et al., 2024, ODC-By 1.0) is English web text filtered by a classifier for educational value. The `sample-10BT` subset holds about 10B GPT-2 tokens. Preparation streams it at a pinned revision, tokenizes it with the GPT-2 BPE (vocabulary 50,257), and stops once the train split reaches the requested size. Expect about 8 GB on disk for 4B tokens.

FineWeb-Edu has no official splits. Each document is assigned to train, val, or test by a hash of its id (0.5% each to val and test), so a document is in exactly one split. `data/fineweb-edu/meta.json` records the revision, the split rule, and the token and document counts per split.

## Architectures

The model interface is in `lm/models/base.py`. The dense prelude and coda blocks are in `lm/models/dense.py`, the recurrent core blocks (token selection and MoE) in `lm/models/core.py`, and the assembled model in `lm/models/looped.py`, registered as `recurrent` in `MODELS` in `lm/models/__init__.py`. Every config is the same hybrid of dense prelude/coda and MoE-with-selection core; the files in `configs/` select the layout and are named after the design's runs. A model is an `nn.Module` with three obligations:

- `forward(idx)` returns an `LMOutput`: the logits, an optional `aux_loss` (MoE load balancing), and a `stats` dict that gets logged (expert load, loop count).
- `param_report()` returns total, active, and compute parameter counts. MoE makes active smaller than total. Recurrence makes compute larger than total. The report quotes all three, so every comparison states which one is held fixed.
- Under Muon, these stay on AdamW: every `nn.Embedding`, `TiedEmbedding` (for a tied head, call its `logits(h)`), `AdamWLinear` (use it for MoE routers and indexers), and any parameter named `lm_head`. `runs/<run>/params.json` lists which optimizer owns each tensor.
- Override `end_of_step()` for batch-level state, such as an aux-free MoE bias updated from expert counts. The trainer calls it once per optimizer step, under `no_grad`.

### The model

`tokens -> tied embedding -> 4 dense prelude blocks -> core x n_passes -> 2 dense coda blocks -> RMSNorm -> tied head`, d_model 768, 6 query heads of 128 with one shared key/value vector per token, RoPE (base 100k), QK-norm, pre-norm RMSNorm, no dropout, 4096-token context. Dense blocks use a SwiGLU of width 2048. Core blocks share weights across passes; the prelude output is added back through a zero-initialized gate before each pass after the first (one gate per group and pass). `two_groups` loops the first half of the core three times, then the second half three times. Each core block has:

- **Token selection.** A query attends to the 128 most recent tokens, to earlier history pooled into 4-token chunks (every eligible chunk for the first `dense_warmup_frac` of training (default 5%; every reported 4B and 9.09B run uses 50%), then the top 64 chosen per query by a small indexer trained with a KL loss toward the dense chunk attention), and to a learned per-head sink. One FlexAttention call over `[tokens | chunks]`.
- **MoE.** 24 routed SwiGLU experts of width 256, top 4 by sigmoid score, plus one always-on shared expert of width 256, so the active MLP width is 1280 (a dense block's is 2048). Balancing is an aux-free per-expert bias updated once per optimizer step from expert counts summed over every micro-batch (`end_of_step`), plus a per-sequence balance loss (1e-4) and a router z-loss (1e-3). Dropless.

**Random pass counts.** Setting `pass_weights` in `[model]` (off by default; `configs/grouped_random.toml`) trains the core at a different depth for different sequences: `pass_weights[k-1]` is the share of training sequences that run `k` passes. The schedule and the injection gates are built for the largest count, one gate per group and injected pass as before, and a forward that runs `k` passes uses the first `k` passes of each group (both groups of `two_groups` use the same `k`). Sequences are planned in blocks of 2. A step's `batch_size // 2` blocks are split over the pass counts by largest remainder and shuffled from `(seed, step)`, so the step's mean pass count is fixed: weights `[0.10, 0.15, 0.40, 0.35]` on 64 blocks give 6, 10, 26 and 22 blocks of 1, 2, 3 and 4 passes, exactly 3.0 on average.

The trainer tells the model which micro-batch it is about to run, and the logged `stat/core{i}_pass{p}_load` and `stat/core{i}_load` come out as means over the micro-batches and applications that ran. `n_passes` stays the depth of evaluation and of the init depth scaling, so `val_loss` is at `n_passes` passes; once the final step is done and the summary is written, the run also evaluates each pass count and records the losses as `val_variant` rows in `metrics.jsonl` and `val_by_variant` in `summary.json`. `param_report().compute` uses the weighted mean pass count. The balance loss and router z-loss are summed over core calls, so a sequence's share of them grows with its pass count.

| Config | Layout | Total | Active | Compute |
|---|---|---|---|---|
| `grouped.toml` (default) | 4 + 8 core x 3 passes + 2 | 205.4M | 111.0M | 183.7M |
| `two_groups.toml` | 4 + [R1-R4] x 3, [R5-R8] x 3 + 2 | 205.4M | 111.0M | 183.7M |
| `flop_matched.toml` (bonus: deeper, not looped) | 4 + 24 unique core + 2 | 466.8M | 183.7M | 183.7M |
| `param_matched.toml` | 4 + 8 core x 1 + 2 | 205.4M | 111.0M | 111.0M |

**Compute accounting.** `compute` counts the parameters a token is multiplied through, with looped blocks counted once per pass and only the selected experts counted. The implementation executes the same: on CUDA in bf16 the selected experts run through `torch._grouped_mm`, so no FLOPs are spent on unselected experts (off CUDA, or in float32, every expert runs and the routing weights zero the rest). Two places execute more than `compute` implies, and `tokens_per_s` in the logs is measured, so it already includes them: attention FLOPs are not in `compute` at all (the repo's convention), and the attention kernel scores every eligible chunk and only then discards the unselected ones (selection is a `score_mod` setting them to -inf inside FlexAttention), so the chunk side costs a full 1024-key attention per query: the top-64 selection saves no FLOPs over attending to every chunk, it only changes what is attended.

The `bigram` model in `lm/models/bigram.py` exists only to test the pipeline and to give a floor for validation loss.

## Training

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID    # so CUDA index 0 is the card nvidia-smi lists first (the 3090)
CUDA_VISIBLE_DEVICES=0 uv run python -m lm.train configs/grouped.toml micro_batch=2
CUDA_VISIBLE_DEVICES=1 uv run python -m lm.train configs/two_groups.toml optim.name='"muon"' seed=1 run_name='"two-groups-muon-s1"'
```

The training settings are the defaults in `lm/config.py`, shared by every config file. Config files only name the run, the data, and the `[model]` table. Overrides use `key=value` with TOML values, so strings need inner quotes. Each run writes `runs/<run_name>/` containing the resolved config, environment (package versions, GPU, git commit, dataset meta), parameter report, `metrics.jsonl`, and `ckpt.pt`.

**What a run records.** Every step is a line in `metrics.jsonl`: train loss, the weighted aux loss and its raw parts (indexer KL in nats, balance term, router z term, each a mean per core-block call), the global gradient norm and the norm of each optimizer's share of it (`grad_norm_adamw`, `grad_norm_muon`), the learning-rate multiplier, tokens per second, peak memory, and the GPU's power draw, temperature and SM clock from `nvidia-smi`. Expert load is logged per core block as a 24-vector, both averaged over passes (`stat/core{i}_load`) and per pass (`stat/core{i}_pass{p}_load`), so whether the passes route differently is readable at every step. Validation loss is written every 250 steps. `snapshots/step<N>.pt` holds the full-precision weights every 500 steps, and every 100 steps before the first 500, for analyses that need activations (routing and selection patterns, early-exit loss, per-position loss); the training batches are a deterministic function of `(seed, step)`, so any batch a snapshot saw can be rebuilt. The final checkpoint keeps its optimizer state. `env.json` records the git commit and whether the tree was dirty.

Rerunning the same command after a crash resumes from the last checkpoint. Batches and the torch random state are both derived from `(seed, step)`, so the resumed run sees the same data and, with the same `micro_batch`, the same dropout or routing noise as an uninterrupted one. The test suite checks this with dropout enabled. `--stop-at-step N` time-boxes a session. `micro_batch`, logging, and checkpoint intervals may change between sessions; any other setting change is refused. `sessions.jsonl` records the GPU and `micro_batch` of each session.

**Batch size across GPUs.** The optimizer sees `batch_size` sequences per step (default 128 × 4096 = 524,288 tokens) on every card. `micro_batch` sets how many of those go through the GPU at once; gradients are accumulated over the rest. Each step's sequences are drawn from `(seed, step)` before being split, so the training data does not depend on `micro_batch`. The looped model's step does not depend on it either: there is no dropout, the balance loss is per sequence, and the aux-free bias reads expert counts summed over the whole step (`test_looped_step_does_not_depend_on_micro_batch` runs one step at 1 and 2 and requires identical expert counts and bias, and gradients equal to 1e-3 relative). The random pass counts (`pass_weights`) keep this property by planning per pair of sequences, so it holds for `micro_batch` of 1 or 2 and the model refuses anything else. So run each card at the largest value that fits: `micro_batch=2` on the 24 GB 3090 for every layout, and on the 16 GB 5080 `micro_batch=2` for `param_matched` but the default 1 for the looped and `flop_matched` layouts, where 2 does not fit; the table under Compute budget has the peak memory. A model that adds dropout or a batch-level loss would have to keep `micro_batch` equal across compared runs. Validation always uses a fixed batch of 1, so `val_loss` does not depend on the card.

Both GPUs are in one machine. `CUDA_VISIBLE_DEVICES` picks the card for a single run; the sweep runner below deals runs to both. Without `CUDA_DEVICE_ORDER=PCI_BUS_ID`, CUDA numbers the cards fastest-first, which puts the 5080 at index 0 while `nvidia-smi` shows the 3090 there; the runner sets the variable itself, a hand-launched run must. Compare wall-clock time only between runs on the same card. `sessions.jsonl` records which card ran each session.

### Hyperparameter sweep

```bash
nohup uv run python -m lm.sweep run configs/sweeps/lr.toml > runs/sweep-lr.log 2>&1 &
uv run python -m lm.sweep report configs/sweeps/lr.toml
```

The course asks for at least two training factors at two or more settings each, on one representative architecture. The factors are the optimizer (AdamW alone, or Muon for the hidden matrices with AdamW for the rest) and the peak learning rate (3e-4, 6e-4, 1.2e-3, 2.4e-3), as one 2 × 4 grid on `param_matched`, the cheapest layout, at 1B tokens (1,907 steps, about 6 hours per run, four runs per card) and one seed. The follow-up, written as a second sweep file once the first grid has reported: with Muon's rate held at its best value, only the rate of the parameters that stay on AdamW (`optim.adamw_lr`) moves to half and double of it, a one-factor test of whether sharing the rate across the two optimizers is right for this model. The two factors are swept together on purpose: an optimizer comparison at a single learning rate is confounded, so each optimizer is judged at its own best peak LR, and the LR comparison per optimizer comes from the same runs. Under Muon, each update is rescaled to the size of a typical AdamW update (Liu et al., 2025), so both optimizers share one learning rate and one weight decay, and the same grid is meaningful for both. Everything else is the shared default, including the schedule: linear warmup over 2% of steps, then cosine decay to 10% of the peak. The 4B runs use the winners, Muon at 2.4e-3 with the AdamW side at 4.8e-3, plus a separate rate for the chunk indexer (`optim.index_lr`, 3e-4): the indexer's ReLU scorer died for good within 100 steps at every indexer rate of 1.2e-3 and above, both sweeps included, and 3e-4 was the rate that stayed alive. The first launch of the 4B runs had it dead; they were restarted from step 0 with the separate rate, and the dead-indexer runs are kept under `runs/dead-indexer/`.

The sweep runs keep dense selection for the whole run (`model.dense_warmup_frac = 1.0`). The first attempt switched to learned selection after 5% of steps, the default, and the indexer never learned: at the switch the dense attention over history chunks was still nearly uniform (its entropy within 0.1-0.3 nats of uniform, no recency structure), so the indexer had copied nothing, and once its arbitrary picks drove the attention the ranking it had started to learn in the dense phase decayed to the uniform baseline within 200 steps. DeepSeek's recipe never meets this case: V3.2 initializes its indexer on a frozen, fully trained dense model, and V4-Flash trains dense for its first 1T tokens and enables sparse attention only at 64K context. Those two runs are kept under `runs/early-switch-sweep/` as the record. The dense sweep runs double as the selection-free baselines, and their weight snapshots show when the jointly trained indexer's ranking becomes good on a model of this size, which decided the dense fraction for the 4B runs: dense selection for the first half of training, then learned selection.

Six of the eight sweep runs (the four AdamW runs and Muon at 3e-4 and 6e-4) trained on code that switched to sparse selection the moment the last step finished, so their step-1907 validation ran through an indexer that had never driven attention and came out 0.011 to 0.066 nats above step 1750 while the training loss kept falling. Their `metrics.jsonl` keeps that point as the record, and the `last_val_loss` column of `report` shows it. Their `summary.json` carries the dense re-evaluation of the final checkpoint as `final_val_loss` (`python -m lm.correct_final_val`), which matches the trainer's own evaluation to 1e-5 on an unaffected snapshot, and the recorded value under `final_val_loss_as_trained`. The gap itself is a measurement: what cold-switched sparse selection costs a 1B-token dense model, larger at the higher learning rates where attention is sharper.

A sweep is a TOML file in `configs/sweeps/`: the base config, a run-name prefix, `[shared]` overrides for every run, a `[gpus]` table mapping `nvidia-smi` index to that card's `micro_batch`, and one or more `[[grid]]` tables, each the cartesian product of its lists. The runner checks every run's config before launching anything, then keeps one training process per card and starts the next run whenever a card frees up. Rerunning the same command skips finished runs and resumes partial ones from their checkpoints, so a crash or reboot costs nothing but the steps since the last checkpoint. Do not point two runners at the same card. Runs land in `runs/` with the sweep prefix; `notebooks/analysis.ipynb` separates them from the architecture runs by that prefix. `report` prints one row per run with its status, validation loss, tokens per second, and training hours, which is the convergence, stability, and cost comparison the write-up needs. Batch size was left out of the sweep deliberately: under a fixed token budget it changes the step count and the best learning rate with it, and the useful batch size grows with training length, so a result at 1B tokens would not carry to the 4B runs.

## Evaluation

```bash
uv run python -m lm.evaluate runs/main-grouped --split val
uv run python -m lm.evaluate runs/main-grouped --split test     # final numbers only
```

All model and hyperparameter decisions use `val`. Run `test` once per final configuration. The result goes to `runs/<run>/eval_<split>.json`.

## Reproducing the report

Each step names the command that produced the reported numbers. The `[gpus]` table in each sweep file maps an `nvidia-smi` index to that card's `micro_batch`; edit it to match your machine. A 4B-token run takes 22 to 74 hours on one RTX 3090 or RTX 5080.

1. **Data.** `uv run python -m lm.prepare_data --out data/fineweb-edu --train-tokens 4e9 --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
2. **Hyperparameter study** (1B tokens each):
   ```bash
   for s in lr lr_ext adamw_lr_half adamw_lr_double seed2; do uv run python -m lm.sweep run configs/sweeps/$s.toml; done
   uv run python -m lm.correct_final_val runs/sweep-lr-adamw-lr0.000{3,6} runs/sweep-lr-adamw-lr0.00{12,24} runs/sweep-lr-muon-lr0.000{3,6}
   ```
   The second command re-evaluated the six reported runs whose final evaluation ran in the wrong attention mode (see Hyperparameter sweep above). The bug only hit runs whose dense phase covered the whole run, and the code here is fixed, so freshly trained study runs do not need this step. The reported second-seed run was stopped at step 1,355 of 1,907; `seed2.toml` runs it to the end.
3. **Main runs** (4B tokens), then the longer runs (9.09B tokens):
   ```bash
   for s in main_param_matched main_3090 main_flop_matched main_random main8b_grouped main8b_flop_matched; do uv run python -m lm.sweep run configs/sweeps/$s.toml; done
   ```
4. **Test evaluation**, once per final checkpoint:
   ```bash
   for r in main-param-matched main-grouped main-two_groups main-random-grouped main-flop-matched main9b-grouped main9b-flop-matched; do uv run python -m lm.evaluate runs/$r --split test; done
   ```
5. **Retrieval overlap:** `uv run python -m lm.retrieval runs/main-grouped runs/main-flop-matched` writes `results/retrieval-4b/`.
6. **Tables and figures:** with the full run directories, `uv run python -m lm.export_results` first copies their small result files from `runs/` into `results/runs/`. Then
   ```bash
   uv run jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
   ```
   rebuilds every table and figure and writes the figures to `figures/`. On a fresh clone, skip the export and run only the notebook: it needs no GPU and no `runs/`, and reads the `results/` already in the repository.

**Loading a checkpoint.** Trained checkpoints are not published. A run writes its final weights, with optimizer state, to `runs/<run>/ckpt.pt`, and weight snapshots to `runs/<run>/snapshots/`. To load one:

```python
from pathlib import Path
import torch
from lm.evaluate import load_run

model, cfg, data, step = load_run(Path("runs/main-grouped"), torch.device("cuda"))
```

## Compute budget

Measured at 4096-token context, bf16, `torch.compile`, no gradient checkpointing, steady state after compile, one forward+backward of `micro_batch` sequences:

| Config | Card | micro_batch | Tokens/s | Peak memory | Hours per 4B tokens |
|---|---|---|---|---|---|
| `grouped` | RTX 3090 (420 W) | 2 | 19.7k | 16.1 GB | 56 |
| `grouped` | RTX 5080 | 1 | 19.2k | 8.7 GB | 58 |
| `two_groups` | RTX 3090 (420 W) | 2 | 20.1k | 16.1 GB | 55 |
| `two_groups` | RTX 5080 | 1 | 18.9k | 8.7 GB | 59 |
| `param_matched` | RTX 3090 (420 W) | 2 | 51.6k | 8.0 GB | 22 |
| `param_matched` | RTX 5080 | 1 | 47.7k | 4.6 GB | 23 |
| `param_matched` | RTX 5080 | 2 | 52.7k | 10.4 GB | 21 |
| `flop_matched` | RTX 3090 (420 W) | 2 | 19.6k | 17.5 GB | 57 |
| `flop_matched` | RTX 5080 | 1 | 18.7k | 10.1 GB | 59 |

These are sparse-selection numbers from a forward+backward probe without optimizer state, which is what 95% of a run is; the dense warmup is about 12% faster. In the trainer itself, with AdamW state resident, `grouped` ran steps 2-8 at 19.6-20.0k tok/s and 18.4 GB on the 3090 (micro_batch 2) and 17.6-19.2k tok/s and 11.0 GB on the 5080 (micro_batch 1), with identical losses on both cards and no recompiles. Through the sweep runner, `param_matched` at micro_batch 2 ran steps 6-10 at 42-47k tok/s on the 3090 (AdamW) and 45-50k tok/s on the 5080 (Muon), 9.8-10.4 GB peak, so a 1B-token sweep run takes about 6 hours on either card. The global batch is 128 × 4096 = 524,288 tokens on every card, so 4B tokens is 7,629 steps.

Gradient checkpointing (`model.grad_checkpoint=true`) cuts peak memory to 3 GB but costs 2.7x in speed, because the forward recomputed during backward runs outside the compiled graph. Per core-block call, fused attention costs about 3.6 ms and the grouped MoE about 3.6 ms forward+backward at 4096 tokens on the 3090; a dense block costs about 4 ms. Re-benchmark with `--stop-at-step 4` after any model change; step 1 includes compilation.

**A compiler trap worth knowing.** The trainer compiles the whole model, so FlexAttention and its selection `score_mod` are lowered inside one large inductor graph. In torch 2.11 that path read the scatter output captured by the `score_mod` (the per-query selected-chunk buffer) wrongly, whatever its dtype: at the real attention shape in bf16 the sparse attention output was 48% off and its gradient 2x too large at initialization, growing to thousands of times as attention sharpened, while the standalone compiled kernel, the `aot_eager` backend, eager execution, and dense selection were all correct. Scattering straight into an int8 buffer, `clone()`, and `contiguous()` did not help; converting the buffer to int8 with a separate kernel fixed training but raised a layout assertion in the eval graph. So the selection kernel now runs from eager Python through its own compiled wrapper, behind a graph break (`_selected_attention` in `lm/models/core.py`), and is never lowered inside the whole-model graph; dense selection, which has no `score_mod`, stays inlined. `test_sparse_attention_inside_a_compiled_graph_matches_eager` compares the compiled module against eager at that shape, in training and in eval, so the trap cannot return silently. Any change to the attention or the compile setup should keep that test and re-measure throughput, since the graph break costs some fusion around the attention call.
