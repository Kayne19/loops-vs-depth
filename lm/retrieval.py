"""Compare sparse retrieval across effective depths on identical validation text.

    python -m lm.retrieval runs/main-grouped runs/main-flop-matched
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .evaluate import load_run


@torch.inference_mode()
def capture(run, windows, positions, device):
    model, cfg, data, step = load_run(run, "cpu")
    model = model.to(device).eval().requires_grad_(False)
    if model.dense_selection:
        raise ValueError(f"{run} is using dense selection")
    layout = [(entry, block) for entry, (_, blocks) in enumerate(model.schedule) for block in blocks]
    records, current, handles = [], [], []
    # Observe the exact logits consumed by selection; do not alter model execution.
    for block in model.core:
        attn = block.attn
        original = attn._selection_score_mod

        def observe(logits, t, n, original=original, attn=attn):
            selected = logits[0, positions].topk(min(attn.cfg.index_topk, n), dim=-1).indices
            current.append(selected.cpu().numpy())
            return original(logits, t, n)

        attn._selection_score_mod = observe
        handles.append((attn, original))
    try:
        for i, window in enumerate(windows):
            current.clear()
            x = torch.tensor(window.astype(np.int64), device=device)[None]
            # Stop after the core: coda and vocabulary logits cannot affect retrieval.
            with torch.autocast(torch.device(device).type, dtype=getattr(torch, cfg.dtype), enabled=device != "cpu"):
                cos, sin = model.cos[:x.size(1)], model.sin[:x.size(1)]
                h = model.embed(x)
                for block in model.prelude:
                    h = block(h, cos, sin)
                h0 = h
                for gate, blocks in model.schedule:
                    if gate is not None:
                        h = h + model.inject_gates[gate] * h0
                    for b in blocks:
                        h, _, _ = model.core[b](h, cos, sin, False)
            if len(current) != len(layout):
                raise RuntimeError("Capture did not match execution schedule")
            records.append(np.stack(current))
            print(f"{run.name}: {i + 1}/{len(windows)}", flush=True)
    finally:
        for attn, original in handles:
            attn._selection_score_mod = original
    info = dict(run=run.resolve().name, step=step, layout=layout, dtype=cfg.dtype,
                chunk_size=model.chunk_size, window=model.core[0].attn.cfg.window,
                topk=model.core[0].attn.cfg.index_topk)
    del model
    if device != "cpu":
        torch.cuda.empty_cache()
    return np.stack(records), info


def compare(a, b, n_chunks):
    """Inputs (depth, query, k); return all-depth Jaccard and union overlap."""
    ma = np.zeros((*a.shape[:2], n_chunks), dtype=np.float32)
    mb = np.zeros((*b.shape[:2], n_chunks), dtype=np.float32)
    np.put_along_axis(ma, a, 1, axis=-1)
    np.put_along_axis(mb, b, 1, axis=-1)
    intersection = np.einsum("dqn,eqn->deq", ma, mb, optimize=True)
    matrix = (intersection / (a.shape[-1] + b.shape[-1] - intersection)).mean(-1)
    ua, ub = ma.any(0), mb.any(0)
    union = ((ua & ub).sum(-1) / (ua | ub).sum(-1)).mean()
    # Earliest retrieval depth for chunks retrieved by both networks.
    common = ua & ub
    shifts = (mb.argmax(0) - ma.argmax(0))[common]
    return matrix, float(union), shifts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recurrent", type=Path)
    p.add_argument("deep", type=Path)
    p.add_argument("--windows", type=int, default=16)
    p.add_argument("--queries", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=Path("results/retrieval-4b"))
    args = p.parse_args()
    from .config import from_dict
    from .data import TokenData
    configs = [from_dict(json.loads((r / "config.json").read_text())) for r in (args.recurrent, args.deep)]
    data = [TokenData(c.data_dir) for c in configs]
    if configs[0].seq_len != configs[1].seq_len or data[0].meta != data[1].meta:
        raise ValueError("Models must share sequence length and dataset metadata")
    if args.windows < 2 or args.queries < 1:
        p.error("Use at least two windows and one query")
    length = configs[0].seq_len
    def selection(c):
        return tuple(c.model.get(k, default) for k, default in (("chunk_size", 4), ("window", 128), ("index_topk", 64)))
    chunk, window, k = selection(configs[0])
    if selection(configs[1]) != (chunk, window, k):
        raise ValueError("Selection configurations differ")
    first = window + (k + 1) * chunk - 1
    positions = np.unique(np.linspace(first, length - 1, args.queries, dtype=int))
    if first >= length:
        raise ValueError("No query has more eligible chunks than topk")
    tokens = data[0].tokens("val")
    if len(tokens) < args.windows * (length + 1):
        raise ValueError("Not enough validation tokens")
    windows = np.stack([tokens[i * (length + 1):i * (length + 1) + length] for i in range(args.windows)])
    a, ai = capture(args.recurrent, windows, positions, args.device)
    b, bi = capture(args.deep, windows, positions, args.device)
    matrices, unions, shifts = zip(*(compare(x, y, length // chunk) for x, y in zip(a, b)))
    matrices = np.stack(matrices)
    mean = matrices.mean(0)
    if mean.shape[0] != mean.shape[1]:
        raise ValueError("Equal effective depths required")
    diagonal = matrices.diagonal(axis1=1, axis2=2).mean(-1)
    all_shifts = np.concatenate(shifts)
    # Random uniform top-k reference, separately at each query's eligible history.
    rng = np.random.default_rng(0)
    random_j = []
    for q in positions:
        n = (q - window + 1) // chunk
        overlaps = [len(set(rng.choice(n, k, replace=False)) & set(rng.choice(n, k, replace=False))) for _ in range(1000)]
        random_j.append(np.mean([x / (2 * k - x) for x in overlaps]))
    result = dict(recurrent=ai, deep=bi, split="val", windows=args.windows,
                  query_positions=positions.tolist(), input_sha256=hashlib.sha256(windows.tobytes()).hexdigest(),
                  aligned_jaccard=float(diagonal.mean()),
                  aligned_window_stderr=float(diagonal.std(ddof=1) / np.sqrt(len(diagonal))),
                  random_depth_pairing_jaccard=float(mean.mean()),
                  aligned_minus_random_depth_pairing=float(diagonal.mean() - mean.mean()),
                  union_over_depth_jaccard=float(np.mean(unions)),
                  random_uniform_jaccard=float(np.mean(random_j)),
                  first_retrieval_depth_shift_mean=float(all_shifts.mean()),
                  first_retrieval_depth_absolute_shift_mean=float(np.abs(all_shifts).mean()),
                  first_retrieval_same_depth_fraction=float((all_shifts == 0).mean()),
                  best_deep_depth_per_recurrent_depth=(mean.argmax(1) + 1).tolist(),
                  jaccard_matrix=mean.tolist(),
                  notes="Chunks, not raw tokens or attention weights. Positive shift means deeper model retrieves later. First retrieval statistics condition on chunks selected by both models. Uniform random reference does not control for recency preferences. Windows are the uncertainty unit; queries are correlated.")
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "selections.npz", recurrent=a, deep=b, positions=positions, window_matrices=matrices)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(mean, origin="lower", extent=(.5, mean.shape[1]+.5, .5, mean.shape[0]+.5), vmin=0, vmax=1)
    ax.plot([1, len(mean)], [1, len(mean)], "w--", linewidth=.8)
    ax.set(xlabel="Deeper model: core application", ylabel="Recurrent model: core application", title="Selected history chunk Jaccard overlap")
    fig.colorbar(image, ax=ax, label="Mean Jaccard")
    fig.tight_layout()
    fig.savefig(args.out / "depth_overlap.png", dpi=180)
    print(json.dumps({k: v for k, v in result.items() if k not in ("jaccard_matrix", "recurrent", "deep", "query_positions")}, indent=2))


if __name__ == "__main__":
    main()
