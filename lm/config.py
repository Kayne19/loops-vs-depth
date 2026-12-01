"""Run configuration: dataclass defaults, then a TOML file, then `key=value` overrides.

The defaults below are the shared experiment settings. Config files only name the
run, the data, and the [model] table, so every architecture comparison uses the
same training setup by construction. The resolved config is written into every run
directory, so a run can be reproduced from its own folder.
"""

import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal


@dataclass
class OptimConfig:
    name: Literal["adamw", "muon"] = "adamw"
    lr: float = 6e-4
    """Peak learning rate for both optimizers. Muon's updates are rescaled to AdamW's
    update size (see lm/optim.py), so one value is meaningful for both."""
    adamw_lr: float | None = None
    """Under `muon`, a separate peak for the parameters that stay on AdamW (embeddings,
    head, routers, 1D tensors, and indexers unless `index_lr` is set). None shares `lr`.
    Rejected under `adamw`, where it would just rename `lr`."""
    index_lr: float | None = None
    """Separate peak for the chunk indexer's projections (IndexerLinear modules). None
    keeps them at the AdamW-side rate. The indexer's ReLU died for good within 100 steps
    at 1.2e-3 and above; 3e-4 stayed alive."""
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1
    muon_momentum: float = 0.95
    warmup_frac: float = 0.02
    min_lr_frac: float = 0.1
    """Cosine decay ends at this fraction of the peak learning rate."""
    grad_clip: float = 1.0

    def __post_init__(self):
        if self.adamw_lr is not None and self.name != "muon":
            raise SystemExit("optim.adamw_lr only applies under optim.name = \"muon\"; set optim.lr instead")


@dataclass
class TrainConfig:
    run_name: str
    data_dir: str
    out_root: str = "runs"
    seed: int = 0
    seq_len: int = 4096
    batch_size: int = 128
    """Sequences per optimizer step: 128 x 4096 = 524,288 tokens. This is the batch
    the optimizer sees, identical on every GPU."""
    micro_batch: int = 1
    """Sequences per forward/backward pass; gradients are accumulated over
    batch_size // micro_batch passes. The step's data does not depend on it, but
    dropout masks and any batch-level aux loss are computed per micro-batch, so keep
    it equal across runs you compare. It may differ when resuming."""
    max_tokens: int = 4_000_000_000
    """Training budget, about 20 tokens per parameter for a 200M model. All runs in
    one comparison share it; it sets the step count."""
    eval_interval: int = 250
    eval_tokens: int = 4_000_000
    """Validation is the first eval_tokens of val.bin, identical for every run."""
    log_interval: int = 1
    ckpt_interval: int = 250
    snapshot_interval: int = 500
    """Steps between full-precision weight snapshots kept for analysis; 0 disables.
    The final weights are in ckpt.pt."""
    compile: bool = True
    dtype: Literal["bfloat16", "float32"] = "bfloat16"
    init_from: str | None = None
    """Run directory whose final weights initialize the model (fresh optimizer and
    schedule), for continued training on a second dataset."""
    optim: OptimConfig = field(default_factory=OptimConfig)
    model: dict[str, Any] = field(default_factory=dict)
    """`name` selects the architecture in lm/models/__init__.py; every other key goes
    to its __init__."""

    def __post_init__(self):
        if self.micro_batch < 1 or self.batch_size < 1 or self.batch_size % self.micro_batch:
            raise SystemExit(f"batch_size {self.batch_size} must be a positive multiple of micro_batch {self.micro_batch}")
        if self.total_steps < 1:
            raise SystemExit(f"max_tokens={self.max_tokens} is less than one step of {self.tokens_per_step} tokens")

    @property
    def grad_accum(self) -> int:
        return self.batch_size // self.micro_batch

    @property
    def tokens_per_step(self) -> int:
        return self.seq_len * self.batch_size

    @property
    def total_steps(self) -> int:
        return self.max_tokens // self.tokens_per_step

    @property
    def run_dir(self) -> Path:
        return Path(self.out_root) / self.run_name


BOOKKEEPING_FIELDS = {"out_root", "micro_batch", "eval_interval", "eval_tokens", "log_interval", "ckpt_interval", "snapshot_interval", "compile"}
"""Fields that do not change the training data or schedule, so they may differ when
resuming, e.g. continuing a run on a GPU with less memory."""


def training_identity(cfg: TrainConfig) -> dict[str, Any]:
    return {k: v for k, v in asdict(cfg).items() if k not in BOOKKEEPING_FIELDS}


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> TrainConfig:
    raw = tomllib.loads(Path(path).read_text())
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"override {item!r} is not key=value")
        _set_dotted(raw, key.strip(), _parse_value(value.strip(), item))
    return from_dict(raw)


def from_dict(raw: dict[str, Any]) -> TrainConfig:
    raw = dict(raw)
    optim_raw = dict(raw.pop("optim", {}))
    _reject_unknown_keys(OptimConfig, optim_raw)
    if "betas" in optim_raw:
        b1, b2 = optim_raw["betas"]
        optim_raw["betas"] = (b1, b2)
    model = raw.pop("model", {})
    if "name" not in model:
        raise SystemExit("config needs [model] name = ...")
    _reject_unknown_keys(TrainConfig, raw)
    return TrainConfig(**raw, optim=OptimConfig(**optim_raw), model=model)


def _reject_unknown_keys(cls, raw: dict[str, Any]) -> None:
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise SystemExit(f"unknown {cls.__name__} keys: {sorted(unknown)}")


def _set_dotted(raw: dict[str, Any], key: str, value: Any) -> None:
    *parents, leaf = key.split(".")
    node = raw
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def _parse_value(text: str, item: str) -> Any:
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        raise SystemExit(f"override {item!r}: the value must be TOML, so strings need quotes, e.g. optim.name='\"muon\"'")
