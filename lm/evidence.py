import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

NOISE_FACTOR = 2.0

FINAL_VAL_WINDOWS = "final_val_windows.json"

NOISE_NOTE = (
    "within/outside noise is a gap against 2x the standard error of the per-window difference, since every run scores the same "
    "eval windows. 'unpaired' means the runs' window files are missing or do not match, so the bound treats the runs as independent, which overstates "
    "the noise. Both leave out seed-to-seed variance, which is larger for runs trained separately"
)


@dataclass(frozen=True)
class EvalEvidence:
    split: str
    loss: float
    stderr: float | None
    n_batches: int
    n_tokens: int
    dense_selection: bool | None
    dtype: str
    batch_losses: tuple[float, ...]

    def record(self, prefix: str) -> dict:
        return {
            f"{prefix}_loss": self.loss,
            f"{prefix}_loss_stderr": self.stderr,
            f"{prefix}_n_tokens": self.n_tokens,
            f"{prefix}_dense_selection": self.dense_selection,
        }

    def __str__(self) -> str:
        noise = "se n/a" if self.stderr is None else f"se {self.stderr:.4f}"
        selection = {True: "dense", False: "sparse", None: "no selection"}[self.dense_selection]
        return f"{self.split} {self.loss:.4f} ({noise}, {self.n_batches} batches, {self.n_tokens:,} tok; {selection}, {self.dtype})"


def stderr_of_batch_losses(losses: Sequence[float], sizes: Sequence[int]) -> float | None:
    k = len(losses)
    if k < 2:
        return None
    total = sum(sizes)
    mean = sum(loss * n for loss, n in zip(losses, sizes)) / total
    variance = sum((n / total) ** 2 * (loss - mean) ** 2 for loss, n in zip(losses, sizes)) * k / (k - 1)
    return math.sqrt(variance)


def write_windows(path: Path, evidence: EvalEvidence) -> None:
    path.write_text(json.dumps(evidence.batch_losses))


def read_windows(path: Path) -> list[float] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


Verdict = Literal["within noise", "outside noise", "within unpaired noise", "outside unpaired noise", "noise unknown"]


@dataclass(frozen=True)
class Comparison:
    delta: float
    stderr: float | None
    paired: bool
    verdict: Verdict

    @property
    def gap(self) -> str:
        return f"{self.verdict} ({self.delta:+.4f})"


def compare(
    a: float, a_stderr: float | None, b: float, b_stderr: float | None,
    a_windows: Sequence[float] | None = None, b_windows: Sequence[float] | None = None,
) -> Comparison:
    delta = b - a
    if not (math.isfinite(a) and math.isfinite(b)):
        return Comparison(delta, None, False, "noise unknown")
    if _pairable(a, a_windows, b, b_windows):
        diffs = [y - x for x, y in zip(a_windows, b_windows)]
        stderr, paired = stderr_of_batch_losses(diffs, [1] * len(diffs)), True
    else:
        known = [s for s in (a_stderr, b_stderr) if s is not None and math.isfinite(s)]
        stderr, paired = (math.hypot(*known) if len(known) == 2 else None), False
    if stderr is None:
        return Comparison(delta, None, paired, "noise unknown")
    side = "within" if abs(delta) <= NOISE_FACTOR * stderr else "outside"
    return Comparison(delta, stderr, paired, f"{side} noise" if paired else f"{side} unpaired noise")


def _pairable(a: float, a_windows: Sequence[float] | None, b: float, b_windows: Sequence[float] | None) -> bool:
    if a_windows is None or b_windows is None or len(a_windows) != len(b_windows) or len(a_windows) < 2:
        return False
    return all(abs(sum(w) / len(w) - loss) < 1e-6 for w, loss in ((a_windows, a), (b_windows, b)))
