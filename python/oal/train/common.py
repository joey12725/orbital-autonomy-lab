"""Run directories, seed lists, thread caps and the interaction-budget convention.

A run directory holds:

    config.json     every input needed to rerun: algorithm config, seed, backend,
                    manifest path and digest, observation schema digest, git commit
    metrics.jsonl   one JSON object per training wave (or ranker epoch)
    checkpoints/    latest.pt and any periodic checkpoints
    eval.jsonl      one JSON object per evaluated policy and seed
    summary.json    budget accounting, final evaluation and the backend notice

Every JSONL row carries `backend`, and on the mock also the notice that its
numbers are not results.

Interaction budget: one environment transition is one decision row submitted to
`step`, counted across all nodes. When a transition budget is given it is the
only stopping rule. Trainers stop at the first wave boundary at or after it,
because the return is only known when an episode ends; the summary records the
exact count and the overshoot, which is never negative.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import torch

from oal.env import MOCK_NOTICE  # noqa: F401  (re-exported)

# The held-out evaluation seeds every policy family is scored on by default, so
# RL, ranker and rule results pair seed by seed. Training and demonstration
# seeds carry the top bit (oal.env.derive_seeds, oal.env.demo_seeds) and never
# fall in this range.
DEFAULT_EVAL_SEEDS = "0:64"


def parse_seeds(spec: str) -> list[int]:
    """'0:64' -> 0..63, '1,5,9' -> [1, 5, 9], '0:64,100' -> both."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a, b = part.split(":")
            out.extend(range(int(a), int(b)))
        else:
            out.append(int(part))
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate seeds in {spec!r}")
    return out


def set_threads(n: int) -> None:
    torch.set_num_threads(max(1, int(n)))


def file_digest(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None


def budget_report(transitions: int, budget: int | None) -> dict[str, Any]:
    return {
        "transitions": int(transitions),
        "budget_transitions": budget,
        "overshoot": None if budget is None else int(transitions) - int(budget),
    }


class RunDir:
    def __init__(self, path: str | Path, resume: bool = False, label: dict | None = None):
        self.path = Path(path)
        # Merged into every JSONL row: the backend, and the notice on the mock.
        self.label = dict(label or {})
        if self.path.exists() and any(self.path.iterdir()) and not resume:
            raise FileExistsError(f"run directory {self.path} is not empty (use --resume)")
        (self.path / "checkpoints").mkdir(parents=True, exist_ok=True)

    def write_json(self, name: str, obj: Any) -> Path:
        p = self.path / name
        p.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n")
        return p

    def append_jsonl(self, name: str, obj: Any) -> None:
        with (self.path / name).open("a") as f:
            row = {**obj, **self.label} if isinstance(obj, dict) else obj
            f.write(json.dumps(row, sort_keys=True, default=_json_default) + "\n")


def _json_default(o: Any):
    import numpy as np

    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")
