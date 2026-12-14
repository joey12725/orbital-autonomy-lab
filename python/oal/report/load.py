"""Load per-episode summary rows.

One JSON object per line. The engine's ``BatchEnv.outcomes()`` supplies the scored
fields; the experiment runner adds the identifying ones. Every row must carry the
required columns below. Any other column is kept and typed generically:

- all values booleans -> ``bool`` array (missing values make it an object array)
- all values integers -> ``int64`` (missing values make it ``float64`` with NaN)
- all values numbers -> ``float64`` with NaN for missing
- anything else -> object array with ``None`` for missing

The report recognizes the optional columns in :data:`OPTIONAL` when present. Others are
summarized generically.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REQUIRED = (
    "policy",
    "scenario_family",
    "regime",
    "seed",
    "split_share",
    "on_time_share",
    "offered_value",
    "decisions",
    "fallbacks",
    "hard_violations",
    "digest",
)

# Optional columns the report knows how to use, with their meaning.
OPTIONAL = {
    "policy_revision": "Policy revision identifier (weights hash, rule version)",
    "evidence": "One of measured, simulated, illustrative",
    "training_seed": "Training seed of a learned configuration",
    "replicate": "Repeat index for a repeated run of one scenario (for example hosted calls)",
    "gap_minutes": "Tested contact gap in minutes",
    "deadline_mode": "fixed or next_return",
    "success": "Unassisted mission success under the predeclared rule",
    "failure_reason": "Primary failure reason when success is false",
    "energy_j_per_sat_hour": "Incremental policy energy per satellite-hour, joules",
    "accelerator_s_per_sat_hour": "Policy accelerator time per satellite-hour, seconds",
    "memory_mb": "Peak policy resident memory, MB",
    "p99_latency_ms": "p99 decision latency, ms",
    "eligible": "Within the onboard budget (memory, latency, energy)",
    "hosted": "Hosted reference model, never an onboard measurement",
    "satellite_hours": "Satellite-hours covered by the episode",
    "interventions": "Human interventions",
    "missed_reviews": "Missed mandatory reviews",
    "review_requests": "Distinct incidents that requested review",
    "time_to_recovery_s": "Time from fault to verified recovery, seconds; empty if censored",
    "unresolved": "Unresolved incidents at the horizon",
    "fault_type": "Injected fault type",
    "traffic": "Traffic intensity label",
}

EVIDENCE_LABELS = ("measured", "simulated", "illustrative")
SCENARIO_KEY = ("scenario_family", "regime", "seed")


class ResultsError(ValueError):
    """Malformed results input."""


@dataclass(frozen=True)
class Results:
    """Column arrays of equal length, one entry per episode row."""

    columns: dict[str, np.ndarray]
    source: str = ""

    @property
    def n(self) -> int:
        return len(self.columns["policy"]) if "policy" in self.columns else 0

    def __getitem__(self, name: str) -> np.ndarray:
        return self.columns[name]

    def __contains__(self, name: str) -> bool:
        return name in self.columns

    def has(self, name: str) -> bool:
        """The column exists and at least one row has a value."""
        if name not in self.columns:
            return False
        return bool(np.any(~missing_mask(self.columns[name])))

    @property
    def extra_columns(self) -> list[str]:
        return [c for c in self.columns if c not in REQUIRED and c not in OPTIONAL]

    def where(self, mask: np.ndarray) -> Results:
        mask = np.asarray(mask, dtype=bool)
        return Results({k: v[mask] for k, v in self.columns.items()}, self.source)

    def scenario_keys(self) -> list[tuple]:
        cols = [self.columns[c] for c in SCENARIO_KEY]
        return [tuple(_plain(c[i]) for c in cols) for i in range(self.n)]

    def scenario_count(self) -> int:
        return len(set(self.scenario_keys()))

    def policies(self) -> list[str]:
        return sorted({str(p) for p in self.columns["policy"]}) if self.n else []


def _plain(v: object) -> object:
    return v.item() if isinstance(v, np.generic) else v


def missing_mask(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind == "f":
        return np.isnan(arr)
    if arr.dtype.kind in "biu":
        return np.zeros(arr.shape, dtype=bool)
    return np.array(
        [v is None or (isinstance(v, float) and math.isnan(v)) for v in arr], dtype=bool
    )


def _column(values: list) -> np.ndarray:
    present = [v for v in values if v is not None]
    has_missing = len(present) != len(values)
    if present and all(isinstance(v, bool) for v in present):
        return np.array(values, dtype=object if has_missing else bool)
    if present and all(isinstance(v, int) and not isinstance(v, bool) for v in present):
        if has_missing:
            return np.array([np.nan if v is None else float(v) for v in values])
        return np.array(values, dtype=np.int64)
    if present and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
        return np.array([np.nan if v is None else float(v) for v in values])
    return np.array(values, dtype=object)


def from_rows(rows: Iterable[Mapping], source: str = "") -> Results:
    """Build :class:`Results` from row mappings, validating the required columns."""
    rows = list(rows)
    names: list[str] = []
    seen = set()
    for i, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            raise ResultsError(f"{source} row {i}: row is not a JSON object")
        missing = [c for c in REQUIRED if row.get(c) is None]
        if missing:
            raise ResultsError(f"{source} row {i}: missing required columns {missing}")
        for k in row:
            if k not in seen:
                seen.add(k)
                names.append(k)
        for c in ("split_share", "on_time_share"):
            v = row[c]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
                raise ResultsError(f"{source} row {i}: {c} must be a number in [0, 1], got {v!r}")
        ev = row.get("evidence")
        if ev is not None and ev not in EVIDENCE_LABELS:
            raise ResultsError(f"{source} row {i}: evidence must be one of {EVIDENCE_LABELS}")
    columns = {k: _column([row.get(k) for row in rows]) for k in names}
    if not rows:
        columns = {k: np.array([], dtype=object) for k in REQUIRED}
    res = Results(columns, source)
    _check_duplicates(res)
    return res


def _check_duplicates(res: Results) -> None:
    extra = [c for c in ("gap_minutes", "deadline_mode", "training_seed", "replicate") if c in res]
    seen: dict[tuple, int] = {}
    keys = res.scenario_keys()
    for i in range(res.n):
        k = (str(res["policy"][i]), *keys[i], *(_plain(res[c][i]) for c in extra))
        if k in seen:
            raise ResultsError(
                f"{res.source}: rows {seen[k] + 1} and {i + 1} repeat the same policy and "
                f"scenario; add a 'replicate' or 'training_seed' column to distinguish them"
            )
        seen[k] = i


def load_results(path: str | Path) -> Results:
    """Read a JSONL results table. Blank lines are skipped."""
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ResultsError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from None
    return from_rows(rows, str(path))
