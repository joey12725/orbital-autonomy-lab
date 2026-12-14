"""Paired comparisons over whole scenario seeds.

The unit of resampling is one independent scenario: a ``(scenario_family, regime,
seed)`` key by default. Every policy runs on the same scenarios, so each scenario
contributes one paired difference per comparison. Jobs inside an episode are never
resampled, and repeated runs of one policy on one scenario (training seeds, repeated
hosted calls) are averaged into one value before pairing. Their spread is reported
separately by :mod:`oal.stats.training`.

Intervals are percentile bootstrap intervals: draw scenarios with replacement, take the
mean paired difference, and read the 2.5th and 97.5th percentiles of the resampled
means. Resample indices depend only on the seed, the number of scenarios and the number
of resamples, so a comparison gives the same interval whether it is computed alone or
alongside other policies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

DEFAULT_KEY = ("scenario_family", "regime", "seed")
DEFAULT_RESAMPLES = 10_000
# Upper bound on the elements of one block of resample indices. Chosen so a block uses
# about 8 MB per compared policy; it never changes the drawn indices.
_BLOCK_ELEMENTS = 1_000_000


@dataclass(frozen=True)
class PairedTable:
    """Per-scenario values for several policies, one row per scenario key.

    ``values[s, p]`` is the mean of policy ``p`` over its runs of scenario ``s``.
    ``runs[s, p]`` is how many runs were averaged. ``regimes[s]`` is the scenario's
    regime label, or ``None`` when no regime column was given.
    """

    value: str
    policies: tuple[str, ...]
    keys: tuple[tuple, ...]
    values: np.ndarray
    runs: np.ndarray
    regimes: np.ndarray | None
    dropped_keys: tuple[tuple, ...] = field(default=())

    @property
    def n(self) -> int:
        return len(self.keys)

    def column(self, policy: str) -> np.ndarray:
        try:
            return self.values[:, self.policies.index(policy)]
        except ValueError:
            raise KeyError(f"policy {policy!r} not in table {self.policies}") from None

    def difference(self, policy: str, baseline: str) -> np.ndarray:
        """Per-scenario ``policy - baseline`` in the table's own units."""
        return self.column(policy) - self.column(baseline)

    def subset(self, mask: ArrayLike) -> PairedTable:
        """Rows where ``mask`` is true, for example one regime."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n,):
            raise ValueError(f"mask has shape {mask.shape}, expected ({self.n},)")
        return PairedTable(
            value=self.value,
            policies=self.policies,
            keys=tuple(k for k, m in zip(self.keys, mask, strict=True) if m),
            values=self.values[mask],
            runs=self.runs[mask],
            regimes=None if self.regimes is None else self.regimes[mask],
            dropped_keys=self.dropped_keys,
        )


def paired_table(
    columns: Mapping[str, ArrayLike],
    value: str,
    *,
    policy: str = "policy",
    key: Sequence[str] = DEFAULT_KEY,
    regime: str | None = "regime",
    policies: Sequence[str] | None = None,
    incomplete: str = "error",
) -> PairedTable:
    """Pivot tidy per-episode columns into a scenario-by-policy table.

    ``columns`` maps column names to equal-length arrays. ``key`` names the columns
    that identify one independent scenario. Runs that share a key and a policy are
    averaged. ``incomplete="error"`` raises when any requested policy lacks a scenario
    the others ran; ``incomplete="drop"`` removes such scenarios and lists them in
    ``dropped_keys``. Rows whose value is NaN are treated as missing.
    """
    if incomplete not in ("error", "drop"):
        raise ValueError("incomplete must be 'error' or 'drop'")
    missing_cols = [c for c in (policy, value, *key) if c not in columns]
    if regime is not None and regime not in key and regime not in columns:
        missing_cols.append(regime)
    if missing_cols:
        raise KeyError(f"missing columns: {missing_cols}")

    pol = np.asarray(columns[policy], dtype=object)
    val = np.asarray(columns[value], dtype=float)
    n_rows = len(pol)
    key_cols = [np.asarray(columns[c], dtype=object) for c in key]
    for c, arr in zip(key, key_cols, strict=True):
        if len(arr) != n_rows:
            raise ValueError(f"column {c!r} has {len(arr)} rows, expected {n_rows}")
    if len(val) != n_rows:
        raise ValueError(f"column {value!r} has {len(val)} rows, expected {n_rows}")
    reg_col = None if regime is None else np.asarray(columns[regime], dtype=object)

    names = tuple(policies) if policies is not None else tuple(sorted(set(pol.tolist())))
    if not names:
        raise ValueError("no policies")
    pindex = {p: i for i, p in enumerate(names)}

    sums: dict[tuple, np.ndarray] = {}
    counts: dict[tuple, np.ndarray] = {}
    regime_of: dict[tuple, object] = {}
    for r in range(n_rows):
        p = pol[r]
        if p not in pindex or not np.isfinite(val[r]):
            continue
        k = tuple(_plain(col[r]) for col in key_cols)
        if k not in sums:
            sums[k] = np.zeros(len(names))
            counts[k] = np.zeros(len(names), dtype=np.int64)
            if reg_col is not None:
                regime_of[k] = reg_col[r]
        elif reg_col is not None and regime_of[k] != reg_col[r]:
            raise ValueError(
                f"scenario {k} appears under regimes {regime_of[k]!r} and {reg_col[r]!r}"
            )
        sums[k][pindex[p]] += val[r]
        counts[k][pindex[p]] += 1

    ordered = sorted(sums, key=_sort_key)
    complete = [k for k in ordered if np.all(counts[k] > 0)]
    dropped = [k for k in ordered if not np.all(counts[k] > 0)]
    if dropped and incomplete == "error":
        example = dropped[0]
        absent = [names[i] for i in np.flatnonzero(counts[example] == 0)]
        raise ValueError(
            f"{len(dropped)} scenario(s) lack runs for some policies; "
            f"first {example} lacks {absent}. Pass incomplete='drop' to exclude them."
        )
    if not complete:
        raise ValueError("no scenario has runs for every policy")
    vals = np.array([sums[k] / counts[k] for k in complete], dtype=float)
    runs = np.array([counts[k] for k in complete], dtype=np.int64)
    regs = None if reg_col is None else np.array([regime_of[k] for k in complete], dtype=object)
    return PairedTable(
        value=value,
        policies=names,
        keys=tuple(complete),
        values=vals,
        runs=runs,
        regimes=regs,
        dropped_keys=tuple(dropped),
    )


def _plain(v: object) -> object:
    """Convert numpy scalars to Python scalars so keys compare and sort predictably."""
    return v.item() if isinstance(v, np.generic) else v


def _sort_key(k: tuple) -> tuple:
    return tuple((0, x) if isinstance(x, (int, float)) else (1, str(x)) for x in k)


def bootstrap_means(
    x: ArrayLike, n_resamples: int = DEFAULT_RESAMPLES, seed: int = 0
) -> np.ndarray:
    """Means of ``n_resamples`` bootstrap resamples of the rows of ``x``.

    ``x`` has shape ``[n]`` or ``[n, k]``. All ``k`` columns share the same resampled
    rows, which keeps paired structure across columns. Returns ``[R]`` or ``[R, k]``.
    """
    arr = np.asarray(x, dtype=float)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError("x must be one- or two-dimensional")
    n = arr.shape[0]
    if n == 0:
        raise ValueError("cannot bootstrap an empty sample")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    rng = np.random.default_rng(seed)
    cols = [np.ascontiguousarray(arr[:, j]) for j in range(arr.shape[1])]
    out = np.empty((n_resamples, len(cols)))
    block = max(1, _BLOCK_ELEMENTS // n)
    for start in range(0, n_resamples, block):
        stop = min(n_resamples, start + block)
        idx = rng.integers(0, n, size=(stop - start, n))
        # Column by column, so each column's sums are bit-identical to a lone call.
        for j, col in enumerate(cols):
            out[start:stop, j] = col[idx].mean(axis=1)
    return out[:, 0] if squeeze else out


@dataclass(frozen=True)
class Interval:
    """A point estimate with a two-sided interval, in reported units."""

    estimate: float
    lower: float
    upper: float
    n: int
    confidence: float

    def __str__(self) -> str:
        return f"{self.estimate:+.2f} [{self.lower:+.2f}, {self.upper:+.2f}] (n={self.n})"


@dataclass(frozen=True)
class PairedDifference(Interval):
    """Mean paired difference ``policy - baseline`` and its bootstrap interval."""

    policy: str = ""
    baseline: str = ""
    units: str = "pp"


def percentile_interval(boot: np.ndarray, confidence: float) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided percentile limits along the first axis (linear interpolation)."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    a = (1 - confidence) / 2
    lo, hi = np.quantile(boot, [a, 1 - a], axis=0)
    return lo, hi


def paired_difference(
    policy_values: ArrayLike,
    baseline_values: ArrayLike,
    *,
    scale: float = 100.0,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
    policy: str = "",
    baseline: str = "",
    units: str = "pp",
) -> PairedDifference:
    """Mean of ``scale * (policy - baseline)`` over scenarios with a bootstrap interval.

    With shares in [0, 1] the default ``scale=100`` gives percentage points.
    """
    a = np.asarray(policy_values, dtype=float)
    b = np.asarray(baseline_values, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("policy and baseline must be one-dimensional and paired")
    d = scale * (a - b)
    boot = bootstrap_means(d, n_resamples, seed)
    lo, hi = percentile_interval(boot, confidence)
    return PairedDifference(
        estimate=float(d.mean()),
        lower=float(lo),
        upper=float(hi),
        n=len(d),
        confidence=confidence,
        policy=policy,
        baseline=baseline,
        units=units,
    )


def compare_to_baseline(
    table: PairedTable,
    baseline: str,
    *,
    policies: Sequence[str] | None = None,
    scale: float = 100.0,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
    units: str = "pp",
) -> dict[str, PairedDifference]:
    """Paired differences of each policy against a named baseline.

    All comparisons share one set of resampled scenarios.
    """
    names = [p for p in (policies or table.policies) if p != baseline]
    if not names:
        return {}
    base = table.column(baseline)
    diffs = [scale * (table.column(p) - base) for p in names]
    boot = bootstrap_means(np.stack(diffs, axis=1), n_resamples, seed)
    lo, hi = percentile_interval(boot, confidence)
    est = [float(d.mean()) for d in diffs]
    return {
        p: PairedDifference(
            estimate=float(est[i]),
            lower=float(lo[i]),
            upper=float(hi[i]),
            n=table.n,
            confidence=confidence,
            policy=p,
            baseline=baseline,
            units=units,
        )
        for i, p in enumerate(names)
    }


def check_weights(weights: Mapping[str, float], present: Sequence[str]) -> dict[str, float]:
    """Validate predeclared regime weights against the regimes present in the data.

    Weights must be non-negative and sum to one. Every regime in the data must have a
    declared weight (zero is allowed), and every regime with positive weight must have
    data. Nothing is renormalized: a missing regime is an error, never a silent change
    to the aggregate.
    """
    w = {str(k): float(v) for k, v in weights.items()}
    if any(v < 0 or not np.isfinite(v) for v in w.values()):
        raise ValueError("regime weights must be finite and non-negative")
    total = sum(w.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"regime weights sum to {total}, expected 1")
    present_set = {str(r) for r in present}
    undeclared = sorted(present_set - set(w))
    if undeclared:
        raise ValueError(f"regimes without a declared weight: {undeclared}")
    empty = sorted(r for r, v in w.items() if v > 0 and r not in present_set)
    if empty:
        raise ValueError(f"regimes with positive weight but no scenarios: {empty}")
    return w


def regime_weighted_difference(
    table: PairedTable,
    policy: str,
    baseline: str,
    weights: Mapping[str, float],
    *,
    scale: float = 100.0,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
    units: str = "pp",
) -> PairedDifference:
    """Predeclared aggregate ``sum_r w_r * mean_r(policy - baseline)``.

    The bootstrap is stratified: scenarios are resampled within each regime, so every
    resample keeps the declared regime weights. Regimes are processed in sorted order
    with independent child seeds of ``seed``. ``n`` is the total scenario count.
    """
    if table.regimes is None:
        raise ValueError("table has no regime column")
    regs = np.array([str(r) for r in table.regimes], dtype=object)
    present = sorted(set(regs.tolist()))
    w = check_weights(weights, present)
    d = scale * table.difference(policy, baseline)
    used = [r for r in present if w[r] > 0]
    children = np.random.SeedSequence(seed).spawn(len(used))
    estimate = 0.0
    boot = np.zeros(n_resamples)
    for r, child in zip(used, children, strict=True):
        dr = d[regs == r]
        estimate += w[r] * float(dr.mean())
        child_seed = int(child.generate_state(1, dtype=np.uint64)[0])
        boot += w[r] * bootstrap_means(dr, n_resamples, child_seed)
    lo, hi = percentile_interval(boot, confidence)
    return PairedDifference(
        estimate=estimate,
        lower=float(lo),
        upper=float(hi),
        n=table.n,
        confidence=confidence,
        policy=policy,
        baseline=baseline,
        units=units,
    )


def by_regime(
    table: PairedTable,
    policy: str,
    baseline: str,
    *,
    scale: float = 100.0,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
    units: str = "pp",
) -> dict[str, PairedDifference]:
    """The paired difference within each regime, reported separately."""
    if table.regimes is None:
        raise ValueError("table has no regime column")
    regs = np.array([str(r) for r in table.regimes], dtype=object)
    out = {}
    for r in sorted(set(regs.tolist())):
        sub = table.subset(regs == r)
        out[r] = paired_difference(
            sub.column(policy),
            sub.column(baseline),
            scale=scale,
            n_resamples=n_resamples,
            seed=seed,
            confidence=confidence,
            policy=policy,
            baseline=baseline,
            units=units,
        )
    return out
