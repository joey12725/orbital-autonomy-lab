"""Calibration checks for predicted probabilities.

Targets may be hard (0 or 1) or fractions: the share of K matched continuations
in which a binary event occurred. Reliability bins and ECE are the same either
way (every decision contributes K equally weighted outcomes). The Brier score is
not: the mean squared error against the fraction understates the Brier score
over the K actual outcomes by the within-decision outcome variance,

    mean_k (p - y_k)^2 = (p - ybar)^2 + ybar (1 - ybar),

and so depends on K. `calibration_report(..., targets="fraction")` reports the
standard Brier score over the outcomes as `brier` and the soft-target error
separately as `brier_vs_soft_target`.
"""

from __future__ import annotations

import numpy as np


def brier_score(p, y) -> float:
    """Mean squared difference between predicted probability and target.

    This is the Brier score only when `y` holds hard outcomes. For fractions of
    binary outcomes use `brier_score_from_fractions`.
    """
    p = np.asarray(p, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    if p.shape != y.shape:
        raise ValueError("p and y must have the same number of entries")
    if p.size == 0:
        raise ValueError("empty input")
    return float(np.mean((p - y) ** 2))


def brier_score_from_fractions(p, frac) -> float:
    """Brier score over the individual binary outcomes behind each fraction.

    `frac` is the share of a decision's continuations in which the event
    occurred. Every decision is weighted equally, as when each has the same
    number of continuations. Exact for binary outcomes, whatever K is.
    """
    p = np.asarray(p, np.float64).ravel()
    y = _fractions(frac)
    if p.shape != y.shape:
        raise ValueError("p and y must have the same number of entries")
    if p.size == 0:
        raise ValueError("empty input")
    return float(np.mean((p - y) ** 2 + y * (1.0 - y)))


def _fractions(y) -> np.ndarray:
    y = np.asarray(y, np.float64).ravel()
    if not np.all((y >= 0.0) & (y <= 1.0)):
        raise ValueError("fractions must lie in [0, 1]")
    return y


def reliability_bins(p, y, n_bins: int = 10) -> dict[str, np.ndarray]:
    """Group predictions into equal-width confidence bins on [0, 1].

    Returns bin edges, the count per bin, the mean prediction and the mean
    outcome per bin (NaN for empty bins).
    """
    p = np.asarray(p, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    sum_p = np.bincount(idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.where(count > 0, sum_p / count, np.nan)
        mean_y = np.where(count > 0, sum_y / count, np.nan)
    return {"edges": edges, "count": count, "mean_predicted": mean_p, "mean_observed": mean_y}


def expected_calibration_error(p, y, n_bins: int = 10) -> float:
    """Count-weighted mean absolute gap between mean prediction and mean outcome per bin."""
    b = reliability_bins(p, y, n_bins)
    total = b["count"].sum()
    if total == 0:
        raise ValueError("empty input")
    gap = np.abs(b["mean_predicted"] - b["mean_observed"])
    return float(np.nansum(gap * b["count"]) / total)


def calibration_report(
    p, y, n_bins: int = 10, targets: str = "hard", continuations: int | None = None
) -> dict:
    """JSON-ready summary: Brier score, ECE and the reliability table.

    `targets="hard"` requires outcomes in {0, 1}. `targets="fraction"` takes the
    share of `continuations` matched continuations with the event; `brier` is
    then the standard Brier score over those outcomes, and the error against the
    fraction itself is reported as `brier_vs_soft_target` with the mean outcome
    variance between them.
    """
    if targets == "hard":
        yy = np.asarray(y, np.float64).ravel()
        if not np.all((yy == 0.0) | (yy == 1.0)):
            raise ValueError("hard targets must be 0 or 1; pass targets='fraction'")
        extra = {"brier": brier_score(p, yy)}
    elif targets == "fraction":
        yy = _fractions(y)
        extra = {
            "brier": brier_score_from_fractions(p, yy),
            "brier_vs_soft_target": brier_score(p, yy),
            "outcome_variance": float(np.mean(yy * (1.0 - yy))) if yy.size else float("nan"),
            "continuations": continuations,
        }
    else:
        raise ValueError(f"unknown targets {targets!r}")
    b = reliability_bins(p, yy, n_bins)
    return {
        "n": int(np.asarray(p).size),
        "targets": targets,
        **extra,
        "ece": expected_calibration_error(p, yy, n_bins),
        "bins": [
            {
                "low": float(b["edges"][i]),
                "high": float(b["edges"][i + 1]),
                "count": int(b["count"][i]),
                "mean_predicted": None if b["count"][i] == 0 else float(b["mean_predicted"][i]),
                "mean_observed": None if b["count"][i] == 0 else float(b["mean_observed"][i]),
            }
            for i in range(n_bins)
        ],
    }
