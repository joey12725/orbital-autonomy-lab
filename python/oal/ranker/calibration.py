"""Calibration checks for predicted probabilities.

Targets may be hard (0 or 1) or soft (the fraction of matched continuations in
which an event occurred). The Brier score and reliability bins accept both.
"""

from __future__ import annotations

import numpy as np


def brier_score(p, y) -> float:
    """Mean squared difference between predicted probability and outcome."""
    p = np.asarray(p, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    if p.shape != y.shape:
        raise ValueError("p and y must have the same number of entries")
    if p.size == 0:
        raise ValueError("empty input")
    return float(np.mean((p - y) ** 2))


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


def calibration_report(p, y, n_bins: int = 10) -> dict:
    """JSON-ready summary: Brier score, ECE and the reliability table."""
    b = reliability_bins(p, y, n_bins)
    return {
        "n": int(np.asarray(p).size),
        "brier": brier_score(p, y),
        "ece": expected_calibration_error(p, y, n_bins),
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
