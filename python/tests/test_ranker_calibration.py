"""Calibration utilities on synthetic data."""

import numpy as np
import pytest

from oal.ranker import (
    brier_score,
    brier_score_from_fractions,
    calibration_report,
    expected_calibration_error,
    reliability_bins,
)


def test_brier_known_values():
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert brier_score([0.2], [0.5]) == pytest.approx(0.09)  # soft target
    with pytest.raises(ValueError):
        brier_score([0.1, 0.2], [1])


def test_reliability_bins_counts_and_edges():
    p = np.array([0.0, 0.05, 0.1, 0.55, 0.99, 1.0])
    y = np.array([0, 0, 1, 1, 1, 1])
    b = reliability_bins(p, y, n_bins=10)
    assert b["count"].sum() == 6
    assert b["count"][0] == 2 and b["count"][1] == 1 and b["count"][5] == 1
    assert b["count"][9] == 2, "p = 1.0 falls in the last bin"
    assert b["mean_observed"][0] == 0.0 and b["mean_observed"][9] == 1.0
    assert np.isnan(b["mean_predicted"][3])


def test_calibrated_beats_miscalibrated():
    rng = np.random.default_rng(0)
    p = rng.random(50_000)
    y = (rng.random(p.size) < p).astype(float)
    good = expected_calibration_error(p, y)
    bad = expected_calibration_error(p**3, y)
    assert good < 0.01
    assert bad > 0.1
    assert brier_score(p, y) < brier_score(p**3, y)
    # A constant forecast at the base rate is calibrated but less sharp.
    base = np.full_like(p, y.mean())
    assert expected_calibration_error(base, y) < 0.01
    assert brier_score(p, y) < brier_score(base, y)


def test_report_is_json_ready():
    import json

    rep = calibration_report([0.1, 0.9, 0.8], [0, 1, 1], n_bins=5)
    json.dumps(rep)
    assert rep["n"] == 3 and len(rep["bins"]) == 5


def test_fraction_targets_report_the_brier_score_over_outcomes():
    """p = 0.5 against continuations [1, 0, 1, 0]: the Brier score over the four
    outcomes is 0.25, not the 0.0 error against their mean."""
    assert brier_score_from_fractions([0.5], [0.5]) == pytest.approx(0.25)
    assert brier_score([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == pytest.approx(0.25)
    rng = np.random.default_rng(3)
    k = 4
    outcomes = (rng.random((500, k)) < rng.random((500, 1))).astype(float)
    p = rng.random(500)
    expanded = brier_score(np.repeat(p, k), outcomes.ravel())
    frac = outcomes.mean(1)
    assert brier_score_from_fractions(p, frac) == pytest.approx(expanded)
    rep = calibration_report(p, frac, targets="fraction", continuations=k)
    assert rep["brier"] == pytest.approx(expanded)
    assert rep["brier_vs_soft_target"] == pytest.approx(brier_score(p, frac))
    assert rep["brier"] == pytest.approx(rep["brier_vs_soft_target"] + rep["outcome_variance"])
    assert rep["continuations"] == k
    assert rep["ece"] == pytest.approx(
        expected_calibration_error(np.repeat(p, k), outcomes.ravel())
    )
    with pytest.raises(ValueError):
        calibration_report(p, frac)  # soft values passed as hard outcomes
