"""Wilson bands, simultaneous coverage and the longest-demonstrated-gap rule."""

from statistics import NormalDist

import numpy as np
import pytest

from oal.stats import (
    DEMONSTRATED,
    NOT_DEMONSTRATED,
    UNCLASSIFIED,
    clopper_pearson_interval,
    longest_demonstrated_gap,
    simultaneous_bands,
    success_counts,
    wilson_interval,
)

GAPS = [0, 10, 30, 60, 120, 240]


def test_wilson_matches_published_values():
    lo, hi = wilson_interval(8, 10)
    assert float(lo) == pytest.approx(0.4902, abs=1e-4)
    assert float(hi) == pytest.approx(0.9433, abs=1e-4)
    z2 = NormalDist().inv_cdf(0.975) ** 2
    lo0, hi0 = wilson_interval(0, 10)
    assert float(lo0) == 0.0 and float(hi0) == pytest.approx(z2 / (10 + z2))
    lo1, hi1 = wilson_interval(10, 10)
    assert float(lo1) == pytest.approx(10 / (10 + z2)) and float(hi1) == 1.0
    lo_e, hi_e = wilson_interval(0, 0)
    assert (float(lo_e), float(hi_e)) == (0.0, 1.0)


def test_clopper_pearson_matches_published_values():
    lo, hi = clopper_pearson_interval(8, 10)
    assert float(lo) == pytest.approx(0.4439, abs=1e-4)
    assert float(hi) == pytest.approx(0.9748, abs=1e-4)
    # Closed forms at the edges: (alpha/2)^(1/n).
    lo0, hi0 = clopper_pearson_interval(0, 10)
    assert float(lo0) == 0.0 and float(hi0) == pytest.approx(1 - 0.025**0.1, abs=1e-12)
    lo1, hi1 = clopper_pearson_interval(10, 10)
    assert float(lo1) == pytest.approx(0.025**0.1, abs=1e-12) and float(hi1) == 1.0
    # A fractional count is rounded outward.
    lo_f, hi_f = clopper_pearson_interval(7.5, 10)
    assert float(lo_f) == pytest.approx(float(clopper_pearson_interval(7, 10)[0]))
    assert float(hi_f) == pytest.approx(float(clopper_pearson_interval(8, 10)[1]))


def test_bonferroni_adjustment_over_six_gaps():
    k = np.array([30, 30, 28, 25, 20, 10])
    n = np.full(6, 30)
    b = simultaneous_bands(GAPS, k, n)
    assert b.method == "bonferroni-clopper-pearson"
    assert b.per_gap_confidence == pytest.approx(1 - 0.05 / 6)
    # 30 of 30 at per-gap alpha 0.05/6: lower limit (0.05/12)^(1/30) = 0.83303.
    assert b.lower[0] == pytest.approx((0.05 / 12) ** (1 / 30), abs=1e-12)
    assert b.lower[0] == pytest.approx(0.83303, abs=1e-5)
    lo, hi = clopper_pearson_interval(k, n, 1 - 0.05 / 6)
    np.testing.assert_allclose(b.lower, lo)
    np.testing.assert_allclose(b.upper, hi)
    single = clopper_pearson_interval(k, n, 0.95)[0]
    assert np.all(b.lower <= single)


def test_untested_gaps_do_not_count_toward_the_divisor():
    b = simultaneous_bands([0, 10, 45], [5, 5, 0], [5, 5, 0])
    assert list(b.gaps) == [0, 10]
    assert b.per_gap_confidence == pytest.approx(1 - 0.05 / 2)


P_TRUE = np.array([0.98, 0.95, 0.9, 0.8, 0.6, 0.3])


def familywise_coverage(interval, reps=2000, seed=42):
    rng = np.random.default_rng(seed)
    covered = 0
    for _ in range(reps):
        k = rng.binomial(30, P_TRUE)
        lo, hi = interval(k, np.full(6, 30), 1 - 0.05 / 6)
        covered += np.all((lo <= P_TRUE) & (P_TRUE <= hi))
    return covered / reps


def test_familywise_coverage_on_known_binomials():
    # Simulated: the exact interval meets the nominal 95% familywise coverage.
    assert familywise_coverage(clopper_pearson_interval) >= 0.95


def test_wilson_undercovers_near_one_which_is_why_it_is_not_used():
    # Simulated with the same draws: Bonferroni-Wilson falls short of 95% here.
    assert familywise_coverage(wilson_interval) < 0.95


def test_success_counts_collapses_repeated_runs_of_one_scenario():
    gap = [0, 0, 0, 10, 10]
    ok = [1, 0, 1, 1, 1]
    seed = [1, 1, 2, 1, 2]
    g, k, n = success_counts(gap, ok, key=[seed])
    assert list(g) == [0, 10]
    np.testing.assert_allclose(k, [1.5, 2.0])
    np.testing.assert_allclose(n, [2, 2])
    _, k2, n2 = success_counts(gap, ok)
    np.testing.assert_allclose(k2, [2, 2])
    np.testing.assert_allclose(n2, [3, 2])


def test_longest_gap_stops_at_first_failure_and_leaves_untested_unclassified():
    lower = [0.9, 0.85, 0.82, 0.7, 0.85, 0.9]
    r = longest_demonstrated_gap(GAPS, lower, 0.8)
    assert r.longest == 30
    assert r.status[0] == r.status[10] == r.status[30] == DEMONSTRATED
    assert r.status[60] == NOT_DEMONSTRATED
    # 120 clears on its own, but a shorter tested gap failed.
    assert r.status[120] == NOT_DEMONSTRATED
    assert r.classify(10) == DEMONSTRATED
    assert r.classify(45) == UNCLASSIFIED
    assert r.classify(20) == UNCLASSIFIED
    assert r.classify(480) == UNCLASSIFIED
    assert "60" in r.reason


def test_first_point_failing_or_untested_gives_no_range():
    r = longest_demonstrated_gap(GAPS, [0.7, 0.9, 0.9, 0.9, 0.9, 0.9], 0.8)
    assert r.longest is None and r.status[0] == NOT_DEMONSTRATED
    assert "first tested gap" in r.reason
    r2 = longest_demonstrated_gap([10, 30], [0.9, 0.9], 0.8)
    assert r2.longest is None and "gap 0" in r2.reason
    r3 = longest_demonstrated_gap([], [], 0.8)
    assert r3.longest is None


def test_per_gap_targets_and_unsorted_input():
    r = longest_demonstrated_gap([30, 0, 10], [0.6, 0.95, 0.75], {0: 0.9, 10: 0.7, 30: 0.65})
    assert r.longest == 10
    r_all = longest_demonstrated_gap([0, 10], [0.8, 0.8], 0.8)
    assert r_all.longest == 10  # at the target counts as clearing
    with pytest.raises(ValueError, match="lacks"):
        longest_demonstrated_gap([0, 10], [0.9, 0.9], {0: 0.8})


def test_bands_feed_the_range_rule():
    b = simultaneous_bands(GAPS, [30, 30, 29, 27, 20, 8], np.full(6, 30))
    # Lower limits: 0.833, 0.833, 0.772, 0.674, 0.411, 0.090.
    r = longest_demonstrated_gap(b.gaps, b.lower, 0.7)
    assert r.longest == 30
    assert r.status[60] == NOT_DEMONSTRATED
    assert r.classify(120) == NOT_DEMONSTRATED
