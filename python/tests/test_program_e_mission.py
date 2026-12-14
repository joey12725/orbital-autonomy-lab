"""Experiment E analysis on constructed rows. These are harness checks of the arithmetic and
the refusal logic, not results: every share below is invented for the test."""

from __future__ import annotations

import json

import numpy as np
import pytest

from oal.program import e_mission as em
from oal.stats.paired import bootstrap_means, percentile_interval


def _row(seed: int, arm: str, share: float, converged: bool = True, status: str = "development"):
    return {
        "seed": seed,
        "arm": arm,
        "split_share": share,
        "study_status": status,
        "evidence": "simulated",
        "layout": {"warm_cycles": 24 if arm.startswith("E1") else 0, "island": [1, 2]},
        "convergence": {
            "first_converged": 8 if converged else None,
            "at_incident": converged,
            "reason": None if converged else "outside tolerance in the last 3 cycles: charge",
        },
        "score": {
            "cohort_jobs": 10,
            "value_finished": 9,
            "value_staged": 8,
            "value_on_time": round(10 * share),
            "outstanding_value": 0,
        },
        "mission": {
            "reserve_time": {"island_cut_s": 0.0, "fleet_incident_s": 0.0},
            "throttle_time": {"island_cut_s": 0.0, "fleet_incident_s": 0.0},
            "energy_residual_max": 0,
        },
        "island_at_cut": [{"soc_ppm": 500_000}],
    }


def _parents(n: int, effect: dict[str, float], bad: set[tuple[int, str]] = frozenset(), **kw):
    rows = []
    rng = np.random.default_rng(1)
    for s in range(n):
        base = 0.5 + 0.1 * rng.standard_normal()
        for arm in em.ALL_ARMS:
            rows.append(_row(s, arm, base + effect.get(arm, 0.0), (s, arm) not in bad, **kw))
    return rows


def _write(tmp_path, rows, run):
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "run.json").write_text(json.dumps(run))
    traj = [
        {
            "seed": 0,
            "arm": a,
            "evidence": "simulated",
            "ticks": [
                {"t_s": t, "island": [[900_000 - t, 300_000 + t]], "fleet_soc_min_ppm": 1}
                for t in (0, 3600, 7200)
            ],
        }
        for a in em.E1_ARMS
    ]
    (tmp_path / "trajectories.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traj))
    timing = [
        {
            "seed": 0,
            "arm": a,
            "thread_cpu_s": 30.0 if a.startswith("E1") else 2.0,
            "events_per_s": 1e5,
        }
        for a in em.ALL_ARMS
    ]
    (tmp_path / "timing.jsonl").write_text("".join(json.dumps(t) + "\n" for t in timing))
    (tmp_path / "batches.jsonl").write_text(json.dumps({"peak_rss_mib": 900.0}) + "\n")


def test_protocol_constants():
    assert em.RESAMPLES == 50_000
    assert em.SEED == 20261214
    assert em.ADJUSTED == pytest.approx(0.98333, abs=1e-5)
    assert len(em.ALL_ARMS) == 12


def test_contrasts_recover_constructed_effects_with_the_shared_bootstrap():
    effect = {
        "E1-nominal-1.25": 0.06,
        "E1-nominal-0.75": -0.03,
        "E1-tight-1.25": 0.02,
    }
    rows = _parents(12, effect)
    shares = em.share_table(rows)
    matrix = em.convergence_matrix(rows)
    got = {
        c.name: em.estimate(shares, matrix, c, require_convergence=True, resamples=2000, seed=7)
        for c in em.CONFIRMATORY
    }
    # Differences are exact per parent, so every interval collapses onto the estimate.
    assert got["storage_125_vs_100"].estimate == pytest.approx(6.0)
    assert got["storage_100_vs_075"].estimate == pytest.approx(3.0)
    assert got["interaction"].estimate == pytest.approx(2.0 - 6.0)
    assert got["storage_125_vs_100"].clears and got["storage_125_vs_100"].relevant
    assert got["interaction"].clears
    # The interval is the percentile bootstrap of the per-parent differences.
    d = em.contrast_values(shares, em.CONFIRMATORY[0], sorted(shares))
    lo, hi = percentile_interval(bootstrap_means(d, 2000, 7), em.ADJUSTED)
    assert got["storage_125_vs_100"].adjusted == (pytest.approx(lo), pytest.approx(hi))


def test_unconverged_parents_leave_only_the_contrasts_they_touch():
    rows = _parents(6, {}, bad={(2, "E1-tight-1.25"), (4, "E1-nominal-0.75")})
    shares, matrix = em.share_table(rows), em.convergence_matrix(rows)
    by = {
        c.name: em.estimate(shares, matrix, c, require_convergence=True, resamples=500, seed=1)
        for c in em.CONFIRMATORY
    }
    assert by["storage_125_vs_100"].parents == 6
    assert by["storage_100_vs_075"].excluded == [4]
    assert by["interaction"].excluded == [2]
    loose = em.estimate(
        shares, matrix, em.CONFIRMATORY[2], require_convergence=False, resamples=500, seed=1
    )
    assert loose.parents == 6 and loose.excluded == []


def test_duplicate_rows_are_rejected():
    rows = _parents(1, {})
    with pytest.raises(ValueError):
        em.share_table(rows + rows[:1])


def test_development_seeds_never_get_a_confirmatory_verdict(tmp_path):
    rows = _parents(8, {"E1-nominal-1.25": 0.2})
    _write(tmp_path, rows, {"split": "dev", "scored": False, "tree_dirty": False})
    a = em.analyse(tmp_path, resamples=500)
    assert a["verdict"]["confirmatory"] is False
    assert "refused" in a["verdict"]["reason"]
    assert a["verdict"]["claims"] == {}
    assert a["status"].startswith("development")
    assert a["evidence"] == "simulated"
    assert a["cost"]["evidence"] == "measured"
    html = (tmp_path / "report.html").read_text()
    assert "not confirmatory" in html and "<svg" in html
    assert "refused" in em.summary(a)


def test_a_complete_scored_run_gets_a_verdict_and_a_partial_one_does_not(tmp_path):
    rows = _parents(64, {"E1-nominal-1.25": 0.06}, status="scored")
    run = {"split": "eval", "scored": True, "tree_dirty": False}
    v = em.verdict(run, rows, {})
    assert v.confirmatory
    assert all("unavailable" in x for x in v.claims.values())
    assert not em.verdict({**run, "tree_dirty": True}, rows, {}).confirmatory
    assert not em.verdict(run, rows[:-12], {}).confirmatory
    assert not em.verdict({**run, "scored": False}, rows, {}).confirmatory
    dev_rows = [{**r, "study_status": "development"} for r in rows]
    assert not em.verdict(run, dev_rows, {}).confirmatory


def test_cost_projection_uses_measured_cpu_per_arm():
    timing = [{"arm": "E1-nominal-1.00", "thread_cpu_s": 30.0, "events_per_s": 1.0}] * 6 + [
        {"arm": "E2-nominal-1.00", "thread_cpu_s": 2.0, "events_per_s": 1.0}
    ] * 6
    c = em.cost(timing, [{"peak_rss_mib": 10.0}])
    assert c["projection"]["cpu_s_per_parent"] == pytest.approx(192.0)
    assert c["projection"]["wall_minutes_ideal"][20] == pytest.approx(64 * 192 / 20 / 60)
