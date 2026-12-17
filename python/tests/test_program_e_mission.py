"""Experiment E analysis on constructed rows. These are harness checks of the arithmetic and
the refusal logic of the amended periodic-state rule, not results: every share below is
invented for the test."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from oal.program import e_mission as em
from oal.stats.paired import bootstrap_means, percentile_interval

FP = {"schema": "oal.program.e.row/3", "revision": "abc", "tree_dirty": False, "binary": "b"}


def _fp(split: str) -> dict:
    return {**FP, "split": split, "scored": split == "eval"}


def _row(seed: int, arm: str, share: float, converged: bool = True, split: str = "dev"):
    status = "scored" if split == "eval" else "development"
    return {
        "seed": seed,
        "arm": arm,
        "split_share": share,
        "study_status": status,
        "evidence": "simulated",
        "fingerprint": _fp(split),
        "layout": {"warm_cycles": 24 if arm.startswith("E1") else 0, "island": [1, 2]},
        "convergence": {
            "first_converged": 8 if converged else None,
            "judged_cycles": [22, 23, 24],
            "at_incident": converged,
            "failing": [] if converged else ["charge"],
            "reason": None if converged else "outside tolerance in the last 3 cycles: charge",
            "checks": [
                {
                    "cycle": k,
                    "max_soc_change_ppm": 100 if converged else 9000,
                    "max_temp_change_mk": 10,
                    "pending_change": 0.0,
                    "unresolved_change": 0,
                    "bus_violations": 0,
                    "failed": [] if converged else ["charge"],
                }
                for k in range(1, 25)
            ],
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


def _parents(
    seeds: list[int],
    effect: dict[str, float],
    bad: set[tuple[int, str]] = frozenset(),
    split: str = "dev",
    arms: tuple[str, ...] = em.ALL_ARMS,
):
    rows = []
    rng = np.random.default_rng(1)
    for s in seeds:
        base = 0.5 + 0.1 * rng.standard_normal()
        for arm in arms:
            rows.append(_row(s, arm, base + effect.get(arm, 0.0), (s, arm) not in bad, split))
    return rows


def _run(split: str, seeds: list[int], arms: tuple[str, ...] = em.ALL_ARMS, **kw) -> dict:
    return {
        "split": split,
        "scored": split == "eval",
        "tree_dirty": False,
        "fingerprint": _fp(split),
        "seeds": seeds,
        "arms": list(arms),
        **kw,
    }


DEV = list(em.DEV_SEEDS)
EVAL = list(em.EVAL_SEEDS)


def _write(tmp_path, rows, run):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "run.json").write_text(json.dumps(run))
    s0 = min(int(r["seed"]) for r in rows)
    traj = [
        {
            "seed": s0,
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
            "seed": s0,
            "arm": a,
            "thread_cpu_s": 30.0 if a.startswith("E1") else 2.0,
            "events_per_s": 1e5,
            "solo_peak_rss_mib": 2400.0 if a == "E1-tight-0.75" else None,
        }
        for a in em.ALL_ARMS
    ]
    (tmp_path / "timing.jsonl").write_text("".join(json.dumps(t) + "\n" for t in timing))
    (tmp_path / "batches.jsonl").write_text(
        json.dumps({"peak_rss_mib": 900.0, "workers_requested": 2, "workers_admitted": 2}) + "\n"
    )


def _outcomes(rows, run, dev_rows, resamples=500):
    return {
        c.name: em.periodic(rows, run, c, em.eligibility(dev_rows, c), resamples=resamples, seed=1)
        for c in em.CONFIRMATORY
    }


def test_protocol_constants():
    assert em.RESAMPLES == 50_000
    assert em.SEED == 20261214
    assert em.ADJUSTED == pytest.approx(0.98333, abs=1e-5)
    assert len(em.ALL_ARMS) == 12
    assert (em.DEV_PARENTS, em.EVAL_PARENTS) == (8, 64)
    assert em.WARM_CYCLES == 24


def test_an_estimate_is_the_shared_paired_bootstrap():
    effect = {"E1-nominal-1.25": 0.06, "E1-nominal-0.75": -0.03, "E1-tight-1.25": 0.02}
    rows = _parents(EVAL, effect, split="eval")
    run = _run("eval", EVAL)
    got = _outcomes(rows, run, _parents(DEV, {}), resamples=2000)
    # Differences are exact per parent, so every interval collapses onto the estimate.
    e = got["storage_125_vs_100"].estimate
    assert got["storage_125_vs_100"].status == "verdict"
    assert e.estimate == pytest.approx(6.0) and e.parents == 64
    assert got["storage_100_vs_075"].estimate.estimate == pytest.approx(3.0)
    assert got["interaction"].estimate.estimate == pytest.approx(2.0 - 6.0)
    assert e.clears and e.relevant and got["interaction"].estimate.clears
    # The interval is the percentile bootstrap of the per-parent differences.
    shares = em.share_table(rows)
    noisy = em.contrast_values(shares, em.CONFIRMATORY[0], EVAL) + np.linspace(-1, 1, 64)
    est = em.interval_estimate(noisy, em.CONFIRMATORY[0], adjusted=True, resamples=2000, seed=7)
    boot = bootstrap_means(noisy, 2000, 7)
    lo, hi = percentile_interval(boot, em.ADJUSTED)
    assert est.adjusted == (pytest.approx(lo), pytest.approx(hi))
    lo, hi = percentile_interval(boot, 0.95)
    assert est.nominal == (pytest.approx(lo), pytest.approx(hi))


def test_one_failed_pair_makes_that_contrast_unavailable_and_drops_no_parent():
    rows = _parents(EVAL, {}, bad={(EVAL[5], "E1-nominal-0.75")}, split="eval")
    got = _outcomes(rows, _run("eval", EVAL), _parents(DEV, {}))
    assert got["storage_100_vs_075"].status == "unavailable"
    assert got["storage_100_vs_075"].estimate is None
    assert "no parent is dropped" in got["storage_100_vs_075"].reason
    # The contrasts that do not touch that arm keep every parent.
    assert got["storage_125_vs_100"].status == "verdict"
    assert got["storage_125_vs_100"].estimate.parents == 64
    assert got["interaction"].estimate.parents == 64


def test_the_verdict_tests_convergence_on_every_parent_not_a_count_of_seeds():
    # All 64 parents present (the old check passed on distinct seeds), but 10 primary pairs
    # failed: the old code estimated the remaining 54. Now the contrast is unavailable.
    bad = {(s, "E1-nominal-1.00") for s in EVAL[:10]}
    rows = _parents(EVAL, {"E1-nominal-1.25": 0.06}, bad=bad, split="eval")
    run = _run("eval", EVAL)
    got = _outcomes(rows, run, _parents(DEV, {}))
    assert got["storage_125_vs_100"].status == "unavailable"
    assert "10 of 128 arms did not converge" in got["storage_125_vs_100"].reason
    v = em.verdict(run, rows, got)
    assert v.confirmatory
    assert v.claims["storage_125_vs_100"].startswith("unavailable")
    # The same pairs after exactly 24 cycles, over every parent, are still reported.
    u = em.unconditional(rows, run, em.CONFIRMATORY, resamples=500, seed=1)
    assert u["storage_125_vs_100"]["parents"] == 64
    assert u["storage_125_vs_100"]["estimate"] == pytest.approx(6.0)
    assert u["storage_125_vs_100"]["adjusted"] is None, "95% descriptive only"
    assert "possibly non-stationary" in u["storage_125_vs_100"]["note"]


def test_eligibility_needs_every_arm_converged_on_all_eight_development_parents():
    rows = _parents(EVAL, {}, split="eval")
    run = _run("eval", EVAL)
    dev_bad = _parents(DEV, {}, bad={(DEV[3], "E1-tight-1.25")})
    got = _outcomes(rows, run, dev_bad)
    assert not got["interaction"].eligible
    assert got["interaction"].status == "unavailable"
    assert "not demonstrated in development" in got["interaction"].reason
    assert got["storage_125_vs_100"].eligible and got["storage_125_vs_100"].status == "verdict"
    # Seven development parents are not eight.
    short = [r for r in _parents(DEV, {}) if r["seed"] != DEV[-1]]
    assert not em.eligibility(short, em.CONFIRMATORY[0])[0]
    assert not em.eligibility(None, em.CONFIRMATORY[0])[0]


def test_a_reduced_tier_keeps_the_three_contrast_correction():
    arms = ("E1-nominal-1.00", "E1-nominal-1.25")
    rows = _parents(EVAL, {"E1-nominal-1.25": 0.06}, split="eval", arms=arms)
    run = _run("eval", EVAL, arms=arms)
    got = _outcomes(rows, run, _parents(DEV, {}))
    p = got["storage_125_vs_100"]
    assert p.status == "verdict" and p.estimate.adjusted is not None
    assert got["storage_100_vs_075"].status == "not run"
    assert got["interaction"].status == "not run"
    v = em.verdict(run, rows, got)
    assert v.claims["interaction"].startswith("not run")
    assert em.ADJUSTED == pytest.approx(1 - 0.05 / 3)


def test_missing_assigned_rows_make_a_contrast_incomplete():
    rows = _parents(EVAL, {}, split="eval")
    rows = [r for r in rows if not (r["seed"] == EVAL[-1] and r["arm"] == "E1-tight-1.00")]
    got = _outcomes(rows, _run("eval", EVAL), _parents(DEV, {}))
    assert got["interaction"].status == "incomplete"
    assert got["storage_125_vs_100"].status == "verdict"


def test_rows_of_another_build_are_refused():
    rows = _parents(EVAL, {}, split="eval")
    rows[7] = {**rows[7], "fingerprint": {**rows[7]["fingerprint"], "revision": "other"}}
    run = _run("eval", EVAL)
    assert any("mixed provenance" in p for p in em.provenance_problems(run, rows))
    v = em.verdict(run, rows, _outcomes(rows, run, _parents(DEV, {})))
    assert not v.confirmatory and "mixed provenance" in v.reason


def test_duplicate_rows_are_rejected():
    rows = _parents(DEV[:1], {})
    with pytest.raises(ValueError):
        em.share_table(rows + rows[:1])


def test_development_seeds_never_get_a_confirmatory_verdict(tmp_path):
    rows = _parents(DEV, {"E1-nominal-1.25": 0.2})
    _write(tmp_path, rows, _run("dev", DEV))
    a = em.analyse(tmp_path, resamples=500)
    assert a["verdict"]["confirmatory"] is False
    assert "refused" in a["verdict"]["reason"]
    assert a["verdict"]["claims"] == {}
    assert a["status"].startswith("development")
    assert a["periodic"]["storage_125_vs_100"]["status"] == "development"
    assert a["periodic"]["storage_125_vs_100"]["eligible"]
    assert a["unconditional"]["storage_125_vs_100"]["parents"] == 8
    assert a["convergence_criteria"]["E1-nominal-1.00"]["converged"] == 8
    assert a["evidence"] == "simulated"
    assert a["cost"]["evidence"] == "measured"
    html = (tmp_path / "report.html").read_text()
    assert "not confirmatory" in html and "<svg" in html and "non-stationary" in html
    assert "refused" in em.summary(a)


def test_an_evaluation_analysis_reads_the_development_run_of_its_own_build(tmp_path):
    dev_dir, eval_dir = tmp_path / "dev", tmp_path / "eval"
    _write(dev_dir, _parents(DEV, {}), _run("dev", DEV))
    _write(eval_dir, _parents(EVAL, {"E1-nominal-1.25": 0.06}, split="eval"), _run("eval", EVAL))
    em.lock_mask(dev_dir)  # ruling F: the mask is locked before mission evaluation
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    assert a["verdict"]["confirmatory"]
    assert a["periodic"]["storage_125_vs_100"]["status"] == "verdict"
    assert a["verdict"]["claims"]["storage_125_vs_100"].startswith("positive storage effect")
    # Without the development run nothing is eligible.
    a = em.analyse(eval_dir, resamples=500)
    assert all(p["status"] == "unavailable" for p in a["periodic"].values())
    # A development run of another build does not establish eligibility.
    other = _run("dev", DEV)
    other["fingerprint"] = {**other["fingerprint"], "binary": "other"}
    dev_rows = [{**r, "fingerprint": other["fingerprint"]} for r in _parents(DEV, {})]
    _write(dev_dir, dev_rows, other)
    (dev_dir / em.MASK_FILE).unlink()
    em.lock_mask(dev_dir)
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    assert all(not p["eligible"] for p in a["periodic"].values())
    assert "not of this build" in a["periodic"]["interaction"]["eligibility"]


def test_cost_projection_uses_measured_cpu_per_arm_of_the_selection():
    timing = [{"arm": "E1-nominal-1.00", "thread_cpu_s": 30.0, "solo_peak_rss_mib": 2400.0}] + [
        {"arm": "E1-nominal-1.25", "thread_cpu_s": 28.0}
    ]
    c = em.cost(timing, [{"peak_rss_mib": 10.0}], ["E1-nominal-1.00", "E1-nominal-1.25"])
    assert c["projection"]["cpu_s_per_parent"] == pytest.approx(58.0)
    assert c["projection"]["wall_minutes_ideal"][2] == pytest.approx(64 * 58 / 2 / 60)
    assert c["per_arm"]["E1-nominal-1.00"]["solo_peak_rss_mib_max"] == 2400.0
    assert c["per_arm"]["E1-nominal-1.25"]["solo_peak_rss_mib_max"] is None
    assert "projection" not in em.cost(timing, [], list(em.ALL_ARMS))


def test_reserve_and_thermal_time_are_separate_columns_with_derating_and_bus_safe():
    """The split diagnostics reach the E tables: time at reserve (any power latch), time
    thermally throttled and other derating stay separate columns, and bus-safe entries are
    counted apart from payload sheds."""
    rows = []
    for seed, (res, hot, der, bus) in enumerate([(100.0, 10.0, 1.0, 1), (300.0, 30.0, 3.0, 0)]):
        r = _row(500000 + seed, "E1-nominal-1.00", 0.5)
        r["mission"]["reserve_time"]["island_cut_s"] = res / 2
        r["mission"]["throttle_time"]["island_cut_s"] = hot / 2
        r["diagnostics"] = {
            "reserve_s": res,
            "thermal_throttle_s": hot,
            "derate_s": der,
            "reserve_crossings": 2,
            "bus_safe_entries": bus,
        }
        rows.append(r)
    d = em.diagnostics(rows)
    arm = "E1-nominal-1.00"
    assert d["reserve_s_island_run"][arm] == 200.0
    assert d["thermal_throttle_s_island_run"][arm] == 20.0
    assert d["derate_s_island_run"][arm] == 2.0
    assert d["bus_safe_entries_island"][arm] == 0.5
    assert d["reserve_crossings_island"][arm] == 2.0
    assert d["reserve_time_island_cut_s"][arm] == 100.0
    assert d["throttle_time_island_cut_s"][arm] == 10.0
    html = em.diagnostics_table(d)
    for title in (
        "island at reserve, run, s",
        "island thermally throttled, run, s",
        "island other derating, run, s",
        "bus-safe entries",
    ):
        assert title in html
    assert "200.0" in html and "20.0" in html


# ----- ruling F: the locked eligibility mask -----------------------------------------------


def _locked_pair(tmp_path, dev_bad=frozenset(), effect=None, eval_extra=None):
    dev_dir, eval_dir = tmp_path / "dev", tmp_path / "eval"
    _write(dev_dir, _parents(DEV, {}, bad=dev_bad), _run("dev", DEV))
    rows = _parents(EVAL, effect or {"E1-nominal-1.25": 0.06}, split="eval")
    for r in rows:
        r.update(eval_extra or {})
    _write(eval_dir, rows, _run("eval", EVAL))
    return dev_dir, eval_dir


def test_the_mask_is_locked_only_from_the_complete_eight_parent_twelve_arm_run(tmp_path):
    d = tmp_path / "dev"
    _write(d, _parents(DEV, {}, arms=em.E1_ARMS), _run("dev", DEV, arms=em.E1_ARMS))
    with pytest.raises(em.MaskError, match="all twelve arms"):
        em.lock_mask(d)
    _write(d, _parents(DEV[:7], {}), _run("dev", DEV[:7]))
    with pytest.raises(em.MaskError, match="precisely the mission_dev parents"):
        em.lock_mask(d)
    rows = _parents(DEV, {})
    rows[0]["convergence"]["judged_cycles"] = [21, 22, 23]
    _write(d, rows, _run("dev", DEV))
    with pytest.raises(em.MaskError, match="not \\[22, 23, 24\\]"):
        em.lock_mask(d)
    _write(d, _parents(DEV, {})[1:], _run("dev", DEV))
    with pytest.raises(em.MaskError, match="rows missing"):
        em.lock_mask(d)
    assert not (d / em.MASK_FILE).exists()
    rc = em.main([str(d), "--lock-mask"])
    assert rc == 2


def test_the_mask_is_per_contrast_and_the_evaluation_reads_only_the_lock(tmp_path):
    # E1-tight-1.00 fails on one development parent: only the interaction is ineligible.
    dev_dir, eval_dir = _locked_pair(tmp_path, dev_bad={(DEV[3], "E1-tight-1.00")})
    m = em.lock_mask(dev_dir)
    assert m["schema"] == em.MASK_SCHEMA
    assert m["mask"] == {
        "storage_125_vs_100": True,
        "storage_100_vs_075": True,
        "interaction": False,
    }
    assert m["confidence"]["adjusted"] == pytest.approx(1 - 0.05 / 3)
    assert m["convergence_criteria"]["E1-tight-1.00"]["converged"] == 7
    assert m["trajectories_sha256"] and m["rows_sha256"]
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    assert a["periodic"]["storage_125_vs_100"]["status"] == "verdict"
    assert a["periodic"]["interaction"]["status"] == "unavailable"
    assert "locked mask" in a["periodic"]["interaction"]["eligibility"]
    # One eligible contrast still uses the three-contrast level.
    assert a["bootstrap"]["adjusted"] == pytest.approx(1 - 0.05 / 3)
    # Without the lock nothing is eligible, even beside passing development rows.
    (dev_dir / em.MASK_FILE).rename(dev_dir / "kept.json")
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    assert all(p["status"] == "unavailable" for p in a["periodic"].values())
    assert "no locked eligibility mask" in a["periodic"]["storage_125_vs_100"]["eligibility"]
    (dev_dir / "kept.json").rename(dev_dir / em.MASK_FILE)
    # Development rows rewritten after the lock (all converged now) make the lock stale.
    _write(dev_dir, _parents(DEV, {}), _run("dev", DEV))
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    assert all(not p["eligible"] for p in a["periodic"].values())
    assert "stale" in a["periodic"]["storage_125_vs_100"]["eligibility"]
    # Relocking over the new rows never turns the failed contrast eligible again.
    m2 = em.lock_mask(dev_dir)
    assert m2["mask"]["interaction"] is False and "permanently" in m2["reasons"]["interaction"]
    assert m2["mask"]["storage_125_vs_100"] is True
    assert m2["previous"]["mask"] == m["mask"]


def test_a_relock_of_the_same_rows_returns_the_lock_unchanged(tmp_path):
    dev_dir, _ = _locked_pair(tmp_path)
    m = em.lock_mask(dev_dir, now="2026-01-01T00:00:00Z")
    assert em.lock_mask(dev_dir, now="2027-01-01T00:00:00Z") == m


def test_the_evaluation_run_refuses_to_start_without_a_current_lock_of_its_build(tmp_path):
    """``run_e.sh eval`` runs ``--check-mask`` with its oal-mission and commit before any arm."""
    from pathlib import Path

    dev_dir, _ = _locked_pair(tmp_path)
    binary = tmp_path / "oal-mission"
    binary.write_bytes(b"binary")
    assert em.main([str(dev_dir), "--check-mask"]) == 2  # no lock yet
    em.lock_mask(dev_dir)
    assert em.main([str(dev_dir), "--check-mask", "--revision", "abc"]) == 0
    assert em.main([str(dev_dir), "--check-mask", "--revision", "other"]) == 2
    assert em.main([str(dev_dir), "--check-mask", "--binary", str(binary)]) == 2
    m = json.loads((dev_dir / em.MASK_FILE).read_text())
    m["fingerprint"]["binary_sha256"] = em._sha256(binary)
    (dev_dir / em.MASK_FILE).write_text(json.dumps(m))
    assert em.main([str(dev_dir), "--check-mask", "--binary", str(binary)]) == 0
    m["fingerprint"]["tree_dirty"] = True
    (dev_dir / em.MASK_FILE).write_text(json.dumps(m))
    assert em.main([str(dev_dir), "--check-mask"]) == 2
    runner = (Path(em.__file__).parents[3] / "experiments/program/run_e.sh").read_text()
    check = runner.index("--check-mask")
    assert runner.index("check-e-arms") < check < runner.index('"$PROGRAM_MISSION_BIN" run')
    assert check < runner.index("\nprogram_freeze")


def test_a_thermal_explanation_needs_observed_throttling_in_the_tight_arms(tmp_path):
    # A clear attenuation: the storage benefit under tight cooling is 20 points smaller.
    effect = {"E1-nominal-1.25": 0.1, "E1-tight-1.25": -0.1}
    dev_dir, eval_dir = _locked_pair(tmp_path, effect=effect)
    em.lock_mask(dev_dir)
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    claim = a["verdict"]["claims"]["interaction"]
    assert claim.startswith("attenuation under tight cooling supported")
    assert "no thermal explanation" in claim and not a["thermal_explanation"]["observed"]
    dev2, eval2 = _locked_pair(
        tmp_path / "t", effect=effect, eval_extra={"diagnostics": {"thermal_throttle_s": 5.0}}
    )
    em.lock_mask(dev2)
    a = em.analyse(eval2, dev=dev2, resamples=500)
    assert "thermal explanation supported" in a["verdict"]["claims"]["interaction"]


def test_the_24_cycle_block_carries_a_transient_warning_and_needs_g5_as_service_evidence(
    tmp_path,
):
    dev_dir, eval_dir = _locked_pair(tmp_path / "program" / "e")
    em.lock_mask(dev_dir)
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    assert a["transient_warning"] == em.TRANSIENT_WARNING
    assert a["service_evidence"]["granted"] is False
    assert "no G5 record" in a["service_evidence"]["reason"]
    html = (eval_dir / "report.html").read_text()
    assert "transient-state warning" in html and "not service evidence" in html
    gates = tmp_path / "program" / "gates.json"
    freeze = {"fingerprint": "fp", "native_module_sha256": "m"}
    bound = {"complete": True, "freeze_fingerprint": "fp", "native_module_sha256": "m"}
    (tmp_path / "program" / "freeze.json").write_text(json.dumps(freeze))
    gates.write_text(json.dumps({**bound, "gates": {"G5": {"status": "failed"}}}))
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    assert "G5 (physics, isolation and custody) is failed" in a["service_evidence"]["reason"]
    # A passed G5 counts only from a complete record of this freeze and its native module.
    for other in (
        {},
        {**bound, "complete": False},
        {**bound, "freeze_fingerprint": "another freeze"},
        {**bound, "native_module_sha256": "another module"},
    ):
        gates.write_text(json.dumps({**other, "gates": {"G5": {"status": "passed"}}}))
        a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
        assert a["service_evidence"]["granted"] is False, other
        assert "not a complete record of this freeze" in a["service_evidence"]["reason"]
    gates.write_text(json.dumps({**bound, "gates": {"G5": {"status": "passed"}}}))
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    assert a["service_evidence"]["granted"] is True
    (tmp_path / "program" / "freeze.json").unlink()
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    assert "no evaluation freeze record" in a["service_evidence"]["reason"]
    assert a["cost"]["analysis_wall_s"] > 0  # the plan reads the measured serial analysis time


def test_a_prebuilt_oal_mission_of_another_build_never_locks_this_trees_mask(tmp_path):
    """run_e.sh dev given a prebuilt OAL_BIN locked a 'clean HEAD' mask that run_e.sh eval
    then refused (binary differs). The lock is taken only from a run of this tree's own
    oal-mission (run_e.sh passes it as --binary)."""
    dev_dir, _ = _locked_pair(tmp_path)
    (dev_dir / em.MASK_FILE).unlink(missing_ok=True)
    run = json.loads((dev_dir / "run.json").read_text())
    tree = tmp_path / "oal-mission"
    tree.write_bytes(b"this tree's build")
    other = tmp_path / "other-oal-mission"
    other.write_bytes(b"another build")
    run["fingerprint"]["binary_sha256"] = em._sha256(other)
    rows = [json.loads(x) for x in (dev_dir / "rows.jsonl").read_text().splitlines()]
    for r in rows:
        r["fingerprint"] = run["fingerprint"]
    _write(dev_dir, rows, run)
    with pytest.raises(em.MaskError, match="not by this tree's build"):
        em.lock_mask(dev_dir, binary=tree)
    assert em.main([str(dev_dir), "--lock-mask", "--binary", str(tree)]) == 2
    assert not (dev_dir / em.MASK_FILE).exists()
    m = em.lock_mask(dev_dir, binary=other)
    assert m["fingerprint"]["binary_sha256"] == em._sha256(other)
    from pathlib import Path

    runner = (Path(__file__).resolve().parents[2] / "experiments/program/run_e.sh").read_text()
    assert '--lock-mask --binary "$tree_mission"' in runner


def test_the_analysis_does_not_depend_on_the_order_arms_finished(tmp_path):
    """The same rows written in another order (the order workers finished, or a
    crash and a resume) give the same analysis, every simulated number to the last bit; only the
    file hash and the measured analysis time can differ, and oal-mission writes the final files
    in canonical (seed, arm) order, so on a real run the hash matches too."""
    rng = np.random.default_rng(7)
    rows = _parents(DEV, {"E1-nominal-1.25": 0.2})
    for r in rows:
        r["split_share"] = float(rng.uniform(0.3, 0.9))
        r["mission"]["reserve_time"]["island_cut_s"] = float(rng.uniform(0, 1)) / 3
        r["mission"]["throttle_time"]["fleet_incident_s"] = float(rng.uniform(0, 1)) / 7
        r["mission"]["energy_residual_max"] = float(rng.uniform(0, 1e-3))
    order = list(range(len(rows)))
    shuffled = [rows[i] for i in rng.permutation(order)]
    a = em.analyse(_dir_with(tmp_path / "sorted", em.canonical(rows)), resamples=500)
    b = em.analyse(_dir_with(tmp_path / "shuffled", shuffled), resamples=500)
    for x in (a, b):
        x.pop("rows_sha256")
        x["cost"].pop("analysis_wall_s")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _dir_with(d, rows):
    _write(d, rows, _run("dev", DEV))
    return d


def test_e_own_report_names_the_24_cycle_rows_plainly_and_leads_with_the_adviser_wording(
    tmp_path,
):
    # Every arm fails the convergence rule on one development parent: the locked mask is all
    # false, so all three periodic comparisons are ineligible before evaluation.
    bad = {(DEV[0], arm) for arm in em.ALL_ARMS}
    dev_dir, eval_dir = _locked_pair(tmp_path, dev_bad=bad)
    em.lock_mask(dev_dir)
    a = em.analyse(eval_dir, dev=dev_dir, resamples=500)
    assert em.mask_all_false(a)
    html = (eval_dir / "report.html").read_text()
    head = html[html.index("<header>") : html.index("</header>")]
    assert em.PERIODIC_NOT_DEMONSTRATED in head
    after = html[html.index("<h3>After exactly 24 cycles") : html.index("<h2>Figures</h2>")]
    rows = re.findall(r"<tr><td>([^<]*)</td>", after)
    assert "E1 after 24 scripted cycles: battery 125% minus 100%, nominal cooling" in rows
    assert "E1 after 24 scripted cycles: battery 100% minus 75%, nominal cooling" in rows
    assert any(r.startswith("E2 cold start: battery 125% minus 100%") for r in rows), rows
    for r in rows:
        assert "periodic" not in r.lower() and "primary" not in r.lower(), r
    text = em.summary(a)
    assert "E1 after 24 scripted cycles: battery 125% minus 100%, nominal cooling: " in text
