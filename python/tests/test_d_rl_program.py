"""Experiment D's runner and analysis: seeds, configuration, labels, caption and refusals.

No engine runs here; the analysis is exercised on a synthetic pilot directory whose numbers
are invented for the test and mean nothing.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pytest

from oal.program import d_rl
from oal.rl import TRAINERS
from oal.rl import pilot as P

REPO = Path(__file__).resolve().parents[2]
RUN_D = REPO / "experiments" / "program" / "run_d.sh"


# ---------------------------------------------------------------------------------------------
# Seeds and configuration
# ---------------------------------------------------------------------------------------------


def test_the_pilot_uses_the_registered_trainer_seeds_and_the_256_evaluation_parents():
    assert P.registered_trainer_seeds() == (3101, 3102, 3103)
    parents = P.evaluation_parents("pilot")
    assert parents == list(range(400_000, 400_256))
    P.check_seeds("pilot", 3101, parents)
    with pytest.raises(ValueError):
        P.check_seeds("pilot", 3999, parents)
    with pytest.raises(ValueError):
        P.check_seeds("pilot", 3101, parents[:64])
    with pytest.raises(ValueError):
        P.evaluation_parents("pilot", 64)


@pytest.mark.parametrize("mode", ["harness", "calibrate"])
def test_calibration_and_harness_never_touch_the_pilot_seeds(mode):
    integ = P.evaluation_parents(mode)
    P.check_seeds(mode, 3999, integ)
    for seed in (3101, 3102, 3103):
        with pytest.raises(ValueError, match="registered"):
            P.check_seeds(mode, seed, integ)
    with pytest.raises(ValueError, match="256 RL-evaluation"):
        P.check_seeds(mode, 3999, [400_000])
    with pytest.raises(ValueError, match="integration"):
        P.check_seeds(mode, 3999, [10_000])
    # The harness training stream stays inside the integration namespace and never reaches
    # the harness evaluation parents.
    train = {int(s) for w in range(200) for s in P.integration_stream(w, 16)}
    assert train <= set(range(1000, 2000))
    assert not train & set(integ)


def test_the_tiers_are_the_drop_orders_matched_blocks():
    assert P.TIERS == {"full": (3101, 3102, 3103), "3101-3102": (3101, 3102), "3101": (3101,)}
    assert P.METHODS == ("ddqn", "ippo", "rippo")


@pytest.mark.parametrize("algo", P.METHODS)
def test_checked_in_configuration_with_only_the_protocol_settings_fixed(algo):
    cfg = P.method_config(algo, P.BUDGET)
    default = TRAINERS[algo].config_cls()
    fixed = {"episodes_per_wave", "max_transitions", "max_episodes", "threads", "checkpoint_every"}
    for f in fields(cfg):
        if f.name not in fixed:
            assert getattr(cfg, f.name) == getattr(default, f.name), f.name
    assert cfg.episodes_per_wave == 16 and cfg.threads == 2
    assert cfg.max_transitions == 1_000_000 and cfg.max_episodes is None
    assert getattr(cfg, "gamma", 1.0) == 1.0
    assert asdict(cfg)["recurrent"] is (algo == "rippo")


def test_every_label_says_pilot():
    for mode, complete in (
        ("pilot", True),
        ("pilot", False),
        ("harness", True),
        ("calibrate", True),
    ):
        lab = P.run_labels(mode, complete)
        assert lab["study_status"] == "pilot"
    assert P.run_labels("pilot", True)["completeness"] == "complete"
    assert P.run_labels("pilot", False)["completeness"] == "incomplete"
    assert P.run_labels("harness", True)["evidence"] == "harness check"


def test_projection_takes_the_slowest_method_per_block():
    runs = [
        {"algo": "ddqn", "decisions_per_s": 500.0, "eval_probe": {"episodes": 64, "warm_s": 6.4}},
        {"algo": "ippo", "decisions_per_s": 1000.0, "eval_probe": {"episodes": 64, "warm_s": 6.4}},
    ]
    p = P.projection(runs, {"episodes": 32, "cold_s": 3.2}, 1_000_000)
    assert p["per_method"]["ddqn"]["train_s"] == pytest.approx(2000.0)
    assert p["block_s"] == pytest.approx(2000.0 + 512 * 0.1)
    assert p["matrix_three_at_a_time_s"] == pytest.approx(3 * p["block_s"] + 25.6)


# ---------------------------------------------------------------------------------------------
# The runner script
# ---------------------------------------------------------------------------------------------


def test_run_d_uses_the_common_layer_and_its_modes():
    text = RUN_D.read_text()
    assert 'source "$(dirname "${BASH_SOURCE[0]}")/common.sh"' in text
    assert 'program_init d "calibrate harness pilot"' in text
    assert "program_require_clean" in text and "PROGRAM_SPLIT=eval" in text
    assert "program/d/$PROGRAM_SPLIT/$mode" in text
    # dev and eval are the unified arguments run_all.sh passes (dev is calibrate, eval is the
    # pilot at OAL_D_SEEDS's tier); only refusals are run here, so nothing is built or trained.
    assert "dev) mode=calibrate ;;" in text and "mode=pilot" in text
    for bad, seeds in (
        (["bogus"], None),
        (["pilot", "--parents", "3"], None),
        (["eval", "--parents", "3"], None),
        (["dev", "--workers", "x"], None),
        (["eval"], "3101,3104"),
    ):
        env = {"PATH": "/usr/bin:/bin", "OAL_PYTHON": "/bin/true"}
        if seeds:
            env["OAL_D_SEEDS"] = seeds
        r = subprocess.run(
            ["bash", str(RUN_D), *bad],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        assert r.returncode == 2, (bad, r.stderr)


# ---------------------------------------------------------------------------------------------
# The analysis, on a synthetic pilot directory
# ---------------------------------------------------------------------------------------------


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_pilot(
    root: Path,
    tier="full",
    seeds=(3101, 3102, 3103),
    budget=1_000_000,
    n=256,
    incomplete=(),
    scores=None,
    mock=False,
):
    rng = np.random.default_rng(0)
    parents = list(range(400_000, 400_000 + n))
    conds = [f"c{i % 9}" for i in range(n)]
    (root / "runs").mkdir(parents=True)
    (root / "plan.json").write_text(
        json.dumps(
            {"tier": tier, "trainer_seeds": list(seeds), "budget": budget, "rstar": "edf_pull"}
        )
    )
    _write_jsonl(
        root / "rstar.jsonl",
        [
            {
                "seed": s,
                "condition": c,
                "split_share": float(rng.uniform()),
                "fallbacks": 0,
                "stale_choices": 0,
                "hard_violations": 0,
                "backend": "native",
            }
            for s, c in zip(parents, conds)
        ],
    )
    (root / "restart_check.json").write_text(json.dumps({"equivalent": True}))
    scores = scores or {"ddqn": 0.3, "ippo": 0.5, "rippo": 0.7}
    for algo in P.METHODS:
        for seed in seeds:
            d = root / "runs" / f"{algo}-{seed}"
            d.mkdir()
            done = (algo, seed) not in incomplete
            fp = {"git_commit": "abc", "oal_engine_sha256": "x"}
            (d / "config.json").write_text(json.dumps({"fingerprint": fp}))
            _write_jsonl(
                d / "metrics.jsonl",
                [
                    {
                        "wave": w,
                        "transitions": 1100 * w,
                        "train_share": scores[algo],
                        "backend": "mock" if mock else "native",
                    }
                    for w in range(1, 30)
                ],
            )
            summary = {
                "status": "complete" if done else "incomplete",
                "transitions": budget + 37 if done else budget // 2,
                "budget_transitions": budget,
                "overshoot": 37,
                "episodes": 9000,
                "waves": 900,
                "gradient_updates": 5000,
                "timing_s": {},
                "training_totals": {},
            }
            (d / "summary.json").write_text(json.dumps(summary))
            if done:
                for tag, base in (("init", 0.2), ("final", scores[algo])):
                    _write_jsonl(
                        d / f"eval_{tag}.jsonl",
                        [
                            {
                                "seed": s,
                                "condition": c,
                                "split_share": float(np.clip(base + rng.normal(0, 0.1), 0, 1)),
                                "transitions": 50,
                                "fallbacks": 0,
                                "stale_choices": 0,
                                "hard_violations": 0,
                                "applied_mismatch": 0,
                                "backend": "native",
                            }
                            for s, c in zip(parents, conds)
                        ],
                    )
    return root


def test_a_complete_pilot_carries_pilot_status_everywhere_and_the_caption_verbatim(tmp_path):
    rep = d_rl.analyze(make_pilot(tmp_path / "p"), resamples=200)
    assert rep["state"]["full_pilot"] and rep["state"]["runs_complete"] == 9
    assert rep["caption"] == d_rl.CAPTION
    assert d_rl.CAPTION == (
        "Native-engine RL pilot. Three trainer seeds per method, one million submitted "
        "decisions per run, no native-engine hyperparameter search. Intervals describe "
        "evaluation-scenario variability conditional on these trained models. Results do not "
        "establish an algorithm ranking."
    )
    for table in ("runs", "evaluation", "seeds"):
        assert rep[table] and all(r["study_status"] == "pilot" for r in rep[table]), table
    out = tmp_path / "p" / "report"
    for name in ("runs.csv", "evaluation.csv", "seeds.csv"):
        rows = (out / name).read_text().splitlines()
        col = rows[0].split(",").index("study_status")
        assert all(r.split(",")[col] == "pilot" for r in rows[1:]), name
    svg = (out / "training_curves.svg").read_text()
    assert svg.startswith("<svg") and "submitted decisions" in svg
    assert "Results do not establish an algorithm" in svg


def test_the_analysis_never_orders_the_methods(tmp_path):
    rep = d_rl.analyze(
        make_pilot(tmp_path / "p", scores={"ddqn": 0.9, "ippo": 0.1, "rippo": 0.5}),
        resamples=200,
    )
    order = [r["algo"] for r in rep["runs"]]
    assert order == [a for a in P.METHODS for _ in range(3)]
    assert [r["algo"] for r in rep["seeds"]] == list(P.METHODS)
    with pytest.raises(d_rl.AnalysisRefused):
        d_rl.order_methods(rep)
    text = rep["text"].lower()
    for word in ("best", "winner", "outperform", "superior", "rank 1", "ranked"):
        assert word not in text, word
    assert re.search(r"no ordering of the methods", text)


def test_an_incomplete_pilot_never_uses_the_registered_caption(tmp_path):
    rep = d_rl.analyze(make_pilot(tmp_path / "p", incomplete={("ippo", 3103)}), resamples=200)
    assert not rep["state"]["full_pilot"] and rep["state"]["runs_complete"] == 8
    assert rep["caption"] != d_rl.CAPTION and "incomplete pilot" in rep["caption"]
    row = next(r for r in rep["evaluation"] if r["policy"] == "ippo-3103")
    assert row["n_parents"] == 0 and "never evaluated" in row["note"]
    reduced = d_rl.analyze(make_pilot(tmp_path / "q", tier="3101", seeds=(3101,)), resamples=200)
    assert reduced["caption"] != d_rl.CAPTION


def test_the_analysis_refuses_mock_rows_broken_pairing_and_mixed_provenance(tmp_path):
    with pytest.raises(d_rl.AnalysisRefused, match="mock"):
        d_rl.analyze(make_pilot(tmp_path / "m", mock=True), resamples=200)
    root = make_pilot(tmp_path / "b")
    path = root / "runs" / "ddqn-3101" / "eval_final.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["seed"] = 999
    _write_jsonl(path, rows)
    with pytest.raises(d_rl.AnalysisRefused, match="parents differ"):
        d_rl.analyze(root, resamples=200)
    root = make_pilot(tmp_path / "c")
    cfg = root / "runs" / "ippo-3102" / "config.json"
    cfg.write_text(json.dumps({"fingerprint": {"git_commit": "other"}}))
    with pytest.raises(d_rl.AnalysisRefused, match="mixed provenance"):
        d_rl.analyze(root, resamples=200)


def test_paired_intervals_use_whole_parents_and_the_protocol_bootstrap(tmp_path):
    rep = d_rl.analyze(make_pilot(tmp_path / "p"), resamples=500)
    assert rep["bootstrap"]["seed"] == 20261214 and rep["bootstrap"]["generator"] == "PCG64"
    final = [r for r in rep["evaluation"] if r.get("checkpoint") == "final"]
    assert len(final) == 9
    for r in final:
        assert r["minus_rstar_lo95"] <= r["minus_rstar_pp"] <= r["minus_rstar_hi95"]
        assert r["minus_init_lo95"] <= r["minus_init_pp"] <= r["minus_init_hi95"]
        assert r["n_parents"] == 256


def test_the_pilot_refuses_a_dirty_tree_before_touching_anything(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "git_state", lambda: {"git_commit": "x", "git_dirty": True})
    monkeypatch.delenv("OAL_ALLOW_DIRTY", raising=False)
    with pytest.raises(RuntimeError, match="frozen commit"):
        P.pilot(tmp_path / "p", "full", 60.0, None)
    assert not (tmp_path / "p").exists()
    with pytest.raises(ValueError, match="tier"):
        P.pilot(tmp_path / "p", "3102", 60.0, None)
