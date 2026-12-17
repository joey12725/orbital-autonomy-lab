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

from oal.program import d_rl, report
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
        (["eval"], "3102"),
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


BUILD = {k: f"{k}-1" for k in P.BUILD_KEYS}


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
            {
                "tier": tier,
                "trainer_seeds": list(seeds),
                "budget": budget,
                "rstar": "edf_pull",
                "git_dirty": False,
                **BUILD,
            }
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
                "rule": "edf_pull",
                **BUILD,
            }
            for s, c in zip(parents, conds)
        ],
    )
    (root / "restart_check.json").write_text(
        json.dumps({"equivalent": True, "rstar": "edf_pull", "build": BUILD})
    )
    scores = scores or {"ddqn": 0.3, "ippo": 0.5, "rippo": 0.7}
    for algo in P.METHODS:
        for seed in seeds:
            d = root / "runs" / f"{algo}-{seed}"
            d.mkdir()
            done = (algo, seed) not in incomplete
            fp = {**BUILD, "mode": "pilot", "budget": budget, "uncontrolled_rule": "edf_pull"}
            (d / "config.json").write_text(json.dumps({"fingerprint": fp, "git_dirty": False}))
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
                "mode": "pilot",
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


def test_the_full_design_is_read_from_the_seed_registry_and_the_pilot_tiers(tmp_path, monkeypatch):
    """d_rl holds no copy of the trainer seeds: the full design is the pilot's full tier, which
    must name every trainer seed of the registry. A registry or a tier naming other seeds makes
    the same complete pilot no longer the registered design."""
    root = make_pilot(tmp_path / "p")
    data = d_rl.load(root)
    assert d_rl.completeness(data)["full_pilot"]
    monkeypatch.setattr(P, "registered_trainer_seeds", lambda reg=None: (4101, 4102, 4103))
    assert not d_rl.completeness(data)["full_pilot"]
    assert d_rl.registered_full_tier() is None
    monkeypatch.setattr(P, "TIERS", {**P.TIERS, "full": (4101, 4102, 4103)})
    assert d_rl.registered_full_tier() == (4101, 4102, 4103)
    assert not d_rl.completeness(data)["full_pilot"]  # the plan trained other seeds
    monkeypatch.undo()
    monkeypatch.setattr(P, "TIERS", {**P.TIERS, "full": (3101, 3102)})
    assert d_rl.registered_full_tier() is None
    assert not d_rl.completeness(data)["full_pilot"]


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


def test_a_trainer_killed_mid_line_leaves_an_analysable_pilot_and_a_bad_line_is_refused(
    tmp_path,
):
    """A trainer killed while it wrote a metrics row, and never resumed, leaves that row cut
    short: the analysis and the report read the run without it, exactly as if the kill had
    come just before the row. A line that does not parse anywhere else is refused."""
    whole = make_pilot(tmp_path / "w", incomplete={("ippo", 3103)})
    root = make_pilot(tmp_path / "eval" / "pilot", incomplete={("ippo", 3103)})
    path = root / "runs" / "ippo-3103" / "metrics.jsonl"
    with path.open("a") as fh:
        fh.write('{"wave": 99, "algo": "ip')
    a = d_rl.analyze(whole, resamples=200)
    b = d_rl.analyze(root, resamples=200)
    assert json.dumps(a, sort_keys=True, default=str).replace(str(whole), "") == json.dumps(
        b, sort_keys=True, default=str
    ).replace(str(root), "")
    assert report.DStudy().status(root.parent).state == "incomplete"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text('{"wave": 1, "al\n' + "".join(lines[1:]))
    with pytest.raises(d_rl.AnalysisRefused, match="line 1 "):
        d_rl.analyze(root, resamples=200)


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


# ---------------------------------------------------------------------------------------------
# The registered caption needs an equivalent restart check, a clean tree and pilot-mode runs
# at the registered budget (review rl-1, rl-4; D row: restart mismatch and shortened training
# are harness checks)
# ---------------------------------------------------------------------------------------------


def _edit_json(path: Path, **changes):
    d = json.loads(path.read_text())
    d.update(changes)
    path.write_text(json.dumps(d))


def _restart_missing(root):
    (root / "restart_check.json").unlink()


def _restart_failed(root):
    _edit_json(root / "restart_check.json", equivalent=False)


def _plan_dirty(root):
    _edit_json(root / "plan.json", git_dirty=True)


def _plan_dirty_unknown(root):
    d = json.loads((root / "plan.json").read_text())
    del d["git_dirty"]
    (root / "plan.json").write_text(json.dumps(d))


def _run_dirty(root):
    _edit_json(root / "runs" / "rippo-3102" / "config.json", git_dirty=True)


def _harness_mode_run(root):
    _edit_json(root / "runs" / "ippo-3101" / "summary.json", mode="harness")


def _shortened_run(root):
    path = root / "runs" / "ddqn-3103" / "config.json"
    d = json.loads(path.read_text())
    d["fingerprint"]["budget"] = 1000
    path.write_text(json.dumps(d))


@pytest.mark.parametrize(
    ("breakage", "reason"),
    [
        (_restart_missing, "checkpoint restart check missing"),
        (_restart_failed, "checkpoint restart check failed"),
        (_plan_dirty, "clean work tree"),
        (_plan_dirty_unknown, "clean work tree"),
        (_run_dirty, "clean work tree"),
        (_harness_mode_run, "not in pilot mode"),
        (_shortened_run, "shortened training"),
    ],
)
def test_a_complete_matrix_is_a_harness_check_unless_restart_tree_and_modes_hold(
    tmp_path, breakage, reason
):
    root = make_pilot(tmp_path / "p")
    breakage(root)
    rep = d_rl.analyze(root, resamples=200)
    assert not rep["state"]["full_pilot"]
    assert any(reason in r for r in rep["state"]["harness_check"])
    assert rep["caption"] != d_rl.CAPTION
    assert "harness check" in rep["caption"] and reason in rep["caption"]
    assert rep["evidence"].startswith("harness check") and reason in rep["evidence"]
    for table in ("runs", "evaluation", "seeds"):
        assert all(r["evidence"] == rep["evidence"] for r in rep[table]), table
    assert "native-engine RL pilot)" not in rep["text"]
    assert d_rl.CAPTION not in (root / "report" / "training_curves.svg").read_text()


def test_the_complete_matrix_with_every_condition_met_is_pilot_evidence(tmp_path):
    rep = d_rl.analyze(make_pilot(tmp_path / "p"), resamples=200)
    assert rep["state"]["harness_check"] == []
    assert rep["evidence"] == "simulated (native-engine RL pilot)"


def test_the_report_shim_calls_a_harness_check_a_harness_check(tmp_path):
    from oal.program import report

    run_dir = tmp_path / "eval"
    root = make_pilot(run_dir / "pilot")
    _restart_failed(root)
    d_rl.analyze(root, resamples=200)
    st = report.DStudy().status(run_dir)
    assert st.state == "incomplete" and "harness check" in st.reason
    assert st.qualifiers == ("harness check",)
    # Ruling H: no section 5 table, figure or caption for anything but a complete, valid pilot.
    assert report.DStudy().tables(run_dir) + report.DStudy().figures(run_dir) == []


def test_the_report_shows_the_section_5_table_and_caption_only_for_a_complete_pilot(tmp_path):
    """Ruling H: the program report carries D's section 5 table and its caption for a complete,
    valid nine-run pilot, and nothing of it for a complete matched prefix (an incomplete pilot)
    or an incomplete run."""
    from oal.program import report

    full = tmp_path / "full" / "eval"
    d_rl.analyze(make_pilot(full / "pilot"), resamples=200)
    assert report.DStudy().status(full).state == "complete"
    tables = report.DStudy().tables(full)
    assert tables and tables[0].evidence == "pilot" and d_rl.CAPTION in tables[0].caption
    assert report.DStudy().figures(full)
    for name, kw in (
        ("prefix", {"tier": "3101", "seeds": (3101,)}),
        ("short", {"incomplete": {("ippo", 3103)}}),
    ):
        run_dir = tmp_path / name / "eval"
        d_rl.analyze(make_pilot(run_dir / "pilot", **kw), resamples=200)
        assert report.DStudy().status(run_dir).state == "incomplete", name
        assert report.DStudy().tables(run_dir) == [] and report.DStudy().figures(run_dir) == []


# ---------------------------------------------------------------------------------------------
# Provenance: plan, R* rows, restart check and runs from one build (review rl-2; amendment 1)
# ---------------------------------------------------------------------------------------------


def _rstar_rows(root):
    return [json.loads(x) for x in (root / "rstar.jsonl").read_text().splitlines()]


def _rstar_other_build(root):
    rows = _rstar_rows(root)
    rows[7]["oal_bin_sha256"] = "old-binary"
    _write_jsonl(root / "rstar.jsonl", rows)


def _rstar_unbound(root):
    rows = [{k: v for k, v in r.items() if k not in P.BUILD_KEYS} for r in _rstar_rows(root)]
    _write_jsonl(root / "rstar.jsonl", rows)


def _restart_other_build(root):
    _edit_json(root / "restart_check.json", build={**BUILD, "git_commit": "old"})


def _restart_unbound(root):
    _edit_json(root / "restart_check.json", build=None)


def _plan_other_build(root):
    _edit_json(root / "plan.json", oal_engine_sha256="new-module")


def _run_other_build(root):
    path = root / "runs" / "ippo-3102" / "config.json"
    d = json.loads(path.read_text())
    d["fingerprint"]["families_sha256"] = "old-families"
    path.write_text(json.dumps(d))


@pytest.mark.parametrize(
    "breakage",
    [
        _rstar_other_build,
        _rstar_unbound,
        _restart_other_build,
        _restart_unbound,
        _plan_other_build,
        _run_other_build,
    ],
)
def test_the_analysis_refuses_mixed_provenance_across_plan_rstar_restart_and_runs(
    tmp_path, breakage
):
    root = make_pilot(tmp_path / "p")
    breakage(root)
    with pytest.raises(d_rl.AnalysisRefused, match="mixed provenance"):
        d_rl.analyze(root, resamples=200)
    assert d_rl.BUILD_KEYS == P.BUILD_KEYS


# ---------------------------------------------------------------------------------------------
# pilot(): build-bound reuse of R* and the restart check; a failed restart check blocks
# (review rl-1, rl-2). Nothing is simulated: the engine-facing calls are stubs.
# ---------------------------------------------------------------------------------------------


class _Source:
    binary = "bin-1"

    def __init__(self, *_a, **_k):
        self.binary_sha256 = _Source.binary
        self.families_sha256 = "families"

    def close(self):
        pass


@pytest.fixture
def stubbed_pilot(monkeypatch):
    import oal.rl.mixture as M

    calls = []
    monkeypatch.setattr(M, "ManifestSource", _Source)
    monkeypatch.setattr(_Source, "binary", "bin-1")
    monkeypatch.setattr(P, "git_state", lambda: {"git_commit": "c1", "git_dirty": False})
    monkeypatch.setattr(
        P,
        "module_fingerprint",
        lambda: {"oal_engine": "x", "oal_engine_sha256": "m", "schema_digest": "s"},
    )

    def fake_restart(root, oal_bin, *a, **k):
        calls.append("restart_check")
        res = {
            "equivalent": fake_restart.equivalent,
            "rstar": P.rstar_spec(),
            "build": P.build_fingerprint(_Source()),
        }
        root.mkdir(parents=True, exist_ok=True)
        P.write_json(root / "restart_check.json", res)
        return res

    fake_restart.equivalent = True

    def fake_rule(rule, parents, src, *a, **k):
        calls.append("evaluate_rule")
        return [{"seed": s, "split_share": 0.5, "condition": "x"} for s in parents]

    monkeypatch.setattr(P, "restart_check", fake_restart)
    monkeypatch.setattr(P, "evaluate_rule", fake_rule)
    monkeypatch.setattr(P, "run_block", lambda *a, **k: calls.append("run_block") or [])
    return calls, fake_restart


def test_the_pilot_reuses_rstar_and_the_restart_check_only_from_the_same_build(
    tmp_path, stubbed_pilot
):
    calls, _ = stubbed_pilot
    root = tmp_path / "p"
    P.pilot(root, "3101", 60.0, None)
    assert calls == ["restart_check", "evaluate_rule", "run_block"]
    build = P.build_fingerprint(_Source())
    rows = P.read_jsonl(root / "rstar.jsonl")
    assert len(rows) == 256 and all(P.bound_to(r, build) for r in rows)
    assert P.bound_to(json.loads((root / "plan.json").read_text()), build)
    calls.clear()
    P.pilot(root, "3101", 60.0, None)
    assert calls == ["run_block"]  # the same build: both reused
    # Another `oal` binary: both are recomputed and bound to the new build.
    _Source.binary = "bin-2"
    calls.clear()
    P.pilot(root, "3101", 60.0, None)
    assert calls == ["restart_check", "evaluate_rule", "run_block"]
    assert all(r["oal_bin_sha256"] == "bin-2" for r in P.read_jsonl(root / "rstar.jsonl"))
    rc = json.loads((root / "restart_check" / "restart_check.json").read_text())
    assert P.bound_to(rc["build"], P.build_fingerprint(_Source()))


def test_the_pilot_recomputes_rows_and_checks_that_carry_no_build(tmp_path, stubbed_pilot):
    calls, _ = stubbed_pilot
    root = tmp_path / "p"
    (root / "restart_check").mkdir(parents=True)
    rule = P.rstar_spec()
    P.write_jsonl(
        root / "rstar.jsonl",
        [{"seed": s, "split_share": 0.5, "rule": rule} for s in P.evaluation_parents("pilot")],
    )
    P.write_json(root / "restart_check" / "restart_check.json", {"equivalent": True})
    P.pilot(root, "3101", 60.0, None)
    assert calls == ["restart_check", "evaluate_rule", "run_block"]


def test_a_failed_restart_check_blocks_the_pilot_before_the_evaluation_parents(
    tmp_path, stubbed_pilot
):
    calls, fake_restart = stubbed_pilot
    fake_restart.equivalent = False
    root = tmp_path / "p"
    with pytest.raises(P.PilotBlocked, match="restart"):
        P.pilot(root, "full", 60.0, None)
    assert calls == ["restart_check"]
    assert not (root / "rstar.jsonl").exists()
    # A stored failed check from this build blocks again without being rerun.
    calls.clear()
    assert P.main(["pilot", "--out", str(root), "--tier", "3101"]) == 3
    assert calls == []


# ---------------------------------------------------------------------------------------------
# A pilot-mode run trains to the registered budget only (review rl-4; drop order 3)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [1000, 20_000, 999_999, 1_000_001])
def test_a_pilot_mode_run_refuses_any_budget_but_the_registered_one(tmp_path, budget, monkeypatch):
    import oal.rl.mixture as M

    def never(*_a, **_k):  # past the guards nothing may generate, train or evaluate
        raise AssertionError("a shortened pilot-mode run passed the guards")

    monkeypatch.setattr(M, "ManifestSource", never)
    parents = P.evaluation_parents("pilot")
    with pytest.raises(ValueError, match="registered 1,000,000"):
        P.train_run("ddqn", 3101, "pilot", tmp_path / "short", budget, parents)
    assert not (tmp_path / "short").exists()
    argv = ["train", "--algo", "ippo", "--trainer-seed", "3101", "--mode", "pilot"]
    with pytest.raises(ValueError, match="registered 1,000,000"):
        P.main([*argv, "--decisions", str(budget), "--out", str(tmp_path / "cli")])
    assert not (tmp_path / "cli").exists()
    P.check_budget("pilot", P.BUDGET)
    P.check_budget("harness", budget)
    P.check_budget("calibrate", budget)


# ---------------------------------------------------------------------------------------------
# The uncapped pilot (rulings G and H; entry 95): no implicit deadline reaches a trainer
# ---------------------------------------------------------------------------------------------


class _Proc:
    def wait(self):
        return 0


_REAL_RUN_BLOCK = P.run_block  # before any fixture replaces it


def test_the_uncapped_pilot_reaches_the_trainers_with_no_deadline(
    tmp_path, stubbed_pilot, monkeypatch
):
    """Ruling G retired D's one-hour default: `pilot` without --cap-min passes no deadline to
    its blocks, and a block's trainer command carries no --deadline, so `train` runs with
    deadline None and stops only at the registered budget."""
    assert P.build_parser().parse_args(["pilot", "--out", "x"]).cap_min is None
    real_run_block = _REAL_RUN_BLOCK
    seen = []
    monkeypatch.setattr(P, "run_block", lambda *a, **k: seen.append(a) or [])
    assert P.main(["pilot", "--out", str(tmp_path / "p"), "--tier", "full"]) == 0
    assert [a[0] for a in seen] == [3101, 3102, 3103]
    assert all(a[5] is None for a in seen)  # run_block(seed, mode, root, budget, n, deadline)
    plan = json.loads((tmp_path / "p" / "plan.json").read_text())
    assert plan["cap_min"] is None and plan["deadline"] is None and plan["uncapped"] is True
    # A block's three trainer commands, as the real run_block builds them: none has a deadline.
    cmds = []
    monkeypatch.setattr(P.subprocess, "Popen", lambda cmd, **k: cmds.append(cmd) or _Proc())
    real_run_block(3101, "pilot", tmp_path / "blk", P.BUDGET, None, None, None, tmp_path / "c")
    assert len(cmds) == 3 and all("--deadline" not in c for c in cmds), cmds
    assert all(c[c.index("--decisions") + 1] == str(P.BUDGET) for c in cmds)
    args = P.build_parser().parse_args(cmds[0][3:])  # after `python -m oal.rl.pilot`
    assert args.cmd == "train" and args.deadline is None


def test_a_contingency_cap_must_be_positive_and_no_block_starts_past_it(
    tmp_path, stubbed_pilot, monkeypatch
):
    """Ruling G: in a bounded contingency D trains only with a positive remainder of its
    window; a cap that has run out before a block starts leaves that block unstarted."""
    calls, _ = stubbed_pilot
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            P.pilot(tmp_path / f"bad{bad}", "full", bad, None)
        assert not (tmp_path / f"bad{bad}").exists()
    res = P.pilot(tmp_path / "late", "full", 1e-9, None)  # the cap has passed at once
    assert "run_block" not in calls
    assert {r["status"] for r in res["runs"]} == {"not started"}
    assert len(res["runs"]) == 9
    assert json.loads((tmp_path / "late" / "plan.json").read_text())["uncapped"] is False


def test_run_d_passes_no_cap_to_the_pilot_unless_given_one(tmp_path):
    """The uncapped invocation end to end through the real run_d.sh: `run_d.sh eval` (what
    run_all.sh runs for the registered plan, under its launcher and program lock) calls the
    pilot with the plan's tier and no --cap-min. Nothing is built or trained: cargo and
    maturin are stand-ins, and the interpreter records the pilot's arguments instead of
    running it."""
    import fcntl
    import os
    import sys

    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "cargo").write_text(
        '#!/bin/sh\nmkdir -p "$CARGO_TARGET_DIR/release"\n'
        'for b in oal oal-mission oal-judgment; do echo x > "$CARGO_TARGET_DIR/release/$b"; done\n'
    )
    (fake / "maturin").write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys, zipfile\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "with zipfile.ZipFile(out / 'oal_py-0-cp311-abi3-linux_x86_64.whl', 'w') as z:\n"
        "    z.writestr('oal_engine/__init__.py', 'x = 1\\n')\n"
    )
    log = tmp_path / "pilot-args"
    py = fake / "python"
    py.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        f'  *" -m oal.rl.pilot "*) echo "$@" >> "{log}"; exit 0 ;;\n'
        '  *" -m oal.program.freeze "* | *" -m oal.program.d_rl "*) exit 0 ;;\n'
        "esac\n"
        f'exec "{sys.executable}" "$@"\n'
    )
    for f in fake.iterdir():
        f.chmod(0o755)
    env = {
        **{
            k: v
            for k, v in os.environ.items()
            if k not in ("OAL_BIN", "PYTHONPATH", "OAL_LAUNCH_ID", "OAL_PROGRAM_LOCK_FD")
        },
        "HOME": str(tmp_path),
        "PATH": f"{fake}:{os.environ['PATH']}",
        "CARGO_TARGET_DIR": str(tmp_path / "target"),
        "OAL_PYTHON": str(py),
        "OAL_RUNS": str(tmp_path / "runs"),
        "OAL_ALLOW_DIRTY": "1",
        "OAL_D_SEEDS": "3101,3102,3103",
    }
    # As run_all.sh runs it: through the launcher, under the program lock run_all.sh holds,
    # counted under the program's freeze record (one per case: a done launch is final for it).
    lock = tmp_path / "runs" / "program" / "program.lock"
    lock.parent.mkdir(parents=True)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    launcher = [sys.executable, "-m", "oal.program.launch", "--steps",
                str(lock.parent / "steps.jsonl"), "--name", "d", "--threads", "20", "--tier",
                "full", "--freeze", str(lock.parent / "freeze.json"), "--"]  # fmt: skip
    for extra, want in (([], None), (["--cap-min", "12.5"], "12.5")):
        log.unlink(missing_ok=True)
        (lock.parent / "freeze.json").write_text(json.dumps({"fingerprint": f"fp-{want}"}))
        r = subprocess.run(
            [*launcher, "bash", str(RUN_D), "eval", "--workers", "6", *extra],
            capture_output=True,
            text=True,
            env={**env, "OAL_PROGRAM_LOCK_FD": str(fd)},
            pass_fds=(fd,),
            cwd=REPO / "python",
            check=False,
        )
        assert r.returncode == 0, r.stderr[-2000:]
        args = log.read_text().split()
        assert args[:3] == ["-m", "oal.rl.pilot", "pilot"], args
        assert args[args.index("--tier") + 1] == "full"
        if want is None:
            assert "--cap-min" not in args, args
            parsed = P.build_parser().parse_args(args[2:])
            assert parsed.cap_min is None
        else:
            assert args[args.index("--cap-min") + 1] == want
    os.close(fd)


# ---------------------------------------------------------------------------------------------
# A crashed trainer is an infrastructure failure, never a result (ruling G; the exit codes of the
# program: 0 done, 2 refused, 3 blocked, anything else retried by the launcher)
# ---------------------------------------------------------------------------------------------


def _block(seed: int, status: str, code: int | None, crash: str | None = None) -> list[dict]:
    out = []
    for algo in P.METHODS:
        bad = algo == crash
        out.append(
            {
                "algo": algo,
                "trainer_seed": seed,
                "status": "failed" if bad else status,
                "exit_code": 137 if bad else code,
            }
        )
    return out


def test_a_crashed_trainer_makes_the_pilot_exit_for_a_retry_and_stops_later_blocks(
    tmp_path, stubbed_pilot, monkeypatch
):
    """An out-of-memory kill of one trainer in block 3101: the pilot exits 1 (retried by the
    launcher with identical inputs, every run resuming from its checkpoint) and starts no later
    block, so the blocks keep their order. A run stopped by a contingency's cap (incomplete,
    exit 0) is not a crash; a trainer's own refusal (exit 2) is a refusal."""
    seen = []

    def blocks(seed, *a, **k):
        seen.append(seed)
        return _block(seed, "complete", 0, crash="ippo" if seed == 3101 else None)

    monkeypatch.setattr(P, "run_block", blocks)
    assert P.main(["pilot", "--out", str(tmp_path / "p"), "--tier", "full"]) == 1
    assert seen == [3101]
    runs = json.loads((tmp_path / "p" / "runs.json").read_text())
    assert [r["exit_code"] for r in runs] == [0, 137, 0]
    # The real run_block: a trainer that exits 1 without a summary is a failed run.
    monkeypatch.setattr(P.subprocess, "Popen", lambda cmd, **k: _Exit(1))
    res = _REAL_RUN_BLOCK(3101, "pilot", tmp_path / "b", P.BUDGET, None, None, None, tmp_path / "c")
    assert len(P.crashed_runs(res)) == 3
    # A cap that stops the training is not a crash.
    seen.clear()
    monkeypatch.setattr(P, "run_block", lambda seed, *a, **k: _block(seed, "incomplete", 0))
    assert P.main(["pilot", "--out", str(tmp_path / "q"), "--tier", "full", "--cap-min", "60"]) == 0
    monkeypatch.setattr(P, "run_block", lambda seed, *a, **k: _block(seed, "failed", 2))
    assert P.main(["pilot", "--out", str(tmp_path / "r"), "--tier", "3101"]) == 2
    # A refusal before anything is done exits 2, never as an uncaught exception.
    assert P.main(["pilot", "--out", str(tmp_path / "s"), "--tier", "full", "--cap-min", "0"]) == 2


def test_a_retried_pilot_keeps_the_first_launchs_deadline(tmp_path, stubbed_pilot, monkeypatch):
    """The launcher retries a crashed pilot with the same
    --cap-min. The retry used to count the cap again from its own start, moving the trainers'
    deadline past the contingency window's end. It keeps the first launch's deadline; a new
    cap (a later run_all passes what is left of the window) counts from now."""
    deadlines = []

    def blocks(seed, mode, root, budget, n, deadline, *a, **k):
        deadlines.append(deadline)
        return _block(seed, "complete", 0, crash="ippo")

    monkeypatch.setattr(P, "run_block", blocks)
    clock = [1_000_000.0]
    monkeypatch.setattr(P.time, "time", lambda: clock[0])
    out = str(tmp_path / "p")
    assert P.main(["pilot", "--out", out, "--tier", "full", "--cap-min", "10"]) == 1
    first = json.loads((tmp_path / "p" / "plan.json").read_text())["deadline"]
    assert first == 1_000_000.0 + 600
    clock[0] += 240  # the retry starts four minutes later
    assert P.main(["pilot", "--out", out, "--tier", "full", "--cap-min", "10"]) == 1
    assert deadlines == [first, first]
    assert json.loads((tmp_path / "p" / "plan.json").read_text())["deadline"] == first
    # A new cap: counted from this launch.
    assert P.main(["pilot", "--out", out, "--tier", "full", "--cap-min", "5"]) == 1
    assert deadlines[-1] == clock[0] + 300


class _Exit:
    def __init__(self, code):
        self.code = code

    def wait(self):
        return self.code
