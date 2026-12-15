"""The freeze checklist command: every item reports pass, fail or missing, a pass only for what
a check observed or a record of this commit states, and the command exits non-zero unless every
item required before the freeze passes. The records below are synthetic test fixtures."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from oal.program import checklist as cl

HEAD = "a" * 40


def _ctx(tmp_path: Path, **kw) -> cl.Context:
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    return cl.Context(root, tmp_path / "runs", HEAD, run_tests=False, **kw)


def test_without_records_nothing_passes_and_the_command_is_not_ready(tmp_path):
    ctx = _ctx(tmp_path)
    items = cl.evaluate(ctx)
    assert {i.id for i in items} >= {"history", "build", "gate", "repairs", "e", "freeze"}
    assert not cl.ready(items)
    for i in items:
        for c in i.checks:
            if c.status == cl.PASS:
                # Only something observed now, or a file that is actually there, may pass.
                assert c.source == "observed" or c.source.startswith("recorded"), c
    assert {i.id: i.status for i in items}["freeze"] == cl.MISSING
    # A requirement no check observes is missing, never passed by default.
    rep = next(i for i in items if i.id == "repairs")
    assert all(c.status == cl.MISSING for c in rep.checks)


def test_a_gate_passes_only_when_its_record_passes_on_this_commit(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.runs.mkdir(parents=True)
    path = ctx.runs / "gates.json"
    assert cl.gate(ctx, "G5").status == cl.MISSING
    path.write_text(json.dumps({"git_revision": "b" * 40, "gates": {"G5": {"status": "passed"}}}))
    assert cl.gate(ctx, "G5").status == cl.MISSING  # another commit's pass is no pass
    path.write_text(json.dumps({"git_revision": HEAD, "gates": {"G5": {"status": "failed"}}}))
    assert cl.gate(ctx, "G5").status == cl.FAIL
    path.write_text(json.dumps({"git_revision": HEAD, "gates": {"G5": {"status": "passed"}}}))
    c = cl.gate(ctx, "G5")
    assert c.status == cl.PASS and c.source == f"recorded: {path}"
    assert cl.gate(ctx, "G4").status == cl.MISSING  # not attempted


def test_an_attestation_counts_only_for_this_commit_with_its_evidence(tmp_path):
    ctx = _ctx(tmp_path)
    d = ctx.runs / "checklist"
    d.mkdir(parents=True)
    assert cl.attested(ctx, "b", "x").status == cl.MISSING
    (d / "b.json").write_text(json.dumps({"status": "pass", "git_revision": HEAD}))
    assert cl.attested(ctx, "b", "x").status == cl.MISSING  # no evidence named
    rec = {"status": "pass", "git_revision": "c" * 40, "evidence": "runs/program/b/dev"}
    (d / "b.json").write_text(json.dumps(rec))
    assert cl.attested(ctx, "b", "x").status == cl.MISSING
    (d / "b.json").write_text(json.dumps({**rec, "git_revision": HEAD}))
    c = cl.attested(ctx, "b", "x")
    assert c.status == cl.PASS and "attested" in c.detail and c.source.startswith("recorded")


def test_a_check_that_cannot_run_is_missing_and_one_failure_fails_the_item(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)

    def boom(_ctx):
        raise RuntimeError("no git")

    monkeypatch.setattr(cl, "ITEMS", (("x", "before freeze", "t", boom),))
    (item,) = cl.evaluate(ctx)
    assert item.status == cl.MISSING and "no git" in item.checks[0].detail
    ok = cl.Check("a", cl.PASS, "", "observed")
    bad = cl.Check("b", cl.FAIL, "", "observed")
    gap = cl.Check("c", cl.MISSING, "", "none")
    assert cl.Item("i", "before freeze", "t", [ok, gap, bad]).status == cl.FAIL
    assert cl.Item("i", "before freeze", "t", [ok, gap]).status == cl.MISSING
    assert cl.Item("i", "before freeze", "t", []).status == cl.MISSING


def test_the_exit_status_needs_every_item_before_the_freeze(tmp_path, monkeypatch):
    ok = [cl.Check("a", cl.PASS, "", "observed")]
    gap = [cl.Check("a", cl.MISSING, "", "none")]
    items = (
        ("one", "before freeze", "t", lambda c: ok),
        ("two", "before freeze", "t", lambda c: ok),
        ("later", "after freeze", "t", lambda c: gap),
    )
    monkeypatch.setattr(cl, "ITEMS", items)
    args = ["--runs", str(tmp_path / "runs"), "--no-tests", "--json", str(tmp_path / "c.json")]
    assert cl.main(args) == 0  # the after-freeze items do not decide readiness
    rec = json.loads((tmp_path / "c.json").read_text())
    assert rec["ready"] is True and rec["schema"] == cl.SCHEMA
    monkeypatch.setattr(cl, "ITEMS", (*items[:1], ("two", "before freeze", "t", lambda c: gap)))
    assert cl.main(args) == 1


def test_the_mask_and_the_plan_are_read_from_their_records(tmp_path):
    from oal.program import e_mission as em

    ctx = _ctx(tmp_path)
    assert cl.mask(ctx).status == cl.MISSING
    d = ctx.runs / "e" / "dev"
    d.mkdir(parents=True)
    (d / "rows.jsonl").write_text("{}\n")
    (d / "trajectories.jsonl").write_text("{}\n")
    rec = {
        "schema": em.MASK_SCHEMA,
        "mask": {c.name: False for c in em.CONFIRMATORY},
        "rows_sha256": em._sha256(d / "rows.jsonl"),
        "trajectories_sha256": em._sha256(d / "trajectories.jsonl"),
        "fingerprint": {"revision": "d" * 40, "tree_dirty": False},
    }
    (d / em.MASK_FILE).write_text(json.dumps(rec))
    assert cl.mask(ctx).status == cl.MISSING  # locked on another commit
    rec["fingerprint"]["revision"] = HEAD
    (d / em.MASK_FILE).write_text(json.dumps(rec))
    assert cl.mask(ctx).status == cl.PASS  # a valid all-false mask permits the descriptive run
    plan = {"schema": "oal.program.plan/2", "uncapped": False, "experiments": {}}
    (ctx.runs / "plan.json").write_text(json.dumps(plan))
    assert cl.eval_plan(ctx).status == cl.FAIL


@pytest.mark.parametrize("dirty", [False, True])
def test_the_tree_and_private_path_checks_observe_the_repository(tmp_path, dirty):
    root = tmp_path / "repo"
    root.mkdir()
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    (root / "a.txt").write_text("nothing private\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "first"], check=True)
    ctx = cl.Context(root, tmp_path / "runs", HEAD, run_tests=False)
    assert cl.no_private_paths(ctx).status == cl.PASS
    if dirty:
        (root / "a.txt").write_text("leak /" + "home/someone/x\n")  # split: not a leak here
        assert cl.clean_tree(ctx).status == cl.FAIL
        subprocess.run([*git, "commit", "-qam", "second"], check=True)
        assert cl.no_private_paths(ctx).status == cl.FAIL
    else:
        assert cl.clean_tree(ctx).status == cl.PASS


def test_the_command_runs_and_is_not_ready_on_an_empty_run_directory(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "oal.program.checklist", "--runs", str(tmp_path), "--no-tests"],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(cl.__file__).parents[2],
    )
    assert r.returncode == 1, r.stderr
    assert "NOT READY" in r.stdout and "[MISSING] freeze" in r.stdout


def test_the_age_rule_pin_must_equal_the_frozen_oal_judgment(tmp_path):
    ctx = _ctx(tmp_path)
    frozen = ctx.root / "experiments/program/frozen"
    frozen.mkdir(parents=True)
    (frozen / "rstar_age.json").write_text(json.dumps({"binary": {"sha256": "1" * 64}}))
    assert cl.age_pin(ctx).status == cl.MISSING
    ctx.runs.mkdir(parents=True)
    rec = {"git_revision": HEAD, "binaries_sha256": {"oal-judgment": "2" * 64}}
    (ctx.runs / "freeze.json").write_text(json.dumps(rec))
    assert cl.age_pin(ctx).status == cl.FAIL
    rec["binaries_sha256"]["oal-judgment"] = "1" * 64
    (ctx.runs / "freeze.json").write_text(json.dumps(rec))
    assert cl.age_pin(ctx).status == cl.PASS
