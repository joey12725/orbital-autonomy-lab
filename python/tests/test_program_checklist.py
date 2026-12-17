"""The freeze checklist command: every item reports pass, fail or missing, a pass only for what
a check observed or a record of this commit states, and the command exits non-zero unless every
item required before the freeze passes. The records below are synthetic test fixtures."""

from __future__ import annotations

import hashlib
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


FREEZE = {"git_revision": HEAD, "fingerprint": "fp", "native_module_sha256": "m" * 64}
BOUND = {"complete": True, "freeze_fingerprint": "fp", "native_module_sha256": "m" * 64}


def test_a_gate_passes_only_when_its_record_passes_on_this_commit(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.runs.mkdir(parents=True)
    path = ctx.runs / "gates.json"
    assert cl.gate(ctx, "G5").status == cl.MISSING
    (ctx.runs / "freeze.json").write_text(json.dumps(FREEZE))
    rec = {"git_revision": "b" * 40, "gates": {"G5": {"status": "passed"}}, **BOUND}
    path.write_text(json.dumps(rec))
    assert cl.gate(ctx, "G5").status == cl.MISSING  # another commit's pass is no pass
    rec = {"git_revision": HEAD, "gates": {"G5": {"status": "failed"}}, **BOUND}
    path.write_text(json.dumps(rec))
    assert cl.gate(ctx, "G5").status == cl.FAIL
    rec["gates"]["G5"]["status"] = "passed"
    path.write_text(json.dumps(rec))
    c = cl.gate(ctx, "G5")
    assert c.status == cl.PASS and c.source == f"recorded: {path}"
    assert cl.gate(ctx, "G4").status == cl.MISSING  # not attempted
    # Only a complete record of this freeze, run with the native module the freeze holds.
    path.write_text(json.dumps({**rec, "freeze_fingerprint": "another"}))
    assert cl.gate(ctx, "G5").status == cl.MISSING
    path.write_text(json.dumps({**rec, "complete": False}))
    assert cl.gate(ctx, "G5").status == cl.MISSING
    path.write_text(json.dumps({**rec, "native_module_sha256": "0" * 64}))
    assert cl.gate(ctx, "G5").status == cl.FAIL
    path.write_text(json.dumps(rec))
    (ctx.runs / "freeze.json").unlink()
    assert cl.gate(ctx, "G5").status == cl.MISSING  # no freeze to bind it to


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
    # An evidence string alone satisfies a parser only: refused.
    c = cl.attested(ctx, "b", "x")
    assert c.status == cl.MISSING and "attestation refused" in c.detail
    (d / "b.json").write_text(json.dumps({**rec, **_full(ctx), "git_revision": HEAD}))
    c = cl.attested(ctx, "b", "x")
    assert c.status == cl.PASS and "attested" in c.detail and c.source.startswith("recorded")


# Every field an attestation records (an agent's record of work it did here).
FULL = {
    "scope": "B's 30 x 192 development matrix under R*; not the held-out matrix",
    "commands": [{"command": "experiments/program/run_b.sh dev --workers 8", "exit_status": 0}],
    "artifacts": [{"path": "runs/program/b/dev/rows.jsonl", "sha256": "e" * 64}],
    "results": "5,760 rows, every fixture passed",
    "limitations": "one machine; development parents only",
    "operator": "coding agent (identified in the run log)",
    "recorded_by": "agent",
    "agent_id": "coding agent, model and run named in the run log",
}


def _full(ctx: cl.Context) -> dict:
    """FULL with its artifact present here (an absent one is unverified)."""
    art = ctx.root / FULL["artifacts"][0]["path"]
    art.parent.mkdir(parents=True, exist_ok=True)
    art.write_text("rows\n")
    sha = hashlib.sha256(art.read_bytes()).hexdigest()
    return {**FULL, "artifacts": [{"path": FULL["artifacts"][0]["path"], "sha256": sha}]}


def test_an_attestation_lacking_its_provenance_fields_is_refused(tmp_path):
    """The nine attestation slots before the freeze (and after-ab, after-f, after-c) record the
    exact revision, scope, commands with exit statuses, artifact paths with hashes, results,
    limitations and the responsible operator, agent-recorded when an agent did the work. The
    checklist refuses an attestation that lacks any of them, and fails one whose artifact
    changed since."""
    attested = {
        i
        for i, phase, _, fn in cl.ITEMS
        if phase == "before freeze"
        for c in fn(_ctx(tmp_path))
        if c.detail.startswith("no check observes this")
    }
    assert attested == set(cl.ATTESTATION_SLOTS)
    assert cl.ATTESTATION_SLOTS == (
        "history", "build", "gate", "repairs", "a", "b", "age", "cdf", "registry",
    )  # fmt: skip
    ctx = _ctx(tmp_path)
    d = ctx.runs / "checklist"
    d.mkdir(parents=True)
    rec = {"status": "pass", "git_revision": HEAD, **_full(ctx)}
    (d / "registry.json").write_text(json.dumps(rec))
    c = cl.attested(ctx, "registry", "x")
    assert c.status == cl.PASS and "agent-recorded" in c.detail and "operator coding" in c.detail
    for field in ("scope", "commands", "artifacts", "results", "limitations", "operator",
                  "recorded_by", "agent_id"):  # fmt: skip
        (d / "registry.json").write_text(json.dumps({k: v for k, v in rec.items() if k != field}))
        c = cl.attested(ctx, "registry", "x")
        assert c.status == cl.MISSING and field in c.detail, field
    for bad in (
        {"commands": [{"command": "run_b.sh dev"}]},  # no exit status
        {"commands": []},
        {"artifacts": [{"path": "rows.jsonl"}]},  # no hash
        {"artifacts": [{"path": "rows.jsonl", "sha256": "not a hash"}]},
        {"recorded_by": "someone"},
        {"limitations": "  "},
        {"agent_id": " "},
        {"work_revisions": [{"revision": "abc"}]},  # no reason
        {"custodian_records": [{"custodian": "archive keeper"}]},  # no record
    ):
        (d / "registry.json").write_text(json.dumps({**rec, **bad}))
        assert cl.attested(ctx, "registry", "x").status == cl.MISSING, bad
    # A person's record says so; an artifact present here must still have its hash.
    art = ctx.root / "archive.txt"
    art.write_text("archived inputs\n")
    sha = hashlib.sha256(art.read_bytes()).hexdigest()
    mine = {**rec, "recorded_by": "person", "artifacts": [{"path": "archive.txt", "sha256": sha}]}
    (d / "registry.json").write_text(json.dumps(mine))
    c = cl.attested(ctx, "registry", "x")
    assert c.status == cl.PASS and "recorded by a person" in c.detail
    art.write_text("edited\n")
    c = cl.attested(ctx, "registry", "x")
    assert c.status == cl.FAIL and "archive.txt" in c.detail
    # A recorded failure fails, whatever it holds.
    (d / "registry.json").write_text(json.dumps({"status": "fail", "git_revision": HEAD}))
    assert cl.attested(ctx, "registry", "x").status == cl.FAIL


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
    runs = ["--runs", str(tmp_path / "runs"), "--no-tests", "--no-build"]
    args = [*runs, "--json", str(tmp_path / "c.json")]
    assert cl.main(args) == 0  # the after-freeze items do not decide readiness
    rec = json.loads((tmp_path / "c.json").read_text())
    assert rec["ready"] is True and rec["schema"] == cl.SCHEMA
    # A partial run is never a go-ahead, even when every item it evaluated passes.
    assert cl.main([*args, "--only", "one"]) == 3
    rec = json.loads((tmp_path / "c.json").read_text())
    assert rec["ready"] is False and rec["partial"] is True
    assert not cl.ready(cl.evaluate(cl.Context(tmp_path, tmp_path, HEAD), ["one"]))
    monkeypatch.setattr(cl, "ITEMS", (*items[:1], ("two", "before freeze", "t", lambda c: gap)))
    assert cl.main(args) == 3


def test_a_partial_checklist_prints_partial_and_never_ready(tmp_path, monkeypatch, capsys):
    """A registry attestation alone used to print 'all items before the freeze pass' with
    --only registry and exit 0."""
    runs = tmp_path / "runs"
    (runs / "checklist").mkdir(parents=True)
    head = subprocess.run(
        ["git", "-C", str(Path(cl.__file__).parents[3]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    rec = {"status": "pass", "git_revision": head, "evidence": "archived inputs"}
    (runs / "checklist" / "registry.json").write_text(json.dumps(rec))
    code = cl.main(["--runs", str(runs), "--no-tests", "--no-build", "--only", "registry"])
    out = capsys.readouterr().out
    assert code == 3 and "PARTIAL" in out and "all items before the freeze pass" not in out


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
    rec["fingerprint"]["binary_sha256"] = "5" * 64
    (d / em.MASK_FILE).write_text(json.dumps(rec))
    # No binaries of this tree to compare (not built, no evaluation freeze): not a pass.
    assert cl.mask(ctx).status == cl.MISSING
    # Locked by another oal-mission than this tree builds: the evaluation would refuse it.
    ctx.binaries = {"oal-mission": "6" * 64}
    c = cl.mask(ctx)
    assert c.status == cl.FAIL and "run_e.sh dev" in c.detail
    ctx.binaries = {"oal-mission": "5" * 64}
    assert cl.mask(ctx).status == cl.PASS  # a valid all-false mask permits the descriptive run
    # ... and the evaluation freeze of this commit must hold that oal-mission too.
    frz = {"git_revision": HEAD, "fingerprint": "fp", "binaries_sha256": {"oal-mission": "7" * 64}}
    (ctx.runs / "freeze.json").write_text(json.dumps(frz))
    assert cl.mask(ctx).status == cl.FAIL
    frz["binaries_sha256"]["oal-mission"] = "5" * 64
    (ctx.runs / "freeze.json").write_text(json.dumps(frz))
    assert cl.mask(ctx).status == cl.PASS
    plan = {"schema": "oal.program.plan/2", "uncapped": False, "experiments": {}}
    (ctx.runs / "plan.json").write_text(json.dumps(plan))
    assert cl.eval_plan(ctx).status == cl.FAIL


def test_the_evaluation_plan_needs_all_six_studies_at_full_tier_and_this_freeze(tmp_path):
    from oal.program import plan as pl

    ctx = _ctx(tmp_path)
    ctx.runs.mkdir(parents=True)
    plan = {"schema": pl.SCHEMA, "uncapped": True, "workers": 20, "experiments": {}}
    (ctx.runs / "plan.json").write_text(json.dumps(plan))
    assert cl.eval_plan(ctx).status == cl.FAIL  # an empty plan is no full plan
    plan["experiments"] = {
        x: {"tier": pl.SPECS[x].tiers[0].name, "threads": 12, "thread_total": 20} for x in pl.ORDER
    }
    (ctx.runs / "plan.json").write_text(json.dumps(plan))
    assert cl.eval_plan(ctx).status == cl.MISSING  # not bound to a freeze of this commit
    (ctx.runs / "freeze.json").write_text(json.dumps({"git_revision": HEAD, "fingerprint": "fp"}))
    plan["freeze_fingerprint"] = "another"
    (ctx.runs / "plan.json").write_text(json.dumps(plan))
    assert cl.eval_plan(ctx).status == cl.MISSING
    plan["freeze_fingerprint"] = "fp"
    (ctx.runs / "plan.json").write_text(json.dumps(plan))
    assert cl.eval_plan(ctx).status == cl.PASS
    # Ruling G read literally: C's 20 evaluation workers beside its torch pool of 8 break it.
    plan["experiments"]["c"] |= {"threads": 20, "thread_total": 28}
    (ctx.runs / "plan.json").write_text(json.dumps(plan))
    check = cl.eval_plan(ctx)
    assert check.status == cl.FAIL and "C's configured pools sum to 28" in check.detail
    plan["experiments"]["c"] |= {"threads": 12, "thread_total": 20}
    plan["experiments"]["e"]["tier"] = "64x6-E1"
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
        [
            sys.executable,
            "-m",
            "oal.program.checklist",
            "--runs",
            str(tmp_path),
            "--no-tests",
            "--no-build",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(cl.__file__).parents[2],
    )
    assert r.returncode == 3, r.stderr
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


def _pins(root: Path, runs: Path, bins: dict) -> None:
    """Frozen pins naming ``bins``: rstar_age.json's oal-judgment, rstar.json's rows written by
    that oal, and a mask locked by that oal-mission on HEAD from a clean tree."""
    import hashlib

    frozen = root / "experiments/program/frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    (frozen / "rstar_age.json").write_text(json.dumps({"binary": {"sha256": bins["oal-judgment"]}}))
    a = runs / "a/dev"
    a.mkdir(parents=True, exist_ok=True)
    (a / "rows.jsonl").write_text(json.dumps({"seed": 10000, "binary_sha256": bins["oal"]}) + "\n")
    sha = hashlib.sha256((a / "rows.jsonl").read_bytes()).hexdigest()
    (frozen / "rstar.json").write_text(json.dumps({"rows_sha256": sha}))
    e = runs / "e/dev"
    e.mkdir(parents=True, exist_ok=True)
    fp = {"revision": HEAD, "tree_dirty": False, "binary_sha256": bins["oal-mission"]}
    (e / "eligibility.json").write_text(json.dumps({"fingerprint": fp}))


def test_every_frozen_pin_is_compared_with_this_trees_build_without_a_freeze(tmp_path):
    """The R*age pin of the merged tree named an oal-judgment the tree no longer built: the
    checklist reports each stale pin with the command that refreezes it, from this tree's own
    build and without an evaluation freeze."""
    ctx = _ctx(tmp_path)
    bins = {"oal": "1" * 64, "oal-mission": "2" * 64, "oal-judgment": "3" * 64}
    _pins(ctx.root, ctx.runs, bins)
    assert {cl.pin(ctx, n).status for n in ("rstar", "rstar_age", "mask")} == {cl.MISSING}
    ctx.binaries = dict(bins)
    for n in ("rstar", "rstar_age", "mask"):
        assert cl.pin(ctx, n).status == cl.PASS, cl.pin(ctx, n)
    commands = {"rstar": "run_a.sh dev", "rstar_age": "run_c.sh dev", "mask": "run_e.sh dev"}
    for name, binary in (("rstar", "oal"), ("rstar_age", "oal-judgment"), ("mask", "oal-mission")):
        ctx.binaries = {**bins, binary: "9" * 64}
        c = cl.pin(ctx, name)
        assert c.status == cl.FAIL and commands[name] in c.detail, c
    ctx.binaries = dict(bins)
    # A.dev rows that are not the rows rstar.json was tuned on cannot verify it.
    (ctx.runs / "a/dev/rows.jsonl").write_text("{}\n")
    assert cl.rstar_pin(ctx).status == cl.MISSING
    # The items carry the pins.
    items = {i.id: i for i in cl.evaluate(ctx, ["a", "age", "e"])}
    assert any("rows written" in c.what for c in items["a"].checks)
    assert any("oal-judgment" in c.what for c in items["age"].checks)


def test_the_decision_record_item_checks_the_hashes_the_freeze_binds(tmp_path):
    from oal.program import freeze as fz

    ctx = _ctx(tmp_path)
    for rel in fz.BOUND_RECORDS:
        p = ctx.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rel + "\n")
    ctx.runs.mkdir(parents=True)
    path = ctx.runs / "freeze.json"
    check = cl.decision_records_bound
    assert check(ctx).status == cl.MISSING  # no freeze yet
    held = fz.decision_records(ctx.root)
    good = {**FREEZE, "decision_records_sha256": held}
    good["decision_record_sha256"] = fz.decision_record_digest(held)
    path.write_text(json.dumps({**good, "git_revision": "b" * 40}))
    assert check(ctx).status == cl.MISSING  # another commit's freeze binds nothing here
    # The freeze as written today: no digest at all.
    path.write_text(json.dumps({**good, "decision_record_sha256": None}))
    c = check(ctx)
    assert c.status == cl.FAIL and "decision_record_sha256 is null" in c.detail
    path.write_text(json.dumps({**good, "decision_record_sha256": "f" * 64}))
    assert "does not cover" in check(ctx).detail
    partial = {k: v for k, v in held.items() if k != fz.REGISTRATION}
    path.write_text(
        json.dumps({**good, "decision_records_sha256": partial, "decision_record_sha256": None})
    )
    assert f"not bound: {fz.REGISTRATION}" in check(ctx).detail
    path.write_text(json.dumps(good))
    c = check(ctx)
    assert c.status == cl.PASS and c.source == f"recorded: {path}"
    (ctx.root / "docs/amendments-before-freeze.md").write_text("an entry after the freeze\n")
    c = check(ctx)
    assert c.status == cl.FAIL and "differs from the bound hash" in c.detail
    hist = next(i for i in cl.evaluate(ctx, ["history"]) if i.id == "history")
    assert check(ctx).what in [x.what for x in hist.checks] and hist.status == cl.FAIL


def test_an_attestation_over_a_failed_command_or_an_absent_artifact_is_no_pass(tmp_path):
    """Review A1: a pass recorded over a command that exited nonzero, or naming an artifact that
    is not here, was accepted. It fails unless the record states the failure as expected; an
    absent artifact is unverified (missing)."""
    ctx = _ctx(tmp_path)
    d = ctx.runs / "checklist"
    d.mkdir(parents=True)
    rec = {"status": "pass", "git_revision": HEAD, **_full(ctx)}
    failed = [*rec["commands"], {"command": "./check.sh", "exit_status": 1}]
    (d / "gate.json").write_text(json.dumps({**rec, "commands": failed}))
    c = cl.attested(ctx, "gate", "x")
    assert c.status == cl.FAIL and "./check.sh (exit 1)" in c.detail
    expected = [*rec["commands"], {"command": "refusal rehearsal", "exit_status": 2,
                                   "expected_exit": 2}]  # fmt: skip
    (d / "gate.json").write_text(json.dumps({**rec, "commands": expected}))
    assert cl.attested(ctx, "gate", "x").status == cl.PASS
    gone = [*rec["artifacts"], {"path": "/nonexistent/gate.log", "sha256": "0" * 64}]
    (d / "gate.json").write_text(json.dumps({**rec, "artifacts": gone}))
    c = cl.attested(ctx, "gate", "x")
    assert c.status == cl.MISSING and "unverified: /nonexistent/gate.log" in c.detail


def test_work_done_at_an_earlier_commit_is_attested_at_head_with_its_revisions(tmp_path):
    """Review O1: the A and age evidence comes from the commits of steps 4 and 5, earlier than
    the attested HEAD. The record names HEAD and the work revisions with the reason the result
    still holds; each must be an ancestor of HEAD, and the check names the files changed
    since."""
    root = tmp_path / "root"
    root.mkdir()

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), "-c", "user.email=t@example.org", "-c", "user.name=t", *a],
            check=True, capture_output=True, text=True,
        ).stdout.strip()  # fmt: skip

    git("init", "-q")
    (root / "code.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-qm", "work")
    work = git("rev-parse", "HEAD")
    (root / "pin.json").write_text("{}\n")
    git("add", ".")
    git("commit", "-qm", "pin")
    head = git("rev-parse", "HEAD")
    ctx = cl.Context(root, tmp_path / "runs", head, run_tests=False)
    d = ctx.runs / "checklist"
    d.mkdir(parents=True)
    rec = {"status": "pass", "git_revision": head, **_full(ctx)}
    why = "only the rows hash in frozen/rstar.json changed since"
    (d / "a.json").write_text(
        json.dumps({**rec, "work_revisions": [{"revision": work, "reason": why}]})
    )
    c = cl.attested(ctx, "a", "x")
    assert c.status == cl.PASS, c.detail
    assert f"work at {work[:12]} (changed since: pin.json; why it holds: {why})" in c.detail
    # The work revision recorded as the attested one is another commit's attestation.
    (d / "a.json").write_text(json.dumps({**rec, "git_revision": work}))
    assert cl.attested(ctx, "a", "x").status == cl.MISSING
    # Not an ancestor of HEAD: fails; unknown here: missing.
    git("checkout", "-q", "--orphan", "other")
    git("commit", "-qm", "elsewhere")
    other = git("rev-parse", "HEAD")
    (d / "a.json").write_text(
        json.dumps({**rec, "work_revisions": [{"revision": other, "reason": why}]})
    )
    assert cl.attested(ctx, "a", "x").status == cl.FAIL
    (d / "a.json").write_text(
        json.dumps({**rec, "work_revisions": [{"revision": "f" * 40, "reason": why}]})
    )
    assert cl.attested(ctx, "a", "x").status == cl.MISSING


def test_the_attestation_template_names_every_slot(tmp_path, capsys):
    """A rehearsal found the slots and the record's keys only by running the whole
    checklist or reading the module."""
    assert cl.main(["--attestations", "--runs", str(tmp_path / "runs")]) == 0
    out = capsys.readouterr().out
    for slot in (*cl.ATTESTATION_SLOTS, "after-ab", "after-f", "after-c"):
        assert str(tmp_path / "runs" / "checklist" / f"{slot}.json") in out
    template = json.loads(out[out.index("{") :])
    assert set(cl.ATTESTATION_FIELDS) | {"status", cl.AGENT_FIELD, *cl.OPTIONAL_FIELDS} == set(
        template
    )


def _bind_registered(ctx: cl.Context, fingerprint: str = "fp" * 32) -> dict:
    """An evaluation freeze of HEAD on the reviewed registry, and A, B, F and C bound to it."""
    from oal.program import freeze, seeds

    ctx.runs.mkdir(parents=True, exist_ok=True)
    rec = {
        "mode": "eval",
        "fingerprint": fingerprint,
        "git_revision": HEAD,
        "seed_registry_sha256": seeds.REVIEWED_SHA256,
    }
    (ctx.runs / "freeze.json").write_text(json.dumps(rec))
    for letter in "abfc":
        d = ctx.runs / letter / "eval"
        d.mkdir(parents=True, exist_ok=True)
        b = {"mode": "eval", "frozen": True, "fingerprint": fingerprint, "git_revision": HEAD}
        (d / freeze.BINDING).write_text(json.dumps(b))
    return rec


def test_after_the_program_the_run_directory_is_checked_directly(tmp_path, monkeypatch):
    """A rehearsal found after-ab, after-f and after-c missing with "no check observes this"
    although the run directory holds A's and B's rows, F's production record and C's lock.
    Each is now checked directly; only the rest is attested."""
    from oal.program import c_corpus, c_lock, f_seal, report

    ctx = _ctx(tmp_path)
    for i in ("after-ab", "after-f", "after-c"):
        (item,) = cl.evaluate(ctx, [i])
        assert item.status == cl.MISSING
        assert item.checks[0].status == cl.MISSING and "no check observes" not in (
            item.checks[0].detail
        )
    # A and B: the report's reading of the held-out run, at full size.
    states = {}

    class Study:
        def __init__(self, letter):
            self.letter = letter

        def status(self, run_dir):
            return states[self.letter]

    monkeypatch.setattr(report, "study_for", lambda letter: Study(letter))
    _bind_registered(ctx)
    states["a"] = report.Status("complete", {"rows": 1_024 * 216}, "complete held-out matrix")
    states["b"] = report.Status("incomplete", {"rows": 640 * 191}, "its retries are spent")
    assert cl.held_out_complete(ctx, "a").status == cl.PASS
    assert cl.held_out_complete(ctx, "b").status == cl.FAIL
    states["b"] = report.Status("complete", {"rows": 640 * 191}, "complete")
    assert cl.held_out_complete(ctx, "b").status == cl.FAIL  # not the full matrix
    states["b"] = report.Status("not_run", {}, "no rows")
    assert cl.held_out_complete(ctx, "b").status == cl.MISSING
    # F: the released production record at full quotas, bound to its sealed commitment.
    f = ctx.runs / "f" / "eval"
    f.mkdir(parents=True, exist_ok=True)
    quotas = {"train/A1": 3_584, "dev/A1": 768, "test/A1": 768, "holdout-hardware/hw": 512}
    doc = {
        "schema": "oal.f.freeze/3",
        "profile": "production",
        "tier": "full",
        "quotas": quotas,
        "quotas_met": {"all": True},
    }
    doc["sealed"] = f_seal.write_sealed(f, {f_seal.RELEASED_KEY: f_seal.released_view(doc)})
    (f / "freeze.json").write_text(json.dumps(doc))
    assert cl.f_production(ctx).status == cl.PASS
    (f / "freeze.json").write_text(json.dumps(doc | {"quotas_met": {"all": False}}))
    bad = cl.f_production(ctx)
    assert bad.status == cl.FAIL and "quotas are not all met" in bad.detail
    assert "differs from the decision sealed" in bad.detail  # an edited record is refused
    (f / "freeze.json").write_text(json.dumps(doc))
    # C: an intact learner lock, its models with their hashes, fitted on this F corpus.
    c = ctx.runs / "c" / "eval"
    (c / "models").mkdir(parents=True)
    (c / "models" / "r.pt").write_bytes(b"w")
    body = {
        "schema": c_lock.LOCK_SCHEMA,
        "preprocessing": {},
        "thresholds": {},
        "selection_tables": {},
        "check8_learner": {"status": "pass"},
        "models": {"r": {"path": "models/r.pt", "sha256": hashlib.sha256(b"w").hexdigest()}},
        "source": {
            "source": c_corpus.F_CORPUS_SOURCE,
            "profile": "production",
            "sealed_commitment": doc["sealed"]["commitment"],
        },
    }
    for key, fld in (
        ("preprocessing_sha256", "preprocessing"),
        ("thresholds_sha256", "thresholds"),
        ("selection_tables_sha256", "selection_tables"),
    ):
        body[key] = c_lock.sha(body[fld])
    lock = body | {"lock_sha256": c_lock.sha(body)}
    (c / c_lock.LOCK_FILE).write_text(json.dumps(lock))
    assert cl.c_learner_lock(ctx).status == cl.PASS
    (c / "models" / "r.pt").write_bytes(b"x")
    assert "model r is missing or differs" in cl.c_learner_lock(ctx).detail
    (c / "models" / "r.pt").write_bytes(b"w")
    other = json.loads(json.dumps(body))
    other["source"]["sealed_commitment"] = "0" * 64
    (c / c_lock.LOCK_FILE).write_text(json.dumps(other | {"lock_sha256": c_lock.sha(other)}))
    assert "another F corpus" in cl.c_learner_lock(ctx).detail
    # The items: the direct checks pass, the rest stays attested (missing until written).
    (c / c_lock.LOCK_FILE).write_text(json.dumps(lock))
    states["b"] = report.Status("complete", {"rows": 640 * 192}, "complete")
    for i in ("after-ab", "after-f", "after-c"):
        (item,) = cl.evaluate(ctx, [i])
        direct = [x for x in item.checks if x.source != "none" and "mask" not in x.what]
        assert direct and all(x.status == cl.PASS for x in direct), (i, item.checks)
        assert any(x.what.startswith("the rest:") for x in item.checks), i
    # F and C bound to another build's freeze are no registered result of this one (R13C-4).
    from oal.program import freeze

    for letter, check in (("f", cl.f_production), ("c", cl.c_learner_lock)):
        d = ctx.runs / letter / "eval"
        binding = json.loads((d / freeze.BINDING).read_text())
        (d / freeze.BINDING).write_text(json.dumps(binding | {"fingerprint": "1" * 64}))
        bad = check(ctx)
        assert bad.status == cl.FAIL and "bound to another build's freeze" in bad.detail, letter


def test_the_direct_after_checks_pass_only_a_registered_run_of_this_freeze(tmp_path, monkeypatch):
    """R13C-4: after-ab, after-f and after-c passed a run on practice seeds bound to another
    commit's freeze, which the report calls not registered. Each direct check now also requires
    the registry pin, the registered held-out seeds and the run's binding to this freeze's
    fingerprint and commit, with the report's own functions (F and C: in the test above)."""
    from oal.program import freeze, report, seeds

    ctx = _ctx(tmp_path)

    class Study:
        def status(self, run_dir):
            return report.Status("complete", {"rows": 1_024 * 216}, "complete")

    monkeypatch.setattr(report, "study_for", lambda letter: Study())
    a = ctx.runs / "a" / "eval"
    assert "no program freeze record" in cl.held_out_complete(ctx, "a").detail
    rec = _bind_registered(ctx)
    assert cl.held_out_complete(ctx, "a").status == cl.PASS
    # Practice parents outside the registered held-out namespace.
    (a / "rows.jsonl").write_text(json.dumps({"seed": 60210000}) + "\n")
    bad = cl.held_out_complete(ctx, "a")
    assert bad.status == cl.FAIL and "outside the registered held-out namespace" in bad.detail
    (a / "rows.jsonl").unlink()
    # A freeze on another registry.
    (ctx.runs / "freeze.json").write_text(json.dumps(rec | {"seed_registry_sha256": "0" * 64}))
    bad = cl.held_out_complete(ctx, "a")
    assert bad.status == cl.FAIL and "not the reviewed registry" in bad.detail
    assert seeds.REVIEWED_SHA256 not in bad.detail
    (ctx.runs / "freeze.json").write_text(json.dumps(rec))
    # Bound to another build's freeze, by an invocation that was not frozen, at another commit,
    # or not bound at all.
    binding = json.loads((a / freeze.BINDING).read_text())
    for change, why in (
        ({"fingerprint": "1" * 64}, "bound to another build's freeze"),
        ({"frozen": False}, "not frozen"),
        ({"git_revision": "b" * 40}, "differs from the frozen commit"),
    ):
        (a / freeze.BINDING).write_text(json.dumps(binding | change))
        bad = cl.held_out_complete(ctx, "a")
        assert bad.status == cl.FAIL and why in bad.detail, (change, bad.detail)
    (a / freeze.BINDING).unlink()
    assert "not bound to the program freeze" in cl.held_out_complete(ctx, "a").detail
