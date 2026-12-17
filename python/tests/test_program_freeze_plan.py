"""The program freeze (oal.program.freeze) and the archive of the run plan (oal.program.plan;
the plan itself: test_program_plan.py). Every cost and row here is a synthetic test fixture."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from oal.program import freeze as fz
from oal.program import plan as pl

REPO = Path(__file__).resolve().parents[2]
SEEDS = "experiments/program/seeds.toml"


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _repo(tmp_path: Path) -> Path:
    """A minimal committed tree with every file the freeze hashes."""
    root = tmp_path / "repo"
    for rel in (
        "Cargo.lock",
        "python/uv.lock",
        "experiments/program/seeds.toml",
        "experiments/program/a_policies.toml",
        "experiments/program/frozen/rstar.json",
        "docs/preregistration.md",
        "docs/amendments.md",
        "docs/amendments-experiment-f.md",
        "docs/amendments-before-freeze.md",
        "python/oal/program/x.py",
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rel + "\n")
    # The registry is the reviewed one: an evaluation freeze refuses any other. The log is
    # the real one: an evaluation freeze refuses one that does not disclose B's convention.
    for rel in (SEEDS, "docs/amendments-before-freeze.md"):
        (root / rel).write_bytes((REPO / rel).read_bytes())
    layout = root / "crates/oal-contract/fixtures/layout.json"
    layout.parent.mkdir(parents=True)
    layout.write_text(json.dumps({"schema": "oal.obs/2", "schema_digest": "oal.obs/2:feed"}))
    _git(tmp_path, "init", "-q", str(root))
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "fixture")
    return root


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setattr(
        fz,
        "native_module",
        lambda: {"available": True, "sha256": "0" * 64, "schema_digest": "oal.obs/2:feed"},
    )


def test_freeze_refuses_a_dirty_tree(tmp_path, native):
    root = _repo(tmp_path)
    (root / "docs/preregistration.md").write_text("edited after the freeze\n")
    with pytest.raises(fz.FreezeError, match="clean work tree"):
        fz.build_record("eval", root=root)
    (root / "docs/preregistration.md").write_text("docs/preregistration.md\n")
    (root / "untracked.txt").write_text("x")
    with pytest.raises(fz.FreezeError, match="clean work tree"):
        fz.build_record("eval", root=root)
    rec = fz.build_record("eval", root=root, allow_dirty=True)
    assert rec["frozen"] is False and rec["dirty_paths"]
    assert fz.build_record("dev", root=root)["frozen"] is False


def test_freeze_records_and_binds_the_fingerprint(tmp_path, native):
    root = _repo(tmp_path)
    runs = tmp_path / "runs"
    rec = fz.build_record("eval", root=root)
    assert rec["frozen"] and rec["work_tree_clean"]
    for k in (
        "git_revision",
        "cargo_lock_sha256",
        "uv_lock_sha256",
        "native_module_sha256",
        "schema_digest",
        "seed_registry_sha256",
        "frozen_files",
        "protocol_sha256",
        "analysis_code_digest",
        "machine",
    ):
        assert rec[k], k
    assert "experiments/program/frozen/rstar.json" in rec["frozen_files"]
    assert fz.write_freeze(runs, rec) == (runs / "freeze.json", "written")
    again = fz.build_record("eval", root=root)
    assert fz.write_freeze(runs, again)[1] == "resumed"
    assert len(json.loads((runs / "freeze.json").read_text())["resumes"]) == 1
    (root / "experiments/program/a_policies.toml").write_text("changed\n")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "change")
    with pytest.raises(fz.FreezeError, match="never resumed against a different build") as e:
        fz.write_freeze(runs, fz.build_record("eval", root=root))
    # After a new commit the refusal names the remedy. No held-out directory is
    # bound to the old freeze, so its freeze, gates and plan are moved aside together ...
    assert "No held-out run directory is bound to it" in str(e.value)
    assert "freeze.json, gates.json and plan.json together aside" in str(e.value)
    # ... but once one is bound, that freeze is final.
    bound = runs / "a" / "eval"
    bound.mkdir(parents=True)
    (bound / fz.BINDING).write_text(json.dumps({"fingerprint": rec["fingerprint"]}))
    with pytest.raises(fz.FreezeError, match=r"bound to it \(a/eval\): that freeze is final"):
        fz.write_freeze(runs, fz.build_record("eval", root=root))
    assert json.loads((runs / "freeze.json").read_text())["fingerprint"] == rec["fingerprint"]


def test_a_new_commit_after_spent_gate_retries_is_disclosed_by_the_new_freeze(tmp_path, native):
    """The entry gates crashed three times under a first evaluation freeze, so no verdict and
    no held-out row exist: a new commit is allowed, and the new freeze record discloses the
    earlier freeze (outside its fingerprint), with its revision, its gates' spent retries and
    the studies it started (none)."""
    root = _repo(tmp_path)
    runs = tmp_path / "runs"
    first = fz.build_record("eval", root=root)
    fz.write_freeze(runs, first)
    assert json.loads((runs / "freeze.json").read_text())["earlier_evaluation_freezes"] == []
    old = first["fingerprint"]
    crash = {"exit": None, "status": "crashed", "classification": "infrastructure failure"}
    lines = []
    for i in range(3):
        start = {"name": "gates", "tier": "G0-G6", "status": "started", "launch_id": f"L{i}"}
        attempt = {"classification": "crashed"}
        end = {**crash, "name": "gates", "tier": "G0-G6", "launch_id": f"L{i}"}
        lines += [start, {**end, "attempts": [attempt]}]
    lines.append({"name": "gates", "tier": "G0-G6", "status": "not run", "attempts": []})
    (runs / "steps.jsonl").write_text(
        "".join(json.dumps({**r, "freeze_fingerprint": old}) + "\n" for r in lines)
    )
    attic = runs / "attic" / "1"
    attic.mkdir(parents=True)
    (runs / "freeze.json").rename(attic / "freeze.json")
    (root / "experiments/program/a_policies.toml").write_text("the fix\n")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "fix")
    second = fz.build_record("eval", root=root)
    assert fz.write_freeze(runs, second)[1] == "written"
    written = json.loads((runs / "freeze.json").read_text())
    assert written["fingerprint"] == second["fingerprint"] != old
    (earlier,) = written["earlier_evaluation_freezes"]
    assert earlier["fingerprint"] == old and earlier["git_revision"] == first["git_revision"]
    assert earlier["gates"] == "retries spent" and earlier["gates_retries_spent"] == 3
    assert earlier["studies_started"] == [] and earlier["record"] == "attic/1/freeze.json"
    assert earlier["disclosure"].startswith("a new commit after the entry gates' retries")
    # A resume keeps the record as written.
    assert fz.write_freeze(runs, fz.build_record("eval", root=root))[1] == "resumed"
    assert json.loads((runs / "freeze.json").read_text())["earlier_evaluation_freezes"] == [earlier]


@pytest.mark.parametrize("work", ["started", "decided", "both in the attic"])
def test_a_new_freeze_never_restarts_a_program_whose_held_out_work_began(tmp_path, native, work):
    """Entry 153: once a held-out study has started, or F has decided, under an evaluation
    freeze, no new commit restarts the program. Moving freeze.json (and F's corpus) aside, as
    the refusal of another build advised, let a new freeze be written and F decide a second
    time under it. Now the new freeze is refused (exit 2) whatever was moved aside, steps file
    and decision record included, and the refusal of another build no longer advises moving
    the freeze aside; the entry gates' spent retries with nothing started still allow it."""
    root = _repo(tmp_path)
    runs = tmp_path / "runs"
    first = fz.build_record("eval", root=root)
    fz.write_freeze(runs, first)
    old = first["fingerprint"]
    gates = {"name": "gates", "status": "started", "freeze_fingerprint": old}
    lines = [gates]
    if work in ("started", "both in the attic"):
        lines.append({"name": "f", "status": "started", "freeze_fingerprint": old})
    (runs / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    if work in ("decided", "both in the attic"):
        line = {"schema": "oal.f.decision/1", "program_freeze_fingerprint": old, "passed": False}
        (runs / "f-decisions.jsonl").write_text(json.dumps(line) + "\n")
    (root / "experiments/program/a_policies.toml").write_text("another commit\n")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "next")
    second = fz.build_record("eval", root=root)
    with pytest.raises(fz.FreezeError, match="never resumed") as e:
        fz.write_freeze(runs, second)
    assert "that freeze is final" in str(e.value) and "aside" not in str(e.value)
    attic = runs / "attic" / "x"
    attic.mkdir(parents=True)
    moved = ["freeze.json"]
    if work == "both in the attic":
        moved += ["steps.jsonl", "f-decisions.jsonl"]
    for name in moved:
        (runs / name).rename(attic / name)
    with pytest.raises(fz.FreezeError, match="never restarts a program") as e:
        fz.write_freeze(runs, second)
    assert ("F decided under freeze" in str(e.value)) == (work != "started")
    assert ("f started under freeze" in str(e.value)) == (work != "decided")
    assert not (runs / "freeze.json").exists()
    # The same freeze written again (its record moved aside) is no new freeze.
    assert fz.write_freeze(runs, first)[1] == "written"


def _launch_lines(name: str, fp: str, lid: str, attempts: list, status: str = "failed") -> list:
    start = {"name": name, "status": "started", "freeze_fingerprint": fp, "launch_id": lid}
    end = {"name": name, "status": status, "freeze_fingerprint": fp, "launch_id": lid}
    return [start, {**end, "attempts": attempts}]


STOPPED = {
    "exit": 130,
    "classification": "interrupted",
    "note": "interrupted before the attempt started",
}
WINDOW = {
    "exit": 124,
    "classification": "capped",
    "note": "the window had ended before the attempt",
}
REFUSED = {"exit": 2, "classification": "refused", "peak_rss_mib_process": 1.0}
INFRA = {"exit": 1, "classification": "infrastructure failure", "peak_rss_mib_process": 1.0}


def test_a_launch_that_ran_nothing_or_was_refused_untouched_does_not_make_a_freeze_final(
    tmp_path, native
):
    """A probe found: one launch under an evaluation freeze that ran no command (stopped before
    its first attempt, or a window that had ended), or whose runner refused (exit 2) before it
    bound anything, made every later evaluation freeze impossible, so a cause only a commit can
    remove left the program stuck for ever. Such a launch is no held-out work; a refused launch
    is, once a binding, a row or (for F) a decision of that study exists anywhere under the
    runs directory, the attic and any other place included; and so is every launch that ran."""
    runs = tmp_path / "runs"
    runs.mkdir()

    def work(lines: list) -> list[str]:
        (runs / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
        return fz.held_out_work(runs, "fp-new")

    assert work(_launch_lines("a", "fp-old", "L1", [STOPPED], "interrupted")) == []
    assert work(_launch_lines("a", "fp-old", "L1", [WINDOW], "not run")) == []
    crash = {"name": "a", "status": "crashed", "launch_id": "L1", "attempts": []}
    assert work([_launch_lines("a", "fp-old", "L1", [])[0], crash]) == []
    assert work(_launch_lines("a", "fp-old", "L1", [REFUSED])) == []
    assert work(_launch_lines("a", "fp-old", "L1", [INFRA, REFUSED])) != []
    assert work(_launch_lines("a", "fp-old", "L1", [INFRA])) != []
    # A start no line closes may still run: held-out work.
    assert work(_launch_lines("a", "fp-old", "L1", [REFUSED])[:1]) != []
    # A refused launch with a trace of the study anywhere under the runs directory is final.
    lines = _launch_lines("a", "fp-old", "L1", [REFUSED]) + _launch_lines(
        "f", "fp-old", "L2", [REFUSED]
    )
    assert work(lines) == []
    traces = {
        "attic/x/a/eval/freeze-binding.json": {"experiment": "a", "fingerprint": "fp-old"},
        "old/binding.json/freeze-binding.2026.json": {"experiment": "a", "mode": "eval"},
        "elsewhere/a/eval/rows.jsonl": {"seed": 1},
        "somewhere/f-decisions.jsonl": {"program_freeze_fingerprint": "fp-old"},
    }
    for rel, doc in traces.items():
        path = runs / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc) + "\n")
        want = "f" if "decisions" in rel else "a"
        assert any(w.startswith(f"{want} started") for w in work(lines)), rel
        path.unlink()
    # A development binding of the study is no trace of held-out work.
    dev = runs / "a" / "dev" / fz.BINDING
    dev.parent.mkdir(parents=True)
    dev.write_text(json.dumps({"experiment": "a", "mode": "dev"}))
    assert work(lines) == []
    # End to end: the new commit's freeze is written and discloses the launches.
    root = _repo(tmp_path)
    first = fz.build_record("eval", root=root)
    lines = _launch_lines("a", first["fingerprint"], "L1", [REFUSED])
    lines += _launch_lines("b", first["fingerprint"], "L2", [STOPPED], "interrupted")
    (runs / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    (root / "experiments/program/a_policies.toml").write_text("the fix\n")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "fix")
    assert fz.write_freeze(runs, fz.build_record("eval", root=root))[1] == "written"
    (earlier,) = json.loads((runs / "freeze.json").read_text())["earlier_evaluation_freezes"]
    assert earlier["studies_started"] == ["a", "b"]
    assert earlier["disclosure"].startswith("a new commit after launches of held-out studies")


def test_held_out_work_moved_anywhere_under_the_runs_directory_still_counts(tmp_path, native):
    """A probe found: steps.jsonl and f-decisions.jsonl moved to runs/program/old/ (not the
    attic) let a new evaluation freeze be written, and F decide a second time. The whole runs
    directory is scanned."""
    runs = tmp_path / "runs"
    old = runs / "old" / "deeper"
    old.mkdir(parents=True)
    lines = _launch_lines("f", "fp-old", "L1", [INFRA, {**INFRA, "exit": 0}], "done")
    (old / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    rec = {"program_freeze_fingerprint": "fp-old", "passed": False}
    (old / "f-decisions.jsonl").write_text(json.dumps(rec) + "\n")
    assert fz.held_out_work(runs, "fp-new") == [
        "f started under freeze fp-old (old/deeper/steps.jsonl)",
        "F decided under freeze fp-old (old/deeper/f-decisions.jsonl)",
    ]


def test_held_out_work_under_another_name_still_counts_once(tmp_path):
    """A steps file or F decision record renamed or copied (steps.jsonl.1, steps-old.jsonl,
    f-decisions.jsonl.bak) still records held-out work, and a start or decision found in two
    copies is listed once. A development steps file (steps-dev.jsonl and its copies) and a
    .torn side record are not read."""
    runs = tmp_path / "runs"
    (runs / "old").mkdir(parents=True)
    done = [INFRA, {**INFRA, "exit": 0}]
    f_lines = _launch_lines("f", "fp-old", "L1", done, "done")
    a_lines = _launch_lines("a", "fp-old", "L2", done, "done")
    dev_lines = _launch_lines("b", "fp-dev", "L3", done, "done")

    def put(rel: str, lines: list) -> None:
        (runs / rel).write_text("".join(json.dumps(r) + "\n" for r in lines))

    put("steps.jsonl.1", f_lines)
    put("old/steps.jsonl.1", f_lines)  # the same launch, copied: listed once
    put("old/steps-old.jsonl", a_lines)
    put("steps-dev.jsonl", dev_lines)
    put("steps-dev.jsonl.1", dev_lines)
    (runs / "steps.jsonl.torn").write_text('{"schema": "oal.program.torn/1"}\nnot json\n')
    rec = {"program_freeze_fingerprint": "fp-old", "passed": False}
    put("f-decisions.jsonl.bak", [rec])
    put("old/f-decisions.jsonl.bak", [rec])
    put("f-decisions.jsonl.torn", ["not a decision"])
    assert fz.held_out_work(runs, "fp-new") == [
        "a started under freeze fp-old (old/steps-old.jsonl)",
        "f started under freeze fp-old (old/steps.jsonl.1)",
        "F decided under freeze fp-old (f-decisions.jsonl.bak)",
    ]


def test_each_copy_of_a_start_is_judged_on_its_own_end_rows(tmp_path):
    """A copy whose end row shows the launch ran nothing does not hide another copy of the same
    start that has no end row (a copy taken while the launch ran): that one is still listed."""
    runs = tmp_path / "runs"
    (runs / "attic").mkdir(parents=True)
    start, end = _launch_lines("a", "fp-old", "L1", [STOPPED], "interrupted")
    (runs / "attic" / "steps.jsonl").write_text(json.dumps(start) + "\n" + json.dumps(end) + "\n")
    (runs / "steps.jsonl.1").write_text(json.dumps(start) + "\n")
    assert fz.held_out_work(runs, "fp-new") == ["a started under freeze fp-old (steps.jsonl.1)"]


def test_ds_held_out_pilot_is_a_bound_directory_and_its_rows_are_held_out_rows(tmp_path):
    """D binds and writes its held-out pilot one level down, in d/eval/pilot (run_d.sh). An
    evaluation freeze bound only there is final, and R*'s rows there or a trainer's rows under
    its runs/ are held-out rows: no evaluation plan is written after them."""
    runs = tmp_path / "program"
    pilot = runs / "d" / "eval" / "pilot"
    pilot.mkdir(parents=True)
    (pilot / fz.BINDING).write_text(json.dumps({"fingerprint": "fp-d", "mode": "eval"}))
    remedy = fz._stale_freeze_remedy(runs, {"fingerprint": "fp-d", "created_utc": "x"})
    assert remedy.startswith("Held-out run directories are bound to it (d/eval/pilot)")
    assert "aside" not in remedy
    assert pl.held_out_rows_exist(runs) == []
    for rows in (pilot / "rstar.jsonl", pilot / "runs" / "ippo-1" / "metrics.jsonl"):
        rows.parent.mkdir(parents=True, exist_ok=True)
        rows.write_text('{"seed": 1}\n')
        assert pl.held_out_rows_exist(runs) == ["d"]
        with pytest.raises(pl.PlanError, match="held-out rows already exist for d"):
            pl.write_plan(runs, {"mode": "eval"})
        rows.unlink()


def test_the_freeze_binds_the_registration_and_its_decision_records(tmp_path, native):
    root = _repo(tmp_path)
    rec = fz.build_record("eval", root=root)
    assert set(rec["decision_records_sha256"]) == set(fz.BOUND_RECORDS)
    assert len(fz.BOUND_RECORDS) == 4 and fz.REGISTRATION in fz.BOUND_RECORDS
    for rel in fz.BOUND_RECORDS:
        assert rec["decision_records_sha256"][rel] == fz._sha(root / rel), rel
    assert rec["decision_record_sha256"] == fz.digest(rec["decision_records_sha256"])
    # An extra record (OAL_DECISION_RECORD) joins the digest under its own key.
    extra = tmp_path / "ruling.md"
    extra.write_text("ruling\n")
    more = fz.build_record("eval", root=root, decision_record=extra)
    assert more["decision_records_sha256"]["OAL_DECISION_RECORD:ruling.md"] == fz._sha(extra)
    assert more["decision_record_sha256"] != rec["decision_record_sha256"]
    # An amendment edited after the freeze changes the fingerprint: the run is not resumed.
    runs = tmp_path / "runs"
    fz.write_freeze(runs, rec)
    log = root / "docs/amendments-before-freeze.md"
    log.write_text(log.read_text() + "an entry added after the freeze\n")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "entry")
    with pytest.raises(fz.FreezeError, match="never resumed against a different build"):
        fz.write_freeze(runs, fz.build_record("eval", root=root))
    # The evaluation freeze refuses to bind a registration without all its decision records;
    # a development record says it bound none.
    _git(root, "rm", "-q", "docs/amendments-experiment-f.md")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "rm")
    with pytest.raises(fz.FreezeError, match="absent: docs/amendments-experiment-f.md"):
        fz.build_record("eval", root=root)
    dev = fz.build_record("dev", root=root)
    assert dev["decision_record_sha256"] is None
    assert dev["decision_records_sha256"]["docs/amendments-experiment-f.md"] is None


def test_freeze_refuses_a_native_schema_that_differs_from_the_layout(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    monkeypatch.setattr(fz, "native_module", lambda: {"available": True, "schema_digest": "x"})
    with pytest.raises(fz.FreezeError, match="differs from the committed layout"):
        fz.build_record("dev", root=root)


def test_archive_keeps_complete_consecutive_64_parent_blocks(tmp_path):
    d = tmp_path / "b/eval"
    d.mkdir(parents=True)
    rows = []
    for k in range(140):
        n = 1 if k == 70 else 3  # parent 210070 is partial
        rows += [{"seed": 210000 + k, "i": i} for i in range(n)]
    d.joinpath("rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + '{"seed": 2100'
    )
    rec = pl.archive(d, "b", per_parent=3)
    assert rec["complete_blocks"] == 1
    assert rec["archived_parents"] == [210000, 210063]
    assert rec["archived_rows"] == 64 * 3
    assert rec["residual_rows"] == len(rows) - 64 * 3
    assert 210070 in rec["missing_or_partial_parents"]
    archived = [json.loads(x) for x in d.joinpath("rows.archived.jsonl").read_text().splitlines()]
    assert {r["seed"] for r in archived} == set(range(210000, 210064))
    assert "no formal decision" in json.loads(d.joinpath("archive.json").read_text())["status"]


def test_run_all_dry_run_writes_nothing(tmp_path):
    env = {
        "PATH": "/usr/bin:/bin",
        "OAL_PYTHON": str(Path(__import__("sys").executable)),
        "OAL_RUNS": str(tmp_path),
        "HOME": str(tmp_path),
    }
    r = subprocess.run(
        ["bash", str(REPO / "experiments/program/run_all.sh"), "eval", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert "would write" in r.stdout and not any(tmp_path.iterdir())
    bad = subprocess.run(
        ["bash", str(REPO / "experiments/program/run_all.sh"), "eval", "--parents", "2"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad.returncode == 2


def test_a_dirty_resume_unfreezes_the_record_and_the_binding(tmp_path, native):
    """The fingerprint does not cover the dirty state: a resume from a dirty tree
    (OAL_ALLOW_DIRTY=1) keeps the fingerprint, so it must say frozen: false where the report
    reads it."""
    root = _repo(tmp_path)
    runs, run_dir = tmp_path / "runs", tmp_path / "runs/a/eval"
    clean = fz.build_record("eval", root=root)
    assert fz.bind_run(runs, clean, "a", run_dir)[1] == "bound"
    assert fz.binding(run_dir)["frozen"] is True
    (root / "notes.txt").write_text("not hashed by the freeze")
    dirty = fz.build_record("eval", root=root, allow_dirty=True)
    assert dirty["fingerprint"] == clean["fingerprint"] and dirty["frozen"] is False
    assert fz.bind_run(runs, dirty, "a", run_dir)[1] == "resumed"
    record = json.loads((runs / "freeze.json").read_text())
    assert record["frozen"] is False and record["work_tree_clean"] is False
    assert record["resumes"][-1]["frozen"] is False
    assert any("notes.txt" in p for p in record["resumes"][-1]["dirty_paths"])
    b = fz.binding(run_dir)
    assert b["frozen"] is False and b["invocations"][-1]["frozen"] is False


def test_analysis_binding_records_rows_freeze_and_code(tmp_path, native):
    root = _repo(tmp_path)
    runs, run_dir = tmp_path / "runs", tmp_path / "runs/b/eval"
    rec = fz.build_record("eval", root=root)
    fz.bind_run(runs, rec, "b", run_dir)
    (run_dir / "rows.jsonl").write_text('{"seed": 210000}\n')
    got = fz.analysis_binding(run_dir / "rows.jsonl", root=root)
    assert got["freeze_fingerprint"] == rec["fingerprint"]
    assert got["analysis_code_digest"] == rec["analysis_code_digest"]
    assert len(got["rows_sha256"]) == 64
    (tmp_path / "loose").mkdir()
    (tmp_path / "loose/rows.jsonl").write_text("{}\n")
    assert fz.analysis_binding(tmp_path / "loose/rows.jsonl")["freeze_fingerprint"] is None


def test_one_build_identity_for_every_runner(tmp_path, native):
    """The record holds the SHA-256 of every binary of the build (oal, oal-mission and C's
    oal-judgment), by the one definition D's pilot and C's analysis use too, and the frozen
    files include C's family and F's corpus configuration."""
    import hashlib

    from oal.program import freeze as fz
    from oal.rl import mixture

    root = _repo(tmp_path)
    d = tmp_path / "bin"
    d.mkdir()
    for name in fz.BINARIES:
        (d / name).write_bytes(f"bytes of {name}".encode())
    rec = fz.build_record("dev", root=root, oal_bin=d / "oal")
    want = {n: hashlib.sha256(f"bytes of {n}".encode()).hexdigest() for n in fz.BINARIES}
    assert rec["binaries_sha256"] == want == fz.build_identity(d / "oal")
    assert set(fz.BINARIES) == {"oal", "oal-mission", "oal-judgment"}
    src = mixture.ManifestSource.__init__.__code__.co_names
    assert "binary_sha256" in src  # D's build field is this definition, not its own
    for rel in ("scenarios/families/prereg-c-judgment.toml", "experiments/program/f_corpus.toml"):
        assert any(rel == f or rel.startswith(f + "/") for f in fz.FROZEN_FILES), rel


def test_the_native_module_is_identified_by_its_compiled_extension(tmp_path):
    """The package's ``__init__.py`` is the same shim in every build, so it cannot identify one:
    the freeze record, D's build fields and F's freeze all hash the compiled extension, by one
    definition, and a different build of the extension gives a different identity."""
    import hashlib

    pkg = tmp_path / "oal_engine"
    pkg.mkdir()
    init = pkg / "__init__.py"
    init.write_text("from .oal_engine import *\n")
    ext = pkg / "oal_engine.abi3.so"
    ext.write_bytes(b"build one")
    assert fz.native_extension(init) == ext
    one = fz.native_sha256(init)
    assert one == hashlib.sha256(b"build one").hexdigest()
    ext.write_bytes(b"build two")
    assert fz.native_sha256(init) != one
    ext.unlink()
    assert fz.native_sha256(init) is None


def test_the_record_and_d_hash_the_same_native_extension():
    oal_engine = pytest.importorskip("oal_engine", reason="native module not built")
    from oal.rl import pilot

    rec = fz.native_module()
    assert rec["sha256"] == fz.native_sha256(oal_engine.__file__)
    assert rec["sha256"] == pilot.module_fingerprint()["oal_engine_sha256"]
    assert rec["path"].endswith((".so", ".pyd"))


def test_the_evaluation_freeze_refuses_binaries_not_built_path_independently(
    tmp_path, native, monkeypatch
):
    """Program review F2: a build is identified by its binaries' SHA-256, which a path compiled
    in would tie to the checkout. The record names how the binaries were built, and an
    evaluation freeze refuses any build but program_build's (program_cargo_env)."""
    root = _repo(tmp_path)
    bins = tmp_path / "bin"
    bins.mkdir()
    for b in fz.BINARIES:
        (bins / b).write_text(f"built {b}")
    monkeypatch.delenv("OAL_BUILD_SCHEME", raising=False)
    with pytest.raises(fz.FreezeError, match="path-independent"):
        fz.build_record("eval", root=root, oal_bin=bins / "oal")
    monkeypatch.setenv("OAL_BUILD_SCHEME", "a plain cargo build")
    with pytest.raises(fz.FreezeError, match="path-independent"):
        fz.build_record("eval", root=root, oal_bin=bins / "oal")
    assert fz.build_record("dev", root=root, oal_bin=bins / "oal")["build_scheme"]
    monkeypatch.setenv("OAL_BUILD_SCHEME", fz.BUILD_SCHEME)
    monkeypatch.setattr(fz, "rust_toolchain", _pinned_toolchain)
    rec = fz.build_record("eval", root=root, oal_bin=bins / "oal")
    assert rec["frozen"] and rec["build_scheme"] == fz.BUILD_SCHEME
    assert set(rec["binaries_sha256"]) == set(fz.BINARIES)


def _pinned_toolchain(root=None, release="1.100.0"):
    return {
        "pinned_channel": "1.100.0",
        "rustc": {"version": f"rustc {release} (x)", "release": release, "host": "h"},
    }


def test_the_repository_pins_its_rust_toolchain():
    """Review finding: the binary pins of the frozen files reproduce only with rustc 1.100.0,
    and nothing pinned it. rust-toolchain.toml now does, with rustfmt and clippy, and the
    freeze record holds `rustc -vV` as run in the checkout."""
    import tomllib

    t = tomllib.loads((REPO / "rust-toolchain.toml").read_text())["toolchain"]
    assert t["channel"] == "1.100.0"
    assert {"rustfmt", "clippy"} <= set(t["components"])
    assert fz.pinned_channel(REPO) == "1.100.0"
    got = fz.rust_toolchain(REPO)
    assert got["pinned_channel"] == "1.100.0"
    if got["rustc"] is not None:  # rustc on PATH: rustup honours the file in the checkout
        assert got["rustc"]["release"] == "1.100.0" and got["rustc"]["commit-hash"]


def test_the_freeze_records_rustc_and_refuses_another_release_for_eval(
    tmp_path, native, monkeypatch
):
    root = _repo(tmp_path)
    bins = tmp_path / "bin"
    bins.mkdir()
    for b in fz.BINARIES:
        (bins / b).write_text(f"built {b}")
    monkeypatch.setenv("OAL_BUILD_SCHEME", fz.BUILD_SCHEME)
    monkeypatch.setattr(fz, "rust_toolchain", lambda root=None: _pinned_toolchain(root, "1.99.0"))
    with pytest.raises(fz.FreezeError, match="pinned Rust toolchain"):
        fz.build_record("eval", root=root, oal_bin=bins / "oal")
    monkeypatch.setattr(
        fz, "rust_toolchain", lambda root=None: {"pinned_channel": "1.100.0", "rustc": None}
    )
    with pytest.raises(fz.FreezeError, match="pinned Rust toolchain"):
        fz.build_record("eval", root=root, oal_bin=bins / "oal")
    # A development record keeps whatever it found, and every record holds it.
    dev = fz.build_record("dev", root=root, oal_bin=bins / "oal")
    assert dev["rust_toolchain"] == {"pinned_channel": "1.100.0", "rustc": None}
    monkeypatch.setattr(fz, "rust_toolchain", _pinned_toolchain)
    rec = fz.build_record("eval", root=root, oal_bin=bins / "oal")
    assert rec["rust_toolchain"]["rustc"]["release"] == "1.100.0"
    # The toolchain is part of the fingerprint: another compiler is another build.
    monkeypatch.setattr(
        fz, "rust_toolchain", lambda root=None: {**_pinned_toolchain(), "rustc": {"release": "x"}}
    )
    assert (
        fz.build_record("dev", root=root, oal_bin=bins / "oal")["fingerprint"] != rec["fingerprint"]
    )


def test_the_evaluation_freeze_refuses_frozen_pins_of_another_build(tmp_path, native, monkeypatch):
    """rstar.json, rstar_age.json and the E mask must name the binaries this tree builds; the
    evaluation freeze refuses each stale pin with the command that refreezes it."""
    import hashlib

    root = _repo(tmp_path)
    runs = tmp_path / "runs"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for b in fz.BINARIES:
        (bindir / b).write_text(f"build of {b}\n")
    bins = fz.build_identity(bindir / "oal")
    monkeypatch.setenv("OAL_BUILD_SCHEME", fz.BUILD_SCHEME)
    monkeypatch.setattr(
        fz, "rust_toolchain", lambda root: {"pinned_channel": "1", "rustc": {"release": "1"}}
    )
    frozen = root / "experiments/program/frozen"
    (frozen / "rstar_age.json").write_text(json.dumps({"binary": {"sha256": "0" * 64}}))
    a = runs / "a/dev"
    a.mkdir(parents=True)
    (a / "rows.jsonl").write_text(json.dumps({"seed": 10000, "binary_sha256": "0" * 64}) + "\n")
    sha = hashlib.sha256((a / "rows.jsonl").read_bytes()).hexdigest()
    (frozen / "rstar.json").write_text(json.dumps({"rows_sha256": sha}))
    _git(root, "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "pins")
    with pytest.raises(fz.FreezeError) as e:
        fz.build_record("eval", root=root, oal_bin=bindir / "oal", runs=runs)
    msg = str(e.value)
    for command in ("run_a.sh dev", "run_c.sh dev", "run_e.sh dev"):
        assert command in msg, msg
    # Pins of this build: the freeze is written.
    (frozen / "rstar_age.json").write_text(json.dumps({"binary": {"sha256": bins["oal-judgment"]}}))
    (a / "rows.jsonl").write_text(json.dumps({"seed": 10000, "binary_sha256": bins["oal"]}) + "\n")
    sha = hashlib.sha256((a / "rows.jsonl").read_bytes()).hexdigest()
    (frozen / "rstar.json").write_text(json.dumps({"rows_sha256": sha}))
    _git(root, "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "refrozen")
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    e_dev = runs / "e/dev"
    e_dev.mkdir(parents=True)
    fp = {"revision": head, "tree_dirty": False, "binary_sha256": bins["oal-mission"]}
    (e_dev / "eligibility.json").write_text(json.dumps({"fingerprint": fp}))
    rec = fz.build_record("eval", root=root, oal_bin=bindir / "oal", runs=runs)
    assert rec["frozen"] and rec["binaries_sha256"] == bins
    # A development freeze never refuses on the pins: development is where they are refrozen.
    (frozen / "rstar_age.json").write_text(json.dumps({"binary": {"sha256": "0" * 64}}))
    assert fz.build_record("dev", root=root, oal_bin=bindir / "oal", runs=runs)["mode"] == "dev"


def test_the_evaluation_freeze_refuses_until_b_convention_is_disclosed(
    tmp_path, native, monkeypatch
):
    """B's empty-prefix convention is disclosed before opening: the evaluation freeze refuses
    while B_CONVENTION_ENTRY is not set, names no entry of the log, or names an entry about
    something else. A development freeze does not need it."""
    from oal.program import report as rp

    root = _repo(tmp_path)
    assert fz.build_record("eval", root=root)["frozen"]
    for n, why in (
        (None, "names no deviation-log entry"),
        (99_999, "which is not in the log"),
        (159, "which is not about it"),
    ):
        monkeypatch.setattr(rp, "B_CONVENTION_ENTRY", n)
        with pytest.raises(fz.FreezeError, match="needs B's convention disclosed") as e:
            fz.build_record("eval", root=root)
        assert why in str(e.value)
        fz.build_record("dev", root=root)  # does not raise
