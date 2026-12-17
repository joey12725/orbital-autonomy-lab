"""Experiment F's disclosure boundary (docs/amendments-before-freeze.md, ruling C): the sealed
document and its nonce commitment, the model lock and the logged unsealing. No engine needed."""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path

import pytest

from oal.program import f_audit, f_seal

PLANNED = ("c_ranker", "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b")
# The frozen configuration as unsealing sees it: its file (whose SHA-256 the freeze record holds)
# and the contenders it plans. The fixture's freeze records hold this file's hash.
CONFIG_FILE = Path(__file__).resolve().parents[2] / "experiments" / "program" / "f_corpus.toml"
CFG = {"model_lock": {"contenders": list(PLANNED)}, "_path": str(CONFIG_FILE)}


def _locked(seeds=(1101, 1102, 1103)) -> dict:
    return {"status": "locked", "seeds": list(seeds)} | {
        k: {"sha256": "ab" * 32} for k in f_seal.LOCKED_FIELDS
    }


WITHDRAWN = {"status": "withdrawn", "irrevocable": True, "reason": "not trained in time"}


def _run(tmp_path: Path, doc: dict | None = None, schema: str = f_audit.FREEZE_SCHEMA) -> Path:
    d = tmp_path / "run"
    d.mkdir(parents=True)
    sealed = f_seal.write_sealed(d, doc or {"baselines": {"test": {"rule": 0.25}}})
    freeze = {
        "schema": schema,
        "sealed": sealed,
        "config": {"sha256": f_seal.file_sha256(CONFIG_FILE)},
        "model_lock": {"planned_contenders": list(PLANNED)},
    }
    (d / "freeze.json").write_text(json.dumps(freeze))
    return d


def _lock(d: Path, contenders: dict) -> dict:
    freeze = json.loads((d / "freeze.json").read_text())
    return {
        "schema": f_seal.LOCK_SCHEMA,
        "corpus": {
            "freeze_sha256": f_seal.file_sha256(d / "freeze.json"),
            "sealed_commitment": freeze["sealed"]["commitment"],
        },
        "contenders": contenders,
    }


def _all(**over) -> dict:
    return {n: WITHDRAWN for n in PLANNED} | {"qwen3.5-2b": _locked()} | over


def test_the_commitment_binds_the_contents_and_hides_them_behind_a_private_nonce(tmp_path):
    d = _run(tmp_path)
    freeze = json.loads((d / "freeze.json").read_text())
    ref = freeze["sealed"]
    assert ref["scheme"] == f_seal.COMMIT_SCHEME and len(ref["commitment"]) == 64
    assert "private" in ref["nonce"] and ref["nonce"] not in (d / f_seal.NONCE_FILE).read_text()
    assert f_seal.read_sealed(d, freeze)["baselines"] == {"test": {"rule": 0.25}}
    # Owner-only files and directory.
    assert stat.S_IMODE((d / "sealed").stat().st_mode) == 0o700
    for name in (f_seal.SEALED_FILE, f_seal.NONCE_FILE):
        assert stat.S_IMODE((d / name).stat().st_mode) == 0o600
    # The same contents sealed twice give different commitments: a small summary cannot be
    # recovered by trying candidate values against the released commitment.
    e = _run(tmp_path / "again")
    other = json.loads((e / "freeze.json").read_text())["sealed"]["commitment"]
    assert other != ref["commitment"]
    assert (e / f_seal.SEALED_FILE).read_bytes() == (d / f_seal.SEALED_FILE).read_bytes()
    body = (d / f_seal.SEALED_FILE).read_bytes().rstrip(b"\n")
    nonce = (d / f_seal.NONCE_FILE).read_text().strip()
    assert f_seal.commitment(body, nonce) == ref["commitment"]
    with pytest.raises(f_seal.SealError, match="32 bytes"):
        f_seal.commitment(body, "00" * 16)


@pytest.mark.parametrize("target", ["contents", "nonce", "commitment", "scheme"])
def test_any_change_to_the_seal_is_refused(tmp_path, target):
    d = _run(tmp_path)
    freeze = json.loads((d / "freeze.json").read_text())
    if target == "contents":
        doc = json.loads((d / f_seal.SEALED_FILE).read_text())
        doc["baselines"]["test"]["rule"] = 0.26
        (d / f_seal.SEALED_FILE).write_bytes(f_seal.canonical(doc) + b"\n")
    elif target == "nonce":
        (d / f_seal.NONCE_FILE).write_text("11" * 32 + "\n")
    elif target == "commitment":
        freeze["sealed"]["commitment"] = "0" * 64
    else:
        freeze["sealed"]["scheme"] = "oal.f.commit/0"
    with pytest.raises(f_seal.SealError):
        f_seal.read_sealed(d, freeze)


LOCK_DEFECTS = {
    "pending": ({n: WITHDRAWN for n in PLANNED[:-1]}, "pending"),
    "only C's own lock": ({"c_ranker": _locked()}, "pending"),
    "withdrawn without reason": (
        _all(c_ranker={"status": "withdrawn", "irrevocable": True}),
        "reason",
    ),
    "withdrawal revocable": (_all(c_ranker=WITHDRAWN | {"irrevocable": False}), "irrevocable"),
    "lock lacks thresholds": (
        _all(c_ranker={k: v for k, v in _locked().items() if k != "thresholds"}),
        "lacks",
    ),
    "no seeds": (_all(c_ranker={k: v for k, v in _locked().items() if k != "seeds"}), "seed"),
    "duplicate seeds": (_all(c_ranker=_locked((1, 1))), "seed"),
    "unknown status": (_all(c_ranker={"status": "pending"}), "status"),
    "unplanned contender": (_all(other=_locked()), "not planned"),
}


@pytest.mark.parametrize("defect", sorted(LOCK_DEFECTS))
def test_the_model_lock_refuses_anything_short_of_every_planned_contender(tmp_path, defect):
    d = _run(tmp_path)
    contenders, why = LOCK_DEFECTS[defect]
    freeze = json.loads((d / "freeze.json").read_text())
    sha = f_seal.file_sha256(d / "freeze.json")
    assert f_seal.lock_problems(_lock(d, _all()), freeze, sha, CFG) == []
    problems = f_seal.lock_problems(_lock(d, contenders), freeze, sha, CFG)
    assert problems and any(why in p for p in problems), problems
    (d / f_seal.LOCK_FILE).write_text(json.dumps(_lock(d, contenders)))
    with pytest.raises(f_seal.SealError, match="unsealing refused"):
        f_seal.unseal(d, CFG, command="baselines")
    assert not (d / f_seal.UNSEAL_LOG).exists()


def test_the_lock_is_bound_to_its_freeze_and_planned_contenders_come_from_the_record(tmp_path):
    d = _run(tmp_path)
    freeze = json.loads((d / "freeze.json").read_text())
    lock = _lock(d, _all())
    assert f_seal.lock_problems(lock, freeze, "0" * 64, CFG) == [
        "the model lock names another freeze record"
    ]
    lock["corpus"]["sealed_commitment"] = "0" * 64
    sha = f_seal.file_sha256(d / "freeze.json")
    assert "another sealed commitment" in f_seal.lock_problems(lock, freeze, sha, CFG)[0]
    assert f_seal.lock_problems(None, freeze, sha, CFG)[0].startswith("no model lock")
    for bad in ({}, {"model_lock": {"contenders": ["a", "a"]}}):
        with pytest.raises(f_seal.SealError, match="distinct"):
            f_seal.planned_contenders(bad)
    # The freeze record's contenders decide, whatever a configuration plans: a configuration
    # that drops the Qwen sizes neither opens C's lock alone nor agrees with the record.
    only_c = {"c_ranker": _locked()}
    fewer = {"model_lock": {"contenders": ["c_ranker"]}}
    assert any("pending" in p for p in f_seal.lock_problems(_lock(d, only_c), freeze, sha))
    problems = f_seal.lock_problems(_lock(d, only_c), freeze, sha, fewer)
    assert "the configuration plans other contenders than the freeze record" in problems
    assert any("pending" in p for p in problems)
    for bad in ([], ["a", "a"], None):
        rec = dict(freeze, model_lock={"planned_contenders": bad})
        with pytest.raises(f_seal.SealError, match="releases no"):
            f_seal.frozen_contenders(rec)
        assert f_seal.lock_problems(_lock(d, _all()), rec, sha) == [
            "the freeze record releases no distinct planned contenders"
        ]
    from oal.program import f_corpus as F

    # The frozen configuration plans the ranker and every Qwen size the kit can train.
    planned = f_seal.planned_contenders(F.load_config())
    configs = sorted(p.stem for p in (F.REPO / "jobs" / "lambda" / "configs").glob("*.json"))
    assert planned[0] == "c_ranker" and sorted(planned[1:]) == configs


def test_unsealing_is_logged_and_fixes_the_lock(tmp_path):
    d = _run(tmp_path)
    (d / f_seal.LOCK_FILE).write_text(json.dumps(_lock(d, _all())))
    doc, lock = f_seal.unseal(d, CFG, command="baselines", detail={"note": "display"})
    assert doc["baselines"] == {"test": {"rule": 0.25}} and lock["contenders"]["c_ranker"]
    log = d / f_seal.UNSEAL_LOG
    (entry,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert entry["command"] == "baselines" and entry["note"] == "display"
    assert entry["lock_sha256"] == f_seal.file_sha256(d / f_seal.LOCK_FILE)
    assert entry["config_sha256"] == f_seal.file_sha256(CONFIG_FILE)
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    # Scoring needs a locked contender.
    with pytest.raises(f_seal.SealError, match="not a locked contender"):
        f_seal.unseal(d, CFG, command="score", model="c_ranker")
    f_seal.unseal(d, CFG, command="score", model="qwen3.5-2b")
    assert len(log.read_text().splitlines()) == 2
    # A withdrawal cannot be revoked once values were seen: any other lock is refused.
    revised = _all(c_ranker=_locked())
    (d / f_seal.LOCK_FILE).write_text(json.dumps(_lock(d, revised)))
    with pytest.raises(f_seal.SealError, match="first unsealing"):
        f_seal.unseal(d, CFG, command="baselines")
    assert len(log.read_text().splitlines()) == 2


def test_an_unsealing_after_a_log_line_cut_short_by_a_crash_is_logged_whole(tmp_path):
    """A crash while an unsealing was logged leaves the log's last line cut short (the report
    skips it). The next unsealing removes it before logging its own line, so its scoring is
    logged and read."""
    from oal.program import report as rp

    d = _run(tmp_path)
    (d / f_seal.LOCK_FILE).write_text(json.dumps(_lock(d, _all())))
    f_seal.unseal(d, CFG, command="baselines")
    log = d / f_seal.UNSEAL_LOG
    with log.open("a") as fh:
        fh.write('{"command": "score", "commitm')
    f_seal.unseal(d, CFG, command="score", model="qwen3.5-2b")
    entries = [json.loads(x) for x in log.read_text().splitlines()]
    assert [e["command"] for e in entries] == ["baselines", "score"]
    assert rp.read_rows(log) == entries and rp.f_scored(d, "qwen3.5-2b")


def test_an_older_freeze_schema_is_never_unsealed(tmp_path):
    d = _run(tmp_path, schema="oal.f.freeze/2")
    (d / f_seal.LOCK_FILE).write_text(json.dumps(_lock(d, _all())))
    with pytest.raises(f_seal.SealError, match="freeze/3"):
        f_seal.unseal(d, CFG, command="baselines")
    assert f_audit.FREEZE_SCHEMA == "oal.f.freeze/3"


def test_unsealing_refuses_any_configuration_but_the_frozen_one(tmp_path):
    """The configuration's file must hash to the freeze record's `config.sha256`;
    a copy that differs in any byte (here only the scoring seed) is refused and nothing is
    logged, as is a record without a configuration hash."""
    d = _run(tmp_path)
    (d / f_seal.LOCK_FILE).write_text(json.dumps(_lock(d, _all())))
    other = tmp_path / "other.toml"
    other.write_text(CONFIG_FILE.read_text().replace("seed = 20261214", "seed = 1"))
    for cfg in (CFG | {"_path": str(other)}, {k: v for k, v in CFG.items() if k != "_path"}):
        with pytest.raises(f_seal.SealError, match="frozen configuration only"):
            f_seal.unseal(d, cfg, command="baselines")
    freeze = json.loads((d / "freeze.json").read_text())
    del freeze["config"]
    (d / "freeze.json").write_text(json.dumps(freeze))
    with pytest.raises(f_seal.SealError, match="no configuration hash"):
        f_seal.unseal(d, CFG, command="baselines")
    assert not (d / f_seal.UNSEAL_LOG).exists()


def test_an_edited_list_of_planned_contenders_opens_nothing(tmp_path):
    """The planned contenders are released in freeze.json, an unrestricted file: a record
    edited to plan one Qwen size alone, with a lock that settles only that size, is refused by
    the lock and by unsealing, because the frozen configuration (whose hash the record holds and
    unsealing verifies) plans the full list."""
    d = _run(tmp_path)
    freeze = json.loads((d / "freeze.json").read_text())
    freeze["model_lock"]["planned_contenders"] = ["qwen3.5-2b"]
    (d / "freeze.json").write_text(json.dumps(freeze))
    alone = {"qwen3.5-2b": _locked()}
    sha = f_seal.file_sha256(d / "freeze.json")
    assert f_seal.lock_problems(_lock(d, alone), freeze, sha) == []  # the record alone agrees
    why = "planned contenders are not the frozen configuration's"
    with pytest.raises(f_seal.SealError, match=why):
        f_seal.write_lock(d, alone, cfg=CFG)
    (d / f_seal.LOCK_FILE).write_text(json.dumps(_lock(d, alone)))
    with pytest.raises(f_seal.SealError, match=why):
        f_seal.unseal(d, CFG, command="baselines")
    assert not (d / f_seal.UNSEAL_LOG).exists()
    assert f_seal.contender_plan_problems(freeze, CFG)
    freeze["model_lock"]["planned_contenders"] = list(PLANNED)
    assert f_seal.contender_plan_problems(freeze, CFG) == []


def test_a_refused_withdrawal_names_the_keys_it_needs(tmp_path):
    d = _run(tmp_path)
    freeze = json.loads((d / "freeze.json").read_text())
    sha = f_seal.file_sha256(d / "freeze.json")
    plain = {"status": "withdrawn", "reason": "no GPU rental"}
    problems = f_seal.lock_problems(_lock(d, _all(c_ranker=plain)), freeze, sha, CFG)
    assert any('"irrevocable": true' in p and '"reason"' in p for p in problems), problems


def test_a_sealed_copy_of_the_released_record_binds_every_released_field(tmp_path):
    """The sealed builder seals the released record with the decision
    (`f_seal.RELEASED_KEY`): `read_sealed` refuses a freeze record any field of which differs
    from that copy, and names the field, never its value."""
    d = tmp_path / "run"
    d.mkdir()
    released = {
        "schema": f_audit.FREEZE_SCHEMA,
        "status": "not_frozen",
        "reasons": ["leakage checks [3] did not pass"],
        "checks": {"leakage": {"3": {"name": "c3", "status": "fail"}}},
        "config": {"sha256": f_seal.file_sha256(CONFIG_FILE)},
        "model_lock": {"planned_contenders": list(PLANNED)},
    }
    sealed = {"baselines": {}, f_seal.RELEASED_KEY: f_seal.released_view(released)}
    freeze = released | {"sealed": f_seal.write_sealed(d, sealed)}
    assert f_seal.read_sealed(d, freeze)["baselines"] == {}
    for edit, field in (
        (lambda f: f["checks"]["leakage"]["3"].update(status="pass"), "checks.leakage.3.status"),
        (lambda f: f.update(status="frozen"), "status"),
        (lambda f: f.update(reasons=[]), "reasons"),
        (lambda f: f.update(tier="full"), "tier"),
        (lambda f: f.pop("config"), "config"),
    ):
        doc = json.loads(json.dumps(freeze))
        edit(doc)
        with pytest.raises(f_seal.SealError, match=rf"\['{field}'\]"):
            f_seal.read_sealed(d, doc)
        assert f_seal.released_differences(sealed[f_seal.RELEASED_KEY], doc) == [field]
    # The model lock is never bound to an edited record.
    doc = json.loads(json.dumps(freeze))
    doc["status"] = "frozen"
    (d / "freeze.json").write_text(json.dumps(doc))
    with pytest.raises(f_seal.SealError, match=r"differs from the decision sealed with it"):
        f_seal.write_lock(d, _all(), cfg=CFG)
    assert not (d / f_seal.LOCK_FILE).exists()
    (d / "freeze.json").write_text(json.dumps(freeze))
    assert f_seal.write_lock(d, _all(), cfg=CFG).exists()


FULL_RUN = Path(__file__).resolve().parent / "data" / "program_full_run_files.txt"


def test_the_release_list_names_every_file_of_a_full_run():
    """One list (`f_seal.RELEASE_LIST`) says of every path under runs/program whether a
    releaser may publish it or must hold it back while the joint lock is pending, and why.
    Every file of a full development run and of an evaluation rehearsal (all six studies, the
    model lock, the unsealing and the answers) is in it, and what the review of the release
    surfaces names is held back."""
    paths = [
        line for line in FULL_RUN.read_text().splitlines() if line and not line.startswith("#")
    ]
    assert len(paths) > 500
    unlisted = [p for p in paths if f_seal.release_status(p) is None]
    assert unlisted == []
    held = {
        "f/eval/exports/qwen/train.jsonl",
        "f/eval/exports/qwen/dev.jsonl",
        "f/eval/exports/train/rows.jsonl",
        "f/eval/dryrun/predictions-a.jsonl",
        "f/eval/dryrun.json",
        "f/eval/parents.json",
        "f/eval/rows.jsonl",
        "f/eval/ledger.jsonl",
        "f/eval/tensors.npz",
        "f/eval/run_sealed.json",
        "f/eval/assembly-a/qwen/test.jsonl",
        "f/eval/sealed/nonce",
        "f/eval/sealed/sealed.json",
        "f/eval/model_lock.json",
        "f/eval/answers/c_ranker.jsonl",
        "c/eval/analysis.json",
        "c/eval/learner_lock.json",
        "c/eval/models/ranker_full_sN.pt",
        "d/eval/pilot/runs/ippo-N/checkpoints/latest.pt",
        "d/eval/pilot/runs/ippo-N/train.log",
        "contenders.json",
    }
    for p in held:
        assert p in paths, p
        status, why, _ = f_seal.release_status(p)
        assert status == f_seal.HOLD and why, p
    for p in ("report.html", "c/eval/report.md", "f/eval/freeze.json", "steps.jsonl"):
        assert f_seal.release_status(p)[0] == f_seal.RELEASE, p
    # Files F adds: its program decision record and C's admission record are releasable.
    for p in ("f-decisions.jsonl", "f/eval/c_admission.json"):
        assert f_seal.release_status(p)[0] == f_seal.RELEASE, p
    # Files the launcher adds: the one-writer lock and the heartbeats (launch.py).
    from oal.program import launch

    steps = Path("steps.jsonl")
    beat = launch.heartbeat_path(steps, "0123abcd")
    for p in (launch.lock_path(steps), beat, beat.with_suffix(".4242.tmp")):
        assert f_seal.release_status(p.as_posix())[0] == f_seal.RELEASE, p
    assert f_seal.release_status("f/eval/unknown.json") is None
    assert f_seal.release_status("c/eval/unknown.json") is None
    # The records the report reads beside the studies, the profile's and the placement screen's
    # included, are in the list and releasable.
    from oal.program import report

    for p in report.PROGRAM_RECORDS:
        assert f_seal.release_status(p) is not None, p
        assert f_seal.release_status(p)[0] == f_seal.RELEASE, p
    for p in ("profile/profile.json", "profile/profile.md", "placement/analysis.json"):
        assert p in paths, p


def test_the_report_holds_back_exactly_what_the_release_list_holds_back():
    """One list: the report's held-back patterns are F's release list's, read from it, in its
    order, with its reasons."""
    from oal.program import report

    held = [(p, w) for p, s, w in f_seal.RELEASE_LIST if s == f_seal.HOLD]
    assert list(report.HELD_BACK) == held
    page = report._release_section([])
    for p, w in held:
        assert f"<li><code>{p}</code>: {w.replace(chr(39), '&#x27;')}</li>" in page, p


def test_the_holdback_command_prints_the_list_and_flags_an_unlisted_file(tmp_path, capsys):
    assert f_seal.main(["holdback"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == len(f_seal.RELEASE_LIST)
    assert all(line.split("\t")[0] in (f_seal.RELEASE, f_seal.HOLD) for line in out)
    runs = tmp_path / "program"
    for rel in ("report.html", "f/eval/exports/qwen/dev.jsonl", "c/eval/analysis.json"):
        (runs / rel).parent.mkdir(parents=True, exist_ok=True)
        (runs / rel).write_text("{}")
    assert f_seal.main(["holdback", "--runs", str(runs)]) == 0
    out = capsys.readouterr().out
    assert f"{f_seal.HOLD}\tf/eval/exports/qwen/dev.jsonl" in out
    assert f"{f_seal.RELEASE}\treport.html" in out
    (runs / "f" / "eval" / "stray.txt").write_text("")
    assert f_seal.main(["holdback", "--runs", str(runs)]) == 3
    assert "not listed\tf/eval/stray.txt" in capsys.readouterr().out
    assert f_seal.main(["holdback", "--runs", str(tmp_path / "missing")]) == 2


def test_releasable_files_with_this_machines_paths_are_listed_and_published_scrubbed(
    tmp_path, capsys, monkeypatch
):
    """A rehearsal found 383 of 658 releasable files holding the home directory (freeze
    records, steps, timings, trace headers). holdback --runs lists them; release writes every
    releasable file, and only those, into a new directory with the runs root and the home
    directory replaced by fixed placeholders, and refuses, writing nothing, when a held-back
    file would be copied."""
    home = tmp_path / "home" / "someone"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CARGO_TARGET_DIR", str(home / "oal" / "target"))
    runs = tmp_path / "srv" / "runs" / "program"
    files = {
        "freeze.json": json.dumps({"oal_bin": f"{home}/oal/target/release/oal"}),
        "steps.jsonl": json.dumps({"out": f"{runs}/a/eval"}) + "\n",
        "a/eval/traces/failure/manifest.toml": (
            f'scenario = "{home}/oal/scenarios/families/x.toml"\n'
        ),
        "report.html": "<p>no path</p>",
        "f/eval/rows.jsonl": json.dumps({"p": str(home)}) + "\n",  # held back
    }
    for rel, text in files.items():
        (runs / rel).parent.mkdir(parents=True, exist_ok=True)
        (runs / rel).write_text(text)
    assert f_seal.main(["holdback", "--runs", str(runs)]) == 0
    out = capsys.readouterr()
    flagged = [x.split("\t")[1] for x in out.out.splitlines() if x.startswith("releasable, holds")]
    assert flagged == ["a/eval/traces/failure/manifest.toml", "freeze.json", "steps.jsonl"]
    assert '"releasable_with_paths": 3' in out.err
    new = tmp_path / "publish"
    assert f_seal.main(["release", "--runs", str(runs), "--out", str(new)]) == 0
    got = {p.relative_to(new).as_posix() for p in new.rglob("*") if p.is_file()}
    assert got == set(files) - {"f/eval/rows.jsonl"} | {f_seal.SCRUB_RECORD}
    for rel in got:
        text = (new / rel).read_text()
        assert str(home) not in text and str(runs.parent) not in text, rel
    assert json.loads((new / "freeze.json").read_text())["oal_bin"] == "<target>/release/oal"
    assert (new / "a/eval/traces/failure/manifest.toml").read_text() == (
        'scenario = "<checkout>/scenarios/families/x.toml"\n'
    )
    assert json.loads((new / "steps.jsonl").read_text())["out"] == "<runs-root>/program/a/eval"
    assert (new / "report.html").read_text() == files["report.html"]
    # Refused, nothing written: a directory that is not new, a releasable path linking to a
    # held-back file, a file the list does not name.
    assert f_seal.main(["release", "--runs", str(runs), "--out", str(new)]) == 2
    (runs / "a/eval/rows.jsonl").symlink_to(runs / "f/eval/rows.jsonl")
    again = tmp_path / "publish2"
    assert f_seal.main(["release", "--runs", str(runs), "--out", str(again)]) == 2
    assert "a held-back file would be copied" in capsys.readouterr().err
    assert not again.exists()
    (runs / "a/eval/rows.jsonl").unlink()
    (runs / "f/eval/stray.txt").write_text("")
    assert f_seal.main(["release", "--runs", str(runs), "--out", str(again)]) == 2
    assert not again.exists()


def _machine(tmp_path: Path, monkeypatch) -> tuple[Path, Path, dict[str, str]]:
    """A home directory with a checkout, an interpreter's environment and a cargo target outside
    the runs root, a run whose records name them, and this machine's host name."""
    import socket

    home = tmp_path / "home" / "someone"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.setattr(socket, "gethostname", lambda: "box-seventeen")
    p = {
        "checkout": f"{home}/projects/lab",
        "venv": f"{home}/projects/lab/python/.venv",
        "target": f"{home}/build/target",
    }
    runs = tmp_path / "srv" / "runs" / "program"
    native = f"{p['target']}/program-pyext/92bb/oal_engine/oal_engine.abi3.so"
    files = {
        # The run's records name the freeze it ran under, the interpreter and the native module.
        "freeze.json": json.dumps(
            {
                "native_module": {"path": native},
                "frozen_files": {"scenarios/families/prereg-c-judgment.toml": "ab"},
            }
        ),
        "gates.json": json.dumps(
            {
                "freeze": f"{home}/elsewhere/runs/program/freeze.json",
                "python": f"{p['venv']}/bin/python",
                "native_module_path": native,
                "gates": {"G1": {"command": f"{p['venv']}/bin/python -m pytest"}},
            }
        ),
        # A manifest names a scenario in the checkout, JSON-escaped.
        "c/eval/manifest.json": '{"family_path": "'
        + f"{p['checkout']}/scenarios/families/prereg-c-judgment.toml".replace("/", "\\/")
        + '", "fleet": "'
        + f"{p['checkout']}/experiments/fleet"
        + '"}',
        # A figure links a trace by URL, inside HTML.
        "b/eval/report/figure_b1.svg": f'<svg><a href="file://{runs}/b/eval/t%20a.json">'
        f"{p['target']}/release/oal</a></svg>",
        "a/eval/rows.jsonl.run.json": json.dumps(
            {"oal_engine": f"{p['target']}/program-pyext/92bb/oal_engine"}
        ),
        # A record written before the run directory was moved names its files there.
        "b/eval/report/summary.json": json.dumps(
            {"figures": [f"{home}/moved/program/b/eval/report/figure_b1.svg"]}
        ),
        "report.html": "<p>no path</p>",
    }
    for rel, text in files.items():
        (runs / rel).parent.mkdir(parents=True, exist_ok=True)
        (runs / rel).write_text(text)
    return home, runs, p


def test_release_replaces_the_checkout_interpreter_and_target_the_records_name(
    tmp_path, monkeypatch
):
    """The copy kept every path below the home directory outside the runs root
    ('<home>/.../src/experiments/fleet', the interpreter's environment, the cargo target).
    The markers now come from this process and from the run's records (another shell may
    release later), most specific first, in each form a file may hold them; nothing of the
    home directory, the login name or the host name is left."""
    home, runs, _p = _machine(tmp_path, monkeypatch)
    new = tmp_path / "publish"
    assert f_seal.main(["release", "--runs", str(runs), "--out", str(new)]) == 0
    gates = json.loads((new / "gates.json").read_text())
    assert gates["python"] == "<python-env>/bin/python"
    assert gates["freeze"] == "<runs-root>/program/freeze.json"
    assert gates["native_module_path"] == (
        "<target>/program-pyext/92bb/oal_engine/oal_engine.abi3.so"
    )
    man = json.loads((new / "c/eval/manifest.json").read_text())
    assert man == {
        "family_path": "<checkout>/scenarios/families/prereg-c-judgment.toml",
        "fleet": "<checkout>/experiments/fleet",
    }
    assert json.loads((new / "b/eval/report/summary.json").read_text()) == {
        "figures": ["<runs-root>/program/b/eval/report/figure_b1.svg"]
    }
    svg = (new / "b/eval/report/figure_b1.svg").read_text()
    assert svg == (
        '<svg><a href="file://&lt;runs-root&gt;/program/b/eval/t%20a.json">'
        "&lt;target&gt;/release/oal</a></svg>"
    )
    for f in new.rglob("*"):
        if f.is_file():
            data = f.read_bytes()
            for bad in (str(home), "someone", "box-seventeen", "<home>/", "&lt;home&gt;/"):
                assert bad.encode() not in data, (f, bad)


@pytest.mark.parametrize(
    "rel, data, found",
    [
        # A private remainder no marker covers.
        ("a/eval/x.json", '{"log": "HOME/notes/run.log"}', "<home>/notes/run.log"),
        # URL-quoted with its separators.
        ("a/eval/x.json", '{"u": "file:%2F%2FHOME%2Fnotes"}', "<home>/notes"),
        # HTML-escaped in markdown (not scrubbed as markup).
        ("c/eval/report.md", "see &lt;home&gt;/notes", "<home>/notes"),
        # The login name as a path component of another directory.
        ("a/eval/x.json", '{"p": "/srv/someone/data"}', "/srv/someone/data"),
        # The host name, whatever its case.
        ("c/eval/report.md", '"host": "Box-Seventeen"', "Box-Seventeen"),
        # The shell's spellings of the home directory, as a typed command holds them.
        ("checklist/build.json", '{"command": "bash ~/notes/run.sh"}', "~/notes/run.sh"),
        ("checklist/build.json", '{"command": "DIR=$HOME/notes run.sh"}', "$HOME/notes"),
        ("checklist/build.json", '{"command": "ls ~someone/notes"}', "~someone/notes"),
        # Inside a compressed file: a zip member and a gzip stream.
        ("placement/t.npz", b"zip", "<home>/x"),
        ("a/eval/traces/t.json.gz", b"gzip", "<home>/x"),
    ],
)
def test_release_refuses_while_anything_of_this_machine_remains(
    tmp_path, monkeypatch, capsys, rel, data, found
):
    """Whatever the scrub leaves of the home directory (a '<home>/' remainder), the login name
    as a path component or the host name, in plain text, JSON, URL or HTML form or inside a
    compressed file, is listed by holdback, and release refuses, writing nothing, naming the
    file and the path."""
    import gzip
    import io
    import zipfile

    home, runs, _p = _machine(tmp_path, monkeypatch)
    if data == b"zip":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("meta.npy", f"{home}/x".encode())
        blob = buf.getvalue()
    elif data == b"gzip":
        blob = gzip.compress(f"{home}/x".encode())
    else:
        # HOME stands for the home directory; the shell's $HOME stays as written.
        blob = re.sub(r"(?<!\$)HOME", str(home), data).encode()
    (runs / rel).parent.mkdir(parents=True, exist_ok=True)
    (runs / rel).write_bytes(blob)
    assert f_seal.main(["holdback", "--runs", str(runs)]) == 0
    listed = [x for x in capsys.readouterr().out.splitlines() if x.startswith("remains")]
    assert listed and all(x.split("\t")[1].startswith(rel) for x in listed), listed
    assert any(found in x or found.replace("<home>", str(home)) in x for x in listed), listed
    new = tmp_path / "publish"
    assert f_seal.main(["release", "--runs", str(runs), "--out", str(new)]) == 2
    err = capsys.readouterr().err
    assert "remain after the scrub" in err and rel in err, err
    assert not new.exists()
    (runs / rel).unlink()
    assert f_seal.main(["release", "--runs", str(runs), "--out", str(new)]) == 0


def test_holdback_warns_of_the_login_name_as_a_word_outside_a_path(tmp_path, monkeypatch, capsys):
    """The login name as a whole word outside a path (in prose, a JSON value) is no refusal:
    holdback prints a warning for each releasable text file that holds it, and release still
    writes the copy. Inside a path, inside a longer word or in a compressed file it is not
    warned of."""
    import gzip

    _home, runs, _p = _machine(tmp_path, monkeypatch)
    (runs / "c/eval/report.md").write_text("Run by Someone; rerun by someone-else; see someones.\n")
    (runs / "a/eval/x.json").write_text('{"home": "~someone", "who": "someone"}')
    (runs / "a/eval/traces").mkdir(parents=True)
    (runs / "a/eval/traces/t.json.gz").write_bytes(gzip.compress(b"by someone"))
    assert f_seal.main(["holdback", "--runs", str(runs)]) == 0
    out, err = capsys.readouterr()
    warned = [x for x in out.splitlines() if x.startswith("warning, names the login")]
    assert warned == [
        "warning, names the login\ta/eval/x.json: the login name as a word: someone",
        "warning, names the login\tc/eval/report.md: the login name as a word: Someone",
    ]
    assert not [x for x in out.splitlines() if x.startswith("remains")]
    assert '"login_name_warnings": 2' in err
    assert "warning: 2 places in releasable text files name the login name" in err
    assert f_seal.main(["release", "--runs", str(runs), "--out", str(tmp_path / "pub")]) == 0


def test_release_records_each_altered_file_with_its_original_and_published_hash(
    tmp_path, monkeypatch
):
    """The scrub changes hashed records (freeze, gates, F's record, C's manifest), so the
    hashes the report states no longer match the published bytes. The copy carries
    RELEASE_SCRUB.json: each altered file with the SHA-256 of its original bytes (what the
    report and the records state) and of its published bytes, and the placeholders used."""
    import hashlib

    _home, runs, _p = _machine(tmp_path, monkeypatch)
    new = tmp_path / "publish"
    assert f_seal.main(["release", "--runs", str(runs), "--out", str(new)]) == 0
    rec = json.loads((new / f_seal.SCRUB_RECORD).read_text())
    assert rec["schema"] == f_seal.SCRUB_SCHEMA
    by = {f["path"]: f for f in rec["files"]}
    assert "report.html" not in by  # unchanged files are not listed
    assert set(by) == {
        "freeze.json",
        "gates.json",
        "c/eval/manifest.json",
        "b/eval/report/figure_b1.svg",
        "b/eval/report/summary.json",
        "a/eval/rows.jsonl.run.json",
    }
    for rel, f in by.items():
        assert f["original_sha256"] == hashlib.sha256((runs / rel).read_bytes()).hexdigest()
        assert f["published_sha256"] == hashlib.sha256((new / rel).read_bytes()).hexdigest()
        assert f["original_sha256"] != f["published_sha256"]
    assert set(by["gates.json"]["placeholders"]) == {"<runs-root>", "<python-env>", "<target>"}
    assert set(rec["placeholders"]) == {
        "<runs-root>",
        "<checkout>",
        "<python-env>",
        "<target>",
    }
    # A run directory holding a file of that name is refused: the copy writes its own.
    (runs / f_seal.SCRUB_RECORD).write_text("{}")
    assert f_seal.main(["release", "--runs", str(runs), "--out", str(tmp_path / "p2")]) == 2


def test_no_writer_records_the_host_or_the_login_name():
    """A writer recorded platform.node() in C's released report. No module under
    python/oal and no program script asks for the host name or the login name; a record that
    needs the machine keeps the CPU model and the thread count. Only the release scrub
    (f_seal) reads them, to refuse a copy that still holds them."""
    import re

    root = Path(__file__).resolve().parents[2]
    asks = re.compile(
        r"platform\.node\(|platform\.uname\(|os\.uname\(|gethostname|getfqdn|getpass|getlogin"
        r"|getpwuid|\$\{?(USER|LOGNAME|HOSTNAME)\b|\$\(hostname|`hostname`|\bwhoami\b"
        r"|environ(\.get\(|\[)\s*[\"'](USER|LOGNAME|HOSTNAME)[\"']"
    )
    files = [
        *(root / "python" / "oal").rglob("*.py"),
        *(root / "experiments" / "program").rglob("*"),
    ]
    found = [
        f"{f.relative_to(root)}:{n}"
        for f in files
        if f.is_file() and f.suffix in (".py", ".sh", "") and f.name != "f_seal.py"
        for n, line in enumerate(f.read_text(errors="replace").splitlines(), 1)
        if asks.search(line)
    ]
    assert found == []


def test_the_report_says_its_hashes_are_of_the_original_bytes(tmp_path):
    """The report's provenance says that the hashes it states refer to the original
    bytes and points to the copy's record of the scrubbed files."""
    import re

    from oal.program import report

    html = report.build_report(tmp_path / "program")[0]
    prov = re.sub(r"<[^>]+>", "", html.split("<section id=provenance>")[1])
    assert "every SHA-256 this report states is of the original bytes" in prov
    assert f"{f_seal.SCRUB_RECORD} in the published copy" in prov


def test_the_readmes_say_what_release_replaces_and_that_stated_hashes_are_original():
    """The release, as the READMEs and entry 183 describe them: every placeholder, the
    refusal while anything of this machine remains, and the record that maps each stated hash
    (of the original bytes) to the published file."""
    import re

    root = Path(__file__).resolve().parents[2]
    program = re.sub(r"\s+", " ", (root / "experiments/program/README.md").read_text())
    for ph in f_seal.PLACEHOLDERS:
        assert f"`{ph}`" in program, ph
    assert f"`{f_seal.SCRUB_RECORD}`" in program
    assert "Every hash the report and the records state is of the original bytes" in program
    assert "`remains after the scrub`" in program
    top = re.sub(r"\s+", " ", (root / "README.md").read_text())
    assert f"`{f_seal.SCRUB_RECORD}`" in top
    assert "the hashes the report and the records state are of the original bytes" in top
    entry = next(
        ln
        for ln in (root / "docs/amendments-before-freeze.md").read_text().splitlines()
        if ln.startswith("| 183 |")
    )
    assert f"`{f_seal.SCRUB_RECORD}`" in entry and "the host name" in entry


def test_attic_development_runs_are_held_back_and_its_superseded_records_released():
    for p in (
        "attic/a-dev.20261217T113649Z/rows.jsonl",
        "attic/c-dev.20261217T113649Z/analysis.json",
        "attic/rehearsal-fc.20261217T124557Z/f/rows.jsonl",
        "attic/a-dev.20261217T113649Z/traces/t.bin",
    ):
        assert f_seal.release_status(p)[0] == f_seal.HOLD, p
    for p in ("attic/20261216T0000Z/freeze.json", "attic/x/gates.json", "attic/x/plan.json"):
        assert f_seal.release_status(p)[0] == f_seal.RELEASE, p
