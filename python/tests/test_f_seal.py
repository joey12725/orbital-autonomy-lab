"""Experiment F's disclosure boundary (docs/amendments-before-freeze.md, ruling C): the sealed
document and its nonce commitment, the model lock and the logged unsealing. No engine needed."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from oal.program import f_audit, f_seal

PLANNED = ("c_ranker", "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b")
CFG = {"model_lock": {"contenders": list(PLANNED)}}


def _locked(seeds=(1101, 1102, 1103)) -> dict:
    return {"status": "locked", "seeds": list(seeds)} | {
        k: {"sha256": "ab" * 32} for k in f_seal.LOCKED_FIELDS
    }


WITHDRAWN = {"status": "withdrawn", "irrevocable": True, "reason": "not trained in time"}


def _run(tmp_path: Path, doc: dict | None = None, schema: str = f_audit.FREEZE_SCHEMA) -> Path:
    d = tmp_path / "run"
    d.mkdir(parents=True)
    sealed = f_seal.write_sealed(d, doc or {"baselines": {"test": {"rule": 0.25}}})
    (d / "freeze.json").write_text(json.dumps({"schema": schema, "sealed": sealed}))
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


def test_the_lock_is_bound_to_its_freeze_and_planned_contenders_come_from_the_config(tmp_path):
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


def test_an_older_freeze_schema_is_never_unsealed(tmp_path):
    d = _run(tmp_path, schema="oal.f.freeze/2")
    (d / f_seal.LOCK_FILE).write_text(json.dumps(_lock(d, _all())))
    with pytest.raises(f_seal.SealError, match="freeze/3"):
        f_seal.unseal(d, CFG, command="baselines")
    assert f_audit.FREEZE_SCHEMA == "oal.f.freeze/3"
