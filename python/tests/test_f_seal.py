"""Experiment F's disclosure boundary (docs/amendments-before-freeze.md, ruling C): the sealed
document and its nonce commitment, the model lock and the logged unsealing. No engine needed."""

from __future__ import annotations

import json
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
