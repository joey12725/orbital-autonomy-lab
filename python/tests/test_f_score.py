"""Experiment F scoring on a small synthetic corpus (no engine needed): answers are keyed by
example ID and training seed, an absent (row, seed) answer is a missing primary prediction that
blocks the verdict, and the four-baseline table stays sealed for every subcommand that prints
it, on every profile, until the model lock and a logged unsealing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from oal.program import f_score

ACTIONS = ("run_local", {"offer": {"to": 1}}, "defer")
SEEDS = (0, 1, 2)
CFG = {"scoring": {"draws": 500, "seed": 20261214}}


def _row(parent: int, decision: int, split: str, i: int) -> dict:
    """Three actions; O = {i % 3} (decisive), the rule picks (i + 1) % 3 (rule-out), and the
    teacher's target is the single optimal ID."""
    best, rule = i % 3, (i + 1) % 3
    share = {c: (0.9 if c == best else 0.5 - 0.1 * c) for c in range(3)}
    return {
        "parent": str(parent),
        "episode": 0,
        "decision": decision,
        "teacher": "fork-v1",
        "stratum": "A1",
        "family": "prereg_a1",
        "target": best,
        "local": {"candidates": [{"id": c, "action": ACTIONS[c]} for c in range(3)]},
        "fork": {
            "rule_action": rule,
            "label": {"optimal": [best], "decided_by": "share", "bytes_excess": 0},
            "audit": {"split": split, "salt_changed_episode": False},
            "candidates": [
                {"id": c, "violation": [0, 0, 0, 0], "share": [share[c]] * 4, "receipt": [0.5] * 4}
                for c in range(3)
            ],
        },
    }


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, list[f_score.Row]]:
    """Train rows first, then dev, test (12 parents, 2 rows each) and the hardware holdout:
    the order in which a test-only answers file used to crash the per-seed summaries."""
    rows, i = [], 0
    layout = [("train", 6, 1), ("dev", 4, 1), ("test", 12, 2), ("holdout-hardware", 4, 1)]
    parent = 100
    for split, parents, per_parent in layout:
        for _ in range(parents):
            for d in range(per_parent):
                rows.append(_row(parent, d, split, i))
                i += 1
            parent += 1
    d = tmp_path / "run"
    d.mkdir()
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "run.json").write_text(json.dumps({"profile": "development", "tier": "smoke"}))
    return d, f_score.load_rows(d)


def _answers(path: Path, lines: list[dict]) -> dict:
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return f_score.read_answers(path)


def _oracle_lines(rows, seeds=SEEDS, skip=lambda r, s: False) -> list[dict]:
    return [
        {"example_id": r.example_id, "answer": r.target, "seed": s}
        for r in rows
        for s in seeds
        if not skip(r, s)
    ]


def test_complete_oracle_answers_reach_the_verdict(corpus, tmp_path):
    d, rows = corpus
    res = f_score.score_answers(d, _answers(tmp_path / "a.jsonl", _oracle_lines(rows)), "m", CFG)
    assert res["better_than_rule_on_decisive_offline_test_choices"], res["reasons"]
    assert res["seeds"] == ["0", "1", "2"]
    assert set(res["seed_summaries_decisive_test"]) == {"0", "1", "2"}


def test_an_absent_seed_answer_is_a_missing_primary_prediction(corpus, tmp_path):
    """corpus-01: a decisive test row with seeds 1 and 2 absent from the file (not null) must
    count as missing and withhold the verdict, exactly as explicit nulls do."""
    d, rows = corpus
    victim = next(r for r in rows if r.split == "test" and r.decisive)
    lines = _oracle_lines(rows, skip=lambda r, s: r is victim and s != 0)
    ans = _answers(tmp_path / "a.jsonl", lines)
    # Seeds inferred from the file, then given as on the command line.
    for seeds in (None, SEEDS):
        args = (d, ans, "m", CFG) if seeds is None else (d, ans, "m", CFG, seeds)
        res = f_score.score_answers(*args)
        cell = res["table"]["test"]["all"]["m"]
        assert cell["missing"] == pytest.approx(2 / 3)
        assert not res["better_than_rule_on_decisive_offline_test_choices"]
        assert any("2 test predictions (row, seed) missing" in x for x in res["reasons"])

    # A seed the frozen configuration expects but the file never mentions is missing everywhere.
    lines = _oracle_lines(rows, seeds=(0, 1))
    res = f_score.score_answers(d, _answers(tmp_path / "a.jsonl", lines), "m", CFG, SEEDS)
    assert not res["better_than_rule_on_decisive_offline_test_choices"]
    assert res["seed_summaries_decisive_test"]["2"]["missing"] > 0
    assert res["seed_summaries_decisive_test"]["0"]["missing"] == 0

    # An answer under a seed that was not declared is refused, not silently dropped.
    with pytest.raises(ValueError, match="not in the expected seeds"):
        f_score.score_answers(
            d, _answers(tmp_path / "a.jsonl", _oracle_lines(rows)), "m", CFG, (0, 1)
        )


def test_test_only_answers_and_seed_gaps_are_charged_to_their_own_seed(corpus, tmp_path):
    """corpus-01: per-seed results are keyed by seed and row, so a test-only answers file
    scores (the other splits show as missing) and seed 2's wrong answer is charged to seed 2
    even when that row has no seed-1 answer."""
    d, rows = corpus
    test = [r for r in rows if r.split == "test"]
    res = f_score.score_answers(d, _answers(tmp_path / "a.jsonl", _oracle_lines(test)), "m", CFG)
    assert res["better_than_rule_on_decisive_offline_test_choices"], res["reasons"]
    assert res["table"]["dev"]["all"]["m"]["missing"] == 4
    assert all(s["set"] == 1.0 for s in res["seed_summaries_decisive_test"].values())

    victim = next(r for r in test if r.decisive)
    wrong = next(c for c in victim.menu if c not in victim.optimal)
    lines = _oracle_lines(rows, skip=lambda r, s: r is victim and s == 1)
    for x in lines:
        if x["example_id"] == victim.example_id and x["seed"] == 2:
            x["answer"] = wrong
    res = f_score.score_answers(d, _answers(tmp_path / "a.jsonl", lines), "m", CFG, SEEDS)
    seeds = res["seed_summaries_decisive_test"]
    n = seeds["0"]["rows"]
    assert seeds["0"]["set"] == 1.0 and seeds["0"]["missing"] == 0
    assert seeds["1"]["missing"] == 1 and seeds["1"]["set"] == pytest.approx((n - 1) / n)
    assert seeds["2"]["missing"] == 0 and seeds["2"]["set"] == pytest.approx((n - 1) / n)


def _freeze_and_seal(d: Path, profile: str, config: Path | None = None) -> dict:
    """A released freeze record of schema /3 over this corpus, its baseline table sealed, frozen
    with `config` (default: the frozen configuration) and its planned contenders."""
    from oal.program import f_audit, f_seal
    from oal.program import f_corpus as F

    cfg = F.load_config(config or F.CONFIG)
    sealed = f_seal.write_sealed(
        d, {"baselines": json.loads(json.dumps(f_score.baseline_table(d)))}
    )
    doc = {
        "schema": f_audit.FREEZE_SCHEMA,
        "profile": profile,
        "tier": "smoke",
        "sealed": sealed,
        "config": {"path": "experiments/program/f_corpus.toml", "sha256": F.config_sha256(cfg)},
        "model_lock": {"planned_contenders": list(f_seal.planned_contenders(cfg))},
    }
    (d / "freeze.json").write_text(json.dumps(doc))
    return doc


def _config_variant(tmp_path: Path, name: str, old: str, new: str) -> Path:
    from oal.program import f_corpus as F

    text = F.CONFIG.read_text()
    assert old in text
    path = tmp_path / name
    path.write_text(text.replace(old, new))
    return path


def _contenders(model: str = "qwen3.5-0.8b", seeds=(0, 1, 2)) -> dict:
    from oal.program import f_corpus as F
    from oal.program import f_seal

    out = {}
    for name in f_seal.planned_contenders(F.load_config()):
        out[name] = {"status": "withdrawn", "irrevocable": True, "reason": "not trained"}
    out[model] = {"status": "locked", "seeds": list(seeds)} | {
        k: {"sha256": "ab" * 32} for k in f_seal.LOCKED_FIELDS
    }
    return out


@pytest.mark.parametrize("profile", ["development", "production"])
def test_sealed_values_need_unseal_the_model_lock_and_a_logged_unsealing(corpus, tmp_path, profile):
    """Ruling C, on every profile: `score` and `baselines` show sealed values, so both refuse
    without --unseal and without a complete model lock; a granted unsealing is logged first,
    scores only a locked contender with its declared seeds, refuses unknown examples, and
    a tampered seal or a lock changed after the first unsealing is refused."""
    from oal.program import f_seal

    d, rows = corpus
    _freeze_and_seal(d, profile)
    model = "qwen3.5-0.8b"
    answers = tmp_path / "a.jsonl"
    _answers(answers, _oracle_lines(rows))
    out = tmp_path / "out.json"
    log = d / f_seal.UNSEAL_LOG
    score = ["score", str(d), str(answers), "--model", model, "--out", str(out)]
    assert f_score.main(score) == 2
    assert f_score.main(["baselines", str(d), "--out", str(out)]) == 2
    # --unseal alone is not enough: no lock yet.
    assert f_score.main([*score, "--unseal"]) == 2
    assert f_score.main(["baselines", str(d), "--unseal", "--out", str(out)]) == 2
    assert not out.exists() and not log.exists()

    lock = f_seal.write_lock(d, _contenders(model))
    with pytest.raises(f_seal.SealError, match="written once"):
        f_seal.write_lock(d, _contenders(model))
    assert f_score.main([*score, "--unseal", "--seeds", "0,1"]) == 2  # not the declared set
    assert f_score.main([*score[:4], "c_ranker", *score[5:], "--unseal"]) == 2  # withdrawn
    assert not out.exists()
    assert f_score.main([*score, "--unseal", "--seeds", "0,1,2"]) == 0
    doc = json.loads(out.read_text())
    assert set(f_score.BASELINES) < set(doc["table"]["test"]["decisive"])
    assert doc["declared_seeds"] == [0, 1, 2] and len(doc["sealed_commitment"]) == 64
    (rec,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert rec["command"] == "score" and rec["model"] == model
    assert rec["answers_sha256"] == f_score._file_sha256(answers)
    assert rec["lock_sha256"] == f_seal.file_sha256(lock)
    assert f_score.main(["baselines", str(d), "--unseal", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["sealed_commitment"] == doc["sealed_commitment"]
    assert [json.loads(x)["command"] for x in log.read_text().splitlines()] == [
        "score",
        "baselines",
    ]
    # A second answer for one (example, seed) is refused before any unsealing. An answer for an
    # example outside the corpus is refused too, but only after a logged unsealing: whether an
    # example is in the corpus is sealed.
    good = answers.read_text()
    answers.write_text(good + json.dumps(json.loads(good.splitlines()[0])) + "\n")
    assert f_score.main([*score, "--unseal"]) == 2
    assert len(log.read_text().splitlines()) == 2
    answers.write_text(good + json.dumps({"example_id": "nowhere", "answer": 0, "seed": 0}) + "\n")
    assert f_score.main([*score, "--unseal"]) == 2
    assert len(log.read_text().splitlines()) == 3
    answers.write_text(good)
    # A lock edited after the first unsealing is refused, even if complete.
    edited = json.loads(lock.read_text())
    edited["contenders"][model]["seeds"] = [0, 1]
    lock.write_text(json.dumps(edited))
    assert f_score.main(["baselines", str(d), "--unseal", "--out", str(out)]) == 2
    edited["contenders"][model]["seeds"] = [0, 1, 2]
    lock.write_text(json.dumps(edited, indent=2, sort_keys=True) + "\n")
    assert f_score.main(["baselines", str(d), "--unseal", "--out", str(out)]) == 0
    # A tampered sealed document is refused.
    sealed = d / f_seal.SEALED_FILE
    tampered = json.loads(sealed.read_text())
    tampered["baselines"]["tampered"] = True
    sealed.write_text(json.dumps(tampered))
    assert f_score.main(["baselines", str(d), "--unseal", "--out", str(out)]) == 2


def test_score_writes_its_full_result_bound_to_the_freeze_lock_and_its_unsealing(corpus, tmp_path):
    """`score` writes RUN_DIR/scores/<model>.json, whatever --out says: the full result with the
    hashes of the freeze record, the model lock, the configuration, the commitment and the
    answers, and the SHA-256 of its own unsealing-log line. A refused scoring writes nothing."""
    import hashlib

    from oal.program import f_seal

    d, rows = corpus
    _freeze_and_seal(d, "production")
    model = "qwen3.5-0.8b"
    answers = tmp_path / "a.jsonl"
    _answers(answers, _oracle_lines(rows))
    path = f_score.score_path(d, model)
    lock = f_seal.write_lock(d, _contenders(model))
    assert f_score.main(["score", str(d), str(answers), "--model", model, "--unseal"]) == 0
    doc = json.loads(path.read_text())
    assert doc["schema"] == f_score.SCORE_SCHEMA and doc["model"] == model
    assert doc["decisive_test_advantage"]["draws"] > 0 and doc["declared_seeds"] == [0, 1, 2]
    line = (d / f_seal.UNSEAL_LOG).read_bytes().splitlines()[-1]
    rec = json.loads(line)
    b = doc["binding"]
    assert b["unsealing_entry_sha256"] == hashlib.sha256(line).hexdigest()
    assert b["freeze_sha256"] == f_seal.file_sha256(d / "freeze.json") == rec["freeze_sha256"]
    assert b["lock_sha256"] == f_seal.file_sha256(lock)
    assert b["answers_sha256"] == f_score._file_sha256(answers)
    assert b["commitment"] == doc["sealed_commitment"] and b["unsealed_utc"] == rec["unsealed_utc"]
    assert (path.stat().st_mode & 0o777) == 0o600
    # A scoring refused after its unsealing (an unknown example) leaves the earlier file alone.
    before = path.read_bytes()
    bad = answers.read_text() + json.dumps({"example_id": "nowhere", "answer": 0, "seed": 0})
    answers.write_text(bad + "\n")
    assert f_score.main(["score", str(d), str(answers), "--model", model, "--unseal"]) == 2
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        f_score.score_path(d, "../x")


def test_the_seed_list_is_parsed_exactly():
    assert f_score.parse_seeds("1101, 1102,1103") == (1101, 1102, 1103)
    assert f_score.parse_seeds("a,b") == ("a", "b")
    for bad in ("", "1,1"):
        with pytest.raises(ValueError):
            f_score.parse_seeds(bad)


def test_sealed_values_use_the_frozen_configuration_only(corpus, tmp_path, capsys):
    """Unsealing takes the planned contenders from the freeze record and the
    scoring draws and seed from the frozen configuration: a configuration that plans only
    C's ranker, or that changes the bootstrap seed, is refused before anything is shown or
    logged, and every granted unsealing logs the configuration's hash."""
    from oal.program import f_corpus as F
    from oal.program import f_seal

    d, rows = corpus
    _freeze_and_seal(d, "production")
    log = d / f_seal.UNSEAL_LOG
    out = tmp_path / "out.json"
    only_c = _config_variant(
        tmp_path,
        "only_c.toml",
        'contenders = ["c_ranker", "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b"]',
        'contenders = ["c_ranker"]',
    )
    other_seed = _config_variant(tmp_path, "seed.toml", "seed = 20261214", "seed = 1")
    # C's lock alone, written against the freeze record (every Qwen size pending).
    contenders = {"c_ranker": _contenders("c_ranker")["c_ranker"]}
    lock = {
        "schema": f_seal.LOCK_SCHEMA,
        "corpus": {
            "freeze_sha256": f_seal.file_sha256(d / "freeze.json"),
            "sealed_commitment": json.loads((d / "freeze.json").read_text())["sealed"][
                "commitment"
            ],
        },
        "contenders": contenders,
    }
    (d / f_seal.LOCK_FILE).write_text(json.dumps(lock))
    base = ["baselines", str(d), "--unseal", "--out", str(out)]
    capsys.readouterr()
    assert f_score.main([*base, "--config", str(only_c)]) == 2
    err = capsys.readouterr().err
    assert "frozen configuration only" in err and "pending" in err
    assert f_score.main(base) == 2  # the frozen configuration: three contenders pending
    assert "qwen3.5-4b is pending" in capsys.readouterr().err
    with pytest.raises(f_seal.SealError, match="pending"):
        f_seal.write_lock(d, contenders, out=tmp_path / "lock.json")
    assert not out.exists() and not log.exists()

    # A complete lock opens the corpus under the frozen configuration only.
    (d / f_seal.LOCK_FILE).unlink()
    f_seal.write_lock(d, _contenders("qwen3.5-2b"))
    answers = tmp_path / "a.jsonl"
    _answers(answers, _oracle_lines(rows))
    score = ["score", str(d), str(answers), "--model", "qwen3.5-2b", "--unseal"]
    for cfg in (other_seed, only_c):
        assert f_score.main([*score, "--out", str(out), "--config", str(cfg)]) == 2
        assert f_score.main([*base, "--config", str(cfg)]) == 2
    assert not out.exists() and not log.exists()
    assert f_score.main([*score, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["decisive_test_advantage"]["draws"] == 50000
    (entry,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert entry["config_sha256"] == F.config_sha256(F.load_config())
    # A record that releases no planned contenders opens nothing.
    freeze = json.loads((d / "freeze.json").read_text())
    del freeze["model_lock"]
    assert f_seal.lock_problems(json.loads((d / f_seal.LOCK_FILE).read_text()), freeze, "0") == [
        "the freeze record releases no distinct planned contenders"
    ]


def test_corpus_membership_stays_sealed_before_a_logged_unsealing(corpus, tmp_path, capsys):
    """Before the model lock, `score` answers the same refusal whether or not an
    example is in the corpus (a test row versus an invented ID), and logs nothing."""
    from oal.program import f_seal

    d, rows = corpus
    _freeze_and_seal(d, "production")
    test_row = next(r for r in rows if r.split == "test")
    errs = []
    for eid in (test_row.example_id, test_row.example_id + "x"):
        answers = tmp_path / "a.jsonl"
        answers.write_text(json.dumps({"example_id": eid, "answer": 0, "seed": 0}) + "\n")
        capsys.readouterr()
        rc = f_score.main(["score", str(d), str(answers), "--model", "qwen3.5-2b", "--unseal"])
        errs.append((rc, capsys.readouterr().err))
    assert errs[0] == errs[1] and errs[0][0] == 2, errs
    assert "corpus" not in errs[0][1]
    assert not (d / f_seal.UNSEAL_LOG).exists()
