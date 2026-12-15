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


def _freeze_and_seal(d: Path, profile: str) -> dict:
    """A released freeze record of schema /3 over this corpus, its baseline table sealed."""
    from oal.program import f_audit, f_seal

    sealed = f_seal.write_sealed(
        d, {"baselines": json.loads(json.dumps(f_score.baseline_table(d)))}
    )
    doc = {"schema": f_audit.FREEZE_SCHEMA, "profile": profile, "tier": "smoke", "sealed": sealed}
    (d / "freeze.json").write_text(json.dumps(doc))
    return doc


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
    # An answer for an example outside the corpus, or a second answer for one (example, seed),
    # is refused before any unsealing.
    good = answers.read_text()
    for extra in (
        {"example_id": "nowhere", "answer": 0, "seed": 0},
        json.loads(good.splitlines()[0]),
    ):
        answers.write_text(good + json.dumps(extra) + "\n")
        assert f_score.main([*score, "--unseal"]) == 2
    assert len(log.read_text().splitlines()) == 2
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


def test_the_seed_list_is_parsed_exactly():
    assert f_score.parse_seeds("1101, 1102,1103") == (1101, 1102, 1103)
    assert f_score.parse_seeds("a,b") == ("a", "b")
    for bad in ("", "1,1"):
        with pytest.raises(ValueError):
            f_score.parse_seeds(bad)
