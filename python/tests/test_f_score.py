"""Experiment F scoring on a small synthetic corpus (no engine needed): answers are keyed by
example ID and training seed, an absent (row, seed) answer is a missing primary prediction that
blocks the verdict, and the four-baseline table stays sealed on a production corpus for every
subcommand that prints it."""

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


def test_production_tables_are_sealed_for_every_subcommand_that_prints_them(corpus, tmp_path):
    """corpus-03: `score` prints all four baselines, so on a production corpus it refuses
    without --unseal, like `baselines`, and every unsealing is logged."""
    d, _ = corpus
    (d / "run.json").write_text(json.dumps({"profile": "production", "tier": "full"}))
    answers = tmp_path / "empty.jsonl"
    answers.write_text("")
    out = tmp_path / "out.json"
    log = d / "sealed" / "unsealed.jsonl"
    score = ["score", str(d), str(answers), "--model", "m", "--seeds", "0,1,2", "--out", str(out)]
    assert f_score.main(score) == 2
    assert f_score.main(["baselines", str(d), "--out", str(out)]) == 2
    assert not out.exists() and not log.exists()

    assert f_score.main([*score, "--unseal"]) == 0
    doc = json.loads(out.read_text())
    assert set(f_score.BASELINES) < set(doc["table"]["test"]["decisive"])
    (rec,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert rec["command"] == "score" and rec["model"] == "m"
    assert rec["answers_sha256"] == f_score._file_sha256(answers)
    assert f_score.main(["baselines", str(d), "--unseal", "--out", str(out)]) == 0
    assert [json.loads(x)["command"] for x in log.read_text().splitlines()] == [
        "score",
        "baselines",
    ]

    # A development corpus is not sealed.
    (d / "run.json").write_text(json.dumps({"profile": "development", "tier": "smoke"}))
    assert f_score.main(score) == 0


def test_the_seed_list_is_parsed_exactly():
    assert f_score.parse_seeds("1101, 1102,1103") == (1101, 1102, 1103)
    assert f_score.parse_seeds("a,b") == ("a", "b")
    for bad in ("", "1,1"):
        with pytest.raises(ValueError):
            f_score.parse_seeds(bad)
