"""Demonstration schema, whole-parent splits, hashes, statistics and rejection."""

from __future__ import annotations

import json

import pytest
from qwen_helpers import demo_row

from oal.qwen import dataset
from oal.qwen.dataset import HoldoutSpec, build, load_split, split_of, validate_row, write


def _rows(rows):
    return list(enumerate(rows, start=1))


def _defer(i):
    est = dict.fromkeys(("finish", "staged", "slack", "info_age"))
    return {
        "id": i,
        "action": "defer",
        "estimate": est | {"energy_uj": 0, "displaces_local": False},
    }


def test_valid_row_passes():
    assert validate_row(demo_row()) == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"schema": 2}, "schema must be 1"),
        ({"teacher": "gpt"}, "teacher must be"),
        ({"teacher": "rule/"}, "teacher must be"),
        ({"weight": 0}, "weight must be"),
        ({"weight": True}, "weight must be"),
        ({"target": 7}, "target is not a menu id"),
        ({"target": "1"}, "target is not a menu id"),
        ({"parent": "a:b"}, "parent must be"),
        ({"parent": None}, "parent must be"),
        ({"extra": 1}, "unknown keys"),
        ({"family": ""}, "family must be"),
    ],
)
def test_invalid_fields_are_reported(change, reason):
    errors = validate_row(demo_row(**change))
    assert any(reason in e for e in errors), errors


def test_forbidden_keys_and_menu_limits_in_record_are_rejected():
    row = demo_row()
    row["local"]["peers"][1]["node_id"] = 12
    assert any("forbidden keys" in e for e in validate_row(row))
    row = demo_row()
    row["local"]["candidates"] = [_defer(i) for i in range(9)]
    row["target"] = 0
    assert any("more than 8" in e for e in validate_row(row))
    row = demo_row()
    row["local"]["candidates"][2]["id"] = 8
    assert any("below 8" in e for e in validate_row(row))
    missing = demo_row()
    del missing["weight"]
    assert any("missing keys" in e for e in validate_row(missing))


def test_menu_ids_must_be_engine_indices_and_abstention_is_explicit():
    # crates/oal-contract: candidate id equals its index; a reply is applied as an index.
    row = demo_row(target=5)
    row["local"]["candidates"][0]["id"] = 5
    errors = validate_row(row)
    assert any("must equal their index" in e for e in errors), errors
    row = demo_row()
    row["local"]["candidates"][0]["id"], row["local"]["candidates"][1]["id"] = 1, 0
    assert any("must equal their index" in e for e in validate_row(row))
    errors = validate_row(demo_row(target=-1))
    assert any("abstain" in e for e in errors), errors


def test_split_is_by_parent_hash_and_roughly_70_15_15():
    counts = {"train": 0, "dev": 0, "test": 0}
    for i in range(4000):
        counts[split_of(f"parent-{i}")] += 1
    assert abs(counts["train"] / 4000 - 0.70) < 0.03
    assert abs(counts["dev"] / 4000 - 0.15) < 0.03
    assert abs(counts["test"] / 4000 - 0.15) < 0.03
    assert split_of("parent-1") == split_of("parent-1")


def test_whole_parents_stay_together_and_holdouts_take_whole_parents():
    rows = []
    for p in range(40):
        for d in range(3):
            fam = "hw-mix-b" if (p == 5 and d == 2) else None
            r = demo_row(f"p{p}", d)
            if fam:
                r["family"] = fam
            rows.append(r)
    built = build(_rows(rows), holdout=HoldoutSpec({"mix-b": ["hw-mix-b"]}), max_length=10_000)
    where = {}
    for split, exs in built.splits.items():
        for e in exs:
            where.setdefault(e.parent, set()).add(split)
    assert all(len(s) == 1 for s in where.values())
    assert where["p5"] == {"holdout-mix-b"}
    assert len(built.splits["holdout-mix-b"]) == 3
    assert not built.rejections


def test_parent_in_two_holdouts_is_rejected():
    a = demo_row("p1", 0, family="fa")
    b = demo_row("p1", 1, family="fb")
    built = build(_rows([a, b]), holdout=HoldoutSpec({"a": ["fa"], "b": ["fb"]}), max_length=10_000)
    assert len(built.rejections) == 2
    assert all("several holdouts" in r.reason for r in built.rejections)


def test_teacher_rows_on_test_parents_are_rejected():
    test_parent = next(f"q{i}" for i in range(1000) if split_of(f"q{i}") == "test")
    train_parent = next(f"q{i}" for i in range(1000) if split_of(f"q{i}") == "train")
    rows = [demo_row(test_parent, teacher="astra"), demo_row(train_parent, teacher="astra")]
    built = build(_rows(rows), max_length=10_000)
    assert [r.reason for r in built.rejections] == ["teacher astra on test parent"]
    assert len(built.splits["train"]) == 1


def test_oversized_and_duplicate_rows_are_rejected_not_truncated():
    rows = [demo_row("p1", 0), demo_row("p1", 0), demo_row("p2", 0)]
    big = demo_row("p3", 0)
    big["local"]["history"] = [
        {"at": 1_000_000 * i, "kind": "advert", "peer": 1, "job": None} for i in range(40)
    ]
    rows.append(big)
    limit = dataset.byte_length(demo_row()) + 10
    built = build(_rows(rows), max_length=limit)
    reasons = {r.line: r.reason for r in built.rejections}
    assert reasons[2] == "duplicate of line 1"
    assert reasons[4].startswith("oversized:") and f"> {limit} (utf8_bytes)" in reasons[4]
    accepted = built.accepted()
    assert len(accepted) == 2
    assert all(e.row["local"] == demo_row()["local"] for e in accepted)


def test_invalid_json_line_is_reported(tmp_path):
    path = tmp_path / "raw.jsonl"
    path.write_text(json.dumps(demo_row()) + "\n{not json\n")
    built = build(dataset.read_jsonl(path), max_length=10_000)
    assert built.rejections[0].line == 2 and built.rejections[0].reason.startswith("invalid JSON")


def test_hashes_statistics_and_verified_reload(tmp_path):
    rows = [demo_row(f"p{i}", 0) for i in range(30)]
    rows[3]["local"]["candidates"].append(_defer(3))
    built = build(_rows(rows), max_length=10_000)
    again = build(_rows(rows), max_length=10_000)
    assert built.dataset_sha256() == again.dataset_sha256()
    assert built.split_sha256() == again.split_sha256()
    held = build(_rows(rows), holdout=HoldoutSpec({"x": ["none"]}), max_length=10_000)
    assert held.dataset_sha256() == built.dataset_sha256()
    assert held.split_sha256() != built.split_sha256()
    swapped = rows[1:] + rows[:1]
    assert build(_rows(swapped), max_length=10_000).dataset_sha256() != built.dataset_sha256()

    report = write(built, tmp_path / "data")
    stats = report["statistics"]
    total = sum(s["rows"] for s in stats["splits"].values())
    assert total == 30
    assert sum(sum(s["target_action"].values()) for s in stats["splits"].values()) == 30
    assert sum(s["menu_size"].get("4", 0) for s in stats["splits"].values()) == 1
    train = stats["splits"]["train"]
    assert sum(b["rows"] for b in train["length_buckets"].values()) == train["rows"]

    rows_back = load_split(tmp_path / "data", "train")
    assert len(rows_back) == train["rows"]
    assert all("_example_id" in r for r in rows_back)
    with open(tmp_path / "data" / "train.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="does not match report"):
        load_split(tmp_path / "data", "train")
