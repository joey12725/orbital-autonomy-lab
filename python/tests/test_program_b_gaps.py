"""Experiment B analysis (oal.program.b_gaps). All rows here are synthetic test fixtures."""

from __future__ import annotations

import json

import pytest

from oal.program import b_gaps as b


def row(policy, workload, relay, mode, gap, seed, success=True, reasons=(), split="dev", **kw):
    r = {
        "policy": policy,
        "workload": workload,
        "regime": relay,
        "seed": seed,
        "seed_split": split,
        "gap_minutes": float(gap),
        "deadline_mode": mode,
        "success": success,
        "failure_reasons": list(reasons),
        "required_reviews": 0,
        "missed_reviews": 0,
        "review_requests": 1,
        "duplicate_worker_min": 0.0,
        "extra_copies": 0,
    }
    r.update(kw)
    return r


def full_matrix(seeds, split="dev", fail=None):
    """Every policy, workload, relay, mode and gap for each seed. ``fail(r)`` returns failure
    reasons for a row."""
    out = []
    for s in seeds:
        for p in b.POLICIES:
            for w in b.WORKLOADS:
                for rel in b.RELAYS:
                    for m in b.MODES:
                        for g in b.GAPS:
                            r = row(p, w, rel, m, g, s, split=split)
                            reasons = fail(r) if fail else ()
                            r["success"] = not reasons
                            r["failure_reasons"] = list(reasons)
                            out.append(r)
    return out


def write(tmp_path, rows, name="rows.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_planning_rows_match_the_protocol():
    got = {(p["successes"], p["trials"], p["family_size"]): p for p in b.planning_checks()}
    assert got[(640, 640, 192)]["lower"] == pytest.approx(0.9861, abs=5e-5)
    assert got[(627, 640, 192)]["lower"] == pytest.approx(0.9509, abs=5e-5)
    assert got[(626, 640, 192)]["lower"] == pytest.approx(0.9486, abs=5e-5)
    assert got[(30, 30, 6)]["lower"] == pytest.approx(0.833, abs=5e-4)
    assert got[(627, 640, 192)]["clears_95"] and not got[(626, 640, 192)]["clears_95"]
    assert all(p["matches"] for p in got.values())
    # Closed form for k = n: (alpha / 2m) ** (1 / n).
    assert b.lower_bound(640, 640) == pytest.approx((0.05 / 384) ** (1 / 640), rel=1e-9)


def test_cells_bands_and_the_range_rule_on_640_parents():
    # One curve: 640/640 at 0 and 10, 627 at 30, 626 at 60, then 640 again: the walk stops at
    # the first failure, so 120 and 240 stay outside the range although they clear.
    k = {0: 640, 10: 640, 30: 627, 60: 626, 120: 640, 240: 640}
    rows = [
        row(
            "query_deadline",
            "light",
            "reserved",
            "fixed",
            g,
            s,
            success=i < k[g],
            reasons=() if i < k[g] else ("service_floor", "job42_deadline"),
            split="eval",
        )
        for g in b.GAPS
        for i, s in enumerate(range(210_000, 210_640))
    ]
    cells, curves = b.analyse(rows)
    assert len(cells) == 6 and len(curves) == 1
    by = {c.gap: c for c in cells}
    assert (by[30].successes, by[30].trials) == (627, 640)
    assert by[30].lower == pytest.approx(0.9509, abs=5e-5) and by[30].clears
    assert not by[60].clears
    assert curves[0].range.longest == 30.0
    assert by[120].clears and by[120].status == "not demonstrated"
    # Multiple causes per failed parent are counted under each cause.
    assert by[60].failed == 14 and by[60].multi_cause == 14
    assert by[60].reasons["service_floor"] == 14 and by[60].reasons["job42_deadline"] == 14


def test_zero_failing_means_no_demonstrated_range():
    rows = [
        row("trust", "heavy", "shared", "next_return", g, s, success=g > 0)
        for g in b.GAPS
        for s in range(200_000, 200_030)
    ]
    _, curves = b.analyse(rows)
    assert curves[0].range.longest is None


def test_completeness_detects_unpaired_parents_and_duplicates():
    rows = full_matrix(range(200_000, 200_003))
    assert b.completeness(rows).complete
    assert len(rows) == 3 * 192
    short = [
        r
        for r in rows
        if not (r["seed"] == 200_001 and r["gap_minutes"] == 240.0 and r["policy"] == "trust")
    ]
    c = b.completeness(short)
    assert not c.complete and 200_001 in c.incomplete[("light", "reserved")]
    c = b.completeness(rows + rows[:1])
    assert not c.complete and c.duplicates


def test_report_writes_every_output_and_labels_development(tmp_path):
    def fail(r):
        out = []
        if r["gap_minutes"] >= 60 and r["deadline_mode"] == "fixed":
            out.append("service_floor")
        if r["policy"] == "trust" and r["seed"] % 3 == 0:
            out.append("job42_deadline")
        return out

    rows = full_matrix(range(200_000, 200_030), fail=fail)
    path = write(tmp_path, rows)
    (tmp_path / "rows.jsonl.run.json").write_text(
        json.dumps({"placement": {"spec": "greedy_pull", "source": "default"}, "capacity": []})
    )
    s = b.report(path, tmp_path / "out")
    assert s["split"] == "dev" and s["cells"] == 192 and s["complete"]
    assert "DEVELOPMENT" in s["label"]
    assert s["placement"]["spec"] == "greedy_pull"
    for f in (
        "table_b1.csv",
        "table_b1.md",
        "table_b1.html",
        "figure_b1.svg",
        "figure_b2.svg",
        "figure_b3.svg",
        "not_licensed.txt",
        "summary.json",
    ):
        assert (tmp_path / "out" / f).stat().st_size > 0
    csv_lines = (tmp_path / "out" / "table_b1.csv").read_text().splitlines()
    assert len(csv_lines) == 193
    svg = (tmp_path / "out" / "figure_b1.svg").read_text()
    assert svg.startswith("<svg") and "DEVELOPMENT PARENTS" in svg and "95% target" in svg
    assert "maximum safe blackout duration" in (tmp_path / "out" / "not_licensed.txt").read_text()
    # Thirty parents can never clear the target at family size 192.
    assert all(r["longest_demonstrated_gap_min"] is None for r in s["ranges"])


def test_report_refuses_incomplete_or_mixed_runs(tmp_path):
    rows = full_matrix(range(200_000, 200_030))
    with pytest.raises(ValueError, match="incomplete"):
        b.report(write(tmp_path, rows[:-5], "a.jsonl"), tmp_path / "a")
    s = b.report(write(tmp_path, rows[:-5], "b.jsonl"), tmp_path / "b", allow_incomplete=True)
    assert not s["complete"]
    mixed = rows[:10] + [dict(rows[10], seed=210_000, seed_split="eval")]
    with pytest.raises(ValueError, match="mix"):
        b.report(write(tmp_path, mixed, "c.jsonl"), tmp_path / "c", allow_incomplete=True)
    stray = [dict(rows[0], seed=999)]
    with pytest.raises(ValueError, match="namespace"):
        b.report(write(tmp_path, stray, "d.jsonl"), tmp_path / "d", allow_incomplete=True)
    # Fewer parents than the split requires is refused even when paired.
    few = full_matrix(range(200_000, 200_002))
    with pytest.raises(ValueError, match="expects 30"):
        b.report(write(tmp_path, few, "e.jsonl"), tmp_path / "e")


def test_a_truncated_final_line_is_skipped(tmp_path):
    rows = full_matrix(range(200_000, 200_001))
    p = write(tmp_path, rows)
    with p.open("a") as f:
        f.write('{"policy": "tru')
    assert len(b.load_rows(p)) == len(rows)


# ----- the reporting rules on constructed counts ------------------------------------------


def curve(k_by_gap, n=640, policy="query_deadline", mode="fixed", split="eval"):
    """One policy/workload/relay/mode curve with ``k_by_gap[g]`` successes of ``n`` parents at
    each listed gap (gaps left out are untested)."""
    first = 210_000 if split == "eval" else 200_000
    rows = [
        row(
            policy,
            "light",
            "reserved",
            mode,
            g,
            first + i,
            success=i < k,
            reasons=() if i < k else ("service_floor",),
            split=split,
        )
        for g, k in k_by_gap.items()
        for i in range(n)
    ]
    cells, curves = b.analyse(rows)
    assert len(curves) == 1
    return {c.gap: c for c in cells}, curves[0].range


def statement(rng):
    return b.range_statement(rng)


def test_the_pass_count_is_627_of_640_and_matches_the_bound():
    assert (b.PASS_SUCCESSES, b.PASS_TRIALS) == (627, 640)
    assert b.PASS_TRIALS == b.EVAL_PARENTS
    assert b.lower_bound(627, 640) >= b.TARGET > b.lower_bound(626, 640)
    assert b.passes(627, 640, b.lower_bound(627, 640))
    assert not b.passes(626, 640, b.lower_bound(626, 640))
    # A cell with fewer parents never passes, even when its bound would clear.
    assert b.lower_bound(600, 600) >= b.TARGET
    assert not b.passes(600, 600, b.lower_bound(600, 600))


def test_gap_zero_failing_prints_no_demonstrated_range_even_if_later_gaps_pass():
    cells, rng = curve({0: 626, 10: 640, 30: 640, 60: 640, 120: 640, 240: 640})
    assert rng.longest is None
    assert statement(rng) == "no demonstrated range"
    assert all(c.status == "not demonstrated" for c in cells.values())
    assert cells[10].clears  # the bound clears, but the walk has already stopped


def test_a_zero_only_pass_prints_0_minutes_only():
    cells, rng = curve({0: 627, 10: 626, 30: 640, 60: 640, 120: 640, 240: 640})
    assert rng.longest == 0.0
    assert statement(rng) == "0 minutes only"
    assert cells[0].status == "demonstrated"
    assert [cells[g].status for g in (10, 30, 60, 120, 240)] == ["not demonstrated"] * 5


def test_the_walk_stops_permanently_at_the_first_failing_cell():
    cells, rng = curve({0: 640, 10: 640, 30: 627, 60: 626, 120: 640, 240: 640})
    assert rng.longest == 30.0
    assert statement(rng) == "demonstrated from 0 to 30 minutes"
    assert [cells[g].status for g in b.GAPS] == ["demonstrated"] * 3 + ["not demonstrated"] * 3
    assert "gap 60" in rng.reason and "626/640" in rng.reason
    # Every gap passing demonstrates the whole tested prefix.
    _, rng = curve({g: 640 for g in b.GAPS})
    assert rng.longest == 240.0 and statement(rng) == "demonstrated from 0 to 240 minutes"


def test_a_passing_cell_needs_all_640_parents():
    # 630 of 639 is 98.6 %, but a cell short of the 640 held-out parents never passes.
    rows_k = {0: 640, 10: 630}
    rows = []
    for g, k in rows_k.items():
        n = 640 if g == 0 else 639
        rows += [
            row("trust", "heavy", "shared", "fixed", g, 210_000 + i, success=i < k, split="eval")
            for i in range(n)
        ]
    cells, curves = b.analyse(rows)
    by = {c.gap: c for c in cells}
    assert by[10].trials == 639
    assert curves[0].range.longest == 0.0
    assert by[10].status == "not demonstrated"
    assert "fewer than 627/640" in curves[0].range.reason
    # Development parents (30 per cell) never demonstrate anything.
    _, rng = curve({g: 30 for g in b.GAPS}, n=30, split="dev")
    assert statement(rng) == "no demonstrated range"


def test_untested_gaps_are_never_classified():
    # Only 0, 10 and 60 tested: 30 lies between two demonstrated gaps but is unclassified.
    cells, rng = curve({0: 640, 10: 640, 60: 640})
    assert rng.longest == 60.0
    assert sorted(cells) == [0.0, 10.0, 60.0]
    assert all(c.status == "demonstrated" for c in cells.values())
    assert rng.classify(30) == "unclassified"
    assert rng.classify(45) == "unclassified" and rng.classify(300) == "unclassified"
    assert set(rng.status) == {0.0, 10.0, 60.0}
    # Gap zero untested: nothing is demonstrated and untested gaps stay unclassified.
    _, rng = curve({10: 640, 30: 640})
    assert rng.longest is None and statement(rng) == "no demonstrated range"
    assert rng.classify(0) == "unclassified"


def test_each_curve_is_walked_on_its_own():
    # Two curves of one policy that differ only in deadline mode get separate verdicts.
    rows = []
    for mode, k in (("fixed", {0: 640, 10: 626}), ("next_return", {0: 640, 10: 640})):
        for g, kk in k.items():
            rows += [
                row(
                    "trust", "light", "reserved", mode, g, 210_000 + i, success=i < kk, split="eval"
                )
                for i in range(640)
            ]
    _, curves = b.analyse(rows)
    got = {c.mode: statement(c.range) for c in curves}
    assert got == {"fixed": "0 minutes only", "next_return": "demonstrated from 0 to 10 minutes"}
    table = {r["deadline_mode"]: r["statement"] for r in b.ranges_table(curves)}
    assert table == got
