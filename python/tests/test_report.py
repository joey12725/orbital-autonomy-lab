"""Results loading and the static HTML report. All rows here are illustrative."""

import json
import re
from html.parser import HTMLParser

import numpy as np
import pytest

from oal.report import (
    REQUIRED,
    ReportOptions,
    ResultsError,
    from_rows,
    load_results,
    render_report,
)
from oal.report.__main__ import main as report_main
from oal.report.svg import nice_ticks

POLICIES = {
    "local-only": 0.40,
    "static": 0.45,
    "edf-pull": 0.55,
    "ranker": 0.58,
    "gpt-6-luna": 0.57,
}


def base_row(policy, regime, seed, share, **extra):
    row = {
        "policy": policy,
        "scenario_family": "split",
        "regime": regime,
        "seed": seed,
        "split_share": share,
        "on_time_share": min(1.0, share + 0.1),
        "offered_value": 24,
        "decisions": 40,
        "fallbacks": 2,
        "hard_violations": 0,
        "digest": f"{policy}-{regime}-{seed}",
        "evidence": "illustrative",
        "policy_revision": f"{policy}@r1",
    }
    row.update(extra)
    return row


def synthetic_rows(n_seeds=12, with_views=True):
    rng = np.random.default_rng(0)
    rows = []
    for regime in ("stressed", "ample"):
        for seed in range(n_seeds):
            common = rng.normal(0, 0.05)
            for p, mean in POLICIES.items():
                share = float(np.clip(mean + common + rng.normal(0, 0.02), 0, 1))
                extra = {}
                if with_views:
                    hosted = p.startswith("gpt-")
                    extra = {
                        "hosted": hosted,
                        "eligible": None if hosted else p != "ranker" or seed % 2 == 0,
                        "satellite_hours": 6.0,
                        "interventions": int(rng.integers(0, 2)),
                        "missed_reviews": int(p == "local-only" and seed % 4 == 0),
                        "time_to_recovery_s": None if seed % 5 == 0 else 600.0 + seed,
                        "unresolved": int(seed % 6 == 0),
                        "fault_type": "stall" if seed % 2 else "stale-sensor",
                        "traffic": regime,
                        "cost_retransmit_bytes": 1000 + seed,
                    }
                    if not hosted:
                        extra["energy_j_per_sat_hour"] = {
                            "local-only": 0.0,
                            "static": 0.1,
                            "edf-pull": 0.5,
                            "ranker": 4.0,
                        }[p]
                        extra["memory_mb"] = 8.0
                    extra["p99_latency_ms"] = 900.0 if hosted else 2.0
                for gap in (0, 10, 30, 60):
                    ok = bool(rng.uniform() < mean + 0.45 - gap / 200)
                    r = base_row(p, regime, seed, share, **extra)
                    if with_views:
                        r.update(
                            gap_minutes=gap,
                            deadline_mode="fixed",
                            success=ok,
                            failure_reason=None
                            if ok
                            else ("deadline" if gap > 20 else "duplicate"),
                        )
                    rows.append(r)
                    if not with_views:
                        break
    return rows


class Collector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.attrs = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.extend(attrs)


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_loader_types_columns_and_keeps_unknown_ones(tmp_path):
    rows = synthetic_rows(2)
    rows[0]["note"] = "first"
    p = tmp_path / "r.jsonl"
    write_jsonl(p, rows)
    p.write_text(p.read_text() + "\n\n", encoding="utf-8")
    res = load_results(p)
    assert res.n == len(rows)
    assert res["seed"].dtype == np.int64
    assert res["split_share"].dtype == np.float64
    assert res["success"].dtype == bool
    assert res["time_to_recovery_s"].dtype == np.float64  # missing -> NaN
    assert np.isnan(res["time_to_recovery_s"]).any()
    assert res["eligible"].dtype == object  # None for hosted rows
    assert "cost_retransmit_bytes" in res.extra_columns and "note" in res.extra_columns
    assert res["note"][0] == "first" and res["note"][1] is None
    assert res.scenario_count() == 4


def test_loader_rejects_bad_rows(tmp_path):
    good = base_row("a", "r", 0, 0.5)
    with pytest.raises(ResultsError, match="missing required"):
        from_rows([{k: v for k, v in good.items() if k != "digest"}])
    with pytest.raises(ResultsError, match="split_share"):
        from_rows([{**good, "split_share": 1.5}])
    with pytest.raises(ResultsError, match="evidence"):
        from_rows([{**good, "evidence": "proven"}])
    with pytest.raises(ResultsError, match="repeat the same policy"):
        from_rows([good, dict(good)])
    from_rows([{**good, "replicate": 0}, {**good, "replicate": 1}])
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(good) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ResultsError, match=":2: invalid JSON"):
        load_results(bad)
    assert set(REQUIRED) <= set(good)


def test_nice_ticks():
    assert nice_ticks(0, 1, 4) == [0, 0.25, 0.5, 0.75, 1.0]
    assert nice_ticks(0, 4.4, 4) == [0, 2, 4, 6]  # always covers the data
    assert nice_ticks(0.35, 0.72, 4) == [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    t = nice_ticks(3, 3)
    assert t[0] <= 3 and t[-1] >= 4


def test_full_report_has_three_views_labels_and_no_network():
    res = from_rows(synthetic_rows(), "synthetic")
    opt = ReportOptions(
        baseline="local-only",
        local_only="local-only",
        static="static",
        regime_weights={"stressed": 0.7, "ample": 0.3},
        success_target=0.5,
        rule_regimes=["stressed"],
        n_resamples=2000,
    )
    html = render_report(res, opt)
    parser = Collector()
    parser.feed(html)
    assert "script" not in parser.tags and "link" not in parser.tags and "img" not in parser.tags
    for _, value in parser.attrs:
        assert not str(value).startswith(("http:", "https:", "//"))
    assert "http" not in html
    assert "prefers-color-scheme:dark" in html
    assert 'name="viewport"' in html
    for anchor in ('id="primary"', 'id="gap"', 'id="cost"', 'id="burden"', 'id="extra"'):
        assert anchor in html
    assert html.count('<svg class="chart"') >= 4
    # Every figure-meta block carries an evidence label and a scenario count.
    metas = re.findall(r'<p class="figmeta">(.*?)</p>', html)
    assert len(metas) >= 6
    for m in metas:
        assert "Illustrative" in m and "independent scenario" in m and "Policy revisions" in m
    # Each figure and each table sits with its own label block.
    figures = re.findall(r"<figure>(.*?)</figure>", html)
    assert len(figures) >= 5 and all('class="figmeta"' in f for f in figures)
    assert html.count("<table>") == html.count('<div class="labeled"><p class="figmeta">')
    assert "ranker@r1" in html
    assert "predeclared aggregate" in html
    assert "longest demonstrated gap" in html
    assert "Bonferroni-adjusted Clopper-Pearson" in html
    assert "Hosted references" in html and "unavailable (hosted)" in html
    assert "over budget" in html
    assert "Provisional rule" in html
    assert "declared feasible but stressed regimes: stressed" in html
    assert "cost_retransmit_bytes" in html
    assert "No data" not in html


def test_hosted_models_never_on_the_energy_chart():
    res = from_rows(synthetic_rows(), "synthetic")
    html = render_report(res, ReportOptions(baseline="local-only", n_resamples=500))
    cost = html[html.index('id="cost"') : html.index('id="burden"')]
    energy_chart = cost[: cost.index("Hosted references")]
    svg = energy_chart[energy_chart.index('<svg class="chart"') :]
    svg = svg[: svg.index("</svg>")]
    assert "gpt-6-luna" not in svg
    assert "ranker" in svg


def test_report_is_deterministic():
    res = from_rows(synthetic_rows(4), "synthetic")
    opt = ReportOptions(baseline="static", n_resamples=500, seed=3)
    assert render_report(res, opt) == render_report(res, opt)


def test_missing_views_show_open_question_not_charts():
    res = from_rows(synthetic_rows(3, with_views=False), "minimal")
    html = render_report(res, ReportOptions(baseline="local-only", n_resamples=500))
    gap = html[html.index('id="gap"') : html.index('id="cost"')]
    cost = html[html.index('id="cost"') : html.index('id="burden"')]
    burden = html[html.index('id="burden"') :]
    for view in (gap, cost, burden):
        assert "Open question." in view and "Test specification." in view
        assert "Nothing is plotted" in view
    assert '<svg class="chart"' not in gap + burden
    assert '<svg class="chart"' not in cost
    # The primary score still works from the required columns alone.
    assert "Difference vs local-only" in html


def test_empty_input_renders_every_open_question(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    out = tmp_path / "report.html"
    assert report_main(["--in", str(p), "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert html.count("Open question.") == 4
    assert '<svg class="chart"' not in html


def test_cli_end_to_end(tmp_path, capsys):
    p = tmp_path / "results.jsonl"
    write_jsonl(p, synthetic_rows(4))
    out = tmp_path / "report.html"
    code = report_main(
        [
            "--in",
            str(p),
            "--out",
            str(out),
            "--baseline",
            "static",
            "--regime-weights",
            "stressed=0.5,ample=0.5",
            "--success-target",
            "0.6",
            "--resamples",
            "1000",
        ]
    )
    assert code == 0
    assert "scenarios" in capsys.readouterr().out
    html = out.read_text(encoding="utf-8")
    assert "Input SHA-256" in html and "stressed 0.5" in html
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"policy": "x"}\n', encoding="utf-8")
    assert report_main(["--in", str(bad), "--out", str(out)]) == 2


def test_training_seed_spread_has_its_own_table():
    rows = []
    for row in synthetic_rows(3, with_views=False):
        if row["policy"] == "ranker":
            for ts, shift in ((1, 0.0), (2, 0.04), (3, -0.02)):
                rows.append(
                    {
                        **row,
                        "training_seed": ts,
                        "split_share": min(1.0, row["split_share"] + shift),
                    }
                )
        else:
            rows.append(row)
    html = render_report(
        from_rows(rows, "seeds"), ReportOptions(baseline="local-only", n_resamples=300)
    )
    assert "Training-seed variability" in html
    i = html.index("Training-seed variability")
    table = html[i : html.index("</table>", i)]
    assert "<td>ranker</td>" in table and "SD across seeds" in table
    assert "1: " in table and "1.0:" not in table
    assert html.count("Training seeds") == 1


def test_bad_regime_weights_are_reported_not_renormalized():
    res = from_rows(synthetic_rows(3, with_views=False), "minimal")
    html = render_report(
        res, ReportOptions(baseline="local-only", n_resamples=200, regime_weights={"stressed": 1.0})
    )
    assert "aggregate not computed" in html and "predeclared aggregate" not in html
