"""The headline chart is drawn from the committed headline file and from nothing else."""

from __future__ import annotations

import json
from xml.etree import ElementTree

import pytest

from oal.program import results_figure as rf


def test_the_committed_charts_are_the_ones_the_headline_file_draws():
    head = json.loads(rf.HEADLINE.read_text(encoding="utf-8"))
    for theme in rf.THEMES:
        committed = (rf.IMAGES / f"results-{theme}.svg").read_text(encoding="utf-8")
        assert committed == rf.draw(head, theme), theme
        root = ElementTree.fromstring(committed)
        text = " ".join(root.itertext())
        for row in head["rows"]:
            assert rf._fmt(row["estimate_points"]) in text
            assert row["lower_points"] <= row["estimate_points"] <= row["upper_points"]


def test_the_headline_is_never_collected_from_a_development_run(tmp_path):
    for rel, doc in {
        "a/eval/analysis/summary.json": {"mode": "development", "confirmatory": False},
        "c/eval/analysis.json": {"study_status": "scored"},
        "d/eval/pilot/report/report.json": {},
        "e/eval/analysis.json": {},
        "freeze.json": {},
    }.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="finished evaluation run"):
        rf.collect(tmp_path)
