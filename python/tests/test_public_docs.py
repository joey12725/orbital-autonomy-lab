"""Statements of the public documents that the code, the public history and
docs/amendments-before-freeze.md decide."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _text(rel: str) -> str:
    return re.sub(r"\s+", " ", (REPO / rel).read_text())


def test_cited_commits_are_those_of_the_public_history():
    """Two documents cited commits that exist only in the history before publication; they
    cite the matching public commits."""
    assert "commit `0737a58`" in _text("docs/headroom-map.md")
    assert '"Before" is commit 68b2a14.' in _text("crates/README.md")
    for rel, old in (("docs/headroom-map.md", "31d3dfd"), ("crates/README.md", "f068172")):
        assert old not in _text(rel), rel


def _repository_table() -> dict[str, str]:
    text = (REPO / "README.md").read_text()
    table = text[text.index("## What is in the repository today") : text.index("## Quick start")]
    rows = {}
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and not set(cells[0]) <= {"-"}:
            rows[cells[0]] = cells[2]
    return rows


def test_the_repository_table_matches_what_has_been_run():
    """README's table "What is in the repository today": D's cost calibrations and harness
    checks run on integration parents (`run_d.sh calibrate|harness`, run by `run_all.sh dev`),
    C's development runs fit the ranker (`c_judgment.fit_rankers` with
    `oal.ranker.model.train_ranker`), and no production F corpus exists, so no corpus has failed
    or passed its rental gates; the rental is no-go by ruling."""
    rows = _repository_table()
    d = next(v for k, v in rows.items() if k.startswith("Experiment D"))
    assert d.startswith("Development runs only") and "registered pilot has not been run" in d
    ranker = rows["Numerical candidate ranker"]
    assert ranker.startswith("Development runs only") and "C's development runs" in ranker
    f = next(v for k, v in rows.items() if k.startswith("Experiment F"))
    assert "fails its own go/no-go gate" not in f
    assert "No production corpus exists" in f and "no-go" in f
