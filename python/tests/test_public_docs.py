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


def test_no_page_says_no_held_out_seed_was_used_and_each_points_to_entry_185():
    """Tests and development pilots used registered seeds before the freeze (entry 185 of
    docs/amendments-before-freeze.md). No current page says that no held-out seed was generated
    or run; each page that dates the work against the held-out seeds points to entry 185."""
    stale = (
        "No held-out seed has been run",
        "No held-out (evaluation) seed has been run",
        "before any held-out seed, evaluation parent or trainer seed 3101–3103 was generated",
        "before any held-out seed was run",
        "All precede every held-out seed",
    )
    pages = (
        "README.md",
        "docs/README.md",
        "experiments/program/README.md",
        "docs/amendments-before-freeze.md",
    )
    for rel in pages:
        text = _text(rel)
        for s in stale:
            assert s not in text, (rel, s)
        assert "entry 185" in text.lower() or "| 185 |" in text, rel
    log = (REPO / "docs/amendments-before-freeze.md").read_text()
    entry = next(ln for ln in log.splitlines() if ln.startswith("| 185 |"))
    assert "Earlier statements that no held-out seed had been generated or run were too broad." in (
        entry
    )
    assert "4,096 to 99,999" in entry and entry.endswith("| A† · Before · 2026-12-17 |")
    # The refusals f_corpus.stream_range_problem and f_audit.ledger_replay make.
    assert "stops anywhere but the 100,000-index cap, is refused" in entry
    assert "renumbered or after a skipped eligible parent" in entry
    assert log.count("tests and development pilots had used some registered seeds earlier") == 5
    assert next(ln for ln in log.splitlines() if ln.startswith("| 186 |")).count("62,500") >= 3


def test_section_12_names_the_decision_records_actual_range():
    """Section 12 of the registration points to entries 76 to 186, the last of the file."""
    reg = (REPO / "docs/preregistration.md").read_text()
    s12 = _text_of(reg[reg.index("## 12. Deviation log") :])
    assert "Entries 76 to 186, rulings A to J" in s12 and "entry 185" in s12
    log = (REPO / "docs/amendments-before-freeze.md").read_text()
    last = max(int(m) for m in re.findall(r"^\| (\d+) \|", log, re.MULTILINE))
    assert last == 186


def test_note_11_follows_entry_22():
    """The resource-aware (0, 0) point keeps no fixed exclusion (entry 22, `local_penalty`)."""
    note = _text("experiments/program/README.md")
    note = note[note.index("11. **Resource-aware point (0, 0).**") :][:600]
    assert "It keeps the rule's fixed exclusion" not in note
    assert "no fixed exclusion (entry 22 removed it)" in note and "`local_penalty`" in note


def _text_of(s: str) -> str:
    return re.sub(r"\s+", " ", s)
