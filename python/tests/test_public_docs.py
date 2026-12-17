"""Statements of the public documents that the code, the public history and
docs/amendments-before-freeze.md decide."""

from __future__ import annotations

import hashlib
import json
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
    """README's table "What is in the repository today" after the registered run of 17 December
    2026: A to F ran once, F's production corpus exists with its values sealed, the rental is
    no-go, and the language-model kit has never run."""
    rows = _repository_table()
    for exp in ("Experiments A, B and E", "Experiment C", "Experiment D", "Experiment F"):
        state = next(v for k, v in rows.items() if k.startswith(exp))
        assert state.startswith("Registered run done"), exp
    f = next(v for k, v in rows.items() if k.startswith("Experiment F"))
    assert "sealed" in f and "The rental is no-go" in f
    assert next(v for k, v in rows.items() if k.startswith("Kit for")).startswith("Built, not run")


def test_the_results_are_stated_alike_in_the_readme_and_the_results_page():
    """The two pages quote the numbers of docs/results/headline.json, the copy of the run's own
    analyses, and neither still says that no registered evaluation has begun."""
    head = json.loads((REPO / "docs/results/headline.json").read_text())
    results = _text("docs/results.md").replace("\u2212", "-")
    for row in head["rows"]:
        numbers = [f"{row[k]:+.2f}" for k in ("estimate_points", "lower_points", "upper_points")]
        quoted = "{} [{}, {}]".format(*numbers)
        spoken = "gain is 1.72 points, with a 99% interval from 1.41 to 2.04"
        assert quoted in results or (row["experiment"] == "C" and spoken in results), row["label"]
    readme = _text("README.md")
    for quoted in (
        "15.32 percentage points more",
        "gained 18.68 points over local work",
        "just 3.36 more than the plan",
        "gain was 1.72 points",
    ):
        assert quoted in readme, quoted
    for rel in ("README.md", "docs/README.md", "docs/results.md", "experiments/program/README.md"):
        assert "No registered evaluation has begun" not in _text(rel), rel


def test_the_published_report_is_the_release_copy_the_results_page_names():
    """docs/results/report.html has the hash the results page states, names the original report
    and the freeze commit, links to nothing outside itself, and holds no path of the computer
    that built it."""
    data = (REPO / "docs/results/report.html").read_bytes()
    page = data.decode()
    assert hashlib.sha256(data).hexdigest() in _text("docs/results.md")
    history = json.loads((REPO / "docs/results/report-history.json").read_text())
    assert history["original_sha256"] in page
    assert history["built_at_commit"] in page
    assert not [h for h in re.findall(r'(?:href|src)="([^"]*)"', page) if h[:1] != "#"]
    scrub = (REPO / "docs/results/RELEASE_SCRUB.json").read_text()
    assert "report.html" not in [f["path"] for f in json.loads(scrub)["files"]]
    for name, text in (("report.html", page), ("RELEASE_SCRUB.json", scrub)):
        assert not re.search(r"/(home|Users)/|/tmp/", text), name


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
