"""The comparison of two builds of the report, number by number, and the report as text
(oal.program.report_numbers). Every page here is a synthetic test fixture."""

from __future__ import annotations

import re

from oal.program import report_numbers as rn


def test_the_number_comparison_lists_what_a_build_adds_and_removes_and_moves_cancel():
    old = "<h2>A</h2><p>3.36 [+1.00, +2.00], n = 1,024</p><h2>B</h2><p>7 and 5</p>"
    new = "<h2>A</h2><p>3.36 [+1.00, +2.00], n = 1,024, 5</p><h2>B</h2><p>8</p><h2>C</h2>"
    lines = rn.compare(old, new)
    whole = lines[: lines.index("")]
    assert whole == [
        "== whole page: 7 old, 7 new; 1 added, 1 removed",
        "  + text number: 8",
        "  - text number: 7",
    ]
    assert "== A: 5 old, 6 new; 1 added, 0 removed" in lines
    assert "== C (new part): 0 old, 0 new; 0 added, 0 removed" in lines
    assert lines[-1] == "total over parts: 2 added, 2 removed"
    text = rn.report_text("<h2>T</h2><table><tr><td>a</td><td>1</td></tr></table>")
    assert "## T" in text and "| a | 1 |" in text


def test_figures_and_counts_of_the_page_are_unchanged_by_the_comparison_tokens():
    svg = "<svg><rect x='4' y='5' class='c9'/><text>+1.50 [0.1, 0.2]</text></svg>"
    tokens = rn.tokens(f"<p>id 1a2b3c4d</p>{svg}")
    assert tokens[("svg coordinate", "x=4")] == 1 and tokens[("svg coordinate", "y=5")] == 1
    assert ("svg coordinate", "class=9") not in tokens
    assert tokens[("svg text interval", "[0.1, 0.2]")] == 1
    assert tokens[("id", "1a2b3c4d")] == 1
    assert not any(re.fullmatch(r"\d+,", v) for _, v in tokens)
