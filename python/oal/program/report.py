"""The evidence package of protocol OAL-CPU-01: one self-contained HTML report.

    python -m oal.program.report --runs runs/program --out runs/program/report.html

Reads, and never writes into, the run directories ``<runs>/<letter>/<dev|eval>/`` of
Experiments A to F, the freeze manifest (``freeze.json``, or ``freeze-dev.json`` for a
development run), the run plan (``plan.json`` / ``plan-dev.json``), the gate record
(``gates.json`` / ``gates-dev.json``) and the protocol (docs/preregistration.md). Writes one
HTML file with no network reference and no external asset.

Each experiment is asked for the study interface of :mod:`oal.program` (status, tables,
figures, claims, limits). Every experiment analyses its runs under its own names;
:class:`AStudy`, :class:`BStudy`, :class:`CStudy`, :class:`DStudy`, :class:`EStudy` and
:class:`FStudy` are shims that read their modules' outputs as the runners write them.

Statuses follow the protocol's not-available table (decision record, "Conditions for
not-available verdicts") literally: an absent runner or an unmet entry gate means **not
run** for evaluation; development seeds alone mean **development only**; missing assigned
rows mean **incomplete**. A section that is not complete shows no confirmatory verdict. An
evaluation run is complete only under a frozen evaluation freeze (:func:`freeze_problem`), with
a recorded commit and a frozen binding to the freeze's fingerprint, and only from a summary or
analysis bound to its rows, that fingerprint and the analysis code (:func:`analysis_problem`);
otherwise it is incomplete, ``unverified`` or ``stale`` (decision record, row 57).
Mock-environment rows are refused by the loader: the report will not build while any run
directory holds a row whose ``backend`` is ``mock``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from html import escape, unescape
from pathlib import Path
from typing import Self

from ..report.html import CSS
from . import NOT_AVAILABLE, Claim, Fragment, Status, Study
from . import c_lock as _c_lock
from . import d_rl as _d_rl
from . import f_seal as _f_seal
from . import freeze as _freeze_mod

REPO = Path(__file__).resolve().parents[3]
PROTOCOL = REPO / "docs" / "preregistration.md"
LETTERS = ("a", "b", "c", "d", "e", "f")
SPLITS = ("eval", "dev")
EVIDENCE_TEXT = {
    "measured": "Measured on this machine: elapsed time, throughput, memory, and pass or fail "
    "checks run here.",
    "simulated": "Simulated: outcomes of completed native-engine episodes under the declared "
    "synthetic scenario distribution.",
    "illustrative": "Illustrative: arithmetic fixtures, authored incidents, hypothetical "
    "resource assumptions and planning calculations.",
    "pilot": "Pilot / harness check: limited training, integration or feasibility runs that "
    "do not support comparative performance claims.",
    "development": "Development: measured or simulated on development seeds, not on held-out "
    "parents; it sized the plan and supports no verdict.",
    "projected": "Projected: arithmetic from measured costs (for example a full run's time "
    "from a development run's throughput); not a measurement.",
}
STATE_TEXT = {
    "not_run": "Not run",
    "development": "Development only",
    "incomplete": "Incomplete",
    "complete": "Complete",
}
# The qualifier of a section that could not be drawn (``_undrawn_section``): its state is
# "incomplete", but every place that names the state says "Not drawn" (:func:`state_word`).
NOT_DRAWN = "not drawn"


def state_word(status: Status) -> str:
    """The word for ``status`` on the page: "Not drawn" for a section that could not be drawn,
    else its state's (:data:`STATE_TEXT`)."""
    return "Not drawn" if NOT_DRAWN in status.qualifiers else STATE_TEXT[status.state]


# Entry gates (protocol section 1.2) each experiment needs before evaluation.
GATES = {
    "a": ("G0", "G1"),
    "b": ("G0", "G2"),
    "c": ("G0", "G3", "G4"),
    "d": ("G0", "G3"),
    "e": ("G0", "G5"),
    "f": ("G0", "G4"),
}


class CitationError(ValueError):
    """The page cites a deviation-log entry that the log on the page does not hold."""


def b_convention_problem(entries: Sequence[Sequence[str]]) -> str | None:
    """Why :data:`B_CONVENTION_ENTRY` does not cite the deviation-log entry that discloses B's
    empty-prefix convention: it is not set, it names no entry of ``entries``
    (:func:`deviation_entries`), or the entry it names is about something else. None when it
    cites that entry. The evaluation freeze and the repository gate refuse on any reason, so
    the disclosure exists before opening; the report refuses a page that states the convention
    (:func:`check_citations`)."""
    n = B_CONVENTION_ENTRY
    if not isinstance(n, int) or isinstance(n, bool):
        return "B_CONVENTION_ENTRY names no deviation-log entry for B's empty-prefix convention"
    entry = next((e for e in entries if str(e[0]).strip() == str(n)), None)
    if entry is None:
        return f"B's empty-prefix convention cites deviation-log entry {n}, which is not in the log"
    if not re.search(r"empty[- ]prefix", " ".join(entry[1:4]), re.IGNORECASE):
        return f"B's empty-prefix convention cites deviation-log entry {n}, which is not about it"
    return None


def check_citations(html: str, entries: Sequence[Sequence[str]]) -> None:
    """Refuse a page that cites a deviation-log entry the log on the page does not hold
    (:func:`cited_entries`; ``entries`` are the frozen and the post-run entries,
    :func:`log_entries`), or that states B's empty-prefix convention (:func:`b_convention_text`)
    unless :data:`B_CONVENTION_ENTRY` is an entry of the log on the page and that entry is about
    the empty-prefix convention (:func:`b_convention_problem`). Raises :class:`CitationError`
    with the reason."""
    why = b_convention_problem(entries) if B_CONVENTION_LEAD in html else None
    if why:
        raise CitationError(
            why
            if B_CONVENTION_ENTRY is not None
            else (
                "B's empty-prefix convention is stated, but B_CONVENTION_ENTRY names no "
                "deviation-log entry"
            )
        )
    have = {str(e[0]).strip() for e in entries}
    missing = [n for n in cited_entries(html) if str(n) not in have] if have else []
    if missing:
        raise CitationError(
            "the page cites deviation-log entr"
            + ("y " if len(missing) == 1 else "ies ")
            + ", ".join(str(n) for n in missing)
            + (", which is" if len(missing) == 1 else ", which are")
            + " not in the log"
        )


class MockRowsError(ValueError):
    """A run directory holds mock-environment rows. Mock numbers are harness checks and
    never enter the report."""


# ----------------------------------------------------------------------------- loading


def _is_mock(obj: object) -> bool:
    if not isinstance(obj, Mapping):
        return False
    for k in ("backend", "evidence", "env_backend"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip().lower() == "mock":
            return True
    return obj.get("is_mock") is True


def read_rows(path: str | Path) -> list[dict]:
    """Every JSON row of a JSONL file. Raises :class:`MockRowsError` on a mock row. A final
    line cut short by an interrupted write is skipped, as the runners do."""
    path = Path(path)
    rows: list[dict] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                continue
            raise ValueError(f"{path}:{i + 1}: not JSON") from None
        if _is_mock(row):
            raise MockRowsError(
                f"{path}:{i + 1}: mock-environment row; mock numbers are not results"
            )
        rows.append(row)
    return rows


def scan_rows(path: str | Path) -> int:
    """Count the rows of a JSONL file without keeping them, refusing mock rows. Only lines
    that mention ``mock`` are parsed, so a large file scans at disk speed."""
    n = 0
    with Path(path).open("rb") as fh:
        for i, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            n += 1
            if b"mock" in line:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if _is_mock(row):
                    raise MockRowsError(
                        f"{path}:{i}: mock-environment row; mock numbers are not results"
                    )
    return n


def check_run_dir(run_dir: Path) -> int:
    """Refuse a run directory holding any mock row or mock run manifest. Returns the number
    of JSONL rows scanned. Trace directories are skipped (they hold engine records only)."""
    total = 0
    if not run_dir.is_dir():
        return 0
    for p in sorted(run_dir.rglob("*")):
        if "traces" in p.relative_to(run_dir).parts or not p.is_file():
            continue
        if p.suffix == ".jsonl":
            total += scan_rows(p)
        elif p.suffix == ".json" and p.stat().st_size < 64 << 20:
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if _is_mock(doc):
                raise MockRowsError(f"{p}: mock-environment run manifest")
    return total


def _json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- protocol


@dataclass(frozen=True)
class ProtocolSection:
    letter: str
    number: int
    title: str
    question: str
    evidence: str
    cannot: str


def protocol_sections(text: str) -> dict[str, ProtocolSection]:
    """Experiment sections of the protocol by lower-case letter: the question and
    hypothesis block, the ``**Evidence:**`` line and the ``**Cannot establish:**`` line."""
    out: dict[str, ProtocolSection] = {}
    heads = list(re.finditer(r"^## (\d+)\. Experiment ([A-F]) — (.+)$", text, flags=re.MULTILINE))
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        nxt = re.search(r"^## ", text[m.end() : end], flags=re.MULTILINE)
        body = text[m.end() : m.end() + nxt.start()] if nxt else text[m.end() : end]
        q = re.search(
            r"^### Question and hypothesis\n(.*?)(?=^### |\Z)", body, flags=re.MULTILINE | re.DOTALL
        )
        ev = re.search(r"^\*\*Evidence:\*\*\s*(.+)$", body, flags=re.MULTILINE)
        cn = re.search(r"^\*\*Cannot establish:\*\*\s*(.+)$", body, flags=re.MULTILINE)
        out[m.group(2).lower()] = ProtocolSection(
            letter=m.group(2),
            number=int(m.group(1)),
            title=m.group(3).strip(),
            question=q.group(1).strip() if q else "",
            evidence=ev.group(1).strip() if ev else "",
            cannot=cn.group(1).strip() if cn else "",
        )
    return out


@dataclass(frozen=True)
class DeviationLog:
    """Section 12 of the protocol: its preamble, and its table (header and rows) when
    entries have been appended, else its plain paragraphs."""

    preamble: str
    header: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    paragraphs: tuple[str, ...] = ()


def _cells(line: str) -> tuple[str, ...]:
    return tuple(c.strip() for c in line.strip().strip("|").split("|"))


def parse_deviation_log(text: str) -> DeviationLog:
    """Parse section 12 ("Deviation log") of the protocol. Entries appended as a Markdown
    table (the decision record's form) become rows; anything else stays paragraphs."""
    m = re.search(r"^## 12\. Deviation log\s*$(.*)", text, flags=re.MULTILINE | re.DOTALL)
    if not m:
        raise ValueError("the protocol has no section 12 (Deviation log)")
    body = m.group(1)
    nxt = re.search(r"^## ", body, flags=re.MULTILINE)
    if nxt:
        body = body[: nxt.start()]
    lines = body.strip().splitlines()
    table_start = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("|")), None)
    if table_start is None:
        paras = [p.strip() for p in re.split(r"\n\s*\n", body.strip()) if p.strip()]
        return DeviationLog(preamble=paras[0] if paras else "", paragraphs=tuple(paras[1:]))
    preamble = " ".join(ln.strip() for ln in lines[:table_start] if ln.strip())
    header = _cells(lines[table_start])
    rows = []
    for ln in lines[table_start + 2 :]:
        if not ln.lstrip().startswith("|"):
            break
        cells = _cells(ln)
        rows.append(cells + ("",) * (len(header) - len(cells)))
    trailing = [ln.strip() for ln in lines[table_start + 2 + len(rows) :] if ln.strip()]
    return DeviationLog(
        preamble=preamble, header=header, rows=tuple(rows), paragraphs=tuple(trailing)
    )


def inline_md(text: str) -> str:
    """Escape, then render the protocol's inline Markdown: bold, italics, code, and
    ``\\(...\\)`` maths as plain text."""
    t = escape(text)
    t = re.sub(r"\\\((.+?)\\\)", r"\1", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![*\w])\*([^*]+)\*(?!\*)", r"<em>\1</em>", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    return t


# ----------------------------------------------------------------------------- studies

# The pre-registered decision rules, quoted in short from the protocol's analysis sections.
DECISIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "a": (
        (
            "Primary hypothesis (section 2)",
            (
                "A method qualifies as a useful near-best rule when its mean gain is at least 5 "
                "points over local-only and over static placement, both Bonferroni-adjusted "
                "(1 − 0.05/15) paired lower bounds exceed zero, it has zero hard violations, and "
                "its adjusted lower bound against the highest-mean eligible rule is at least −2 "
                "points. Supported when at least one adaptive rule qualifies."
            ),
        ),
    ),
    "b": (
        (
            "Demonstrated ranges (section 3)",
            (
                "Per policy × workload × relay × deadline mode, walk the gaps 0, 10, 30, 60, 120 "
                "and 240 minutes from zero. A gap passes when its exact two-sided Clopper–Pearson "
                "lower bound at family size 192 is at least 95% (≥627/640). The range stops at the "
                "first failure; if zero fails, no demonstrated range. Fixed deadlines are "
                "principal."
            ),
        ),
        (
            "Primary hypothesis (section 3)",
            (
                "Deadline-aware querying maintains a longer demonstrated service range than "
                "unconditional trust or ordinary querying in at least one stressed regime. "
                "Differing endpoints alone do not establish superiority."
            ),
        ),
    ),
    "c": (
        (
            "Exclusion of the five-point gain (section 4, ruling D)",
            (
                "Exclude the registered gain only if the two-sided 99% paired upper endpoint of "
                "weighted full ranker minus R*age is strictly below +5 points, with exact "
                "coverage of every parent, cell, policy and training seed, both valid ablations "
                'and an age-capable comparator; any other valid comparison reads "five-point gain '
                'not excluded", even on a large positive estimate. An invalid or incomplete '
                "comparison is unavailable, with its reasons. Plain R* is reported separately. "
                "Publish all estimates, violations and section 4 diagnostics; the tables below "
                "say what is deferred."
            ),
        ),
    ),
    "d": (
        (
            "Pilot report (section 5)",
            (
                "No preregistered ordering hypothesis. Three methods × trainer seeds 3101–3103 at "
                "1,000,000 submitted decisions each; initial and final greedy evaluation and R* on "
                "the same 256 parents; descriptive 95% intervals. No ranking."
            ),
        ),
    ),
    "e": (
        (
            "Storage effect, primary (section 6)",
            (
                "Nominal periodic 1.25 − 1.00: a positive storage effect requires a positive "
                "98.33% (1 − 0.05/3) paired-parent lower bound, with every arm converged on all "
                "64 evaluation parents. Whether the estimate reaches 5 points is reported as "
                "engineering relevance."
            ),
        ),
        (
            "Storage 1.00 − 0.75 and the storage-by-cooling interaction (section 6)",
            (
                "Same rule for 1.00 − 0.75. A negative 98.33% upper bound for the interaction "
                "supports attenuation under tighter cooling; a mechanism also needs observed "
                "thermal throttling or lost thermal service."
            ),
        ),
    ),
    "f": (
        (
            "CPU go/no-go (section 7)",
            (
                "The rental is eligible only when every dataset, pipeline and rental-control check "
                "of section 7 passes. Unattempted checks are unverified, failed checks failed; "
                "both mean no-go under G6. No GPU and no paid API in this program."
            ),
        ),
    ),
}
# Evidence label of each experiment's outcomes.
EVIDENCE_OF = {"a": "simulated", "b": "simulated", "c": "simulated", "d": "pilot"}
EVIDENCE_OF.update({"e": "simulated", "f": "measured"})
RUNNERS = {letter: f"run_{letter}.sh" for letter in LETTERS}
MODULES = {
    "a": "a_rules",
    "b": "b_gaps",
    "c": "c_judgment",
    "d": "d_rl",
    "e": "e_mission",
    "f": "f_corpus",
}


def not_available(letter: str, status: Status, why: str | None = None) -> list[Claim]:
    label = state_word(status).lower()
    return [
        Claim(
            decision=d,
            rule=r,
            outcome=NOT_AVAILABLE,
            evidence=EVIDENCE_OF[letter],
            study_status=status.state,
            detail=why or f"{label}: {status.reason}",
        )
        for d, r in DECISIONS[letter]
    ]


def _svg_fragment(path: Path, caption: str, evidence: str, state: str) -> Fragment | None:
    try:
        svg = path.read_text(encoding="utf-8")
    except OSError:
        return None
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg).strip()
    if not svg.startswith("<svg"):
        return None
    return Fragment("figure", svg, caption, evidence, state)


def b_panels(svg: str) -> str:
    """A B figure as the page shows it: its legend as a line of text, then each panel as its own
    picture in a row that wraps (two per row on a desktop, one on a phone), so no panel is ever
    drawn wider than the screen. The panels and legend items are the ones b_gaps marks in the
    figure file, which keeps its own layout. A figure without those marks is returned as it
    is."""
    panels = re.findall(
        r"<!--panel ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)-->(.*?)<!--/panel-->", svg, re.DOTALL
    )
    if not panels:
        return svg
    items = []
    for mark, label in re.findall(
        r"<!--legend-->(.*?)(<text\b.*?</text>)<!--/legend-->", svg, re.DOTALL
    ):
        x = float(re.search(r'\bx="([-\d.]+)"', label).group(1))
        y = float(re.search(r'\by="([-\d.]+)"', label).group(1))
        items.append(
            f'<li><svg class="swatch" viewBox="{x - 16:g} {y - 13:g} 16 16" width="16" '
            f'height="16" aria-hidden="true">{mark}</svg>'
            f"<span>{re.sub(r'<[^>]+>', '', label)}</span></li>"
        )
    pics = []
    for ox, oy, w, h, body in panels:
        name = re.sub(r"<[^>]+>", "", re.search(r"<text\b.*?</text>", body, re.DOTALL).group(0))
        pics.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" class="fit" viewBox="0 0 {w} {h}" '
            f'width="{w}" height="{h}" font-family="system-ui, sans-serif" role="img" '
            f'aria-label="{name}"><title>{name}</title>'
            f'<g transform="translate({-float(ox):g},{-float(oy):g})">{body}</g></svg>'
        )
    legend = f"<ul class=legend>{''.join(items)}</ul>" if items else ""
    return legend + "<div class=panels>" + "".join(pics) + "</div>"


def _prose(cell: object) -> str:
    return " class=prose" if len(str(cell)) > PROSE_CHARS else ""


PROSE_CHARS = 40


def _table(header: Sequence[str], rows: Iterable[Sequence[object]], numeric=()) -> str:
    """An HTML table. A column that is empty in every row is dropped (its header alone says
    nothing); the first column always stays. A cell of running text is marked ``prose`` so a
    narrow screen scrolls the table instead of squeezing that text into a column a word wide."""
    rows = [list(r) for r in rows]
    keep = [
        i
        for i in range(len(header))
        if i == 0 or not rows or any(i < len(r) and str(r[i]).strip() for r in rows)
    ]
    if len(keep) < len(header):
        numeric = {keep.index(i) for i in numeric if i in keep}
        header = [header[i] for i in keep]
        rows = [[r[i] if i < len(r) else "" for i in keep] for r in rows]
    th = "".join(
        f"<th scope=col{' class=num' if i in numeric else ''}>{escape(str(h))}</th>"
        for i, h in enumerate(header)
    )
    body = "".join(
        "<tr>"
        + "".join(
            f"<td{' class=num' if i in numeric else _prose(c)}>{escape(str(c))}</td>"
            for i, c in enumerate(r)
        )
        + "</tr>"
        for r in rows
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def analysis_problem(doc: Mapping, rows: Path, run_dir: Path) -> tuple[str, str] | None:
    """Why a summary or analysis cannot be read as computed from ``rows`` under the freeze its
    run directory is bound to (decision record, row 57: no stale or unverified rows in
    verdicts), as ``(reason, qualifier)``; None when it can. It must record the sha256 of the
    rows, the run's freeze fingerprint and the freeze's analysis code digest
    (:func:`oal.program.freeze.analysis_binding`)."""
    from .freeze import binding, freeze_path

    if not doc.get("rows_sha256"):
        return "the analysis records no digest of the rows it was computed from", "unverified"
    if doc["rows_sha256"] != sha256_file(rows):
        return "the analysis does not match rows.jsonl", "stale"
    if not doc.get("freeze_fingerprint"):
        return "the analysis records no freeze fingerprint", "unverified"
    b = binding(run_dir) or {}
    if doc["freeze_fingerprint"] != b.get("fingerprint"):
        return "the analysis was computed under another freeze than its run's", "stale"
    mode = "eval" if run_dir.name == "eval" else "dev"
    fz = _json(freeze_path(run_dir.parent.parent, mode)) or {}
    if not doc.get("analysis_code_digest"):
        return "the analysis records no analysis code digest", "unverified"
    if fz.get("analysis_code_digest") and doc["analysis_code_digest"] != fz["analysis_code_digest"]:
        return "the analysis was computed by other analysis code than the freeze's", "stale"
    return None


class _Base:
    letter = ""
    protocol_text: str = ""

    def __init__(self, protocol_text: str | None = None):
        self.protocol_text = protocol_text if protocol_text is not None else _protocol_text()

    def limits(self) -> str:
        sec = protocol_sections(self.protocol_text).get(self.letter)
        return sec.cannot if sec else ""

    def notes(self, run_dir: Path) -> list:
        """Results beside the decision (each table's own notes travel with the table)."""
        return []


A_CONTROLS = ("local_only", "static_split")


def a_families() -> list[tuple[str, str, str]]:
    """Experiment A's scenario families as ``(code, plain name, what it varies)``, from
    :data:`oal.program.a_families.FAMILIES` ("A1 compute surprise: ..."). The page uses the
    plain names: the codes look like table numbers."""
    from . import a_families as af

    out = []
    for _, desc, *_ in af.FAMILIES.values():
        code, rest = desc.split(" ", 1)
        name, what = rest.split(": ", 1)
        out.append((code, name, what.rstrip(".")))
    return out


def a_condition_name(cond: str) -> str:
    """A condition of analysis/table_a1.csv in plain words: "A1 2m ample" is "compute surprise,
    2 min, ample"; anything else is returned unchanged."""
    m = re.fullmatch(r"(A\d) (\d+)m(?: (\w+))?", cond.strip())
    names = {c: n for c, n, _ in a_families()}
    if not m or m.group(1) not in names:
        return cond
    return ", ".join(x for x in (names[m.group(1)], f"{m.group(2)} min", m.group(3)) if x)


_A_DIFF = re.compile(r"([+-]?\d+(?:\.\d+)?) \[([+-]?\d+(?:\.\d+)?), ([+-]?\d+(?:\.\d+)?)\]")


def a_forest_data(
    table: Sequence[Mapping], column: str
) -> list[tuple[str, list[tuple[str, float, float, float]]]]:
    """Rows of a horizontal forest plot from analysis/table_a1.csv: the primary aggregate first,
    then each ample family and cut in table order; per row, ``(policy, estimate, lo, hi)`` of
    every policy whose ``column`` holds an interval."""
    order: list[str] = []
    by: dict[str, list[tuple[str, float, float, float]]] = {}
    for r in table:
        cond = str(r.get("condition", ""))
        agg = cond.startswith("PRIMARY aggregate")
        if not agg and not cond.endswith(" ample"):
            continue
        m = _A_DIFF.fullmatch(str(r.get(column, "")).strip())
        if not m:
            continue
        label = "Aggregate" if agg else cond.removesuffix(" ample")
        if label not in by:
            by[label] = []
            order.append(label)
        by[label].append((str(r["policy"]), *(float(x) for x in m.groups())))
    order.sort(key=lambda c: c != "Aggregate")  # stable: the aggregate first, table order after
    return [(c, by[c]) for c in order]


def a_forest_svg(
    rows: Sequence[tuple[str, Sequence[tuple[str, float, float, float]]]],
    policies: Sequence[str],
    baseline: str,
) -> str:
    """A horizontal forest plot: one band per condition (the aggregate first), one thin
    interval line per policy with a small marker at its estimate, and reference lines at 0, +5
    and -2 points. Series follow the policy order of the summary, as the legend does."""
    from ..report.svg import SHAPES, Chart, marker_path, nice_ticks

    if not rows:
        return ""
    names = [p for p in policies if any(p == x[0] for _, xs in rows for x in xs)]
    k = max(1, len(names))
    step = 8
    pad = 26 if len(rows) > 1 else 10  # room for a family heading above a band's bars
    band = step * k + pad
    vals = [v for _, xs in rows for x in xs for v in x[2:]] + [-2.0, 5.0]
    ticks = nice_ticks(min(vals), max(vals), 5)
    top, bottom, left = 8, 46, 78
    ch = Chart(
        x_domain=(ticks[0], ticks[-1]),
        y_domain=(0.0, 1.0),
        x_label=f"Paired difference vs {baseline}, points",
        y_label="",
        width=420,
        height=top + bottom + band * len(rows),
        margin=(top, 22, bottom, left),
    )
    ch.axes(ticks, [])
    y_end = top + band * len(rows)
    for v in (0.0, 5.0, -2.0):
        x = ch.sx(v)
        ch.layers.append(
            f'<g class="ref"><line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{y_end}"/></g>'
        )
    family = ""
    for i, (cond, xs) in enumerate(rows):
        b = top + band * i
        bars = b + pad - 4  # the first interval line's band starts here
        # A family's plain name heads its first band, above the bars; each band shows its cut.
        plain = a_condition_name(cond)
        fam, _, cut = plain.rpartition(", ")
        if fam and fam != family:
            family = fam
            ch.text(left + 4, b + 15, fam, anchor="start", cls="cat fam")
        ch.text(left - 6, bars + step * k / 2 + 4, cut if fam else cond, anchor="end", cls="cat")
        if i == 1:
            ch.layers.append(
                f'<g class="grid"><line x1="{left}" x2="{ch.left + ch.plot_w:.1f}" '
                f'y1="{b:.1f}" y2="{b:.1f}"/></g>'
            )
        for pol, est, lo, hi in xs:
            if pol not in names:
                continue
            j = names.index(pol)
            sidx = list(policies).index(pol)
            cls = f"s{sidx % 8 + 1}"
            y = bars + step * (j + 0.5)
            kind = "Bonferroni-adjusted" if cond == "Aggregate" else "descriptive 95%"
            ch.layers.append(
                f'<g class="ci {cls}"><line x1="{ch.sx(lo):.1f}" x2="{ch.sx(hi):.1f}" '
                f'y1="{y:.1f}" y2="{y:.1f}"/></g>'
                f'<g class="mark {cls}" tabindex="0"><title>{escape(pol)} {escape(plain)}: '
                f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}] ({kind})</title>"
                f'<circle class="hit" cx="{ch.sx(est):.1f}" cy="{y:.1f}" r="9"/>'
                f"{marker_path(SHAPES[sidx % len(SHAPES)], ch.sx(est), y, 3.2)}</g>"
            )
    # Drawn for a phone's width: exempt from the horizontal-scroll minimum of wide charts.
    return ch.render(f"Paired differences vs {baseline}, aggregate first", "").replace(
        'class="chart"', 'class="chart fit"', 1
    )


def a_uncut_table(u: Mapping) -> str:
    """The uncut comparison as numbers: per rule, the share of (parent, ample condition) pairs
    whose cut split share is below the same rule's uncut one, the 5th percentile and median of
    the ratio, and the pairs omitted for a zero uncut score."""
    rows = []
    for name, x in u.items():
        n = int(x.get("pairs") or 0)
        rows.append(
            [
                name,
                f"{n:,}",
                _pct(x.get("below_1")),
                "" if x.get("p5") is None else f"{float(x['p5']):.3f}",
                "" if x.get("median") is None else f"{float(x['median']):.3f}",
                f"{int(x.get('omitted') or 0):,}",
            ]
        )
    return _table(
        (
            "policy",
            "pairs",
            "cut below uncut",
            "5th percentile of cut / uncut",
            "median of cut / uncut",
            "pairs omitted (uncut share 0)",
        ),
        rows,
        numeric={1, 2, 3, 4, 5},
    )


A2_POOLED = (
    "Figures A2 pool shares by job value over the conditions of each return regime, so long "
    "cuts count more; they are not comparable with the shares of Table A1, which weights the "
    "nine ample conditions equally."
)


def _svg_desc(html: str) -> str:
    m = re.search(r"<desc>(.*?)</desc>", html, flags=re.DOTALL)
    return unescape(m.group(1)).strip() if m else ""


def _sentences(text: str) -> list[str]:
    return [x for x in re.split(r"(?<=[.;])\s+(?=[A-Z0-9])", text.strip()) if x]


def a2_shared_once(figs: Sequence[Fragment]) -> list[Fragment]:
    """Figure A2's panels share their definitions (weighting, the funnel stages): the first
    caption states them once with the note that the panels pool by job value; each later panel
    keeps only what is its own. Each later figure's description is reduced to the same
    sentences, so the caption it is appended to does not repeat them."""
    figs = list(figs)
    if not figs:
        return figs
    sents = [_sentences(_svg_desc(f.html)) for f in figs]
    common = [x for x in sents[0] if any(x in s for s in sents[1:])]
    # A figure drawn by this checkout says it pools by job value in its own description, which
    # joins the caption; the note is added only for a figure that does not say it.
    pooled = "pooled by job value" in _svg_desc(figs[0].html)
    out = [replace(figs[0], caption=figs[0].caption.rstrip() + ("" if pooled else f" {A2_POOLED}"))]
    for f, own in zip(figs[1:], sents[1:], strict=True):
        keep = " ".join(x for x in own if x not in common)
        keep = (keep + " " if keep else "") + "Weighting and stages as in the first Figure A2."
        html = re.sub(
            r"<desc>.*?</desc>", f"<desc>{escape(keep)}</desc>", f.html, count=1, flags=re.DOTALL
        )
        out.append(replace(f, html=html))
    return out


# Table A3's columns: (table_a1.csv key, header, source, format). "aggregate" is the primary
# aggregate row; "coupled" the coupled-resources family's ample rows, the only family with
# modelled battery and heat (thermal values are zero by construction in the other two).
# Reserve crossings are in Table A1 and are not repeated.
A_RESOURCE_COLUMNS = (
    ("fallbacks", "fallbacks (total)", "aggregate", "{:,.0f}"),
    ("control_bytes_mean", "control bytes (per episode)", "aggregate", "{:,.0f}"),
    ("duplicate_compute_s_mean", "duplicate compute (s per episode)", "aggregate", "{:,.1f}"),
    ("thermal_throttles", "thermal throttles, coupled resources (total)", "coupled", "{:,.0f}"),
    (
        "thermal_throttle_s_mean",
        "throttled, coupled resources (island node-s per episode)",
        "coupled",
        "{:,.1f}",
    ),
)
A_COUPLED_CODE = "A3"  # the coupled-resources family's code in table_a1.csv's condition names


def _a_coupled(rows: Sequence[Mapping], policy: str, key: str) -> float | None:
    """A resource column over the coupled-resources family's ample conditions for one policy:
    the sum of a total, the mean of a per-episode mean (the conditions have equal parents)."""
    pat = re.compile(rf"^{A_COUPLED_CODE} \d+m ample$")
    vals = [
        float(r[key])
        for r in rows
        if r.get("policy") == policy and pat.match(str(r.get("condition", ""))) and r.get(key)
    ]
    if not vals:
        return None
    return sum(vals) if key == "thermal_throttles" else sum(vals) / len(vals)


def a_resource_table(agg: Sequence[Mapping], rows: Sequence[Mapping] = ()) -> str:
    """Table A3: the rest of Table A1's registered resource columns, each header saying whether
    it is a total or a per-episode mean. The thermal columns are read from the coupled-resources
    family's rows of analysis/table_a1.csv and left out when those rows are absent; "" when the
    table has none of the columns."""

    def value(r: Mapping, key: str, source: str) -> float | None:
        if source == "coupled":
            return _a_coupled(rows, str(r.get("policy", "")), key)
        v = r.get(key)
        return None if v in (None, "") else float(v)

    cols = [c for c in A_RESOURCE_COLUMNS if any(value(r, c[0], c[2]) is not None for r in agg)]
    if not agg or not cols:
        return ""
    return _table(
        ["policy", *(c[1] for c in cols)],
        [
            [
                r.get("policy", ""),
                *(
                    "" if (v := value(r, k, src)) is None else fmt.format(v)
                    for k, _, src, fmt in cols
                ),
            ]
            for r in agg
        ],
        numeric=set(range(1, len(cols) + 1)),
    )


def _a_rstar_doc(run_dir: Path) -> tuple[dict, str] | None:
    """The frozen development choice with its tuning grid: the run's own, the development
    run's, or the frozen file of the repository, with the path it was read from."""
    for path in (
        run_dir / "rstar.json",
        run_dir.parent / "dev" / "rstar.json",
        REPO / "experiments" / "program" / "frozen" / "rstar.json",
    ):
        doc = _json(path)
        if doc and doc.get("grid"):
            try:
                where = f"runs/program/{path.relative_to(run_dir.parent.parent)}"
            except ValueError:
                where = str(path.relative_to(REPO)) if path.is_relative_to(REPO) else path.name
            return doc, where
    return None


def a_grid_edge(grid: Sequence[Mapping], chosen: object) -> str:
    """A sentence when the chosen setting has the largest energy or thermal multiplier of the
    grid: a larger penalty might do better and was not tried. "" otherwise."""
    pick = next((g for g in grid if chosen in (g.get("canonical"), g.get("spec"))), None)
    if pick is None:
        return ""
    for key in ("energy_multiplier", "thermal_multiplier"):
        vals = [g.get(key) for g in grid if isinstance(g.get(key), (int, float))]
        if vals and pick.get(key) == max(vals):
            return " The chosen point is at the edge of the grid; larger penalties were not tried."
    return ""


def a_tuning_grid(run_dir: Path) -> tuple[str, str] | None:
    """Section 2's tuning grid, reported entire: every energy and thermal penalty multiplier of
    the resource-aware rule with its development mean split share on the nine ample conditions,
    hard violations and total penalty, the chosen setting marked."""
    found = _a_rstar_doc(run_dir)
    if not found:
        return None
    doc, where = found
    chosen = doc.get("resource_aware_canonical") or doc.get("resource_aware")
    rows = [
        [
            g.get("energy_multiplier", ""),
            g.get("thermal_multiplier", ""),
            _num4(g.get("mean_split_share")),
            g.get("hard_violations", ""),
            g.get("total_penalty", ""),
            "chosen" if chosen in (g.get("canonical"), g.get("spec")) else "",
        ]
        for g in doc.get("grid") or []
    ]
    cap = (
        "The entire tuning grid of the resource-aware rule (section 2, development parents, "
        "simulated): each energy and thermal penalty multiplier, its mean split share over the "
        "nine ample conditions, its hard violations and its total penalty. "
        f"Selection rule: {doc.get('selection_rule', 'not recorded')}. R* is "
        f"{doc.get('rstar_name', 'not recorded')}. From {where}."
        + a_grid_edge(doc.get("grid") or [], chosen)
    )
    return (
        _table(
            (
                "energy multiplier",
                "thermal multiplier",
                "mean split share (development)",
                "hard violations",
                "total penalty",
                "chosen",
            ),
            rows,
            numeric={0, 1, 2, 3, 4},
        ),
        cap,
    )


class AStudy(_Base):
    """Experiment A from ``run_a.sh`` output: ``rows.jsonl`` and ``analysis/summary.json``
    (python/oal/program/a_rules.py)."""

    letter = "a"

    def _summary(self, run_dir: Path) -> dict | None:
        return _json(run_dir / "analysis" / "summary.json")

    def status(self, run_dir: Path) -> Status:
        rows = run_dir / "rows.jsonl"
        if not rows.exists():
            return Status("not_run", {}, "no rows")
        s = self._summary(run_dir)
        n_rows = scan_rows(rows)
        if s is None:
            return Status("incomplete", {"rows": n_rows}, "rows present but no analysis written")
        counts = {
            "parents_planned": int(s.get("parents_planned", 0)),
            "parents_present": int(s.get("parents_complete", 0)),
            "rows": n_rows,
            "missing_cells": int(s.get("missing_cells", 0)),
        }
        if bad := analysis_problem(s, rows, run_dir):
            return Status("incomplete", counts, bad[0], (bad[1],))
        from . import a_rules

        if s.get("mode") == a_rules.DEVELOPMENT:
            return Status("development", counts, "development parents (split_dev) only")
        if s.get("confirmatory") and s.get("mode") == a_rules.EVALUATION:
            return Status("complete", counts, "complete held-out matrix")
        q = ("pilot", "archival prefix") if (run_dir / "archive.json").exists() else ("pilot",)
        return Status("incomplete", counts, str(s.get("status", "incomplete matrix")), q)

    def tables(self, run_dir: Path) -> list[Fragment]:
        st = self.status(run_dir).state
        path = run_dir / "analysis" / "table_a1.csv"
        if not path.exists():
            return []
        rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
        agg = [r for r in rows if r.get("condition", "").startswith("PRIMARY")]
        rstar = str((self._summary(run_dir) or {}).get("rstar") or "")
        # The deciding columns straight after the name, so a narrow screen shows them first.
        counts = {str(r.get("parents", "")) for r in agg}
        same = len(counts) == 1 and next(iter(counts)).isdigit()
        cols = (
            ("policy", "policy"),
            ("vs_static_pp", "vs static (pp)"),
            ("vs_local_pp", "vs local (pp)"),
            ("vs_rstar_pp", f"vs R* ({rstar}) (pp)" if rstar else "vs R* (pp)"),
            ("mean_split_share", "split share"),
            ("mean_on_time_share", "on-time share"),
            ("p5_split_share", "p5"),
            ("bottom5_mean_split_share", "bottom 5%"),
            ("hard_violations", "violations"),
            ("reserve_crossings", "reserve crossings"),
        ) + ((("parents", "parents"),) if not same else ())
        html = _table(
            [c[1] for c in cols],
            [
                [f"{int(v):,}" if (v := str(r.get(k, ""))).isdigit() else v for k, _ in cols]
                for r in agg
            ],
            numeric=set(range(1, len(cols))),
        )
        cap = (
            "Table A1, primary aggregate (nine ample conditions, weight 1/9 each)"
            + (f", {int(next(iter(counts))):,} parents for every policy. " if same else ". ")
            + "Split share "
            "and on-time share are means over parents (0 to 1); differences are points with "
            "Bonferroni-adjusted intervals over 15 comparisons. p5 is the 5th percentile of the "
            "per-parent split share and bottom 5% the mean of the worst 5% of parents. "
            "Violations count hard violations over all 36 conditions; reserve crossings are "
            f"counted over the nine ample conditions only. R* is {rstar or 'not recorded'}. "
            f"{len(rows)} rows in runs/program/a/{run_dir.name}/analysis/table_a1.csv include "
            "every condition."
        )
        out = [Fragment("table", html, cap, "simulated", st)]
        res = a_resource_table(agg, rows)
        if res:
            out.append(
                Fragment(
                    "table",
                    res,
                    "Costs and resources, the rest of Table A1's registered columns (section 2). "
                    "Fallbacks are a total over all 36 conditions. Control bytes and duplicate "
                    "compute are means per episode over the nine ample conditions. The thermal "
                    "columns come from the coupled-resources family alone (its three ample "
                    "conditions), the only family with modelled battery and heat. Throttled time "
                    "is summed over the three island nodes. Reserve crossings are in Table A1. "
                    f"Every condition is in runs/program/a/{run_dir.name}/analysis/table_a1.csv.",
                    "simulated",
                    st,
                )
            )
        grid = a_tuning_grid(run_dir)
        if grid:
            out.append(Fragment("table", grid[0], grid[1], "simulated", st))
        pairs = a_other_pairs(self._summary(run_dir) or {})
        if pairs:
            out.append(
                Fragment(
                    "table",
                    _table(
                        ("comparison", "difference (pp), Bonferroni-adjusted interval", "parents"),
                        pairs,
                        numeric={1, 2},
                    ),
                    a_other_pairs_caption(len(pairs), run_dir.name, self._summary(run_dir) or {}),
                    "simulated",
                    st,
                )
            )
        u = (self._summary(run_dir) or {}).get("uncut_ratio")
        if u:
            out.append(
                Fragment(
                    "table",
                    a_uncut_table(u),
                    "Table A2: the uncut comparison of Figure A3, shown separately and as "
                    "numbers. For each parent and ample condition, the rule's split share in the "
                    "cut run over its own split share in the uncut condition of the same family "
                    "and cut length; pairs whose uncut share is zero are omitted and counted.",
                    "simulated",
                    st,
                )
            )
        return out

    def figures(self, run_dir: Path) -> list[Fragment]:
        st = self.status(run_dir).state
        d = run_dir / "analysis"
        out = []
        forest = self._forests(run_dir, st)
        uncut = bool((self._summary(run_dir) or {}).get("uncut_ratio"))
        for name, cap in (
            ("fig_a1_vs_local.svg", "Figure A1: paired differences against local-only."),
            ("fig_a1_vs_static.svg", "Figure A1: paired differences against static placement."),
            ("fig_a3", ""),
            ("fig_a3_uncut.svg", "Figure A3: the uncut comparison, shown separately."),
        ):
            if name.startswith("fig_a1") and forest:
                out.append(forest.pop(0))
                continue
            if name == "fig_a3":
                f = self._a3_figure(d, st)
                if f:
                    out.append(f)
                continue
            if name == "fig_a3_uncut.svg" and uncut:
                continue  # shown as numbers (Table A2), not as a crowded figure
            f = _svg_fragment(d / name, cap, "simulated", st)
            if f:
                out.append(replace(f, html=self._legend(run_dir, f.html) + f.html))
        out[2:2] = [
            replace(f, html=self._legend(run_dir, f.html) + f.html)
            for f in self._a2_figures(run_dir, st)
        ]
        return out

    def _forests(self, run_dir: Path, st: str) -> list[Fragment]:
        """Figure A1 as horizontal forest plots from analysis/table_a1.csv, the deciding
        aggregate first; [] when the table cannot be read (the analysis's own SVGs are shown)."""
        path = run_dir / "analysis" / "table_a1.csv"
        if not path.exists():
            return []
        table = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
        names = [p.get("name", "") for p in (self._summary(run_dir) or {}).get("policies") or []]
        adaptive = [n for n in names if n not in A_CONTROLS]
        n = (self._summary(run_dir) or {}).get("parents_complete")
        out = []
        for column, base, label in (
            ("vs_local_pp", "local_only", "local-only"),
            ("vs_static_pp", "static_split", "static placement"),
        ):
            rows = [
                (c, [x for x in xs if x[0] in adaptive]) for c, xs in a_forest_data(table, column)
            ]
            svg = a_forest_svg([r for r in rows if r[1]], names, base)
            if not svg:
                return []
            out.append(
                Fragment(
                    "figure",
                    self._legend(run_dir, svg) + svg,
                    f"Figure A1: paired differences against {label}"
                    + (f", {n:,} parents" if isinstance(n, int) else "")
                    + ". The aggregate that decides the hypothesis comes first, with its "
                    "Bonferroni-adjusted interval over 15 comparisons; then each ample family and "
                    "cut length with a descriptive marginal 95% interval. Vertical reference "
                    "lines at -2, 0 and +5 points. From "
                    f"runs/program/a/{run_dir.name}/analysis/table_a1.csv.",
                    "simulated",
                    st,
                )
            )
        return out

    def _a3_figure(self, d: Path, st: str) -> Fragment | None:
        """Figure A3 as two panels with one legend of line samples: against static placement
        first (the comparison that decides the hypothesis), then against local-only."""
        from ..report.svg import line_swatch

        panels = [
            f
            for name in ("fig_a3_vs_static.svg", "fig_a3_vs_local.svg")
            if (f := _svg_fragment(d / name, "", "simulated", st))
        ]
        if not panels:
            return None
        both = "".join(f.html for f in panels)
        names = [p.get("name", "") for p in (self._summary(d.parent) or {}).get("policies") or []]
        items = [
            f"<li>{line_swatch(i)}<span>{escape(n)}</span></li>"
            for i, n in enumerate(names)
            if n and f"<title>{escape(n)} " in both
        ]
        legend = f"<ul class=legend>{''.join(items)}</ul>" if items else ""
        which = (
            "against static placement (first; the comparison that decides the hypothesis) and "
            "against local-only"
            if len(panels) == 2
            else "against "
            + ("static placement" if (d / "fig_a3_vs_static.svg").exists() else "local-only")
        )
        return Fragment(
            "figure",
            legend + "<div class=panels>" + both + "</div>",
            f"Figure A3: distribution of paired outcomes, {which}.",
            "simulated",
            st,
        )

    def _legend(self, run_dir: Path, svg: str) -> str:
        """An HTML legend of the policies an A figure draws (marker and colour of its series,
        as a_rules assigns them by policy order), so identity never rests on a tooltip."""
        from ..report.svg import legend_swatch

        names = [p.get("name", "") for p in (self._summary(run_dir) or {}).get("policies") or []]
        items = [
            f"<li>{legend_swatch(i)}<span>{escape(n)}</span></li>"
            for i, n in enumerate(names)
            if n and f"<title>{escape(n)} " in svg
        ]
        return f"<ul class=legend>{''.join(items)}</ul>" if items else ""

    def _funnel(self, run_dir: Path) -> Mapping | None:
        c = (self._summary(run_dir) or {}).get("funnel_check")
        return c if isinstance(c, Mapping) else None

    def figure_a2_note(self, run_dir: Path) -> str:
        """Why Figure A2 is withheld, or "" when the funnel check of amendment 5 passed by the
        cut end or through the deadline (a_rules.funnel_check)."""
        c = self._funnel(run_dir)
        if c is not None and (c.get("nested_by_cut_end") or c.get("nested_through_deadline")):
            return ""
        if c is None:
            why = "the analysis records no funnel check (amendment 5)"
        else:
            bad = c.get("rows_not_nested_through_deadline") or []
            n = c.get("rows_checked")
            why = (
                f"the funnel check over {f'{n:,}' if isinstance(n, int) else '?'} rows found "
                "accepted ⊆ "
                f"staged ⊆ finished violated by the cut end ({c.get('rows_accepted_staged_after_cut', '?')} "
                f"rows) and through the deadline ({len(bad)}"
                f"{'+' if len(bad) >= 20 else ''} rows listed)"
            )
        return (
            f"Figure A2 (finished, staged and accepted shares) is withheld: {why}. Missing "
            "staging evidence blocks Figure A2 independently of the other outputs."
        )

    def _a2_figures(self, run_dir: Path, st: str) -> list[Fragment]:
        """Figure A2 under amendment 5: the funnel by the cut end when it nests; otherwise, when
        staging through the deadline nests, the funnel through the deadline with staging by the
        cut end shown apart; all on-time credit always apart."""
        c = self._funnel(run_dir)
        if c is None or not (c.get("nested_by_cut_end") or c.get("nested_through_deadline")):
            return []
        d = run_dir / "analysis"
        by_cut = bool(c.get("nested_by_cut_end"))
        n = c.get("rows_checked", "?")
        verified = f"Nesting verified from events over {n:,} rows" if isinstance(n, int) else ""
        funnel = (
            ("fig_a2_finished.svg", "finished on the island inside the cut"),
            (
                "fig_a2_staged.svg" if by_cut else "fig_a2_staged_by_deadline.svg",
                "staged by the cut end" if by_cut else "staged by the deadline",
            ),
            ("fig_a2_accepted.svg", "accepted (credited on time from such an attempt)"),
        )
        out = []
        for name, stage in funnel:
            f = _svg_fragment(
                d / name,
                f"Figure A2: funnel stage, {stage}, by return regime"
                + ("" if by_cut else " (funnel read through staging by the deadline)")
                + (f". {verified}." if verified and not out else "."),
                "simulated",
                st,
            )
            if f:
                out.append(f)
        if not by_cut:
            rows_after = c.get("rows_accepted_staged_after_cut", "?")
            f = _svg_fragment(
                d / "fig_a2_staged.svg",
                "Figure A2: staging by the cut end, shown separately because it does not nest "
                "(amendment 5; credit is never reduced).",
                "simulated",
                st,
            )
            if f:
                if f"{rows_after} rows" not in _svg_desc(f.html):  # else the figure says it
                    f = replace(
                        f,
                        caption=f.caption[:-1] + f": in {rows_after} rows accepted results "
                        f"worth {c.get('value_accepted_staged_after_cut', 0):g} were first "
                        "staged after the cut end and still earned credit.",
                    )
                out.append(f)
        f = _svg_fragment(
            d / "fig_a2_on_time.svg",
            "Figure A2: on-time credit outside the funnel.",
            "simulated",
            st,
        )
        if f:
            out.append(f)
        return a2_shared_once(out)

    def claims(self, run_dir: Path) -> list[Claim]:
        st = self.status(run_dir)
        if st.state != "complete":
            return not_available("a", st)
        s = self._summary(run_dir) or {}
        q = s.get("qualification", {})
        qual = q.get("qualifying", [])
        outcome = (
            "supported: " + ", ".join(qual)
            if q.get("primary_hypothesis_supported")
            else "not supported"
        )
        d, r = DECISIONS["a"][0]
        return [Claim(d, r, outcome, "simulated", st.state, a_reading(s))]

    def short_verdict(self, run_dir: Path) -> str:
        q = (self._summary(run_dir) or {}).get("qualification") or {}
        if not q.get("primary_hypothesis_supported"):
            return "Not supported"
        qual = [str(x) for x in q.get("qualifying") or []]
        text = "Supported: " + ", ".join(qual)
        return text if len(text) <= VERDICT_MAX else f"Supported: {len(qual)} rules qualify"

    def headline(self, run_dir: Path) -> str:
        s = self._summary(run_dir) or {}
        best = a_best_vs_static(s)
        if best is None:
            return ""
        name, (est, lo, hi, n) = best
        return (
            f"Best rule {name} minus static placement: {est:+.2f} points [{lo:+.2f}, {hi:+.2f}] "
            f"(Bonferroni-adjusted), n = {_num(n)} parents; at least +5 required."
        )

    def cost(self, run_dir: Path) -> dict | None:
        s = self._summary(run_dir) or {}
        c = s.get("cost")
        if not c or not c.get("worker_seconds_per_scored_row"):
            return None
        return {
            "seconds_per_unit": float(c["worker_seconds_per_scored_row"]),
            # Wall time times the sweep's workers, not process CPU time.
            "clock": "worker",
            "unit": "scored row",
            "threads": int(c.get("workers") or 0),
            "label": c.get("label", "measured"),
        }

    def underpowered(self, dev_dir: Path) -> list[str]:
        """Decisions flagged underpowered before opening: the development sizing (1.34 ×
        pilot SD) requires more than the 1,024 planned parents."""
        s = self._summary(dev_dir) or {}
        ss = s.get("sample_size") or {}
        out = []
        for p, v in (ss.get("per_policy") or {}).items():
            if int(v.get("n", 0)) > 1024:
                out.append(f"{p} (requires {v['n']} parents)")
        return out


A_LOCAL, A_STATIC = "local_only", "static_split"


def a_pair(s: Mapping, p: str, b: str) -> tuple[float, float, float, int] | None:
    """``p`` minus ``b`` on A's primary aggregate, points, with its Bonferroni-adjusted interval
    and parent count, from the summary's ``pairwise_adjusted`` (either orientation)."""
    for e in s.get("pairwise_adjusted") or []:
        n = int(e.get("parents") or 0)
        if e.get("policy") == p and e.get("baseline") == b:
            return float(e["estimate_pp"]), float(e["lower_pp"]), float(e["upper_pp"]), n
        if e.get("policy") == b and e.get("baseline") == p:
            return -float(e["estimate_pp"]), -float(e["upper_pp"]), -float(e["lower_pp"]), n
    return None


def a_other_pairs(s: Mapping) -> list[list[str]]:
    """The registered pairwise comparisons Table A1 does not show (neither side a control or
    R*), from the summary's ``pairwise_adjusted``, by display name in recorded orientation:
    ``[policy minus baseline, estimate with its Bonferroni-adjusted interval, parents]``."""
    names = {p.get("spec"): p.get("name") for p in s.get("policies") or []}
    shown = {A_LOCAL, A_STATIC, str(s.get("rstar") or "")}
    out = []
    for e in s.get("pairwise_adjusted") or []:
        a = str(names.get(e.get("policy")) or e.get("policy"))
        b = str(names.get(e.get("baseline")) or e.get("baseline"))
        if {e.get("policy"), e.get("baseline"), a, b} & shown:
            continue
        try:
            est, lo, hi = (float(e[k]) for k in ("estimate_pp", "lower_pp", "upper_pp"))
        except (KeyError, TypeError, ValueError):
            continue
        out.append([f"{a} − {b}", f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}]", _num(e.get("parents"))])
    return out


def a_other_pairs_caption(n: int, run_name: str, s: Mapping) -> str:
    """Table A5's caption. It says that the pairs decide nothing only when the summary's
    qualification records that no rule met conditions 1 to 3 (no highest-mean eligible rule)."""
    q = s.get("qualification") or {}
    idle = bool(q) and q.get("best_eligible") is None and not q.get("qualifying")
    return (
        f"The {_count_words(n).lower()} registered pairwise comparisons that Table A1 does not "
        "show, so that all 15 are on the page: points of split share on the primary aggregate "
        "with Bonferroni-adjusted intervals over 15 comparisons, from "
        f"runs/program/a/{run_name}/analysis/summary.json."
        + (
            " They decide nothing here: the hypothesis compares each rule with the controls and "
            "with the highest-mean eligible rule, and no rule met the first three conditions, so "
            "none was eligible or qualified."
            if idle
            else ""
        )
    )


def _a_adaptive(s: Mapping) -> list[tuple[str, Mapping]]:
    """The adaptive rules' qualification checks, by display name, in policy order."""
    names = {p.get("spec"): p.get("name") for p in s.get("policies") or []}
    checks = (s.get("qualification") or {}).get("checks") or {}
    return [(str(names.get(k) or k), v) for k, v in checks.items() if isinstance(v, Mapping)]


def a_best_vs_static(s: Mapping) -> tuple[str, tuple[float, float, float, int]] | None:
    """The adaptive rule with the largest mean gain over static placement, with that gain."""
    best = None
    for name, c in _a_adaptive(s):
        pair = a_pair(s, name, A_STATIC)
        if pair is not None and (best is None or pair[0] > best[1][0]):
            best = (name, pair)
    return best


def a_reading(s: Mapping) -> str:
    """A's result in words: which condition of the rule failed and by how much, whether the
    adaptive rules beat local-only, and whether the second question arises."""
    q = s.get("qualification") or {}
    adaptive = _a_adaptive(s)
    parts = []
    best = a_best_vs_static(s)
    if not q.get("primary_hypothesis_supported") and best is not None:
        name, (est, lo, hi, n) = best
        parts.append(
            f"The best rule, {name}, gains {est:+.2f} points [{lo:+.2f}, "
            f"{hi:+.2f}] over static placement (Bonferroni-adjusted, n = {_num(n)}); at least 5 were "
            "required."
        )
    elif q.get("primary_hypothesis_supported"):
        parts.append("Supported by " + ", ".join(q.get("qualifying") or []) + ".")
    if adaptive:
        beat = [n for n, c in adaptive if (c.get("lower_vs_local_pp") or 0) > 0]
        k = len(adaptive)
        parts.append(
            f"All {k} adaptive rules beat local-only (adjusted lower bounds above zero)."
            if len(beat) == k
            else f"{len(beat)} of {k} adaptive rules beat local-only (adjusted lower bounds "
            "above zero)."
        )
    if q.get("qualifying") and len(q["qualifying"]) > 0:
        near = [n for n, c in adaptive if c.get("c4_within_2_of_best")]
        parts.append(
            "Second question (is a more complex rule justified when a simpler one lies within "
            "two points of the best?): rules within two points of the best: "
            + (", ".join(near) or "none")
            + "."
        )
    else:
        parts.append(
            "The second question (is a more complex rule justified when a simpler one lies within "
            "two points of the best?) is asked only among qualifying rules; none qualified, so "
            "it does not arise."
        )
    verdict = str(s.get("verdict", ""))
    i = verdict.find("Declared before opening")
    if i >= 0:
        parts.append(verdict[i:])
    return " ".join(parts)


def _b_longer(a, b) -> bool:
    """A demonstrated range ``a`` is longer than ``b`` (None: no demonstrated range). The
    convention disclosed before opening (:data:`B_CONVENTION_ENTRY`, :func:`b_convention_text`):
    an empty demonstrated prefix ranks below any nonempty one, including zero alone."""
    return a is not None and (b is None or a > b)


# The number of the deviation-log entry that discloses the empty-prefix convention
# (docs/amendments-before-freeze.md). The page states the convention only where it decides a
# comparison, and then cites this entry; the report refuses to build when the cited entry is not
# in the log on the page (:func:`check_citations`), and the evaluation freeze and the repository
# gate refuse when it is not set or names a missing or unrelated entry (:func:`b_convention_problem`).
B_CONVENTION_ENTRY: int | None = 162
B_CONVENTION_LEAD = "Convention (deviation-log entry"
B_EMPTY_PREFIX_RULE = (
    "a policy with no demonstrated range ranks below any policy with one, including a range of "
    "0 minutes only. Such a comparison is coverage of zero, or of a range, versus no "
    "demonstrated range: it supplies no positive blackout duration and no numerical difference "
    "from an undefined endpoint. Every result this convention decides is marked where it is "
    "stated."
)


def b_convention_text() -> str:
    """The convention's one sentence, citing :data:`B_CONVENTION_ENTRY` by number."""
    n = "not numbered" if B_CONVENTION_ENTRY is None else str(B_CONVENTION_ENTRY)
    return f"{B_CONVENTION_LEAD} {n}, disclosed before opening): {B_EMPTY_PREFIX_RULE}"


# B's design limitation, found after the run (entry 188 of the post-run supplement), in the
# adviser's exact words: shown beside the primary verdict of a complete B. The verdict stays.
B_DESIGN_ENTRY = 188
B_DESIGN_LIMIT = (
    "We found after the run that the registered design made the primary hypothesis effectively "
    "unattainable. Even without a communication gap, lost inputs defeat trust, late replies "
    "delay ordinary retries, and a return forecast ten minutes late can delay a deadline-aware "
    "retry beyond the last feasible start. Under the prescribed mix of incidents, expected "
    "success was roughly one third, two thirds and eight ninths respectively, far below the 627 "
    "successes in 640 episodes needed to demonstrate 95% reliability."
)
# The same qualification, short, for the opening table's main limit.
B_DESIGN_LIMIT_SHORT = (
    "Found after the run: the registered design made the primary hypothesis effectively "
    "unattainable; expected success was about one third, two thirds and eight ninths for "
    "trust, ordinary and deadline-aware querying, against 627 of 640 needed"
)
# What the fractions are, and what they are not (the adviser's precision).
B_DESIGN_PRECISION = (
    "These fractions are expectations of the design, not ceilings on a finite sample: "
    "variation in service times let some affected episodes succeed. The registered verdict, "
    "\u201cHypothesis not observed\u201d, every episode, the thresholds and the range rule are "
    "kept. These results cannot establish how well deadline-aware querying would work with a "
    "different forecast or retry rule."
)
# Table B2's note at gap 0: why each policy fails there, from the design (entry 188).
B_GAP0_DESIGN = (
    "Post-run note: at gap 0 these failures follow from the registered design, not from a "
    "defect of the run. By design, trust is expected to succeed only when the receipt, not the "
    "input, was lost (about one third of parents). Ordinary querying is expected to fail when "
    "the status reply is late (about one third). Deadline-aware querying is expected to fail "
    "when the reply is late and the return forecast is ten minutes late (about one ninth), "
    "because it retries one minute before the forecast's last feasible start. These are design "
    "expectations, not ceilings: variation in service times let some affected episodes "
    "succeed. None of the three could be expected to reach 627 of 640 under this design"
)


def b_design_block(evidence: str = "simulated") -> Block:
    """B's design limitation as a block beside the primary verdict (:data:`B_DESIGN_LIMIT`)."""
    return Block(
        "Design limitation found after the run",
        f"<p><strong>{escape(B_DESIGN_LIMIT)}</strong></p><p>{escape(B_DESIGN_PRECISION)}"
        + (
            f" Entry {B_DESIGN_ENTRY}, written after the run, records it (After the run)."
            if _after_cite(B_DESIGN_ENTRY)
            else ""
        )
        + "</p>",
        evidence,
    )


def b_trace_note(rows: Path) -> str:
    """Why B keeps no traces: section 3 asks for none, and a trace would be owed only for a hard
    violation or an invariant failure; whether any row of B records one (a post-run count over
    ``rows.jsonl``, read without parsing every row). "" when there are no rows."""
    if not rows.exists():
        return ""
    n = bad = 0
    rx = re.compile(rb'"(?:hard_violations|invariant_failures)":\s*(?:[1-9]|\[\s*[^\]\s])')
    with rows.open("rb") as fh:
        for line in fh:
            if line.strip():
                n += 1
                bad += bool(rx.search(line))
    head = "B keeps no traces: section 3 asks for none"
    if bad:
        return (
            f"{head}, but {bad:,} of its {n:,} rows record a hard violation or an invariant "
            "failure (a post-run count from the rows)."
        )
    return (
        f"{head}, and no hard violation or invariant discrepancy occurred: hard_violations and "
        f"invariant_failures are 0 in all {n:,} rows (a post-run count from the rows)."
    )


def b_convention_note(qd: object, comp: object) -> str:
    """How a comparison the empty-prefix convention decides is marked (:func:`b_convention_text`):
    deadline-aware querying has a range (``qd``) and the comparator none. "" for any other
    comparison."""
    if qd is None or comp is not None:
        return ""
    if float(qd) == 0:
        return "coverage of zero versus no demonstrated range"
    return "against no demonstrated range: no numerical difference"


def _b_range(v: object) -> str:
    """A demonstrated range in words: none, zero alone, or from zero to its last passing gap."""
    if v is None:
        return "no demonstrated range"
    return "0 minutes only" if float(v) == 0 else f"0 to {float(v):g} minutes"


def b_convention_decides(g: Mapping[tuple[str, str, str], object], regimes) -> bool:
    """True when the empty-prefix convention decides one of the shown comparisons."""
    return any(
        b_convention_note(g.get(("query_deadline", w, r)), g.get((c, w, r)))
        for w, r in regimes
        for c in ("trust", "query_first")
    )


def b_regime_table(g: Mapping[tuple[str, str, str], object], regimes) -> str:
    """B's primary comparisons as a small table: per fixed-deadline regime, each policy's
    demonstrated range and whether deadline-aware querying is longer than each comparator, a
    comparison the empty-prefix convention decides carrying its mark."""
    rows = []
    for w, r in regimes:
        qd = g.get(("query_deadline", w, r))
        row = [f"{w}/{r}", _b_range(qd)]
        row += [_b_range(g.get((c, w, r))) for c in ("trust", "query_first", "retry_immediately")]
        for c in ("trust", "query_first"):
            note = b_convention_note(qd, g.get((c, w, r)))
            row.append(
                ("yes" if _b_longer(qd, g.get((c, w, r))) else "no") + f" ({note})" * bool(note)
            )
        rows.append(row)
    return _table(
        (
            "regime (workload/relay)",
            "deadline-aware querying",
            "trust",
            "ordinary querying",
            "immediate retry",
            "longer than trust",
            "longer than ordinary querying",
        ),
        rows,
    )


def _b_retry_fact(g: Mapping[tuple[str, str, str], object], regimes) -> str:
    """Where immediate retry has a range, and whether it is the only policy that has one."""
    has = {
        p: [f"{w}/{r}" for w, r in regimes if g.get((p, w, r)) is not None]
        for p in ("query_deadline", "trust", "query_first", "retry_immediately")
    }
    retry = has.pop("retry_immediately")
    where = f"in {len(retry)} of {len(regimes)} regimes" + (
        f" ({', '.join(retry)})" if retry else ""
    )
    if retry and not any(has.values()):
        return f"Only immediate retry has a demonstrated range, {where}."
    return f"Immediate retry has a demonstrated range {where}."


def b_primary_regimes(g: Mapping[tuple[str, str, str], object], regimes) -> list[str]:
    """The fixed-deadline regimes where B's primary hypothesis holds: deadline-aware querying's
    demonstrated range is longer than unconditional trust's and longer than ordinary querying's,
    both in that one regime. The registered words are "longer than unconditional trust or
    ordinary querying"; the verdict requires both, the reading that can only withhold the
    claim (decided before evaluation), and :func:`b_primary_reading` shows each comparator."""
    return [
        f"{w}/{r}"
        for w, r in regimes
        if _b_longer(g.get(("query_deadline", w, r)), g.get(("trust", w, r)))
        and _b_longer(g.get(("query_deadline", w, r)), g.get(("query_first", w, r)))
    ]


def b_primary_outcome(g: Mapping[tuple[str, str, str], object], regimes) -> str:
    """B's primary result: the regimes where deadline-aware querying is longer than both
    comparators. A regime where either comparison is decided by the empty-prefix convention
    (a comparator with no demonstrated range) carries the convention's mark
    (:func:`b_convention_note`); "not observed" when there is none."""
    hits = b_primary_regimes(g, regimes)
    if not hits:
        return "not observed"

    def mark(h: str) -> str:
        w, r = h.split("/")
        qd = g.get(("query_deadline", w, r))
        notes = dict.fromkeys(
            n for c in ("trust", "query_first") if (n := b_convention_note(qd, g.get((c, w, r))))
        )
        return f" ({'; '.join(notes)})" if notes else ""

    return "longer demonstrated range in " + ", ".join(h + mark(h) for h in hits)


def b_primary_reading(g: Mapping[tuple[str, str, str], object], regimes) -> str:
    """B's primary hypothesis against each comparator separately, in a few sentences: the
    regimes, the reason when no range exists to compare, immediate retry's ranges, and the
    empty-prefix convention only when it decides a comparison. The per-regime ranges are
    :func:`b_regime_table`. The verdict (:func:`b_primary_regimes`) requires deadline-aware
    querying to be longer than both comparators in one regime."""

    def where(comp: str) -> str:
        hit = [
            f"{w}/{r}"
            for w, r in regimes
            if _b_longer(g.get(("query_deadline", w, r)), g.get((comp, w, r)))
        ]
        return ", ".join(hit) if hit else "in no regime"

    used = (
        f"The rule uses the {len(regimes)} fixed-deadline regimes (workload/relay) "
        + ", ".join(f"{w}/{r}" for w, r in regimes)
        + "."
    )
    qd = [g.get(("query_deadline", w, r)) for w, r in regimes]
    comps = [g.get((c, w, r)) for c in ("trust", "query_first") for w, r in regimes]
    if regimes and all(v is None for v in qd + comps):
        head = (
            "Deadline-aware querying, trust and ordinary querying all fail the 95% "
            f"target at gap 0 in all {len(regimes)} fixed-deadline regimes, so none has a range "
            "to compare. The hypothesis needs deadline-aware querying to be longer than both "
            "trust and ordinary querying in the same fixed-deadline regime (entry 128)."
        )
    else:
        head = (
            f"Deadline-aware querying is longer than trust in: {where('trust')}. It is longer "
            f"than ordinary querying in: {where('query_first')}. The verdict requires both in "
            'one regime: the registered "or" is read as longer than each comparator, the '
            "reading that can only withhold the claim. Differing endpoints alone do not "
            "establish superiority."
        )
    parts = [head, _b_retry_fact(g, regimes), used]
    if b_convention_decides(g, regimes):
        parts.append(b_convention_text())
    return " ".join(parts)


_B_POLICY_ORDER = {"query_deadline": 0, "trust": 1, "query_first": 2, "retry_immediately": 3}
B_FIXED_DEADLINE_MIN = 60  # section 3: each background job is due 60 minutes after release


def _gb(v: object) -> str:
    return f"{v / 1e9:.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else ""


def b_design_notes(cells: Sequence[Mapping], gap0: bool = False) -> list[str]:
    """What the fixed-deadline cells show about the design rather than the policies: with
    ``gap0`` (a complete run), why the primary comparison's policies fail at gap 0 when any of
    them does (:data:`B_GAP0_DESIGN`, entry 188); relays that made no difference; and gaps every
    policy fails by the service floor."""
    fixed = [c for c in cells if c.get("deadline_mode") == "fixed"]
    out = []
    fails0 = any(
        float(c.get("gap_minutes") or -1) == 0
        and c.get("policy") in ("trust", "query_first", "query_deadline")
        and str(c.get("clears_95", "")).strip().lower() == "no"
        for c in fixed
    )
    if gap0 and fails0:
        out.append(B_GAP0_DESIGN + _after_cite(B_DESIGN_ENTRY) + ".")
    by = {}
    for c in fixed:
        by[(c["policy"], c["workload"], c["gap_minutes"], c["relay"])] = c.get("successes")
    pairs = [
        (k, by.get((*k, "shared")))
        for k in {(p, w, g) for p, w, g, r in by if r == "reserved"}
        if (*k, "shared") in by
    ]
    if pairs and all(by[(*k, "reserved")] == v for k, v in pairs):
        out.append(
            f"Under fixed deadlines the relay regime made no difference in this run: reserved "
            f"and shared relays gave identical success counts in all {len(pairs)} comparisons, "
            "so each pair of fixed-deadline decisions that differs only by relay is one result "
            "shown twice."
        )
    gaps = sorted({float(c["gap_minutes"]) for c in fixed})
    floor = [
        g
        for g in gaps
        if g > B_FIXED_DEADLINE_MIN
        and all(
            int(c.get("successes") or 0) == 0
            and int(c.get("fail_service_floor") or 0) == int(c.get("trials") or -1)
            for c in fixed
            if float(c["gap_minutes"]) == g
        )
    ]
    if floor:
        gs = " and ".join(f"{g:g}" for g in floor)
        out.append(
            f"At gaps of {gs} minutes every policy fails in every fixed-deadline regime, and every "
            "episode misses the 90% service floor. Background jobs are due "
            f"{B_FIXED_DEADLINE_MIN} minutes after release (section 3), so much of the work "
            "released during a gap longer than that cannot reach ground in time whatever the "
            "recovery policy does: a floor set by the design, not a finding about recovery "
            "policies."
        )
    return out


# B's policies in plain words, for the opening.
B_POLICY_WORDS = {
    "query_deadline": "deadline-aware querying",
    "trust": "trust",
    "query_first": "ordinary querying",
    "retry_immediately": "immediate retry",
}


def _b_identical_relays(cells: Sequence[Mapping], pol: str, wl: str, relays) -> bool:
    """Every fixed-deadline gap gave the same success count under each relay, for this policy
    and workload (Table B1's cells): one result, not one per relay."""
    by: dict[str, dict[float, object]] = {}
    for c in cells:
        if (c.get("policy"), c.get("workload"), c.get("deadline_mode")) == (pol, wl, "fixed"):
            by.setdefault(str(c.get("relay")), {})[float(c.get("gap_minutes") or 0)] = c.get(
                "successes"
            )
    got = [by.get(r) for r in relays]
    return len(got) > 1 and all(g for g in got) and all(g == got[0] for g in got)


def b_regime_answers(ranges: Sequence[Mapping], cells: Sequence[Mapping]) -> list[tuple]:
    """B's fixed-deadline answer per policy and workload: ``(policy, workload, relay text,
    longest gap or None, identical)``, relays merged when they share a range; ``identical`` when
    their success counts also agree at every gap."""
    fixed = [r for r in ranges if r.get("deadline_mode") == "fixed"]
    out = []
    pols = sorted({r["policy"] for r in fixed}, key=lambda p: _B_POLICY_ORDER.get(p, 9))
    for pol in pols:
        wls = sorted(
            {r["workload"] for r in fixed if r["policy"] == pol}, key=lambda w: w != "light"
        )
        for wl in wls:
            mine = {
                r["relay"]: r.get("longest_demonstrated_gap_min")
                for r in fixed
                if r["policy"] == pol and r["workload"] == wl
            }
            relays = sorted(mine)
            if len(set(mine.values())) == 1:
                same = _b_identical_relays(cells, pol, wl, relays)
                out.append((pol, wl, " and ".join(relays), mine[relays[0]], same))
            else:
                out += [(pol, wl, rel, mine[rel], False) for rel in relays]
    return out


def b_headline(ranges: Sequence[Mapping], cells: Sequence[Mapping], parents: int) -> str:
    """B's answer in minutes for the opening: each policy's demonstrated range under fixed
    deadlines (the principal result), relays counted once when they gave identical counts, and
    the policies that fail the target even at gap 0 in every regime."""
    rows = b_regime_answers(ranges, cells)
    if not rows:
        return ""
    held, none_anywhere = [], []
    for pol in dict.fromkeys(r[0] for r in rows):
        mine = [r for r in rows if r[0] == pol]
        if all(r[3] is None for r in mine):
            none_anywhere.append(B_POLICY_WORDS.get(pol, pol))
            continue
        parts = []
        for _, wl, rel, gap, same in mine:
            where = f"under the {wl} workload"
            relay = (
                f" ({rel} relays, identical fixed-deadline counts)"
                if same
                else (f" ({rel} relays)" if " and " in rel else f" ({rel} relay)")
            )
            if gap is None:
                parts.append(f"fails even at gap 0 {where}{relay}")
            else:
                parts.append(f"holds {_b_range(gap)} {where}{relay}")
        held.append(f"{B_POLICY_WORDS.get(pol, pol)} " + ", and ".join(parts))
    out = f"Fixed deadlines, 95% target, {parents:,} parents per cell (simulated): " + "; ".join(
        held
    )
    if none_anywhere:
        out += ("; " if held else "") + (
            f"{_and(none_anywhere)} {'fails' if len(none_anywhere) == 1 else 'fail'} even at gap "
            "0 in every regime"
        )
    return out + "."


class BStudy(_Base):
    """Experiment B from ``run_b.sh`` output: ``rows.jsonl`` and ``report/summary.json``
    (python/oal/program/b_gaps.py)."""

    letter = "b"

    @property
    def planned_rows(self) -> dict[str, int]:
        from . import b_gaps

        cells = len(b_gaps.POLICIES) * len(b_gaps.WORKLOADS) * len(b_gaps.RELAYS)
        cells *= len(b_gaps.MODES) * len(b_gaps.GAPS)
        return {"dev": b_gaps.DEV_PARENTS * cells, "eval": b_gaps.EVAL_PARENTS * cells}

    def _summary(self, run_dir: Path) -> dict | None:
        return _json(run_dir / "report" / "summary.json")

    def status(self, run_dir: Path) -> Status:
        rows = run_dir / "rows.jsonl"
        if not rows.exists():
            return Status("not_run", {}, "no rows")
        n_rows = scan_rows(rows)
        s = self._summary(run_dir)
        split = run_dir.name
        planned = self.planned_rows.get(split, 0)
        counts = {"rows": n_rows, "rows_planned": planned}
        if s is None:
            return Status("incomplete", counts, "rows present but no analysis written")
        if int(s.get("rows", -1)) != n_rows:
            return Status(
                "incomplete", counts, "the analysis does not match rows.jsonl", ("stale",)
            )
        if bad := analysis_problem(s, rows, run_dir):
            return Status("incomplete", counts, bad[0], (bad[1],))
        if s.get("split") == "dev":
            return Status("development", counts, "development parents (incident_dev) only")
        if s.get("split") == "eval" and s.get("complete") and n_rows == planned:
            return Status("complete", counts, "all 122,880 held-out episodes")
        q = ("pilot", "archival prefix") if (run_dir / "archive.json").exists() else ("pilot",)
        return Status("incomplete", counts, str(s.get("completeness", "incomplete")), q)

    def _cells(self, run_dir: Path) -> list[dict]:
        """Table B1's cells (report/table_b1.csv): one row per policy, workload, relay, deadline
        mode and gap, with successes, failure components and duplicate effort."""
        path = run_dir / "report" / "table_b1.csv"
        if not path.exists():
            return []
        return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))

    def tables(self, run_dir: Path) -> list[Fragment]:
        st = self.status(run_dir).state
        s = self._summary(run_dir)
        if not s:
            return []
        cells = self._cells(run_dir)
        ranges = {
            (r["policy"], r["workload"], r["relay"], r["deadline_mode"]): r
            for r in s.get("ranges", [])
        }
        keys = sorted(
            {k[:3] for k in ranges},
            key=lambda k: (_B_POLICY_ORDER.get(k[0], 9), k[1] != "light", k[2]),
        )

        def row(pol: str, wl: str, rel: str) -> tuple[list[str], str]:
            fixed = ranges.get((pol, wl, rel, "fixed")) or {}
            ret = next(
                (
                    v
                    for (p_, w_, r_, m), v in ranges.items()
                    if (p_, w_, r_) == (pol, wl, rel) and m != "fixed"
                ),
                {},
            )
            mine = [
                c
                for c in cells
                if (c.get("policy"), c.get("workload"), c.get("relay"), c.get("deadline_mode"))
                == (pol, wl, rel, "fixed")
            ]
            gap0 = next((c for c in mine if float(c.get("gap_minutes") or -1) == 0), None)
            trials = sum(int(c.get("trials") or 0) for c in mine)
            dup = sum(float(c.get("duplicate_worker_min_total") or 0) for c in mine)
            return [
                fixed.get("statement", ""),
                f"{gap0['successes']} of {gap0['trials']}" if gap0 else "",
                f"{dup / trials:.2f}" if trials else "",
                ret.get("statement", ""),
            ], str(fixed.get("reason", ""))

        body = []
        groups: dict[tuple[str, str], list[str]] = {}
        for pol, wl, rel in keys:
            groups.setdefault((pol, wl), []).append(rel)
        for (pol, wl), rels in groups.items():
            got = [row(pol, wl, rel) for rel in rels]
            # One row for relays that gave identical counts at every fixed gap and the same
            # results everywhere else: one result, not one per relay.
            if (
                len(rels) > 1
                and all(g == got[0] for g in got)
                and _b_identical_relays(cells, pol, wl, rels)
            ):
                cols, why = got[0]
                body.append(
                    [
                        pol,
                        (
                            f"{wl} workload, {' and '.join(rels)} relays (identical fixed-deadline "
                            "counts)"
                        ),
                    ]
                    + cols
                    + [why]
                )
                continue
            for rel, (cols, why) in zip(rels, got, strict=True):
                body.append([pol, f"{wl} workload, {rel} relay", *cols, why])
        out = [
            Fragment(
                "table",
                _table(
                    (
                        "policy",
                        "regime",
                        "fixed deadlines: demonstrated range (principal)",
                        "fixed, gap 0: successes",
                        "duplicate worker-minutes per episode (fixed)",
                        "return-aligned deadlines: demonstrated range (kept separate)",
                        "why (fixed deadlines)",
                    ),
                    body,
                    numeric={4},
                ),
                "Each policy and regime: the demonstrated range under fixed deadlines (the "
                "principal result, one registered decision per row) with the reason it ends, its "
                "successes at gap 0 (627 of 640 needed), the duplicate worker-minutes spent per "
                "episode over every fixed-deadline gap, and the range under return-aligned "
                "deadlines. Relays share one row when their fixed-deadline success counts are "
                "identical at every gap and the row's other columns agree; their return-aligned "
                "counts can still differ. "
                f"{escape(str(s.get('label', '')))} Every cell is in "
                f"runs/program/b/{run_dir.name}/report/table_b1.*.",
                "simulated",
                st,
                notes=tuple(b_design_notes(cells, gap0=st == "complete")),
            )
        ]
        cap_rows = [
            [
                c.get("workload", ""),
                reg.get("relay", ""),
                f"{reg.get('offered_load_ratio', float('nan')):.3f}",
                _gb(reg.get("available_bytes_per_contact")),
            ]
            for c in s.get("capacity") or []
            for reg in c.get("regimes", [])
        ]
        if cap_rows:
            out.append(
                Fragment(
                    "table",
                    _table(
                        ("workload", "relay", "offered-load ratio", "GB per contact"),
                        cap_rows,
                        numeric={2, 3},
                    ),
                    "Return capacity and offered-load ratio of every regime (from the run "
                    "manifest; scenario inputs, not outcomes).",
                    "illustrative",
                    st,
                )
            )
        return out

    def figures(self, run_dir: Path) -> list[Fragment]:
        st = self.status(run_dir).state
        d = run_dir / "report"
        out = []
        for name, cap in (
            ("figure_b1.svg", "Figure B1: unassisted success by gap, fixed deadlines."),
            ("figure_b2.svg", "Figure B2: return-aligned deadlines, kept separate."),
            ("figure_b3.svg", "Figure B3: failure causes by gap, fixed deadlines."),
            (
                "figure_b3_return_aligned.svg",
                "Figure B3: failure causes by gap, return-aligned deadlines.",
            ),
        ):
            f = _svg_fragment(d / name, cap, "simulated", st)
            if f:
                out.append(replace(_with_desc(f), html=b_panels(f.html)))
        return out

    def claims(self, run_dir: Path) -> list[Claim]:
        st = self.status(run_dir)
        if st.state != "complete":
            return not_available("b", st)
        s = self._summary(run_dir) or {}
        fixed = [r for r in s.get("ranges", []) if r.get("deadline_mode") == "fixed"]
        d, rule = DECISIONS["b"][0]
        shown = sum(1 for r in fixed if r.get("longest_demonstrated_gap_min") is not None)
        # One registered decision per policy and regime: each is a row of the range table,
        # with its reason, not repeated here.
        out = [
            Claim(
                d,
                rule,
                f"a demonstrated range in {shown} of {len(fixed)} fixed-deadline decisions",
                "simulated",
                st.state,
                "Each decision, its range and the reason it ends are rows of the range table "
                "below (relays with identical fixed-deadline counts share a row).",
            )
        ]
        g = {
            (r["policy"], r["workload"], r["relay"]): r.get("longest_demonstrated_gap_min")
            for r in fixed
        }

        regimes = sorted({(w, rel) for _, w, rel in g})
        d2, r2 = DECISIONS["b"][1]
        out.append(
            Claim(
                d2,
                r2,
                b_primary_outcome(g, regimes),
                "simulated",
                st.state,
                b_primary_reading(g, regimes),
                table_html=b_regime_table(g, regimes),
            )
        )
        return out

    def notes(self, run_dir: Path) -> list:
        """The design limitation found after the run, beside the primary verdict of a complete
        run (:func:`b_design_block`)."""
        if self.status(run_dir).state != "complete":
            return []
        return [b_design_block()]

    def headline(self, run_dir: Path) -> str:
        s = self._summary(run_dir) or {}
        trials = s.get("rows", 0) // max(1, int(s.get("cells") or 1))
        return b_headline(s.get("ranges") or [], self._cells(run_dir), trials)

    def short_verdict(self, run_dir: Path) -> str:
        """The primary hypothesis's result in a few words."""
        s = self._summary(run_dir) or {}
        fixed = [r for r in s.get("ranges", []) if r.get("deadline_mode") == "fixed"]
        g = {
            (r["policy"], r["workload"], r["relay"]): r.get("longest_demonstrated_gap_min")
            for r in fixed
        }
        regimes = sorted({(w, rel) for _, w, rel in g})
        hits = b_primary_regimes(g, regimes)
        if not hits:
            return "Hypothesis not observed"
        return f"Hypothesis holds in {len(hits)} of {len(regimes)} regimes"

    def cost(self, run_dir: Path) -> dict | None:
        s = self._summary(run_dir) or {}
        t = s.get("throughput_measured")
        if not t or not t.get("cpu_s_per_episode"):
            return None
        return {
            "seconds_per_unit": float(t["cpu_s_per_episode"]),
            "unit": "episode",
            "threads": int(t.get("workers") or 0),
            "label": "measured",
        }


# Experiment E in plain words: the convergence criteria of section 6 and the arm names.
E_CRITERIA = {
    "charge": ("charge", "per-node charge changed by 0.5% of capacity or more"),
    "temperature": ("temperature", "per-node temperature changed by 0.5 K or more"),
    "pending_work": (
        "pending work",
        "pending work changed by 1% of a cycle's offered work or more",
    ),
    "backlog_growth": ("backlog growth", "the unresolved transaction backlog grew"),
    "bus_violation": ("bus violation", "a bus violation persisted"),
}


def e_arm_label(arm: str) -> str:
    """'E1-tight-0.75' as '75% battery, tight cooling'; cold starts keep their E2 or E3."""
    try:
        study, cooling, factor = arm.split("-")
        pct = f"{round(float(factor) * 100)}% battery"
    except ValueError:
        return arm
    return f"{pct}, {cooling} cooling" if study == "E1" else f"{study} cold start, {pct}"


def e_none_converged(a: Mapping) -> bool:
    """True when no E1 arm converged on any parent of the run (analysis convergence counts)."""
    cc = a.get("convergence_criteria") or {}
    e1 = [v for k, v in cc.items() if str(k).startswith("E1")]
    return bool(e1) and all(int(v.get("converged") or 0) == 0 for v in e1)


def e_finite_label(name: str, label: str) -> str:
    """The exploratory 24-cycle rows never carry the registered names ('periodic', 'primary'):
    the names E's own report gives them (:func:`oal.program.e_mission.after_24_label`)."""
    from . import e_mission as em

    return em.after_24_label(em.Contrast(name, label, (), "positive"))


def e_dev_criteria(run_dir: Path, a: Mapping) -> Mapping:
    """Per-arm convergence counts of the development run, read from ``e/dev/analysis.json``
    beside the evaluation run (as the other development records are read), else from the locked
    ``eligibility.json``. Only a record of the rows the eligibility mask read is used: anything
    else returns {}."""
    want = (a.get("eligibility_mask") or {}).get("rows_sha256")
    for name in ("analysis.json", "eligibility.json"):  # the analysis, else the locked mask
        doc = _json(run_dir.parent / "dev" / name) or {}
        if doc.get("convergence_criteria") and (not want or doc.get("rows_sha256") == want):
            return doc["convergence_criteria"]
    return {}


def e_periodic_reason(dev: Mapping, name: str, reason: str) -> str:
    """The registered reason a periodic contrast is unavailable, in one sentence: how many
    development runs met the convergence rule at cycles 22 to 24, which criteria failed in
    every one, and where the counts are. ``dev`` is :func:`e_dev_criteria`. Failing the rule
    shows no instability and no stationarity (e_mission.ONE_HISTORY), so the sentence says only
    which rule was not met. Any other reason is returned unchanged."""
    m = re.search(r"(\d+) of (\d+) development arms did not converge", reason)
    if not reason.startswith("locked mask") or not m:
        return reason
    failed, total = int(m.group(1)), int(m.group(2))
    from . import e_mission as em

    arms = next((c.arms for c in em.CONFIRMATORY if c.name == name), ())
    rows = [dev[x] for x in arms if x in dev]
    always = [
        E_CRITERIA[k][0]
        for k in E_CRITERIA
        if rows and all(int((r.get("failing") or {}).get(k, 0)) == int(r["parents"]) for r in rows)
    ]
    shape = f"({len(arms)} arms × {total // max(1, len(arms))} parents)"
    s = (
        f"None of the {total} development runs {shape} met the convergence rule at cycles 22–24"
        if failed == total
        else f"{failed} of the {total} development runs {shape} did not meet the convergence "
        "rule at cycles 22–24"
    )
    if always:
        s += f": the {' and '.join(always)} criteria failed in every one"
    return s + " (development columns of Table E4; runs/program/e/dev/analysis.json)."


# One letter per convergence criterion in the full matrix (Table E4b).
E_CRITERION_CODE = {
    "charge": "C",
    "temperature": "T",
    "pending_work": "P",
    "backlog_growth": "B",
    "bus_violation": "V",
}


def _e_failing_text(fails: Mapping[str, int]) -> str:
    """Failure counts per criterion, in the criteria's order, zeros left out."""
    order = list(E_CRITERIA)
    return ", ".join(
        f"{E_CRITERIA.get(k, (k,))[0]} {n:,}"
        for k, n in sorted(
            fails.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99
        )
        if n
    )


def e_convergence_table(a: Mapping, dev: Mapping) -> str | None:
    """Table E4: one row per E1 arm. The development columns come from the development record
    that decided eligibility (:func:`e_dev_criteria`), the evaluation columns from this run's
    convergence matrix. Each cell counts parents."""
    from . import e_mission as em

    cm = a.get("convergence_matrix") or {}
    if not cm:
        return None
    arms = sorted({arm for p in cm.values() for arm in p} | {x for x in dev if x in em.E1_ARMS})
    rows = []
    for arm in arms:
        cells = [cm[seed].get(arm) or {} for seed in cm]
        fails: dict[str, int] = {}
        for c in cells:
            if not c.get("at_incident"):
                for k in c.get("failing") or []:
                    fails[k] = fails.get(k, 0) + 1
        missing = sum(1 for c in cells if not c)
        ev = _e_failing_text(fails) + (f", missing {missing:,}" if missing else "")
        row = [e_arm_label(arm)]
        if dev:
            d = dev.get(arm) or {}
            row += (
                [f"{int(d.get('converged') or 0):,} of {int(d['parents']):,}"]
                + [_e_failing_text(d.get("failing") or {}) or "none"]
                if d.get("parents")
                else ["not run", ""]
            )
        ok = sum(1 for c in cells if c.get("at_incident"))
        rows.append(row + [f"{ok:,} of {len(cells):,}", ev.lstrip(", ") or "none"])
    head = ["arm"]
    if dev:
        head += ["development: converged", "development: failing criterion"]
    head += ["evaluation: converged", "evaluation: failing criterion"]
    return _table(head, rows)


def e_matrix_table(a: Mapping) -> str | None:
    """The full convergence matrix: one row per parent, one column per E1 arm. A cell holds the
    letters of the criteria that failed at each judged cycle (22, 23 and 24, separated by
    slashes), or 'converged' with the first eligible cycle."""
    cm = a.get("convergence_matrix") or {}
    if not cm:
        return None
    arms = sorted({arm for p in cm.values() for arm in p})
    rows = []
    for seed in sorted(cm, key=int):
        row = [str(seed)]
        for arm in arms:
            c = cm[seed].get(arm)
            if not c:
                row.append("missing")
                continue
            first = c.get("first_converged")
            if c.get("at_incident"):
                row.append(f"converged (eligible from cycle {first})")
                continue
            cell = " / ".join(
                " ".join(E_CRITERION_CODE.get(k, k) for k in j.get("failed") or []) or "–"
                for j in c.get("judged") or []
            )
            row.append(cell + (f" (eligible at cycle {first})" if first is not None else ""))
        rows.append(row)
    return _table(["parent", *(e_arm_label(x) for x in arms)], rows)


def e_service_text(a: Mapping) -> str:
    se = a.get("service_evidence") or {}
    if se.get("granted"):
        return "The service-evidence gate G5 passed."
    return f"Not service evidence: {se.get('reason') or 'gate G5 not passed'}."


def e_usable_kwh(rows: Sequence[Mapping]) -> dict[str, float]:
    """Mean over parents of the island's total starting energy above the payload reserve, in
    kWh, from the row field ``island_initial_usable_wh``: watt-hours per island node
    ((initial − reserve) µJ / 3.6e9), summed over the island and divided by 1,000."""
    acc: dict[str, list[float]] = {}
    for r in rows:
        v = r.get("island_initial_usable_wh")
        if isinstance(v, list) and v:
            acc.setdefault(str(r["arm"]), []).append(sum(float(x) for x in v) / 1000)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def e_funnel(rows: Sequence[Mapping]) -> dict[str, dict[str, float]]:
    """Per arm, the mean over parents of each parent's own share of the frozen cohort value:
    finished on the island in the cut, staged by the cut end, delivered (split share) and all
    on-time credit."""
    keys = (
        ("finished", "value_finished"),
        ("staged", "value_staged"),
        ("delivered", "split_value"),
        ("on_time", "value_on_time"),
    )
    acc: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        s = r.get("score") or {}
        cv = s.get("cohort_value")
        if not cv:
            continue
        d = acc.setdefault(str(r["arm"]), {k: [] for k, _ in keys})
        for k, f in keys:
            d[k].append(float(s.get(f) or 0) / float(cv))
    return {a: {k: sum(v) / len(v) for k, v in d.items() if v} for a, d in acc.items()}


E_FUNNEL_STAGES = (
    ("finished", "finished on the island in the cut"),
    ("staged", "staged for return by the cut end"),
    ("delivered", "delivered on time from the island (split share)"),
)


def e_funnel_figure(f: Mapping[str, Mapping[str, float]], arms: Sequence[str]) -> str:
    """Horizontal bars grouped by arm (one bar per stage, colour by stage), with all on-time
    credit as a separate diamond; an HTML legend names the stages."""
    from ..report.svg import Chart, legend_swatch, marker_path

    arms = [a for a in arms if a in f]
    if not arms:
        return ""
    # The arm's name heads its group of bars, so the drawing stays narrow enough for a phone.
    bar, gap, head = 9, 10, 18
    group = head + bar * len(E_FUNNEL_STAGES) + gap
    top, bottom, left = 8, 44, 24
    ch = Chart(
        x_domain=(0.0, 1.0),
        y_domain=(0.0, 1.0),
        x_label="share of the cohort's value (mean of per-parent shares)",
        y_label="",
        width=420,
        height=top + bottom + group * len(arms),
        margin=(top, 24, bottom, left),
    )
    ch.axes([0.0, 0.25, 0.5, 0.75, 1.0], [], x_fmt=lambda v: f"{v:.2f}")
    for i, arm in enumerate(arms):
        ch.text(left, top + group * i + head - 4, e_arm_label(arm), anchor="start", cls="cat")
        y0 = top + group * i + head
        for j, (k, name) in enumerate(E_FUNNEL_STAGES):
            v = f[arm].get(k)
            if v is not None:
                ch.hbar(y0 + bar * (j + 0.5), v, bar - 1, j, f"{e_arm_label(arm)}, {name}: {v:.3f}")
        ot = f[arm].get("on_time")
        if ot is not None:
            yy = y0 + bar * 1.5
            ch.layers.append(
                f'<g class="mark s4" tabindex="0"><title>{escape(e_arm_label(arm))}, all on-time '
                f"credit: {ot:.3f}</title>" + marker_path("diamond", ch.sx(ot), yy) + "</g>"
            )
    legend = "".join(
        f'<li><svg class="swatch" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">'
        f'<g class="bar s{j + 1}"><rect x="1" y="4" width="14" height="8" rx="2"/></g></svg>'
        f"<span>{escape(name)}</span></li>"
        for j, (_, name) in enumerate(E_FUNNEL_STAGES)
    ) + (
        f"<li>{legend_swatch(3)}"
        "<span>all on-time credit, wherever and whenever computed (not a stage)</span></li>"
    )
    return f"<ul class=legend>{legend}</ul>" + ch.render(
        "Where the cohort value is lost, by arm",
        "",
    )


def _factor_legend() -> str:
    """The legend of em.trajectory_plot's lines: one series per battery factor, in order, each
    shown as a sample of its line (colour and dash pattern)."""
    from ..report.svg import line_swatch
    from . import e_mission as em

    return (
        "<ul class=legend>"
        + "".join(
            f"<li>{line_swatch(i)}<span>{round(f * 100)}% battery</span></li>"
            for i, f in enumerate(em.FACTORS)
        )
        + "</ul>"
    )


def e_typical_parent(rows: Sequence[Mapping], arm: str = "E1-nominal-1.00") -> int | None:
    """The parent at the lower median of ``arm``'s split share; ties go to the lowest seed."""
    v = sorted((float(r["split_share"]), int(r["seed"])) for r in rows if r.get("arm") == arm)
    return v[(len(v) - 1) // 2][1] if v else None


def e_trajectories(path: Path, seed: int) -> list[dict]:
    """The trajectory lines of one parent, without parsing the others (the file is large)."""
    if not path.exists():
        return []
    needle = re.compile(rf'"seed":\s*{int(seed)}\s*[,}}]')
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if needle.search(line):
                t = json.loads(line)
                if int(t.get("seed", -1)) == seed:
                    out.append(t)
    return out


def e_examples_table(a: Mapping) -> str:
    """The section 6 asset-level examples: one parent where 125% storage changes the nominal
    outcome against 100%, and one where it does not."""
    ex = a.get("examples") or {}
    rows = []
    for key, name in (
        ("changes", "more storage changes the outcome"),
        ("does_not_change", "more storage does not"),
    ):
        e = ex.get(key)
        if not e:
            rows.append([name, "none found", "", "", "", "", ""])
            continue
        usable = e.get("island_initial_usable_wh_1.00")
        rt = e.get("island_reserve_time_cut_s") or {}

        def num(v, fmt="{:.3f}"):
            return "" if v is None else fmt.format(float(v))

        rows.append(
            [
                name,
                e.get("seed", ""),
                num(e.get("share_1.00")),
                num(e.get("share_1.25")),
                num(e.get("difference_points"), "{:+.2f}"),
                num(sum(usable) / 1000 if isinstance(usable, list) else None, "{:,.1f}"),
                f"{num(rt.get('1.00'), '{:,.0f}')} / {num(rt.get('1.25'), '{:,.0f}')}",
            ]
        )
    return _table(
        (
            "example",
            "parent",
            "split share, 100%",
            "split share, 125%",
            "difference (points)",
            "usable energy above reserve at start, 100% (kWh, island)",
            "at reserve in the cut, 100% / 125% (island node-s)",
        ),
        rows,
        numeric={1, 2, 3, 4, 5, 6},
    )


def e_mission_shape() -> tuple[int, int]:
    """(island nodes, cut length in seconds) of Experiment E, from scenarios/mission-e.toml:
    the affected neighbourhood, and the dark part of the period (period minus sunlit arc)."""
    m = tomllib.loads((REPO / "scenarios" / "mission-e.toml").read_text(encoding="utf-8"))
    m = m["mission"]
    return int(m["neighbourhood"]), int(m["period_s"]) - int(m["sunlit_s"])


# Table E5 in readable units: (analysis key, header, scale, format). The latch times are summed
# over the island nodes (oal-eval's LatchTime and diagnostics), so they are node-time: in the
# cut node-minutes, over the whole run node-hours. Sheds and bus-safe entries count island
# events; thermal trips count the whole fleet. The margin is per cent of capacity, temperature K.
E_RESOURCE_COLUMNS = (
    ("reserve_time_island_cut_s", "at reserve in the cut (node-min)", 1 / 60, "{:,.1f}"),
    ("throttle_time_island_cut_s", "thermally throttled in the cut (node-min)", 1 / 60, "{:,.1f}"),
    ("reserve_s_island_run", "at reserve, whole run (node-h)", 1 / 3600, "{:,.1f}"),
    (
        "thermal_throttle_s_island_run",
        "thermally throttled, whole run (node-h)",
        1 / 3600,
        "{:,.1f}",
    ),
    ("derate_s_island_run", "other derating, whole run (node-h)", 1 / 3600, "{:,.1f}"),
    ("reserve_crossings_island", "payload sheds (island)", 1, "{:,.1f}"),
    ("bus_safe_entries_island", "bus-safe entries (island)", 1, "{:,.1f}"),
    ("thermal_trips", "thermal trips (whole fleet)", 1, "{:,.1f}"),
    (
        "min_reserve_margin_ppm_island",
        "lowest island reserve margin (% of capacity)",
        1e-4,
        "{:+.1f}",
    ),
    ("peak_temp_mk_island", "peak island temperature (K)", 1e-3, "{:.1f}"),
)


def e_resource_table(diag: Mapping[str, Mapping[str, float]]) -> tuple[str, list[str]]:
    """Table E5: the power and heat diagnostics per arm in readable units, without the columns
    that are zero in every arm (returned by name for the caption)."""
    arms = sorted({a for k, *_ in E_RESOURCE_COLUMNS for a in diag.get(k, {})})
    if not arms:
        return "", []
    keep, zero = [], []
    for col in E_RESOURCE_COLUMNS:
        vals = [v for a in arms if (v := diag.get(col[0], {}).get(a)) is not None]
        if not vals:
            continue
        if all(float(v) == 0 for v in vals):
            zero.append(col[1])
        else:
            keep.append(col)
    rows = [
        [e_arm_label(a)]
        + [
            "—" if (v := diag.get(k, {}).get(a)) is None else fmt.format(float(v) * scale)
            for k, _, scale, fmt in keep
        ]
        for a in arms
    ]
    return (
        _table(["arm", *(c[1] for c in keep)], rows, numeric=set(range(1, len(keep) + 1))),
        zero,
    )


def _e_arm_means(rows: Sequence[Mapping], path: tuple[str, ...]) -> dict[str, float]:
    """Mean of one nested row value per arm, over the rows that record it."""
    acc: dict[str, list[float]] = {}
    for r in rows:
        v: object = r
        for k in path:
            v = v.get(k) if isinstance(v, Mapping) else None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            acc.setdefault(str(r.get("arm")), []).append(float(v))
    return {a: sum(v) / len(v) for a, v in sorted(acc.items())}


E_PENDING_REASON = (
    "Entry 44: new arc compute releases are frozen during the cut and due at the return end, "
    "so the primary split share excludes work released earlier; the broader score counts it."
)


def e_pending_table(rows: Sequence[Mapping]) -> str:
    """Section 6 and entry 44: the primary split share beside the broader pending-work score,
    per arm, means over parents in per cent (simulated). Empty when no row records both."""
    primary = _e_arm_means(rows, ("score", "split_share"))
    broader = _e_arm_means(rows, ("split_scorer", "split_share"))
    arms = [a for a in primary if a in broader]
    if not arms:
        return ""
    n = {a: sum(1 for r in rows if str(r.get("arm")) == a) for a in arms}
    out = [
        [
            e_arm_label(a),
            f"{100 * primary[a]:.1f}",
            f"{100 * broader[a]:.1f}",
            f"{100 * (broader[a] - primary[a]):+.1f}",
            f"{n[a]:,}",
        ]
        for a in arms
    ]
    return _table(
        (
            "arm",
            "split share, primary (%)",
            "pending-work score, broader (%)",
            "broader minus primary (points)",
            "parents",
        ),
        out,
        numeric={1, 2, 3, 4},
    )


# Energy balance and displaced work per arm (section 6 diagnostics): joules shown in kWh.
E_ENERGY_COLUMNS = (
    (("mission", "fleet_energy_incident", "harvested_j"), "harvested, fleet, incident (kWh)", 1),
    (("mission", "fleet_energy_incident", "curtailed_j"), "curtailed, fleet, incident (kWh)", 1),
    (("mission", "fleet_energy_incident", "deficit_j"), "deficit, fleet, incident (kWh)", 1),
    (("mission", "energy_residual_max"), "largest energy account residual (store units)", 0),
    (("mission", "outside_jobs"), "jobs held outside the arc", 0),
    (("mission", "outside_moved"), "of those, finished on another node", 0),
    (("mission", "outside_unfinished"), "of those, unfinished", 0),
    (("mission", "island_exported"), "island jobs finished outside the arc", 0),
)


def e_energy_table(rows: Sequence[Mapping]) -> str:
    """Energy balance, curtailment and displaced work per arm, means over parents (simulated).
    Empty when no row records any of them."""
    cols = [(c, _e_arm_means(rows, c[0])) for c in E_ENERGY_COLUMNS]
    cols = [(c, m) for c, m in cols if m]
    arms = sorted({a for _, m in cols for a in m})
    if not arms:
        return ""
    body = [
        [e_arm_label(a)]
        + [
            "—" if (v := m.get(a)) is None else (f"{v / 3.6e6:,.2f}" if kwh else f"{v:,.1f}")
            for (_, _, kwh), m in cols
        ]
        for a in arms
    ]
    return _table(["arm", *(c[1] for c, _ in cols)], body, numeric=set(range(1, len(cols) + 1)))


class EStudy(_Base):
    """Experiment E from ``run_e.sh`` output: ``rows.jsonl``, ``run.json`` and
    ``analysis.json`` as :func:`oal.program.e_mission.analyse` writes them (amendment 7:
    ``periodic``, ``unconditional``, ``sensitivity``, ``verdict``, ``cost``). Provenance is
    checked with :func:`oal.program.e_mission.provenance_problems`."""

    letter = "e"

    @property
    def planned(self) -> dict[str, int]:
        from . import e_mission as em

        return {"dev": em.DEV_PARENTS, "eval": em.EVAL_PARENTS}

    def _analysis(self, run_dir: Path) -> dict | None:
        a = _json(run_dir / "analysis.json")
        # An analysis written before amendment 7 has none of these keys: stale.
        return a if a and "periodic" in a and "unconditional" in a else None

    def arms_planned(self, run_dir: Path) -> list[str]:
        run = _json(run_dir / "run.json") or {}
        return list(run.get("arms") or [])

    def status(self, run_dir: Path) -> Status:
        from . import e_mission as em

        rows = run_dir / "rows.jsonl"
        if not rows.exists():
            return Status("not_run", {}, "no rows")
        rs = read_rows(rows)
        run = _json(run_dir / "run.json") or {}
        split = run_dir.name
        parents = sorted({int(r["seed"]) for r in rs})
        arms = self.arms_planned(run_dir)
        counts = {
            "parents_planned": self.planned.get(split, 0),
            "parents_present": len(parents),
            "rows": len(rs),
            "arms_planned": len(arms),
        }
        problems = em.provenance_problems(run, rs)
        if problems:
            return Status(
                "incomplete",
                counts,
                "mixed provenance: " + "; ".join(problems),
                ("mixed provenance",),
            )
        a = self._analysis(run_dir)
        if a is None:
            return Status(
                "incomplete", counts, "no current analysis (run oal.program.e_mission)", ("stale",)
            )
        if bad := analysis_problem(a, rows, run_dir):
            return Status("incomplete", counts, bad[0], (bad[1],))
        if a.get("development_run"):  # eligibility read the development rows: bound to them too
            dev_rows = Path(a["development_run"]) / "rows.jsonl"
            if not dev_rows.exists() or a.get("development_rows_sha256") != sha256_file(dev_rows):
                return Status(
                    "incomplete",
                    counts,
                    "the development rows its periodic eligibility read have changed",
                    ("stale",),
                )
        q: list[str] = []
        periodic = a.get("periodic") or {}
        if not periodic or not all(p.get("eligible") for p in periodic.values()):
            q.append("finite-duration only")
        if arms and len(arms) < len(em.ALL_ARMS):
            q.append(f"reduced tier ({len(arms)} of {len(em.ALL_ARMS)} arms)")
        if split == "dev":
            why = "development parents (mission_dev) only"
            if len(parents) < counts["parents_planned"]:
                why += f"; {len(parents)} of {counts['parents_planned']} development parents"
            return Status("development", counts, why, tuple(q))
        v = a.get("verdict") or {}
        if v.get("confirmatory") and len(parents) == counts["parents_planned"]:
            return Status("complete", counts, "scored held-out run", tuple(q))
        return Status("incomplete", counts, str(v.get("reason", "incomplete")), ("pilot", *q))

    def tables(self, run_dir: Path) -> list[Fragment]:
        from . import e_mission as em

        st = self.status(run_dir).state
        a = self._analysis(run_dir)
        if not a:
            return []
        out = []
        dev = e_dev_criteria(run_dir, a)

        def ci(x) -> str:
            return "" if x is None else "[{:+.2f}, {:+.2f}]".format(*x)

        prow = []
        for c in em.CONFIRMATORY:
            p = (a.get("periodic") or {}).get(c.name) or {}
            e = p.get("estimate") or {}
            prow.append(
                [
                    c.label,
                    p.get("status", "unavailable"),
                    e.get("parents", ""),
                    f"{e['estimate']:+.2f}" if e.get("estimate") is not None else "",
                    ci(e.get("adjusted")),
                    e_periodic_reason(dev, c.name, str(p.get("reason", ""))),
                ]
            )
        out.append(
            Fragment(
                "table",
                _table(
                    ("contrast", "status", "parents", "estimate (points)", "98.33%", "reason"),
                    prow,
                    numeric={2, 3, 4},
                ),
                "Table E1: periodic-state contrasts (amendment 7). A contrast is eligible only "
                f"if every arm converged on all {em.DEV_PARENTS} development parents (the "
                "development columns of Table E4). A verdict needs all "
                f"{em.EVAL_PARENTS} evaluation parents."
                + (
                    " The parents column counts the evaluation parents in an estimate."
                    if any(str(r[2]).strip() for r in prow)
                    else ""
                ),
                "simulated",
                st,
            )
        )
        # Ruling F: a transient-state warning on the 24-cycle block; neither block is service
        # evidence without a passed G5. The exploratory rows never carry the registered names.
        none = e_none_converged(a)
        se = e_service_text(a)
        warning = str(a.get("transient_warning") or em.TRANSIENT_WARNING)
        label = str(a.get("unconditional_label") or em.EXPLORATORY_LABEL).removeprefix(
            "exploratory: "
        )
        rows_path = run_dir / "rows.jsonl"
        usable = e_usable_kwh(read_rows(rows_path)) if rows_path.exists() else {}
        e3 = (
            "E3 starts every factor with the same stored energy, but less of it is usable at "
            "larger factors, because the reserve is a fixed fraction of capacity."
        )
        for key, contrasts, cap in (
            (
                "unconditional",
                em.CONFIRMATORY,
                "Table E2: exploratory. No verdict. "
                + ("No arm met the convergence rule at cycles 22–24 (Table E4). " if none else "")
                + f"{label[0].upper()}{label[1:]}. The 95% intervals are descriptive paired-parent "
                "bootstrap intervals over every assigned parent with both arms complete (the "
                f"parents column). {warning[0].upper()}{warning[1:]}. {se}",
            ),
            (
                "sensitivity",
                em.SENSITIVITY,
                (
                    "Table E3: cold-start sensitivities, never averaged into the periodic outcome. "
                    "E2 starts "
                    f"every factor at 90% of its capacity. {e3} "
                    + (
                        "The last column is the island's total starting energy above the payload "
                        "reserve, mean over parents, for the larger and the smaller factor (kWh: "
                        "the rows' watt-hours per island node, summed over the island). "
                        if any(all(x in usable for x in c.arms) for c in em.SENSITIVITY)
                        else "The usable energy above the reserve at start is not shown: these "
                        "rows do not record it in watt-hours. "
                    )
                    + se
                ),
            ),
        ):
            rows = []
            for c in contrasts:
                e = (a.get(key) or {}).get(c.name)
                name = e_finite_label(c.name, c.label)
                kwh = ""
                if key == "sensitivity" and all(x in usable for x in c.arms):
                    kwh = " / ".join(f"{usable[x]:,.1f}" for x in c.arms)
                if not e:
                    rows.append([name, "unavailable", "", "", kwh, ""])
                    continue
                rows.append(
                    [
                        name,
                        f"{e['estimate']:+.2f}",
                        ci(e.get("adjusted")),
                        ci(e.get("nominal")),
                        kwh,
                        f"{int(e['parents']):,}" if e.get("parents") is not None else "",
                    ]
                )
            if rows:
                html = _table(
                    (
                        "contrast",
                        "estimate (points)",
                        "98.33%",
                        "95%",
                        "usable energy above reserve at start, larger / smaller (kWh)",
                        "parents",
                    ),
                    rows,
                    numeric={1, 2, 3, 4, 5},
                )
                out.append(Fragment("table", html, cap or key, "simulated", st))
        if html := e_convergence_table(a, dev):
            crit = "; ".join(f"{n}: {d}" for n, d in E_CRITERIA.values())
            split = (
                f"The development columns are the {em.DEV_PARENTS} development parents per arm "
                "that decided eligibility (runs/program/e/dev/analysis.json). The evaluation "
                f"columns are the {em.EVAL_PARENTS} evaluation parents. "
                if dev
                else f"Counts are the {em.EVAL_PARENTS} evaluation parents per arm. "
            )
            out.append(
                Fragment(
                    "table",
                    html,
                    "Table E4: convergence of every E1 arm at the incident. An arm converges on "
                    "a parent when cycles 22 to 24 each stay within every tolerance of section "
                    f"6. A criterion fails when, between consecutive cycles, {crit}. {split}"
                    "Each cell counts parents. A parent can fail several criteria.",
                    "simulated",
                    st,
                )
            )
            if matrix := e_matrix_table(a):
                codes = ", ".join(
                    f"{code} {E_CRITERIA[k][0]}" for k, code in E_CRITERION_CODE.items()
                )
                what = "Table E4b: the full convergence matrix (evaluation parents)"
                out.append(
                    Fragment(
                        "table",
                        f"<details class=entries><summary>Show all {matrix.count('<tr>') - 1} "
                        f"rows</summary>{matrix}</details><div class=print-only>{matrix}</div>",
                        f"{what}, one row per parent and one column per E1 arm, folded on "
                        "screen. "
                        + (
                            "No arm converged on any parent and none was ever eligible. Each "
                            if e_none_converged(a)
                            else "A cell reads 'converged' when the arm converged at the "
                            "incident, with the first eligible cycle. Otherwise a "
                        )
                        + f"cell lists the criteria that failed at cycles 22, 23 and 24, "
                        f"separated by slashes ({codes}).",
                        "simulated",
                        st,
                    )
                )
        diag = a.get("diagnostics") or {}
        html, zero = e_resource_table(diag)
        nodes, cut_s = e_mission_shape()
        if html:
            dropped = (
                f" Columns that are zero in every arm are not shown: {', '.join(zero)}."
                if zero
                else ""
            )
            out.append(
                Fragment(
                    "table",
                    html,
                    "Table E5: power and heat diagnostics per arm, means over parents. Times "
                    f"are node-time, summed over the {nodes} island nodes. The cut lasts "
                    f"{cut_s // 60} minutes, so the island has {nodes * cut_s // 60:,} "
                    "node-minutes in it. Time at reserve (any power latch) and time thermally "
                    "throttled are separate. Payload sheds and bus-safe entries count island "
                    "events. Thermal trips count the whole fleet. The reserve margin is the "
                    "lowest charge above the payload reserve on any island node, in per cent of "
                    f"capacity (negative: below the reserve).{dropped}",
                    "simulated",
                    st,
                )
            )
        if a.get("examples"):
            out.append(
                Fragment(
                    "table",
                    e_examples_table(a),
                    "Table E6: asset-level examples (section 6), E1 nominal cooling: the parent "
                    "where "
                    "battery 125% changes the split share most against 100%, and the first "
                    "parent where it changes nothing. Time at reserve is summed over the "
                    f"{nodes} island nodes. Exploratory, after 24 cycles. Per-node states are in "
                    f"runs/program/e/{run_dir.name}/analysis.json (examples).",
                    "simulated",
                    st,
                )
            )
        rs = read_rows(run_dir / "rows.jsonl") if (run_dir / "rows.jsonl").exists() else []
        if html := e_pending_table(rs):
            out.append(
                Fragment(
                    "table",
                    html,
                    "Table E7: the primary split share beside the broader pending-work score, "
                    "per arm, means over parents in per cent (section 6). "
                    f"{E_PENDING_REASON} Exploratory, after 24 cycles; not a verdict.",
                    "simulated",
                    st,
                )
            )
        if html := e_energy_table(rs):
            out.append(
                Fragment(
                    "table",
                    html,
                    "Table E8: energy balance and displaced work per arm, means over parents "
                    "(section 6 diagnostics). Harvested, curtailed and deficit energy are summed "
                    "over the fleet during the incident. The residual is the largest gap in any "
                    "satellite's energy account at the end (zero: the accounts close exactly). "
                    "Jobs held outside the arc are those released during the incident before the "
                    "cut ends. Exploratory, after 24 cycles.",
                    "simulated",
                    st,
                )
            )
        return out

    def opening(self, run_dir: Path) -> list[str]:
        """What E opens with: with an all-false eligibility mask, that periodic operation was not
        demonstrated in development and all three periodic comparisons were ineligible before
        evaluation."""
        a = self._analysis(run_dir)
        from . import e_mission as em

        return [em.PERIODIC_NOT_DEMONSTRATED] if a and em.mask_all_false(a) else []

    def short_verdict(self, run_dir: Path) -> str:
        """The opening's verdict when the periodic comparison could not be made."""
        from . import e_mission as em

        a = self._analysis(run_dir)
        if not a:
            return ""
        p = (a.get("periodic") or {}).get("storage_125_vs_100") or {}
        if p.get("status") == "verdict":
            return ""
        if em.mask_all_false(a):  # the adviser's lead, as E's own report opens
            return em.PERIODIC_SHORT
        if e_none_converged(a):
            return "No verdict: no arm met the convergence rule"
        return "No verdict: periodic comparison not available"

    def headline(self, run_dir: Path) -> str:
        """The primary comparison's exploratory 24-cycle estimate when no periodic verdict
        exists, labelled as such; the periodic estimate when one does."""
        a = self._analysis(run_dir) or {}
        p = (a.get("periodic") or {}).get("storage_125_vs_100") or {}
        e = p.get("estimate") or {}
        if p.get("status") == "verdict" and isinstance(e.get("estimate"), (int, float)):
            lo, hi = e["adjusted"]
            return (
                f"Battery 125% minus 100%, nominal cooling, periodic: {e['estimate']:+.2f} points "
                f"[{lo:+.2f}, {hi:+.2f}] (98.33%), n = {e.get('parents')} parents."
            )
        u = (a.get("unconditional") or {}).get("storage_125_vs_100") or {}
        if not isinstance(u.get("estimate"), (int, float)) or not u.get("nominal"):
            return ""
        lo, hi = u["nominal"]
        state = (
            "no arm met the convergence rule"
            if e_none_converged(a)
            else "not every arm met the convergence rule"
        )
        return (
            f"Exploratory, E1 after 24 scripted cycles ({state}): battery 125% minus 100%, "
            "nominal cooling, "
            f"{u['estimate']:+.2f} points [{lo:+.2f}, {hi:+.2f}] (95%, descriptive), "
            f"n = {u.get('parents')} parents. Not a verdict."
        )

    def notes(self, run_dir: Path) -> list[str]:
        """Beside the result: what the 24 scripted cycles are and what failing the
        convergence rule does not show."""
        from . import e_mission as em

        return [Limit(em.ONE_HISTORY)] if self._analysis(run_dir) else []

    def figures(self, run_dir: Path) -> list[Fragment]:
        from . import e_mission as em

        st = self.status(run_dir).state
        rows = read_rows(run_dir / "rows.jsonl") if (run_dir / "rows.jsonl").exists() else []
        if not rows:
            return []
        shares = em.share_table(rows)
        out = []
        for cooling in ("nominal", "tight"):
            svg = em.storage_plot(shares, cooling)
            if svg:
                out.append(
                    Fragment(
                        "figure",
                        svg,
                        f"Figure E{1 if cooling == 'nominal' else 2}: paired storage-factor "
                        f"plot, E1 {cooling} cooling, after 24 cycles "
                        "(exploratory).",
                        "simulated",
                        st,
                    )
                )
        svg = e_funnel_figure(e_funnel(rows), em.E1_ARMS)
        if svg:
            out.append(
                Fragment(
                    "figure",
                    svg,
                    "Figure E3: where the frozen cohort's value is lost, per E1 arm: each bar is "
                    "the mean "
                    "over parents of that parent's own share. Finished counts results finished "
                    "on the island inside the cut; staged counts any result of the job staged "
                    "for return by the cut end (E records no staging by the deadline, so the "
                    "stages need not nest); delivered is the split share, the primary outcome. "
                    "The diamond is all on-time credit, wherever and whenever the work was "
                    "computed, so it can exceed every stage.",
                    "simulated",
                    st,
                )
            )
        seed = e_typical_parent(rows)
        traj = e_trajectories(run_dir / "trajectories.jsonl", seed) if seed is not None else []
        layouts = {
            str(r.get("arm")): r.get("layout")
            for r in rows
            if seed is not None and int(r.get("seed", -1)) == seed
        }
        ends = [t["boundaries_s"][-1] for t in traj if t.get("boundaries_s")]
        at = (
            f" The last cycle boundary is at {max(ends) / 3600:.0f} h; the incident follows it."
            if ends
            else ""
        )
        for close_up in (False, True):
            panels = [
                svg
                for cooling in ("nominal", "tight")
                for what in ("soc", "temp")
                if (
                    svg := em.trajectory_plot(
                        traj,
                        seed,
                        cooling,
                        what,
                        layout=layouts.get(f"E1-{cooling}-1.00"),
                        close_up=close_up,
                    )
                )
            ]
            if not panels:
                continue
            what = (
                "close-up of the last warm-up cycle and the incident"
                if close_up
                else "over the 24 warm-up cycles and the incident"
            )
            out.append(
                Fragment(
                    "figure",
                    _factor_legend() + "<div class=panels>" + "".join(panels) + "</div>",
                    f"Figure E4: battery and temperature trajectory of parent {seed} (the median "
                    "parent of split share at 100% battery, nominal cooling), "
                    f"{what}: island minimum charge and island maximum temperature, nominal "
                    "cooling (first two panels) and tight cooling (last two)."
                    + ("" if close_up else at)
                    + (
                        ""
                        if close_up
                        else " Every parent's trajectory is in "
                        f"runs/program/e/{run_dir.name}/trajectories.jsonl."
                    ),
                    "simulated",
                    st,
                )
            )
        return out

    def claims(self, run_dir: Path) -> list[Claim]:
        from . import e_mission as em

        st = self.status(run_dir)
        if st.state != "complete":
            return not_available("e", st)
        a = self._analysis(run_dir) or {}
        periodic = a.get("periodic") or {}
        out = []
        by_name = {c.name: c for c in em.CONFIRMATORY}
        for (d, r), keys in zip(
            DECISIONS["e"], (("storage_125_vs_100",), ("storage_100_vs_075", "interaction"))
        ):
            for k in keys:
                p = periodic.get(k) or {}
                e = p.get("estimate")
                label = by_name[k].label if k in by_name else k
                # A verdict only from the periodic contrast over every one of the 64 evaluation
                # parents (amendment 7: never a converged subset).
                if not e or p.get("status") != "verdict" or e.get("parents") != em.EVAL_PARENTS:
                    out.append(
                        Claim(
                            f"{d}: {label}",
                            r,
                            NOT_AVAILABLE,
                            "simulated",
                            st.state,
                            e_periodic_reason(
                                e_dev_criteria(run_dir, a), k, str(p.get("reason", "not converged"))
                            )
                            if not e or p.get("status") != "verdict"
                            else f"the periodic estimate covers {e.get('parents')} of "
                            f"{em.EVAL_PARENTS} evaluation parents",
                        )
                    )
                    continue
                lo, hi = e["adjusted"]
                if k == "interaction":
                    outcome = "attenuation supported" if hi < 0 else "attenuation not supported"
                else:
                    outcome = "positive storage effect" if lo > 0 else "not demonstrated"
                out.append(
                    Claim(
                        f"{d}: {label}",
                        r,
                        outcome,
                        "simulated",
                        st.state,
                        f"{e['estimate']:+.2f} points, 98.33% [{lo:+.2f}, {hi:+.2f}], "
                        f"n = {e.get('parents')}",
                    )
                )
        return out

    def cost(self, run_dir: Path) -> dict | None:
        from .plan import e_rss_per_worker

        a = self._analysis(run_dir) or {}
        per_arm = (a.get("cost") or {}).get("per_arm") or {}

        def mean(prefix: tuple[str, ...]) -> float | None:
            v = [
                x["cpu_s_mean"]
                for arm, x in per_arm.items()
                if arm.startswith(prefix) and x.get("cpu_s_mean") is not None
            ]
            return sum(v) / len(v) if v else None

        e1 = mean(("E1",))
        if e1 is None:
            return None
        cold = mean(("E2", "E3"))
        solo = [
            x["solo_peak_rss_mib_max"] for x in per_arm.values() if x.get("solo_peak_rss_mib_max")
        ]
        admitted = [
            int(i["workers_admitted"])
            for i in (a.get("cost") or {}).get("invocations") or []
            if i.get("workers_admitted")
        ]
        return {
            "seconds_per_unit": float(e1),
            # None when no cold-start arm was measured (the plan then prices them as E1).
            "seconds_per_cold_arm": None if cold is None else float(cold),
            "unit": "E1 arm",
            "peak_rss_mib": max(solo) if solo else None,
            "peak_rss_mib_per_worker": max(solo) if solo else e_rss_per_worker(run_dir),
            "threads": max(admitted) if admitted else 0,
            "label": "measured",
        }


# Every condition ruling D names for an exclusion, with the analysis key that records it.
C_CONDITIONS = (
    ("exact_coverage", "exact coverage of every parent, cell, policy and training seed"),
    ("no_fresh_valid", "valid no-freshness ablation (age-invariant)"),
    ("no_msgs_valid", "valid no-messages ablation (advertisement-invariant)"),
    ("age_capable_comparator", "age-capable comparator (R*age)"),
    ("record_blind_to_actual_load", "decision record blind to the actual load"),
    ("learner_lock_verified", "learner lock verified before evaluation"),
)
C_VALIDITY = (
    ("complete_matrix", "complete held-out matrix"),
    ("all_five_contrasts", "all five registered contrasts computed"),
    ("zero_penalty_reproduces_rstar", "R*age with zero age penalty reproduces R*"),
)


def _met(v: object) -> str:
    return "met" if v is True else ("not met" if v is False else "not recorded")


def c_diagnostics(a: Mapping, ev: str, st: str) -> list[Fragment]:
    """The conditions C's exclusion rule requires and the section 4 diagnostics the rule text
    promises (ruling D: "Publish all estimates, violations and section 4 diagnostics"): one row
    per condition with its result and counts, the per-seed results and the headroom."""
    rule = a.get("exclusion_rule") or {}
    req = rule.get("requirements") or {}
    val = a.get("validity") or {}
    cov = a.get("coverage") or {}
    seeds = ", ".join(str(x) for x in cov.get("training_seeds") or []) or "not recorded"
    counts = {
        "exact_coverage": f"{_num(cov.get('parents', '?'))} parents × {cov.get('cells', '?')} cells × "
        f"{cov.get('counted_policies', '?')} policies, training seeds {seeds}; missing "
        f"{cov.get('missing', '?')}, unexpected {cov.get('unexpected', '?')}, duplicated "
        f"{cov.get('duplicated', '?')}",
    }
    rows = [
        [text, _met(req.get(key, val.get(key))), counts.get(key, "")] for key, text in C_CONDITIONS
    ]
    rows += [[text, _met(val.get(key)), ""] for key, text in C_VALIDITY]
    hv = a.get("hard_violations")
    rows.append(
        [
            "hard violations (all policies)",
            "none" if hv == 0 else ("not recorded" if hv is None else str(hv)),
            "",
        ]
    )
    unmet = ", ".join(rule.get("unmet") or []) or "none"
    out = [
        Fragment(
            "table",
            _table(("condition of the exclusion rule", "result", "counts"), rows),
            "Validity and coverage: every condition ruling D requires before even an exclusion "
            f"can be issued, as the analysis recorded it. Unmet conditions: {unmet}.",
            ev,
            st,
        )
    ]
    per = a.get("per_seed") or {}
    prow = [
        [
            k,
            _num4(v.get("weighted_mean")),
            f"{v['minus_rule_points']:+.2f}",
            _num(v.get("parents") or ""),
        ]
        for k, v in per.items()
        if isinstance(v, Mapping) and isinstance(v.get("minus_rule_points"), (int, float))
    ]
    spread = [
        f"{k.removesuffix('_spread')}: SD {v.get('std', 0):.4f}, range {v.get('range', 0):.4f}"
        for k, v in per.items()
        if k.endswith("_spread") and isinstance(v, Mapping)
    ]
    if prow:
        out.append(
            Fragment(
                "table",
                _table(
                    (
                        "model (treatment, training seed)",
                        "weighted mean split share",
                        "minus R*age (points)",
                        "parents",
                    ),
                    prow,
                    numeric={1, 2, 3},
                ),
                "Per training seed: each trained model's weighted mean split share (0 to 1) and "
                "its difference from R*age in points (percentage points of split share), before "
                "seeds are averaged within parent. Spread across seeds of the weighted mean: "
                + ("; ".join(spread) or "not recorded")
                + ".",
                ev,
                st,
            )
        )
    head = a.get("headroom") or {}
    names = (
        ("oracle", "oracle: best action per parent knowing every outcome"),
        ("information_optimal", "best per parent and advertised state, blind to actual load"),
        ("age_blind", "the same, also blind to advertisement age"),
        ("message_blind", "the same, also blind to the advertisement"),
    )
    hrow = [[label, _num4(head.get(k))] for k, label in names if head.get(k) is not None]
    if hrow:
        out.append(
            Fragment(
                "table",
                _table(("hindsight ceiling", "weighted mean split share"), hrow, {1}),
                f"Hindsight ceilings over {_num(head.get('parents', '?'))} parents: each row picks the "
                "best focal action per parent after seeing that parent's realised outcomes, with "
                "less information row by row (c_judgment.headroom). " + c_headroom_reading(a),
                ev,
                st,
            )
        )
    diag = c_diagnostic_table(a)
    if diag:
        out.append(Fragment("table", diag[0], diag[1], ev, st))
    return out


def c_headroom_reading(a: Mapping) -> str:
    """What the hindsight ceilings show, as entry 114 allows: the oracle's mean margin over
    R*age on these parents, descriptive and in-sample, bounding no contrast. No claim about what
    a policy could reach and none about a population beyond these parents."""
    head = a.get("headroom") or {}
    age = ((a.get("policies") or {}).get("rstar_age") or {}).get("weighted_mean")
    if not isinstance(head.get("oracle"), (int, float)) or not isinstance(age, (int, float)):
        return ""
    gap = 100 * (head["oracle"] - age)
    n = head.get("parents")
    where = f"In these {n:,} parents" if isinstance(n, int) else "In these parents"
    return (
        f"{where} the best hindsight choice averages {gap:.2f} points above R*age. This is "
        "descriptive and in-sample, and bounds no contrast (entry 114)."
    )


# Node E's focal actions in words (the action names of oal-judgment's menu).
C_ACTION_WORDS = {
    "run_local": "run locally",
    "offer:D": "offer to node D",
    "offer:F": "offer to node F",
    "defer": "later",
}


def c_release_text(a: Mapping | None) -> str:
    """What C releases and what it holds back, for "Held back from release": when the rankers
    were fitted on F's corpus, the details that would reveal F's sealed values stay back until
    F's joint model lock (ruling C); C's own report holds what is released. "" without an
    analysis."""
    if not a:
        return ""
    from . import c_judgment as cj

    released = f"C's own report (runs/program/c/eval/report.md) holds {cj.RELEASED_C_DETAIL}."
    if not cj.withholds_f_detail(a.get("training_corpus")):
        return released
    kept = "; ".join(f"{what} ({why})" for what, why in cj.WITHHELD_F_DETAIL)
    return (
        f"{released} C's rankers were fitted on F's corpus, so these C details, in "
        f"runs/program/c/eval/analysis.json and C's other held-back files, are not released until F's joint "
        f"model lock and a logged unsealing (ruling C): {kept}."
    )


def c_diagnostic_table(a: Mapping) -> tuple[str, str] | None:
    """The section 4 diagnostics (amendment 6): per policy, how often F is chosen (mean over the
    eight cells and the range across cells), the first-action shares and fallback causes; per
    model, the Brier score and calibration error of the receipt and trouble heads and the error
    of the predicted split share. The ten-bin calibration tables and the other C internals
    that carry protected F information are deferred (:func:`oal.program.c_judgment.withheld_text`)."""
    d = a.get("diagnostics") or {}
    fsel = d.get("f_selection_by_cell") or {}
    first = d.get("first_action") or {}
    falls = d.get("fallback_causes") or {}
    cal = a.get("calibration") or {}
    if not (fsel or first or cal):
        return None
    rows = []
    for p in sorted(set(fsel) | set(first) | set(falls)):
        cells = [v for v in (fsel.get(p) or {}).values() if isinstance(v, (int, float))]
        fa = first.get(p) or {}
        tot = sum(fa.values()) or 1
        fa_txt = ", ".join(
            f"{C_ACTION_WORDS.get(k, k)} {100 * v / tot:.0f}%" for k, v in sorted(fa.items())
        )
        fb = ", ".join(f"{k} {v}" for k, v in sorted((falls.get(p) or {}).items())) or "none"
        rows.append(
            [
                p,
                f"{100 * sum(cells) / len(cells):.1f}% ({100 * min(cells):.0f}–{100 * max(cells):.0f}%)"
                if cells
                else "–",
                fa_txt or "–",
                fb,
                "",
                "",
                "",
            ]
        )
    by_name = {r[0]: r for r in rows}
    for treat, seeds in sorted(cal.items()):
        for seed, heads in sorted((seeds or {}).items()):
            on, tr, se = (heads.get(k) or {} for k in ("ontime", "trouble", "share_error"))
            name = f"ranker_{treat}_s{seed}"
            row = by_name.get(name)
            if row is None:
                row = [name, "–", "–", "–", "", "", ""]
                rows.append(row)
            row[4:7] = [
                f"{_num4(on.get('brier'))} / {_num4(on.get('ece'))}",
                f"{_num4(tr.get('brier'))} / {_num4(tr.get('ece'))}",
                f"{_num4(se.get('mean_abs'))} / {_num4(se.get('bias'))}",
            ]
    html = _table(
        (
            "policy or model",
            "node F chosen (mean over cells, range)",
            "first action",
            "fallback causes",
            "receipt: Brier / calibration error",
            "trouble: Brier / calibration error",
            "split share: mean absolute error / bias",
        ),
        rows,
    )
    part = a.get("calibration_partition") or "not recorded"
    cap = (
        "Section 4 diagnostics (amendment 6). Node F chosen: how often a policy offers the "
        "focal job to node F, the mean over the eight cells with the range across cells. First "
        "action: the shares of node E's first choice. Fallback causes: why a ranker fell back "
        "to R*age. For each trained model, the Brier score and the ten-bin expected calibration "
        "error of the receipt and trouble heads, and the error of the predicted split share. "
        f"Calibration data: {part}. The per-cell choices and the calibration tables are in "
        "runs/program/c/eval/analysis.json (see Held back from release)."
    )
    return html, cap


# The five registered contrasts of section 4, by number.
C_CONTRASTS = {
    "1": "1. full ranker − R*age",
    "2": "2. full − no-freshness ablation",
    "3": "3. full − no-messages ablation",
    "4": "4. full − R*age, stale and misleading cells",
    "5": "5. advantage in stale misleading minus fresh accurate cells",
}
_C_LEARNED = ("ranker_", "rstar_age", "rstar_diagnostic")


def _by_number(block: Mapping | None) -> dict[str, Mapping]:
    out = {}
    for k, v in (block or {}).items():
        m = re.match(r"c(\d)_", k)
        if m and isinstance(v, Mapping):
            out[m.group(1)] = v
    return out


def _ci3(v: Mapping | None) -> str:
    if not v or not isinstance(v.get("estimate"), (int, float)):
        return "–"
    return f"{v['estimate']:+.2f} [{v.get('lower', 0):+.2f}, {v.get('upper', 0):+.2f}]"


def _side(v: Mapping | None) -> int | None:
    """+1 when the interval lies above zero, -1 below, 0 when it covers zero."""
    if not v or not isinstance(v.get("lower"), (int, float)):
        return None
    return 1 if v["lower"] > 0 else (-1 if v["upper"] < 0 else 0)


def c_void_reasons(a: Mapping) -> dict[str, list[str]]:
    """Why each contrast may not be read (ruling D), keyed by contrast number, from the analysis
    itself and checked again here: a void flag, or an interval not computed on exactly the
    registered parents. An analysis that records neither reasons nor n is not trusted with an
    endpoint."""
    ex = a.get("exclusion_rule") or {}
    flags = ex.get("void") or {}
    reasons = ex.get("void_reasons") or {}
    parents = a.get("parents")
    out: dict[str, list[str]] = {}
    for k, v in (a.get("contrasts") or {}).items():
        m = re.match(r"c(\d)_", k)
        if not m or not isinstance(v, Mapping):
            continue
        why = list(reasons.get(k) or (["void"] if flags.get(k) or v.get("void") else []))
        n = v.get("n")
        if n != parents and not any("registered parents" in w for w in why):
            why.append(f"computed on {_num(n)} of {_num(parents)} registered parents")
        out[m.group(1)] = why
    return out


def c_unavailable(a: Mapping) -> list[str]:
    """Why the exclusion comparison is unavailable although contrast 1 itself is not void, from
    the exclusion rule (ruling D): an unmet requirement such as an invalid ablation, inexact
    coverage or an unverified learner lock. Contrast 1 is then not read anywhere: no endpoint,
    no side of zero, no decomposition."""
    ex = a.get("exclusion_rule") or {}
    out = [
        str(u)
        for u in ex.get("unavailable_reasons") or []
        if not str(u).startswith("contrast 1 is")
    ]
    if not out and ex.get("unmet"):  # a record written before the reasons were kept
        out = ["requirements not met: " + ", ".join(str(u) for u in ex["unmet"])]
    return out


def c_c1_reading(a: Mapping, why: Mapping[str, list[str]]) -> str:
    """Contrast 1's endpoint sentence only for a valid contrast on the registered parents;
    otherwise its reasons and n."""
    con = _by_number(a.get("contrasts")).get("1")
    if con is None:
        return "unavailable"
    if why.get("1"):
        return (
            f"void ({'; '.join(why['1'])}; n = {con.get('n')}): no endpoint or containment is "
            "described"
        )
    return str((a.get("exclusion_rule") or {}).get("c1_reading") or "no reading recorded")


def c_contrast_reading(a: Mapping) -> str:
    """How to read Table C2, beside it in the text: whether the weighted and equal-value
    intervals agree on their side of zero for the valid contrasts, and contrast 1's reading."""
    w = _by_number(a.get("contrasts"))
    eq = _by_number(a.get("contrasts_equal_value"))
    why = c_void_reasons(a)
    unread = {"1"} if c_unavailable(a) else set()
    valid = [k for k in sorted(w) if k in eq and not why.get(k) and k not in unread]
    agree = [k for k in valid if _side(w[k]) == _side(eq[k])]
    differ = [k for k in valid if _side(w[k]) != _side(eq[k])]
    sent = ""
    if valid:
        sent = (
            f"Weighted and equal-value intervals agree on their side of zero for {len(agree)} "
            f"of {len(valid)} valid contrasts"
            + (
                f"; they differ for contrast{'s' if len(differ) > 1 else ''} "
                + ", ".join(differ)
                + ", so those weighted results depend on the focal job's posted value"
                if differ
                else ""
            )
            + ". "
        )
    if not w:
        return sent.strip()
    return f"{sent}Contrast 1: {c_c1_reading(a, why)}.{c_c1_equal_value(a, valid)}"


def c_c1_equal_value(a: Mapping, valid: Sequence[str]) -> str:
    """What the equal-value sensitivity does to contrast 1, when both are valid: its sign and
    its size against the weighted estimate, and why the weighted size is larger."""
    w = _by_number(a.get("contrasts")).get("1") or {}
    eq = _by_number(a.get("contrasts_equal_value")).get("1") or {}
    x, y = w.get("estimate"), eq.get("estimate")
    if "1" not in valid or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return ""
    keeps = "keeps its sign" if (x > 0) == (y > 0) else "changes sign"
    moves = "shrinks" if abs(y) < abs(x) else "grows"
    return (
        f" Contrast 1 {keeps} but {moves} from {x:+.2f} to {y:+.2f} points at equal job "
        "values; its size reflects the focal job's 25% value (the declared stress treatment), "
        "not ordinary equal-value service."
    )


C_DECOMPOSITION_ROWS = (
    ("h_points", "H: the best realised focal choice minus R*age", "{:.2f}"),
    ("u_points", "U: the best realised focal choice minus the full ranker", "{:.2f}"),
    ("h_minus_u_points", "H − U: the full ranker minus R*age (contrast 1)", "{:+.2f}"),
)


def c_decomposition_block(a: Mapping, evidence: str) -> Block:
    """The descriptive decomposition of contrast 1 (adviser section 5) under its own heading:
    what it is, H, U and H − U as a three-row table with plain names, the identity and the
    concentration, and how to read it; or its coverage and why the reading is withheld
    (:func:`oal.program.c_judgment.decomposition`)."""
    from . import c_judgment as cj

    d = a.get("decomposition")
    head = "Decomposition of contrast 1"
    text = cj.decomposition_text(d, c_unavailable(a))
    if not d or d.get("withheld") or "Reading withheld" in text:
        return Block(head, f"<p>{escape(text)}</p>", evidence)
    what = (
        f"{cj.DECOMPOSITION_LABEL[:1].upper()}{cj.DECOMPOSITION_LABEL[1:]}. "
        f"{cj.DECOMPOSITION_TERMS} On every parent-cell, M is the largest realised split share "
        "among node E's focal choices, R is R*age's share and L the full ranker's, averaged over "
        "its training seeds. Cells carry contrast 1's weights and parents count equally."
    )
    rows = [[label, fmt.format(d[k])] for k, label, fmt in C_DECOMPOSITION_ROWS]
    cov = f"{_num(d.get('covered_parents', 0))} of {_num(d.get('registered_parents', 0))}"
    after = (
        f"Points of split share, over {cov} registered parents. H − U reproduces the unrounded "
        f"contrast 1 (difference {d['identity_abs_error']:.1e} points). Parent-level H reaches "
        f"five points on {_num(d['h_at_least_five_parents'])} parents "
        f"({100 * d['h_at_least_five']:.1f}%). {cj.DECOMPOSITION_READING}"
    )
    return Block(
        head,
        f"<p>{escape(what)}</p><div class=table-wrap>"
        + _table(("quantity", "points"), rows, numeric={1})
        + f"</div><p>{escape(after)}</p>",
        evidence,
    )


def c_contrast_table(a: Mapping, ev: str, st: str) -> Fragment:
    """Table C2: the five contrasts with their weighted estimates beside the registered
    sensitivities (ruling D, amendment 6): equal job values and uniform cell weights. Every row
    says whether the contrast is void and why (a void contrast is published, never read), and n
    is given against the registered parents; the agreement sentence and contrast 1's reading
    cover valid contrasts only."""
    w = _by_number(a.get("contrasts"))
    eq = _by_number(a.get("contrasts_equal_value"))
    un = _by_number(a.get("contrasts_uniform_cells"))
    why = c_void_reasons(a)
    unavailable = c_unavailable(a)
    parents = a.get("parents")

    def state(k: str) -> str:
        if why.get(k):
            return "yes: " + "; ".join(why[k])
        if k == "1" and unavailable:
            return "no; unavailable: " + "; ".join(unavailable)
        return "no"

    rows = [
        [
            C_CONTRASTS.get(k, k),
            _ci3(w.get(k)),
            _ci3(eq.get(k)),
            _ci3(un.get(k)),
            f"{_num(w[k].get('n', ''))} of {_num(parents)}",
            state(k),
        ]
        for k in sorted(w)
    ]
    void = [k for k in sorted(w) if why.get(k)]
    sent = (
        f" Void and not read: contrast{'s' if len(void) > 1 else ''} {', '.join(void)} (ruling D)."
        if void
        else ""
    )
    if "1" in w and not why.get("1") and unavailable:
        sent += " Unavailable and not read: contrast 1, because the comparison is incomplete."
    return Fragment(
        "table",
        _table(
            (
                "contrast",
                "weighted (registered), points [99%]",
                "equal job values (sensitivity)",
                "uniform cell weights (sensitivity)",
                "n of registered parents",
                "void",
            ),
            rows,
            numeric={1, 2, 3, 4},
        ),
        "Experiment C contrasts: two-sided 99% paired bootstrap intervals over parents, in "
        "points. The weighted column is the registered one; the equal-value column re-scores "
        "the same runs with equal job values and the uniform column weights the eight cells "
        f"equally (amendment 6, ruling D).{sent}",
        ev,
        st,
    )


def c_decision_line(a: Mapping) -> str:
    """C's decision in one line: contrast 1 (full ranker minus R*age, weighted) with its 99%
    interval and n, and where its upper end lies against +5; a void or unavailable contrast
    with its reasons. The withdrawal of the affirmative claims is stated once, in the section,
    not here."""
    c1 = _by_number(a.get("contrasts")).get("1")
    if not c1 or not isinstance(c1.get("estimate"), (int, float)):
        return "Full ranker minus R*age was not computed."
    why = c_void_reasons(a).get("1")
    if why:
        return f"Full ranker minus R*age is void ({'; '.join(why)}) and is not read (ruling D)."
    unavailable = c_unavailable(a)
    if unavailable:
        return (
            f"Full ranker minus R*age is unavailable ({'; '.join(unavailable)}) and is not read "
            "(ruling D)."
        )
    n = c1.get("n")
    hi = c1.get("upper")
    side = (
        "the upper end is below +5"
        if isinstance(hi, (int, float)) and hi < 5
        else "the upper end is not below +5"
    )
    size = f", n = {n:,}" if isinstance(n, int) else ""
    return f"Full ranker minus R*age {_ci3(c1)} points, 99%{size}; {side}."


def c_baseline_note(a: Mapping) -> str:
    """A descriptive note when a simple registered rule scores as high as the full ranker or
    above R*age: the comparator's weakness, not a registered contrast. Names R*age's setting."""
    pol = a.get("policies") or {}
    full = (pol.get("ranker_full") or {}).get("weighted_mean")
    age = (pol.get("rstar_age") or {}).get("weighted_mean")
    simple = {
        k: v.get("weighted_mean")
        for k, v in pol.items()
        if not k.startswith(_C_LEARNED) and isinstance(v.get("weighted_mean"), (int, float))
    }
    out = ""
    frozen = a.get("rstar_age_frozen")
    if frozen:
        m = re.search(r"\[b=([0-9.]+)\]", str(frozen))
        out += (
            f" R*age is {frozen}"
            + (f", R* with an age penalty of {float(m.group(1)):g} service times" if m else "")
            + ", frozen before evaluation."
        )
    if isinstance(full, (int, float)):
        high = sorted(k for k, v in simple.items() if v >= full)
        if high:
            out += (
                " Descriptive, not a registered contrast: the simple rule"
                + ("s " if len(high) > 1 else " ")
                + ", ".join(f"{k} ({simple[k]:.4f})" for k in high)
                + f" score{'' if len(high) > 1 else 's'} as high as the full ranker "
                f"({full:.4f}), so the ranker's gain over R*age does not show that a learned "
                "ranker was needed at this decision."
            )
            return out
    if isinstance(age, (int, float)):
        above = sorted(k for k, v in simple.items() if v > age)
        if above:
            out += (
                " Descriptive, not a registered contrast: "
                + ", ".join(f"{k} ({simple[k]:.4f})" for k in above)
                + f" also score{'' if len(above) > 1 else 's'} above R*age ({age:.4f})."
            )
    return out


C_PLANNED_PARENTS = {"dev": 128, "eval": 1024}  # section 4's judgment parents per split


class CStudy(_Base):
    """Experiment C from ``run_c.sh`` output: ``analysis.json``, ``manifest.json`` and
    ``eval_rows.jsonl`` as :mod:`oal.program.c_judgment` writes them. A held-out run is scored
    only when its rankers were trained on F's frozen production full corpus and locked before
    evaluation (ruling A); its only verdicts are "five-point gain excluded" and "five-point gain
    not excluded" (ruling D). The analysis records ``study_status``, and a pilot is never
    complete."""

    letter = "c"

    @staticmethod
    def _analysis(run_dir: Path) -> dict | None:
        a = _json(run_dir / "analysis.json")
        return a if a and a.get("schema") == "oal.program.c/1" else None

    def status(self, run_dir: Path) -> Status:
        rows = run_dir / "eval_rows.jsonl"
        a = self._analysis(run_dir)
        if a is None:
            if not rows.exists():
                return Status("not_run", {}, "no rows")
            return Status("incomplete", {}, "rows present but no analysis written (c_judgment)")
        planned = C_PLANNED_PARENTS["dev" if run_dir.name == "dev" else "eval"]
        counts = {"parents_planned": planned, "parents_present": int(a.get("parents") or 0)}
        if not rows.exists() or a.get("eval_rows_sha256") != sha256_file(rows):
            return Status(
                "incomplete", counts, "the analysis does not match eval_rows.jsonl", ("stale",)
            )
        pilot = a.get("study_status") == "pilot"
        why = "; ".join(a.get("corpus_blockers") or []) or str(a.get("verdict", ""))
        if run_dir.name == "dev":
            return Status(
                "development",
                counts,
                "judgment development parents only" + (f"; pilot: {why}" if pilot else ""),
                ("pilot",) if pilot else (),
            )
        if pilot:
            return Status("incomplete", counts, f"pilot: {why}", ("pilot",))
        if counts["parents_present"] < planned:
            return Status("incomplete", counts, "fewer parents than the full tier", ("pilot",))
        return Status("complete", counts, "scored")

    @staticmethod
    def _evidence(a: Mapping) -> str:
        return "pilot" if a.get("study_status") == "pilot" else "simulated"

    def tables(self, run_dir: Path) -> list[Fragment]:
        a = self._analysis(run_dir)
        if not a:
            return []
        st = self.status(run_dir).state
        ev = self._evidence(a)
        pol = a.get("policies") or {}
        ref = "rstar_diagnostic"  # plain R*: reported separately, outside the 15 counted
        rows = sorted(
            ((k, v) for k, v in pol.items() if k != ref),
            key=lambda kv: -float(kv[1].get("weighted_mean") or 0),
        )
        plain = pol.get(ref)
        out = [
            Fragment(
                "table",
                _table(
                    ["policy", "weighted mean split share", "uniform-cell mean"],
                    [
                        [p, f"{v.get('weighted_mean', 0):.4f}", f"{v.get('uniform_mean', 0):.4f}"]
                        for p, v in rows
                    ],
                ),
                "Experiment C: weighted (section 4 cell weights) and uniform-cell mean split "
                f"share per counted policy, {_num(a.get('parents'))} parents x 8 cells "
                f"({a.get('label')})."
                + (
                    f" Plain R*, reported separately outside the 15 counted policies: weighted "
                    f"{plain.get('weighted_mean', 0):.4f}, uniform-cell "
                    f"{plain.get('uniform_mean', 0):.4f}."
                    if isinstance(plain, Mapping)
                    else " Plain R* is not recorded."
                )
                + c_baseline_note(a),
                ev,
                st,
            )
        ]
        con = a.get("contrasts") or {}
        if con:
            reading = c_contrast_reading(a)
            out.append(replace(c_contrast_table(a, ev, st), notes=(reading,) if reading else ()))
        out.extend(c_diagnostics(a, ev, st))
        return out

    def figures(self, run_dir: Path) -> list[Fragment]:
        return []

    def notes(self, run_dir: Path) -> list[Block]:
        """Beside the verdict, under its own heading: the descriptive decomposition of contrast
        1 (:func:`c_decomposition_block`), or its coverage and why it is withheld."""
        a = self._analysis(run_dir)
        if not a:
            return []
        return [c_decomposition_block(a, self._evidence(a))]

    def claims(self, run_dir: Path) -> list[Claim]:
        st = self.status(run_dir)
        if st.state != "complete":
            return not_available("c", st)
        a = self._analysis(run_dir) or {}
        d, r = DECISIONS["c"][0]
        return [Claim(d, r, str(a.get("verdict", "")), "simulated", st.state, c_decision_line(a))]

    def headline(self, run_dir: Path) -> str:
        a = self._analysis(run_dir) or {}
        c1 = _by_number(a.get("contrasts")).get("1")
        if not c1:
            return ""
        why = c_void_reasons(a).get("1")
        if why:
            return (
                f"Full ranker minus R*age: void ({'; '.join(why)}; n = {_num(c1.get('n', '?'))}): "
                "not read (ruling D)."
            )
        reading = str((a.get("exclusion_rule") or {}).get("reading") or "")
        if reading.startswith("unavailable"):
            return f"Full ranker minus R*age: {reading}: not read (ruling D)."
        return (
            f"Full ranker minus R*age: {_ci3(c1)} points (99%), n = {_num(c1.get('n', '?'))} parents; "
            "excluded only if the upper end is below +5."
        )

    def cost(self, run_dir: Path) -> dict | None:
        """C's cost as its own projection (:func:`oal.program.c_judgment.project_cost`) splits
        it: CPU seconds per policy-episode of the held-out evaluation (the plan's unit, n x 8 x
        15 for n parents), and the part no tier reduces: the demonstration and R*age episode
        runs (``fixed_cpu_s``, parallel) and training plus the Python stages
        (``fixed_serial_s``, which more threads do not shorten). The plan projects a tier as
        ``fixed_cpu_s / threads + fixed_serial_s + units * seconds_per_unit / threads``,
        :func:`~oal.program.c_judgment.projected_wall_s`. An analysis whose projection does not
        split the two cannot size a tier: None."""
        p = (self._analysis(run_dir) or {}).get("projection") or {}
        need = ("cpu_s_per_episode", "episode_runs_fixed", "episode_runs_per_eval_parent")
        if not all(p.get(k) for k in need):
            return None
        cpu = float(p["cpu_s_per_episode"])
        a = self._analysis(run_dir) or {}
        # A held-out run of the full allocation is the cost of the full run, measured.
        full = run_dir.name != "dev" and int(a.get("parents") or 0) == C_PLANNED_PARENTS["eval"]
        return {
            "seconds_per_unit": float(p["episode_runs_per_eval_parent"]) * cpu / (8 * 15),
            "fixed_cpu_s": float(p["episode_runs_fixed"]) * cpu,
            "fixed_serial_s": float(p["fixed_serial_s"])
            if p.get("fixed_serial_s") is not None
            else float(p.get("training_s_full_serial") or 0.0)
            + float(p.get("python_s_full") or 0.0),
            "unit": "episode",
            # The threads the analysed run actually used, as its own record states them.
            "threads": int(
                ((self._analysis(run_dir) or {}).get("timings_measured") or {}).get("threads") or 0
            ),
            "label": "measured on this held-out run of the full allocation"
            if full
            else f"measured on this {'development' if run_dir.name == 'dev' else 'held-out'} "
            "run, projected to the full run",
        }


def _f3(v: object) -> str:
    return f"{v:.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else ""


def _pp_ci(r: Mapping, key: str) -> str:
    """``-4.03 [-5.05, -3.03]`` from ``{key}_pp``, ``{key}_lo95`` and ``{key}_hi95``."""
    v, lo, hi = r.get(f"{key}_pp"), r.get(f"{key}_lo95"), r.get(f"{key}_hi95")
    if not isinstance(v, (int, float)):
        return ""
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        return f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    return f"{v:+.2f}"


def _of(n: object, total: object) -> str:
    """'n of total' with thousands separators, or n alone when no total is recorded."""
    if not isinstance(n, int):
        return "" if n is None else str(n)
    return f"{n:,} of {total:,}" if isinstance(total, int) else f"{n:,}"


def d_init_note(rows: Sequence[Mapping]) -> str:
    """Matched initial checkpoints, and initial policies that deliver nothing: both make
    'final minus initial' a poor measure of learning."""
    init = {
        (r.get("algo"), r.get("trainer_seed")): r for r in rows if r.get("checkpoint") == "init"
    }
    keys = ("mean_split_share", "decisions", "applied_mismatch", "worst5_mean", "p05")
    same = sorted(
        s
        for (algo, s) in init
        if algo == "ddqn"
        and ("ippo", s) in init
        and all(init[("ddqn", s)].get(k) == init[("ippo", s)].get(k) for k in keys)
    )
    out = ""
    if same:
        out += (
            " Double DQN and IPPO build the same non-recurrent network from the trainer seed, so "
            "matched seeds start from the same weights: their initial rows are identical for "
            f"trainer seed{'s' if len(same) > 1 else ''} {', '.join(str(x) for x in same)}."
        )
    out += d_dead_start_note(init)
    return out


def _and(xs: Sequence[str]) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def d_dead_start_note(init: Mapping[tuple, Mapping]) -> str:
    """Initial policies that deliver nothing, per method and trainer seed: methods that start
    from different networks can differ at the same seed, so each sentence names its methods."""
    from . import d_rl

    order = list(d_rl.METHOD_NAMES)
    dead: dict[object, list[str]] = {}
    for (algo, seed), r in init.items():
        if seed is not None and r.get("mean_split_share") == 0:
            dead.setdefault(seed, []).append(str(algo))
    if not dead:
        return ""
    groups: dict[tuple[str, ...], list[str]] = {}
    for seed, algos in sorted(dead.items(), key=lambda kv: str(kv[0])):
        key = tuple(sorted(algos, key=lambda a: order.index(a) if a in order else 99))
        groups.setdefault(key, []).append(str(seed))
    parts = []
    for algos, seeds in groups.items():
        names = _and([d_rl.METHOD_NAMES.get(a, a) for a in algos])
        plural = len(seeds) > 1
        parts.append(
            f"For {names}, the initial polic{'ies' if plural else 'y'} of trainer "
            f"seed{'s' if plural else ''} {_and(seeds)} deliver{'' if plural else 's'} nothing "
            "(mean split share 0)."
        )
    return (
        " "
        + " ".join(parts)
        + " For those runs final minus initial measures the distance from a non-working start, "
        "not learning."
    )


def d_runs_table(rep: Mapping) -> str:
    """Table D2: one row per training run of report.json."""
    runs = rep.get("runs") or []
    if not runs:
        return ""
    restart = (rep.get("restart_check") or {}).get("methods") or {}

    def num(v, fmt="{:,}"):
        return "" if v is None else fmt.format(v)

    def passed(algo: str) -> str:
        m = restart.get(algo)
        if not m:
            return "not run"
        return "passed" if m.get("metrics_equal") and m.get("parameters_equal") else "failed"

    body = [
        [
            _d_policy(r),
            num(r.get("decisions")),
            num(r.get("overshoot")),
            num(r.get("episodes")),
            num(r.get("gradient_updates")),
            num(r.get("cpu_s"), "{:,.0f}"),
            num(r.get("peak_rss_mib"), "{:,.0f}"),
            num(r.get("restarts")),
            _of(r.get("train_applied_mismatch"), r.get("decisions")),
            passed(str(r.get("algo"))),
        ]
        for r in runs
    ]
    return _table(
        (
            "run",
            "decisions",
            "overshoot",
            "episodes",
            "gradient updates",
            "CPU (s)",
            "peak memory (MiB)",
            "restarts",
            "proposed ≠ applied (of decisions)",
            "restart check (method)",
        ),
        body,
        numeric=set(range(1, 9)),
    )


def _d_resumed(r: Mapping) -> bool:
    return isinstance(r.get("restarts"), int) and r["restarts"] > 0


def d_inference_per_decision(rep: Mapping) -> list[tuple[str, float, float, int]]:
    """Measured CPU inference time per submitted training decision, in microseconds, by method:
    report.json's ``inference_s`` (wall time of the policy's action computation during
    training, batched over a wave's episodes) over its ``decisions``, as ``(method, lowest,
    highest, runs)`` over the method's runs that were not resumed. Recorded fields only."""
    by: dict[str, list[float]] = {}
    for r in rep.get("runs") or []:
        t, n = r.get("inference_s"), r.get("decisions")
        if _d_resumed(r) or isinstance(t, bool) or not isinstance(t, (int, float)):
            continue
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            continue
        by.setdefault(str(r.get("method") or r.get("algo") or "?"), []).append(1e6 * t / n)
    return [(m, min(v), max(v), len(v)) for m, v in by.items()]


# Section 1.4: actual CPU inference timing, separately, and energy marked unavailable. Why each
# study other than D has no inference timing (its records hold none).
RESOURCE_UNMEASURED = {
    "a": "rules only, simulated with a fixed 10 ms decision time and no inference power "
    "(entry 23); no inference timing recorded",
    "b": "rules only, placement by the frozen R* (entry 26); no inference timing recorded",
    "c": "the ranker's fitting and stage times are recorded (fit_cost.json), not its time per "
    "decision",
    "e": "rules only; no inference timing recorded",
}
RESOURCE_ENERGY = "unavailable: no launch recorded host energy"


def resource_evidence_rows(runs: Path) -> list[list[str]]:
    """One row per study: CPU inference time per decision, measured (D's held-out pilot, from
    :func:`d_inference_per_decision`) or unavailable with why, and energy, unavailable for
    every study."""
    rows = []
    for letter in LETTERS:
        if letter == "d":
            rep = _json(runs / "d" / "eval" / "pilot" / "report" / "report.json") or {}
            got = d_inference_per_decision(rep)
            cell = (
                "measured: "
                + "; ".join(
                    f"{m} {lo:,.1f} to {hi:,.1f} µs ({n} run{'s' if n != 1 else ''})"
                    for m, lo, hi, n in got
                )
                + " per submitted training decision (report.json's inference_s over its "
                "decisions: wall time of the policy's batched action computation on this CPU "
                "during training; the greedy evaluation's was not timed separately)"
                if got
                else "unavailable: the pilot's report records no inference time"
            )
        elif letter == "f":
            cell = "not applicable: no model was trained or run (the joint lock is pending)"
        else:
            cell = f"unavailable: {RESOURCE_UNMEASURED[letter]}"
        rows.append([f"Experiment {letter.upper()}", cell, RESOURCE_ENERGY])
    return rows


def resource_evidence_html(runs: Path) -> str:
    rows = resource_evidence_rows(runs)
    return (
        "<h3>Resource evidence (section 1.4)</h3><p class=notes>Section 1.4 asks for actual "
        "CPU inference timing, reported apart from the decision-quality comparisons, and for "
        "energy measurements that are missing to be marked unavailable. Each item is marked "
        "measured or unavailable. D's times per decision are computed after the run from the "
        "inference seconds and submitted decisions each training run's report.json records "
        "(Tables D2 and D3), a post-run diagnostic. The throughput under Cost per unit and the "
        "rate in Table D3 are not inference timing.</p><div class=table-wrap>"
        + _table(("study", "CPU inference time per decision", "energy"), rows)
        + "</div>"
    )


def d_timing_table(rep: Mapping) -> str:
    """Section 5's time and throughput per training run. The rate is submitted decisions per
    second of training time (report.json's ``decisions_per_s``, which excludes the evaluation),
    so both times are shown beside the elapsed time; a resumed run is marked."""
    runs = rep.get("runs") or []
    keys = ("elapsed_s", "decisions_per_s", "environment_s", "inference_s", "optimization_s")
    if not any(r.get(k) is not None for r in runs for k in keys):
        return ""

    def num(v: object, fmt: str = "{:,.1f}") -> str:
        return fmt.format(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else ""

    body = [
        [
            _d_policy(r) + (" (resumed)" if _d_resumed(r) else ""),
            num(r.get("elapsed_s")),
            num(r.get("train_wall_s")),
            num(r.get("eval_wall_s")),
            num(r.get("decisions_per_s"), "{:,.0f}"),
            num(r.get("environment_s")),
            num(r.get("inference_s")),
            num(r.get("optimization_s")),
            num(r.get("serialization_s")),
        ]
        for r in runs
    ]
    return _table(
        (
            "run",
            "elapsed (s)",
            "training (s)",
            "evaluation (s)",
            "decisions per training second",
            "environment (s)",
            "inference (s)",
            "optimization (s)",
            "serialization (s)",
        ),
        body,
        numeric=set(range(1, 9)),
    )


D_NOTHING_APPLIED = (
    "nothing applied: the engine applied no menu entry (rejected as stale, a fallback action "
    "not on the menu, or the episode ended first)"
)


def d_choice_table(rep: Mapping) -> str:
    """Section 5's choice accounting, in training (per run, of its submitted decisions) and in
    the greedy evaluation (per policy). The mismatches (proposed ≠ applied) split into decisions
    where the engine applied nothing (``applied_none`` in the training metrics) and those where
    it applied another entry; the two add up to the mismatches. The evaluation rows record only
    the total. Fallbacks, stale choices, invalid proposals and abstentions are separate counts."""
    rows = []
    for r in rep.get("runs") or []:
        n = r.get("decisions")
        mis, none = r.get("train_applied_mismatch"), r.get("train_applied_none")
        other = mis - none if isinstance(mis, int) and isinstance(none, int) else None
        rows.append(
            [
                _d_policy(r),
                "training",
                _of(mis, n),
                _of(none, n) if none is not None else "not recorded",
                _of(other, n) if other is not None else "not recorded",
                _of(r.get("train_engine_fallbacks"), n),
                _of(r.get("train_stale_choices"), n),
                _of(r.get("train_invalid_proposals"), n),
                _of(r.get("train_policy_abstain"), n),
            ]
        )
    for r in rep.get("evaluation") or []:
        n = r.get("decisions")
        mis = r.get("applied_mismatch")
        rows.append(
            [
                _d_policy(r),
                f"evaluation, {r.get('checkpoint', '')}",
                _of(mis, n),
                "not recorded" if mis else ("0" if mis == 0 else ""),
                "not recorded" if mis else ("0" if mis == 0 else ""),
                _of(r.get("fallbacks"), n),
                _of(r.get("stale_choices"), n),
                _of(r.get("invalid_proposals"), n),
                _of(r.get("policy_abstain"), n),
            ]
        )
    if not any(any(c not in ("", "not recorded") for c in row[2:]) for row in rows):
        return ""
    return _table(
        (
            "run or policy",
            "phase",
            "proposed ≠ applied",
            "of which nothing applied",
            "of which another entry applied",
            "fallbacks",
            "stale choices",
            "invalid proposals",
            "abstentions",
        ),
        rows,
        numeric={2, 3, 4, 5, 6, 7, 8},
    )


def d_restart_note(rep: Mapping) -> str:
    rc = rep.get("restart_check") or {}
    if not rc:
        return "restart check was not run."
    where = rc.get("parents", "?")
    seed = rc.get("trainer_seed", "?")
    ok = "passed" if rc.get("equivalent") else "failed"
    waves = sorted({m.get("waves") for m in (rc.get("methods") or {}).values() if m.get("waves")})
    n = f"{waves[0]} " if len(waves) == 1 else ""
    return (
        f"restart check {ok} as a harness check on {where} parents with trainer seed {seed}: "
        f"per method, {n}training waves run without a break are compared, in metrics and in "
        "final parameters, with one wave, a checkpoint, a fresh trainer loaded from it and the "
        "remaining waves."
    )


def _d_policy(r: Mapping) -> str:
    from . import d_rl

    algo = r.get("algo")
    if algo in d_rl.METHOD_NAMES and r.get("trainer_seed") is not None:
        return f"{d_rl.METHOD_NAMES[algo]}, trainer seed {r['trainer_seed']}"
    return str(r.get("policy", ""))


class DStudy(_Base):
    """Experiment D from ``run_d.sh`` output, through :mod:`oal.program.d_rl`: the pilot is
    ``d/eval/pilot/``; development holds the harness check ``d/dev/harness/`` and the
    calibration ``d/dev/calibrate/``. D is at most pilot evidence (ruling 7) and is never
    ranked."""

    letter = "d"

    @staticmethod
    def _root(run_dir: Path) -> Path:
        return run_dir / ("pilot" if run_dir.name == "eval" else "harness")

    def _report(self, run_dir: Path) -> dict | None:
        return _json(self._root(run_dir) / "report" / "report.json")

    @staticmethod
    def _evidence(run_dir: Path, rep: dict) -> str:
        """'pilot' only for a pilot directory that d_rl found no harness reason in."""
        harness = (rep.get("state") or {}).get("harness_check")
        return "pilot" if run_dir.name == "eval" and not harness else "simulated"

    def status(self, run_dir: Path) -> Status:
        from . import d_rl

        root = self._root(run_dir)
        cal = run_dir / "calibrate" / "calibration.json"
        if not (root / "plan.json").exists():
            if run_dir.name == "dev" and cal.exists():
                return Status("development", {}, "calibration only (weights discarded)")
            return Status("not_run", {}, "no rows")
        try:
            data = d_rl.load(root)
        except d_rl.AnalysisRefused as e:
            return Status("incomplete", {}, f"analysis refused: {e}")
        state = d_rl.completeness(data)
        try:
            problems = d_rl.check_inputs(data)
        except d_rl.AnalysisRefused as e:
            problems = [f"analysis refused: {e}"]
        counts = {
            "runs_planned": int(state["runs_planned"]),
            "runs_complete": int(state["runs_complete"]),
            "parents_planned": d_rl.EVAL_PARENTS,
            "parents_present": int(state["eval_parents"]),
        }
        if self._report(run_dir) is None:
            return Status("incomplete", counts, "no analysis written (oal.program.d_rl)")
        if run_dir.name == "dev":
            return Status(
                "development", counts, "harness check on integration parents", ("harness check",)
            )
        if problems:
            return Status("incomplete", counts, "; ".join(problems), ("pilot",))
        if state["full_pilot"]:
            return Status("complete", counts, "full nine-run pilot", ("pilot",))
        if state.get("harness_check"):
            why = "; ".join(state["harness_check"])
            return Status("incomplete", counts, f"harness check: {why}", ("harness check",))
        return Status(
            "incomplete", counts, f"tier {state['tier']}: incomplete pilot", ("pilot", "incomplete")
        )

    def tables(self, run_dir: Path) -> list[Fragment]:
        st = self.status(run_dir).state
        rep = self._report(run_dir)
        if not rep:
            return []
        # Ruling H: the section 5 table and its caption only for a complete, valid pilot; an
        # incomplete pilot or a harness check in the pilot directory shows neither.
        if run_dir.name == "eval" and st != "complete":
            return []
        ev = self._evidence(run_dir, rep)
        out = []
        boot = rep.get("bootstrap") or {}
        how = (
            f"Brackets: descriptive paired-parent {100 * float(boot.get('confidence', 0.95)):g}% "
            f"bootstrap intervals over whole evaluation parents "
            f"({int(boot.get('resamples', 0)):,} resamples)."
        )
        rows = rep.get("evaluation") or []
        if rows:
            # The parent count is the same for every policy: said once in the caption, not
            # repeated in a first column that pushes the estimates off a phone's screen.
            counts = {r.get("n_parents") for r in rows}
            same = len(counts) == 1
            body = [
                [
                    _d_policy(r),
                    r.get("checkpoint", ""),
                    _f3(r.get("mean_split_share")),
                    _f3(r.get("worst5_mean")),
                    _f3(r.get("p05")),
                    _pp_ci(r, "minus_init"),
                    _pp_ci(r, "minus_rstar"),
                    _of(r.get("applied_mismatch"), r.get("decisions")),
                    r.get("hard_violations", ""),
                ]
                + ([] if same else [_num(r.get("n_parents", ""))])
                for r in rows
            ]
            parents = (
                f"the same {_num(rows[0].get('n_parents', '?'))} evaluation parents"
                if same
                else "the evaluation parents (each row's count in its last column)"
            )
            note = d_init_note(rows).strip()
            out.append(
                Fragment(
                    "table",
                    _table(
                        (
                            "policy",
                            "checkpoint",
                            "mean split share",
                            "worst 5% mean",
                            "5th percentile",
                            "final minus initial (pp)",
                            "minus R* (pp)",
                            "applied mismatches (of decisions)",
                            "hard violations",
                        )
                        + (() if same else ("parents",)),
                        body,
                        numeric=set(range(2, 10)),
                    ),
                    f"Table D1: {rep.get('caption', '')} Greedy evaluation on {parents} for "
                    "every policy. Split share is a fraction from 0 to 1; differences are "
                    "percentage points (pp) of split share. Applied mismatches count decisions "
                    f"whose applied action differed from the proposed one. {how} "
                    f"{rep.get('no_ordering', '')}",
                    ev,
                    st,
                    notes=(note,) if note else (),
                )
            )
        runs = d_runs_table(rep)
        if runs:
            out.append(
                Fragment(
                    "table",
                    runs,
                    "Table D2: every training run as report.json records it (ruling H): submitted "
                    "decisions against the budget of one million (overshoot: decisions beyond the "
                    "budget, from completing the last wave), episodes, gradient updates, CPU time, peak memory of the trainer "
                    "process, restarts, and proposed actions the engine applied differently. The "
                    + d_restart_note(rep),
                    ev,
                    st,
                )
            )
        timing = d_timing_table(rep)
        if timing:
            out.append(
                Fragment(
                    "table",
                    timing,
                    "Time and throughput of every training run (section 5), as report.json "
                    "records them. Elapsed time is training plus the greedy evaluation. The rate "
                    "is submitted decisions per second of training time, without the "
                    "evaluation. Environment, inference, optimization and serialization are "
                    "parts of the training time. A resumed run was restarted from its "
                    "checkpoint: its times are those its processes recorded, so it is not "
                    "comparable with the others. Host timings, not a comparison of methods.",
                    "measured",
                    st,
                )
            )
        choices = d_choice_table(rep)
        if choices:
            out.append(
                Fragment(
                    "table",
                    choices,
                    "Choice accounting (section 5), in training (of submitted decisions) and in "
                    "the greedy evaluation. Proposed ≠ applied counts decisions whose applied "
                    "action differed from the proposed one. It splits into "
                    f"{D_NOTHING_APPLIED}, and another entry applied. The two add up to the "
                    "total. The evaluation records only the total. Fallbacks, stale choices, "
                    "invalid proposals and abstentions are separate engine counts: one decision "
                    "can be in several.",
                    ev,
                    st,
                )
            )
        seeds = rep.get("seeds") or []
        if seeds:
            body = [
                [
                    r.get("method", r.get("algo", "")),
                    f"{r.get('seeds_evaluated', '?')} of {r.get('seeds_planned', '?')}",
                    ", ".join(_f3(x) for x in r.get("final_mean_by_seed") or []),
                    _f3(r.get("final_sd_across_seeds")),
                    _pp_ci(
                        {
                            "x_pp": r.get("seed_averaged_minus_rstar_pp"),
                            "x_lo95": r.get("seed_averaged_lo95"),
                            "x_hi95": r.get("seed_averaged_hi95"),
                        },
                        "x",
                    ),
                ]
                for r in seeds
            ]
            out.append(
                Fragment(
                    "table",
                    _table(
                        (
                            "method",
                            "trainer seeds evaluated",
                            "final mean split share by seed",
                            "SD across seeds",
                            "seed-averaged final minus R* (pp)",
                        ),
                        body,
                        numeric={3, 4},
                    ),
                    "Across trainer seeds (descriptive): each seed's final greedy mean split "
                    "share, their standard deviation, and the seed-averaged final policy minus "
                    f"R* in percentage points. {how} Not a ranking.",
                    ev,
                    st,
                )
            )
        return out

    def figures(self, run_dir: Path) -> list[Fragment]:
        from . import d_rl

        st = self.status(run_dir).state
        rep = self._report(run_dir) or {}
        if run_dir.name == "eval" and st != "complete":
            return []  # ruling H: no section 5 figure or caption for an incomplete pilot
        root = self._root(run_dir)
        try:
            data = d_rl.load(root)
            panels = d_rl.training_curve_panels(data)
        except (d_rl.AnalysisRefused, OSError, KeyError, ValueError):
            return []
        seeds = data["plan"]["trainer_seeds"]
        legend = "".join(
            f"<li>{d_rl.seed_legend_swatch(j)}<span>trainer seed {s}</span></li>"
            for j, s in enumerate(seeds)
        )
        html = f"<ul class=legend>{legend}</ul><div class=panels>{''.join(panels)}</div>"
        ev = self._evidence(run_dir, rep)
        # Section 5's mandatory caption goes with the figure as with Table D1, when the
        # pilot's own report carries it (the full tier only, entry 174).
        reg = f" {d_rl.CAPTION}" if rep.get("caption") == d_rl.CAPTION else ""
        return [Fragment("figure", html, d_rl.curve_caption() + reg, ev, st)]

    def claims(self, run_dir: Path) -> list[Claim]:
        from . import d_rl

        st = self.status(run_dir)
        if st.state != "complete":
            return not_available("d", st)
        d, r = DECISIONS["d"][0]
        return [Claim(d, r, "pilot reported, no ranking", "pilot", st.state, d_rl.NO_ORDERING)]

    def headline(self, run_dir: Path) -> str:
        """What the pilot found, descriptively: how many training runs reached the decision
        budget, and the range of the final greedy policies' difference from R*."""
        from . import d_rl

        rep = self._report(run_dir) or {}
        runs = rep.get("runs") or []
        final = [
            r
            for r in rep.get("evaluation") or []
            if r.get("checkpoint") == "final" and isinstance(r.get("minus_rstar_pp"), (int, float))
        ]
        if not runs or not final:
            return ""
        budget = int(runs[0].get("budget") or d_rl.BUDGET)
        reached = sum(1 for r in runs if int(r.get("decisions") or 0) >= budget)
        lo = min(r["minus_rstar_pp"] for r in final)
        hi = max(r["minus_rstar_pp"] for r in final)
        n = final[0].get("n_parents", "?")
        return (
            f"{reached} of {len(runs)} training runs reached {budget:,} decisions. Final greedy "
            f"policies minus R*: {lo:+.2f} to {hi:+.2f} points across the {len(final)} runs, "
            f"n = {_num(n)} parents each (pilot, descriptive, no ranking)."
        )

    def cost(self, run_dir: Path) -> dict | None:
        if run_dir.name == "eval":
            # The pilot's own runs: CPU seconds of every trainer over its submitted decisions.
            runs = [
                x
                for x in (self._report(run_dir) or {}).get("runs") or []
                if x.get("cpu_s") and x.get("decisions")
            ]
            if not runs:
                return None
            return {
                "seconds_per_unit": sum(x["cpu_s"] for x in runs)
                / sum(x["decisions"] for x in runs),
                "unit": "trainer decision",
                "threads": 0,
                "label": "measured",
            }
        c = _json(run_dir / "calibrate" / "calibration.json") or {}
        runs = [x for x in c.get("runs") or [] if x.get("cpu_s") and x.get("budget_transitions")]
        if not runs:
            return None
        spu = sum(x["cpu_s"] for x in runs) / sum(x["budget_transitions"] for x in runs)
        return {
            "seconds_per_unit": spu,
            "unit": "trainer decision",
            # Trainers times torch threads per trainer, as the calibration records them.
            "threads": int((c.get("threads") or {}).get("trainers") or 0)
            * int((c.get("threads") or {}).get("torch_per_trainer") or 0),
            "label": str(c.get("label", "measured")),
        }


# Experiment F's disclosure state as the report reads it (ruling C): no lock, a refused lock, a lock
# with no logged unsealing, or a verified unsealing. The report never unseals: it reads the sealed
# document only after `f_score --unseal` has logged an unsealing under this freeze's lock.
F_SEALED = "sealed"
F_LOCKED = "locked, not unsealed"
F_REFUSED = "lock refused"
F_UNSEALED = "unsealed"


@dataclass(frozen=True)
class FDisclosure:
    state: str
    detail: str = ""
    lock: Mapping | None = None
    unsealed_utc: str = ""
    sealed: Mapping | None = None


def f_disclosure(run_dir: Path, freeze: Mapping) -> FDisclosure:
    """Where F's sealed values stand: :data:`F_SEALED` (no model lock), :data:`F_REFUSED`
    (a lock that cannot open this freeze, or a log under another lock), :data:`F_LOCKED` (a
    complete lock bound to this freeze, no logged unsealing) or :data:`F_UNSEALED` (a logged
    unsealing under that lock, and the sealed contents verify against the released
    commitment)."""
    from . import f_corpus, f_seal

    lock_path = run_dir / f_seal.LOCK_FILE
    if not lock_path.exists():
        return FDisclosure(F_SEALED, "no model lock (model_lock.json)")
    lock = _json(lock_path)
    freeze_sha = sha256_file(run_dir / "freeze.json")
    try:
        problems = f_seal.lock_problems(lock, dict(freeze), freeze_sha, f_corpus.load_config())
    except f_seal.SealError as e:
        problems = [str(e)]
    if problems:
        return FDisclosure(F_REFUSED, "; ".join(problems), lock)
    lock_sha = sha256_file(lock_path)
    commit = (freeze.get("sealed") or {}).get("commitment")
    log = run_dir / f_seal.UNSEAL_LOG
    entries = read_rows(log) if log.exists() else []
    if entries and entries[0].get("lock_sha256") != lock_sha:
        return FDisclosure(
            F_REFUSED, "the model lock differs from the one the first unsealing used", lock
        )
    ok = [
        e
        for e in entries
        if e.get("lock_sha256") == lock_sha
        and e.get("freeze_sha256") == freeze_sha
        and e.get("commitment") == commit
    ]
    if not ok:
        return FDisclosure(F_LOCKED, "no unsealing logged under this lock and freeze", lock)
    try:
        sealed = f_seal.read_sealed(run_dir, dict(freeze))
    except (f_seal.SealError, ValueError) as e:
        return FDisclosure(F_REFUSED, f"the sealed contents do not verify: {e}", lock)
    return FDisclosure(F_UNSEALED, "", lock, str(ok[0].get("unsealed_utc", "")), sealed)


# The registered quotas of section 7 (training, development, ordinary test, hardware holdout).
F_REGISTERED_QUOTAS = {"train": 3584, "dev": 768, "test": 768, "holdout": 512}


def _contender_names(names: Sequence[str]) -> str:
    """``qwen3.5-0.8b``, ``qwen3.5-2b`` → "Qwen3.5 0.8B and 2B"; other names as written."""
    sizes = [n.split("-", 1)[1].upper() for n in names if n.startswith("qwen3.5-")]
    if len(sizes) == len(names) and sizes:
        body = sizes[0] if len(sizes) == 1 else ", ".join(sizes[:-1]) + " and " + sizes[-1]
        return "Qwen3.5 " + body
    return ", ".join(names)


def f_pending_statement(run_dir: Path, freeze: Mapping) -> str | None:
    """The statement F's section carries while the joint model lock is incomplete (the
    adviser's section 3), every field filled only from what this report verifies: the audit
    status and quotas the freeze record releases, the commitment checked against the sealed
    files (verification only, nothing shown or logged), C's own learner lock and whether it was
    fitted on this freeze, and that every other planned contender is pending. A contender's
    state is read from a model lock only once that lock verifies (F_LOCKED, F_UNSEALED), which
    never happens here: a refused lock (another freeze, a partial lock, a revocable withdrawal)
    withdraws nothing, and the statement says it exists and does not verify. An unsealing
    logged without a verified lock, or sealed files that fail the commitment, mean the sealing
    can no longer be relied on, and the statement says so in place of "remain sealed". Nothing
    protected is shown. None once a complete lock bound to this freeze exists."""
    from . import c_lock, f_seal

    disc = f_disclosure(run_dir, freeze)
    if disc.state in (F_LOCKED, F_UNSEALED):
        return None
    commit = (freeze.get("sealed") or {}).get("commitment")
    seal_problem = ""
    if commit:
        try:
            f_seal.read_sealed(run_dir, dict(freeze))
        except (f_seal.SealError, ValueError) as e:
            seal_problem = str(e)
    log = run_dir / f_seal.UNSEAL_LOG
    unsealed = log.exists() and any(x.strip() for x in log.read_text().splitlines())
    status, profile = freeze.get("status"), freeze.get("profile")
    if profile != "production":
        audit = f"not run: this is a {profile or 'unknown'}-profile corpus (status {status})"
    elif status == "frozen" and seal_problem:
        audit = (
            "recorded as complete, but the sealed files do not verify against the released "
            "commitment"
        )
    elif status == "frozen":
        audit = "complete: the production corpus is frozen"
    else:
        why = "; ".join(str(r) for r in freeze.get("reasons") or []) or "no reason released"
        audit = f"not passed (status {status}: {why})"
    out = [f"F production audit {audit}."]
    quotas = {k: int(v) for k, v in (freeze.get("tier_quotas") or {}).items()}
    if quotas == F_REGISTERED_QUOTAS:
        out.append(
            "The frozen quotas are 3,584 training, 768 development, 768 ordinary test and 512 "
            "hardware holdout decisions."
        )
    else:
        out.append(
            "The released quotas are not the registered 3,584 training, 768 development, 768 "
            f"ordinary test and 512 hardware holdout decisions ({quotas or 'none released'})."
        )
    if not commit:
        out.append("No commitment is released.")
    elif seal_problem:
        out.append(f"The released commitment {commit} does not verify: {seal_problem}.")
    else:
        out.append(f"The commitment is {commit}, verified against the sealed files.")
    out.append("Outcome-dependent checks are shown as pass or fail only.")
    c_dir = run_dir.parent.parent / "c" / run_dir.name
    try:
        doc = c_lock.read(c_dir)
    except c_lock.LockRefused as e:
        doc, bad = None, [str(e)]
    else:
        bad = c_lock.problems(doc) if doc is not None else []
    if doc is None and not bad:
        ranker = "has no learner lock yet"
    elif bad:
        ranker = f"has a learner lock that does not verify ({'; '.join(bad)})"
    else:
        src = doc.get("source") or {}
        fitted = (
            src.get("freeze_sha256") == sha256_file(run_dir / "freeze.json")
            and src.get("sealed_commitment") == commit
        )
        ranker = (
            "is locked by its own learner lock (content digest, lock_sha256: "
            f"{doc.get('lock_sha256')}, "
        ) + ("fitted on this freeze's corpus)" if fitted else "not fitted on this freeze's corpus)")
    out.append(f"The C ranker {ranker} and is separate from the joint F model lock.")
    try:
        planned = list(f_seal.frozen_contenders(dict(freeze)))
    except f_seal.SealError as e:
        planned = []
        out.append(f"The planned contenders cannot be read: {e}.")
    # Only a verified lock can withdraw a contender, and none verifies on this path: every
    # planned contender other than C's ranker stays pending.
    pending = [n for n in planned if n != f_seal.C_CONTENDER]
    if pending:
        out.append(
            f"{_contender_names(pending)} remain{'s' if len(pending) == 1 else ''} pending "
            "because no GPU rental has been authorized."
        )
    out.append("None has been withdrawn.")
    if disc.state == F_REFUSED:
        out.append(
            f"A model lock ({f_seal.LOCK_FILE}) exists but does not verify ({disc.detail}); "
            "it locks and withdraws nothing."
        )
    out.append(
        "The joint lock is incomplete"
        + (" and no unsealing has occurred." if not unsealed else "; an unsealing is logged.")
    )
    rental = (freeze.get("rental") or {}).get("decision", "no-go")
    withheld = (
        "Gate values, label statistics, four baselines, test and hardware results, ranker "
        "offline score and offline calibration"
    )
    if unsealed or seal_problem:
        why = (
            "an unsealing is logged without a complete, verified model lock"
            if unsealed
            else "the sealed files do not verify against the commitment"
        )
        out.append(
            f"This is outside the protocol: {why}, so the sealing can no longer be relied on. "
            f"{withheld} are not shown here."
        )
    else:
        out.append(f"{withheld} remain sealed.")
    out.append(
        f"Rental is {rental}. C's native result concerns separate judgment parents and the "
        "prespecified five-point margin only."
    )
    return " ".join(out)


def f_dryrun(run_dir: Path, freeze: Mapping) -> tuple[str, str] | None:
    """The exact-resume dry run (``dryrun.json``, written by run_f.sh after the freeze record)
    as ``(result, why)``, read exactly as F reads its rental condition
    (:func:`oal.program.f_audit.dryrun_condition`): ``pass`` only when the file is one JSON
    object that passed, resumed in a fresh process and ran on the frozen Qwen export; a file
    holding anything else (such as an old runner's trailing verdict line) fails. None when
    there is no file."""
    from oal.program import f_audit

    if not (run_dir / f_audit.DRYRUN_FILE).exists():
        return None
    return f_audit.dryrun_condition(run_dir, dict(freeze))


def f_dryrun_note(run_dir: Path, freeze: Mapping) -> tuple[str, ...]:
    """Why the dry run's row of Table F1 can disagree with the released freeze record: the
    record was written before the dry run and still lists it as unverified, and the result
    comes from ``dryrun.json``, which is held back."""
    listed = any(
        "dryrun.json" in str(u) for u in (freeze.get("rental") or {}).get("unverified") or []
    )
    if not listed or f_dryrun(run_dir, freeze) is None:
        return ()
    return (
        (
            "The freeze record was written before the exact-resume dry run, so the released "
            "f/eval/freeze.json still lists that check under rental.unverified; its result here "
            "comes from dryrun.json, which is held back from release."
        ),
    )


def _count_text(v: object) -> str:
    """An integer count with its thousands separator, as everywhere on the page."""
    return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v)


def _gate_need(g: Mapping) -> str:
    if "min" in g:
        return f"at least {_count_text(g['min'])}"
    if "max" in g:
        return f"at most {_count_text(g['max'])}"
    return _count_text(g.get("required", ""))


def _pct(v: object) -> str:
    return f"{100 * v:.1f}%" if isinstance(v, float) else ("–" if v is None else str(v))


def _num4(v: object) -> str:
    return f"{v:.4f}" if isinstance(v, float) else ("–" if v is None else str(v))


F_BASELINE_NAMES = {
    "majority": "training majority action type",
    "run_local": "always run_local",
    "rule": "the stratum rule's own choice",
    "uniform": "uniform over the valid menu (exact expectation)",
}


# The splits F reports separately (amendments-experiment-f, "Add to §7 before the CPU gate").
F_REPORTED_SPLITS = ("dev", "test", "holdout-hardware")
F_SALT_PAIRS = ((0, 1), (2, 3))  # salts 1-2 and 3-4 at their positions in salts [1, 2, 3, 4]


def f_label_quality(sealed: Mapping) -> list[list[str]]:
    """Per reported split, from the sealed corpus statistics: rows, parents, decisive rows, and
    the fully tied (O = M), index-decided and rule-out (r outside O) rates."""
    splits = (sealed.get("statistics") or {}).get("splits") or {}
    out = []
    for name in F_REPORTED_SPLITS:
        s = splits.get(name)
        if not s or not s.get("rows"):
            continue
        rows = int(s["rows"])
        out.append(
            [
                name,
                f"{rows:,}",
                f"{int(s.get('parents') or 0):,}",
                f"{int(s.get('decisive_rows') or 0):,}",
                _pct(s.get("fully_tied_rate")),
                _pct(s.get("index_decided_rate")),
                _pct(int(s.get("rule_out_rows") or 0) / rows),
            ]
        )
    return out


def f_byte_preference(sealed: Mapping) -> list[list[str]]:
    """Per reported split, from the sealed corpus statistics (Experiment F rulings, labels):
    the share of rows where the rule preference adds nominal bytes, and the mean excess over
    the cheapest outcome-optimal choice across all rows."""
    splits = (sealed.get("statistics") or {}).get("splits") or {}
    out = []
    for name in F_REPORTED_SPLITS:
        s = splits.get(name)
        if not s or not s.get("rows") or s.get("rule_adds_bytes_rate") is None:
            continue
        excess = s.get("mean_bytes_excess")
        out.append(
            [
                name,
                f"{int(s['rows']):,}",
                _pct(s.get("rule_adds_bytes_rate")),
                "" if excess is None else f"{float(excess):,.1f}",
            ]
        )
    return out


def f_regime_counts(sealed: Mapping) -> list[list[str]]:
    """Realised counts per reported split and stratum, each regime with its rows (Experiment F
    rulings, sampling: "Report realized counts"), from the sealed corpus statistics."""
    splits = (sealed.get("statistics") or {}).get("splits") or {}
    rows = []
    for name in F_REPORTED_SPLITS:
        s = splits.get(name) or {}
        for stratum, by in sorted((s.get("regimes_by_stratum") or {}).items()):
            rows.append(
                [
                    name,
                    f"{int(s.get('parents') or 0):,}",
                    stratum,
                    ", ".join(f"{r} {int(n):,}" for r, n in sorted(by.items())),
                    f"{sum(int(v) for v in by.values()):,}",
                ]
            )
    return rows


def f_salt_pairs(rows_path: Path) -> list[list[str]]:
    """Among the decisive rows of each reported split whose salts changed the episode
    (stochastic futures), how often the outcome-optimal set O computed from salts 1-2 differs
    from O computed from salts 3-4, by family (stratum). Same labelling function and rule
    choice as the corpus; a pair whose every candidate has a violation has no O."""
    from ..ranker.demonstrations import fork_v1_label

    if not rows_path.exists():
        return []

    def pair(c: Mapping, idx: tuple[int, ...]) -> dict:
        d = dict(c)
        for k in ("share", "receipt", "trouble", "violation"):
            d[k] = [c[k][i] for i in idx]
        return d

    n: dict[tuple[str, str], list[int]] = {}
    with rows_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            fork = r.get("fork") or {}
            audit = fork.get("audit") or {}
            split = audit.get("split")
            if split not in F_REPORTED_SPLITS or not fork.get("decisive"):
                continue
            if not audit.get("salt_changed_episode"):
                continue
            ra = fork.get("rule_action")
            sets = []
            for idx in F_SALT_PAIRS:
                lab = fork_v1_label([pair(c, idx) for c in fork["candidates"]], rule_action=ra)
                sets.append(None if lab is None else tuple(lab["optimal"]))
            k = (split, str(r.get("stratum", "?")))
            t = n.setdefault(k, [0, 0])
            t[0] += 1
            t[1] += sets[0] != sets[1]
    order = {s: i for i, s in enumerate(F_REPORTED_SPLITS)}
    return [
        [split, fam, f"{tot:,}", f"{dif:,}", _pct(dif / tot)]
        for (split, fam), (tot, dif) in sorted(
            n.items(), key=lambda kv: (order[kv[0][0]], kv[0][1])
        )
    ]


def f_scored(run_dir: Path, name: str) -> str | None:
    """The time a scoring of contender ``name`` was logged under the unsealing log, if any."""
    from . import f_seal

    log = run_dir / f_seal.UNSEAL_LOG
    if not log.exists():
        return None
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("command") == "score" and e.get("model") == name:
            return str(e.get("unsealed_utc", "?"))
    return None


# The Experiment F rulings' decision rule for a contender (docs/amendments-experiment-f.md,
# "Add to §7 before the CPU gate"), quoted in short with its interval.
F_CONTENDER_RULE = (
    "Only call a prespecified complete model configuration better than the rule on decisive "
    "offline test choices if its decisive set-accuracy advantage over the best baseline is "
    "positive with lower bound strictly above zero and its all-test mean share regret is no "
    "greater than the rule's. Require zero hard violations and no missing or invalid primary "
    "prediction. Interval: whole test parents resampled with replacement within strata, 50,000 "
    "draws, PCG64 20261214, paired 2.5th and 97.5th percentiles (95%). This offline criterion "
    "neither replaces the five-point service threshold nor demonstrates a freshness mechanism; "
    "a failed comparison cannot establish equivalence."
)


def f_score_record(run_dir: Path, name: str, freeze: Mapping, sealed: Mapping) -> tuple:
    """The bound score of contender ``name`` (``scores/<name>.json``, written by ``f_score
    score``) as ``(doc, "")`` when it verifies: its binding names this freeze record, this model
    lock and the sealed commitment, its own unsealing-log line exists with the same hashes, its
    baseline rows equal the sealed baselines and its seeds are the lock's. ``(None, why)``
    otherwise."""
    from . import f_score, f_seal

    try:
        path = f_score.score_path(run_dir, name)
    except ValueError as e:
        return None, str(e)
    rel = f"{f_score.SCORES_DIR}/{path.name}"
    if not path.exists():
        return None, f"no score file ({rel})"
    doc = _json(path)
    if not doc or doc.get("schema") != f_score.SCORE_SCHEMA or doc.get("model") != name:
        return None, f"{rel} is not a score of {name} (schema {f_score.SCORE_SCHEMA})"
    b = doc.get("binding") or {}
    lock_path = run_dir / f_seal.LOCK_FILE
    commit = (freeze.get("sealed") or {}).get("commitment")
    bad = []
    if b.get("freeze_sha256") != sha256_file(run_dir / "freeze.json"):
        bad.append("another freeze record")
    if not lock_path.exists() or b.get("lock_sha256") != sha256_file(lock_path):
        bad.append("another model lock")
    if b.get("commitment") != commit or doc.get("sealed_commitment") != commit:
        bad.append("another sealed commitment")
    log = run_dir / f_seal.UNSEAL_LOG
    lines = log.read_bytes().splitlines() if log.exists() else []
    entry = next(
        (
            json.loads(x)
            for x in lines
            if hashlib.sha256(x).hexdigest() == b.get("unsealing_entry_sha256")
        ),
        None,
    )
    keys = ("freeze_sha256", "lock_sha256", "config_sha256", "commitment", "answers_sha256")
    if entry is None:
        bad.append("no matching entry in the unsealing log")
    elif (
        entry.get("command") != "score"
        or entry.get("model") != name
        or any(entry.get(k) != b.get(k) for k in keys)
        or entry.get("unsealed_utc") != b.get("unsealed_utc")
    ):
        bad.append("its unsealing-log entry records other hashes")
    base = (sealed.get("baselines") or {}).get("table") or {}
    for split, subs in base.items():
        for sub, preds in subs.items():
            for pred, v in preds.items():
                got = ((doc.get("table") or {}).get(split) or {}).get(sub, {}).get(pred)
                if json.loads(json.dumps(got)) != json.loads(json.dumps(v)):
                    bad.append("its baseline rows differ from the sealed baselines")
                    break
            else:
                continue
            break
        else:
            continue
        break
    lock = _json(lock_path) or {}
    seeds = ((lock.get("contenders") or {}).get(name) or {}).get("seeds")
    if seeds is not None and list(doc.get("declared_seeds") or []) != list(seeds):
        bad.append("its seeds are not the lock's")
    if bad:
        return None, f"{rel} does not match: " + "; ".join(bad)
    return doc, ""


def f_scores(run_dir: Path, freeze: Mapping, disc: FDisclosure) -> dict[str, tuple]:
    """Every locked contender with a logged scoring, after a verified unsealing: name ->
    ``(doc or None, why, logged time)``. Empty in every other disclosure state."""
    if disc.state != F_UNSEALED:
        return {}
    out = {}
    for name, c in sorted(((disc.lock or {}).get("contenders") or {}).items()):
        when = f_scored(run_dir, name)
        if c.get("status") == "locked" and when is not None:
            doc, why = f_score_record(run_dir, name, freeze, disc.sealed or {})
            # A verified score is dated by its own unsealing entry.
            out[name] = (doc, why, (doc or {}).get("binding", {}).get("unsealed_utc") or when)
    return out


def f_contender_detail(doc: Mapping) -> str:
    """A contender's decision in one line: the advantage with its interval and n, the regret
    and violation conditions, and the reasons any condition failed."""
    adv = doc.get("decisive_test_advantage") or {}
    pt, lo, hi = adv.get("point"), adv.get("lower"), adv.get("upper")
    if not all(isinstance(x, (int, float)) for x in (pt, lo, hi)):
        head = "no decisive test rows: no interval"
    else:
        head = (
            f"decisive test set-accuracy advantage over the best baseline "
            f"({adv.get('best_baseline_point', '?')}): {100 * pt:+.1f} points "
            f"[{100 * lo:+.1f}, {100 * hi:+.1f}] (95%), n = {adv.get('decisive_rows', '?'):,} "
            f"decisive rows; all {adv.get('parents', '?'):,} test parents resampled whole "
            f"(those without a decisive row add none), {adv.get('draws', '?'):,} draws"
        )
    test = ((doc.get("table") or {}).get("test") or {}).get("all") or {}
    m, rule = test.get(doc.get("model")) or {}, test.get("rule") or {}
    regret = (
        f"all-test mean share regret {_num4(m.get('share_regret'))} against the rule's "
        f"{_num4(rule.get('share_regret'))}; unsafe choices {_num4(m.get('unsafe'))}"
    )
    why = "; ".join(str(r) for r in doc.get("reasons") or [])
    return f"{head}; {regret}." + (f" Not met: {why}." if why else "")


def f_not_scored(run_dir: Path, lock: Mapping | None) -> list[str]:
    """One line per locked contender with no logged scoring."""
    out = []
    for name, c in sorted(((lock or {}).get("contenders") or {}).items()):
        if c.get("status") == "locked" and f_scored(run_dir, name) is None:
            out.append(
                f"{name} is locked, not scored: no offline scoring of it is logged under this "
                "model lock (sealed/unsealed.jsonl), so no score of it is shown."
            )
    return out


# Section 7's checks in plain words, keyed by the code name the freeze records (F1 shows the
# code name beside them) or by the start of an unverified check's own text.
F_CHECK_WORDS = {
    "accepted_rows": "accepted rows meet the tier's quota",
    "index_decided_share": "few labels decided by menu index alone",
    "largest_action_type_share": "no action type dominates the labels",
    "test_decisive": "enough decisive rows in the test split",
    "test_rows": "enough rows in the test split",
    "test_rule_out": "enough test rows where the rule's choice is not optimal",
    "tier": "the corpus was built at the registered tier",
    "all_ten_leakage_checks_pass": "all ten leakage checks pass",
    "corpus_gates_pass": "every corpus gate passes",
    "double_assembly_identical": "two independent assemblies are byte-identical",
    "production_status_frozen": "the production corpus is frozen",
    "regeneration_1pct_passed": (
        "a nominal 1% parent-cluster regeneration (entry 130) reproduces the rows"
    ),
    "stochastic_probe_passed": "the stochastic probe passes",
    "weighted 20 versus fresh-process": "exact-resume dry run",
    "token fit of every accepted prompt": "token fit",
    "model and tokenizer pins": "model pins, access and licence",
    "launch and termination rehearsal": "launch rehearsal and watchdog",
    "fresh quote within": "a fresh price quote",
}


def f_check_words(name: str) -> str:
    """A section 7 check in plain words: its entry in :data:`F_CHECK_WORDS`, else as written."""
    if name in F_CHECK_WORDS:
        return F_CHECK_WORDS[name]
    for k, v in F_CHECK_WORDS.items():
        if name.startswith(k):
            return v
    return name.replace("_", " ")


class FStudy(_Base):
    """Experiment F from ``run_f.sh`` output: ``freeze.json`` (schema ``oal.f.freeze/3``) as
    :func:`oal.program.f_audit.finalize` writes it. Ruling C: until the model lock the report
    shows pass or fail and the fixed thresholds only, never a gate value, a row count or a
    shortfall, on every profile; an older freeze schema counts as no freeze. Every value is in
    the sealed document, opened only by a logged unsealing (``f_score --unseal``). Once a
    complete model lock bound to this freeze exists and an unsealing is logged under it, the
    report verifies the commitment and publishes the gate values, the contenders' lock and the
    four-baseline table (:func:`f_disclosure`); it never unseals by itself."""

    letter = "f"

    def _freeze(self, run_dir: Path) -> dict | None:
        from . import f_audit

        f = _json(run_dir / "freeze.json")
        return f if f and f.get("schema") == f_audit.FREEZE_SCHEMA else None

    def status(self, run_dir: Path) -> Status:
        if not (run_dir / "rows.jsonl").exists():
            return Status("not_run", {}, "no rows")
        f = self._freeze(run_dir)
        # No row count: the accepted count by split is sealed until the model lock.
        if f is None:
            return Status("incomplete", {}, "rows present but no oal.f.freeze/3 freeze")
        cells = ((f.get("quotas_met") or {}).get("cells")) or {}
        unmet = [f"quota not met: {cell}" for cell, ok in sorted(cells.items()) if not ok]
        q = tuple(unmet[:3])
        if run_dir.name == "dev" or f.get("profile") != "production":
            return Status(
                "development",
                {},
                f"development profile, tier {f.get('tier')}, freeze status {f.get('status')}",
                q,
            )
        if f.get("status") == "frozen":
            return Status("complete", {}, f"production corpus, tier {f.get('tier')}", q)
        return Status("incomplete", {}, f"freeze status {f.get('status')}", q)

    def _checks(self, run_dir: Path, f: Mapping) -> list[tuple[str, str, str, str]]:
        """Every rental check as ``(check, result, required, note)``: the corpus gates, the
        machine-checked conditions and the checks the freeze lists as unverified, with the dry
        run read from ``dryrun.json`` (:func:`f_dryrun`)."""
        rental = f.get("rental") or {}
        out = []
        for name, g in ((rental.get("corpus_gates") or {}).get("checks") or {}).items():
            out.append((name, "pass" if g.get("pass") else "fail", _gate_need(g), "corpus gate"))
        for name, ok in (rental.get("conditions") or {}).items():
            out.append((name, "pass" if ok else "fail", "must hold", "condition"))
        dry = f_dryrun(run_dir, f)
        for u in rental.get("unverified") or []:
            if "dryrun.json" in u and dry is not None:
                out.append((u, dry[0], "must pass", dry[1]))
            else:
                out.append((u, "unverified", "must pass", "not attempted on this CPU host"))
        return out

    def tables(self, run_dir: Path) -> list[Fragment]:
        st = self.status(run_dir).state
        f = self._freeze(run_dir)
        if not f:
            return []
        rental = f.get("rental") or {}
        disc = f_disclosure(run_dir, f)
        values = {}
        if disc.state == F_UNSEALED:
            values = ((disc.sealed or {}).get("rental_gates") or {}).get("checks") or {}
        rows = []
        for name, result, need, note in self._checks(run_dir, f):
            # Plain words first; the code name the freeze records in the last column.
            kind = {"corpus gate": "corpus gate", "condition": "pipeline condition"}.get(
                note, "rental preparation"
            )
            words = f_check_words(name)
            row = [
                words,
                kind,
                "not attempted on this CPU host (unverified)" if result == "unverified" else result,
                need,
            ]
            if values:
                v = values.get(name, {}).get("value")
                row.append("" if v is None else (f"{v:.4f}" if isinstance(v, float) else v))
            how = note if kind == "rental preparation" and result != "unverified" else ""
            rows.append(row + [how, name if words != name else ""])
        head = (
            ["check", "kind", "result", "required"]
            + (["value (unsealed)"] if values else [])
            + ["how it was read", "recorded as"]
        )
        # In full: a released surface carries the commitment whole, never a prefix of it.
        commit = str((f.get("sealed") or {}).get("commitment") or "none")
        sealing = {
            F_SEALED: f"Gate values, counts and the four-baseline table are sealed (commitment "
            f"{commit}): no model lock has been written.",
            F_REFUSED: f"Gate values, counts and the four-baseline table stay sealed: {disc.detail}.",
            F_LOCKED: "A complete model lock bound to this freeze is recorded, but no unsealing "
            "is logged under it: gate values, counts and the four-baseline table stay sealed.",
            F_UNSEALED: f"Values unsealed after the model lock (logged {disc.unsealed_utc}); the "
            f"sealed contents verify against the released commitment {commit}.",
        }[disc.state]
        cap = (
            f"Rental checks of section 7 (ruling C). Rental decision recorded in the freeze: "
            f"{rental.get('decision', 'no-go')}. {sealing}"
        )
        out = [
            Fragment(
                "table",
                _table(head, rows, numeric={4} if values else ()),
                cap,
                "measured",
                st,
                notes=f_dryrun_note(run_dir, f),
            )
        ]
        lock = disc.lock if disc.state in (F_LOCKED, F_UNSEALED) else None
        scored = f_scores(run_dir, f, disc)
        if lock:
            crow = []
            for name, c in sorted((lock.get("contenders") or {}).items()):
                if c.get("status") == "locked":
                    seeds = ", ".join(str(s) for s in c.get("seeds") or [])
                    n_ck = len(c.get("checkpoints") or {})
                    when = f_scored(run_dir, name) if disc.state == F_UNSEALED else None
                    doc, why, when = scored.get(name, (None, "", when))
                    crow.append(
                        [
                            name,
                            "locked",
                            f"prediction seeds {seeds}; {n_ck} checkpoints hashed",
                            "not scored"
                            if when is None
                            else (
                                f"scored (logged {when}): beside the baselines below"
                                if doc
                                else f"scoring logged {when}, but no score is shown: {why}"
                            ),
                        ]
                    )
                else:
                    crow.append(
                        [name, str(c.get("status")), str(c.get("reason", "")), "never scored"]
                    )
            out.append(
                Fragment(
                    "table",
                    _table(("contender", "model lock", "seeds or reason", "offline score"), crow),
                    f"Model lock ({lock.get('created', '?')}): every planned contender locked "
                    "or irrevocably withdrawn before any sealed value is shown. A withdrawn "
                    "contender is never scored.",
                    "measured",
                    st,
                )
            )
        if disc.state == F_UNSEALED:
            docs = {k: v[0] for k, v in scored.items() if v[0]}
            out.extend(self._baselines(disc.sealed or {}, st, docs))
            out.extend(self._seed_tables(docs, st))
            out.extend(self._label_quality(run_dir, disc.sealed or {}, st))
        return out

    @staticmethod
    def _seed_tables(docs: Mapping[str, Mapping], st: str) -> list[Fragment]:
        """Each scored contender's per-seed results on the decisive test rows (section 1.4's
        seed summaries)."""
        out = []
        for name, doc in sorted(docs.items()):
            rows = [
                [
                    seed,
                    v.get("rows"),
                    v.get("parents"),
                    _pct(v.get("strict")),
                    _pct(v.get("set")),
                    _num4(v.get("share_regret")),
                    _num4(v.get("receipt_regret")),
                    _pct(v.get("rule_agree")),
                    _num4(v.get("unsafe")),
                    _num4(v.get("missing")),
                    _num4(v.get("invalid")),
                ]
                for seed, v in (doc.get("seed_summaries_decisive_test") or {}).items()
            ]
            if not rows:
                continue
            out.append(
                Fragment(
                    "table",
                    _table(
                        (
                            "training seed",
                            "rows",
                            "parents",
                            "strict accuracy",
                            "set accuracy",
                            "share regret",
                            "receipt regret",
                            "rule agreement",
                            "unsafe choices",
                            "missing",
                            "invalid",
                        ),
                        rows,
                        numeric=set(range(1, 11)),
                    ),
                    f"Contender {name}, per training seed, on the decisive test rows (offline "
                    "choice quality; the contender's row in the baseline table averages the "
                    "seeds within each decision first).",
                    "simulated",
                    st,
                )
            )
        return out

    @staticmethod
    def _label_quality(run_dir: Path, sealed: Mapping, st: str) -> list[Fragment]:
        out = []
        q = f_label_quality(sealed)
        if q:
            out.append(
                Fragment(
                    "table",
                    _table(
                        (
                            "split",
                            "rows",
                            "parents",
                            "decisive rows",
                            "fully tied (O = M)",
                            "index-decided",
                            "rule-out (r outside O)",
                        ),
                        q,
                        numeric={1, 2, 3, 4, 5, 6},
                    ),
                    "Label quality per split, from the sealed corpus statistics. Fully tied: "
                    "every valid choice is outcome-optimal, so the label is set by the tie-breaks "
                    "alone; index-decided: the last tie-break, the lowest menu index, chose the "
                    "label; rule-out: the stratum rule's own choice is not outcome-optimal.",
                    "simulated",
                    st,
                )
            )
        salt = f_salt_pairs(run_dir / "rows.jsonl")
        if salt:
            out.append(
                Fragment(
                    "table",
                    _table(
                        ("split", "family", "rows", "O differs", "share"),
                        salt,
                        numeric={2, 3, 4},
                    ),
                    "Label stability: among decisive rows whose salts changed the episode "
                    "(stochastic futures), how often the outcome-optimal set O computed from "
                    "salts 1 and 2 alone differs from O computed from salts 3 and 4 alone, by "
                    "family. The label itself uses all four salts; this shows how sensitive a "
                    "label is to the sampled futures, not how often it is wrong.",
                    "simulated",
                    st,
                )
            )
        if pref := f_byte_preference(sealed):
            out.append(
                Fragment(
                    "table",
                    _table(
                        (
                            "split",
                            "rows",
                            "rule preference adds nominal bytes",
                            "mean excess over the cheapest optimal choice (bytes)",
                        ),
                        pref,
                        numeric={1, 2, 3},
                    ),
                    "Byte preference per split, from the sealed corpus statistics: the share of "
                    "rows where the rule preference picks a label with more nominal bytes than "
                    "the cheapest outcome-optimal choice, and the mean excess over all rows "
                    "(Experiment F rulings, labels).",
                    "simulated",
                    st,
                )
            )
        if counts := f_regime_counts(sealed):
            out.append(
                Fragment(
                    "table",
                    _table(
                        ("split", "parents", "stratum", "regime and rows, as drawn", "rows"),
                        counts,
                        numeric={1, 4},
                    ),
                    "Realised regime counts: rows per split and stratum, and how many fell in "
                    "each regime as drawn, from the sealed corpus statistics (Experiment F "
                    "rulings, sampling: realised counts are reported, not the planned weights).",
                    "simulated",
                    st,
                )
            )
        return out

    def sealed_reason(self, run_dir: Path) -> str:
        """Why the protected outputs (baselines, corpus statistics, gate values) are not shown:
        "" once an unsealing is logged under a complete model lock (ruling C)."""
        f = self._freeze(run_dir)
        if not f:
            return ""
        disc = f_disclosure(run_dir, f)
        if disc.state == F_UNSEALED:
            return ""
        if disc.state == F_LOCKED:
            return "sealed: the model lock is recorded but no unsealing is logged (ruling C)"
        return "sealed until the model lock (ruling C)"

    def outstanding(self, run_dir: Path) -> list[Outstanding]:
        """F's registered work that was not run: each Qwen contender not locked (pending
        without a rental, or withdrawn by the model lock with its reason) and each rental check
        not attempted on this host."""
        from . import f_seal

        f = self._freeze(run_dir)
        if not f:
            return []
        disc = f_disclosure(run_dir, f)
        lock = disc.lock if disc.state in (F_LOCKED, F_UNSEALED) else None
        try:
            planned = list(f_seal.frozen_contenders(dict(f)))
        except f_seal.SealError:
            planned = []
        out = []
        for name in planned:
            if name == f_seal.C_CONTENDER:
                continue
            c = ((lock or {}).get("contenders") or {}).get(name) or {}
            what = f"{_contender_names([name])} contender (Experiment F)"
            if c.get("status") == "withdrawn":
                out.append(Outstanding(what, f"withdrawn: {c.get('reason') or 'no reason'}"))
            elif c.get("status") != "locked":
                out.append(Outstanding(what, "pending: no GPU rental has been authorized"))
        for name, result, _, _ in self._checks(run_dir, f):
            if result == "unverified":
                out.append(
                    Outstanding(
                        f"Rental check: {f_check_words(name)} (Experiment F)",
                        "not attempted on this CPU host, so unverified and a no-go under G6",
                    )
                )
        return out

    def not_scored(self, run_dir: Path) -> list[str | Block]:
        f = self._freeze(run_dir)
        if not f:
            return []
        disc = f_disclosure(run_dir, f)
        pending = f_pending_statement(run_dir, f)
        unshown = [
            f"{name}: scoring logged {when}, but its score is not shown: {why}."
            for name, (doc, why, when) in f_scores(run_dir, f, disc).items()
            if doc is None
        ]
        status = (
            [Block("Status of the sealed values", f"<p>{escape(pending)}</p>")] if pending else []
        )
        return (
            status
            + f_not_scored(run_dir, disc.lock if disc.state in (F_LOCKED, F_UNSEALED) else None)
            + unshown
        )

    @staticmethod
    def _baselines(
        sealed: Mapping, st: str, docs: Mapping[str, Mapping] | None = None
    ) -> list[Fragment]:
        base = sealed.get("baselines") or {}
        table = base.get("table") or {}
        rows = []
        for split, subs in table.items():
            for sub, preds in subs.items():
                shown = [(F_BASELINE_NAMES.get(n, n), v) for n, v in preds.items()]
                for cname, doc in sorted((docs or {}).items()):
                    got = ((doc.get("table") or {}).get(split) or {}).get(sub, {}).get(cname)
                    # No row where the contender gave no answer at all (C answers the test
                    # and hardware examples only).
                    if got and float(got.get("missing") or 0) < float(got.get("rows") or 0):
                        shown.append((f"{cname} (contender, seeds averaged)", got))
                for label, s in shown:
                    if not s.get("rows"):
                        continue
                    rows.append(
                        [
                            f"{split}, {sub.replace('_', '-')} rows",
                            label,
                            s.get("rows"),
                            s.get("parents"),
                            _pct(s.get("strict")),
                            _pct(s.get("set")),
                            _num4(s.get("share_regret")),
                            _num4(s.get("receipt_regret")),
                            _pct(s.get("rule_agree")),
                            _num4(s.get("unsafe")),
                        ]
                    )
        if not rows:
            return []
        return [
            Fragment(
                "table",
                _table(
                    (
                        "split and rows",
                        "predictor",
                        "rows",
                        "parents",
                        "strict accuracy",
                        "set accuracy",
                        "share regret",
                        "receipt regret",
                        "rule agreement",
                        "unsafe choices",
                    ),
                    rows,
                    numeric=set(range(2, 10)),
                ),
                "The four baselines, sealed before training and published after the model lock "
                f"(training-majority type: {base.get('majority_type', '?')})"
                + (
                    ", with each scored contender's row beside them on the splits it answered"
                    if docs
                    else ""
                )
                + ". Accuracies are "
                "shares of rows; regrets are the best surviving candidate's four-fork mean "
                "minus the chosen action's (split-share units, 0 to 1). Decisive rows: the "
                "outcome-optimal set is a proper subset of the menu; rule-out rows: the rule's "
                "choice is not optimal.",
                "simulated",
                st,
            )
        ]

    def figures(self, run_dir: Path) -> list[Fragment]:
        return []

    def claims(self, run_dir: Path) -> list[Claim]:
        st = self.status(run_dir)
        if st.state != "complete":
            return not_available("f", st)
        f = self._freeze(run_dir) or {}
        rental = f.get("rental") or {}
        checks = self._checks(run_dir, f)
        failed = [c[0] for c in checks if c[1] == "fail"]
        unverified = [c[0] for c in checks if c[1] == "unverified"]
        why = [f"{len(checks)} checks: {len(checks) - len(failed) - len(unverified)} pass"]
        if failed:
            why.append(f"{len(failed)} failed")
        if unverified:
            why.append(f"{len(unverified)} unverified (each means no-go under G6)")
        scope = str(rental.get("scope", ""))
        d, r = DECISIONS["f"][0]
        out = [
            Claim(
                d,
                r,
                str(rental.get("decision", "no-go")),
                "measured",
                st.state,
                ", ".join(why) + "." + (f" Scope of any pass: {scope}." if scope else ""),
            )
        ]
        # Each scored contender's offline comparison, under its own rule (Experiment F
        # rulings), only from a verified score after a verified unsealing.
        for name, (doc, _, _) in f_scores(run_dir, f, f_disclosure(run_dir, f)).items():
            if not doc:
                continue
            better = doc.get("better_than_rule_on_decisive_offline_test_choices") is True
            out.append(
                Claim(
                    f"Contender {name} against the rule on decisive offline test choices "
                    "(Experiment F rulings)",
                    F_CONTENDER_RULE,
                    ("better" if better else "not better")
                    + " than the rule on decisive offline test choices",
                    "simulated",
                    st.state,
                    f_contender_detail(doc),
                )
            )
        return out

    def _check_counts(self, run_dir: Path) -> dict | None:
        f = self._freeze(run_dir)
        if not f:
            return None
        checks = self._checks(run_dir, f)
        corpus = [c for c in checks if c[3] in ("corpus gate", "condition")]
        rental = [c for c in checks if c[3] not in ("corpus gate", "condition")]
        return {
            "decision": str((f.get("rental") or {}).get("decision", "no-go")),
            "corpus": corpus,
            "corpus_failed": [c[0] for c in corpus if c[1] != "pass"],
            "rental": rental,
            "rental_passed": [c[0] for c in rental if c[1] == "pass"],
            "rental_failed": [c[0] for c in rental if c[1] == "fail"],
            "rental_unverified": [c[0] for c in rental if c[1] == "unverified"],
        }

    def short_verdict(self, run_dir: Path) -> str:
        k = self._check_counts(run_dir)
        if not k:
            return ""
        if k["decision"] != "no-go":
            return k["decision"][:1].upper() + k["decision"][1:]
        if k["corpus_failed"] or k["rental_failed"]:
            n = len(k["corpus_failed"]) + len(k["rental_failed"])
            return f"No-go: {n} check{'s' if n > 1 else ''} failed"
        n = len(k["rental_unverified"])
        return f"No-go: corpus passed, {n} rental check{'s' if n != 1 else ''} not attempted"

    def headline(self, run_dir: Path) -> str:
        """Which checks passed and which were not attempted, by name (pass or fail only: no
        sealed value)."""
        k = self._check_counts(run_dir)
        if not k:
            return ""
        nc = len(k["corpus"])
        bad = k["corpus_failed"]
        out = (
            f"Corpus and pipeline: all {nc} checks pass."
            if not bad
            else f"Corpus and pipeline: {nc - len(bad)} of {nc} checks pass; failed: "
            + "; ".join(f_check_words(b) for b in bad)
            + "."
        )
        # A check's words can hold commas, so checks are separated by semicolons.
        nr = len(k["rental"])
        out += f" Rental preparation: {len(k['rental_passed'])} of {nr} checks pass"
        if k["rental_passed"]:
            out += " (" + "; ".join(f_check_words(x) for x in k["rental_passed"]) + ")"
        if k["rental_failed"]:
            out += ". Failed: " + "; ".join(f_check_words(x) for x in k["rental_failed"])
        if k["rental_unverified"]:
            out += (
                f". Not attempted on this CPU host ({len(k['rental_unverified'])}): "
                + "; ".join(f_check_words(x) for x in k["rental_unverified"])
            )
        if k["decision"] == "no-go" and (k["rental_unverified"] or k["rental_failed"] or bad):
            out += (
                ". Each check not passed is a no-go under G6. Gate G6 checks the software "
                "only, so its pass is not rental readiness"
            )
        return out + "." + self._contender_headline(run_dir)

    def _contender_headline(self, run_dir: Path) -> str:
        """Each verified contender score after the logged unsealing, as the section's own
        decision reads it: the opening states every registered result the page shows."""
        f = self._freeze(run_dir)
        if not f:
            return ""
        out = ""
        for name, (doc, _, _) in f_scores(run_dir, f, f_disclosure(run_dir, f)).items():
            if not doc:
                continue
            better = doc.get("better_than_rule_on_decisive_offline_test_choices") is True
            adv = doc.get("decisive_test_advantage") or {}
            pt, lo, hi = adv.get("point"), adv.get("lower"), adv.get("upper")
            est = (
                f": {100 * pt:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}] (95%), n = "
                f"{adv.get('decisive_rows', '?'):,} decisive test rows"
                if all(isinstance(x, (int, float)) for x in (pt, lo, hi))
                else ""
            )
            out += (
                f" Contender {name} (simulated): {'better' if better else 'not better'} than "
                f"the rule on decisive offline test choices{est}."
            )
        return out

    def cost(self, run_dir: Path) -> dict | None:
        """F's measured development cost in the plan's unit, a planned corpus decision
        (``plan.SPECS['f']``: the tier's quota total): the build's and the audit's wall time
        times the worker processes that ran each (``run.json`` ``jobs`` for the build, the
        freeze's ``cost_measured.audit_jobs`` for the audit when recorded), over the tier's
        planned decisions (the released ``tier_quotas``), plus the exact-resume dry run
        (``wall.json`` ``dryrun_s``) as a fixed serial part that no tier or thread count
        shrinks. Released only when every quota was met, so the accepted count is the planned
        one and no sealed count is derived; otherwise, or when a part is unmeasured, None (an
        unmeasured cost is never guessed)."""
        f = self._freeze(run_dir) or {}
        c = f.get("cost_measured") or {}
        run = _json(run_dir / "run.json") or {}
        wall = _json(run_dir / "wall.json") or {}
        quotas = f.get("tier_quotas") or run.get("tier_quotas") or {}
        planned = sum(int(v) for v in quotas.values()) if quotas else 0
        met = (f.get("quotas_met") or {}).get("all") is True
        jobs = run.get("jobs")
        if not (c.get("corpus_wall_s") and planned and met and jobs):
            return None
        if c.get("audit_wall_s") is None or wall.get("dryrun_s") is None:
            return None
        # The audit's own workers when recorded: a resumed generation keeps the generation's
        # wall time and workers (run.json) while its audit ran in this launch, possibly with
        # other workers.
        audit_jobs = c.get("audit_jobs") or jobs
        busy = float(c["corpus_wall_s"]) * int(jobs) + float(c["audit_wall_s"]) * int(audit_jobs)
        return {
            "seconds_per_unit": busy / planned,
            # Worker-seconds: each part's wall time times the worker processes that ran it.
            "clock": "worker",
            "unit": "planned corpus decision",
            "threads": int(jobs),
            "fixed_serial_s": float(wall["dryrun_s"]),
            "tier": f.get("tier"),
            "label": "measured",
            "covers": "the corpus build and the audit, each as wall time times its worker "
            f"processes ({int(jobs)} for the build, {int(audit_jobs)} for the audit), over the "
            f"{planned:,} decisions tier {f.get('tier')} plans; the exact-resume dry run is the "
            "fixed serial part; the run_all step for F below also covers both assemblies and the "
            "exports",
        }


class AbsentStudy(_Base):
    """An experiment whose module or runner does not exist (or does not implement the
    study interface): reported as not run, with the reason."""

    def __init__(self, letter: str, reason: str, protocol_text: str | None = None):
        super().__init__(protocol_text)
        self.letter = letter
        self.reason = reason

    def status(self, run_dir: Path) -> Status:
        return Status("not_run", {}, self.reason)

    def tables(self, run_dir: Path) -> list[Fragment]:
        return []

    def figures(self, run_dir: Path) -> list[Fragment]:
        return []

    def claims(self, run_dir: Path) -> list[Claim]:
        return not_available(self.letter, self.status(run_dir))


def study_for(letter: str, protocol_text: str | None = None) -> Study:
    """The study interface for one experiment: the shim over A, B or E, the module itself
    when it implements :class:`Study`, else :class:`AbsentStudy`."""
    if letter == "a":
        return AStudy(protocol_text)
    if letter == "b":
        return BStudy(protocol_text)
    if letter == "e":
        return EStudy(protocol_text)
    if letter == "c":
        return CStudy(protocol_text)
    if letter == "d":
        return DStudy(protocol_text)
    if letter == "f":
        return FStudy(protocol_text)
    name = MODULES[letter]
    try:
        mod = importlib.import_module(f"oal.program.{name}")
    except ImportError:
        runner = REPO / "experiments" / "program" / RUNNERS[letter]
        why = "runner absent" if not runner.exists() else "analysis module absent"
        return AbsentStudy(letter, f"{why} (oal.program.{name}, {RUNNERS[letter]})", protocol_text)
    if not isinstance(mod, Study):
        return AbsentStudy(
            letter, f"oal.program.{name} does not implement the study interface", protocol_text
        )
    return mod


# ----------------------------------------------------------------------------- context


def _protocol_text() -> str:
    return PROTOCOL.read_text(encoding="utf-8")


def git_state(repo: Path = REPO) -> tuple[str, bool | None]:
    try:
        rev = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        return "unknown", None
    return rev or "unknown", (bool(dirty) if rev else None)


def _binding(letter: str, run_dir: Path) -> dict | None:
    """The run directory's binding to the program freeze (``program_freeze``)."""
    from .freeze import binding

    if letter == "d":
        return binding(run_dir / ("pilot" if run_dir.name == "eval" else "calibrate"))
    return binding(run_dir)


def run_revision(letter: str, run_dir: Path) -> str | None:
    """The commit a run directory records, when it records one: its freeze binding, else the
    runner's own older record."""
    b = _binding(letter, run_dir)
    if b and b.get("git_revision"):
        return str(b["git_revision"])
    if letter == "a":
        return (_json(run_dir / "freeze.json") or {}).get("git_revision")
    if letter == "b":
        c = run_dir / "COMMIT"
        return c.read_text().split()[-1] if c.exists() and c.read_text().split() else None
    if letter == "e":
        return (_json(run_dir / "run.json") or {}).get("revision")
    return (_json(run_dir / "freeze.json") or {}).get("git_revision")


@dataclass
class Section:
    letter: str
    title: str
    question: str
    status: Status
    split: str
    dev_status: Status | None
    claims: list[Claim]
    tables: list[Fragment]
    figures: list[Fragment]
    limits: str
    notes: list[str] = field(default_factory=list)
    # Why the held-out run is not the registered evaluation (practice seeds); "" when it is.
    unregistered: str = ""
    # The headline number of a complete study (estimate, interval, n), "" otherwise.
    headline: str = ""
    # The protocol section number of the experiment.
    number: int = 0
    # Sentences the section opens with, before its status line (E: the eligibility mask).
    opening: list[str] = field(default_factory=list)
    # The opening's verdict written by the study (at most VERDICT_MAX characters), "" to use
    # the primary decision's outcome.
    verdict: str = ""
    # The run directory the section was read from ("" when none), for registered outputs that
    # are files rather than tables or figures.
    run_dir: str = ""
    # Why the study's protected outputs are not shown (F before its logged unsealing), "" when
    # nothing is sealed.
    sealed: str = ""
    # What became of the held-out run, in a few words, when an evaluation freeze exists and the
    # held-out run left no row (:func:`held_out_outcome`); the development run is then shown
    # only as labelled diagnostics. "" otherwise.
    held_out: str = ""


def _gate_ok(
    gates: Mapping | None, names: Sequence[str], freeze: Mapping | None = None
) -> tuple[bool, str]:
    if not gates:
        return False, "no gate record (gates.json)"
    if freeze and gates.get("git_revision") != freeze.get("git_revision"):
        return False, "the gate record is not for the frozen commit"
    if freeze and (
        gates.get("complete") is not True
        or gates.get("freeze_fingerprint") != freeze.get("fingerprint")
        or (
            # A freeze without a native module is no production freeze (freeze_problem).
            freeze.get("native_module_sha256")
            and gates.get("native_module_sha256") != freeze.get("native_module_sha256")
        )
    ):
        return False, (
            "the gate record is not a complete record of the frozen build (freeze fingerprint "
            "and native module)"
        )
    res = gates.get("gates") or {}
    bad = [g for g in names if (res.get(g) or {}).get("status") != "passed"]
    if bad:
        return False, "entry gate " + ", ".join(bad) + " not passed on the frozen build"
    return True, ""


def freeze_problem(freeze: Mapping) -> str | None:
    """Why the program freeze cannot carry a confirmatory verdict: not an evaluation freeze, not
    frozen (a dirty tree under ``OAL_ALLOW_DIRTY=1``, at the freeze or at any resume), not a
    production freeze (no hash of the native module or of the ``oal``, ``oal-mission`` and
    ``oal-judgment`` binaries the runners used, as ``freeze.sh`` and every runner record them) or no
    fingerprint. None when it can."""
    if freeze.get("mode") != "eval":
        return f"the freeze is not an evaluation freeze (mode {freeze.get('mode')})"
    bins = freeze.get("binaries_sha256") or {}
    if not freeze.get("native_module_sha256") or not all(bins.get(b) for b in PRODUCTION_BINARIES):
        return (
            "the freeze is not a production freeze (no hash of the native module or of the "
            + " and ".join(PRODUCTION_BINARIES)
            + " binaries)"
        )
    if freeze.get("frozen") is not True or freeze.get("work_tree_clean") is not True:
        dirty = freeze.get("dirty_paths") or [
            p for r in freeze.get("resumes") or [] for p in r.get("dirty_paths") or []
        ]
        return (
            "the freeze is not frozen (work tree not clean"
            + (f": {str(dirty[0]).strip()}" if dirty else "")
            + ")"
        )
    if not freeze.get("fingerprint"):
        return "the freeze records no fingerprint"
    return None


# Hashed by freeze.sh and program_freeze: every binary of the build identity
# (oal.program.freeze.BINARIES), so C's oal-judgment is held as A's oal is.
PRODUCTION_BINARIES = ("oal", "oal-mission", "oal-judgment")

# The registered held-out namespace of each experiment's parents (experiments/program/seeds.toml,
# protocol section 1.3), and where each runner records them: file under the run directory, key.
HELD_OUT_NAMESPACE = {
    "a": "split_eval",
    "b": "incident_eval",
    "c": "judgment_eval",
    "d": "rl_eval_pilot",
    "e": "mission_eval",
}
PARENT_FIELD = {
    "a": ("rows.jsonl", "seed"),
    "b": ("rows.jsonl", "seed"),
    "c": ("eval_rows.jsonl", "parent"),
    "d": ("pilot/rstar.jsonl", "seed"),
    "e": ("rows.jsonl", "seed"),
}
NOT_REGISTERED = "not registered"
RETRIES_SPENT = "retries spent"


def run_parents(letter: str, run_dir: Path) -> set[int]:
    """The distinct parent seeds a held-out run directory records (top-level key of each row);
    empty when the experiment has no parent file there. A large file is scanned line by line,
    parsing a line only when its key is not the first match at the top level."""
    name, key = PARENT_FIELD.get(letter, ("", ""))
    path = run_dir / name
    if not name or not path.exists():
        return set()
    pat = re.compile(rb'"' + key.encode() + rb'"\s*:\s*"?(\d+)')
    out: set[int] = set()
    with path.open("rb") as fh:
        for line in fh:
            m = pat.search(line)
            if m is None:
                continue
            nested = line.find(b"{", 1)
            if nested != -1 and nested < m.start():
                try:
                    v = json.loads(line).get(key)
                except json.JSONDecodeError:
                    continue
                if v is not None:
                    out.add(int(v))
                continue
            out.add(int(m.group(1)))
    return out


def _span(xs: Iterable[int]) -> str:
    xs = sorted(xs)
    return f"{xs[0]}" if len(xs) == 1 else f"{xs[0]}–{xs[-1]}"


def seed_problem(letter: str, run_dir: Path) -> str | None:
    """Why a held-out run directory is not the registered evaluation: parents outside the
    experiment's registered held-out namespace (section 1.3), or D's trainer seeds other than the
    registered ones (section 5). None when every recorded seed is registered. The range found is
    named, so a rehearsal on practice seeds can never pass for the registered result."""
    from . import seeds as seedreg

    reg = seedreg.load()
    problems = []
    ns_name = HELD_OUT_NAMESPACE.get(letter)
    if ns_name:
        ns = next((e for e in reg.get("namespace", []) if e["name"] == ns_name), None)
        found = run_parents(letter, run_dir)
        if ns and found:
            lo, hi = int(ns["start"]), int(ns["stop"])
            outside = {p for p in found if not lo <= p < hi}
            if outside:
                problems.append(
                    f"{len(outside):,} of its {len(found):,} parents ({_span(outside)}) lie "
                    f"outside the registered held-out namespace {ns_name} ({lo}–{hi - 1})"
                )
    if letter == "d":
        plan = _json(run_dir / "pilot" / "plan.json") or {}
        got = [int(s) for s in plan.get("trainer_seeds") or []]
        stream = next((e for e in reg.get("stream", []) if e["name"] == "rl_interactions"), {})
        want = [int(s) for s in stream.get("trainer_seeds") or []]
        if got and want and sorted(got) != sorted(want):
            problems.append(
                f"its trainer seeds {', '.join(map(str, got))} are not the registered "
                f"{', '.join(map(str, want))}"
            )
    return "; ".join(problems) or None


def registry_problem(freeze: Mapping | None) -> str | None:
    """Why a run of this freeze is not on the reviewed seed registry: the registry hash the
    freeze recorded, or the checkout's experiments/program/seeds.toml, is not the reviewed pin
    (``seeds.record_pin_problem``, which compares each with ``seeds.REVIEWED_SHA256``). The run is
    never compared with the checkout: an edited registry that both hold would agree with itself.
    A freeze that records no registry hash is a problem. None when both are the reviewed
    registry, or when there is no freeze record (no run is then called registered)."""
    from . import seeds as seedreg

    if freeze is None:
        return None
    return seedreg.record_pin_problem(freeze, seedreg.REGISTRY)


def c_blocked_check(run_dir: Path) -> str:
    """The registered check that blocked C's run in ``run_dir`` before any held-out row, by
    name: the threshold choice of ruling A (``blocked.json``, with C's own message for each
    treatment) or the learner pass of check 8 (``check8_learner.json``, its status only). ""
    when neither record says so."""
    doc = _json(run_dir / "blocked.json") or {}
    blocked = doc.get("blocked")
    if isinstance(blocked, Mapping) and blocked:
        return "; ".join(
            f"C's threshold choice (ruling A), ranker_{t}: {m}" for t, m in blocked.items()
        )
    if isinstance(blocked, list) and blocked:
        return "; ".join(str(m) for m in blocked)
    check = _json(run_dir / "check8_learner.json") or {}
    if check.get("status") not in (None, "pass"):
        return "the learner pass of check 8 failed (check8_learner.json): no lock, no evaluation"
    return ""


def held_out_outcome(
    letter: str, rows: Sequence[Mapping], freeze: Mapping, run_dir: Path
) -> tuple[str, str]:
    """What became of experiment ``letter``'s held-out run under the evaluation freeze
    ``freeze`` when it left no row, from the last line of its step under this freeze
    (``rows``, the held-out step records): ``(short, reason)``, the short form for the findings
    table. A refusal (exit 2), a registered check that blocked it (exit 3, named from C's
    records in ``run_dir`` or the line), a line of run_all.sh that started nothing (not run or
    skipped, with its reason; C's admission on F's corpus named), an operator's stop, a crash,
    another failure, or no line at all (not started under this freeze)."""
    mine = [
        r for r in this_freeze_lines(rows, freeze) if str(r.get("name", "")).split("@")[0] == letter
    ]
    if not mine:
        return (
            "held-out run not started",
            "the held-out run has not started under this freeze",
        )
    last = mine[-1]
    status, cls, code = str(last.get("status") or ""), last.get("classification"), last.get("exit")
    why = str(last.get("reason") or "")
    if re.fullmatch(r"tier .*", why):
        why = ""  # the launcher's default: the tier it ran, not a reason
    none = "before writing any row"
    if status in NOT_STARTED:
        admission = [r for r in this_freeze_lines(rows, freeze) if r.get("name") == ADMISSION_STEP]
        did = (
            "skipped the held-out run" if status == "skipped" else "did not start the held-out run"
        )
        if letter == "c" and admission and admission[-1].get("status") == "not admitted":
            return (
                "not admitted on F's corpus",
                f"run_all {did}: F's corpus does not admit C ({why or 'no reason recorded'}; "
                + "see C's admission under Entry gates)",
            )
        return f"{status} by run_all", f"run_all {did}: {why or 'no reason recorded'}"
    if cls == "refused":
        return (
            "held-out launch refused (exit 2)",
            f"held-out launch refused (exit 2) {none}: "
            + (why or "its launch record gives no reason; the runner wrote it to standard error"),
        )
    if cls == "blocked":
        check = (c_blocked_check(run_dir) if letter == "c" else "") or why
        return (
            "blocked by a registered check (exit 3)",
            f"held-out launch blocked by a registered check (exit 3) {none}: "
            + (
                check
                or "its launch record does not name the check; the runner wrote it to "
                "standard error"
            ),
        )
    if (sigs := operator_stop(last)) is not None:
        return (
            "held-out launch interrupted",
            "held-out launch stopped by the operator"
            + (f" ({', '.join(sigs)})" if sigs else "")
            + f" {none}",
        )
    if status == "crashed":
        return "held-out launch crashed", f"held-out launch crashed {none}"
    return (
        f"held-out launch {status or 'ended'}",
        f"held-out launch {status or 'ended'} (exit {code}"
        + (f", {cls}" if cls and cls != status else "")
        + f") {none}",
    )


def collect(
    runs: Path, protocol_text: str, studies: Mapping[str, Study] | None = None
) -> tuple[list[Section], dict]:
    """Ask every experiment for its interface and apply the not-available table."""
    freeze = _json(runs / "freeze.json")
    gates = _json(runs / "gates.json")
    secs = protocol_sections(protocol_text)
    reg_bad = registry_problem(freeze)
    eval_lines = launch_records(runs, "eval") if freeze else []
    # Without an evaluation freeze the development run's lines under its own freeze decide
    # whether a study's retries are spent, and which launches ran nothing.
    freeze_dev = _json(runs / "freeze-dev.json")
    dev_lines = [] if freeze else launch_records(runs, "dev")
    out = []

    def one(letter: str, study: Study) -> Section:
        """The section of experiment ``letter`` (a part that cannot be drawn says so)."""
        problems: list[str] = []
        eval_dir, dev_dir = runs / letter / "eval", runs / letter / "dev"
        for d in (eval_dir, dev_dir):
            check_run_dir(d)
        ev = study.status(eval_dir)
        dv = study.status(dev_dir)
        notes: list[str] = []
        unregistered = None
        held_out = ""
        if ev.state != "not_run":
            split, st, run_dir = "eval", ev, eval_dir
            ok, why = _gate_ok(gates, GATES[letter], freeze)
            rev = run_revision(letter, eval_dir)
            if not ok:
                st = Status("not_run", ev.counts, f"{why}; held-out rows present", ev.qualifiers)
            elif freeze is None:
                st = Status(
                    "incomplete", ev.counts, "no freeze manifest", (*ev.qualifiers, "unverified")
                )
            elif not_frozen := freeze_problem(freeze):
                st = Status("incomplete", ev.counts, not_frozen, (*ev.qualifiers, "unverified"))
            elif not rev:
                st = Status(
                    "incomplete",
                    ev.counts,
                    "the run records no commit",
                    (*ev.qualifiers, "unverified"),
                )
            elif rev != freeze.get("git_revision"):
                st = Status(
                    "incomplete",
                    ev.counts,
                    f"run commit {rev[:12]} differs from the frozen commit",
                    (*ev.qualifiers, "mixed provenance"),
                )
            elif (b := _binding(letter, eval_dir)) is None or b.get("fingerprint") != freeze.get(
                "fingerprint"
            ):
                st = Status(
                    "incomplete",
                    ev.counts,
                    "the run is not bound to the program freeze's fingerprint"
                    if b is None
                    else "the run was bound to another build's freeze",
                    (*ev.qualifiers, "mixed provenance" if b else "unverified"),
                )
            elif b.get("mode") != "eval" or b.get("frozen") is not True:
                st = Status(
                    "incomplete",
                    ev.counts,
                    "the run was bound by an invocation that was not frozen "
                    f"(mode {b.get('mode')}, frozen {b.get('frozen')})",
                    (*ev.qualifiers, "unverified"),
                )
            unregistered = seed_problem(letter, eval_dir) or reg_bad
            if unregistered and st.state in ("complete", "incomplete"):
                st = Status(
                    "incomplete",
                    st.counts,
                    f"not a registered result: {unregistered}",
                    (*st.qualifiers, NOT_REGISTERED),
                )
            spent = retries_spent(eval_lines, letter, freeze)
            if spent and st.state != "complete":
                st = Status(
                    "incomplete",
                    st.counts,
                    f"{spent}; {st.reason}",
                    (*st.qualifiers, RETRIES_SPENT),
                )
            st = Status(st.state, st.counts, st.reason, tuple(dict.fromkeys(st.qualifiers)))
        elif spent := retries_spent(eval_lines, letter, freeze):
            # No held-out row, and no further attempt may start: the study is incomplete.
            split, st, run_dir = (
                "none",
                Status("incomplete", ev.counts, spent, (RETRIES_SPENT,)),
                eval_dir,
            )
            held_out = "out of retries before any row"
        elif freeze is not None and freeze.get("mode") == "eval":
            # Under an evaluation freeze a study with no held-out row is described by what
            # became of its held-out run, never by its development run, which is shown only as
            # labelled diagnostics.
            held_out, why = held_out_outcome(letter, eval_lines, freeze, eval_dir)
            st = Status("not_run", {}, why)
            split, run_dir = ("dev", dev_dir) if dv.state != "not_run" else ("none", eval_dir)
        elif dv.state != "not_run":
            split, st, run_dir = "dev", dv, dev_dir
            if st.state != "development":
                st = Status("development", st.counts, st.reason, st.qualifiers)
            if spent := retries_spent(dev_lines, letter, freeze_dev):
                st = Status(
                    "incomplete",
                    st.counts,
                    f"{spent}; {st.reason}",
                    (*st.qualifiers, RETRIES_SPENT),
                )
        elif spent := retries_spent(dev_lines, letter, freeze_dev):
            split, st, run_dir = (
                "none",
                Status("incomplete", dv.counts, spent, (RETRIES_SPENT,)),
                dev_dir,
            )
        else:
            split, st, run_dir = "none", ev if ev.reason else dv, eval_dir
        X = letter.upper()

        def part(what: str, fn: Callable[[], object], default: object) -> object:
            # A part that cannot be drawn says so in its section; the rest is drawn.
            try:
                return fn()
            except Exception as e:  # noqa: BLE001
                problems.append(undrawn(what, e))
                return default

        if letter == "a" and isinstance(study, AStudy):
            under = part(f"{X}'s underpowered flags", lambda: study.underpowered(dev_dir), [])
            if under:
                notes.append(
                    "Flagged underpowered before opening (development sizing exceeds 1,024 "
                    "parents): " + "; ".join(under)
                )
            if split != "none":
                note = part("The note on figure A2", lambda: study.figure_a2_note(run_dir), "")
                if note:
                    notes.append(note)
        if letter == "f" and isinstance(study, FStudy) and split != "none":
            notes.extend(part(f"{X}'s unscored list", lambda: study.not_scored(run_dir), []))
            notes.extend(part(f"{X}'s outstanding list", lambda: study.outstanding(run_dir), []))
        if letter in "bcd" and isinstance(study, (BStudy, CStudy, DStudy)) and split != "none":
            notes.extend(
                n if isinstance(n, (Note, Block, Limit)) else Note(n, EVIDENCE_OF[letter])
                for n in part(f"The notes of experiment {X}", lambda: study.notes(run_dir), [])
            )
        opening: list[str] = []
        if letter == "e" and isinstance(study, EStudy) and split != "none":
            opening = study.opening(run_dir)
            notes.extend(part(f"The notes of experiment {X}", lambda: study.notes(run_dir), []))
        claims = study.claims(run_dir) if st.state == "complete" else not_available(letter, st)
        if held_out and letter == "c":
            # Ruling D: a comparison that is not there reads unavailable, with its reason.
            claims = [replace(c, outcome="unavailable") for c in claims]
        tables = figures = []
        if split != "none":
            tables = part(f"The tables of experiment {X}", lambda: study.tables(run_dir), [])
            figures = part(
                f"The figures of experiment {X}",
                lambda: [_with_desc(f) for f in study.figures(run_dir)],
                [],
            )
        tables = [checked_fragment(f) for f in tables]
        figures = [checked_fragment(f) for f in figures]
        headline = verdict = ""
        if st.state == "complete" and hasattr(study, "headline"):
            headline = part(f"{X}'s headline", lambda: study.headline(run_dir) or "", "")
        if st.state == "complete" and hasattr(study, "short_verdict"):
            verdict = part(f"{X}'s short verdict", lambda: study.short_verdict(run_dir) or "", "")
        notes.extend(problems)
        sealed = ""
        if split != "none" and hasattr(study, "sealed_reason"):
            sealed = study.sealed_reason(run_dir) or ""
        sec = secs.get(letter)
        return Section(
            letter=letter,
            title=sec.title if sec else letter.upper(),
            question=sec.question if sec else "",
            status=st,
            split=split,
            dev_status=dv if split == "eval" or (held_out and split == "dev") else None,
            claims=claims,
            tables=tables,
            figures=figures,
            limits=study.limits(),
            notes=notes,
            unregistered=unregistered or "" if split == "eval" else "",
            headline=headline,
            number=sec.number if sec else 0,
            opening=opening,
            verdict=verdict,
            run_dir=str(run_dir) if split != "none" else "",
            sealed=sealed,
            held_out=held_out,
        )

    for letter in LETTERS:
        study = (studies or {}).get(letter) or study_for(letter, protocol_text)
        try:
            out.append(one(letter, study))
        except Exception as e:  # noqa: BLE001 - one section degrades, never the report
            out.append(_undrawn_section(letter, study, secs.get(letter), e))
    ctx = {
        "launches": eval_lines if freeze else dev_lines,
        "freeze": freeze,
        "freeze_dev": freeze_dev,
        "plan": _json(runs / "plan.json") or _json(runs / "plan-dev.json"),
        "gates": gates or _json(runs / "gates-dev.json"),
        "timings": _json(runs / "timings.json") or _json(runs / "timings-dev.json"),
        "studies": {letter: (studies or {}).get(letter) for letter in LETTERS},
        "profile": _json(runs / "profile" / "profile.json"),
        "placement": _json(runs / "placement" / "analysis.json"),
    }
    return out, ctx


_CHART = re.compile(r'<svg class="(chart[^"]*)" viewBox="0 0 ([\d.]+) ')


def natural_width(html: str) -> str:
    """Each chart carries its drawn width (``--nat``, from its viewBox), so on screen it is
    never drawn wider than that: its text stays the size it was drawn at, beside the body text
    and the panels of other figures."""
    return _CHART.sub(
        lambda m: f'<svg class="{m[1]}" style="--nat:{m[2]}px" viewBox="0 0 {m[2]} ', html
    )


def _with_desc(f: Fragment) -> Fragment:
    """A figure's own description (what its marks and intervals are, the SVG ``<desc>``) is
    part of its caption, where print and every reader see it, not only a tooltip. Its charts
    are drawn at their natural width on screen (:func:`natural_width`)."""
    f = replace(f, html=natural_width(f.html))
    m = re.search(r"<desc>(.*?)</desc>", f.html, flags=re.DOTALL)
    desc = unescape(m.group(1)).strip() if m else ""
    if not desc or desc in f.caption:
        return f
    return replace(f, caption=f"{f.caption.rstrip()} {desc}")


_FORBIDDEN = re.compile(
    r"<script|\bhref\s*=\s*[\"']?(?:https?:)?//|\bsrc\s*=|@import|url\(", re.IGNORECASE
)


class FigureTextOverflow(ValueError):
    """A figure draws text outside the box that clips it (an axis title cut short, a label at a
    line end or a reference line drawn past the edge)."""


class UnsafeFragment(ValueError):
    """A fragment that references an external asset or a script: always refused."""


def _check_fragment(f: Fragment) -> None:
    """A fragment must be self-contained: no script, no external link or asset. Every text of
    a figure, rotated axis titles and end labels included, must fit inside its own SVG box
    (:func:`oal.report.svg.label_overflow`): a clipped title is how near-identical charts were
    told apart, and the reader cannot see what is missing."""
    from ..report.svg import label_overflow

    if _FORBIDDEN.search(f.html):
        raise UnsafeFragment(f"fragment {f.caption!r} references an external asset or script")
    bad = label_overflow(f.html) if f.kind == "figure" else []
    if bad:
        raise FigureTextOverflow(f"figure {f.caption[:60]!r}: " + "; ".join(bad))


# The strict build (the tests and the gate): a figure whose text leaves its box, and any part
# of the page that cannot be drawn, fail the build. A normal build (after the one-time run)
# draws the page anyway and says in it, and on stderr, what could not be drawn.
STRICT_ENV = "OAL_REPORT_STRICT"


def strict_mode() -> bool:
    return os.environ.get(STRICT_ENV, "") not in ("", "0")


def refusal(e: BaseException) -> bool:
    """Whether ``e`` is a refusal that protects correctness or sealed data: mock rows, a page
    citing no entry, an unsafe fragment, F's disclosure boundary, C's learner lock or D's
    refused analysis. A refusal always stops the build; nothing else does in a normal build."""
    return isinstance(
        e,
        (
            MockRowsError,
            CitationError,
            UnsafeFragment,
            _f_seal.SealError,
            _c_lock.LockRefused,
            _d_rl.AnalysisRefused,
        ),
    )


def undrawn(what: str, e: BaseException) -> str:
    """The sentence that stands in for ``what`` when drawing it raised ``e``, also printed on
    stderr with the message. The page names the error and where it was raised only: a message
    may quote a value (of a sealed record, too). Re-raises a refusal, and anything in the strict
    build."""
    if strict_mode() or refusal(e):
        raise e
    tb = e.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    where = f" in {tb.tb_frame.f_code.co_name}" if tb is not None else ""
    print(f"report: {what} could not be drawn: {type(e).__name__}{where}: {e}", file=sys.stderr)
    return (
        f"{what} could not be drawn, because {type(e).__name__} was raised{where} (its "
        "message is on the build's standard error)"
    )


def checked_fragment(f: Fragment) -> Fragment:
    """``f`` after :func:`_check_fragment`. In a normal build a figure whose text leaves its box
    is drawn as it is, with a plain note under it and a line on stderr; the strict build fails."""
    try:
        _check_fragment(f)
    except FigureTextOverflow as e:
        if strict_mode():
            raise
        print(f"report: {e}", file=sys.stderr)
        note = (
            "Some text of this figure runs outside its drawing and may be cut off: "
            + str(e).split(": ", 1)[-1]
        )
        return replace(f, notes=(*f.notes, note))
    return f


def _undrawn_section(
    letter: str, study: Study, sec: ProtocolSection | None, e: BaseException
) -> Section:
    """The section of an experiment whose status or result could not be drawn: no verdict, the
    reason, the protocol's question and limits; F's values stay sealed."""
    why = undrawn(f"The section of experiment {letter.upper()}", e)
    st = Status("incomplete", {}, why, (NOT_DRAWN,))
    try:
        limits = study.limits()
    except Exception:  # noqa: BLE001
        limits = ""
    return Section(
        letter=letter,
        title=sec.title if sec else letter.upper(),
        question=sec.question if sec else "",
        status=st,
        split="none",
        dev_status=None,
        claims=not_available(letter, st),
        tables=[],
        figures=[],
        limits=limits,
        number=sec.number if sec else 0,
        sealed=why if letter == "f" else "",
    )


# ----------------------------------------------------------------------------- render

EXTRA_CSS = """
.state{font-weight:600}.state-not_run,.state-development{color:var(--ink2)}
.state-incomplete{color:var(--illustrative)}.state-complete{color:var(--simulated)}
.ev-pilot{color:var(--s7)}.ev-development{color:var(--ink2)}
.ev-projected{color:var(--ink2);border-style:dashed}
.first{font-size:1rem;margin:4px 0 8px}
.claim{border-left:3px solid var(--axis);padding:4px 10px;margin:6px 0}
.limits{border-top:1px solid var(--grid);margin-top:12px;padding-top:8px}
figure .chart-box{overflow-x:auto}figure svg{max-width:100%;height:auto}
@media screen{figure svg.chart[style]{max-width:min(100%,var(--nat))}}
svg.chart text.fam{paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}
nav ol{margin:4px 0;padding-left:20px}
details summary{cursor:pointer;color:var(--ink2)}
td:first-child{white-space:normal;overflow-wrap:normal;min-width:7em}
.table-wrap td:first-child,.table-wrap th:first-child{position:sticky;left:0;
background:var(--surface)}
.panels{display:flex;flex-wrap:wrap;gap:8px 16px}.panels svg{flex:1 1 280px;max-width:420px}
.line{fill:none}.line.s1{stroke:var(--s1)}.line.s2{stroke:var(--s2)}.line.s3{stroke:var(--s3)}
.line.s4{stroke:var(--s4)}.line.s5{stroke:var(--s5)}.line.s6{stroke:var(--s6)}
.line.s7{stroke:var(--s7)}.line.s8{stroke:var(--s8)}
.print-only{display:none}
.banner{border:2px solid var(--s8);border-radius:6px;padding:8px 12px;margin:8px 0 12px;overflow-wrap:anywhere}
.banner p{margin:0 0 4px}.lede{font-size:1rem;margin:6px 0}
blockquote.quote{border-left:3px solid var(--grid);margin:6px 0;padding:2px 12px;color:var(--ink2)}
.quote-src{font-size:.85em;font-style:italic}
.withdrawn{border-left:3px solid var(--s8);padding:4px 10px}
section p,section li,figcaption{overflow-wrap:break-word}
.mark circle:not(.hit),.mark rect,.mark polygon{stroke:none}
.mark.hollow circle:not(.hit),.mark.hollow rect,.mark.hollow polygon{stroke-width:1.5}
.over{font-weight:600;color:var(--s8)}
tr.why td{color:var(--ink2);font-size:.9em;padding-top:0;white-space:normal}
.table-wrap{background:linear-gradient(to right,var(--surface) 30%,transparent) left/24px 100%
no-repeat local,linear-gradient(to left,var(--surface) 30%,transparent) right/24px 100% no-repeat
local,linear-gradient(to right,var(--grid),transparent) left/10px 100% no-repeat scroll,
linear-gradient(to left,var(--grid),transparent) right/10px 100% no-repeat scroll}
@media (max-width:640px){td.prose{min-width:14em}
#findings+.table-wrap{overflow:visible;background:none}
#findings+.table-wrap table,#findings+.table-wrap tbody,#findings+.table-wrap tr,
#findings+.table-wrap td{display:block;width:auto}
#findings+.table-wrap thead{position:absolute;width:1px;height:1px;overflow:hidden;
clip-path:inset(50%)}
#findings+.table-wrap tr{border:1px solid var(--border);border-radius:6px;padding:6px 10px;
margin:0 0 10px}
#findings+.table-wrap td,#findings+.table-wrap td.prose{border:0;padding:2px 0;min-width:0;
position:static;background:none}
#findings+.table-wrap td:first-child{font-weight:600}
#findings+.table-wrap td:first-child::before{content:"Experiment "}
#findings+.table-wrap td:nth-child(n+2)::before{display:block;font-size:.75rem;color:var(--ink2);
text-transform:uppercase;letter-spacing:.04em}
#findings+.table-wrap td:nth-child(2)::before{content:"Verdict"}
#findings+.table-wrap td:nth-child(3)::before{content:"Question"}
#findings+.table-wrap td:nth-child(4)::before{content:"Headline"}
#findings+.table-wrap td:nth-child(5)::before{content:"Main limit"}}
@media print{:root{color-scheme:light;--surface:#fff;--page:#fff;--ink:#191919;--ink2:#555;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--neutral:#8a8a8a;--s1:#257de0;
--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;
--measured:#006c10;--simulated:#1757ac;--illustrative:#8a5a00}
html,body{font-size:11px}body{background:#fff}main{max-width:none;padding:0}
section,header{border:0;padding:0;margin:0 0 12px}.table-wrap{overflow:visible}
table{font-size:9px}th,td{padding:2px 4px}figure,tr{break-inside:avoid}
.table-wrap td:first-child,.table-wrap th:first-child{position:static}
figure .chart-box{overflow:visible}.chart-box,.panels,figure svg{break-inside:avoid}
h1,h2,h3,summary{break-after:avoid}.claim,.limits,figcaption{break-inside:avoid}
figure .chart-box>svg{display:block;max-width:60%;margin:0 auto}
.print-only{display:block}details.entries{display:none}}
"""


def _ev(label: str) -> str:
    return f"<span class='ev ev-{escape(label)}'>{escape(label)}</span>"


class Note(str):
    """A sentence beside a section's result that carries numbers: it is shown with its evidence
    label, as every table and figure is. A plain ``str`` note carries none."""

    evidence: str

    def __new__(cls, text: str, evidence: str) -> Self:
        obj = super().__new__(cls, text)
        obj.evidence = evidence
        return obj


class Limit(str):
    """A sentence that says what a study cannot establish: shown under that heading, with the
    protocol's limits, and nowhere else."""


@dataclass(frozen=True)
class Outstanding:
    """Something registered that this report does not show a result for, with its one reason:
    listed under "Not run", never in the section itself."""

    what: str
    why: str


@dataclass(frozen=True)
class Block:
    """A result beside the decision with its own heading (C's decomposition, F's sealed values):
    ``html`` is ready to show, ``evidence`` the label of its numbers ("" for none)."""

    heading: str
    html: str
    evidence: str = ""


def note_text(n: object) -> str:
    """A note's words: a sentence as it is, a block's text without its markup."""
    if isinstance(n, Block):
        return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", n.html))).strip()
    return str(n)


def _num(v: object) -> str:
    """A count as the page writes every count: '1,024'; anything else as it is."""
    return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v)


def _counts_words(counts: Mapping[str, object]) -> str:
    """A status's counts as words: '1,024 of 1,024 planned parents, 221,184 rows'."""
    c = dict(counts)

    def n(v: object) -> str:
        return f"{v:,}" if isinstance(v, int) else str(v)

    out = []
    for have, plan, what in (
        ("parents_present", "parents_planned", "planned parents"),
        ("rows", "rows_planned", "planned rows"),
        ("runs_complete", "runs_planned", "planned runs"),
    ):
        if have in c and plan in c:
            out.append(f"{n(c.pop(have))} of {n(c.pop(plan))} {what}")
    if "rows" in c:
        out.append(f"{n(c.pop('rows'))} rows")
    for k, v in c.items():
        out.append(f"{n(v)} {k.replace('_', ' ')}")
    return ", ".join(out)


# The development run in one plain sentence (its details are in the run's own records), and
# what a pilot development run adds.
DEV_LINE = "A smaller development run on separate parents came first. It sized the plan and "
DEV_LINE += "supports no verdict."
# What a development run decided for the held-out run, where it decided something (frozen in
# experiments/program/frozen/rstar.json, rstar_age.json and E's locked eligibility mask).
DEV_DECIDED = {
    "a": "A smaller development run on separate parents came first. It chose R* and the "
    "resource-aware rule's penalties, and sized the plan; none of its results is a verdict.",
    "c": "A smaller development run on separate parents came first. It chose R*age's age "
    "penalty and sized the plan; none of its results is a verdict.",
    "e": "A smaller development run on separate parents came first. It decided which periodic "
    "comparisons were eligible (the locked mask) and sized the plan; none of its results is a "
    "verdict.",
}
# E's run when its locked mask is all false (the section opens with the adviser's two sentences).
DEV_DECIDED_E_NONE = (
    "A smaller development run on separate parents came first. It decided that no periodic "
    "comparison was eligible and sized the plan; none of its results is a verdict."
)


def dev_line(sec: Section) -> str:
    """The development run in plain words: what it decided where it decided something (A's R*
    and penalties, C's age penalty, E's eligibility), otherwise that it sized the plan."""
    if sec.letter == "e" and sec.opening:
        return DEV_DECIDED_E_NONE
    return DEV_DECIDED.get(sec.letter, DEV_LINE)


# After the development line when the held-out run left no row (Section.held_out).
DEV_SHOWN = " Its tables and figures below are development diagnostics only."
DEV_PILOT = {
    "c": " Its rankers were a pilot, trained on C's own demonstrations, not on F's frozen corpus."
}


# F's corpus is drawn from its own demonstration stream (section 1.3), not from any experiment's
# held-out evaluation parents; most of it is C's training data.
F_PARENTS = (
    "on F's own demonstration parents, split into training, development, test and hardware "
    "holdout; none is an evaluation parent of another experiment"
)


def _status_line(sec: Section) -> str:
    """The section's status in one sentence: its state, why, on which parents, and its
    counts."""
    st = sec.status
    label = state_word(st)
    counts = _counts_words(st.counts)
    # Said once: a reason that opens with the state's own word, or a qualifier it already
    # names, is not repeated ("Complete: held-out matrix", not "Complete: complete ...").
    reason = st.reason
    if reason.lower().startswith(label.lower() + " "):
        reason = reason[len(label) + 1 :]
    shown = [
        q for q in st.qualifiers if q.lower() not in reason.lower() and q.lower() != label.lower()
    ]
    quals = f" ({', '.join(shown)})" if shown else ""
    where = {
        "eval": F_PARENTS if sec.letter == "f" else "on the held-out evaluation parents",
        "dev": "on development seeds",
        "none": "",
    }[sec.split]
    if sec.unregistered:
        where = "on practice seeds, not the registered held-out parents"
    if sec.held_out:
        where = ""  # the status is the held-out run's, which has no row
    tail = ", ".join(x for x in (where, counts) if x)
    return (
        f"<p class=first><span class='state state-{st.state}'>{escape(label)}:</span> "
        f"{escape(reason)}{escape(quals)}{'; ' + escape(tail) if tail else ''}.</p>"
    )


# Names a section uses, each defined once near its first use (the section's "Names used"
# list). A name is listed only when the section's text uses it.
TERMS: tuple[tuple[str, str, str], ...] = (
    (r"\blocal_only\b", "local_only", "control rule: never moves a job; runs it where it is held."),
    (
        r"\bstatic_split\b",
        "static_split",
        (
            "control rule: a fixed assignment by job alias over the peers provisioned before the "
            "cut; never reads advertisements."
        ),
    ),
    (
        r"\bgreedy_pull\b",
        "greedy_pull",
        (
            "runs the job here when a worker is idle, else hands it to the neighbour advertising a "
            "free slot with the earliest estimated staging time."
        ),
    ),
    (
        r"\bedf_pull\b",
        "edf_pull",
        (
            "earliest deadline first with neighbour pulls: runs here when a worker is idle, else "
            "gives the job to the linked neighbour advertising the most free slots. Despite the "
            "name, job order stays the engine's: the rule does not reorder jobs by deadline "
            "(entry 23)."
        ),
    ),
    (
        r"\bearliest_delivery\b",
        "earliest_delivery",
        (
            "runs or offers the job where its predicted ground receipt is earliest, discounting "
            "stale advertisements by age."
        ),
    ),
    (
        r"\bresource_aware\b",
        "resource_aware",
        (
            "earliest_delivery with penalties near the node's own battery reserve and hot limit; "
            "(E4,T4) names the tuned battery and temperature penalties in minutes."
        ),
    ),
    (
        r"R\*(?!age)|\brstar\b",
        "R*",
        (
            "the strongest rule of Experiment A's development run, frozen before evaluation; the "
            "placement rule held fixed in B and the comparator in D."
        ),
    ),
    (
        r"R\*age|\brstar_age\b",
        "R*age (rstar_age)",
        "R* extended with a tuned penalty on advertisement age: C's primary comparator.",
    ),
    (
        r"\brstar_diagnostic\b",
        "rstar_diagnostic",
        "the plain R*, shown for reference outside the 15 counted policies.",
    ),
    (r"\btrust\b", "trust", "on a missing receipt, wait; never a second copy."),
    (
        r"\bretry_immediately\b",
        "retry_immediately",
        "on a missing receipt, copy the job to another peer as soon as one is available.",
    ),
    (
        r"\bquery_first\b",
        "query_first",
        "on a missing receipt, query the worker; copy elsewhere on a negative reply or a timeout.",
    ),
    (
        r"\bquery_deadline\b",
        "query_deadline",
        (
            "deadline-aware querying: query, and copy on a negative reply or at the computed retry "
            "deadline, whichever comes first."
        ),
    ),
    (
        r"\branker_full\b",
        "ranker_full",
        (
            "the learned candidate ranker with the complete permitted local record; a suffix such "
            "as _s2101 names its training seed."
        ),
    ),
    (
        r"\branker_no_fresh\b",
        "ranker_no_fresh",
        "the ranker with message ages and freshness-derived features removed.",
    ),
    (
        r"\branker_no_msgs\b",
        "ranker_no_msgs",
        "the ranker with received peer-state evidence removed.",
    ),
    (
        r"\bE1-(?:nominal|tight)-",
        "E1-nominal-1.25 (arm)",
        (
            "an E arm: E1 after 24 scripted cycles, cooling family (nominal or tight) and "
            "battery storage factor (1.25 = 125% of base capacity)."
        ),
    ),
    (
        r"\bE1\b",
        "E1",
        (
            "E's main arms: scripted warm-up cycles, then the incident. An arm is named by its "
            "battery size and cooling, as in 125% battery, nominal cooling."
        ),
    ),
    (
        r"\b(?:nominal|tight) cooling\b",
        "nominal, tight cooling",
        "the compute nodes' cooling (the set-up gives both levels); relay cooling is the same.",
    ),
    (
        r"\bE2 cold start|\bE2-",
        "E2",
        "equal fractional cold start: every factor starts at 90% of capacity.",
    ),
    (
        r"\bE3 cold start|\bE3-",
        "E3",
        (
            "equal absolute energy cold start: every factor starts with the same stored energy, "
            "but less of it is usable at larger factors, because the reserve is a fixed fraction "
            "of capacity."
        ),
    ),
    (
        r"\bIPPO\b",
        "IPPO",
        (
            "independent proximal policy optimisation: one network shared by the three isolated "
            "nodes, each acting on its own local observation."
        ),
    ),
    (
        r"Recurrent IPPO",
        "Recurrent IPPO",
        (
            "IPPO that reads the same eight-event history through a recurrent layer reset at "
            "every decision; it carries no memory between decisions."
        ),
    ),
    (
        r"Independent Double DQN",
        "Independent Double DQN",
        (
            "double deep Q-learning: one network shared by the three isolated nodes, each acting "
            "on its own local observation."
        ),
    ),
    (r"\(pp\)|\bpp\b", "pp", "percentage points of split share (share × 100)."),
)

# The opening of the report: what is simulated, that everything is synthetic, and what cannot
# be concluded from any of it.
LEDE = (
    (
        "This report gives the results of six pre-registered experiments on a deterministic "
        "simulator of a small satellite network. Nodes compute jobs, tell their neighbours about "
        "their state in advertisements, and send results to ground; during a split some nodes lose "
        "their route to ground and must decide where work runs."
    ),
    (
        "Every scenario is synthetic. Outages, workloads, power and heat are drawn from declared "
        "simulated distributions, and nothing here was measured on orbital hardware or real "
        "payloads."
    ),
    (
        "The results describe how the registered rules and learners behave in these simulated "
        "scenarios under the conditions stated in each section. They cannot establish real-world "
        "reliability, orbital performance or behaviour outside the tested settings."
    ),
)
# One line per experiment for the opening table: the question in plain words, and the limit a
# reader most needs. The registered text is quoted in each section.
QUESTION_SHORT = {
    "a": "Do adaptive placement rules on the cut-off nodes deliver at least 5 points more split "
    "share than both local-only execution and static placement?",
    "b": "Over how long a communication gap does each lost-receipt recovery policy keep meeting "
    "the 95% success target? Hypothesis: deadline-aware querying keeps a longer range than both "
    "trust and ordinary querying in the same fixed-deadline regime (entry 128).",
    "c": "Can a five-point gain of the learned ranker over the age-aware rule R*age be excluded?",
    "d": "Can three reinforcement-learning methods train against the native simulator within "
    "one million decisions each?",
    "e": "Does more battery storage improve split service in periodic operation, and less so "
    "under tighter cooling?",
    "f": "Is the offline imitation corpus fit to justify a GPU rental (go or no-go)?",
}
# A section heading that asks what the study can answer, where the registered title asks more
# (C after ruling D); the registered title is quoted under the question.
TITLE_ANSWERABLE = {"c": "Can a five-point gain of a learned ranker be excluded?"}
LIMIT_SHORT = {
    "a": "The return schedule is known exactly to every rule; nothing here speaks to unexpected "
    "reconnection.",
    "b": "No human actor; shared demand is only a 40% cut in ground rate; untested gap lengths "
    "stay unclassified.",
    "c": "Exclusion only: neither useful judgment nor a freshness mechanism can be supported "
    "(ruling D).",
    "d": "Pilot evidence only: three seeds, no tuning, no ranking of methods.",
    "e": "A verdict needs every arm to meet the convergence rule; illumination is scripted and "
    "one relay exit is forced.",
    "f": "No GPU or paid API is used; a go would permit consideration of a rental, nothing more.",
}


def _toml(rel: str) -> dict:
    return tomllib.loads((REPO / rel).read_text(encoding="utf-8"))


def _pct_of(ppm: float) -> str:
    return f"{ppm / 1e4:g}%"


def setup_a() -> str:
    """Experiment A's set-up in plain words, every figure from the scenario code."""
    from . import a_families as af
    from . import a_rules as ar

    fams = a_families()
    cuts = [m for m, _ in af.CUTS]
    jobs = [af.batch_size(m) for m in cuts]
    names = "; ".join(f"{n} ({w})" for _, n, w in fams)
    cap = {
        k: _pct_of(int(m.group(1)))
        for k, v in af.RETURNS
        if (m := re.search(r"return_capacity_ppm = (\d+)", v))
    }
    return (
        "Three nodes, D, E and F, are cut off from ground: the island. They must decide where "
        f"each job runs until the cut ends. The scenarios come in {len(fams)} families that "
        f"vary what makes this hard: {names}. Each family has cuts of "
        f"{', '.join(map(str, cuts[:-1]))} and {cuts[-1]} minutes, with batches of "
        f"{', '.join(map(str, jobs[:-1]))} and {jobs[-1]} jobs. After the cut, the return "
        f"capacity to ground is ample (room for {cap['ample']} of the results), scarce "
        f"({cap['scarce']}), impossible (not one result fits) or uncut (no cut at all). That "
        f"makes {len(ar.CONDITIONS)} conditions. The primary score averages the "
        f"{len(ar.PRIMARY)} ample ones. Two control rules, local_only and static_split, face "
        "four adaptive rules."
    )


def setup_b() -> str:
    """Experiment B's set-up in plain words, every figure from the scenario code."""
    from . import b_gaps as bg

    light = _toml("scenarios/families/prereg-b-light.toml")
    heavy = _toml("scenarios/families/prereg-b-heavy.toml")
    t, w = light["timeline"], light["workload"]
    gaps = t["gaps_min"]
    recovery = re.search(r"(\d+) min", bg.REASON_LABELS["recovery_unverified"]).group(1)
    return (
        f"Each parent is an episode of {(t['return_min'] + t['follow_up_min']) // 60} hours. "
        f"At minute {t['return_min']} the island has a scheduled return contact with ground, "
        f"and a {t['follow_up_min']}-minute follow-up comes after it. A forced gap removes "
        "every contact between the island and ground that would start in the minutes before "
        f"the return: {', '.join(map(str, gaps[:-1]))} or {gaps[-1]} minutes. The nodes can "
        f"still talk to each other. Job 42 starts on node E at minute {t['incident_min']}. E's "
        "worker then stalls, E offers the job to node D, and no receipt comes back. The true "
        "cause, drawn per parent, is a lost receipt, a lost input or a lost input with a late "
        "status reply. The policy decides whether to wait, copy the job elsewhere or query "
        f"first. Job 42 is due at minute {t['return_min']} plus {t['contact_s']} seconds, the "
        "end of that contact. Background jobs "
        f"arrive every {w['release_every_min']} minutes until minute {w['last_release_min']}, "
        f"{w['jobs_per_release']} per release (light workload) or "
        f"{heavy['workload']['jobs_per_release']} (heavy). They are due "
        f"{w['fixed_deadline_min']} minutes after release (fixed deadlines) or by the end of the "
        "return contact (return-aligned). The relay to ground is reserved, or shared with "
        f"{_pct_of(light['capacity']['competing_ppm'])} of every contact's capacity taken by "
        "other traffic. "
        f"An episode succeeds only if all {len(bg.REASONS)} conditions hold: at least "
        f"{_pct_of(light['family']['success_floor_ppm'])} of the offered value arrives on time, "
        f"job 42 is on time, the failed worker's recovery is verified within {recovery} "
        "minutes, and "
        "there is no hard violation, missed review or human action. A gap passes when at least "
        f"{bg.PASS_SUCCESSES} of its {bg.PASS_TRIALS} parents succeed. A policy's range is the "
        "longest gap up to which every tested gap passes."
    )


def setup_c() -> str:
    """Experiment C's set-up in plain words, every figure from the scenario code."""
    from . import c_judgment as cj

    c = _toml("scenarios/families/prereg-c-judgment.toml")
    cells, cut = c["cells"], c["timeline"]["cut_s"] // 60
    young, old = cells["ages_s"]
    w = sorted(set(cj.WEIGHTS.values()), reverse=True)
    return (
        f"Each parent is a {cut}-minute cut of three nodes. At one focal decision, node E "
        "chooses where a job worth a quarter of the episode's value runs: locally, offered to "
        "node D, offered to node F, or later. Node D advertised a moderate queue just before. "
        "Node F's advertisement is the one under test. Three factors are crossed in every "
        f"parent, making {len(cj.CELLS)} matched cells: the age of node F's advertisement "
        f"({young} or {old} seconds), node F's actual backlog, and the backlog it advertised "
        f"(each empty or {cells['busy_services']} service times). An advertisement is accurate "
        f"{_pct_of(cells['fresh_accuracy_ppm'])} of the time at {young} seconds and "
        f"{_pct_of(cells['stale_accuracy_ppm'])} at {old} seconds, so the cells weigh "
        f"{w[0]:g} (fresh and accurate), {w[-1]:g} (fresh and wrong) and {w[1]:g} (stale). "
        "The comparator R*age is R* (the strongest rule of A's development run) with a tuned "
        "penalty on advertisement age. It was not chosen as the strongest rule on C's parents; "
        "the policy table below gives every counted policy's score."
    )


def setup_e() -> str:
    """Experiment E's set-up in plain words, every figure from the scenario code."""
    from . import e_mission as em

    m = _toml("scenarios/mission-e.toml")["mission"]
    fleet = _toml("experiments/fleet/mixed.toml")
    nodes = m["planes"] * m["per_plane"]
    relays = sum(1 for g in range(nodes) if g % m["relay_modulus"] in m["relay_residues"])
    cool = next(k["cooling_kw"] for k in fleet["types"] if k["name"] == "compute")
    lit, dark = m["sunlit_s"] // 60, (m["period_s"] - m["sunlit_s"]) // 60
    pct = [f"{round(f * 100)}%" for f in em.FACTORS]
    factors = f"{', '.join(pct[:-1])} or {pct[-1]}"
    return (
        f"Each parent is a fleet of {nodes} nodes ({nodes - relays} compute, {relays} relays) "
        f"under scripted sunlight: {lit} minutes lit and {dark} minutes in eclipse per cycle. "
        f"Each battery is sized at {factors} of its sampled capacity. Compute nodes are cooled at "
        f"{cool:g} kW (nominal cooling) or {cool * m['tight_compute_cooling_factor']:g} kW "
        f"(tight cooling). E1 runs {m['warm_cycles']} warm-up cycles, then the incident: "
        f"{m['neighbourhood']} neighbouring nodes of one plane, the island, lose ground for the "
        f"{dark}-minute eclipse, the cut. Their results return through one "
        f"{m['return_window_s'] // 60}-minute window after it. The score is the split share of "
        f"the jobs released on the island during the cut. E2 and E3 skip the warm-up and start "
        "cold, with nominal cooling only."
    )


def setup_d() -> str:
    """Experiment D's set-up in plain words, every figure from the pilot's code and the seed
    registry."""
    from oal.rl import mixture as mx
    from oal.rl import pilot as pl

    from . import seeds as seedreg

    reg = seedreg.load()
    ns = next(e for e in reg["namespace"] if e["name"] == pl.EVAL_NAMESPACE)
    stream = next(e for e in reg["stream"] if e["name"] == "rl_interactions")
    cuts = [str(m) for m in mx.CUT_MINUTES]
    families = {f for f, _ in mx.PRIMARY_CONDITIONS}
    return (
        f"Each training and evaluation parent is one of Experiment A's "
        f"{len(mx.PRIMARY_CONDITIONS)} ample-return conditions ({len(families)} families "
        f"crossed with cuts of {', '.join(cuts[:-1])} or {cuts[-1]} minutes), assigned by a draw "
        "on the parent's seed alone, each with equal probability, so a parent has one "
        "condition. The learner "
        f"decides for the island's {len(mx.ISLAND)} nodes, with shared weights and each node's "
        "own observation; every other node follows R*. A decision is one island node's choice "
        "of where a job runs. The only reward is the split share at the end of the episode. "
        f"Each of {len(pl.METHODS)} methods trains with {len(stream['trainer_seeds'])} trainer "
        "seeds; a run stops at the first complete wave that reaches "
        f"{pl.BUDGET:,} submitted decisions. Every run, and R*, is scored on the same "
        f"{int(ns['stop']) - int(ns['start'])} evaluation parents."
    )


def setup_f() -> str:
    """Experiment F's set-up in plain words, every figure from its configuration."""
    from . import f_corpus as fc

    cfg = fc.load_config()
    full = cfg["tiers"]["full"]
    prod = cfg["profiles"]["production"]
    salts = len(cfg["salts"])
    return (
        "Each row of F's corpus is one decision of an island node with at least two valid "
        "choices, in an episode run by R*; at the judgment stratum's focal decision R*age "
        "decides instead. Every valid choice is replayed under the same "
        f"{salts} simulated futures, with R* deciding everything else. The outcome-optimal "
        "choices are those with no hard violation and the best mean split share, then the best "
        "focal receipt, then the fewest reserve crossings. The label is the rule's own choice "
        "when it is outcome-optimal (R*, or R*age at the judgment focal decision); otherwise "
        "the outcome-optimal choice with the fewest nominal input bytes, then the lowest menu "
        "index (the Experiment F rulings). So label and rule agree by "
        "construction whenever the rule's choice is outcome-optimal. "
        "Parents come from F's own demonstration stream "
        f"(indices {int(prod['start']):,} to {int(prod['stop']) - 1:,}, in order), with at most "
        f"{cfg['max_decisions_per_parent']} decisions from any parent. The corpus is split "
        f"into training, development, test and hardware holdout ({full['train']:,}, "
        f"{full['dev']:,}, {full['test']:,} and {full['holdout']:,} decisions). It is meant to "
        "train Experiment C's numerical ranker and small language models, the Qwen contenders."
    )


SETUPS = {"a": setup_a, "b": setup_b, "c": setup_c, "d": setup_d, "e": setup_e, "f": setup_f}


# Binding conditions added before evaluation by the rulings and deviation entries
# (docs/amendments*.md), one line each with its number, shown above each section's tables.
CONDITIONS_ADDED: dict[str, tuple[str, ...]] = {
    "a": (
        (
            "The return schedule is known exactly to every rule; nothing here speaks to unexpected "
            "reconnection or forecast error (ruling 1, entry 10)."
        ),
        (
            "The impossible return regime advertises an ample rate while actual capacity stays below "
            "one result: a scoring floor only (entry 11)."
        ),
        (
            "The communication-uncertainty family's interruption disables a whole link in both "
            "directions for the middle third of the cut, in half of parents (entry 15)."
        ),
        (
            "Relay staging is direct in the compute-surprise and communication-uncertainty "
            "families and through one finite relay in the coupled-resources family: no general "
            "multi-hop result (entry 16)."
        ),
        (
            "Every rule uses a fixed 10 ms decision time and no inference power: a placement "
            "comparison only (entry 23)."
        ),
    ),
    "b": (
        (
            "No human actor exists; scheduled commands remain, so nothing here bears on staffing or "
            "supervision (entry 33)."
        ),
        (
            "Shared demand is a 40% cut in ground rate, with reserved operations slots in both "
            "regimes: a capacity proxy without competing packet dynamics (entry 28)."
        ),
        (
            "Background work follows one specific contact plan: alternating D and F, two workers "
            "each, nominal 10-minute jobs, direct 20-second passes every 10 minutes (entry 30)."
        ),
        (
            "Return forecasts carry epoch information only (entry 27); placement is the frozen R* "
            "(entry 26)."
        ),
    ),
    "c": (
        (
            "Only exclusion of the five-point gain can be concluded; the affirmative judgment and "
            "freshness-mechanism claims were withdrawn (ruling D, entry 87)."
        ),
        (
            "Age is not isolated: backlog is access to one of two workers, so age-dependent residual "
            "work stays on the second worker, and busy cells get a top-up after release (entry 86)."
        ),
        (
            "Later advertisements from node F are delayed 120 seconds in every cell; results are "
            "conditional on delayed updates (entry 88)."
        ),
        (
            "Both ablations keep only current non-advertisement events, so they remove more history "
            "than age or messages alone (entry 91)."
        ),
        (
            "The equal-value sensitivity reweights the same realised receipts; it says nothing about "
            "behaviour under changed posted values (entry 90)."
        ),
        "All rankers are trained on the same frozen production corpus of Experiment F (ruling A).",
    ),
    "d": (
        (
            "At most pilot evidence: three seeds, no native tuning and one evaluation population "
            "cannot establish a ranking, convergence, persistent memory or equal learning efficiency "
            "(ruling 7, ruling H)."
        ),
        (
            "One network is shared by the three isolated nodes; the recurrent state is reset at every "
            "observation (section 5, ruling H)."
        ),
    ),
    "e": (
        (
            "Illumination is scripted per orbital plane, and an unlinked external clock samples the "
            "cycle boundaries (entry 41)."
        ),
        (
            "Alternate paths are suppressed through the deadline, forcing the first relay's "
            "five-minute second-station return: a single constrained exit (entry 45)."
        ),
        "The fleet is one scripted configuration of 67 compute and 29 relay nodes (entry 40).",
        (
            "A periodic verdict needs every arm converged on all eight development and all 64 "
            "evaluation parents; otherwise only finite-duration differences after 24 cycles are "
            "shown (ruling F, amendment 7)."
        ),
        "E2 and E3 cold starts are sensitivities only (entry 47).",
    ),
    "f": (
        (
            "Until the model lock only pass or fail is released; values follow a logged unsealing "
            "(ruling C)."
        ),
        (
            "No GPU rental or paid API call is authorised by this program; a go permits "
            "consideration only (ruling J, gate G6)."
        ),
    ),
}
# What the rulings add to a section's "cannot establish" text.
EXTRA_CANNOT = {
    "c": (
        "Ruling D adds: the age contrast also changes later service, because residual work stays "
        "on the second worker (entry 86); the ablations remove other history as well (entry 91); "
        "and later advertisements are delayed 120 seconds (entry 88). No causal interpretation of "
        "contrasts 2 to 5 is possible."
    ),
}
WITHDRAWN_C = (
    "Withdrawn before evaluation (ruling D): this study can only exclude a five-point gain. It "
    "cannot support useful judgment or a freshness mechanism, whatever contrasts 2 to 5 show."
)
# Shared terms of the whole report, defined once in the opening.
GLOSSARY: tuple[tuple[str, str], ...] = (
    (
        "parent",
        (
            "one randomly generated scenario, named by its seed. In A, B, C and E every policy and "
            "condition runs on the same parents, so comparisons are paired within a parent; D "
            "gives each parent one condition, and F's parents are its own."
        ),
    ),
    (
        "split, cut, island",
        (
            "a period during which some nodes (the island) cannot reach ground; the cut is its "
            "length in minutes."
        ),
    ),
    (
        "split share",
        (
            "the share of offered job value credited on time at ground for results computed on the "
            "island during the split, from 0 to 1: the main outcome of A, C, D and E."
        ),
    ),
    ("point", "one percentage point of split share (0.01 of split share)."),
    (
        "advertisement",
        (
            "a message in which a node reports its state (queue, free workers, battery) to its "
            "neighbours; its age is how old that report is when it is used."
        ),
    ),
    (
        "ample return",
        (
            "the return regime whose ground capacity after the cut covers 125% of the offered "
            "results; the nine ample conditions form A's primary aggregate."
        ),
    ),
    (
        "R*",
        (
            "the strongest rule of Experiment A's development run, frozen before evaluation and used "
            "as the fixed placement rule elsewhere; R*age adds a tuned penalty on advertisement age."
        ),
    ),
    (
        "gates G0 to G6",
        (
            "entry checks of section 1.2 that must pass on the frozen build before an experiment is "
            "scored: G0 kernel, G1 randomized split, G2 incident, G3 native learners, G4 "
            "demonstrations, G5 mission, G6 rental preparation."
        ),
    ),
    (
        "ruling, amendment, entry",
        (
            "decisions recorded before any held-out result in docs/amendments.md, "
            "docs/amendments-experiment-f.md and docs/amendments-before-freeze.md; entries are the "
            "numbered rows of the deviation log at the end. Entries written after the run, if "
            "any, are given apart under After the run and do not precede the held-out results."
        ),
    ),
)

_PROTO_NUM = re.compile(r"^(Table|Figure) ([A-F])(\d+)([a-z]?)\s*[:,.]?\s*")


def number_fragments(
    letter: str, kind: str, frags: Sequence[Fragment], mentions: str
) -> list[tuple[str, str]]:
    """One numbering scheme, the protocol's: ``(number, caption)`` per fragment. A caption that
    opens with a protocol number (``Figure A1: ...``) keeps it, with a, b ... when two
    fragments share one; every other fragment takes the next number after all those the
    protocol, the captions and the notes use (``mentions``), so a withheld or file-only number
    is never reused."""
    kw = "Table" if kind == "table" else "Figure"
    up = letter.upper()
    used = {int(n) for n in re.findall(rf"\b{kw}s? {up}(\d+)", mentions)}
    parsed = []
    for f in frags:
        m = _PROTO_NUM.match(f.caption)
        if m and m.group(1) == kw and m.group(2) == up:
            rest = f.caption[m.end() :]
            parsed.append((int(m.group(3)), m.group(4), rest[:1].upper() + rest[1:]))
            used.add(int(m.group(3)))
        else:
            parsed.append((None, "", f.caption))
    count: dict[int, int] = {}
    for n, sfx, _ in parsed:
        if n is not None and not sfx:
            count[n] = count.get(n, 0) + 1
    seen: dict[int, int] = {}
    nxt = max(used, default=0)
    out = []
    for n, sfx, cap in parsed:
        if n is None:
            nxt += 1
            out.append((f"{kw} {up}{nxt}", cap))
            continue
        if not sfx and count.get(n, 0) > 1:
            sfx = "abcdefghij"[seen.get(n, 0)]
            seen[n] = seen.get(n, 0) + 1
        out.append((f"{kw} {up}{n}{sfx}", cap))
    return out


def _terms(html: str) -> str:
    text = _plain(html)
    items = [
        f"<dt>{escape(term)}</dt><dd>{escape(text_)}</dd>"
        for pat, term, text_ in TERMS
        if re.search(pat, text)
    ]
    if not items:
        return ""
    return (
        "<details class=terms open><summary>Names used in this section</summary><dl>"
        + "".join(items)
        + "</dl></details>"
    )


def _plain(html: str) -> str:
    t = re.sub(r"<style>.*?</style>", " ", html, flags=re.DOTALL)
    t = re.sub(r"<title>.*?</title>|<desc>.*?</desc>", " ", t, flags=re.DOTALL)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t))


def _claims_html(claims: Sequence[Claim]) -> list[str]:
    """Each decision with its result, the primary hypothesis first; decisions that share one
    rule (B's sixteen curves, E's two secondary contrasts) are one rule and one table, not the
    rule repeated."""
    groups: dict[str, list[Claim]] = {}
    for c in sorted(claims, key=lambda c: not c.decision.lower().startswith("primary")):
        groups.setdefault(c.rule, []).append(c)
    parts = []
    for rule, cs in groups.items():
        if len(cs) == 1:
            for c in cs:
                parts.append(
                    f"<div class=claim><p><strong>{escape(c.decision)}</strong> "
                    f"{_ev(c.evidence)}</p><p class=notes>{escape(c.rule)}</p>"
                    f"<p>Result: <strong>{escape(c.outcome)}</strong>"
                    f"{' — ' + escape(c.detail) if c.detail else ''}</p>"
                    + (f"<div class=table-wrap>{c.table_html}</div>" if c.table_html else "")
                    + "</div>"
                )
            continue
        head = cs[0].decision.split(":")[0]
        rows = "".join(
            f"<tr><td>{escape(c.decision.split(':', 1)[-1].strip())}</td>"
            f"<td><strong>{escape(c.outcome)}</strong></td></tr>"
            + (f"<tr class=why><td colspan=2>{escape(c.detail)}</td></tr>" if c.detail else "")
            for c in cs
        )
        parts.append(
            f"<div class=claim><p><strong>{escape(head)}</strong> {_ev(cs[0].evidence)} "
            f"<span class=muted>({len(cs)} decisions under one rule; the reason is under each "
            f"result)</span></p>"
            f"<p class=notes>{escape(rule)}</p><div class=table-wrap><table><thead><tr>"
            "<th scope=col>decision</th><th scope=col>result</th>"
            f"</tr></thead><tbody>{rows}</tbody></table></div></div>"
        )
    return parts


def numbered_fragments(sec: Section, protocol_text: str = "") -> list[tuple[str, str, Fragment]]:
    """Every table, then every figure, of a section as ``(number, caption, fragment)`` in the
    protocol's numbering (:func:`number_fragments`): what the page shows and what the registered
    outputs link to."""
    sec_text = protocol_sections(protocol_text).get(sec.letter) if protocol_text else None
    mentions = " ".join(
        [*(f.caption for f in (*sec.tables, *sec.figures)), sec.question]
        + [n if isinstance(n, str) else n.html for n in sec.notes if not isinstance(n, Outstanding)]
        + [n for f in (*sec.tables, *sec.figures) for n in f.notes]
        + ([_protocol_body(protocol_text, sec.letter)] if sec_text else [])
    )
    out = []
    for kind, frags in (("table", sec.tables), ("figure", sec.figures)):
        numbered = list(zip(number_fragments(sec.letter, kind, frags, mentions), frags))
        # Shown in number order (Table A2 before Table A3), whatever order the study built them.
        numbered.sort(key=lambda x: _number_key(x[0][0]))
        out.extend((num, cap, f) for (num, cap), f in numbered)
    return out


def _number_key(num: str) -> tuple[int, str]:
    """'Table A4b' -> (4, 'b'): the order of numbered tables and figures."""
    m = re.search(r"(\d+)([a-z]*)$", num)
    return (int(m.group(1)), m.group(2)) if m else (10**6, num)


def fragment_anchor(num: str) -> str:
    """The page anchor of a numbered table or figure: ``Table A1b`` is ``table-a1b``."""
    return re.sub(r"[^a-z0-9]+", "-", num.lower()).strip("-")


def render_section(sec: Section, number: int, protocol_text: str = "") -> str:
    """One experiment, answer first: the status, the registered question, the result of every
    registered decision in its registered words (the primary hypothesis first), what the study
    cannot establish, the names it uses, and only then the tables and figures, numbered in the
    protocol's scheme."""
    st = sec.status
    parts = [f"<section id='exp-{sec.letter}' aria-labelledby='h-{sec.letter}'>"]
    title = TITLE_ANSWERABLE.get(sec.letter, sec.title)
    parts.append(f"<h2 id='h-{sec.letter}'>Experiment {sec.letter.upper()} — {escape(title)}</h2>")
    for o in sec.opening:
        parts.append(f"<p class=withdrawn><strong>{escape(o)}</strong></p>")
    parts.append(_status_line(sec))
    if sec.dev_status is not None and sec.dev_status.state != "not_run":
        dev = sec.dev_status
        parts.append(
            "<p class=notes>"
            + (
                escape(
                    dev_line(sec)
                    + (DEV_PILOT.get(sec.letter, "") if "pilot" in dev.qualifiers else "")
                    + (DEV_SHOWN if sec.held_out else "")
                )
                + "</p>"
                if dev.state == "development"
                else f"The development run is {escape(STATE_TEXT[dev.state].lower())}: "
                f"{escape(dev.reason)}.</p>"
            )
        )
    if sec.question:
        q = "".join(
            f"<p>{inline_md(p)}</p>" for p in re.split(r"\n\s*\n", sec.question) if p.strip()
        )
        where = f"section {sec.number}" if sec.number else "the protocol"
        retitled = (
            f"<p><strong>Registered title:</strong> {escape(sec.title)}</p>"
            if sec.letter in TITLE_ANSWERABLE
            else ""
        )
        parts.append(
            f"<h3>Question</h3><p class=muted>{escape(QUESTION_SHORT.get(sec.letter, ''))}</p>"
            f"<blockquote class=quote><p class=quote-src>Registered question and hypotheses, "
            f"quoted from {where} of the protocol (written before any registered evaluation; its "
            f"instructions are to the experimenters):</p>{retitled}{q}</blockquote>"
        )
    if sec.letter == "c":
        parts.append(f"<p class=withdrawn><strong>{escape(WITHDRAWN_C)}</strong></p>")
    if setup := SETUPS.get(sec.letter):
        parts.append(f"<h3>Set-up</h3><p>{escape(setup())}</p>")
    cond = CONDITIONS_ADDED.get(sec.letter)
    if cond:
        parts.append(
            "<h3>Conditions added before evaluation</h3><ul class=conditions>"
            + "".join(f"<li>{escape(c)}</li>" for c in cond)
            + "</ul>"
        )
    answer = ["<h3>Pre-registered decision rule and result</h3>"]
    if st.state != "complete":
        answer.append(
            f"<p><strong>No confirmatory verdict.</strong> The study is "
            f"{escape(STATE_TEXT[st.state].lower())}: {escape(st.reason)}. Every decision "
            f"below is <em>{'unavailable' if sec.held_out and sec.letter == 'c' else NOT_AVAILABLE}"
            "</em>.</p>"
        )
    answer += _claims_html(sec.claims)
    # Results beside the decision first, each limit under the limits heading only. With no
    # held-out row they are the development run's, shown with its diagnostics instead.
    limits = [n for n in sec.notes if isinstance(n, Limit)]
    results: list[str] = []
    for n in sec.notes:
        if isinstance(n, (Block, Limit, Outstanding)):
            continue
        ev = getattr(n, "evidence", "")
        results.append(f"<p class=notes>{_ev(ev) + ' ' if ev else ''}{escape(n)}</p>")
    for b in (n for n in sec.notes if isinstance(n, Block)):
        results.append(
            f"<h3>{escape(b.heading)}</h3>"
            + (f"<p class=notes>{_ev(b.evidence)}</p>" if b.evidence else "")
            + b.html
        )
    diagnostics = bool(sec.held_out) and sec.split == "dev"
    if not diagnostics:
        answer += results
    if sec.limits or limits:
        extra = EXTRA_CANNOT.get(sec.letter)
        answer.append(
            "<div class=limits><h3>What it cannot establish</h3>"
            + (f"<p>{inline_md(sec.limits)}</p>" if sec.limits else "")
            + (f"<p>{escape(extra)}</p>" if extra else "")
            + "".join(f"<p>{escape(x)}</p>" for x in limits)
            + "</div>"
        )
    evidence = []
    if diagnostics:
        evidence.append(
            "<h3>Development diagnostics</h3><p class=notes>These describe the development run "
            "on development seeds, not the held-out run, which left no row. They are not "
            "evidence for any pre-registered decision.</p>"
        )
        evidence += results
    elif sec.tables or sec.figures:
        lab = "Development diagnostics" if st.state == "development" else "Tables and figures"
        evidence.append(f"<h3>{lab}</h3>")
        if st.state != "complete":
            evidence.append(
                "<p class=notes>These describe the run as it stands. They are not evidence "
                "for any pre-registered decision.</p>"
            )
    for num, cap, f in numbered_fragments(sec, protocol_text):
        anchor = fragment_anchor(num)
        if num.startswith("Table"):
            evidence.append(
                f"<figure id='{anchor}'><figcaption>{_ev(f.evidence)} <strong>{num}.</strong> "
                f"{escape(cap)}</figcaption><div class=table-wrap>{f.html}</div></figure>"
            )
        else:
            evidence.append(
                f"<figure id='{anchor}'><div class=chart-box>{f.html}</div><figcaption>"
                f"{_ev(f.evidence)} <strong>{num}.</strong> {escape(cap)}</figcaption></figure>"
            )
        evidence += [f"<p class=notes>{_ev(f.evidence)} {escape(n)}</p>" for n in f.notes]
    parts += [*answer, _terms("".join(answer + evidence)), *evidence]
    parts.append("</section>")
    return "".join(parts)


def _protocol_body(text: str, letter: str) -> str:
    m = re.search(
        rf"^## \d+\. Experiment {letter.upper()} — .*?(?=^## |\Z)", text, re.MULTILINE | re.DOTALL
    )
    return m.group(0) if m else ""


def launch_records(runs: Path, mode: str) -> list[dict]:
    """Every row ``launch`` appended for ``mode`` (``eval`` or ``dev``): ``steps.jsonl`` itself
    when present, which also holds the launches of a run_all that never reached its timings
    block, else the copy in ``timings.json``."""
    suffix = "" if mode == "eval" else "-dev"
    path = runs / f"steps{suffix}.jsonl"
    if path.exists():
        return read_rows(path)
    t = _json(runs / f"timings{suffix}.json") or {}
    return [r for r in t.get("steps") or [] if isinstance(r, dict)]


def _is_start(r: Mapping) -> bool:
    if str(r.get("status", "")).lower() in ("started", "start", "running"):
        return True
    if str(r.get("event", "")).lower() in ("start", "started"):
        return True
    return "exit" not in r and "attempts" not in r and "status" not in r


def operator_stop(r: Mapping) -> list[str] | None:
    """The operator's signals that stopped the launch of end row ``r`` (``launch``: status or
    classification ``interrupted``, with ``operator_signal`` and, when there were several,
    ``operator_signals``, on the row or its attempts), or None when no stop ended it. An empty
    list is a stop that recorded no signal (exit 130)."""
    tries = [a for a in r.get("attempts") or [] if isinstance(a, Mapping)]
    if not (
        str(r.get("status", "")).lower() == "interrupted"
        or r.get("classification") == "interrupted"
        or any(a.get("classification") == "interrupted" for a in tries)
    ):
        return None
    sigs: list[str] = []
    for src in (r, *tries):
        for s in [src.get("operator_signal"), *(src.get("operator_signals") or [])]:
            if isinstance(s, str) and s and s not in sigs:
                sigs.append(s)
    return sigs


def interrupted_launches(rows: Sequence[Mapping]) -> list[dict]:
    """Launches that did not end normally: a row with status ``crashed`` (``python -m
    oal.program.launch reconcile`` writes one for every start that a killed run left open), a
    row the operator's stop ended (``interrupted``, :func:`operator_stop`; ``interruption``
    ``stopped``, with ``signals``), and a start row that no later row of the same step closes
    (matched by launch id, else by pid, when both record one)."""
    out: list[dict] = []
    open_: dict[str, list[Mapping]] = {}
    for r in rows:
        name = str(r.get("name", "?"))
        if _is_start(r):
            open_.setdefault(name, []).append(r)
            continue
        starts = open_.get(name) or []
        start: Mapping = {}
        if starts:
            same = [
                s for s in starts if r.get("launch_id") and s.get("launch_id") == r.get("launch_id")
            ] or [s for s in starts if r.get("pid") is not None and s.get("pid") == r.get("pid")]
            start = same[-1] if same else starts[-1]
            starts.remove(start)
        if str(r.get("status", "")).lower() == "crashed":
            out.append({**start, **r, "interruption": "crashed"})
        elif (sigs := operator_stop(r)) is not None:
            out.append({**start, **r, "interruption": "stopped", "signals": sigs})
    for starts in open_.values():
        out += [{**s, "interruption": "no end recorded"} for s in starts]
    return out


def _interrupted_html(rows: Sequence[Mapping], mode: str, freeze: Mapping | None = None) -> str:
    items = []
    for r in rows:
        earlier = launch_freeze_note(r, freeze or {})
        when = r.get("started_utc") or r.get("utc") or r.get("created_utc") or "?"
        pid = f", pid {r['pid']}" if r.get("pid") is not None else ""
        lb = r.get("cpu_s_sampled_lower_bound")
        cpu = r.get("cpu_s")
        stopped = r["interruption"] == "stopped"
        cost = [
            f"{r['wall_s']:,.1f} s wall" if isinstance(r.get("wall_s"), (int, float)) else "",
            # A stopped attempt's CPU time misses what its killed processes had not been
            # reaped for: a lower bound (launch.attempt), however it was recorded.
            f"at least {launch_cpu_s(r):,.1f} s CPU"
            if stopped and launch_cpu_s(r) is not None
            else (f"{cpu:,.1f} s CPU" if isinstance(cpu, (int, float)) else ""),
            (
                "CPU time unknown"
                + (f" (at least {lb:,.1f} s, sampled)" if isinstance(lb, (int, float)) else "")
            )
            if r["interruption"] == "crashed" and not isinstance(cpu, (int, float))
            else "",
        ]
        cost_s = "; ".join(c for c in cost if c)
        if r["interruption"] == "crashed":
            why = f"crashed{': ' + str(r['reason']) if r.get('reason') else ''}"
        elif stopped:
            sigs = r.get("signals") or []
            why = (
                "stopped by the operator ("
                + (", then ".join(sigs) if sigs else "no signal recorded")
                + "); the stop spent no retry"
            )
        else:
            why = (
                "started, and no end was ever recorded: the launch was interrupted (power loss, "
                "a kill, an out-of-memory kill) or was still running when this report was built"
            )
        items.append(
            f"<li>{escape(mode)} step <strong>{escape(str(r.get('name', '?')))}</strong>, "
            f"started {escape(str(when))}{escape(pid)}"
            f"{' (' + escape(earlier) + ')' if earlier else ''}: {escape(why)}"
            f"{'; measured before it ended: ' + escape(cost_s) if cost_s else ''}.</li>"
        )
    return "".join(items)


def launch_cpu_s(r: Mapping) -> float | None:
    """A launch's recorded CPU seconds, or for one an operator's stop ended (whose killed
    processes' time is partly missing) the larger of that and every sampled lower bound its
    row or attempts hold; None when neither is recorded."""
    vals = [r.get("cpu_s")]
    if operator_stop(r) is not None:
        vals.append(r.get("cpu_s_sampled_lower_bound"))
        tries = [a for a in r.get("attempts") or [] if isinstance(a, Mapping)]
        if tries:
            per = [
                max(
                    (
                        v
                        for v in (a.get("cpu_s"), a.get("cpu_s_sampled_lower_bound"))
                        if isinstance(v, (int, float))
                    ),
                    default=None,
                )
                for a in tries
            ]
            if all(v is not None for v in per):
                vals.append(sum(per))  # type: ignore[arg-type]
    nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return max(nums) if nums else None


# The releasable side records of lines a crash cut short (launch.keep_torn and oal-mission's
# keep_torn; entry 144). F's unsealing log keeps its own, held back with the sealed files.
TORN_RECORDS = (
    "steps.jsonl.torn",
    "steps-dev.jsonl.torn",
    "e/eval/invocations.jsonl.torn",
    "e/eval/batches.jsonl.torn",
    "e/dev/invocations.jsonl.torn",
    "e/dev/batches.jsonl.torn",
)


def torn_lines(runs: Path) -> list[tuple[str, int]]:
    """Each side record of cut lines kept under ``runs`` with how many it holds."""
    out = []
    for rel in TORN_RECORDS:
        path = runs / rel
        if path.is_file():
            n = sum(1 for x in path.read_bytes().splitlines() if x.strip())
            out.append((rel, n))
    return out


def _torn_html(runs: Path) -> str:
    kept = torn_lines(runs)
    if not kept:
        return (
            "<h3>Cut lines kept</h3><p>None: no record holds a final line cut short by a crash.</p>"
        )
    return (
        "<h3>Cut lines kept</h3><p>Final lines a crash cut short, each kept with the time and "
        "its byte offset in an append-only side record before it was removed, so that no new "
        "line was glued onto it (entry 144). They are kept for audit and read as no record: "
        + "; ".join(
            f"runs/program/{escape(rel)}, {n:,} line{'s' if n != 1 else ''}" for rel, n in kept
        )
        + ".</p>"
    )


def _plan_order(ctx: Mapping) -> list[str]:
    order = list((ctx.get("plan") or {}).get("order") or [])
    return order + [x for x in LETTERS if x not in order]


def _step_threads(rows: Sequence[Mapping], letter: str) -> int | None:
    for r in reversed(rows):
        same = str(r.get("name", "")).split("@")[0] == letter
        if same and not _is_start(r) and isinstance(r.get("threads"), int):
            return r["threads"]
    return None


def _evidence_of_cost(c: Mapping, split: str) -> str:
    label = str(c.get("label", "")).lower()
    if "project" in label:
        return "projected"
    return "development" if split == "dev" else "measured"


def c_stage_origins(a: Mapping) -> list[list[str]]:
    """Where each of C's measured stages comes from: measured in the invocation that wrote the
    analysis, or reused from an earlier one (a resume), whose wall time is that invocation's
    (or not recorded). Invocation ids are shown when the analysis records them."""
    t = a.get("timings_measured") or {}
    out = []
    for key, label in (
        ("pair_rows", "demonstration pair rows"),
        ("fitting_inputs", "fitting inputs"),
        ("training", "training"),
        ("thresholds", "threshold selection"),
        ("check8_learner", "learner check 8"),
        ("evaluation", "evaluation episodes"),
    ):
        st = t.get(key)
        if not isinstance(st, Mapping):
            continue
        wall = st.get("stage_wall_s")
        wall_s = f"{wall:,.1f} s" if isinstance(wall, (int, float)) else "not recorded"
        models = [m for m in st.get("models") or [] if isinstance(m, Mapping)]
        if models:
            reused = sum(1 for m in models if m.get("resumed"))
            origin = (
                f"{len(models) - reused} of {len(models)} models trained in this invocation, "
                f"{reused} reused from an earlier one (their wall times are that invocation's)"
                if reused
                else f"all {len(models)} models trained in this invocation"
            )
        elif st.get("resumed"):
            pw = st.get("process_wall_s")
            origin = "reused from an earlier invocation" + (
                " (no process time recorded here)" if pw in (0, 0.0, None) else ""
            )
        else:
            origin = "measured in this invocation"
        inv = st.get("invocation") or st.get("invocation_id")
        if inv:
            origin += f" (invocation {inv})"
        out.append([label, wall_s, origin])
    return out


def e_unended_invocations(runs: Path, mode: str) -> list[str]:
    """``oal-mission`` invocations of E's run that recorded a start and never an end (killed),
    one sentence each, from ``e/<mode>/invocations.jsonl``."""
    path = runs / "e" / mode / "invocations.jsonl"
    if not path.exists():
        return []
    rows = read_rows(path)
    ended = {r.get("invocation") for r in rows if r.get("event") == "end"}
    out = []
    for r in rows:
        if r.get("event") != "start" or r.get("invocation") in ended:
            continue
        t = r.get("started_unix_s")
        when = (
            datetime.fromtimestamp(float(t), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            if isinstance(t, (int, float))
            else "?"
        )
        out.append(
            f"E's {'held-out' if mode == 'eval' else 'development'} run: the oal-mission "
            f"invocation started {when} (pid {r.get('pid', '?')}) to run "
            f"{r.get('arms_to_run', '?')} arms, with {r.get('arms_done', '?')} already done, "
            "recorded no end: it was killed, and its cost is in no record"
        )
    return out


_NUMBER_WORDS = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")


def _count_words(n: int) -> str:
    return _NUMBER_WORDS[n] if 0 <= n < len(_NUMBER_WORDS) else f"{n:,}"


def _step_label(name: str) -> str:
    base = str(name).split("@")[0]
    return base.upper() if base in LETTERS else base


def integrity_sentences(runs: Path) -> list[str]:
    """The opening's run-integrity line: per run kind, how many launches were interrupted, of
    which steps, and whether a later launch of the same step ended normally (resumed). Empty when
    none was interrupted."""
    out = []
    for mode in SPLITS:
        rows = launch_records(runs, mode)
        gone = interrupted_launches(rows)
        if not gone:
            continue
        last: dict[str, Mapping] = {}
        for r in rows:
            if not _is_start(r):
                last[str(r.get("name", ""))] = r

        def resumed(g: Mapping, last: Mapping[str, Mapping] = last) -> bool:
            # The step's last recorded end, after the interruption, is a normal one.
            e = last.get(str(g.get("name", ""))) or {}
            return str(e.get("status", "")).lower() != "crashed" and (
                e.get("exit") == 0 or str(e.get("status", "")).lower() == "done"
            )

        kind = "held-out" if mode == "eval" else "development"
        names = list(dict.fromkeys(_step_label(str(g.get("name", "?"))) for g in gone))
        n = len(gone)
        back = [g for g in gone if resumed(g)]
        what = (
            "and resumed"
            if len(back) == n
            else ("and not resumed" if not back else f"; {len(back)} of them resumed")
        )
        out.append(
            f"{_count_words(n)} {kind} launch{'es' if n != 1 else ''} ({_and(names)}) "
            f"{'were' if n != 1 else 'was'} interrupted ({_interruption_kinds(gone)}) "
            f"{what}".replace(" ;", ";")
        )
    return out


def _interruption_kinds(gone: Sequence[Mapping]) -> str:
    """Which interrupted launches the operator stopped (with the signals), which crashed and
    which have no end recorded, by step: "stopped by the operator: A by SIGTERM; crashed: F"."""

    def times(labels: Sequence[str]) -> str:
        counts = dict.fromkeys(labels, 0)
        for x in labels:
            counts[x] += 1
        return _and([x if k == 1 else f"{x} {k} times" for x, k in counts.items()])

    def label(g: Mapping) -> str:
        return _step_label(str(g.get("name", "?")))

    stops = [
        f"{label(g)} by {' then '.join(g.get('signals') or []) or 'an unrecorded signal'}"
        for g in gone
        if g.get("interruption") == "stopped"
    ]
    parts = [f"stopped by the operator: {times(stops)}"] if stops else []
    crashed = [label(g) for g in gone if g.get("interruption") == "crashed"]
    if crashed:
        parts.append(f"crashed: {times(crashed)}")
    open_ = [label(g) for g in gone if g.get("interruption") not in ("stopped", "crashed")]
    if open_:
        parts.append(f"no end recorded: {times(open_)}")
    return "; ".join(parts)


def unlogged_resumes(runs: Path) -> list[str]:
    """Resume evidence the step log does not explain: a C analysis that reused models or stages
    from an earlier invocation while no interrupted C launch is logged for that run. One sentence
    per run."""
    out = []
    for mode in SPLITS:
        a = _json(runs / "c" / mode / "analysis.json") or {}
        t = a.get("timings_measured") or {}
        models = stages = 0
        for st in t.values():
            if not isinstance(st, Mapping):
                continue
            ms = [m for m in st.get("models") or [] if isinstance(m, Mapping)]
            models += sum(1 for m in ms if m.get("resumed"))
            if not ms and st.get("resumed"):
                stages += 1
        if not models and not stages:
            continue
        logged = [
            r
            for r in interrupted_launches(launch_records(runs, mode))
            if str(r.get("name", "")).split("@")[0] == "c"
        ]
        if logged:
            continue
        what = ", ".join(
            x
            for x in (
                f"{models} model{'s' if models != 1 else ''} reused" if models else "",
                f"{stages} stage{'s' if stages != 1 else ''} reused" if stages else "",
            )
            if x
        )
        run = "held-out" if mode == "eval" else "development"
        out.append(
            f"No interrupted launch is logged, but C's {run} run resumed work from an earlier "
            f"unlogged launch ({what})"
        )
    for mode in SPLITS:
        logged = [
            r
            for r in interrupted_launches(launch_records(runs, mode))
            if str(r.get("name", "")).split("@")[0] == "e"
        ]
        if not logged:
            out += [
                "No interrupted launch is logged, but " + x
                for x in e_unended_invocations(runs, mode)
            ]
    return out


def _engineering(sections: Sequence[Section], ctx: Mapping, runs: Path) -> str:
    steps = {mode: launch_records(runs, mode) for mode in SPLITS}
    rows = []
    for letter in _plan_order(ctx):
        study = study_for(letter)
        if not hasattr(study, "cost"):
            continue
        for split in SPLITS:
            c = study.cost(runs / letter / split)
            if not c:
                continue
            spu = c["seconds_per_unit"]
            per = f"{spu:,.1f} s" if spu >= 1 else f"{spu * 1000:,.2f} ms"
            clock = {"worker": "worker time"}.get(str(c.get("clock")), c.get("clock", "CPU"))
            threads = c.get("threads") or _step_threads(steps[split], letter)
            context = [f"{threads} threads" if threads else "threads not recorded"]
            if c.get("peak_rss_mib"):
                context.append(f"peak RSS {c['peak_rss_mib']:,.0f} MiB (largest single process)")
            label = str(c.get("label") or "")
            if (
                label
                and not label.startswith(("measured (this machine", "measured"))
                or ("project" in label or "calibration" in label)
            ):
                context.append(label)
            if c.get("fixed_cpu_s") is not None:
                context.append(f"plus {float(c['fixed_cpu_s']):,.1f} s fixed CPU per run")
            if c.get("fixed_serial_s") is not None:
                context.append(
                    f"plus {float(c['fixed_serial_s']):,.1f} s fixed serial wall per run, which no "
                    "tier or thread count shortens"
                )
            if c.get("covers"):
                context.append(str(c["covers"]))
            rows.append(
                [
                    f"Experiment {letter.upper()} ({'held-out' if split == 'eval' else 'development'} run)",
                    f"{per} {clock} per {c['unit']}",
                    _ev(_evidence_of_cost(c, split)),
                    "; ".join(context),
                ]
            )
    a_cost = ((_json(runs / "a" / "dev" / "analysis" / "summary.json") or {}).get("cost")) or {}
    if a_cost.get("wall_s") or a_cost.get("worker_seconds"):
        # Ruling I: scored rows and engine runs (executed twins and baselines) are distinct.
        spent = (
            f"{a_cost['wall_s']:.1f} s wall"
            if a_cost.get("wall_s")
            else f"{a_cost['worker_seconds']:.1f} worker-seconds"
        )
        rows.append(
            [
                "Experiment A sweep (development run)",
                f"{spent} for {a_cost.get('rows', 0):,} scored rows",
                _ev("development"),
                (
                    f"{a_cost.get('engine_runs', 0):,} engine runs (executed twins and "
                    "baselines included; not a row count)"
                ),
            ]
        )
    b_t = (
        (_json(runs / "b" / "dev" / "report" / "summary.json") or {}).get("throughput_measured")
    ) or {}
    if b_t.get("wall_s"):
        rows.append(
            [
                "Experiment B sweep (development run)",
                f"{b_t['wall_s']:.2f} s wall for {b_t.get('episodes', 0):,} episodes",
                _ev("development"),
                f"{b_t.get('episodes_per_wall_s', 0):,.0f} episodes per wall second",
            ]
        )
    proj = (((_json(runs / "e" / "dev" / "analysis.json") or {}).get("cost")) or {}).get(
        "projection"
    ) or {}
    if proj.get("wall_minutes_ideal"):
        w = proj["wall_minutes_ideal"]
        rows.append(
            [
                "Experiment E full held-out run (projected from the development run)",
                f"{proj.get('core_minutes', 0):,.0f} core-minutes",
                _ev("projected"),
                "; ".join(f"{k} threads {v:,.0f} min ideal" for k, v in sorted(w.items())),
            ]
        )
    order = {x: i for i, x in enumerate(["gates", *_plan_order(ctx)])}
    ceiling = _thread_ceiling(ctx.get("plan") or {})
    launches = []
    for mode in SPLITS:
        ends = [r for r in steps[mode] if not _is_start(r)]
        ends.sort(key=lambda r: order.get(str(r.get("name", "")).split("@")[0], len(order)))
        freeze = (ctx.get("freeze") if mode == "eval" else ctx.get("freeze_dev")) or {}
        for step in ends:
            if step.get("name") != ADMISSION_STEP:
                launches.append(_launch_row(step, mode, ceiling, freeze))
    parts = ["<section id=engineering><h2>Engineering measurements</h2>"]
    parts.append(
        "<p>On this machine, at the commits named in each run's own record. Each row carries "
        f"its label: {_ev('measured')} on a held-out run or a run_all launch, "
        f"{_ev('development')} measured on a development run, {_ev('projected')} arithmetic "
        "from measured costs, not a measurement. Host timings describe the machine under its "
        "load at the time; they are not policy costs and support no policy comparison. No "
        "geometry measurements are recorded in the run directories (amendment 9 would place any "
        "here, and nowhere else).</p>"
    )
    if rows:
        th = "".join(f"<th scope=col>{h}</th>" for h in ("what", "value", "label", "context"))
        body = "".join(
            "<tr>"
            + "".join(f"<td>{c if i == 2 else escape(str(c))}</td>" for i, c in enumerate(r))
            + "</tr>"
            for r in rows
        )
        parts.append(
            "<h3>Cost per unit</h3>"
            f"<div class=table-wrap><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody>"
            "</table></div>"
        )
    parts.append(
        str(_said("The resource evidence", lambda: resource_evidence_html(runs), _undrawn_p))
    )
    if launches:
        heads = (
            "launch",
            "wall (s)",
            "CPU (s)",
            "peak memory (MiB)",
            "threads requested",
            "configured sum (plan's count)",
            "peak threads",
            "exit",
            "label",
            "notes",
        )
        th = "".join(
            f"<th scope=col{' class=num' if 1 <= i <= 6 else ''}>{h}</th>"
            for i, h in enumerate(heads)
        )
        body = "".join(
            "<tr>"
            + "".join(
                f"<td{' class=num' if 1 <= i <= 6 else ''}>{c if i == 8 else escape(str(c))}</td>"
                for i, c in enumerate(r)
            )
            + "</tr>"
            for r in launches
        )
        over = _thread_exceptions(ctx.get("plan") or {}, steps["eval"])
        sums = literal_thread_sums(steps["eval"] or steps["dev"])
        marked = any(str(r[6]).endswith("*") for r in launches)
        note = thread_note(ceiling, over, sums)
        parts.append(
            "<h3>run_all launches</h3><p class=notes>Every launch the step records hold, with "
            f"its own measurements (ruling G). {PEAK_MEMORY_NOTE} A launch of an earlier freeze "
            "is labelled as such in its notes.</p>"
            f"<div class=table-wrap><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody>"
            "</table></div>"
            + (
                f"<p class=notes>* {escape(note)}</p>"
                if marked
                else f"<p class=notes>{escape(note)}</p>"
            )
        )
    if not rows and not launches:
        parts.append("<p>No measurements recorded.</p>")
    gone = {mode: interrupted_launches(steps[mode]) for mode in SPLITS}
    parts.append("<h3>Interrupted launches</h3>")
    if any(gone.values()):
        parts.append(
            "<p>These launches did not end normally: the operator stopped them, or they "
            "crashed. A crashed launch's cost is missing from, or only partly in, the rows "
            "above; a stopped launch's CPU time is a lower bound. The run-integrity line says "
            "whether each step was resumed.</p><ul>"
            + "".join(
                _interrupted_html(
                    gone[m],
                    "held-out" if m == "eval" else "development",
                    (ctx.get("freeze") if m == "eval" else ctx.get("freeze_dev")) or {},
                )
                for m in SPLITS
            )
            + "</ul>"
        )
    else:
        parts.append(
            "<p>None logged: every launch in the step records has an end. (Records written "
            "before launches logged their start cannot show a launch that was killed outright.)"
            "</p>"
        )
    parts.append(_torn_html(runs))
    notes = unlogged_resumes(runs)
    for note in notes:
        parts.append(f"<p><strong>{escape(note, quote=False)}.</strong></p>")
    for mode in SPLITS:
        for note in e_unended_invocations(runs, mode):
            if not any(note in n for n in notes):
                parts.append(f"<p>{escape(note, quote=False)}.</p>")
    for split in SPLITS:
        a = _json(runs / "c" / split / "analysis.json") or {}
        origin = c_stage_origins(a)
        if origin:
            parts.append(
                f"<h3>Experiment C ({'held-out' if split == 'eval' else 'development'} run): "
                "where each stage was measured</h3><p class=notes>A stage reused from an "
                "earlier invocation carries that invocation's time and host load. C projects "
                "its cost only from stages measured in one invocation; after a resume that "
                "reused another invocation's stage there is no projection.</p>"
                "<div class=table-wrap>"
                + _table(("stage", "wall time", "measured in"), origin, numeric={1})
                + "</div>"
            )
    plan = ctx.get("plan")
    if plan:
        pmode = "eval" if plan.get("mode") == "eval" else "dev"
        measured_min: dict[str, float] = {}
        pfreeze = (ctx.get("freeze") if pmode == "eval" else ctx.get("freeze_dev")) or {}
        for r in steps[pmode]:
            name = str(r.get("name", "")).split("@")[0]
            if launch_freeze_note(r, pfreeze):
                continue  # a launch of an earlier freeze is not this plan's cost
            if not _is_start(r) and isinstance(r.get("wall_s"), (int, float)):
                measured_min[name] = measured_min.get(name, 0.0) + r["wall_s"] / 60
        prow = [
            [
                e.upper(),
                p.get("tier", ""),
                p.get("threads", ""),
                "not measured"
                if p.get("projected_minutes") is None
                else p.get("projected_minutes"),
                f"{measured_min[e]:.2f}" if e in measured_min else "not run",
                p.get("reason", ""),
            ]
            for e, p in sorted(
                (plan.get("experiments") or {}).items(),
                key=lambda kv: _plan_order(ctx).index(kv[0]) if kv[0] in LETTERS else 99,
            )
        ]
        plan_note = _plan_outcome(plan, measured_min)
        parts.append(
            "<h3>Run plan</h3>"
            "<p class=notes>"
            + (f"{escape(str(plan['mode']))} plan" if plan.get("mode") else "Plan")
            + " written"
            + (f" {escape(str(plan['created_utc']))}" if plan.get("created_utc") else "")
            + ", "
            + (
                "uncapped and sequential at full allocation (ruling G), "
                if plan.get("uncapped")
                else f"budget {escape(str(plan['budget_minutes']))} minutes, "
                if plan.get("budget_minutes")
                else "no budget, "
            )
            + (
                f"{escape(str(plan['workers']))} threads"
                if plan.get("workers")
                else "threads not recorded"
            )
            + (f" ({escape(_thread_exceptions(plan))})" if _thread_exceptions(plan) else "")
            + ". Written before any held-out row; projections ("
            + _ev("projected")
            + ") are from measured development throughput with 20% headroom. A "
            "bounded contingency, if any, is recorded separately with its constraint.</p>"
            "<div class=table-wrap>"
            + _table(
                ("exp", "tier", "threads", "projected (min)", "measured (min)", "reason"),
                prow,
                numeric={2, 3, 4},
            )
            + "</div>"
            + (f"<p class=notes>{escape(plan_note)}</p>" if plan_note else "")
        )
    parts.append("</section>")
    return "".join(parts)


def _launch_started(step: Mapping) -> str:
    att = [a for a in step.get("attempts") or [] if isinstance(a, Mapping)]
    return str(step.get("started_utc") or (att[0].get("started_utc") if att else "") or "")


def launch_freeze_note(step: Mapping, freeze: Mapping) -> str:
    """Whether a launch belongs to an earlier freeze than the one this report reads: bound to
    another fingerprint, or started before this freeze was written."""
    if not freeze:
        return ""
    fp = step.get("freeze_fingerprint")
    if fp and fp != freeze.get("fingerprint"):
        return f"earlier freeze (fingerprint {str(fp)[:12]}), not this run"
    started, made = _launch_started(step), str(freeze.get("created_utc") or "")
    if not fp and started and made and started < made:
        return f"earlier freeze: started {started}, before this freeze ({made})"
    return ""


ADMISSION_STEP = "c-admission"  # run_all.sh's line for C's admission on F's corpus (dep_ok)
NOT_STARTED = ("not run", "skipped")  # a launch line for a step that ran no command


def this_freeze_lines(rows: Sequence[Mapping], freeze: Mapping | None) -> list[Mapping]:
    """The ended lines of the step records that belong to ``freeze``: every line of an earlier
    freeze (:func:`launch_freeze_note`) and every start row left out."""
    return [r for r in rows if not _is_start(r) and not launch_freeze_note(r, freeze or {})]


def _last_by_step(rows: Sequence[Mapping]) -> dict[str, Mapping]:
    last: dict[str, Mapping] = {}
    for r in rows:
        last[str(r.get("name", "?"))] = r
    return last


def retries_spent(rows: Sequence[Mapping], name: str, freeze: Mapping | None) -> str:
    """Why the frozen work of step ``name`` stays incomplete because its retries are spent: the
    launcher's "not run" line under this freeze (``launch.refusal``: the first attempt and its
    two retries are used, so no further attempt starts), or "" when there is none, or when a
    later line of the same step under this freeze ended otherwise."""
    mine = [r for r in this_freeze_lines(rows, freeze) if r.get("name") == name]
    last = mine[-1] if mine else {}
    spent = last.get("retries_spent")
    if (
        last.get("status") == "not run"
        and last.get("classification") == "refused"
        and isinstance(spent, int)
        and spent > 2
    ):
        kinds = _attempt_kinds(rows, name, freeze)
        return (
            f"its retries are spent: {spent} attempts are recorded"
            + (f" ({kinds})" if kinds else "")
            + ", the first and its two retries (ruling G), so no further attempt starts under "
            "this freeze"
        )
    return ""


def _attempt_kinds(rows: Sequence[Mapping], name: str, freeze: Mapping | None) -> str:
    """How the attempts of step ``name`` under this freeze ended that spent a retry: "3
    crashed", "1 infrastructure failure and 2 crashed"."""
    counts: dict[str, int] = {}
    for r in this_freeze_lines(rows, freeze):
        if r.get("name") != name:
            continue
        tries = [a for a in r.get("attempts") or [] if isinstance(a, Mapping)]
        kinds = [str(a.get("classification")) for a in tries]
        if "attempts" not in r and r.get("status") == "crashed":
            kinds = ["crashed"]
        for k in kinds:
            if k in ("infrastructure failure", "crashed"):
                counts[k] = counts.get(k, 0) + 1
    if not counts:
        return ""
    return _and([f"{n} {k}{'s' if k != 'crashed' and n != 1 else ''}" for k, n in counts.items()])


def not_started_launches(rows: Sequence[Mapping], freeze: Mapping | None) -> list[Mapping]:
    """Each step whose last line under this freeze ran no command (not run or skipped), with
    the reason the line gives; C's admission line has its own table."""
    last = _last_by_step(this_freeze_lines(rows, freeze))
    return [
        r
        for n, r in last.items()
        if n != ADMISSION_STEP and str(r.get("status", "")) in NOT_STARTED
    ]


def _step_name(name: str) -> str:
    base = name.split("@")[0]
    return f"Experiment {base.upper()}" if base in LETTERS else f"the {base} step"


def c_admission_rows(runs: Path, rows: Sequence[Mapping], freeze: Mapping | None) -> list[list]:
    """run_all.sh's C admission lines (``dep_ok``: F did not end done, so F's own record
    f/<mode>/c_admission.json decided whether its corpus admits C) as table cells: when, the
    decision, F's audit, the failing properties by name, the rental's state and the record's
    SHA-256, with whether the record on disk is still the one the line recorded. A line of an
    earlier freeze is labelled with its fingerprint."""
    out = []
    for r in rows:
        if _is_start(r) or r.get("name") != ADMISSION_STEP:
            continue
        doc = r.get("admission") if isinstance(r.get("admission"), Mapping) else {}
        rental = doc.get("rental") if isinstance(doc.get("rental"), Mapping) else {}
        problems = [str(x) for x in doc.get("problems") or []]
        want = r.get("admission_record_sha256")
        path = r.get("admission_record")
        on_disk = ""
        if isinstance(want, str):
            rel = Path(str(path or "")).name
            mode = "eval" if "/eval/" in str(path or "") else "dev"
            got = runs / "f" / mode / rel
            on_disk = (
                "the record on disk is the one recorded"
                if got.is_file() and sha256_file(got) == want
                else "the record on disk differs from the one recorded, or is gone"
            )
        notes = [
            launch_freeze_note(r, freeze or {}),
            str(r.get("admission_problem") or ""),
            on_disk,
        ]
        out.append(
            [
                str(r.get("utc") or "not recorded"),
                "admitted" if r.get("status") == "admitted" else "not admitted",
                "not recorded"
                if doc.get("audit_passed") is None
                else ("passed" if doc.get("audit_passed") else "failed"),
                "; ".join(problems) if problems else ("none" if doc else "not recorded"),
                (
                    f"{rental.get('decision', 'not recorded')}; exact-resume dry run "
                    f"{rental.get('dryrun') or 'not recorded'}"
                )
                if rental
                else "not recorded",
                str(want)[:16] if isinstance(want, str) else "no record",
                "; ".join(x for x in notes if x),
            ]
        )
    return out


def c_admission_html(runs: Path, ctx: Mapping) -> str:
    """C's admission on F's corpus (ruling C: a failed rental gate alone leaves a valid full
    corpus usable for C): every admission line of the held-out step records, else what F's
    own record f/eval/c_admission.json says, else that no check is recorded."""
    rows = c_admission_rows(runs, launch_records(runs, "eval"), ctx.get("freeze"))
    intro = (
        "<h3>C's admission on F's corpus</h3><p class=notes>When Experiment F does not end "
        "done under this freeze, run_all.sh asks F's production corpus whether it admits "
        "Experiment C (python -m oal.program.f_corpus c-admission). The decision rests on F's "
        "audit, its corpus checks and the two exports C reads; a failed check of the language-"
        "model rental alone leaves the rental no-go and C admitted. Properties are named, "
        "never a value. The record is runs/program/f/eval/c_admission.json.</p>"
    )
    if rows:
        return (
            intro
            + "<div class=table-wrap>"
            + _table(
                (
                    "checked (UTC)",
                    "C",
                    "F's audit",
                    "failing properties",
                    "rental",
                    "record SHA-256",
                    "notes",
                ),
                rows,
            )
            + "</div>"
        )
    doc = _json(runs / "f" / "eval" / "c_admission.json")
    if isinstance(doc, Mapping) and doc.get("schema") == "oal.f.c_admission/1":
        problems = "; ".join(str(x) for x in doc.get("problems") or []) or "none"
        return intro + (
            f"<p>F's record says C is {'admitted' if doc.get('c_admitted') else 'not admitted'} "
            f"(failing properties: {escape(problems)}), but no admission line of run_all.sh "
            "records it.</p>"
        )
    return intro + (
        "<p>No admission check is recorded: run_all.sh checks F's corpus only when F did not "
        "end done under this freeze.</p>"
    )


def earlier_freezes_text(freeze: Mapping | None) -> list[str]:
    """The earlier evaluation freezes this freeze record lists
    (``freeze.earlier_evaluation_freezes``), one sentence each: fingerprint, commit, what its
    entry gates came to, the studies it started and the kind of restart."""
    out = []
    for e in (freeze or {}).get("earlier_evaluation_freezes") or []:
        if not isinstance(e, Mapping):
            continue
        rev = str(e.get("git_revision") or "")
        started = [
            str(x).upper() if x in LETTERS else str(x) for x in e.get("studies_started") or []
        ]
        out.append(
            f"Earlier evaluation freeze {str(e.get('fingerprint') or '?')[:16]}"
            + (f" (commit {rev[:12]})" if rev else "")
            + f": entry gates {e.get('gates') or 'not recorded'}"
            + (f"; studies started {', '.join(started)}" if started else "; no study started")
            + f"; this run is {e.get('disclosure') or 'a new freeze of the same runs directory'}"
        )
    return out


def _plural(n: object, what: str) -> str:
    return f"{n} {what}{'s' if n != 1 else ''}" if isinstance(n, int) and n else ""


def _over_plan(text: str) -> str:
    """The launch record's long over-plan sentence, short: the thread note says what a sampled
    peak counts once, above the table."""
    m = re.search(r"plan's (\d+) configured threads", text)
    return f"peak above the plan's {m.group(1)} configured threads" if m else text


# Where a launch's peak memory comes from (_launch_row): the larger of wait4's ru_maxrss (the
# largest single process among the launched one and the descendants it reaped) and the peak
# sampled over its process tree, which can differ in either direction.
PEAK_MEMORY_NOTE = (
    "Peak memory is the larger of two measurements: the largest single process's peak, as the "
    "kernel reports it when the launch ends (ru_maxrss), and the peak sampled over the whole "
    "process tree; a single process's only where no tree sample was recorded."
)


def _launch_row(step: Mapping, mode: str, ceiling: int, freeze: Mapping) -> list:
    """One run_all launch as table cells: wall, CPU, peak memory, threads, exit, label and
    notes (ruling G: actual threads, CPU, peak memory, failures and restarts of every launch)."""
    tree = step.get("peak_rss_mib_tree_sampled")
    proc = step.get("peak_rss_mib_process")
    mems = [x for x in (tree, proc) if isinstance(x, (int, float))]
    peak = step.get("peak_threads_sampled")
    marked = isinstance(peak, int) and peak > ceiling  # the footnote under the table explains it
    notes = [
        launch_freeze_note(step, freeze),
        "memory of one process only" if tree is None and proc is not None else "",
        _plural(step.get("restarts"), "restart"),
        _plural(len(step.get("failures") or []), "failure"),
        str(step.get("status") or "") + (f": {step['reason']}" if step.get("reason") else "")
        if step.get("status") not in (None, "done", "crashed")
        else "",
        f"ran tier {step['tier']}, planned {step['tier_planned']}"
        if step.get("tier_planned") not in (None, step.get("tier"))
        else "",
        "" if marked else _over_plan(str(step.get("threads_over_plan") or "")),
    ]

    def num(v: object, fmt: str = "{:,.1f}") -> str:
        return fmt.format(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else ""

    return [
        f"run_all {'' if mode == 'eval' else 'development '}step {step.get('name')}",
        # reconcile records a launch killed before its first heartbeat with wall time None
        num(step.get("wall_s")) or "not recorded",
        # A launch the operator stopped: its killed processes' CPU time is partly missing.
        f"at least {launch_cpu_s(step):,.1f}"
        if operator_stop(step) is not None and launch_cpu_s(step) is not None
        else num(step.get("cpu_s")),
        num(max(mems), "{:,.0f}") if mems else "",
        num(step.get("threads"), "{:,}"),
        # The sum of the study's configured pools that entry 123 counts; the entry gates run
        # the software test suite and have none.
        "none"
        if str(step.get("name", "")).split("@")[0] == "gates"
        else num(step.get("thread_total"), "{:,}") or "not recorded",
        f"{peak}*" if marked else (str(peak) if isinstance(peak, int) else "not sampled"),
        "crashed (no exit recorded)"
        if step.get("status") == "crashed"
        else str(step.get("exit", "")),
        _ev("measured" if mode == "eval" else "development"),
        "; ".join(x for x in notes if x),
    ]


def _plan_outcome(plan: Mapping, measured_min: Mapping[str, float]) -> str:
    """How the projections fared, from the step log: steps that overran their projection, and
    steps far under it, with the cost each projection was priced from."""
    over, under = [], []
    for e, p in (plan.get("experiments") or {}).items():
        proj = p.get("projected_minutes")
        if not isinstance(proj, (int, float)) or e not in measured_min or proj <= 0:
            continue
        m = measured_min[e]
        if m > proj:
            over.append(f"{e.upper()} ({m:.2f} against {proj:.2f})")
        elif m < 0.25 * proj:
            cost = (p.get("measured") or {}).get("cpu_s_per_unit")
            why = (
                f"; it was priced at {cost:.3g} s per {p.get('unit', 'unit')} from the "
                "development run's own cost record"
                if isinstance(cost, (int, float))
                else ""
            )
            if e == "f":
                why += (
                    ", which for F is the wall time of the whole development corpus build, "
                    "read by the plan as CPU seconds per corpus decision, so F's projection "
                    "is not a cost estimate"
                )
            under.append(f"{e.upper()} took {m / proj:.0%} of its projection{why}")
    parts = []
    if over:
        parts.append(
            "Measured minutes exceeded the projection, despite its 20% headroom, for "
            + ", ".join(over)
        )
    parts += under
    return ". ".join(parts) + "." if parts else ""


THREAD_CEILING = 20  # ruling G: the total thread ceiling, native and math pools included


# Which results the gate's determinism tests show to be independent of the number of workers
# (each test runs one worker and several and compares the files written); C's judgment rows and
# D's trainers have no such test.
THREAD_DETERMINISM = (
    "The repository gate's determinism tests show that A's and B's rows, E's rows and F's corpus "
    "do not depend on the number of workers (oal sweep's one_and_many_workers_write_identical_"
    "files, oal gaps' one_and_many_workers_write_identical_files_and_a_rerun_resumes, "
    "oal-mission's rows_do_not_depend_on_the_worker_count_and_a_rerun_resumes and "
    "test_f_corpus's test_the_ledger_and_counts_do_not_depend_on_the_workers); no such test "
    "covers C's judgment rows or D's training."
)


# The configured threads of each study as entry 123 registers them (every pool of every process,
# idle or busy), for the layout the study ran with: ``(threads requested in its launch record,
# configured sum)``. Source: entry 187 (docs/amendments-after-run.md), established after the run
# by reading the code and by sampling development runs at the evaluation layouts. The plan's sums
# (``plan.thread_total``) left out the one-thread native pools of F's worker processes (up to two
# each) and pools the math libraries open themselves in C and D. A study launched with another
# layout has no established sum, and no compliance is claimed for it.
THREAD_SUMS_AFTER_RUN: dict[str, tuple[int, int]] = {
    "a": (20, 20),
    "b": (20, 20),
    "f": (20, 60),
    "e": (8, 8),
    "c": (12, 36),
    "d": (6, 31),
}
THREAD_SUMS_ENTRY = 187  # the post-run entry that records them


def literal_thread_sums(steps: Sequence[Mapping]) -> dict[str, int | None]:
    """Each study launched in ``steps``, in launch order, with its configured sum as entry 123
    registers it (:data:`THREAD_SUMS_AFTER_RUN`) when every launch of it ran the layout that sum
    was established for; None otherwise."""
    out: dict[str, int | None] = {}
    for r in steps:
        name = str(r.get("name", "")).split("@")[0]
        if _is_start(r) or name not in LETTERS:
            continue
        known = THREAD_SUMS_AFTER_RUN.get(name)
        got = known[1] if known and r.get("threads") == known[0] else None
        out[name] = got if out.get(name, got) == got else None
    return out


def _after_cite(n: int) -> str:
    """ " (entry N)" when the post-run supplement holds entry ``n``, else ""."""
    return f" (entry {n})" if any(str(e[0]) == str(n) for e in after_run_entries()) else ""


def thread_sums_statement(sums: Mapping[str, int | None], ceiling: int) -> str:
    """What the configured sums as entry 123 registers them say about the ceiling, per study
    (:func:`literal_thread_sums`): those above it, those within it, and those not established,
    for which no compliance is claimed. "" for no study."""
    over = [(x, n) for x, n in sums.items() if n is not None and n > ceiling]
    within = [(x, n) for x, n in sums.items() if n is not None and n <= ceiling]
    unknown = [x for x, n in sums.items() if n is None]
    parts = []
    if over:
        parts.append(
            "counted as entry 123 registers it, every pool included, idle or busy, the "
            "configured threads were "
            + _and([f"about {n} for {x.upper()}" for x, n in over])
            + f", above the {ceiling}-thread ceiling"
            + _after_cite(THREAD_SUMS_ENTRY)
        )
    if within:
        parts.append(
            ("counted the same way, " if not over else "")
            + _and([f"{n} for {x.upper()}" for x, n in within])
            + (" were" if len(within) > 1 else " was")
            + (" within it" if over else f" within the {ceiling}-thread ceiling")
        )
    if unknown:
        parts.append(
            "no such sum was established for "
            + _and([x.upper() for x in unknown])
            + ", so no compliance with the ceiling is claimed for "
            + ("it" if len(unknown) == 1 else "them")
        )
    return "; ".join(parts)


def thread_note(ceiling: int, over: str, sums: Mapping[str, int | None] | None = None) -> str:
    """What the registered thread ceiling counts (entry 123), what the plan's configured sums
    left out, each study's sum as entry 123 counts it (:func:`thread_sums_statement`, from
    ``sums``), what a sampled peak counts (the launch records' own explanation), given the
    plan's configured-sum exceptions (:func:`_thread_exceptions`, "" for none); then which
    results the determinism tests show to be independent of the number of workers. It claims
    compliance for no study whose sum was not established."""
    held = (
        f"The plan's configured sums exceeded it: {over.removeprefix('exceeded by ')}."
        if over
        else "The plan's configured sums stayed within it, but they left out pools that the "
        "native code and the math libraries open themselves, so they do not show that a study "
        "stayed within it."
    )
    statement = thread_sums_statement(sums or {}, ceiling)
    return (
        f"The registered ceiling (entry 123) counts configured threads: each study's pools, "
        f"worker processes and their native and math pools, idle or busy, sum to at most "
        f"{ceiling}; the configured sum column gives each launch's sum as the plan counted it. "
        f"{held} "
        + (f"{statement[:1].upper()}{statement[1:]}. " if statement else "")
        + "The entry gates run the software test suite and have no configured sum. Peak threads "
        "are sampled separately over the whole process tree, so they count every thread, the "
        "interpreters' own and idle pool threads included: a different measurement. "
        f"A peak above {ceiling} is marked *. " + THREAD_DETERMINISM
    )


def _thread_ceiling(plan: Mapping) -> int:
    v = plan.get("thread_ceiling")
    return int(v) if isinstance(v, int) else THREAD_CEILING


def thread_overruns(plan: Mapping, steps: Sequence[Mapping]) -> list[tuple[str, int]]:
    """Launches whose sampled peak thread count exceeds the ruling G ceiling, as ``(step,
    peak)``."""
    ceiling = _thread_ceiling(plan)
    out: dict[str, int] = {}
    for r in steps:
        peak = r.get("peak_threads_sampled")
        if isinstance(peak, int) and peak > ceiling and not _is_start(r):
            name = str(r.get("name", "?")).split("@")[0]
            out[name] = max(out.get(name, 0), peak)
    return sorted(out.items())


def _configured(r: Mapping) -> int | None:
    """A plan entry's or launch record's configured threads: the sum of its pools
    (``thread_total``, ruling G read literally) when stated, else its requested threads."""
    for k in ("thread_total", "threads"):
        if isinstance(r.get(k), int) and not isinstance(r.get(k), bool):
            return int(r[k])
    return None


def _thread_exceptions(plan: Mapping, steps: Sequence[Mapping] = ()) -> str:
    """Steps whose configured pools exceed the plan's thread cap, from the plan and from the
    launch records (every native and math pool counted, as ruling G reads literally)."""
    cap = plan.get("workers")
    if not isinstance(cap, int):
        return ""
    over: dict[str, int] = {}
    for x, p in (plan.get("experiments") or {}).items():
        n = _configured(p)
        if n is not None and n > cap and p.get("tier") not in ("omit", "not run"):
            over[x] = n
    for r in steps:
        name = str(r.get("name", "")).split("@")[0]
        n = _configured(r)
        if n is not None and n > cap and not _is_start(r):
            over[name] = max(over.get(name, 0), n)
    if not over:
        return ""
    return "exceeded by " + ", ".join(
        f"{x.upper() if x in LETTERS else x} with {n} configured threads"
        for x, n in sorted(over.items())
    )


# The decision records the protocol's section 12 points to, in order (entries 1-57, 58-75 and
# 76-104), archived with the freeze by oal.program.freeze.
DECISION_RECORDS = _freeze_mod.DECISION_RECORDS
# The registration and those records, which the freeze binds by SHA-256.
BOUND_RECORDS = _freeze_mod.BOUND_RECORDS
# Section numbers of the deviation entries, mapped to the experiment each one bears on.
_SECTION_EXPERIMENT = {"2": "A", "3": "B", "4": "C", "5": "D", "6": "E", "7": "F"}


def deviation_entries(root: Path = REPO) -> list[tuple[str, ...]]:
    """Every numbered deviation entry of the decision records, as ``(number, section, change,
    effect on claims, class, file)``, in entry order."""
    out = []
    for rel in DECISION_RECORDS:
        path = root / rel
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not re.match(r"^\|\s*\d+\s*\|", line):
                continue
            cells = _cells(line)
            if len(cells) >= 5:
                out.append((*cells[:5], rel))
    return sorted(out, key=lambda r: int(r[0]))


# The entries written after the registered run (187 onward), with the results known: a separate
# supplement to the deviation log, not one of the decision records the freeze binds. The report
# shows them in their own dated section after the log, never under the log's statement that
# every entry precedes every held-out result. A missing file means no such section.
AFTER_RUN_RECORD = "docs/amendments-after-run.md"


def after_run_entries(root: Path = REPO) -> list[tuple[str, ...]]:
    """Every numbered entry of the post-run supplement (:data:`AFTER_RUN_RECORD`), as
    ``(number, section, change, effect on claims, class, file)`` in entry order; [] when the
    file is missing."""
    path = root / AFTER_RUN_RECORD
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\|\s*\d+\s*\|", line):
            cells = _cells(line)
            if len(cells) >= 5:
                out.append((*cells[:5], AFTER_RUN_RECORD))
    return sorted(out, key=lambda r: int(r[0]))


def log_entries(root: Path = REPO) -> list[tuple[str, ...]]:
    """The resolver of "entry N" on the page: the frozen decision records' entries
    (:func:`deviation_entries`), then the post-run supplement's (:func:`after_run_entries`)."""
    return deviation_entries(root) + after_run_entries(root)


def entry_ref(n: int, entries: Sequence[Sequence[str]]) -> str:
    """``entry N`` as page HTML: a link to its row for an entry written after the run (the only
    rows with anchors), plain text for a frozen entry. Raises :class:`CitationError` when the
    log does not hold entry ``n``."""
    hit = next((e for e in entries if str(e[0]).strip() == str(n)), None)
    if hit is None:
        raise CitationError(f"the page cites deviation-log entry {n}, which is not in the log")
    if hit[-1] == AFTER_RUN_RECORD:
        return f"<a href='#entry-{n}'>entry {n}</a>"
    return f"entry {n}"


_CITED = re.compile(r"\b[Ee]ntr(?:y|ies) (\d+(?:(?:, | and | to |–| or )\d+)*)")


def cited_entries(html: str) -> list[int]:
    """Every deviation-log entry number the page cites as "entry N" or "entries N, M and K"
    (a range "N to M" by its two ends), in page order."""
    text = unescape(re.sub(r"<[^>]+>", " ", html))
    out: list[int] = []
    for m in _CITED.finditer(text):
        out += [int(x) for x in re.findall(r"\d+", m.group(1))]
    return list(dict.fromkeys(out))


def _entry_title(entry: Sequence[str]) -> str:
    """An entry's subject: the first sentence of its change cell, without its full stop."""
    return re.split(r"(?<=\.)\s", str(entry[2]).strip(), maxsplit=1)[0].rstrip(".")


def _entry_experiments(section: str) -> str:
    """The experiments an entry's section reference names. Only the top-level number counts:
    "§1.3" is section 1 (every experiment's rules), not section 3."""
    nums: set[int] = set()
    for first, last in re.findall(r"(\d+)(?:\.\d+)*(?:\s*–\s*(\d+)(?:\.\d+)*)?", section):
        nums.update(range(int(first), int(last or first) + 1))
    xs = sorted({_SECTION_EXPERIMENT[str(n)] for n in nums if str(n) in _SECTION_EXPERIMENT})
    return ", ".join(xs) or "all"


def decision_record_hashes(freeze: Mapping | None) -> dict[str, str | None]:
    """The SHA-256 the freeze archived for the registration and each decision record (None
    when it archived none), then any extra record it bound (``OAL_DECISION_RECORD:<name>``)."""
    fz = freeze or {}
    rec = fz.get("decision_records_sha256") or {}
    files = fz.get("frozen_files") or {}
    out = {rel: rec.get(rel) or files.get(rel) for rel in BOUND_RECORDS}
    out[_freeze_mod.REGISTRATION] = out[_freeze_mod.REGISTRATION] or fz.get("protocol_sha256")
    out.update({k: v for k, v in rec.items() if k not in out})
    return out


def decision_record_binding(freeze: Mapping | None) -> str:
    """What the freeze's one digest over its registration and decision records says."""
    fz = freeze or {}
    bound = fz.get("decision_record_sha256")
    rec = fz.get("decision_records_sha256") or {}
    if not bound:
        return (
            "This freeze binds no digest of the registration and its decision records "
            "(decision_record_sha256 is null): no text is shown as bound beyond the file "
            "hashes above."
        )
    if bound != _freeze_mod.decision_record_digest(rec):
        return (
            f"This freeze's digest of the registration and its decision records ({bound}) "
            "does not match the file hashes it archived: it is not read as a binding."
        )
    return (
        f"This freeze binds the registration and its {len(rec) - 1} decision records by one "
        f"digest inside its fingerprint: decision_record_sha256 {bound}, over the file hashes "
        "above."
    )


# The spellings of a home-directory path that the release check refuses in any published file
# (oal.program.f_seal.remaining), in words: entry 183 quotes them literally in its decision
# record, and the page gives them in words so the check can pass on the report itself. The
# checker is unchanged. Most specific first.
HOME_SPELLINGS_IN_WORDS: tuple[tuple[str, str], ...] = (
    (
        "a `<home>/` remainder or a path written from the home directory (`~/`, `$HOME/`)",
        (
            "a remainder of the home-directory placeholder (the word home in angle brackets, "
            "then a slash) or a path written from the home directory (tilde or HOME variable "
            "form)"
        ),
    ),
    ("`<home>/`", "the home-directory placeholder followed by a slash"),
    ("`${HOME}/`", "the HOME variable form"),
    ("`$HOME/`", "the HOME variable form"),
    ("`~/`", "the tilde form"),
)
HOME_SPELLINGS_NOTE = (
    "Entry 183's spellings of a home-directory path are given here in words: its decision "
    "record quotes them literally, and the release check refuses any published file that holds "
    "them, this report included."
)


def home_spellings_in_words(text: str) -> str:
    """``text`` with every home-directory spelling the release check refuses
    (:data:`HOME_SPELLINGS_IN_WORDS`) in words; anything else unchanged."""
    for literal, words in HOME_SPELLINGS_IN_WORDS:
        text = text.replace(literal, words)
    return text


# What the deviation log's "exp" column is: derived from the section references alone.
EXP_COLUMN_NOTE = (
    "The exp column is derived from each entry's section references alone (section 2 is A, 3 B, "
    "4 C, 5 D, 6 E, 7 F; an entry that names none of these shows all); an entry's text can "
    "concern another experiment as well."
)


def _deviation_section(log: DeviationLog, freeze: Mapping | None = None) -> str:
    parts = ["<section id=deviations><h2>Deviation log (protocol section 12)</h2>"]
    if log.preamble:
        parts.append(f"<p>{inline_md(log.preamble)}</p>")
    if log.rows:
        parts.append(
            "<div class=table-wrap><table><thead><tr>"
            + "".join(f"<th scope=col>{inline_md(h)}</th>" for h in log.header)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>" + "".join(f"<td>{inline_md(c)}</td>" for c in r) + "</tr>" for r in log.rows
            )
            + "</tbody></table></div>"
        )
    for p in log.paragraphs:
        parts.append(f"<p>{inline_md(p)}</p>")
    hashes = decision_record_hashes(freeze)
    rows = []
    for rel, archived in hashes.items():
        path = REPO / rel
        here = sha256_file(path) if rel in BOUND_RECORDS and path.exists() else None
        if archived is None:
            state = "not archived with this freeze"
        elif rel not in BOUND_RECORDS:
            state = "archived with this freeze; not a file of this repository, not compared"
        elif archived == here:
            state = "archived with this freeze; matches the file at the report's commit"
        else:
            state = "archived with this freeze, but the file at the report's commit differs"
        rows.append([rel, archived or "none", state])
    parts.append(
        "<h3>Registration, decision records and the freeze</h3><div class=table-wrap>"
        + _table(("decision record", "SHA-256 in the freeze", "state"), rows)
        + "</div>"
        + f"<p>{escape(decision_record_binding(freeze))}</p>"
    )
    entries = deviation_entries()
    if entries:
        body = [
            [n, _entry_experiments(sec), sec, change, effect, cls]
            for n, sec, change, effect, cls, _ in entries
        ]
        what = (
            f"All {len(entries)} deviation entries (number, experiment, protocol section, change "
            "and reason, effect on claims, class), from the decision records at the report's "
            "commit"
        )
        spelled = any(lit in r[3] for r in body for lit, _ in HOME_SPELLINGS_IN_WORDS)
        log = (
            "<p class=notes>Class: A amendment before evaluation, D disclosure, R reduced scope, "
            "F defect fixed before evaluation; † needed verification on the final build. Every "
            f"entry precedes every held-out result. {escape(EXP_COLUMN_NOTE)}"
            + (f" {escape(HOME_SPELLINGS_NOTE)}" if spelled else "")
            + "</p><div class=table-wrap>"
            + _table(
                ("#", "exp", "section", "change and reason", "effect on claims", "class"),
                [[inline_md_plain(home_spellings_in_words(c)) for c in r] for r in body],
            )
            + "</div>"
        )
        # Collapsed on screen. A printout or PDF carries the whole log open: the same table is
        # printed in place of the closed block, by the stylesheet alone (no script, any
        # browser), so an archived copy keeps every entry the text cites by number.
        parts.append(f"<details class=entries><summary>{what}</summary>{log}</details>")
        parts.append(f"<div class=print-only><h3>{what}</h3>{log}</div>")
    parts.append("</section>")
    return "".join(parts)


def _entries_words(nums: Sequence[str]) -> str:
    """'entry 187', 'entries 187 and 188', 'entries 187 to 190'."""
    if len(nums) == 1:
        return f"entry {nums[0]}"
    if len(nums) == 2:
        return f"entries {nums[0]} and {nums[1]}"
    return f"entries {nums[0]} to {nums[-1]}"


def _after_run_section(entries: Sequence[Sequence[str]], frozen: int) -> str:
    """The post-run supplement (:data:`AFTER_RUN_RECORD`) as its own dated section after the
    deviation log, each row anchored (``entry-N``) for :func:`entry_ref`; "" when the file is
    missing or holds no entry. ``frozen`` is the number of entries the freeze binds."""
    if not entries:
        return ""
    nums = [str(e[0]).strip() for e in entries]
    dates = sorted({d for e in entries for d in re.findall(r"\d{4}-\d{2}-\d{2}", str(e[4]))})
    when = f"written on {', '.join(dates)}" if dates else "undated"
    rows = "".join(
        f"<tr id='entry-{escape(n)}'>"
        + "".join(
            f"<td{_prose(c)}>{escape(inline_md_plain(c))}</td>"
            for c in (n, _entry_experiments(sec), sec, change, effect, cls)
        )
        + "</tr>"
        for n, (_, sec, change, effect, cls, *_rest) in zip(nums, entries, strict=True)
    )
    th = "".join(
        f"<th scope=col>{h}</th>"
        for h in ("#", "exp", "section", "change and reason", "effect on claims", "class")
    )
    return (
        "<section id=after-run><h2>After the run: deviation "
        f"{_entries_words(nums)}</h2><p><strong>Written after the registered run, with its "
        f"results known ({when}).</strong> These entries follow the {frozen} entries above; "
        f"they are not among the decision records the freeze binds, and the statement that "
        f"every entry precedes every held-out result does not apply to them. They change no "
        f"result: no experiment was repeated. Source: {AFTER_RUN_RECORD}. "
        f"{escape(EXP_COLUMN_NOTE)} Class D is a disclosure.</p>"
        f"<div class=table-wrap><table><thead><tr>{th}</tr></thead><tbody>{rows}</tbody>"
        "</table></div></section>"
    )


def inline_md_plain(text: str) -> str:
    """The protocol's inline Markdown as plain text (for an escaped table cell)."""
    t = re.sub(r"\\\((.+?)\\\)", r"\1", text)
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    return re.sub(r"(?<![*\w])\*([^*]+)\*(?!\*)", r"\1", t)


GATE_NAMES = ("G0", "G1", "G2", "G3", "G4", "G5", "G6")
G6_NOT_RENTAL = (
    "Gate G6 is the software gate of rental preparation: dataset validation, CPU exact resume, "
    "frozen manifest verification and the local software tests of the launch rehearsal code. "
    "No real launch, termination or watchdog was exercised. Its passing is not the rental "
    "conditions of section 7 being met: Experiment F's rental checks that were not attempted on "
    "this host stay unverified, and each is a no-go."
)
# What G6's "launch rehearsal" is on this host: the rehearsal code's software tests.
G6_REHEARSAL = "the rehearsal code passed its local software tests"


def protocol_gates(text: str) -> dict[str, tuple[str, str]]:
    """Section 1.2's gate table: gate -> (name, what must hold), quoted from the protocol."""
    out = {}
    for m in re.finditer(r"^\| (G\d) — ([^|]+?) \| (.+?) \|\s*$", text, flags=re.MULTILINE):
        out[m.group(1)] = (m.group(2).strip(), m.group(3).strip())
    return out


def gate_rows(ctx: Mapping, protocol_text: str) -> list[list[str]]:
    """One row per entry gate: name, what it checks (section 1.2), its result in the gate
    record, and the experiments that need it before scoring (:data:`GATES`)."""
    rec = ctx.get("gates") or {}
    res = rec.get("gates") or {}
    freeze = ctx.get("freeze") or {}
    on = ""
    if rec:
        rev = str(rec.get("git_revision") or "")
        frozen = (
            bool(freeze)
            and rev == freeze.get("git_revision")
            and rec.get("freeze_fingerprint") == freeze.get("fingerprint")
        )
        on = f" on {'the frozen build' if frozen else 'commit ' + (rev[:12] or '?')}"
        fp = rec.get("freeze_fingerprint")
        if freeze and fp and fp != freeze.get("fingerprint"):
            on += f", under an earlier freeze (fingerprint {str(fp)[:12]}), not this run"
        if rec.get("mode") and rec.get("mode") != "eval":
            on += f" ({rec.get('mode')} record)"
    proto = protocol_gates(protocol_text)
    rows = []
    for g in GATE_NAMES:
        name, what = proto.get(g, ("", str((res.get(g) or {}).get("what", ""))))
        st = (res.get(g) or {}).get("status")
        users = ", ".join(x.upper() for x in LETTERS if g in GATES[x])
        result = f"{st}{on}" if st else "not recorded"
        if g == "G6":  # no study is scored behind it; F's rental decision reads it
            users = (users + "; " if users else "") + "F's rental decision (not F's scoring)"
            if st == "passed":
                result += f"; {G6_REHEARSAL}, no real launch"
        rows.append([f"{g} {name}".strip(), inline_md_plain(what), result, users or "none"])
    return rows


PROFILE_SCHEMA = "oal.program.profile/1"
PLACEMENT_SCHEMA = "oal.explore.placement-screen/1"


def _band_text(b: object, fmt: str = "{:,.1f}") -> str:
    """A median with its range over repetitions: '12.3 (11.9 to 12.8)'."""
    if not isinstance(b, Mapping) or b.get("median") is None:
        return ""
    med, lo, hi = b.get("median"), b.get("min"), b.get("max")
    if lo is None or hi is None or lo == hi:
        return fmt.format(med)
    return f"{fmt.format(med)} ({fmt.format(lo)} to {fmt.format(hi)})"


def profile_problem(doc: Mapping | None) -> str:
    """Why an execution profile record cannot be shown, "" when it can."""
    if not doc:
        return (
            "no profile record yet (runs/program/profile/profile.json); the tool is ready: "
            "experiments/program/run_profile.sh"
        )
    if doc.get("schema") != PROFILE_SCHEMA:
        return f"profile.json has schema {doc.get('schema')!r}, not {PROFILE_SCHEMA}"
    if not doc.get("summary"):
        return "the profile record has no summary rows"
    return ""


def profile_html(doc: Mapping) -> str:
    """Section 8's execution profile (measured): one row per workload and worker count, the
    digest check and the advisory worker recommendation."""
    rows = [
        [
            s.get("workload", ""),
            s.get("workers", ""),
            s.get("repetitions", ""),
            _band_text(s.get("episodes_per_s")),
            _band_text(s.get("decisions_per_s"), "{:,.0f}"),
            _band_text(s.get("simulated_s_per_wall_s"), "{:,.0f}"),
            _band_text(s.get("cpu_s_per_parent"), "{:,.2f}"),
            _band_text(s.get("episode_wall_s_median"), "{:,.3f}"),
            _band_text(s.get("episode_wall_s_p95"), "{:,.3f}"),
            "" if s.get("peak_rss_mib_max") is None else f"{float(s['peak_rss_mib_max']):,.0f}",
            ""
            if s.get("speedup_vs_fewest_workers") is None
            else f"{float(s['speedup_vs_fewest_workers']):.2f}",
            {True: "yes", False: "no"}.get(s.get("stable"), ""),
        ]
        for s in doc.get("summary") or []
    ]
    table = _table(
        (
            "workload",
            "workers",
            "repetitions",
            "episodes per s",
            "decisions per s",
            "simulated s per wall s",
            "CPU s per parent",
            "median episode wall (s)",
            "p95 episode wall (s)",
            "peak memory (MiB)",
            "speed-up against the fewest workers",
            "stable",
        ),
        rows,
        numeric=set(range(1, 11)),
    )
    host = doc.get("host") or {}
    dig = doc.get("digests") or {}
    rec = doc.get("recommendation") or {}
    settings = doc.get("settings") or {}
    workers = ", ".join(str(w) for w in settings.get("workers") or []) or "not recorded"
    lines = [
        f"Status: {doc.get('status', 'not recorded')}. Worker counts {workers}; "
        + (
            "the registered settings of section 8."
            if doc.get("registered_settings")
            else "not the registered settings of section 8 (1, 6, 12 and 24 workers, three "
            "warmed repetitions, the first 64 integration parents)."
        ),
        f"Host: {host.get('physical_cores', '?')} physical cores, "
        f"{host.get('logical_cpus', '?')} logical CPUs; "
        + (
            "quiet (no other load above the limit before any run)."
            if doc.get("quiet")
            else f"not quiet: {doc.get('quiet_label') or 'other load was present'}."
        ),
        (
            f"Event digests identical across worker counts, repetitions, capture and batching "
            f"({len(dig.get('checks') or [])} checks)."
            if dig.get("identical")
            else f"Event digests differ: {len(dig.get('mismatches') or [])} mismatches; no "
            "worker count is recommended."
        ),
        (
            " ".join(
                x
                for x in (
                    f"Advisory worker count: {rec['workers']}.",
                    str(rec.get("reason") or ""),
                    str(rec.get("rule") or ""),
                    "It changes no frozen or registered setting.",
                )
                if x
            )
            if rec.get("workers") is not None
            else "No worker count recommended: "
            + str(rec.get("reason") or "not recorded").removeprefix("No recommendation: ")
            + "."
        ),
    ]
    if doc.get("peak_rss_note"):
        lines.append(str(doc["peak_rss_note"]))
    return (
        "<figure id=profile-table><figcaption>"
        + _ev("measured")
        + " Execution profile (section 8): medians over the warmed repetitions with their range "
        "in brackets; integration parents, release build. Speed-up compares the median wall "
        "time with the fewest workers measured.</figcaption><div class=table-wrap>"
        + table
        + "</div></figure>"
        + "".join(f"<p class=notes>{escape(x)}</p>" for x in lines)
    )


def placement_problem(doc: Mapping | None) -> str:
    """Why the placement screen's analysis cannot be shown, "" when it can."""
    if not doc:
        return "no placement-screen analysis (runs/program/placement/analysis.json)"
    if doc.get("schema") != PLACEMENT_SCHEMA:
        return f"analysis.json has schema {doc.get('schema')!r}, not {PLACEMENT_SCHEMA}"
    if not doc.get("blocks"):
        return "the placement-screen analysis has no salt blocks"
    return ""


# The placement screen ran outside the registered run directory, as its own exploratory study
# with its own record (adviser's ruling after the run, section 7).
PLACEMENT_RECORD = "docs/placement-screen.md"
PLACEMENT_SEPARATE = (
    "its analysis was not in the registered run directory (runs/program/placement/"
    "analysis.json); the screen ran separately as an exploratory study on development parents, "
    "completed, and its stop rule fired, so no rental recommendation: "
    f"{PLACEMENT_RECORD}"
)


def placement_separate(doc: Mapping | None, root: Path = REPO) -> str:
    """Where the placement screen is when its analysis is absent from the run directory but
    the repository holds its separate record (:data:`PLACEMENT_RECORD`); "" otherwise, and
    always "" for an analysis that is present, even a broken one."""
    if doc or not (Path(root) / PLACEMENT_RECORD).exists():
        return ""
    return PLACEMENT_SEPARATE


def placement_html(doc: Mapping) -> str:
    """Ruling J's development screen of deeper placement search (simulated, development
    parents, exploratory): each salt block's gains over R* with paired 95% intervals."""

    def gain(x: object) -> str:
        if not isinstance(x, Mapping) or x.get("estimate") is None:
            return ""
        return f"{float(x['estimate']):+.2f} [{float(x['lower']):+.2f}, {float(x['upper']):+.2f}]"

    rows = []
    for blk, e in sorted((doc.get("blocks") or {}).items()):
        n = (e.get("depth2_gain_pp") or {}).get("n", "")
        rows.append(
            [
                f"block {blk} (salts {', '.join(str(x) for x in e.get('salts') or [])})",
                n,
                gain(e.get("depth1_gain_pp")),
                gain(e.get("depth2_gain_pp")),
                gain(e.get("depth_increment_pp")),
                gain(e.get("cue_replay_gain_pp")),
                "pass" if e.get("pass") else "fail",
                "; ".join(str(f) for f in e.get("failures") or []),
            ]
        )
    table = _table(
        (
            "salt block",
            "parents",
            "depth 1 minus R* (points)",
            "depth 2 minus R* (points)",
            "depth 2 minus depth 1 (points)",
            "local cue replay minus R* (points)",
            "screen",
            "why it fails",
        ),
        rows,
        numeric={1, 2, 3, 4, 5},
    )
    level = doc.get("rstar_mean_split_share")
    lines = [
        (
            "Outside the registered analyses (ruling J, deviation entry 104): development "
            "parents, exploratory. A pass would justify considering a separately registered "
            "rental only; it is no claim for any learner."
        ),
        f"Screen result: {doc.get('verdict') or ('pass' if doc.get('pass') else 'fail')}",
    ]
    if level is not None:
        lines.append(f"R*'s mean split share on these parents: {float(level):.4f} (simulated).")
    return (
        "<figure id=placement-table><figcaption>"
        + _ev("simulated")
        + " Placement screen (ruling J): gains over R* in points, estimate with its paired 95% "
        "interval over parents [lower, upper]; the cue replay interval is approximate because "
        "its training folds overlap.</figcaption><div class=table-wrap>"
        + table
        + "</div></figure>"
        + "".join(f"<p class=notes>{escape(x)}</p>" for x in lines)
    )


def _record_section(anchor: str, title: str, intro: str, problem: str, html: str) -> str:
    body = html if not problem else f"<p><strong>Not run:</strong> {escape(problem)}.</p>"
    return (
        f"<section id={anchor}><h2>{escape(title)}</h2><p class=muted>{escape(intro)}</p>"
        f"{body}</section>"
    )


def _profile_section(ctx: Mapping) -> str:
    doc = ctx.get("profile")
    why = profile_problem(doc)
    return _record_section(
        "profile",
        "Execution profile",
        "Section 8's engineering record: identical workloads at several worker counts, timed "
        "by the kernel (measured).",
        why,
        "" if why else profile_html(doc or {}),
    )


def _placement_section(ctx: Mapping) -> str:
    doc = ctx.get("placement")
    why = placement_problem(doc)
    if why and (sep := placement_separate(doc)):
        return (
            "<section id=placement><h2>Placement screen (exploratory)</h2><p class=muted>"
            "Ruling J's one CPU screen of deeper placement search on development parents "
            "(simulated, exploratory, outside the registered analyses).</p>"
            f"<p><strong>Run separately:</strong> {escape(sep)}.</p>"
            "</section>"
        )
    return _record_section(
        "placement",
        "Placement screen (exploratory)",
        "Ruling J's one CPU screen of deeper placement search on development parents "
        "(simulated, exploratory, outside the registered analyses).",
        why,
        "" if why else placement_html(doc or {}),
    )


# Every output the protocol (sections 1.2 to 8), the deviation log and the rulings register,
# and where the report shows it: ``("caption", regex)`` matched against the raw captions of the
# experiment's tables and figures; ``("file", glob)`` under the experiment's run directory;
# ``("record", key)`` a program record (gates, profile, placement); ``("static", reason)`` an
# output this program does not run. ``sealed`` marks F's outputs protected until the logged
# unsealing (ruling C).
@dataclass(frozen=True)
class RegisteredOutput:
    letter: str  # "a" to "f", or "" for a program-wide record
    output: str
    cited: str
    how: str
    spec: str
    sealed: bool = False
    # Further parts of the output shown elsewhere: (what, caption regex).
    also: tuple[tuple[str, str], ...] = ()
    # Registered as an output of the development run (A's tuning grid): shown from it even
    # when the held-out run left no row.
    development: bool = False


REGISTERED_OUTPUTS: tuple[RegisteredOutput, ...] = (
    RegisteredOutput("", "Entry gates G0 to G6", "section 1.2", "record", "gates"),
    RegisteredOutput(
        "a", "Table A1, policy and condition rows", "section 2", "caption", r"^Table A1\b"
    ),
    RegisteredOutput(
        "a",
        "Table A1's cost and resource columns",
        "section 2",
        "caption",
        r"^Costs and resources, the rest of Table A1",
    ),
    RegisteredOutput(
        "a",
        "The entire tuning grid",
        "section 2, development and tuning",
        "caption",
        r"^The entire tuning grid",
        development=True,
    ),
    RegisteredOutput("a", "Figure A1, paired differences", "section 2", "caption", r"^Figure A1\b"),
    RegisteredOutput(
        "a",
        "Figure A2, finished, staged and accepted shares",
        "section 2",
        "caption",
        r"^Figure A2\b",
    ),
    RegisteredOutput(
        "a", "Figure A3, paired outcomes and lower tail", "section 2", "caption", r"^Figure A3\b"
    ),
    RegisteredOutput(
        "a", "The uncut comparison, separately", "section 2, Figure A3", "caption", r"^Table A2\b"
    ),
    RegisteredOutput(
        "a", "One paired failure trace and one success trace", "section 2", "file", "traces/*"
    ),
    RegisteredOutput(
        "b",
        "Demonstrated range of each policy and regime",
        "section 3",
        "caption",
        r"^Each policy and regime: the demonstrated range",
    ),
    RegisteredOutput("b", "Table B1, every cell", "section 3", "file", "report/table_b1.*"),
    RegisteredOutput("b", "Figure B1, fixed deadlines", "section 3", "caption", r"^Figure B1\b"),
    RegisteredOutput(
        "b", "Figure B2, return-aligned deadlines", "section 3", "caption", r"^Figure B2\b"
    ),
    RegisteredOutput("b", "Figure B3, failure components", "section 3", "caption", r"^Figure B3\b"),
    RegisteredOutput(
        "c",
        "Policy means, weighted and uniform",
        "section 4",
        "caption",
        r"^Experiment C: weighted",
    ),
    RegisteredOutput(
        "c", "Contrasts with their intervals", "section 4", "caption", r"^Experiment C contrasts"
    ),
    RegisteredOutput(
        "c", "Validity and coverage conditions", "ruling D", "caption", r"^Validity and coverage"
    ),
    RegisteredOutput(
        "c",
        "Each training seed separately",
        "section 1.4, item 6",
        "caption",
        r"^Per training seed",
    ),
    RegisteredOutput(
        "c", "Hindsight ceilings, descriptive", "entry 114", "caption", r"^Hindsight ceilings"
    ),
    RegisteredOutput(
        "c", "Focal-job diagnostics", "amendment 6", "caption", r"^Section 4 diagnostics"
    ),
    RegisteredOutput(
        "d",
        "Results per method and seed, mandatory caption",
        "section 5",
        "caption",
        r"^Table D1\b",
    ),
    RegisteredOutput("d", "Training budget of every run", "ruling H", "caption", r"^Table D2\b"),
    RegisteredOutput(
        "d",
        "Time, throughput and peak memory per run",
        "section 5",
        "caption",
        r"^Time and throughput of every training run",
        also=(("peak memory", r"^Table D2\b"),),
    ),
    RegisteredOutput(
        "d",
        "Fallbacks, stale choices and invalid proposals",
        "section 5",
        "caption",
        r"^Choice accounting",
    ),
    RegisteredOutput(
        "d",
        "Across-seed standard deviation and range",
        "section 5",
        "caption",
        r"^Across trainer seeds",
    ),
    RegisteredOutput(
        "d",
        "Training curves against submitted decisions",
        "section 5",
        "caption",
        r"^Training .* against submitted decisions",
    ),
    RegisteredOutput("e", "Periodic-state contrasts", "amendment 7", "caption", r"^Table E1\b"),
    RegisteredOutput("e", "Unconditional contrasts", "amendment 7", "caption", r"^Table E2\b"),
    RegisteredOutput("e", "Cold-start sensitivities", "section 6", "caption", r"^Table E3\b"),
    RegisteredOutput("e", "Convergence per arm", "section 6", "caption", r"^Table E4:"),
    RegisteredOutput("e", "The full convergence matrix", "section 6", "caption", r"^Table E4b\b"),
    RegisteredOutput(
        "e",
        "Time at reserve and time throttled, separately",
        "section 6",
        "caption",
        r"^Table E5\b",
    ),
    RegisteredOutput("e", "Asset-level examples", "section 6", "caption", r"^Table E6\b"),
    RegisteredOutput(
        "e",
        "Broader pending-work score beside the split share",
        "entry 44",
        "caption",
        r"^Table E7\b",
    ),
    RegisteredOutput(
        "e",
        "Energy balance, curtailment and displaced work",
        "section 6",
        "caption",
        r"^Table E8\b",
    ),
    RegisteredOutput(
        "e", "Paired storage-factor plot", "section 6", "caption", r"paired storage-factor plot"
    ),
    RegisteredOutput(
        "e",
        "Bottleneck decomposition",
        "section 6",
        "caption",
        r"where the frozen cohort's value is lost",
    ),
    RegisteredOutput(
        "e",
        "Battery and temperature trajectory",
        "section 6",
        "caption",
        r"battery and temperature trajectory",
    ),
    RegisteredOutput(
        "f", "Rental checks", "section 7, ruling C", "caption", r"^Rental checks of section 7"
    ),
    RegisteredOutput(
        "f",
        "The four baselines",
        "Experiment F rulings",
        "caption",
        r"^The four baselines",
        sealed=True,
    ),
    RegisteredOutput(
        "f",
        "Label quality per split",
        "Experiment F rulings",
        "caption",
        r"^Label quality per split",
        sealed=True,
    ),
    RegisteredOutput(
        "f",
        "Byte preference with mean excess",
        "Experiment F rulings, labels",
        "caption",
        r"^Byte preference per split",
        sealed=True,
    ),
    RegisteredOutput(
        "f",
        "Realised regime counts",
        "Experiment F rulings, sampling",
        "caption",
        r"^Realised regime counts",
        sealed=True,
    ),
    RegisteredOutput("", "Execution profile", "section 8", "record", "profile"),
    RegisteredOutput("", "Placement screen", "ruling J", "record", "placement"),
    RegisteredOutput(
        "",
        "Forecast-sensitivity exploration",
        "amendment 3",
        "static",
        "this program does not run it",
    ),
    RegisteredOutput(
        "", "Geometric engineering appendix", "section 8", "static", "this program does not run it"
    ),
)


@dataclass(frozen=True)
class OutputState:
    output: RegisteredOutput
    # shown | file | not_run | not_drawn | unavailable (C) | sealed | missing | separate (run
    # outside the registered run directory: the placement screen)
    state: str
    where: str  # the anchor or file when shown, the reason otherwise
    label: str = ""  # the link text when shown: the table or figure number, or the section
    also: tuple[tuple[str, str, str], ...] = ()  # (what, anchor, label) of further parts


def resolve_outputs(
    sections: Sequence[Section], ctx: Mapping, protocol_text: str = ""
) -> list[OutputState]:
    """Where each registered output is: shown (its anchor), in a file, not run (why), not drawn
    (its section could not be drawn), sealed (ruling C) or missing. Missing means the study is
    complete and its output is absent: a defect of the report, never a reason."""
    by = {s.letter: s for s in sections}
    numbered = {s.letter: numbered_fragments(s, protocol_text) for s in sections}
    out = []
    for o in REGISTERED_OUTPUTS:
        if o.how == "static":
            out.append(OutputState(o, "not_run", o.spec))
            continue
        if o.how == "record":
            if o.spec == "gates":
                out.append(OutputState(o, "shown", "gates", "Entry gates"))
                continue
            why = (profile_problem if o.spec == "profile" else placement_problem)(ctx.get(o.spec))
            if why and o.spec == "placement" and (sep := placement_separate(ctx.get(o.spec))):
                out.append(OutputState(o, "separate", sep))
                continue
            out.append(OutputState(o, "not_run" if why else "shown", why or o.spec, o.output))
            continue
        sec = by.get(o.letter)
        if sec is None:
            out.append(OutputState(o, "not_run", "the study is not in this report"))
            continue
        if NOT_DRAWN in sec.status.qualifiers:
            out.append(OutputState(o, "not_drawn", "the study's section could not be drawn"))
            continue
        if sec.held_out and not o.development:
            # The held-out run left no row: a development table is never the registered output.
            st = sec.status
            out.append(
                OutputState(
                    o,
                    "unavailable" if o.letter == "c" else "not_run",
                    f"the study is {STATE_TEXT[st.state].lower()} ({st.reason})",
                )
            )
            continue
        if o.how == "caption":
            hit = next(
                (num for num, _, f in numbered[o.letter] if re.search(o.spec, f.caption)), None
            )
            if hit:
                also = tuple(
                    (what, fragment_anchor(n), n)
                    for what, rx in o.also
                    for n in [
                        next((n for n, _, f in numbered[o.letter] if re.search(rx, f.caption)), "")
                    ]
                    if n
                )
                out.append(OutputState(o, "shown", fragment_anchor(hit), hit, also))
                continue
        elif o.how == "file" and sec.run_dir:
            files = sorted(Path(sec.run_dir).glob(o.spec))
            if files:
                rel = files[0].parent.relative_to(Path(sec.run_dir).parent.parent)
                name = o.spec.rsplit("/", 1)[-1]
                out.append(OutputState(o, "file", f"runs/program/{rel}/{name}"))
                continue
        st = sec.status
        if st.state == "not_run":
            out.append(OutputState(o, "not_run", f"the study is not run ({st.reason})"))
        elif o.sealed and sec.sealed:
            out.append(OutputState(o, "sealed", sec.sealed))
        elif st.state != "complete":
            out.append(
                OutputState(
                    o, "not_run", f"the study is {STATE_TEXT[st.state].lower()} ({st.reason})"
                )
            )
        else:
            out.append(
                OutputState(
                    o, "missing", "the study is complete, but this output is not on the page"
                )
            )
    return out


OUTPUT_STATE_TEXT = {
    "shown": "shown",
    "file": "in a file",
    "not_run": "not run",
    "not_drawn": "not drawn",
    "unavailable": "unavailable",
    "sealed": "sealed",
    "missing": "missing",
    "separate": "run separately",
}


def _output_where(r: OutputState) -> str:
    if r.state == "shown":
        return f"<a href='#{escape(r.where)}'>{escape(r.label or r.where)}</a>" + "".join(
            f"; {escape(what)} in <a href='#{escape(a)}'>{escape(n)}</a>" for what, a, n in r.also
        )
    return escape(r.where)


def output_notes(sections: Sequence[Section]) -> list[str]:
    """Notes under the registered outputs: B's traces (:func:`b_trace_note`) for a complete B
    read from its run directory."""
    b = next((s for s in sections if s.letter == "b"), None)
    if b is None or b.status.state != "complete" or not b.run_dir:
        return []
    note = b_trace_note(Path(b.run_dir) / "rows.jsonl")
    return [note] if note else []


def _outputs_section(resolved: Sequence[OutputState], notes: Sequence[str] = ()) -> str:
    rows = "".join(
        f"<tr><td>{escape(r.output.letter.upper() or 'program')}</td>"
        f"<td class=prose>{escape(r.output.output)}</td><td>{escape(r.output.cited)}</td>"
        f"<td>{'<strong>missing</strong>' if r.state == 'missing' else OUTPUT_STATE_TEXT[r.state]}"
        f"</td><td class=prose>{_output_where(r)}</td></tr>"
        for r in resolved
    )
    n = sum(r.state in ("shown", "file") for r in resolved)
    return (
        "<section id=outputs><h2>Registered outputs</h2><p class=muted>Every output the protocol, "
        f"the deviation log and the rulings register, and where it is: {n} of {len(resolved)} "
        "shown or in a file. Missing means the study is complete and the output is absent.</p>"
        "<div class=table-wrap><table><thead><tr><th scope=col>exp</th><th scope=col>output</th>"
        "<th scope=col>registered in</th><th scope=col>status</th><th scope=col>where, or why "
        f"not</th></tr></thead><tbody>{rows}</tbody></table></div>"
        + "".join(f"<p class=notes>{_ev('simulated')} {escape(n)}</p>" for n in notes)
        + "</section>"
    )


def _gates_section(ctx: Mapping, protocol_text: str, runs: Path | None = None) -> str:
    rows = gate_rows(ctx, protocol_text)
    admission = c_admission_html(runs, ctx) if runs is not None else ""
    return (
        "<section id=gates><h2>Entry gates</h2><p class=notes>Section 1.2's checks on the "
        "frozen build. An experiment is scored only after the gates it depends on pass; G0 "
        "comes before any scored work.</p><div class=table-wrap>"
        + _table(
            ("gate", "what it checks (section 1.2)", "result", "experiments that need it"), rows
        )
        + f"</div><p class=notes>{escape(G6_NOT_RENTAL)}</p>{admission}</section>"
    )


# What F's sealed state protects beyond its registered tables (f_pending_statement's list),
# named without any value.
F_SEALED_EXTRA = (
    "The C ranker's offline score",
    "The offline calibration",
    # The rest of the sealed corpus statistics and leakage checks (f_audit.corpus_statistics
    # and check 6), registered by section 7 and the F rulings, named so none looks unsealed.
    "Fully tied, index-decided and rule-out rates (inside Label quality per split)",
    "Exposure to changed futures by stratum",
    (
        "The action-balance, menu-size, input-length, examples-per-parent and tie-frequency "
        "inspections"
    ),
    "Rejection counts by reason",
    "The duplicate audit (leakage check 6)",
    (
        "Held back rather than sealed: how often the outcome-optimal set from salts 1 and 2 "
        "differs from the one from salts 3 and 4, by family, which the report computes from F's "
        "held-back rows only after a logged unsealing"
    ),
)
# Why a registered output this program never runs is not run.
NEVER_RUN = {
    "Forecast-sensitivity exploration": "exploratory only (ruling 1); no step of run_all.sh runs it",
    "Geometric engineering appendix": (
        "engineering timing only (ruling 9); no step of run_all.sh runs it"
    ),
}


def _not_run_section(
    sections: Sequence[Section], ctx: Mapping, resolved: Sequence[OutputState] = ()
) -> str:
    """Two lists. Computed and sealed: what F's sealed state protects, named only, under the
    one reason they share. Not run: every study not complete, every withheld or unscored result,
    the freeze and gate problems, F's contenders and rental checks not run, and every registered
    output not shown (from :func:`resolve_outputs`; an output of a study that is not complete is
    covered by the study's own line), each with one reason."""
    sealed: list[str] = []  # registered outputs first, then what else the seal protects
    extra: list[str] = []
    items: list[tuple[str, str]] = []
    for s in sections:
        if s.status.state != "complete":
            word = state_word(s.status).lower()
            items.append(
                (
                    f"Experiment {s.letter.upper()}",
                    f"{word}: {s.status.reason}"
                    + "".join(f" · {q}" for q in s.status.qualifiers if q != word),
                )
            )
        for n in s.notes:
            if isinstance(n, Outstanding):
                items.append((n.what, n.why))
            elif (
                isinstance(n, str)
                and not isinstance(n, Limit)
                and ("withheld" in n or "not scored" in n or "score is not shown" in n)
            ):
                items.append((f"Experiment {s.letter.upper()}", n.rstrip(".")))
        if s.letter == "f" and s.sealed:
            extra.extend(F_SEALED_EXTRA)
    if not ctx.get("freeze"):
        items.append(("Freeze manifest", "none (runs/program/freeze.json), so no scored run"))
    elif why := freeze_problem(ctx["freeze"]):
        items.append(("Freeze", f"{why}; no confirmatory verdict from any study"))
    for r in not_started_launches(
        ctx.get("launches") or [], ctx.get("freeze") or ctx.get("freeze_dev")
    ):
        items.append(
            (
                f"run_all launch of {_step_name(str(r.get('name', '?')))}",
                f"{r.get('status')}: {r.get('reason') or 'no reason recorded'}",
            )
        )
    gates = (ctx.get("gates") or {}).get("gates") or {}
    for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6"):
        st = (gates.get(g) or {}).get("status")
        if st != "passed":
            items.append((f"Gate {g}", st or "not recorded"))
    for r in resolved:
        if r.state in ("shown", "file", "not_drawn", "separate") or (
            r.state in ("not_run", "unavailable") and r.where.startswith("the study is ")
        ):
            continue
        who = f"Experiment {r.output.letter.upper()}: " if r.output.letter else ""
        name = f"{who}{r.output.output} ({r.output.cited})"
        if r.state == "sealed":
            sealed.append(name)
            continue
        state = "MISSING" if r.state == "missing" else OUTPUT_STATE_TEXT[r.state]
        why = NEVER_RUN.get(r.output.output, r.where)
        items.append((name, why if state == "not run" else f"{state}, {why}"))
    sealed += extra
    out = ["<section id=not-run><h2>Everything not run</h2>"]
    if sealed:
        out.append(
            "<h3>Computed and sealed</h3><p>Sealed until F's joint model lock and a logged "
            "unsealing (ruling C):</p><ul>"
            + "".join(f"<li>{escape(x)}</li>" for x in sealed)
            + "</ul>"
        )
    out.append(
        "<h3>Not run</h3><ul>"
        + "".join(f"<li>{escape(w)}: {escape(y)}.</li>" for w, y in items)
        + "</ul></section>"
    )
    return "".join(out)


def _primary(sec: Section) -> Claim | None:
    cs = sorted(sec.claims, key=lambda c: not c.decision.lower().startswith("primary"))
    return cs[0] if cs else None


VERDICT_MAX = 60  # characters of an opening verdict


def _verdict(sec: Section) -> str:
    """The section's answer in a few words, written for the opening (never cut from a longer
    sentence): the study's own short verdict, else the primary decision's outcome for a complete
    study, otherwise why there is no verdict. Never "Complete", which reads as success."""
    if sec.unregistered:
        return "No verdict: practice seeds, not a registered result"
    if NOT_DRAWN in sec.status.qualifiers:
        return "No verdict: this section could not be drawn"
    if sec.held_out:
        return f"No verdict: {sec.held_out}"
    if sec.status.state != "complete":
        return f"No verdict: {STATE_TEXT[sec.status.state].lower()}"
    if sec.verdict:
        return sec.verdict
    c = _primary(sec)
    if c is None or c.outcome == NOT_AVAILABLE:
        return "No verdict: primary decision not available"
    out = c.outcome[:1].upper() + c.outcome[1:]
    return out if len(out) <= VERDICT_MAX else f"Result in section {sec.letter.upper()}"


def _limit_short(s: Section) -> str:
    """The opening table's main limit of a section: B's design limitation found after the run
    first when B is complete (:data:`B_DESIGN_LIMIT_SHORT`), then the registered limit."""
    limit = LIMIT_SHORT.get(s.letter, "")
    if s.letter == "b" and s.status.state == "complete":
        return f"{B_DESIGN_LIMIT_SHORT}{_after_cite(B_DESIGN_ENTRY)}. {limit}"
    return limit


def _overview(sections: Sequence[Section], rebuilt: bool = False) -> str:
    """One row per experiment: the question in plain words, the verdict, the headline number
    with its interval and n, and the main limit. A report built after the run says so first and
    links to "Changed after the run"."""
    rows = "".join(
        f"<tr><td><a href='#exp-{s.letter}'>{s.letter.upper()}</a></td>"
        f"<td class=prose><strong>{escape(_verdict(s))}</strong></td>"
        f"<td class=prose>{escape(QUESTION_SHORT.get(s.letter, s.title))}</td>"
        f"<td class=prose>{_ev(EVIDENCE_OF[s.letter]) + ' ' if s.headline else ''}"
        f"{escape(s.headline or '—')}</td>"
        f"<td class=prose>{escape(_limit_short(s))}</td></tr>"
        for s in sections
    )
    link = (
        "<p class=notes><strong>Changed after the run:</strong> this page was rebuilt from the "
        "run's own files by a later commit than the one that ran the experiments. "
        "<a href='#changed'>What changed</a>: wording, notes, labels, two added tables and two "
        "added sections; no estimate, interval, count or verdict.</p>"
        if rebuilt
        else ""
    )
    return (
        "<h2 id=findings>Findings at a glance</h2>"
        + link
        + "<div class=table-wrap><table><thead><tr>"
        "<th scope=col>exp</th><th scope=col>verdict</th><th scope=col>question</th>"
        "<th scope=col>headline (estimate, interval, n)</th><th scope=col>main limit</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></div>"
    )


def _banner(sections: Sequence[Section], freeze: Mapping | None) -> str:
    """A full-width warning when any held-out run is not the registered evaluation: its parents
    or trainer seeds lie outside the registered namespaces, or the freeze's seed registry is not
    the registered one."""
    bad = [(s.letter, s.unregistered) for s in sections if s.unregistered]
    reg = registry_problem(freeze)
    if not bad and not reg:
        return ""
    items = "".join(f"<li>Experiment {x.upper()}: {escape(why)}.</li>" for x, why in bad)
    if reg and not any(reg in why for _, why in bad):
        items += f"<li>{escape(reg)}.</li>"
    return (
        "<div class=banner role=alert><p><strong>Rehearsal on practice seeds: not a registered "
        "result.</strong> The runs below were not made on the registered held-out parents "
        "(protocol section 1.3), so no verdict in this report is a registered result and none "
        "is stated as one.</p><ul>" + items + "</ul></div>"
    )


def _undrawn_p(why: str) -> str:
    return f"<p class=notes><strong>{escape(why)}.</strong></p>"


def _said(what: str, fn: Callable[[], object], instead: Callable[[str], object]) -> object:
    """``fn()``, or what stands in for it when it cannot be drawn (:func:`undrawn`)."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return instead(undrawn(what, e))


def _drawn_section(anchor: str, title: str, fn: Callable[[], str]) -> str:
    """One section of the page, or one saying why it could not be drawn: a section that cannot
    be drawn never stops the others."""
    return str(
        _said(
            title,
            fn,
            lambda why: (
                f"<section id='{anchor}'><h2>{escape(title)}</h2>{_undrawn_p(why)}</section>"
            ),
        )
    )


def _freeze_line(runs: Path, freeze: Mapping | None, fdev: Mapping | None) -> tuple[str, str]:
    """The freeze record's hash and its description, for the provenance."""
    if freeze:
        fz = f"{sha256_file(runs / 'freeze.json')} (runs/program/freeze.json)"
        not_frozen = freeze_problem(freeze)
        unfrozen_resumes = sum(r.get("frozen") is False for r in freeze.get("resumes") or [])
        fz_note = (
            f"{'NOT FROZEN: ' + not_frozen + '; no confirmatory verdict' if not_frozen else 'frozen'}"
            f"; mode {freeze.get('mode', '?')}; commit {freeze.get('git_revision', '?')}; "
            f"work tree clean {freeze.get('work_tree_clean')}; fingerprint "
            f"{str(freeze.get('fingerprint') or 'none')[:16]}; re-checked by "
            f"{len(freeze.get('resumes') or [])} later runner invocation(s), "
            f"{unfrozen_resumes} of them not frozen (a re-check is not a restart; interrupted "
            "launches are listed under Engineering measurements)"
        )
    elif fdev:
        fz = f"{sha256_file(runs / 'freeze-dev.json')} (development freeze, not a scored run)"
        fz_note = f"development commit {fdev.get('git_revision', '?')}"
    else:
        fz, fz_note = "none: no freeze manifest", "no scored run"
    return fz, fz_note


def _thread_cap(
    plan: Mapping, freeze: Mapping | None, fdev: Mapping | None, runs: Path
) -> tuple[str, str, list]:
    """The provenance's thread cap with the configured threads over the plan's ceiling
    (``over``) and the sampled peaks above it (``peaks``)."""
    threads = plan.get("workers") or (freeze or fdev or {}).get("workers") or "not recorded"
    mode = "eval" if freeze else "dev"
    over = _thread_exceptions(plan, launch_records(runs, mode)) if plan else ""
    if over:
        threads = f"{threads} (plan); {over}"
    pmode = "eval" if plan.get("mode") == "eval" else mode
    steps = launch_records(runs, pmode)
    peaks = thread_overruns(plan, steps) if plan else []
    sums = literal_thread_sums(steps) if plan else {}
    if any(v is not None for v in sums.values()):
        threads = (
            f"{threads}{'' if over else ' (plan)'}; configured sums as entry 123 counts them, "
            "every pool included"
            f"{_after_cite(THREAD_SUMS_ENTRY)}: "
        )
        threads += ", ".join(
            f"{x.upper()} {'about ' if n > _thread_ceiling(plan) else ''}{n}"
            for x, n in sums.items()
            if n is not None
        )
        unknown = [x.upper() for x, n in sums.items() if n is None]
        if unknown:
            threads += f" ({', '.join(unknown)} not established, no compliance claimed)"
    if peaks:
        threads = (
            f"{threads}; sampled peaks above the {_thread_ceiling(plan)}-thread ceiling, over the "
            "whole process tree, a different measurement (see run_all launches): "
            + ", ".join(f"{x.upper() if x in LETTERS else x} {n}" for x, n in peaks)
        )
    return str(threads), over, peaks


# The report the frozen code wrote at the end of the registered run: its SHA-256 and the commit
# that built it, tracked in the repository because a rebuild may replace runs/program/report.html
# in a working copy (:func:`original_report`).
REPORT_HISTORY = "docs/results/report-history.json"
REPORT_HISTORY_SCHEMA = "oal.program.report-history/1"


# Every correction a report built after the run makes to the report the frozen code wrote, one
# line each (shown under "Changed after the run" only: :func:`after_run_rebuild`). None of them
# changes an estimate, interval, count, denominator, figure value, decision or verdict;
# `python -m oal.program.report_numbers compare` lists every number that differs. A post-run
# entry is cited only while the post-run record holds it (:func:`changes_after_run`).
def changes_after_run() -> tuple[str, ...]:
    """The corrections, one line each, citing entries 187 and 188 only while
    :data:`AFTER_RUN_RECORD` holds them: a page that cites an entry no log holds is refused."""
    b188 = _after_cite(B_DESIGN_ENTRY)
    t187 = _after_cite(THREAD_SUMS_ENTRY)
    return (
        (
            "This section"
            + (
                ", and a dated section After the run that gives the entries written after the run "
                "apart from the deviation log"
                if after_run_entries()
                else ""
            )
            + ". The frozen entries are worded as before, except that entry 183's spellings of a "
            "home-directory path are given in words; the hash checks of the decision records are "
            "unchanged."
        ),
        (
            f"Experiment B: the design limitation found after the run{b188} stands beside the "
            "primary verdict, in the opening table's main limit and in a note at Table B2; the "
            "verdict is unchanged."
        ),
        (
            "Experiment B: the report's own summaries of the hypothesis say longer than both trust "
            "and ordinary querying in the same fixed-deadline regime (entry 128); the protocol's "
            "words are quoted unchanged."
        ),
        (
            "Experiment B: merged relay rows of Table B2 and the opening are described as having "
            "identical fixed-deadline counts; their return-aligned counts can differ."
        ),
        (
            "Experiment B: the registered outputs say that B keeps no traces, that section 3 asks "
            "for none and that no row of B records a hard violation or an invariant failure."
        ),
        (
            "Threads: the run-integrity line, the launch table's footnote and the provenance no "
            "longer say that every study stayed within the 20-thread ceiling; they give each "
            f"study's configured sum counted as entry 123 registers it{t187}, and the sampled "
            "peaks as before. The launch table's configured sum column is headed configured sum "
            "(plan's count), because it gives the plan's count."
        ),
        (
            "Experiment A: a new table gives the three registered pairwise comparisons that Table "
            "A1 does not show, from A's analysis summary."
        ),
        (
            "Experiment A: the name edf_pull is explained: the rule keeps the engine's job order "
            "and does not reorder by deadline (entry 23)."
        ),
        (
            "Engineering measurements: the peak memory of a launch is described as the larger of "
            "the largest single process's peak and the peak sampled over its process tree."
        ),
        (
            "Engineering measurements: a new table gives the resource evidence section 1.4 asks "
            "for: CPU inference time per decision where it was measured, and energy as unavailable."
        ),
        (
            "Experiment C: the set-up says that R*age is R* of A's development run with an age "
            "penalty, and the note under Table C2 says how much contrast 1 shrinks at equal job "
            "values."
        ),
        "Experiment D: Figure D1 carries the mandatory caption of section 5.",
        (
            "Experiment F: the set-up states the label's tie order and that R*age makes the "
            "judgment stratum's focal choice."
        ),
        (
            "Experiment F: Table F1 names the regeneration check a nominal 1% parent-cluster "
            "regeneration (entry 130) and says that the freeze record predates the dry run; the C "
            "ranker's lock is named by its content digest."
        ),
        (
            "Experiment F: the opening separates the four unattempted rental checks with "
            "semicolons and says that G6's pass is the software gate only."
        ),
        (
            "Everything not run: the sealed outputs of F that the list left out are named, and "
            "the one output held back rather than sealed is marked as such."
        ),
        (
            "Deviation log: the exp column is described as derived from the section references, "
            "and entry 183's spellings of a home-directory path are given in words."
        ),
        (
            "Placement screen: its analysis was not in the registered run directory; the screen "
            "ran separately as an exploratory study."
        ),
        (
            "Provenance and release: the original report's hash, this report's hash before path "
            "removal and the published hash are told apart; development runs and rehearsals set "
            "aside before the freeze are held back from release, all but their freeze bindings."
        ),
    )


def report_history(root: Path = REPO) -> dict | None:
    """The tracked record of the original report (:data:`REPORT_HISTORY`), or None when it is
    missing or not of its schema."""
    doc = _json(root / REPORT_HISTORY)
    if not doc or doc.get("schema") != REPORT_HISTORY_SCHEMA:
        return None
    return doc


def report_commit(html: str) -> str | None:
    """The commit a built report names in its provenance, or None."""
    m = re.search(r"<dt>Report commit</dt><dd>([0-9a-f]{7,40})\b", html)
    return m.group(1) if m else None


def original_report(runs: Path, freeze: Mapping | None) -> tuple[str | None, str]:
    """The SHA-256 of the report the frozen commit wrote, and where it comes from: computed at
    build time from ``runs/report.html`` while that file names the freeze's commit as its report
    commit (the frozen code wrote it), else the tracked record (:data:`REPORT_HISTORY`) when it names the
    same commit; ``(None, why)`` otherwise. A file and a record that disagree are both named."""
    commit = str((freeze or {}).get("git_revision") or "")
    rec = report_history()
    rec_sha = (
        str(rec["original_sha256"])
        if rec and commit and str(rec.get("built_at_commit")) == commit
        else None
    )
    path = Path(runs) / "report.html"
    here = None
    if commit and path.exists():
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            text = ""
        if report_commit(text) == commit:
            here = sha256_file(path)
    if here and rec_sha and here != rec_sha:
        return here, (
            "computed when this page was built from runs/program/report.html, then the file the "
            f"frozen commit wrote; the record {REPORT_HISTORY} gives {rec_sha}"
        )
    if here:
        return here, (
            "computed when this page was built from runs/program/report.html, then the file the "
            "frozen commit wrote"
            + (f", and equal to the record in {REPORT_HISTORY}" if rec_sha else "")
        )
    if rec_sha:
        return rec_sha, (
            f"from the record in {REPORT_HISTORY}; runs/program/report.html here is not the "
            "file the frozen commit wrote"
        )
    return None, "not recorded for this freeze's commit"


def after_run_rebuild(freeze: Mapping | None, rev: str) -> bool:
    """A report built after the run: it reads a finished evaluation freeze (frozen, production,
    with its commit recorded) and is built by another commit than the frozen one."""
    if not freeze or freeze_problem(freeze) is not None:
        return False
    commit = str(freeze.get("git_revision") or "")
    return bool(commit) and rev not in ("", "unknown") and rev != commit


def _changed_section(runs: Path, freeze: Mapping, rev: str, dirty: bool | None) -> str:
    """ "Changed after the run": the frozen and the reporting commit, the original report's
    hash, the entries written after the run and every correction (:func:`changes_after_run`).
    Shown only for :func:`after_run_rebuild`."""
    sha, where = original_report(runs, freeze)
    entries = after_run_entries()
    every = log_entries()
    if entries:
        named = " and ".join(
            f"{entry_ref(int(e[0]), every)} ({escape(_entry_title(e))})" for e in entries
        )
        written = (
            f"{named}, under <a href='#after-run'>After the run</a> after the deviation log, "
            "separate from the entries that precede every held-out result"
        )
    else:
        written = f"none ({AFTER_RUN_RECORD} is not in this repository)"
    rows = [
        ("Frozen experiment commit", escape(str(freeze.get("git_revision")))),
        (
            "Reporting commit",
            escape(rev) + (" (work tree has uncommitted changes)" if dirty else ""),
        ),
        (
            "Original report",
            (f"SHA-256 {sha}, " if sha else "SHA-256 not known: ")
            + escape(where)
            + ". It is kept byte for byte with the registered run's records; in a published "
            "copy, runs/program/report.html may be a later build such as this one.",
        ),
        ("Entries written after the run", written),
        (
            "Three report hashes",
            (
                "the original report (above); this corrected report as built, before any path "
                "removal: a page cannot state its own hash, so it is the SHA-256 of the file this "
                "build wrote, which the release copy's "
                f"{_f_seal.SCRUB_RECORD} gives as report.html's original_sha256 when the scrub "
                "altered it; and the published report: the SHA-256 of report.html in the release "
                f"copy, which {_f_seal.SCRUB_RECORD} gives as its published_sha256 when the scrub "
                "altered it, and which otherwise equals the hash before path removal."
            ),
        ),
    ]
    return (
        "<section id=changed><h2>Changed after the run</h2><p><strong>This report was rebuilt "
        "after the registered run, from the run's own files, by a later commit than the one "
        "that ran the experiments. No estimate, interval, count, denominator, figure value, "
        "decision or verdict of the original report changed.</strong> The corrections are "
        "wording, notes, labels, two added tables and "
        + ("two added sections" if entries else "this added section")
        + "; the counts they add come from the run's existing records and are post-run "
        "diagnostics.</p><dl>"
        + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
        + "</dl><h3>What changed</h3><ul class=changes>"
        + "".join(f"<li>{escape(x)}</li>" for x in changes_after_run())
        + "</ul><p class=notes>python -m oal.program.report_numbers compare ORIGINAL NEW lists "
        "every number, interval, figure coordinate and identifier one build has and the other "
        "lacks, over the whole page and section by section.</p></section>"
    )


def render(sections: Sequence[Section], ctx: Mapping, runs: Path, protocol_text: str) -> str:
    rev, dirty = git_state()
    freeze = ctx.get("freeze")
    fdev = ctx.get("freeze_dev")
    fz, fz_note = _said(
        "The freeze line", lambda: _freeze_line(runs, freeze, fdev), lambda why: ("?", why)
    )
    machine = (freeze or fdev or {}).get("machine") or {
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
    }
    if not isinstance(machine, Mapping):
        machine = {"platform": str(machine)}
    plan = ctx.get("plan") or {}
    threads, over, peaks = _said(
        "The thread cap", lambda: _thread_cap(plan, freeze, fdev, runs), lambda w: (w, "", [])
    )
    resumes = _said("The unlogged-resume check", lambda: unlogged_resumes(runs), lambda w: [w])
    lines = _said("The run-integrity line", lambda: integrity_sentences(runs), lambda w: [w])
    earlier = _said("The earlier freezes", lambda: earlier_freezes_text(freeze), lambda w: [w])
    meta = [
        ("Protocol", "OAL-CPU-01, docs/preregistration.md"),
        ("Report commit", f"{rev}{' (work tree has uncommitted changes)' if dirty else ''}"),
        ("Freeze manifest SHA-256", fz),
        ("Freeze", fz_note),
        (
            "Machine",
            f"{machine.get('platform', '?')}; {machine.get('cpus', '?')} hardware threads"
            + (f"; {machine['cpu_model']}" if machine.get("cpu_model") else ""),
        ),
        ("Thread cap", str(threads)),
        (
            "Interrupted launches",
            "; ".join(lines + resumes) or "none logged, and no unexplained resume",
        ),
        (
            "Earlier evaluation freezes",
            "; ".join(earlier)
            or (
                "none listed by the freeze record"
                if freeze and "earlier_evaluation_freezes" in freeze
                else "not recorded by the freeze record"
                if freeze
                else "no freeze record"
            ),
        ),
    ]
    said = (["; ".join(lines)] if lines else []) + [r[:1].upper() + r[1:] for r in resumes]
    if peaks:
        said.append(
            f"Sampled thread peaks went above {_thread_ceiling(plan)} in {len(peaks)} launch "
            + ("step" if len(peaks) == 1 else "steps")
            + (f"; the plan's configured threads were {over}" if over else "")
        )
    sums = _said(
        "The configured thread sums",
        lambda: literal_thread_sums(launch_records(runs, "eval" if freeze else "dev")),
        lambda w: {},
    )
    statement = thread_sums_statement(sums, _thread_ceiling(plan)) if plan else ""
    if statement and any(v is None or v > _thread_ceiling(plan) for v in sums.values()):
        said.append(statement[:1].upper() + statement[1:])
    # One pointer to the details, after everything that has them.
    integrity = ". ".join(said) + (
        "; details under Engineering measurements" if lines or peaks or statement else ""
    )
    integrity = integrity or "No launch was interrupted"
    if earlier:
        integrity += (
            f". This freeze follows {_count_words(len(earlier)).lower()} earlier evaluation "
            f"freeze{'s' if len(earlier) != 1 else ''} of the same runs directory, listed by its "
            "record; see Provenance"
        )
    toc = "".join(
        f"<li><a href='#exp-{s.letter}'>Experiment {s.letter.upper()}</a> — "
        f"{escape(_verdict(s))}</li>"
        for s in sections
    )
    banner = _said("The rehearsal banner", lambda: _banner(sections, freeze), _undrawn_p)
    rebuilt = after_run_rebuild(freeze, rev)
    if rebuilt:
        sha, where = _said(
            "The original report's hash",
            lambda: original_report(runs, freeze),
            lambda w: (None, w),
        )
        meta.insert(
            2,
            (
                "Original report SHA-256",
                (
                    f"{sha or 'not known'} ({where}). This page is a later build; its own hash "
                    "before path removal and the published hash are told apart under Changed "
                    "after the run"
                ),
            ),
        )
    changed = (
        _drawn_section(
            "changed",
            "Changed after the run",
            lambda: _changed_section(runs, freeze or {}, rev, dirty),
        )
        if rebuilt
        else ""
    )
    after = _said("The entries written after the run", after_run_entries, lambda w: [])
    header = (
        "<header><h1>OAL-CPU-01 evidence package</h1>"
        + str(banner)
        + "".join(f"<p class=lede>{escape(x)}</p>" for x in LEDE)
        + str(_said("The findings at a glance", lambda: _overview(sections, rebuilt), _undrawn_p))
        + f"<p class=notes><strong>Run integrity:</strong> {escape(integrity, quote=False)}.</p>"
        + "<details class=terms open><summary>Terms used throughout</summary><dl>"
        + "".join(f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>" for k, v in GLOSSARY)
        + "</dl></details>"
        "<h3>Evidence labels</h3><p class=muted>Every number carries one of these labels. A "
        "study that is not complete shows no confirmatory verdict. Mock-environment numbers are "
        "refused by the loader and appear nowhere.</p><ul class=legend>"
        + "".join(f"<li>{_ev(k)} <span>{escape(v)}</span></li>" for k, v in EVIDENCE_TEXT.items())
        + "</ul><nav aria-label='Contents'><ol>"
        + ("<li><a href='#changed'>Changed after the run</a></li>" if changed else "")
        + f"{toc}"
        "<li><a href='#gates'>Entry gates</a></li>"
        "<li><a href='#engineering'>Engineering measurements</a></li>"
        "<li><a href='#profile'>Execution profile</a></li>"
        "<li><a href='#placement'>Placement screen</a></li>"
        "<li><a href='#deviations'>Deviation log</a></li>"
        + ("<li><a href='#after-run'>After the run</a></li>" if after else "")
        + "<li><a href='#outputs'>Registered outputs</a></li>"
        "<li><a href='#not-run'>Everything not run</a></li>"
        "<li><a href='#provenance'>Provenance</a></li></ol></nav></header>"
    )
    # "Changed after the run" follows the opening (the findings, the terms, the labels and the
    # contents, which lists it first) and comes before every study.
    body = (
        header
        + changed
        + "".join(
            _drawn_section(
                f"exp-{s.letter}",
                f"Experiment {s.letter.upper()}",
                lambda s=s, i=i: render_section(s, i, protocol_text),
            )
            for i, s in enumerate(sections, start=1)
        )
    )
    try:
        resolved = resolve_outputs(sections, ctx, protocol_text)
        notes = _said(
            "The notes on registered outputs", lambda: output_notes(sections), lambda w: [w]
        )
        outputs = _drawn_section(
            "outputs", "Registered outputs", lambda: _outputs_section(resolved, notes)
        )
    except Exception as e:  # noqa: BLE001
        resolved = []
        why = undrawn("The list of registered outputs", e)
        outputs = _drawn_section("outputs", "Registered outputs", lambda: _undrawn_p(why))
    body += _drawn_section("gates", "Entry gates", lambda: _gates_section(ctx, protocol_text, runs))
    body += _drawn_section(
        "engineering", "Engineering measurements", lambda: _engineering(sections, ctx, runs)
    )
    body += _drawn_section("profile", "Execution profile", lambda: _profile_section(ctx))
    body += _drawn_section("placement", "Placement screen", lambda: _placement_section(ctx))
    body += _drawn_section(
        "deviations",
        "Deviation log",
        lambda: _deviation_section(parse_deviation_log(protocol_text), freeze),
    )
    if after:
        body += _drawn_section(
            "after-run",
            "After the run",
            lambda: _after_run_section(after, len(deviation_entries())),
        )
    body += outputs
    body += _drawn_section(
        "not-run", "Everything not run", lambda: _not_run_section(sections, ctx, resolved)
    )
    body += (
        "<section id=provenance><h2>Provenance</h2><p class=muted>What this report was built "
        "from: the report's commit, the freeze record and the machine, and which raw files are held "
        "back from release; every SHA-256 this report states is of the original bytes, and "
        f"<code>{_f_seal.SCRUB_RECORD}</code> in the published copy gives each file whose "
        "machine paths were replaced with its original and its published SHA-256.</p><dl>"
        + "".join(f"<dt>{escape(k)}</dt><dd>{escape(str(v))}</dd>" for k, v in meta)
        + "</dl>"
        + str(_said("The holdback list", lambda: _release_section(sections), _undrawn_p))
        + "</section>"
    )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        f"<title>OAL-CPU-01 evidence package</title><style>{CSS}{EXTRA_CSS}</style></head>"
        f"<body><main>{body}</main></body></html>\n"
    )


# Raw files under runs/program that a releaser holds back (ruling C; the adviser's release
# conditions): F's release list (oal.program.f_seal.RELEASE_LIST), which names every path under
# runs/program, read here, never copied. Until F's joint model lock and a logged unsealing they
# would let a reader rebuild sealed F values or withheld C detail; the trained weights and
# console logs stay back in every state. The released surfaces are this report, C's report.md
# and E's own report.html, which show none of it.
HELD_BACK: tuple[tuple[str, str], ...] = tuple(
    (pattern, why) for pattern, status, why in _f_seal.RELEASE_LIST if status == _f_seal.HOLD
)
# The program records this report reads beside the study directories, relative to
# runs/program, and what it writes there: every one is in F's release list (test_f_seal).
PROGRAM_RECORDS = (
    "report.html",
    "freeze.json",
    "freeze-dev.json",
    "gates.json",
    "gates-dev.json",
    "plan.json",
    "plan-dev.json",
    "steps.jsonl",
    "steps-dev.jsonl",
    "timings.json",
    "timings-dev.json",
    "f/eval/c_admission.json",
    *TORN_RECORDS,
    "profile/profile.json",
    "placement/analysis.json",
)


def _release_section(sections: Sequence[Section]) -> str:
    """Which raw files a releaser holds back (:data:`HELD_BACK`): while F's joint model lock is
    pending, every one of them; after a logged unsealing under a verified lock, the same files
    stay back and the sealed values reach readers only through this report."""
    f = next((s for s in sections if s.letter == "f"), None)
    pending = f is None or f.status.state == "not_run" or bool(f.sealed)
    # A study whose held-out run left no row has no report of its own to release.
    unrun = {s.letter for s in sections if s.held_out}
    own = [
        what
        for x, what in (
            ("c", "C's own report (runs/program/c/eval/report.md)"),
            ("e", "E's own report (runs/program/e/eval/report.html)"),
        )
        if x not in unrun
    ]
    intro = (
        "F's joint model lock is pending, so its values stay sealed. The raw files below, under "
        "runs/program, are not released until the lock, because each would reveal what it "
        "protects. Trained weights and console logs stay back in every state. Released now: "
        + ", ".join(["this report (runs/program/report.html)", *own])
        + " and the run records the protocol releases."
        if pending
        else "F's values were unsealed under a verified model lock and are shown in this report. "
        "The raw files below, under runs/program, stay held back, each for the reason given."
    )
    c = next((s for s in sections if s.letter == "c" and s.run_dir and not s.held_out), None)
    c_text = c_release_text(_json(Path(c.run_dir) / "analysis.json")) if c else ""
    # A list, not a table: a pattern and its reason stay readable side by side at any width.
    items = "".join(f"<li><code>{escape(p)}</code>: {escape(w)}</li>" for p, w in HELD_BACK)
    return (
        f"<h3 id=holdback>Held back from release</h3><p>{escape(intro)}</p>"
        f"<ul class=holdback>{items}</ul>" + (f"<p>{escape(c_text)}</p>" if c_text else "")
    )


def build_report(
    runs: Path,
    out: Path | None = None,
    *,
    protocol: Path = PROTOCOL,
    studies: Mapping[str, Study] | None = None,
) -> tuple[str, list[Section]]:
    """Collect every experiment and render the page; write it to ``out`` when given.
    Returns the page and the sections it was built from."""
    text = protocol.read_text(encoding="utf-8")
    sections, ctx = collect(runs, text, studies)
    html = render(sections, ctx, runs, text)
    check_citations(html, log_entries())
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    return html, sections


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--protocol", type=Path, default=PROTOCOL)
    ap.add_argument(
        "--strict",
        action="store_true",
        help=f"fail on any part that cannot be drawn, a figure's text outside its box included "
        f"(also {STRICT_ENV}=1; the tests and the gate build this way)",
    )
    args = ap.parse_args(argv)
    out = args.out or args.runs / "report.html"
    if args.strict:
        os.environ[STRICT_ENV] = "1"
    try:
        _, sections = build_report(args.runs, out, protocol=args.protocol)
    except Exception as e:
        if not refusal(e):
            raise
        print(f"report refused: {e}", file=sys.stderr)
        return 2
    for s in sections:
        print(f"{s.letter.upper()}: {state_word(s.status)} — {s.status.reason}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import report as _module  # noqa: PLW0406

    sys.exit(_module.main())
