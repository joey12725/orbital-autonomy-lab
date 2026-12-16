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
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from html import escape, unescape
from pathlib import Path

from ..report.html import CSS
from . import NOT_AVAILABLE, Claim, Fragment, Status, Study

REPO = Path(__file__).resolve().parents[3]
PROTOCOL = REPO / "docs" / "preregistration.md"
LETTERS = ("a", "b", "c", "d", "e", "f")
SPLITS = ("eval", "dev")
EVIDENCE_TEXT = {
    "measured": "Measured on this machine: elapsed time, throughput, memory.",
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
# Entry gates (protocol section 1.2) each experiment needs before evaluation.
GATES = {
    "a": ("G0", "G1"),
    "b": ("G0", "G2"),
    "c": ("G0", "G3", "G4"),
    "d": ("G0", "G3"),
    "e": ("G0", "G5"),
    "f": ("G0", "G4"),
}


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
                'and an age-capable comparator; otherwise "five-point gain not excluded", even '
                "on a large positive estimate. All five contrasts and diagnostics are published."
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
    label = STATE_TEXT[status.state].lower()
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
        cols = (
            ("policy", "policy"),
            ("parents", "parents"),
            ("mean_split_share", "split share"),
            ("mean_on_time_share", "on-time share"),
            ("vs_local_pp", "vs local (pp)"),
            ("vs_static_pp", "vs static (pp)"),
            ("vs_rstar_pp", "vs R* (pp)"),
            ("p5_split_share", "p5"),
            ("bottom5_mean_split_share", "bottom 5%"),
            ("hard_violations", "violations"),
            ("reserve_crossings", "reserve crossings"),
        )
        html = _table(
            [c[1] for c in cols],
            [[r.get(k, "") for k, _ in cols] for r in agg],
            numeric=set(range(1, len(cols))),
        )
        cap = (
            f"Table A1, primary aggregate (nine ample conditions, weight 1/9 each). Intervals "
            f"are Bonferroni-adjusted over 15 comparisons. {len(rows)} rows in "
            f"analysis/table_a1.csv include every condition."
        )
        return [Fragment("table", html, cap, "simulated", st)]

    def figures(self, run_dir: Path) -> list[Fragment]:
        st = self.status(run_dir).state
        d = run_dir / "analysis"
        out = []
        for name, cap in (
            ("fig_a1_vs_local.svg", "Figure A1: paired differences against local-only."),
            ("fig_a1_vs_static.svg", "Figure A1: paired differences against static placement."),
            ("fig_a3_vs_local.svg", "Figure A3: distribution of paired outcomes, vs local."),
            ("fig_a3_uncut.svg", "Figure A3: the uncut comparison, shown separately."),
        ):
            f = _svg_fragment(d / name, cap, "simulated", st)
            if f:
                out.append(replace(f, html=self._legend(run_dir, f.html) + f.html))
        return out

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

    def figure_a2_note(self, run_dir: Path) -> str:
        s = self._summary(run_dir) or {}
        check = s.get("staging_inclusion") or s.get("a2_nesting")
        if isinstance(check, Mapping) and check.get("passed") is True:
            return ""
        return (
            "Figure A2 (finished, staged and accepted shares) is withheld: the analysis records "
            "no passing accepted ⊆ staged ⊆ finished inclusion check by attempt (amendment 5). "
            "Missing staging evidence blocks Figure A2 independently of the other outputs."
        )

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
        return [Claim(d, r, outcome, "simulated", st.state, str(s.get("verdict", "")))]

    def cost(self, run_dir: Path) -> dict | None:
        s = self._summary(run_dir) or {}
        c = s.get("cost")
        if not c or not c.get("worker_seconds_per_scored_row"):
            return None
        return {
            "seconds_per_unit": float(c["worker_seconds_per_scored_row"]),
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

    def tables(self, run_dir: Path) -> list[Fragment]:
        st = self.status(run_dir).state
        s = self._summary(run_dir)
        if not s:
            return []
        rng = [
            [
                r["policy"],
                r["workload"],
                r["relay"],
                r["deadline_mode"],
                r["statement"],
                r.get("reason", ""),
            ]
            for r in s.get("ranges", [])
            if r.get("deadline_mode") == "fixed"
        ]
        html = _table(
            ("policy", "workload", "relay", "deadline", "demonstrated range", "first failure"),
            rng,
        )
        cap = (
            f"Longest demonstrated gap per curve, fixed deadlines (principal). "
            f"{escape(str(s.get('label', '')))} Table B1 with every cell is in report/table_b1.*"
        )
        out = [Fragment("table", html, cap, "simulated", st)]
        cap_rows = [
            [
                c.get("workload", ""),
                reg.get("relay", ""),
                f"{reg.get('offered_load_ratio', float('nan')):.3f}",
                reg.get("available_bytes_per_contact", ""),
            ]
            for c in s.get("capacity") or []
            for reg in c.get("regimes", [])
        ]
        if cap_rows:
            out.append(
                Fragment(
                    "table",
                    _table(
                        ("workload", "relay", "offered-load ratio", "bytes per contact"),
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
            ("figure_b3.svg", "Figure B3: failure components by gap."),
        ):
            f = _svg_fragment(d / name, cap, "simulated", st)
            if f:
                out.append(f)
        return out

    def claims(self, run_dir: Path) -> list[Claim]:
        st = self.status(run_dir)
        if st.state != "complete":
            return not_available("b", st)
        s = self._summary(run_dir) or {}
        fixed = [r for r in s.get("ranges", []) if r.get("deadline_mode") == "fixed"]
        out = []
        d, rule = DECISIONS["b"][0]
        for r in fixed:
            out.append(
                Claim(
                    f"{d}: {r['policy']}, {r['workload']}/{r['relay']}",
                    rule,
                    r["statement"],
                    "simulated",
                    st.state,
                    r.get("reason", ""),
                )
            )
        g = {
            (r["policy"], r["workload"], r["relay"]): r.get("longest_demonstrated_gap_min")
            for r in fixed
        }

        def longer(a, b):
            return a is not None and (b is None or a > b)

        regimes = sorted({(w, rel) for _, w, rel in g})
        hits = [
            f"{w}/{rel}"
            for w, rel in regimes
            if longer(g.get(("query_deadline", w, rel)), g.get(("trust", w, rel)))
            and longer(g.get(("query_deadline", w, rel)), g.get(("query_first", w, rel)))
        ]
        d2, r2 = DECISIONS["b"][1]
        out.append(
            Claim(
                d2,
                r2,
                ("longer demonstrated range in " + ", ".join(hits)) if hits else "not observed",
                "simulated",
                st.state,
                "A difference between two ranges does not by itself establish superiority.",
            )
        )
        return out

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
                    p.get("reason", ""),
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
                "Periodic-state contrasts (amendment 7): eligible only if every arm converged "
                "on all eight development parents; a verdict only on all 64 evaluation parents.",
                "simulated",
                st,
            )
        )
        # Ruling F: a transient-state warning on the 24-cycle block; neither block is service
        # evidence without a passed G5.
        se = em.service_note(a)
        warning = str(a.get("transient_warning") or em.TRANSIENT_WARNING)
        for key, contrasts, cap in (
            (
                "unconditional",
                em.CONFIRMATORY,
                f"{a.get('unconditional_label', '')}. {warning[0].upper()}{warning[1:]}. {se}",
            ),
            (
                "sensitivity",
                em.SENSITIVITY,
                f"Cold-start sensitivities, never averaged into the periodic outcome. {se}",
            ),
        ):
            rows = []
            for c in contrasts:
                e = (a.get(key) or {}).get(c.name)
                if not e:
                    rows.append([c.label, "unavailable", "", "", ""])
                    continue
                rows.append(
                    [
                        e.get("label", c.label),
                        e.get("parents", ""),
                        f"{e['estimate']:+.2f}",
                        ci(e.get("adjusted")),
                        ci(e.get("nominal")),
                    ]
                )
            if rows:
                html = _table(
                    ("contrast", "parents", "estimate (points)", "98.33%", "95%"),
                    rows,
                    numeric={1, 2, 3, 4},
                )
                out.append(Fragment("table", html, cap or key, "simulated", st))
        cm = a.get("convergence_matrix") or {}
        arms = sorted({arm for p in cm.values() for arm in p})
        if cm:
            # One row per arm (the per-parent matrix is in analysis.json): how many parents
            # converged at the incident, and how often each criterion failed.
            rows = []
            for arm in arms:
                cells = [cm[seed].get(arm) or {} for seed in cm]
                ok = sum(1 for c in cells if c.get("at_incident"))
                fails: dict[str, int] = {}
                missing = 0
                for c in cells:
                    if c.get("at_incident"):
                        continue
                    if not c:
                        missing += 1
                    for k in c.get("failing") or []:
                        fails[k] = fails.get(k, 0) + 1
                why = ", ".join(f"{k} {n}" for k, n in sorted(fails.items()))
                if missing:
                    why += (", " if why else "") + f"missing {missing}"
                rows.append([arm, f"{ok} of {len(cells)}", why or "none"])
            out.append(
                Fragment(
                    "table",
                    _table(
                        ["arm", "parents converged at the incident", "failing criterion (parents)"],
                        rows,
                    ),
                    "Convergence of every E1 arm at the incident (cycles 22-24 within "
                    "tolerance), per arm: parents converged, and how many parents failed each "
                    "criterion (a parent can fail several). The per-parent matrix is in "
                    "analysis.json (convergence_matrix).",
                    "simulated",
                    st,
                )
            )
        diag = a.get("diagnostics") or {}
        if diag:
            html = em.diagnostics_table(diag)
            html = html.removeprefix("<div class=table-wrap>").removesuffix("</div>")
            if html.startswith("<table>"):
                out.append(
                    Fragment(
                        "table",
                        html,
                        "Power and heat diagnostics per arm, means over parents: time at "
                        "reserve (any power latch) and time thermally throttled are separate.",
                        "simulated",
                        st,
                    )
                )
        return out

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
                        f"Paired storage-factor plot, E1 {cooling} cooling.",
                        "simulated",
                        st,
                    )
                )
        svg = em.bottleneck_plot(em.diagnostics(rows))
        if svg:
            out.append(Fragment("figure", svg, "Bottleneck decomposition by arm.", "simulated", st))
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
                            str(p.get("reason", "not converged"))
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
        "exact_coverage": f"{cov.get('parents', '?')} parents × {cov.get('cells', '?')} cells × "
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
        [k, _num4(v.get("weighted_mean")), f"{v['minus_rule_points']:+.2f}", v.get("parents", "")]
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
        ("oracle", "oracle (best action, full information)"),
        ("information_optimal", "information-optimal"),
        ("age_blind", "age-blind"),
        ("message_blind", "message-blind"),
    )
    hrow = [[label, _num4(head.get(k))] for k, label in names if head.get(k) is not None]
    if hrow:
        out.append(
            Fragment(
                "table",
                _table(("best achievable policy", "weighted mean split share"), hrow, {1}),
                f"Headroom over {head.get('parents', '?')} parents: the best weighted mean "
                "split share (0 to 1) achievable with full information and with less of it. "
                "The gaps bound what contrasts 1 to 3 can show in this population.",
                ev,
                st,
            )
        )
    return out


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
        planned = 128 if run_dir.name == "dev" else 1024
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
        rows = sorted(pol.items(), key=lambda kv: -float(kv[1].get("weighted_mean") or 0))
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
                f"share per policy, {a.get('parents')} parents x 8 cells ({a.get('label')}).",
                ev,
                st,
            )
        ]
        con = a.get("contrasts") or {}
        if con:
            out.append(
                Fragment(
                    "table",
                    _table(
                        ["contrast", "estimate (points)", "99% lower", "99% upper", "n"],
                        [
                            [
                                k,
                                f"{v.get('estimate', 0):+.2f}",
                                f"{v.get('lower', 0):+.2f}",
                                f"{v.get('upper', 0):+.2f}",
                                str(v.get("n", "")),
                            ]
                            for k, v in con.items()
                        ],
                    ),
                    "Experiment C contrasts, weighted cells, two-sided 99% paired bootstrap "
                    "intervals over parents. Contrast 1: "
                    f"{(a.get('exclusion_rule') or {}).get('c1_reading', '')}.",
                    ev,
                    st,
                )
            )
        out.extend(c_diagnostics(a, ev, st))
        return out

    def figures(self, run_dir: Path) -> list[Fragment]:
        return []

    def claims(self, run_dir: Path) -> list[Claim]:
        st = self.status(run_dir)
        if st.state != "complete":
            return not_available("c", st)
        a = self._analysis(run_dir) or {}
        d, r = DECISIONS["c"][0]
        return [Claim(d, r, str(a.get("verdict", "")), "simulated", st.state)]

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
            "label": f"measured on this {'development' if run_dir.name == 'dev' else 'held-out'} "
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
            body = [
                [
                    _d_policy(r),
                    r.get("checkpoint", ""),
                    r.get("n_parents", ""),
                    _f3(r.get("mean_split_share")),
                    _f3(r.get("worst5_mean")),
                    _f3(r.get("p05")),
                    _pp_ci(r, "minus_init"),
                    _pp_ci(r, "minus_rstar"),
                    r.get("applied_mismatch", ""),
                    r.get("hard_violations", ""),
                ]
                for r in rows
            ]
            out.append(
                Fragment(
                    "table",
                    _table(
                        (
                            "policy",
                            "checkpoint",
                            "parents",
                            "mean split share",
                            "worst 5% mean",
                            "5th percentile",
                            "final minus initial (pp)",
                            "minus R* (pp)",
                            "applied mismatches",
                            "hard violations",
                        ),
                        body,
                        numeric=set(range(2, 10)),
                    ),
                    f"{rep.get('caption', '')} Greedy evaluation on the same "
                    f"{rows[0].get('n_parents', '?')} evaluation parents for every policy. Split "
                    "share is a fraction from 0 to 1; differences are percentage points (pp) of "
                    f"split share. {how} {rep.get('no_ordering', '')}",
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
        return [Fragment("figure", html, d_rl.curve_caption(), ev, st)]

    def claims(self, run_dir: Path) -> list[Claim]:
        from . import d_rl

        st = self.status(run_dir)
        if st.state != "complete":
            return not_available("d", st)
        d, r = DECISIONS["d"][0]
        return [Claim(d, r, "pilot reported, no ranking", "pilot", st.state, d_rl.NO_ORDERING)]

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


def f_dryrun(run_dir: Path, freeze: Mapping) -> tuple[str, str] | None:
    """The exact-resume dry run (``dryrun.json``, written by run_f.sh after the freeze record)
    as ``(result, why)``: ``pass`` only when it passed, resumed in a fresh process and ran on
    the frozen Qwen export; None when there is no file. A file that also holds the runner's
    trailing verdict line is read up to the end of its JSON object."""
    p = run_dir / "dryrun.json"
    if not p.exists():
        return None
    try:
        doc, _ = json.JSONDecoder().raw_decode(p.read_text(encoding="utf-8").lstrip())
    except (OSError, ValueError):
        return "fail", "dryrun.json holds no readable JSON object"
    if not isinstance(doc, Mapping):
        return "fail", "dryrun.json holds no JSON object"
    frozen = ((freeze.get("exports") or {}).get("qwen") or {}).get("dataset_sha256")
    used = (doc.get("dataset") or {}).get("dataset_sha256")
    if not frozen or used != frozen:
        return "unverified", "dryrun.json ran on other rows than the frozen Qwen export"
    checks = doc.get("checks") or {}
    bad = sorted(k for k, v in checks.items() if v is not True)
    if doc.get("passed") is True and checks.get("resumed_in_fresh_process") is True and not bad:
        return "pass", "dryrun.json: passed, resumed in a fresh process, on the frozen export"
    return "fail", "dryrun.json: " + (", ".join(bad) + " failed" if bad else "not passed")


def _gate_need(g: Mapping) -> str:
    if "min" in g:
        return f"at least {g['min']}"
    if "max" in g:
        return f"at most {g['max']}"
    return str(g.get("required", ""))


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
            row = [name, result, need]
            if values:
                v = values.get(name, {}).get("value")
                row.append("" if v is None else (f"{v:.4f}" if isinstance(v, float) else v))
            rows.append(row + [note])
        head = ["check", "result", "required"] + (["value (unsealed)"] if values else []) + ["kind"]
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
                _table(head, rows, numeric={3} if values else ()),
                cap,
                "measured",
                st,
            )
        ]
        lock = disc.lock if disc.state in (F_LOCKED, F_UNSEALED) else None
        if lock:
            crow = []
            for name, c in sorted((lock.get("contenders") or {}).items()):
                if c.get("status") == "locked":
                    seeds = ", ".join(str(s) for s in c.get("seeds") or [])
                    n_ck = len(c.get("checkpoints") or {})
                    crow.append(
                        [
                            name,
                            "locked",
                            f"prediction seeds {seeds}; {n_ck} checkpoints hashed",
                        ]
                    )
                else:
                    crow.append([name, str(c.get("status")), str(c.get("reason", ""))])
            out.append(
                Fragment(
                    "table",
                    _table(("contender", "model lock", "seeds or reason"), crow),
                    f"Model lock ({lock.get('created', '?')}): every planned contender locked "
                    "or irrevocably withdrawn before any sealed value is shown. A withdrawn "
                    "contender is never scored.",
                    "measured",
                    st,
                )
            )
        if disc.state == F_UNSEALED:
            out.extend(self._baselines(disc.sealed or {}, st))
        return out

    @staticmethod
    def _baselines(sealed: Mapping, st: str) -> list[Fragment]:
        base = sealed.get("baselines") or {}
        table = base.get("table") or {}
        rows = []
        for split, subs in table.items():
            for sub, preds in subs.items():
                for name, s in preds.items():
                    if not s.get("rows"):
                        continue
                    rows.append(
                        [
                            f"{split}, {sub.replace('_', '-')} rows",
                            F_BASELINE_NAMES.get(name, name),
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
                        "baseline",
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
                f"(training-majority type: {base.get('majority_type', '?')}). Accuracies are "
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
        return [
            Claim(
                d,
                r,
                str(rental.get("decision", "no-go")),
                "measured",
                st.state,
                ", ".join(why) + "." + (f" Scope of any pass: {scope}." if scope else ""),
            )
        ]

    def cost(self, run_dir: Path) -> dict | None:
        # Wall time of the whole build only: a per-decision cost would release the row count.
        c = (self._freeze(run_dir) or {}).get("cost_measured") or {}
        if not c.get("corpus_wall_s"):
            return None
        return {
            "seconds_per_unit": float(c["corpus_wall_s"]),
            "unit": "corpus build (wall time)",
            "threads": 0,
            "label": "measured",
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


def _gate_ok(
    gates: Mapping | None, names: Sequence[str], freeze: Mapping | None = None
) -> tuple[bool, str]:
    if not gates:
        return False, "no gate record (gates.json)"
    if freeze and gates.get("git_revision") != freeze.get("git_revision"):
        return False, "the gate record is not for the frozen commit"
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


def collect(
    runs: Path, protocol_text: str, studies: Mapping[str, Study] | None = None
) -> tuple[list[Section], dict]:
    """Ask every experiment for its interface and apply the not-available table."""
    freeze = _json(runs / "freeze.json")
    gates = _json(runs / "gates.json")
    secs = protocol_sections(protocol_text)
    out = []
    for letter in LETTERS:
        study = (studies or {}).get(letter) or study_for(letter, protocol_text)
        eval_dir, dev_dir = runs / letter / "eval", runs / letter / "dev"
        for d in (eval_dir, dev_dir):
            check_run_dir(d)
        ev = study.status(eval_dir)
        dv = study.status(dev_dir)
        notes: list[str] = []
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
            st = Status(st.state, st.counts, st.reason, tuple(dict.fromkeys(st.qualifiers)))
        elif dv.state != "not_run":
            split, st, run_dir = "dev", dv, dev_dir
            if st.state != "development":
                st = Status("development", st.counts, st.reason, st.qualifiers)
        else:
            split, st, run_dir = "none", ev if ev.reason else dv, eval_dir
        if letter == "a" and isinstance(study, AStudy):
            under = study.underpowered(dev_dir)
            if under:
                notes.append(
                    "Flagged underpowered before opening (development sizing exceeds 1,024 "
                    "parents): " + "; ".join(under)
                )
            if split != "none":
                note = study.figure_a2_note(run_dir)
                if note:
                    notes.append(note)
        claims = study.claims(run_dir) if st.state == "complete" else not_available(letter, st)
        tables = study.tables(run_dir) if split != "none" else []
        figures = [_with_desc(f) for f in study.figures(run_dir)] if split != "none" else []
        for f in (*tables, *figures):
            _check_fragment(f)
        sec = secs.get(letter)
        out.append(
            Section(
                letter=letter,
                title=sec.title if sec else letter.upper(),
                question=sec.question if sec else "",
                status=st,
                split=split,
                dev_status=dv if split == "eval" else None,
                claims=claims,
                tables=tables,
                figures=figures,
                limits=study.limits(),
                notes=notes,
            )
        )
    ctx = {
        "freeze": freeze,
        "freeze_dev": _json(runs / "freeze-dev.json"),
        "plan": _json(runs / "plan.json") or _json(runs / "plan-dev.json"),
        "gates": gates or _json(runs / "gates-dev.json"),
        "timings": _json(runs / "timings.json") or _json(runs / "timings-dev.json"),
        "studies": {letter: (studies or {}).get(letter) for letter in LETTERS},
    }
    return out, ctx


def _with_desc(f: Fragment) -> Fragment:
    """A figure's own description (what its marks and intervals are, the SVG ``<desc>``) is
    part of its caption, where print and every reader see it, not only a tooltip."""
    m = re.search(r"<desc>(.*?)</desc>", f.html, flags=re.DOTALL)
    desc = unescape(m.group(1)).strip() if m else ""
    if not desc or desc in f.caption:
        return f
    return replace(f, caption=f"{f.caption.rstrip()} {desc}")


_FORBIDDEN = re.compile(
    r"<script|\bhref\s*=\s*[\"']?(?:https?:)?//|\bsrc\s*=|@import|url\(", re.IGNORECASE
)


def _check_fragment(f: Fragment) -> None:
    """A fragment must be self-contained: no script, no external link or asset."""
    if _FORBIDDEN.search(f.html):
        raise ValueError(f"fragment {f.caption!r} references an external asset or script")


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
nav ol{margin:4px 0;padding-left:20px}
details summary{cursor:pointer;color:var(--ink2)}
td:first-child{white-space:normal;overflow-wrap:normal;min-width:7em}
.table-wrap td:first-child,.table-wrap th:first-child{position:sticky;left:0;
background:var(--surface)}
.panels{display:flex;flex-wrap:wrap;gap:8px 16px}.panels svg{flex:1 1 280px;max-width:420px}
.line{fill:none}.line.s1{stroke:var(--s1)}.line.s2{stroke:var(--s2)}.line.s3{stroke:var(--s3)}
@media (max-width:640px){figure .chart-box>svg{min-width:480px}td.prose{min-width:14em}}
@media print{:root{color-scheme:light;--surface:#fff;--page:#fff;--ink:#191919;--ink2:#555;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--neutral:#8a8a8a;--s1:#257de0;
--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;
--measured:#006c10;--simulated:#1757ac;--illustrative:#8a5a00}
html,body{font-size:11px}body{background:#fff}main{max-width:none;padding:0}
section,header{border:0;padding:0;margin:0 0 12px}.table-wrap{overflow:visible}
table{font-size:9px}th,td{padding:2px 4px}figure,tr{break-inside:avoid}
.table-wrap td:first-child,.table-wrap th:first-child{position:static}}
"""


def _ev(label: str) -> str:
    return f"<span class='ev ev-{escape(label)}'>{escape(label)}</span>"


def _status_line(sec: Section) -> str:
    st = sec.status
    label = STATE_TEXT[st.state]
    counts = ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in st.counts.items())
    quals = "".join(f" · {escape(q)}" for q in st.qualifiers)
    split = {"eval": "held-out evaluation", "dev": "development seeds", "none": "no run"}[sec.split]
    return (
        f"<p class=first><span class='state state-{st.state}'>{escape(label)}.</span> "
        f"{escape(st.reason)}{quals}. <span class=muted>({escape(split)}"
        f"{'; ' + escape(counts) if counts else ''})</span></p>"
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
            "gives the job to the linked neighbour advertising the most free slots."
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
            "an E arm: E1 periodic operation, cooling family (nominal or tight) and battery "
            "storage factor (1.25 = 125% of base capacity)."
        ),
    ),
    (
        r"\bE2 cold start|\bE2-",
        "E2",
        "equal fractional cold start: every factor starts at 90% of capacity.",
    ),
    (
        r"\bE3 cold start|\bE3-",
        "E3",
        "equal absolute energy cold start: every factor starts with the same stored energy.",
    ),
    (r"\bIPPO\b", "IPPO", "independent proximal policy optimisation, one learner per node."),
    (r"Recurrent IPPO", "Recurrent IPPO", "IPPO with a recurrent (memory) policy."),
    (
        r"Independent Double DQN",
        "Independent Double DQN",
        "double deep Q-learning, one learner per node.",
    ),
    (r"\(pp\)|\bpp\b", "pp", "percentage points of split share (share × 100)."),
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
                    f"{' — ' + escape(c.detail) if c.detail else ''}</p></div>"
                )
            continue
        head = cs[0].decision.split(":")[0]
        rows = "".join(
            f"<tr><td>{escape(c.decision.split(':', 1)[-1].strip())}</td>"
            f"<td><strong>{escape(c.outcome)}</strong></td>"
            f"<td{_prose(c.detail)}>{escape(c.detail)}</td></tr>"
            for c in cs
        )
        parts.append(
            f"<div class=claim><p><strong>{escape(head)}</strong> {_ev(cs[0].evidence)} "
            f"<span class=muted>({len(cs)} decisions under one rule)</span></p>"
            f"<p class=notes>{escape(rule)}</p><div class=table-wrap><table><thead><tr>"
            "<th scope=col>decision</th><th scope=col>result</th><th scope=col>why</th>"
            f"</tr></thead><tbody>{rows}</tbody></table></div></div>"
        )
    return parts


def render_section(sec: Section, number: int, protocol_text: str = "") -> str:
    """One experiment, answer first: the status, the registered question, the result of every
    registered decision in its registered words (the primary hypothesis first), what the study
    cannot establish, the names it uses, and only then the tables and figures, numbered in the
    protocol's scheme."""
    st = sec.status
    parts = [f"<section id='exp-{sec.letter}' aria-labelledby='h-{sec.letter}'>"]
    parts.append(
        f"<h2 id='h-{sec.letter}'>Experiment {sec.letter.upper()} — {escape(sec.title)}</h2>"
    )
    parts.append(_status_line(sec))
    if sec.dev_status is not None and sec.dev_status.state != "not_run":
        parts.append(
            f"<p class=notes>Development run: {escape(STATE_TEXT[sec.dev_status.state])}, "
            f"{escape(sec.dev_status.reason)}.</p>"
        )
    if sec.question:
        q = "".join(
            f"<p>{inline_md(p)}</p>" for p in re.split(r"\n\s*\n", sec.question) if p.strip()
        )
        parts.append(f"<h3>Question</h3>{q}")
    answer = ["<h3>Pre-registered decision rule and result</h3>"]
    if st.state != "complete":
        answer.append(
            f"<p><strong>No confirmatory verdict.</strong> The study is "
            f"{escape(STATE_TEXT[st.state].lower())}: {escape(st.reason)}. Every decision "
            f"below is <em>{NOT_AVAILABLE}</em>.</p>"
        )
    answer += _claims_html(sec.claims)
    if sec.limits:
        answer.append(
            f"<div class=limits><h3>What it cannot establish</h3><p>{inline_md(sec.limits)}</p>"
            "</div>"
        )
    for n in sec.notes:
        answer.append(f"<p class=notes>{escape(n)}</p>")
    evidence = []
    if sec.tables or sec.figures:
        lab = "Development diagnostics" if st.state == "development" else "Tables and figures"
        evidence.append(f"<h3>{lab}</h3>")
        if st.state != "complete":
            evidence.append(
                "<p class=notes>These describe the run as it stands. They are not evidence "
                "for any pre-registered decision.</p>"
            )
    sec_text = protocol_sections(protocol_text).get(sec.letter) if protocol_text else None
    mentions = " ".join(
        [*(f.caption for f in (*sec.tables, *sec.figures)), *sec.notes, sec.question]
        + ([_protocol_body(protocol_text, sec.letter)] if sec_text else [])
    )
    for (num, cap), f in zip(
        number_fragments(sec.letter, "table", sec.tables, mentions), sec.tables
    ):
        evidence.append(
            f"<figure><figcaption>{_ev(f.evidence)} <strong>{num}.</strong> "
            f"{escape(cap)}</figcaption><div class=table-wrap>{f.html}</div></figure>"
        )
    for (num, cap), f in zip(
        number_fragments(sec.letter, "figure", sec.figures, mentions), sec.figures
    ):
        evidence.append(
            f"<figure><div class=chart-box>{f.html}</div><figcaption>{_ev(f.evidence)} "
            f"<strong>{num}.</strong> {escape(cap)}</figcaption></figure>"
        )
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


def interrupted_launches(rows: Sequence[Mapping]) -> list[dict]:
    """Launches that did not end normally: a row with status ``crashed``, and a start row that
    no later row of the same step closes (matched by pid when both record one)."""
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
            same = [s for s in starts if r.get("pid") is not None and s.get("pid") == r.get("pid")]
            start = same[-1] if same else starts[-1]
            starts.remove(start)
        if str(r.get("status", "")).lower() == "crashed":
            out.append({**start, **r, "interruption": "crashed"})
    for starts in open_.values():
        out += [{**s, "interruption": "no end recorded"} for s in starts]
    return out


def _interrupted_html(rows: Sequence[Mapping], mode: str) -> str:
    items = []
    for r in rows:
        when = r.get("started_utc") or r.get("utc") or r.get("created_utc") or "?"
        pid = f", pid {r['pid']}" if r.get("pid") is not None else ""
        cost = [
            f"{r['wall_s']:,.1f} s wall" if isinstance(r.get("wall_s"), (int, float)) else "",
            f"{r['cpu_s']:,.1f} s CPU" if isinstance(r.get("cpu_s"), (int, float)) else "",
        ]
        cost_s = "; ".join(c for c in cost if c)
        if r["interruption"] == "crashed":
            why = f"crashed{': ' + str(r['reason']) if r.get('reason') else ''}"
        else:
            why = (
                "started, and no end was ever recorded: the launch was interrupted (power loss, "
                "a kill, an out-of-memory kill) or was still running when this report was built"
            )
        items.append(
            f"<li>{escape(mode)} step <strong>{escape(str(r.get('name', '?')))}</strong>, "
            f"started {escape(str(when))}{escape(pid)}: {escape(why)}"
            f"{'; measured before it ended: ' + escape(cost_s) if cost_s else ''}.</li>"
        )
    return "".join(items)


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
            threads = c.get("threads") or _step_threads(steps[split], letter)
            context = [f"{threads} threads" if threads else "threads not recorded"]
            if c.get("peak_rss_mib"):
                context.append(f"peak RSS {c['peak_rss_mib']:,.0f} MiB")
            label = str(c.get("label") or "")
            if (
                label
                and not label.startswith(("measured (this machine", "measured"))
                or ("project" in label or "calibration" in label)
            ):
                context.append(label)
            rows.append(
                [
                    f"Experiment {letter.upper()} ({'held-out' if split == 'eval' else 'development'} run)",
                    f"{per} CPU per {c['unit']}",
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
    for mode in SPLITS:
        ends = [r for r in steps[mode] if not _is_start(r)]
        ends.sort(key=lambda r: order.get(str(r.get("name", "")).split("@")[0], len(order)))
        for step in ends:
            # Ruling G: actual threads, CPU, peak memory, failures and restarts of every launch.
            extra = [
                f"{step['cpu_s']:,.1f} s CPU" if step.get("cpu_s") is not None else None,
                f"peak {step['peak_rss_mib_process']:,.0f} MiB"
                if step.get("peak_rss_mib_process") is not None
                else None,
                f"{step['restarts']} restarts" if step.get("restarts") else None,
                f"{len(step['failures'])} failures" if step.get("failures") else None,
                step.get("status"),
            ]
            rows.append(
                [
                    f"run_all {'' if mode == 'eval' else 'development '}step {step.get('name')}",
                    f"{step.get('wall_s', 0):,.1f} s wall",
                    _ev("measured" if mode == "eval" else "development"),
                    "; ".join(
                        [f"exit {step.get('exit')}, {step.get('threads', '?')} threads"]
                        + [x for x in extra if x]
                    ),
                ]
            )
    parts = ["<section id=engineering><h2>Engineering measurements</h2>"]
    parts.append(
        "<p>On this machine, at the commits named in each run's own record. Each row carries "
        f"its label: {_ev('measured')} on a held-out run or a run_all launch, "
        f"{_ev('development')} measured on a development run, {_ev('projected')} arithmetic "
        "from measured costs, not a measurement. Host timings describe the machine under its "
        "load at the time; they are not policy costs and support no policy comparison. "
        "Geometry measurements belong here only (amendment 9) and none are recorded in the run "
        "directories.</p>"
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
            f"<div class=table-wrap><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody>"
            "</table></div>"
        )
    else:
        parts.append("<p>No measurements recorded.</p>")
    gone = {mode: interrupted_launches(steps[mode]) for mode in SPLITS}
    parts.append("<h3>Interrupted launches</h3>")
    if any(gone.values()):
        parts.append(
            "<p>These launches did not end normally. Their cost is missing from, or only partly "
            "in, the rows above, and the runs they belong to were resumed.</p><ul>"
            + "".join(
                _interrupted_html(gone[m], "held-out" if m == "eval" else "development")
                for m in SPLITS
            )
            + "</ul>"
        )
    else:
        parts.append(
            "<p>None recorded: every launch in the step records has an end. (Records written "
            "before launches logged their start cannot show a launch that was killed outright.)"
            "</p>"
        )
    for split in SPLITS:
        a = _json(runs / "c" / split / "analysis.json") or {}
        origin = c_stage_origins(a)
        if origin:
            parts.append(
                f"<h3>Experiment C ({'held-out' if split == 'eval' else 'development'} run): "
                "where each stage was measured</h3><p class=notes>C's projected cost adds these "
                "stage times. A stage reused from an earlier invocation carries that "
                "invocation's time and host load, so after a resume the projection mixes "
                "invocations.</p><div class=table-wrap>"
                + _table(("stage", "wall time", "measured in"), origin, numeric={1})
                + "</div>"
            )
    plan = ctx.get("plan")
    if plan:
        prow = [
            [
                e.upper(),
                p.get("tier", ""),
                p.get("threads", ""),
                "not measured"
                if p.get("projected_minutes") is None
                else p.get("projected_minutes"),
                p.get("reason", ""),
            ]
            for e, p in sorted(
                (plan.get("experiments") or {}).items(),
                key=lambda kv: _plan_order(ctx).index(kv[0]) if kv[0] in LETTERS else 99,
            )
        ]
        parts.append(
            "<h3>Run plan</h3>"
            f"<p class=notes>{escape(str(plan.get('mode', '')))} plan written "
            f"{escape(str(plan.get('created_utc', '')))}, "
            + (
                "uncapped and sequential at full allocation (ruling G), "
                if plan.get("uncapped")
                else f"budget {escape(str(plan.get('budget_minutes') or 'none'))} minutes, "
            )
            + f"{escape(str(plan.get('workers', '')))} threads"
            + (f" ({escape(_thread_exceptions(plan))})" if _thread_exceptions(plan) else "")
            + ". Written before any held-out row; projections ("
            + _ev("projected")
            + ") are from measured development throughput with 20% headroom. A "
            "bounded contingency, if any, is recorded separately with its constraint.</p>"
            "<div class=table-wrap>"
            + _table(
                ("exp", "tier", "threads", "projected (min)", "reason"),
                prow,
                numeric={2, 3},
            )
            + "</div>"
        )
    parts.append("</section>")
    return "".join(parts)


def _thread_exceptions(plan: Mapping, steps: Sequence[Mapping] = ()) -> str:
    """Steps that run above the plan's thread cap, from the plan and from the launch records:
    D trains three trainers with two threads each whatever the cap."""
    cap = plan.get("workers")
    if not isinstance(cap, int):
        return ""
    over: dict[str, int] = {}
    for x, p in (plan.get("experiments") or {}).items():
        if isinstance(p.get("threads"), int) and p["threads"] > cap:
            over[x] = p["threads"]
    for r in steps:
        name = str(r.get("name", "")).split("@")[0]
        if isinstance(r.get("threads"), int) and r["threads"] > cap and not _is_start(r):
            over[name] = max(over.get(name, 0), r["threads"])
    if not over:
        return ""
    return "exceeded by " + ", ".join(
        f"{x.upper() if x in LETTERS else x} with {n} threads"
        + (" (three trainers, two threads each)" if x == "d" and n == 6 else "")
        for x, n in sorted(over.items())
    )


def _deviation_section(log: DeviationLog) -> str:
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
    if not log.rows:
        parts.append(
            "<p class=notes>No deviation table has been appended to the protocol yet. The "
            "rulings and amendments made before evaluation are archived with the freeze; "
            "until section 12 carries them, this log is the protocol's own text.</p>"
        )
    parts.append("</section>")
    return "".join(parts)


def _not_run_section(sections: Sequence[Section], ctx: Mapping) -> str:
    items = []
    for s in sections:
        if s.status.state != "complete":
            items.append(
                f"<li><strong>Experiment {s.letter.upper()}</strong>: "
                f"{escape(STATE_TEXT[s.status.state].lower())} — {escape(s.status.reason)}"
                f"{''.join(' · ' + escape(q) for q in s.status.qualifiers)}.</li>"
            )
        for n in s.notes:
            if "withheld" in n:
                items.append(f"<li>Experiment {s.letter.upper()}: {escape(n)}</li>")
    if not ctx.get("freeze"):
        items.append("<li>No freeze manifest (runs/program/freeze.json): no scored run.</li>")
    elif why := freeze_problem(ctx["freeze"]):
        items.append(f"<li>Freeze: {escape(why)}; no confirmatory verdict from any study.</li>")
    gates = (ctx.get("gates") or {}).get("gates") or {}
    for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6"):
        st = (gates.get(g) or {}).get("status")
        if st != "passed":
            items.append(f"<li>Gate {g}: {escape(st or 'not recorded')}.</li>")
    items.append(
        "<li>Forecast-sensitivity exploration (amendment 3) and the geometric engineering "
        "appendix: not run by this program.</li>"
    )
    return (
        "<section id=not-run><h2>Everything not run</h2><ul>" + "".join(items) + "</ul></section>"
    )


def render(sections: Sequence[Section], ctx: Mapping, runs: Path, protocol_text: str) -> str:
    rev, dirty = git_state()
    freeze = ctx.get("freeze")
    fdev = ctx.get("freeze_dev")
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
    machine = (freeze or fdev or {}).get("machine") or {
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
    }
    plan = ctx.get("plan") or {}
    threads = plan.get("workers") or (freeze or fdev or {}).get("workers") or "not recorded"
    mode = "eval" if freeze else "dev"
    over = _thread_exceptions(plan, launch_records(runs, mode)) if plan else ""
    if over:
        threads = f"{threads} (plan); {over}"
    gone = sum(len(interrupted_launches(launch_records(runs, m))) for m in SPLITS)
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
            f"{gone}, listed under Engineering measurements" if gone else "none recorded",
        ),
    ]
    toc = "".join(
        f"<li><a href='#exp-{s.letter}'>Experiment {s.letter.upper()}</a> — "
        f"{escape(STATE_TEXT[s.status.state])}</li>"
        for s in sections
    )
    header = (
        "<header><h1>OAL-CPU-01 evidence package</h1>"
        "<p class=muted>One report for the pre-registered CPU experiment program. Every number "
        "carries its evidence label. A study that is not complete shows no confirmatory "
        "verdict. Mock-environment numbers are refused by the loader and appear nowhere.</p>"
        "<dl>"
        + "".join(f"<dt>{escape(k)}</dt><dd>{escape(str(v))}</dd>" for k, v in meta)
        + "</dl><h3>Evidence labels</h3><ul class=legend>"
        + "".join(f"<li>{_ev(k)} <span>{escape(v)}</span></li>" for k, v in EVIDENCE_TEXT.items())
        + f"</ul><nav aria-label='Contents'><ol>{toc}"
        "<li><a href='#engineering'>Engineering measurements</a></li>"
        "<li><a href='#deviations'>Deviation log</a></li>"
        "<li><a href='#not-run'>Everything not run</a></li></ol></nav></header>"
    )
    body = header + "".join(
        render_section(s, i, protocol_text) for i, s in enumerate(sections, start=1)
    )
    body += _engineering(sections, ctx, runs)
    body += _deviation_section(parse_deviation_log(protocol_text))
    body += _not_run_section(sections, ctx)
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        f"<title>OAL-CPU-01 evidence package</title><style>{CSS}{EXTRA_CSS}</style></head>"
        f"<body><main>{body}</main></body></html>\n"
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
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    return html, sections


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--protocol", type=Path, default=PROTOCOL)
    args = ap.parse_args(argv)
    out = args.out or args.runs / "report.html"
    try:
        _, sections = build_report(args.runs, out, protocol=args.protocol)
    except MockRowsError as e:
        print(f"report refused: {e}", file=sys.stderr)
        return 3
    for s in sections:
        print(f"{s.letter.upper()}: {STATE_TEXT[s.status.state]} — {s.status.reason}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
