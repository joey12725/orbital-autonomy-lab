"""Runners and analysis for the pre-registered CPU experiment program (protocol OAL-CPU-01,
docs/preregistration.md).

The study interface
-------------------

Every experiment module (``a_rules``, ``b_gaps``, ``c_judgment``, ``d_rl``, ``e_mission``,
``f_corpus``) offers the evidence report (:mod:`oal.program.report`) five module-level
functions. :class:`Study` states them as a Protocol; a module satisfies it structurally.
``run_dir`` is one run directory, ``runs/program/<letter>/<dev|eval>/``.

``status(run_dir) -> Status``
    One of ``not_run``, ``development``, ``incomplete`` or ``complete``, with counts
    (planned and present parents, rows) and the reason. ``qualifiers`` carry the other
    labels the protocol's not-available table uses (``pilot``, ``underpowered``,
    ``exploratory``, ``archival prefix``, ``finite-duration only``, ...).
``tables(run_dir) -> list[Fragment]`` and ``figures(run_dir) -> list[Fragment]``
    Report-includable HTML (a ``<table>``) and SVG fragments, each with a caption and its
    evidence label. Self-contained: no external asset, script or network reference.
``claims(run_dir) -> list[Claim]``
    The pre-registered decision outcomes, each with its evidence label and study status.
    A study that is not ``complete`` returns its decisions with outcome ``not available``.
``limits() -> str``
    The protocol section's "Cannot establish" text.

An optional sixth function, ``cost(run_dir) -> dict``, reports measured development cost
(``{"seconds_per_unit": float, "unit": str, "threads": int, "peak_rss_mib": float}``) for
the run planner (:mod:`oal.program.plan`), which freezes evaluation tiers from it.

Evidence labels are the protocol's four (section 1.1): ``measured``, ``simulated``,
``illustrative`` and ``pilot``. Mock-environment numbers carry none of them: they are
harness checks and never enter a fragment, a claim or the report.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

STATES = ("not_run", "development", "incomplete", "complete")
EVIDENCE = ("measured", "simulated", "illustrative", "pilot")
NOT_AVAILABLE = "not available"


@dataclass(frozen=True)
class Status:
    """Where one experiment stands. ``counts`` holds at least ``parents_planned`` and
    ``parents_present`` when the study has parents."""

    state: str
    counts: Mapping[str, int] = field(default_factory=dict)
    reason: str = ""
    qualifiers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError(f"status must be one of {STATES}, got {self.state!r}")


@dataclass(frozen=True)
class Fragment:
    """One table or figure for the report: ``html`` is a ``<table>`` or an ``<svg>``
    element, ``caption`` plain text, ``evidence`` one of :data:`EVIDENCE`."""

    kind: str
    html: str
    caption: str
    evidence: str
    study_status: str = ""
    # Sentences about this table or figure alone, shown right below it with its evidence label.
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("table", "figure"):
            raise ValueError(f"fragment kind must be table or figure, got {self.kind!r}")
        if self.evidence not in EVIDENCE:
            raise ValueError(f"evidence must be one of {EVIDENCE}, got {self.evidence!r}")


@dataclass(frozen=True)
class Claim:
    """One pre-registered decision: its rule, and its outcome (``supported``, ``not
    supported``, a demonstrated range, ... or ``not available`` with the reason)."""

    decision: str
    rule: str
    outcome: str
    evidence: str
    study_status: str
    detail: str = ""
    # An HTML table shown with the result (B's per-regime ranges), already escaped.
    table_html: str = ""

    def __post_init__(self) -> None:
        if self.evidence not in EVIDENCE:
            raise ValueError(f"evidence must be one of {EVIDENCE}, got {self.evidence!r}")


@runtime_checkable
class Study(Protocol):
    """The functions an experiment module offers the report (see the module docstring)."""

    def status(self, run_dir: Path) -> Status: ...

    def tables(self, run_dir: Path) -> list[Fragment]: ...

    def figures(self, run_dir: Path) -> list[Fragment]: ...

    def claims(self, run_dir: Path) -> list[Claim]: ...

    def limits(self) -> str: ...


def write_atomic(path: str | Path, data: str | bytes) -> Path:
    """Write the whole file ``path`` through a temporary file beside it, flushed to disk, and a
    rename, so a kill leaves the old file or the new one, never one cut short or empty."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data.encode() if isinstance(data, str) else data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


__all__ = [
    "EVIDENCE",
    "NOT_AVAILABLE",
    "STATES",
    "Claim",
    "Fragment",
    "Status",
    "Study",
    "write_atomic",
]
