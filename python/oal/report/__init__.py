"""Results tables and the static HTML report.

- :func:`load_results` reads per-episode JSONL rows into column arrays.
- :func:`render_report` writes one self-contained HTML page with the primary paired
  score and the three views of docs/presentation.md.
- ``python -m oal.report --in RESULTS.jsonl --out report.html`` does both.
"""

from .html import ReportOptions, file_digest, render_report
from .load import (
    EVIDENCE_LABELS,
    OPTIONAL,
    REQUIRED,
    SCENARIO_KEY,
    Results,
    ResultsError,
    from_rows,
    load_results,
)

__all__ = [
    "EVIDENCE_LABELS",
    "OPTIONAL",
    "REQUIRED",
    "SCENARIO_KEY",
    "ReportOptions",
    "Results",
    "ResultsError",
    "file_digest",
    "from_rows",
    "load_results",
    "render_report",
]
