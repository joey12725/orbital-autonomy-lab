"""Suite-wide settings.

The suite must give the same answer on any host and in any checkout, including a git worktree
without its own ``python/.venv``. Tests therefore take nothing from the host that a result
depends on: the launch-kit rehearsals get their interpreter and the free space their preflight
sees from ``qwen_helpers.REHEARSAL_HOST_ENV``; every file a test writes goes under its own
``tmp_path``. Large temporary files follow ``TMPDIR``: ``check.sh`` points it at the build
cache, because ``/tmp`` on the development machine is a small RAM disk.

The report header names the temporary root and its free space, so a failure that does depend
on the host shows where it ran.

The evidence report builds strictly in the suite (``OAL_REPORT_STRICT=1``, as the gate sets
it): a figure whose text leaves its box, or any part that cannot be drawn, fails the test
instead of being drawn with a note, as a normal build after the run would.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

os.environ.setdefault("OAL_REPORT_STRICT", "1")


def pytest_report_header(config) -> list[str]:
    root = config.option.basetemp or tempfile.gettempdir()
    try:
        free = f"{shutil.disk_usage(root).free / 1024**3:.1f} GiB free"
    except OSError as exc:
        free = f"free space unknown ({exc.strerror})"
    return [f"oal: python {sys.executable}; temporary root {root} ({free})"]
