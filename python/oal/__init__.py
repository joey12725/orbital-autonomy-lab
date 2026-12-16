"""Orbital Autonomy Lab: training, evaluation and analysis around the shared Rust engine."""

import os as _os
from pathlib import Path as _Path

# The native module and the binaries this package launches read scenarios/ and experiments/ of
# a checkout resolved at run time (oal_scenario::repo_dir), never a path compiled into them, so
# a build's SHA-256 does not depend on where it was built. Point them at this package's own
# checkout unless the caller (an experiment runner) already has.
if (_Path(__file__).resolve().parents[2] / "scenarios").is_dir():
    _os.environ.setdefault("OAL_REPO", str(_Path(__file__).resolve().parents[2]))
