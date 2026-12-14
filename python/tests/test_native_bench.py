"""The throughput script runs and accounts for its wall time."""

import numpy as np
import pytest

from oal.bench import main, measure, random_valid
from oal.env import native_available


def test_random_valid_respects_the_mask():
    rng = np.random.default_rng(0)
    valid = rng.random((500, 11)) < 0.3
    valid[:7] = False
    c = random_valid(valid, rng)
    assert np.all(c[:7] == -1)
    has = valid.any(1)
    assert np.all(valid[np.flatnonzero(has), c[has]])


@pytest.mark.skipif(not native_available(), reason="oal_engine is not built")
def test_measure_and_table(capsys):
    from oal.bench import DEFAULT_MANIFEST

    r = measure(DEFAULT_MANIFEST, 4, 2, 0)
    assert r["decisions"] > 0 and r["steps"] > 0
    assert r["rust_s"] > 0 and r["policy_s"] >= 0
    assert r["sim_s_per_wall_s"] > 0
    assert main(["--workers", "1", "--episodes", "2"]) == 0
    out = capsys.readouterr().out
    assert "hardware threads" in out and "decisions/s" in out
