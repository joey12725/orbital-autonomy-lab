"""The section 8 execution profile (oal.program.profile, experiments/program/run_profile.sh).

The end-to-end tests run every workload on one integration parent at tiny settings: they check
the record's shape and bindings, never a speed. They need the release binaries (OAL_BIN, as
check.sh sets it) and the native module.
"""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from oal.program import freeze
from oal.program import profile as pf
from oal.rl.mixture import find_oal_bin

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "experiments" / "program" / "run_profile.sh"
OAL_BIN = find_oal_bin()


def _native() -> bool:
    import importlib.util

    return importlib.util.find_spec("oal_engine") is not None


needs_bins = pytest.mark.skipif(
    OAL_BIN is None or not Path(OAL_BIN).is_file(),
    reason="the profile needs the release binaries: cargo build --release -p oal-cli",
)

TINY = [
    "--parents",
    "1",
    "--workers",
    "1,2",
    "--repetitions",
    "2",
    "--b-gaps",
    "0",
    "--salts",
    "0",
    "--capture-parents",
    "1",
    "--load-sample-s",
    "0.05",
]


# ----- refusals -----------------------------------------------------------------------------


@pytest.mark.parametrize("ns", ["split_eval", "incident_dev", "judgment_eval", "mission_eval"])
def test_any_namespace_but_integration_is_refused_before_anything_runs(tmp_path, ns):
    out = tmp_path / "out"
    code = pf.main(["--oal-bin", str(tmp_path / "oal"), "--out", str(out), "--namespace", ns])
    assert code == pf.EXIT_REFUSED
    assert not out.exists()
    with pytest.raises(pf.Refused):
        pf.integration_parents(4, ns)


def test_the_parents_are_the_first_of_the_integration_namespace_and_never_more():
    from oal.program import seeds

    reg = seeds.load()
    first = pf.integration_parents(64)
    assert first == [int(s) for s in seeds.expand(reg, "integration")[:64]]
    assert {seeds.namespace_of(reg, s) for s in first} == {"integration"}
    size = len(seeds.expand(reg, "integration"))
    with pytest.raises(pf.Refused):
        pf.integration_parents(size + 1)
    with pytest.raises(pf.Refused):
        pf.integration_parents(0)


def test_an_integration_namespace_marked_held_out_is_refused(tmp_path):
    text = (REPO / "experiments/program/seeds.toml").read_text()
    head, sep, rest = text.partition('name = "integration"')
    rest = rest.replace("held_out = false", "held_out = true", 1)
    reg = tmp_path / "seeds.toml"
    reg.write_text(head + sep + rest)
    with pytest.raises(pf.Refused, match="held-out"):
        pf.integration_parents(4, registry=reg)


def test_the_runner_refuses_another_namespace_and_its_own_paths_without_building(tmp_path):
    env = {**os.environ, "OAL_BIN": str(tmp_path / "missing" / "oal"), "OAL_RUNS": str(tmp_path)}
    env["OAL_PYTHON"] = sys.executable
    run = [
        subprocess.run(
            ["bash", str(RUNNER), *a], check=False, capture_output=True, text=True, env=env
        )
        for a in (["--namespace", "split_eval"], ["--out", str(tmp_path)], ["--dry-run"])
    ]
    assert run[0].returncode == 2, run[0].stderr
    assert "integration" in run[0].stderr
    assert run[1].returncode == 2
    assert run[2].returncode == 0, run[2].stderr
    assert "first 64 parents of `integration`" in run[2].stdout
    assert "Sized down" in run[2].stdout
    assert not (tmp_path / "program").exists()


# ----- measurements -------------------------------------------------------------------------


def test_cpu_time_and_peak_memory_come_from_the_kernel_not_from_wall_time(tmp_path):
    idle = pf.spawn([sys.executable, "-c", "import time; time.sleep(0.5)"], tmp_path / "a.log")
    assert idle.code == 0 and idle.wall_s >= 0.5
    assert idle.cpu_s < 0.4  # wall time times workers would be at least 0.5
    hog = pf.spawn(
        [
            sys.executable,
            "-c",
            "b = bytearray(200 * 1024 * 1024); b[::4096] = b'x' * len(b[::4096])",
        ],
        tmp_path / "b.log",
    )
    assert hog.code == 0 and hog.peak_rss_mib >= 150


def test_a_small_child_does_not_inherit_the_profiles_own_memory(tmp_path):
    # Linux counts a process's memory before exec into the child's ru_maxrss: forked from a
    # profile holding 300 MiB, even `true` would report at least 300 MiB.
    held = bytearray(300 * 1024 * 1024)
    held[::4096] = b"x" * len(held[::4096])
    small = pf.spawn(["true"], tmp_path / "c.log")
    assert small.code == 0 and small.peak_rss_mib < 100
    assert len(held) > 0


def test_quiet_only_when_every_sampled_other_load_is_at_most_two_cores():
    assert pf.quiet_verdict([{"other_busy_cores": 0.5}, {"other_busy_cores": 2.0}])[0]
    q, label = pf.quiet_verdict([{"other_busy_cores": 0.5}, {"other_busy_cores": 2.1}])
    assert not q and label.startswith("not quiet") and "1 of 2" in label
    assert not pf.quiet_verdict([{"other_busy_cores": None}])[0]
    assert not pf.quiet_verdict([])[0]


def _summary(w, speed, stable=True, names=("a", "b")):
    return [
        {"workload": n, "workers": w, "stable": stable, "speedup_vs_fewest_workers": speed}
        for n in names
    ]


def test_the_recommendation_stays_at_or_below_the_physical_cores_and_needs_stability():
    s = _summary(1, 1.0) + _summary(6, 5.0) + _summary(12, 6.0, stable=False) + _summary(24, 9.0)
    r = pf.recommend(s, physical=12, logical=24, digests_ok=True, quiet=True)
    assert r["workers"] == 6 and r["advisory"] and r["changes_frozen_settings"] is False
    s = _summary(1, 1.0) + _summary(6, 7.8) + _summary(12, 8.0)
    assert pf.recommend(s, 12, 24, True, True)["workers"] == 6  # within 5%: room left
    s = _summary(1, 1.0) + _summary(6, 5.0) + _summary(12, 8.0)
    r = pf.recommend(s, 12, 24, True, False)
    assert r["workers"] == 12 and "busy host" in r["reason"]
    assert pf.recommend(s, 12, 24, False, True)["workers"] is None
    unstable = _summary(1, 1.0, stable=False) + _summary(6, 5.0, stable=False)
    assert pf.recommend(unstable, 12, 24, True, True)["workers"] is None


def test_host_facts_carry_no_name_user_or_path():
    h = pf.host_facts()
    assert set(h) == {
        "os",
        "kernel",
        "machine",
        "python",
        "logical_cpus",
        "cpu_model",
        "physical_cores",
        "memory_total_gib",
        "memory_available_gib_at_start",
    }
    text = json.dumps(h)
    assert socket.gethostname() not in text
    assert str(Path.home()) not in text


# ----- end to end ---------------------------------------------------------------------------


@needs_bins
@pytest.mark.skipif(not _native(), reason="the native module oal_engine is not built")
def test_a_tiny_profile_is_measured_complete_and_bound_to_the_build(tmp_path, monkeypatch):
    out = tmp_path / "profile"
    loads = iter([3.5] + [0.1] * 1000)
    monkeypatch.setattr(pf, "other_busy_cores", lambda seconds=1.0: next(loads))
    code = pf.main(
        [
            "--oal-bin",
            str(OAL_BIN),
            "--out",
            str(out),
            *TINY,
            "--workloads",
            "a_sweep,b_incident,c_judgment,d_batch,e_cold,f_corpus",
        ]
    )
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == ["profile.json", "profile.md"]
    rec = json.loads((out / "profile.json").read_text())
    md = (out / "profile.md").read_text()
    assert rec["schema"] == "oal.program.profile/1" and rec["evidence"] == "measured"
    assert rec["status"] == "complete" and rec["digests"]["identical"]
    assert rec["registered_settings"] is False
    # One sample above two cores labels the whole record, and the profile still exits 0.
    assert rec["quiet"] is False and rec["quiet_label"].startswith("not quiet")
    assert "not quiet" in md
    assert rec["build"]["binaries_sha256"] == freeze.build_identity(OAL_BIN)
    assert rec["build"]["native_module"]["available"]
    assert "path" not in rec["build"]["native_module"]
    assert rec["commit"]["head"] == freeze.git(REPO, "rev-parse", "HEAD")
    assert rec["namespace"] == {
        "name": "integration",
        "held_out": False,
        "first_parents": 1,
        "seeds": pf.integration_parents(1),
    }
    names = ("a_sweep", "b_incident", "c_judgment", "d_batch", "e_cold", "f_corpus")
    for n in names:
        rs = [r for r in rec["runs"] if r["workload"] == n]
        assert [(r["workers"], r["repetition"], r["warmup"]) for r in rs] == [
            (2, 0, True),
            (1, 1, False),
            (1, 2, False),
            (2, 1, False),
            (2, 2, False),
        ]
        for r in rs:
            assert r["exit"] == 0 and r["cpu_s"] > 0 and r["peak_rss_mib"] > 0
            assert r["written_bytes"] > 0 and r["episodes"] > 0 and r["episodes_per_s"] > 0
            assert set(r["breakdown_s"]) == set(pf.BREAKDOWN)
            assert r["load"]["other_busy_cores"] is not None
        assert len({r["digest"]["sha256"] for r in rs}) == 1
        assert [s["workers"] for s in rec["summary"] if s["workload"] == n] == [1, 2]
    run = {r["workload"]: r for r in rec["runs"]}
    assert all(v == pf.NOT_INSTRUMENTED for v in run["a_sweep"]["breakdown_s"].values())
    assert isinstance(run["d_batch"]["breakdown_s"]["event_processing"], float)
    assert isinstance(run["d_batch"]["breakdown_s"]["policy_conversion"], float)
    assert run["e_cold"]["episode_wall_s"]["median"] > 0
    assert run["b_incident"]["episode_wall_s"]["p95"] > 0
    assert run["d_batch"]["decisions"] > 0 and run["a_sweep"]["simulated_s"] > 0
    checks = {c["check"]: c["identical"] for c in rec["digests"]["checks"]}
    assert checks["d_batch: native batch path and oal sweep, same episodes"]
    assert checks["a_sweep: capture runs and oal sweep, same episodes"]
    assert all(checks.values()) and len(checks) == len(names) + 5
    caps = {c["workload"]: c for c in rec["capture"]}
    assert set(caps) == {"a_sweep", "b_incident", "e_cold"}
    for c in caps.values():
        assert c["digests_identical"] and len(c["off"]) == len(c["full"]) == 2
    assert caps["a_sweep"]["full"][0]["written_bytes"] > caps["a_sweep"]["off"][0]["written_bytes"]
    assert rec["recommendation"]["changes_frozen_settings"] is False
    assert 0 < rec["peak_rss_floor_mib"] < 100
    assert run["c_judgment"]["peak_rss_mib"] < 200
    for text in (json.dumps(rec), md):
        assert str(Path.home()) not in text and str(tmp_path) not in text
        assert socket.gethostname() not in text
    assert "not instrumented" in md and "measured" in md
    assert "It is not wall time multiplied by workers" in md


def _wrapper(tmp_path: Path) -> Path:
    """A bin directory whose `oal` corrupts one row digest of the second sweep it runs."""
    d = tmp_path / "bin"
    d.mkdir()
    real = Path(OAL_BIN).resolve()
    for name in ("oal-mission", "oal-judgment"):
        (d / name).symlink_to(real.parent / name)
    w = d / "oal"
    w.write_text(
        f"#!{sys.executable}\n"
        "import json, subprocess, sys\n"
        "from pathlib import Path\n"
        f"real = {str(real)!r}\n"
        f"count = Path({str(tmp_path / 'count')!r})\n"
        "code = subprocess.run([real, *sys.argv[1:]]).returncode\n"
        "if sys.argv[1:2] == ['sweep']:\n"
        "    n = int(count.read_text()) + 1 if count.exists() else 1\n"
        "    count.write_text(str(n))\n"
        "    if n == 2:\n"
        "        out = Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "        lines = out.read_text().splitlines()\n"
        "        row = json.loads(lines[0])\n"
        "        row['digest'] = '0' * 64\n"
        "        lines[0] = json.dumps(row)\n"
        "        out.write_text('\\n'.join(lines) + '\\n')\n"
        "sys.exit(code)\n"
    )
    w.chmod(w.stat().st_mode | stat.S_IXUSR)
    return w


@needs_bins
def test_a_digest_that_differs_between_runs_exits_3_and_is_recorded(tmp_path):
    out = tmp_path / "profile"
    code = pf.main(
        [
            "--oal-bin",
            str(_wrapper(tmp_path)),
            "--out",
            str(out),
            "--parents",
            "1",
            "--workers",
            "1,2",
            "--repetitions",
            "1",
            "--workloads",
            "a_sweep",
            "--capture-parents",
            "0",
            "--load-sample-s",
            "0.05",
        ]
    )
    assert code == pf.EXIT_DIGEST
    rec = json.loads((out / "profile.json").read_text())
    assert rec["status"] == "digest_mismatch" and not rec["digests"]["identical"]
    (bad,) = rec["digests"]["mismatches"]
    assert bad["check"].startswith("a_sweep") and bad["differences"][0]["differing"] == 1
    assert rec["recommendation"]["workers"] is None
    assert "NO" in (out / "profile.md").read_text()


def test_write_atomic_replaces_the_file_and_leaves_no_temporary(tmp_path):
    p = tmp_path / "profile.json"
    p.write_text("old")
    pf.write_atomic(p, "new")
    assert p.read_text() == "new"
    assert [x.name for x in tmp_path.iterdir()] == ["profile.json"]
