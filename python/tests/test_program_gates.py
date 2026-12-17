"""The entry gates (oal.program.gates): a gate never passes without running its tests, the gates
run only with the native module the program freeze holds, and a completed evaluation record
is final. Fixtures are tiny synthetic test files and records; no gate suite runs here."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from oal.program import freeze as fz
from oal.program import gates as gt

REPO = Path(__file__).resolve().parents[2]
HEAD = subprocess.run(
    ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
).stdout.strip()


def _gate(tmp_path: Path, body: str) -> dict:
    f = tmp_path / "test_fixture_gate.py"
    f.write_text("import pytest\n\n" + body)
    return {"GX": ("fixture", [gt._pytest(str(f))])}


def test_a_gate_whose_tests_skip_fails(tmp_path):
    """G3 and G4 used to pass with every native test skipped (oal_engine not importable):
    pytest exits 0 on skips. A gate passes only when its tests ran."""
    skipping = _gate(
        tmp_path,
        "def test_runs():\n    assert True\n\n"
        "@pytest.mark.skipif(True, reason='oal_engine is not built')\n"
        "def test_native():\n    assert False\n",
    )
    g = gt.run_gate("GX", gates=skipping)
    assert g["status"] == "failed", g
    assert g["steps"][0]["exit"] == 0 and g["steps"][0]["skips"]["skipped"] == 1
    assert "skipped" in g["steps"][0]["failed_because"]
    running = _gate(tmp_path, "def test_runs():\n    assert True\n")
    assert gt.run_gate("GX", gates=running)["status"] == "passed"


def test_a_real_gate_whose_tests_skip_fails(tmp_path):
    """Run from python/, a gate's -q and pyproject's addopts -q make -qq, which prints no
    summary line: the skips used to count as 0 and G3 passed with every native test skipped.
    Here G3's own commands run with an oal_engine that cannot import placed first on the
    path (the original reproduction); every native test skips and the gate fails."""
    shadow = tmp_path / "shadow" / "oal_engine"
    shadow.mkdir(parents=True)
    (shadow / "__init__.py").write_text("raise ImportError('a module that cannot import')\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        x for x in (str(shadow.parent), env.get("PYTHONPATH", "")) if x
    )
    g = gt.run_gate("G3", env=env)
    assert g["status"] == "failed", g
    step = g["steps"][0]
    assert step["exit"] == 0 and step["skips"]["skipped"] > 0, step
    assert "skipped" in step["failed_because"]


def test_skips_are_counted_from_the_skip_lines_when_there_is_no_summary_line():
    out = (
        "SKIPPED [1] tests/test_env_mock.py:55: the mock is not under test\n"
        "SKIPPED [18] tests/test_native_engine.py:19: oal_engine is not built\n"
    )
    s = gt.pytest_skips(out)
    assert s["skipped"] == 19 and s["allowed"] == 1


def test_the_documented_mock_skip_is_the_only_accepted_skip():
    out = (
        "SKIPPED [1] tests/test_env_mock.py:40: the mock is not under test\n"
        "SKIPPED [2] tests/test_native_engine.py:12: oal_engine is not built\n"
        "5 passed, 3 skipped in 0.1s\n"
    )
    s = gt.pytest_skips(out)
    assert s["skipped"] == 3 and s["allowed"] == 1
    assert gt.pytest_skips("5 passed in 0.1s\n")["skipped"] == 0


def test_the_gates_refuse_without_this_commits_freeze_or_with_another_native_module(tmp_path):
    runs = tmp_path / "runs"
    # No freeze record: refused, nothing written.
    assert gt.main(["--mode", "dev", "--runs", str(runs), "--only", "G3"]) == gt.REFUSED
    assert not (runs / "gates-dev.json").exists()
    # A freeze record of this commit holding another native module than the one loaded here
    # (or none importable at all): refused.
    runs.mkdir()
    rec = {"git_revision": HEAD, "fingerprint": "fp", "native_module_sha256": "0" * 64}
    (runs / "freeze-dev.json").write_text(json.dumps(rec))
    assert gt.main(["--mode", "dev", "--runs", str(runs), "--only", "G3"]) == gt.REFUSED
    assert not (runs / "gates-dev.json").exists()
    # Another commit's freeze record: refused.
    rec["git_revision"] = "f" * 40
    (runs / "freeze-dev.json").write_text(json.dumps(rec))
    assert gt.main(["--mode", "dev", "--runs", str(runs), "--only", "G3"]) == gt.REFUSED
    # The evaluation gates are never a partial set.
    assert gt.main(["--mode", "eval", "--runs", str(runs), "--only", "G0"]) == gt.REFUSED


def _stub_freeze(monkeypatch, runs: Path) -> None:
    native = {"available": True, "sha256": "m" * 64, "path": "/x/oal_engine.so"}
    monkeypatch.setattr(
        gt,
        "freeze_record",
        lambda r, mode: {
            "path": str(fz.freeze_path(r, mode)),
            "fingerprint": "fp-1",
            "native": native,
            "git_revision": HEAD,
        },
    )


def test_a_completed_evaluation_record_is_final_and_records_the_build(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    _stub_freeze(monkeypatch, runs)
    fixture = _gate(tmp_path, "def test_fails():\n    assert False\n")
    monkeypatch.setattr(gt, "GATES", {**{g: fixture["GX"] for g in gt.GATES}})
    assert gt.main(["--mode", "eval", "--runs", str(runs)]) == gt.BLOCKED
    rec = json.loads((runs / "gates.json").read_text())
    assert rec["complete"] is True and rec["freeze_fingerprint"] == "fp-1"
    assert rec["native_module_sha256"] == "m" * 64 and rec["git_revision"] == HEAD
    assert {v["status"] for v in rec["gates"].values()} == {"failed"}
    # Final: a rerun for the same freeze is refused and the record is unchanged.
    before = (runs / "gates.json").read_text()
    passing = _gate(tmp_path, "def test_ok():\n    assert True\n")
    monkeypatch.setattr(gt, "GATES", {g: passing["GX"] for g in gt.GATES})
    assert gt.main(["--mode", "eval", "--runs", str(runs)]) == gt.REFUSED
    assert (runs / "gates.json").read_text() == before


def test_a_crashed_gate_writes_no_verdict(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    _stub_freeze(monkeypatch, runs)
    kill = [sys.executable, "-c", "import os; os.kill(os.getpid(), 9)"]
    monkeypatch.setattr(gt, "GATES", {g: ("crash", [kill]) for g in gt.GATES})
    assert gt.main(["--mode", "eval", "--runs", str(runs)]) == 1
    assert not (runs / "gates.json").exists()


CRATE = """[package]
name = "gate-kill-fixture"
version = "0.1.0"
edition = "2021"

[workspace]
"""

KILL_TESTS = """
#[test]
fn killed_from_outside() {
    let me = std::process::id().to_string();
    std::process::Command::new("kill").args(["-9", &me]).status().unwrap();
    std::thread::sleep(std::time::Duration::from_secs(30));
}

#[test]
fn aborts() {
    std::process::abort();
}
"""


def test_a_test_binary_killed_from_outside_is_a_crash_not_a_final_failure(tmp_path, monkeypatch):
    """cargo exits 101, not a negative code, when its test binary is killed by a signal: an
    out-of-memory kill used to be recorded as a failed gate, written complete and final. A
    test binary killed from outside (SIGKILL) is a crash: no verdict, exit 1, the gates run
    again. A fault of the code itself (SIGABRT) still fails the gate."""
    crate = tmp_path / "crate"
    (crate / "tests").mkdir(parents=True)
    (crate / "src").mkdir()
    (crate / "Cargo.toml").write_text(CRATE)
    (crate / "src" / "lib.rs").write_text("")
    (crate / "tests" / "kill.rs").write_text(KILL_TESTS)
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    env["CARGO_TARGET_DIR"] = str(tmp_path / "target")
    base = ["cargo", "test", "-q", "--manifest-path", str(crate / "Cargo.toml")]
    killed = {"GX": ("fixture", [[*base, "--", "--exact", "killed_from_outside"]])}
    aborts = {"GX": ("fixture", [[*base, "--", "--exact", "aborts"]])}
    g = gt.run_gate("GX", env=env, gates=killed)
    assert g["status"] == "crashed", g
    assert g["steps"][0]["exit"] == 101
    a = gt.run_gate("GX", env=env, gates=aborts)
    assert a["status"] == "failed", a
    # Through main: no verdict is written and the gates may run again.
    runs = tmp_path / "runs"
    _stub_freeze(monkeypatch, runs)
    monkeypatch.setattr(gt, "GATES", {g_: killed["GX"] for g_ in gt.GATES})
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "target"))
    assert gt.main(["--mode", "eval", "--runs", str(runs)]) == 1
    assert not (runs / "gates.json").exists()


def test_pytest_failing_itself_is_a_crash_and_a_collection_error_a_failure(tmp_path):
    broken = _gate(tmp_path, "def test_x(:\n    pass\n")
    assert gt.run_gate("GX", gates=broken)["status"] == "failed"
    missing = {"GX": ("fixture", [gt._pytest(str(tmp_path / "no_such_test_file.py"))])}
    m = gt.run_gate("GX", gates=missing)
    assert m["status"] == "crashed" and m["steps"][0]["exit"] == 4, m
