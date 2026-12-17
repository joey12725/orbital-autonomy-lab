"""A kill while a whole-file record is written leaves the old record or none, never one cut
short: every record a resume reads back (or keeps once written) is replaced whole, so the
next launch resumes instead of failing on it for ever.

The kill is simulated at the file system call: the first write to the named file writes half
of its bytes and the process stops there (:class:`Killed`, which no handler catches).
"""

from __future__ import annotations

import builtins
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest

from oal.program import c_judgment as c
from oal.program import c_lock, write_atomic
from oal.program import freeze as fz
from oal.program import plan as pl


class Killed(BaseException):
    """The process was killed while it wrote (no ``except Exception`` handler catches it)."""


class _Cut:
    def __init__(self, f):
        self._f = f

    def write(self, data):
        self._f.write(data[: len(data) // 2])
        self._f.flush()
        raise Killed

    def writelines(self, lines):
        self.write(type(lines[0])().join(lines) if lines else "")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._f.close()

    def __getattr__(self, name):
        return getattr(self._f, name)


@contextmanager
def killed_writing(name: str):
    """The first file opened for writing whose name contains ``name`` is cut half way."""
    real = io.open
    hit = []

    def fake(file, mode="r", *a, **k):
        f = real(file, mode, *a, **k)
        if (
            not hit
            and isinstance(file, (str, os.PathLike))
            and any(m in mode for m in "wax")
            and name in os.path.basename(os.fspath(file))
        ):
            hit.append(file)
            return _Cut(f)
        return f

    with (
        mock.patch.object(io, "open", fake),
        mock.patch.object(builtins, "open", fake),
        pytest.raises(Killed),
    ):
        yield
    assert hit, f"nothing named {name} was written"


def test_write_atomic_leaves_the_old_file_or_none(tmp_path):
    path = tmp_path / "x.json"
    with killed_writing("x.json"):
        write_atomic(path, json.dumps({"a": 1}))
    assert not path.exists()
    write_atomic(path, json.dumps({"a": 1}))
    with killed_writing("x.json"):
        write_atomic(path, json.dumps({"a": 2, "b": "x" * 100}))
    assert json.loads(path.read_text()) == {"a": 1}


def test_a_contingency_cut_by_a_kill_is_written_again_not_kept(tmp_path):
    """A contingency is kept once written; one cut short would have been kept for ever, and
    read as no contingency at all."""
    runs = tmp_path / "runs"
    rec = {"schema": pl.CONTINGENCY_SCHEMA, "mode": "eval", "budget_minutes": 600.0}
    rec["constraint"] = "host reclaimed " + "x" * 200
    with killed_writing("contingency"):
        pl.write_contingency(runs, rec)
    assert pl.write_contingency(runs, rec) == (pl.contingency_path(runs, "eval"), "written")
    assert pl._json(pl.contingency_path(runs, "eval")) == rec


def test_an_evaluation_plan_cut_by_a_kill_is_written_again_not_refused(tmp_path):
    from test_program_plan import _root_with_runners

    runs, root = tmp_path / "runs", _root_with_runners(tmp_path, "abe")
    plan = pl.make_plan(runs, "eval", 8, mem_gib=64, root=root)
    with killed_writing("plan.json"):
        pl.write_plan(runs, plan)
    assert pl.write_plan(runs, plan) == (runs / "plan.json", "written")
    assert pl.write_plan(runs, plan)[1] == "kept"


def _freeze_record(mode: str = "eval") -> dict:
    return {
        "mode": mode,
        "fingerprint": "f1",
        "git_revision": "r" * 40,
        "frozen": True,
        "work_tree_clean": True,
        "created_utc": "2026-12-16T00:00:00Z",
        "machine": {"host": "x" * 300},
        "resumes": [],
    }


def test_a_freeze_record_or_binding_cut_by_a_kill_still_resumes(tmp_path):
    """The program freeze record and a run directory's binding are rewritten by every launch
    (each records its resume); a kill during either rewrite keeps the record as it was."""
    runs, run_dir = tmp_path / "runs", tmp_path / "runs" / "b" / "eval"
    rec = _freeze_record()
    assert fz.bind_run(runs, rec, "b", run_dir)[1] == "bound"
    with killed_writing("freeze.json"):
        fz.bind_run(runs, rec, "b", run_dir)
    assert len(json.loads((runs / "freeze.json").read_text())["resumes"]) == 0
    with killed_writing("freeze-binding.json"):
        fz.bind_run(runs, rec, "b", run_dir)
    assert len(fz.binding(run_dir)["invocations"]) == 1
    assert fz.bind_run(runs, rec, "b", run_dir)[1] == "resumed"
    assert len(json.loads((runs / "freeze.json").read_text())["resumes"]) == 2
    assert len(fz.binding(run_dir)["invocations"]) == 2
    assert fz.binding(run_dir)["fingerprint"] == "f1"
    other = runs / "a" / "eval"
    with killed_writing("freeze-binding.json"):
        fz.bind_run(runs, rec, "a", other)
    assert fz.bind_run(runs, rec, "a", other)[1] == "bound"


def test_a_learner_lock_cut_by_a_kill_is_written_again_not_refused(tmp_path):
    """The learner lock is written once and an existing one must be identical: a lock cut short
    would have been refused for ever."""
    from test_c_fit import _lock

    lock = _lock(tmp_path)
    with killed_writing(c_lock.LOCK_FILE):
        c_lock.write(tmp_path, lock)
    path = c_lock.write(tmp_path, lock)
    assert c_lock.read(tmp_path) == json.loads(path.read_text())
    assert c_lock.problems(c_lock.read(tmp_path)) == []


def test_a_stage_key_cut_by_a_kill_reruns_the_stage(tmp_path):
    """A stage's key file is written after its output; a kill while it is written must leave
    the stage unfinished (it reruns), not a key whose record does not parse for ever."""
    out = tmp_path / "rows.jsonl"
    out.write_text("{}\n")
    c._start_stage(out)
    with killed_writing("rows.jsonl.key"):
        c._finish_stage(out, "k" * 64, {"wall_s": 1.5, "invocation": "i" * 200})
    assert not c.stage_done(out, "k" * 64)
    c._finish_stage(out, "k" * 64, {"wall_s": 1.5, "invocation": "i"})
    assert c.stage_done(out, "k" * 64) and c.stage_record(out)["wall_s"] == 1.5


def test_an_eligibility_mask_cut_by_a_kill_is_locked_again(tmp_path):
    """E's development mask: a lock cut short would fail every later lock and evaluation."""
    from test_program_e_mission import DEV, _parents, _run, _write

    from oal.program import e_mission as em

    dev_dir = tmp_path / "dev"
    _write(dev_dir, _parents(DEV, {}), _run("dev", DEV))
    with killed_writing(em.MASK_FILE):
        em.lock_mask(dev_dir)
    first = em.lock_mask(dev_dir)
    assert em.lock_mask(dev_dir) == first
    assert json.loads((dev_dir / em.MASK_FILE).read_text()) == first


def test_a_model_lock_cut_by_a_kill_is_written_again_not_refused(tmp_path):
    """F's model lock is written once; one cut short would have been refused for ever."""
    from test_program_report_reading import _contenders, _f_run

    from oal.program import f_seal

    d = tmp_path / "f" / "eval"
    _f_run(d)
    with killed_writing(f_seal.LOCK_FILE):
        f_seal.write_lock(d, _contenders())
    out = f_seal.write_lock(d, _contenders())
    assert json.loads(Path(out).read_text())["schema"] == f_seal.LOCK_SCHEMA


def test_a_fit_cost_record_cut_by_a_kill_resumes_from_the_lock(tmp_path, monkeypatch):
    """C writes its fitting cost just after its learner lock; a kill then leaves a lock to
    resume from, and the cost record must not stop that resume for ever."""
    from test_c_fit import _args, _binary, _need_native

    _need_native()
    if _binary() is None:
        pytest.skip("oal-judgment is not built")
    dev = [int(x) for x in c.registry.expand(c.registry.load(), "judgment_dev")][:3]
    real_split = c._split_parents
    monkeypatch.setattr(
        c,
        "_split_parents",
        lambda split, n: dev if split == "dev" and n is None else real_split(split, n),
    )
    whole = c.run(_args(tmp_path / "whole"))
    with killed_writing("fit_cost.json"):
        c.run(_args(tmp_path / "cut"))
    assert c_lock.read(tmp_path / "cut" / "out") is not None
    again = c.run(_args(tmp_path / "cut"))
    assert again["timings_measured"]["resumed_from_lock"] is True
    assert again["contrasts"] == whole["contrasts"]


def test_an_unsealing_killed_while_it_was_logged_opens_again(tmp_path):
    """The unsealing is logged before anything sealed is returned. A kill while its line was
    appended leaves the first line of the log cut short: no sealed value was shown, and the
    next unsealing (which compares its lock with the first one's) must not fail on it for
    ever. A bad line before the last is still refused."""
    from test_program_report_reading import _contenders, _f_run

    from oal.program import f_corpus, f_seal

    d = tmp_path / "f" / "eval"
    _f_run(d)
    f_seal.write_lock(d, _contenders())
    with killed_writing("unsealed.jsonl"):
        f_seal.unseal(d, f_corpus.load_config(), command="baselines")
    log = d / f_seal.UNSEAL_LOG
    assert log.read_bytes() and not log.read_bytes().endswith(b"\n")
    doc, _lock = f_seal.unseal(d, f_corpus.load_config(), command="baselines")
    assert doc and [json.loads(x)["command"] for x in log.read_text().splitlines()] == ["baselines"]
    log.write_text('{"lock_sha256": "x\n' + log.read_text())
    with pytest.raises(ValueError):
        f_seal.unseal(d, f_corpus.load_config(), command="baselines")


# A stand-in `oal`: `episode` prints a manifest; `run --trace DIR` writes the trace's two files
# and prints its summary. With KILL_AT set it writes half the first file of the policy named
# there and kills its parent (A's trace step) and itself, as a kill of the run would.
_FAKE_OAL = """import os, signal, sys
a = sys.argv[1:]
if a[0] == "episode":
    print("[episode]")
    sys.exit(0)
pol, d = a[a.index("--policy") + 1], a[a.index("--trace") + 1]
os.makedirs(d, exist_ok=True)
for name in ("header.json", "events.jsonl"):
    text = f"{name} of {pol}\\n" * 50
    with open(os.path.join(d, name), "w") as fh:
        if os.environ.get("KILL_AT") == pol:
            fh.write(text[: len(text) // 2])
            fh.flush()
            os.kill(os.getppid(), signal.SIGKILL)
            os.kill(os.getpid(), signal.SIGKILL)
        fh.write(text)
print('{"policy": "%s"}' % pol)
"""


def _a_trace_step(tmp_path: Path, out: Path, kill_at: str = "") -> int:
    import re
    import subprocess
    import sys

    text = (
        Path(__file__).resolve().parents[2] / "experiments" / "program" / "run_a.sh"
    ).read_text()
    script = re.search(
        r"""<<'EOF'\n(import json, os, subprocess, sys\n.*?)\nEOF\n""", text, re.DOTALL
    )
    binary = tmp_path / "oal"
    binary.write_text(f"#!{sys.executable}\n{_FAKE_OAL}")
    binary.chmod(0o755)
    frozen = tmp_path / "rstar.json"
    frozen.write_text('{"rstar": "edf_pull"}')
    (out / "analysis").mkdir(parents=True, exist_ok=True)
    (out / "analysis" / "summary.json").write_text(
        json.dumps({"traces": {"success": {"family": "f", "regime": "r", "seed": 1}}})
    )
    return subprocess.run(
        [sys.executable, "-", str(out), str(binary), "fams", str(frozen)],
        check=False,
        input=script.group(1),
        text=True,
        env={**os.environ, "KILL_AT": kill_at},
    ).returncode


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_a_trace_cut_by_a_kill_is_written_again_not_kept(tmp_path):
    whole = tmp_path / "whole"
    assert _a_trace_step(tmp_path, whole) == 0
    cut = tmp_path / "cut"
    assert _a_trace_step(tmp_path, cut, kill_at="local_only") != 0
    assert (cut / "traces" / "success" / "local_only").is_dir()
    assert not (cut / "traces" / "success" / "local_only.summary.json").exists()
    assert _a_trace_step(tmp_path, cut) == 0
    assert _tree(cut) == _tree(whole)
