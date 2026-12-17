"""One step of ``run_all.sh``, run and measured (ruling G of docs/amendments-before-freeze.md).

    python -m oal.program.launch --steps runs/program/steps.jsonl --name e --threads 8 \
        --tier 64x12 [--until-epoch T] [--retries 2] -- experiments/program/run_e.sh eval ...

Runs the command, retrying an **infrastructure failure** at most ``--retries`` times (default
two) with identical inputs: the same command, arguments and environment; the runners resume
from what they have written, so every row already written, including a genuine policy failure,
is kept. Never retried: success, a refusal (exit 2), a blocked check (exit 3), an operator's
interrupt (exit 130 without a window) and the end of a contingency window. A blocked check is
final across launches too, and so is a success: with ``--freeze`` each line records the freeze
fingerprint, and ``final`` (``python -m oal.program.launch final --steps PATH --name X --freeze
FREEZE``, exit 0 when the study's last ended launch under that freeze, since its last
``--fresh`` start, was done or blocked) tells ``run_all.sh`` not to launch it again under that
freeze; a line of another freeze is never read as this one's. Any other non-zero exit (a crash,
a signal, an out-of-memory kill, exit 1) is an infrastructure failure.

With ``--until-epoch`` (a contingency window only; the registered plan has no outer timeout)
each attempt runs under coreutils ``timeout --signal=INT --kill-after=60`` until that time.

Before the first attempt it appends a ``started`` line (name, tier, threads, time, the
launcher's pid and a launch id): a study counts as started from its launch, so a contingency
recorded after an interruption never treats it as unstarted work (ruling G: never reclassify a
started matrix). While it runs it keeps a heartbeat, ``launches/<launch id>.json`` beside the
steps file, rewritten every ten seconds with the time, the attempts already finished and a
sampled lower bound of the running attempt's CPU time; it is removed once the end line is
written. ``reconcile`` (``python -m oal.program.launch reconcile --steps PATH``, which
``run_all.sh`` runs before any launch) turns each ``started`` line that no end line closes,
and whose launcher is no longer running, into a ``crashed`` line: a crashed attempt whose wall
time runs from its start to the last heartbeat (unknown without one) and whose CPU time is
unknown (a sampled lower bound is kept apart); it counts as a restart, since the next launch
restarts the study. The heartbeat is written before the start line and again as each attempt
starts, so a kill before the first attempt or between two leaves a heartbeat saying that none
was running: the crash is then recorded with no crashed attempt. When the launch
ends it appends one JSON line to ``--steps``, measured on this machine: every attempt's exit,
classification, wall time, CPU time (user + system of the command and every descendant it
waited for, from ``wait4``), peak resident memory of the largest single process (``wait4``)
and of the whole process tree (sampled every half second), and the peak number of threads
and processes of the tree (sampled). ``restarts`` counts the retries of this launch; a resumed
``run_all.sh`` adds a launch, so the timings count restarts across launches too.

**The retries are counted over every launch of the same frozen work** (``--freeze``: the same
step name, freeze fingerprint and planned tier): at most ``--retries`` (two) infrastructure
retries in all, so at most three attempts, whatever number of launchers ran them. Every
infrastructure failure counts, and so does every crashed attempt ``reconcile`` recorded (a
whole-run kill while an attempt ran; a kill between two attempts ran none and spends none); a
crash inside the first attempt leaves at most two. The launcher reconciles before it counts.
Once three attempts are recorded, a further launch refuses before it runs anything (exit 2):
it appends one ``not run`` line saying what is recorded, and the work stays incomplete. A
launch whose earlier launch of that work ended done or blocked refuses the same way and
appends nothing: a final verdict is never run again. A refusal (exit 2) did nothing: it is
never retried inside a launch, spends no attempt and stays in the record, and a later launch
of the same work runs once the operator has removed its cause. ``--fresh`` (development
``run_all.sh --fresh`` only; refused under an evaluation freeze) starts the count again from
that launch, which its ``started`` line records.

**One writer.** A launch, and ``reconcile``, hold an exclusive lock on ``program.lock`` beside
the steps file from before they read it until they end; the kernel releases it when the
process dies. A second launch or reconcile while one holds it refuses (exit 2) and appends
nothing. ``run_all.sh`` takes the same lock for its whole run and hands it to its launches
(``OAL_PROGRAM_LOCK_FD``), so a second ``run_all.sh`` refuses too.

**An operator's stop.** From before its start line until its end line is written, the launcher
catches SIGINT, SIGTERM and SIGHUP. Its command runs in a session of its own (so a terminal's
Ctrl-C or hangup reaches it only through the launcher, also under a window's ``timeout``): the
launcher passes the signal on to the command's whole tree, and kills that tree (SIGKILL)
when it has not ended ``--kill-after`` seconds later. An attempt the signal ended (it died of
that signal, exited 128 plus it, or was killed by the launcher) is ``interrupted`` with that
``operator_signal`` and consumes no retry; an attempt that ended otherwise keeps its own
classification (an infrastructure failure still counts) with ``operator_signal_received``
beside it. No further attempt starts; the end line records ``operator_signal`` and the
launcher then ends by that same signal, so ``run_all.sh`` stops without starting anything
else. An exit 130 the launcher received no signal for is not demonstrably the operator's and
counts.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = "oal.program.step/2"
REFUSED, BLOCKED, INTERRUPTED = 2, 3, 130
# The ends that are never run again under the same freeze, and the attempts that consume the
# retry budget of frozen work (see the module docstring). A refusal did nothing: it is not final.
FINAL = ("done", "blocked")
SPENDING = ("infrastructure failure", "crashed")
# The operator's stop: caught by the launcher, passed on to the command's tree (module docstring).
OPERATOR_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
# run_all.sh holds the program lock for its whole run and names its descriptor here.
LOCK_ENV = "OAL_PROGRAM_LOCK_FD"
SAMPLE_S = 0.5
HEARTBEAT_S = 10.0
CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def classify(code: int, *, windowed: bool, window_over: bool) -> str:
    """``done``, ``capped`` (a contingency window ended), ``refused``, ``blocked``,
    ``interrupted`` or ``infrastructure failure`` (the only one retried)."""
    if code == 0:
        return "done"
    if windowed and window_over and code in (124, 130, 137, -2, -9):
        return "capped"
    if code == REFUSED:
        return "refused"
    if code == BLOCKED:
        return "blocked"
    if code in (INTERRUPTED, -signal.SIGINT) and not windowed:
        return "interrupted"
    return "infrastructure failure"


def _children() -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
        except OSError:
            continue
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
        kids.setdefault(ppid, []).append(int(d.name))
    return kids


def tree_sample(root: int) -> tuple[float, int, int]:
    """Resident MiB, threads and processes of ``root`` and its descendants, now."""
    rss, threads, procs, _ = tree_sample_cpu(root)
    return rss, threads, procs


def tree_sample_cpu(root: int) -> tuple[float, int, int, float]:
    """``tree_sample`` and the CPU seconds of the tree so far: user and system time of every
    live process plus what each has reaped of its children. A lower bound: a process that
    ended without a live ancestor reaping it is missing."""
    kids = _children()
    todo, rss_kib, threads, procs, ticks = [root], 0, 0, 0, 0
    while todo:
        pid = todo.pop()
        try:
            status = Path(f"/proc/{pid}/status").read_text()
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            continue
        procs += 1
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                rss_kib += int(line.split()[1])
            elif line.startswith("Threads:"):
                threads += int(line.split()[1])
        f = stat.rsplit(")", 1)[1].split()
        ticks += sum(int(x) for x in f[11:15])  # utime, stime, cutime, cstime
        todo.extend(kids.get(pid, []))
    return rss_kib / 1024, threads, procs, ticks / CLK_TCK


def _write_atomic(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc))
    tmp.replace(path)


def append_rows(path: Path, rows: Sequence[Mapping], **dumps) -> None:
    """Append ``rows`` to the JSON-lines file ``path`` in one write. A final line cut short by
    a crash (the text after the last newline) is removed first, as the Rust runners do on
    resume and as every reader already skips it, so no row is glued onto it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fh:
        end = fh.seek(0, os.SEEK_END)
        if end:
            fh.seek(end - 1)
            if fh.read(1) != b"\n":
                fh.seek(0)
                fh.truncate(fh.read().rfind(b"\n") + 1)
        fh.write(b"".join(json.dumps(r, **dumps).encode() + b"\n" for r in rows))


def heartbeat_path(steps: Path, launch_id: str) -> Path:
    return steps.parent / "launches" / f"{launch_id}.json"


def signal_tree(root: int, sig: int) -> None:
    """Send ``sig`` to ``root``, every descendant it has now and every process of its process
    group (the launcher starts each command as the leader of a session of its own, so its
    group also holds a process whose parent has died), each once."""
    kids = _children()
    todo, seen = [root], set()
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        todo.extend(kids.get(pid, []))
    for d in Path("/proc").iterdir():
        if d.name.isdigit() and int(d.name) not in seen:
            try:
                if int((d / "stat").read_text().rsplit(")", 1)[1].split()[2]) == root:
                    seen.add(int(d.name))
            except (OSError, ValueError, IndexError):
                continue
    for pid in seen:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def _ended_by(code: int, sig: str, killed: bool) -> bool:
    """Whether an attempt that exited ``code`` was ended by the operator's signal ``sig``:
    it died of it or exited 128 plus it, or the launcher killed its tree after it."""
    n = int(signal.Signals[sig])
    return code in (-n, 128 + n) or (killed and code in (-signal.SIGKILL, 128 + signal.SIGKILL))


def attempt(
    cmd: Sequence[str],
    until: float | None,
    kill_after: int,
    beat: Callable[[dict | None], None] | None = None,
    running: dict | None = None,
) -> dict:
    """Run once; measure. ``exit`` is the command's status (negative for a signal). ``beat``
    receives the running attempt's measurements when it starts and every ``HEARTBEAT_S``
    seconds. ``running`` (the launch's signal state) receives the child's pid; a ``signal`` it
    holds (the operator's, which the launch's handler records and passes on to the child's
    tree) is passed on to a child started after it too, the tree is killed ``kill_after``
    seconds after it, and it makes the attempt ``interrupted`` with that ``operator_signal``
    when it ended the attempt (``_ended_by``); otherwise the attempt keeps its classification,
    with ``operator_signal_received``."""
    full = list(cmd)
    windowed = until is not None
    if windowed:
        left = until - time.time()
        if left <= 0:
            return {
                "exit": 124,
                "classification": "capped",
                "wall_s": 0.0,
                "cpu_s": 0.0,
                "note": "the window had ended before the attempt",
            }
        full = ["timeout", "--signal=INT", f"--kill-after={kill_after}", f"{left:.0f}", *full]
    t0 = time.time()
    if beat is not None:
        # Running from now on: a kill from here is a crashed attempt (reconcile).
        beat({"attempt_started_epoch": t0, "cpu_s_sampled_lower_bound": None})
    p = subprocess.Popen(full, start_new_session=True)
    if running is not None:
        running["pid"] = p.pid
        if running.get("signal"):
            signal_tree(p.pid, signal.Signals[running["signal"]])
    peak_rss = 0.0
    peak_threads = peak_procs = 0
    load_max = _load()
    status = None
    ru = None
    last_beat = time.time()
    while status is None:
        pid, st, usage = os.wait4(p.pid, os.WNOHANG)
        if pid:
            status, ru = st, usage
            break
        now = time.time()
        r = running or {}
        if r.get("signal") and not r.get("killed") and now - r["signal_epoch"] >= kill_after:
            r["killed"] = True
            signal_tree(p.pid, signal.SIGKILL)
        due = beat is not None and now - last_beat >= HEARTBEAT_S
        rss, th, pr, cpu = tree_sample_cpu(p.pid) if due else (*tree_sample(p.pid), None)
        peak_rss, peak_threads, peak_procs = (
            max(peak_rss, rss),
            max(peak_threads, th),
            max(peak_procs, pr),
        )
        load_max = _max(load_max, _load())
        if due and beat is not None:
            last_beat = now
            beat(
                {
                    "attempt_started_epoch": t0,
                    "cpu_s_sampled_lower_bound": None if cpu is None else round(cpu, 3),
                    "peak_rss_mib_tree_sampled": round(peak_rss, 1),
                    "peak_threads_sampled": peak_threads,
                }
            )
        time.sleep(SAMPLE_S)
    code = os.waitstatus_to_exitcode(status)
    p.returncode = code
    if running is not None:
        running.pop("pid", None)
    wall = time.time() - t0
    window_over = windowed and time.time() >= until - 1.0
    cls = classify(code, windowed=windowed, window_over=window_over)
    out: dict = {}
    sig = (running or {}).get("signal")
    if sig:
        killed = bool((running or {}).get("killed"))
        if cls in ("infrastructure failure", "interrupted") and _ended_by(code, sig, killed):
            cls = "interrupted"
            out["operator_signal"] = sig
        else:
            out["operator_signal_received"] = sig
        if killed:
            out["killed_after_s"] = kill_after
    return {
        **out,
        "exit": code,
        "classification": cls,
        "wall_s": round(wall, 3),
        "cpu_s": round(ru.ru_utime + ru.ru_stime, 3),
        "peak_rss_mib_process": round(ru.ru_maxrss / 1024, 1),
        "peak_rss_mib_tree_sampled": round(peak_rss, 1),
        "peak_threads_sampled": peak_threads,
        "peak_processes_sampled": peak_procs,
        "host_load_1m_max_sampled": load_max,
        "host_cpus": os.cpu_count(),
        "started_utc": datetime.fromtimestamp(t0, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _max(a: float | None, b: float | None) -> float | None:
    return b if a is None else a if b is None else max(a, b)


def _load() -> float | None:
    """The host's one-minute load average now (None where it cannot be read)."""
    try:
        return round(os.getloadavg()[0], 2)
    except OSError:
        return None


def reported_tier(path: Path, since: float | None = None) -> str | None:
    """The tier a runner states it ran, from its record at ``path`` written at or after
    ``since``: a ``tier`` field (F's freeze.json, D's plan.json), else C's evaluated parent count
    (manifest.json ``evaluation.parents``), with the run's study status when it has one."""
    try:
        if since is not None and path.stat().st_mtime < since - 1:
            return None
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    tier = doc.get("tier")
    if not isinstance(tier, str):
        n = (doc.get("evaluation") or {}).get("parents")
        tier = f"{n}-parents" if isinstance(n, int) else None
    if tier is None:
        return None
    status = doc.get("study_status") or doc.get("profile")
    return f"{tier} ({status})" if isinstance(status, str) else tier


STATUS = {
    "done": "done",
    "capped": "capped",
    "refused": "failed",
    "blocked": "failed",
    "interrupted": "interrupted",
    "infrastructure failure": "failed",
}


def freeze_fingerprint(path: Path) -> str | None:
    """The fingerprint of the program freeze record at ``path``, or None."""
    try:
        return json.loads(Path(path).read_text()).get("fingerprint")
    except (OSError, ValueError, AttributeError):
        return None


def _freeze_record(path: Path | None) -> dict:
    try:
        doc = json.loads(Path(path).read_text()) if path else {}
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _since_fresh(rows: Sequence[Mapping], same: Callable[[Mapping], bool]) -> list[Mapping]:
    """``rows`` from the last ``--fresh`` start of the work ``same`` selects (all without one)."""
    first = max(
        (
            i
            for i, r in enumerate(rows)
            if r.get("status") == "started" and r.get("fresh") and same(r)
        ),
        default=0,
    )
    return list(rows[first:])


def final_end(steps: Path, name: str, freeze: Path) -> dict | None:
    """The last ended launch of ``name`` under the freeze record at ``freeze`` (since its last
    ``--fresh`` start) when it ended for good: done, or blocked (exit 3: a registered check
    failed), a genuine result final like a completed gates record. ``run_all.sh`` never
    launches that study again for this freeze (development ``--fresh`` does). None otherwise: a
    line of another freeze (an earlier commit's development run), or a launch that ended
    otherwise (refused, failed, interrupted, crashed, not run) is never this freeze's result,
    and an end line cut short by a kill is no result at all."""
    fp = freeze_fingerprint(freeze)
    if not fp or not steps.exists():
        return None

    def same(r: Mapping) -> bool:
        return r.get("name") == name and r.get("freeze_fingerprint") == fp

    ended = [r for r in _since_fresh(_read_rows(steps), same) if r.get("status") != "started"]
    ended = [r for r in ended if same(r)]
    if not ended:
        return None
    last = ended[-1]
    if last.get("classification") in FINAL or (
        last.get("status") == "done" and last.get("exit") == 0
    ):
        return last
    return None


def blocked_final(steps: Path, name: str, freeze: Path) -> dict | None:
    """``final_end`` when that launch ended blocked, else None."""
    last = final_end(steps, name, freeze)
    return last if last is not None and last.get("classification") == "blocked" else None


class LaunchRefused(RuntimeError):
    """The launch must not start: its frozen work has used its retries or ended for good."""


def spent(attempts: Sequence[Mapping]) -> int:
    """How many of ``attempts`` consume the retry budget: infrastructure failures, crashed
    attempts and interruptions the launcher received no signal for."""
    return sum(
        1
        for a in attempts
        if a.get("classification") in SPENDING
        or (a.get("classification") == "interrupted" and not a.get("operator_signal"))
    )


def work_record(steps: Path, name: str, fingerprint: str, tier: str) -> dict:
    """What the step records hold of one frozen work (``name`` under ``fingerprint`` at the
    planned ``tier``) since its last ``--fresh`` launch: its ended launches, the attempts that
    consumed its retry budget and the first launch that ended for good, if any. A start whose
    launcher is gone and that no line closes yet counts as the crashed launch ``reconcile``
    will record (``crashed_row``), so a whole-run kill counts before it is reconciled. A
    launch refused before it started (``not run``) ran nothing and is not counted."""
    rows = _read_rows(steps)

    def same(r: Mapping) -> bool:
        return (
            r.get("name") == name
            and r.get("freeze_fingerprint") == fingerprint
            and r.get("tier_planned", r.get("tier")) == tier
        )

    rows = _since_fresh(rows, same)
    ended = [r for r in rows if r.get("status") not in ("started", "not run") and same(r)]
    now = time.time()
    for start in unmatched_starts(rows):
        if same(start) and not _launcher_running(start.get("pid")):
            ended.append(crashed_row(start, _heartbeat(steps, start), now))
    attempts = [a for r in ended for a in (r.get("attempts") or [])]
    return {
        "launches": len(ended),
        "attempts": len(attempts),
        "spent": spent(attempts),
        "spending": [a.get("classification") for a in attempts if spent([a])],
        "final": next((r for r in ended if r.get("classification") in FINAL), None),
    }


def _heartbeat(steps: Path, start: Mapping) -> dict | None:
    if not start.get("launch_id"):
        return None
    try:
        beat = json.loads(heartbeat_path(steps, str(start["launch_id"])).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return beat if isinstance(beat, dict) else None


def refusal(name: str, fingerprint: str, tier: str, rec: Mapping, retries: int) -> str | None:
    """Why a launch of this frozen work must not start (``work_record``), or None."""
    where = f"under freeze {fingerprint[:16]} at tier {tier}"
    if rec["final"] is not None:
        f = rec["final"]
        return (
            f"-- {name}: a launch {where} already ended {f.get('classification')} (exit "
            f"{f.get('exit')}, launch {f.get('launch_id') or '?'}); a final verdict is never run "
            "again, so this launch starts nothing"
        )
    if rec["spent"] > retries:
        kinds = ", ".join(f"{rec['spending'].count(k)} {k}" for k in dict.fromkeys(rec["spending"]))
        return (
            f"-- {name}: {rec['spent']} attempts {where} are recorded over {rec['launches']} "
            f"launches ({kinds}), the first and its {retries} retries with identical inputs "
            f"(ruling G); no further attempt starts, and {name} stays incomplete under this "
            "freeze"
        )
    return None


def lock_path(steps: Path) -> Path:
    return steps.parent / "program.lock"


def hold_lock(steps: Path) -> int | None:
    """Take the program lock beside ``steps`` (``program.lock``, module docstring) for this
    process: through the descriptor ``run_all.sh`` hands down (``OAL_PROGRAM_LOCK_FD``) when it
    is that file, else a new one. Returns the descriptor to close when done, None for
    run_all.sh's (released when run_all.sh and everything holding it end). Raises
    :class:`LaunchRefused` when another process holds the lock."""
    path = lock_path(steps)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    given = os.environ.get(LOCK_ENV, "")
    if given.isdigit():
        try:
            a, b = os.fstat(int(given)), path.stat()
            if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
                fd = int(given)
        except OSError:
            fd = None
    own = fd is None
    if fd is None:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        if own:
            os.close(fd)
        raise LaunchRefused(
            f"-- {path} is held by another run_all.sh, launch or reconcile of this program: one "
            "writer at a time, so nothing was started or appended"
        ) from None
    return fd if own else None


def launch(
    cmd: Sequence[str],
    *,
    steps: Path,
    name: str,
    threads: int,
    tier: str,
    until: float | None = None,
    retries: int = 2,
    kill_after: int = 60,
    reason: str = "",
    thread_total: int | None = None,
    tier_report: Path | None = None,
    freeze: Path | None = None,
    fresh: bool = False,
) -> dict:
    """Run ``cmd`` as one launch of study ``name`` and append its measured row. ``tier`` is the
    plan's; ``tier_report`` names the record in which the runner states the tier it actually
    ran (F's freeze.json, C's manifest.json, D's plan.json), read when the launch wrote it.
    ``thread_total`` is the plan's sum of the study's configured pools (ruling G's ceiling read
    literally); the sampled peak of the process tree is recorded beside it, separately.
    ``freeze`` is the program freeze record the launch runs under: its fingerprint is recorded
    on both lines, so ``run_all.sh`` holds a final launch final for that freeze only, and its
    retries are counted over every launch of that work (``work_record``; raises
    :class:`LaunchRefused` before anything is run when none is left, or when the work ended for
    good, or when another writer holds the program lock). ``fresh`` (development ``--fresh``)
    starts the count again. The operator's SIGINT, SIGTERM or SIGHUP is caught from the start
    (module docstring); the returned row then holds ``operator_signal`` (also one that came
    after the end line was written), and so does :class:`LaunchRefused`."""
    running: dict = dict(_EARLY)
    _EARLY.clear()

    def operator(signum: int, _frame: object) -> None:
        if "signal" not in running:
            running["signal"] = signal.Signals(signum).name
            running["signal_epoch"] = time.time()
        if running.get("pid"):
            signal_tree(running["pid"], signum)

    handlers = {}
    for sig in OPERATOR_SIGNALS:
        try:
            handlers[sig] = signal.signal(sig, operator)
        except ValueError:  # not the main thread: the default handling stays
            pass
    lock = None
    try:
        lock = hold_lock(steps)
        row = _launch_locked(
            cmd,
            running,
            steps=steps,
            name=name,
            threads=threads,
            tier=tier,
            until=until,
            retries=retries,
            kill_after=kill_after,
            reason=reason,
            thread_total=thread_total,
            tier_report=tier_report,
            freeze=freeze,
            fresh=fresh,
        )
    except LaunchRefused as e:
        e.operator_signal = running.get("signal")  # type: ignore[attr-defined]
        raise
    finally:
        for sig, h in handlers.items():
            signal.signal(sig, h)
        if lock is not None:
            os.close(lock)
    if running.get("signal") and not row.get("operator_signal"):
        row = {**row, "operator_signal": running["signal"], "operator_signal_after_end": True}
    return row


def _launch_locked(
    cmd: Sequence[str],
    running: dict,
    *,
    steps: Path,
    name: str,
    threads: int,
    tier: str,
    until: float | None,
    retries: int,
    kill_after: int,
    reason: str,
    thread_total: int | None,
    tier_report: Path | None,
    freeze: Path | None,
    fresh: bool,
) -> dict:
    t_launch = time.time()
    record = _freeze_record(freeze)
    fingerprint = record.get("fingerprint") if freeze else None
    launch_id = uuid.uuid4().hex
    steps.parent.mkdir(parents=True, exist_ok=True)
    if fresh and (record.get("mode") == "eval" or record.get("frozen") is True):
        raise LaunchRefused(
            f"-- {name}: --fresh starts the retry count again in development only; under an "
            "evaluation freeze every launch of the same work counts, so this launch starts "
            "nothing"
        )
    prior = 0
    if fingerprint and not fresh:
        rec = work_record(steps, name, fingerprint, tier)
        why = refusal(name, fingerprint, tier, rec, retries)
        if why and rec["final"] is None:
            # Retries used up: recorded, so the report and the timings can say why the work
            # stays incomplete. It ran nothing and spends nothing.
            append_rows(
                steps,
                [
                    {
                        "name": name,
                        "exit": REFUSED,
                        "wall_s": 0.0,
                        "threads": threads,
                        "status": "not run",
                        "reason": why.removeprefix(f"-- {name}: "),
                        "schema": SCHEMA,
                        "tier": tier,
                        "tier_planned": tier,
                        "classification": "refused",
                        "attempts": [],
                        "retries_spent": rec["spent"],
                        "freeze_fingerprint": fingerprint,
                        "pid": os.getpid(),
                        "launch_id": launch_id,
                        "utc": _utc(t_launch),
                        "evidence": "measured",
                    }
                ],
            )
        if why:
            raise LaunchRefused(why)
        prior = rec["spent"]
    start_row = {
        "name": name,
        "exit": None,
        "status": "started",
        "schema": SCHEMA,
        "tier": tier,
        "threads": threads,
        "thread_total": thread_total,
        "freeze_fingerprint": fingerprint,
        "pid": os.getpid(),
        "launch_id": launch_id,
        "started_epoch": round(t_launch, 3),
        "started_utc": _utc(t_launch),
        "evidence": "measured",
    }
    if fresh:
        start_row["fresh"] = True
    if prior:
        start_row["retries_spent_before"] = prior
    attempts: list[dict] = []
    alive = heartbeat_path(steps, launch_id)

    def beat(attempt_running: dict | None = None) -> None:
        now = time.time()
        _write_atomic(
            alive,
            {
                **{k: start_row[k] for k in ("name", "pid", "launch_id", "started_epoch")},
                "alive_epoch": round(now, 3),
                "alive_utc": _utc(now),
                "attempts_done": attempts,
                "running": attempt_running,
            },
        )

    # The heartbeat before the start line: a kill before the first attempt then shows that no
    # attempt ran (reconcile records the crash without a crashed attempt).
    beat()
    append_rows(steps, [start_row])
    while True:
        if running.get("signal"):
            # The operator stopped the launch before an attempt, or before a retry.
            attempts.append(
                {
                    "exit": INTERRUPTED,
                    "classification": "interrupted",
                    "operator_signal": running["signal"],
                    "wall_s": 0.0,
                    "cpu_s": 0.0,
                    "note": "interrupted before the attempt started",
                }
            )
            break
        beat()
        a = attempt(cmd, until, kill_after, beat, running)
        attempts.append(a)
        used = prior + spent(attempts)
        if a["classification"] != "infrastructure failure" or used > retries:
            break
        _say(
            f"-- {name}: infrastructure failure (exit {a['exit']}); retry {used} of {retries} "
            "with identical inputs"
        )
    last = attempts[-1]
    ran = [x for x in attempts if "peak_rss_mib_process" in x]
    row = {
        # name and exit first, as every reader of older records expects.
        "name": name,
        "exit": last["exit"],
        "wall_s": round(sum(x["wall_s"] for x in attempts), 3),
        "threads": threads,
        "status": STATUS[last["classification"]],
        "reason": reason or f"tier {tier}",
        "schema": SCHEMA,
        "tier": tier,
        "classification": last["classification"],
        "cpu_s": round(sum(x["cpu_s"] for x in attempts), 3),
        "peak_rss_mib_process": max((x["peak_rss_mib_process"] for x in ran), default=None),
        "peak_rss_mib_tree_sampled": max(
            (x["peak_rss_mib_tree_sampled"] for x in ran), default=None
        ),
        "peak_threads_sampled": max((x["peak_threads_sampled"] for x in ran), default=None),
        "thread_total": thread_total,
        "attempts": attempts,
        "restarts": len(attempts) - 1,
        "failures": [x["classification"] for x in attempts if x["exit"] != 0],
        "window_end_epoch": until,
        "freeze_fingerprint": fingerprint,
        "retries_spent": prior + spent(attempts),
        "pid": start_row["pid"],
        "launch_id": launch_id,
        "evidence": "measured",
    }
    # The host's load while it ran: a development cost measured on a loaded host is no estimate.
    loads = [x.get("host_load_1m_max_sampled") for x in ran]
    row["host_load_1m_max_sampled"] = max((x for x in loads if x is not None), default=None)
    row["host_cpus"] = os.cpu_count()
    peak = row["peak_threads_sampled"]
    if thread_total is not None and peak is not None and peak > thread_total:
        row["threads_over_plan"] = (
            f"sampled peak of {peak} threads exceeds the plan's {thread_total} configured threads "
            "(the sample counts every thread of the process tree, the interpreters' own and "
            "idle pool threads included)"
        )
    row["tier_planned"] = tier
    reported = reported_tier(tier_report, since=t_launch) if tier_report else None
    if reported:
        row["tier"] = reported
        row["tier_source"] = f"runner ({tier_report})"
    else:
        row["tier_source"] = "plan"
    if last["classification"] == "capped" and len(ran) == 0:
        row["status"] = "not run"
        row["reason"] = "window passed before it could start"
    if running.get("signal"):
        row["operator_signal"] = running["signal"]
    append_rows(steps, [row])
    alive.unlink(missing_ok=True)
    return row


def _say(text: str) -> None:
    """A line for the operator on stderr; a terminal that has gone away (SIGHUP) loses it."""
    try:
        print(text, file=sys.stderr, flush=True)
    except OSError:
        pass


def _utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_rows(steps: Path) -> list[dict]:
    out = []
    try:
        lines = steps.read_text().splitlines()
    except OSError:
        return out
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if i < len(lines) - 1:  # only the last line is cut short by a crash
                raise ValueError(f"{steps} line {i + 1} is not JSON") from None
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def _launcher_running(pid: object) -> bool:
    """Whether ``pid`` is a live launcher process (this module), so its start is not closed."""
    if not isinstance(pid, int):
        return False
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return b"oal.program.launch" in cmd


def unmatched_starts(rows: Sequence[Mapping]) -> list[Mapping]:
    """``started`` lines that no later line of the same launch closes: by launch id when the
    start has one, else (older records) the latest open start of the same step name."""
    ids = {r.get("launch_id") for r in rows if r.get("status") != "started"}
    open_: dict[str, list[Mapping]] = {}
    out = []
    for r in rows:
        if r.get("status") == "started":
            if r.get("launch_id"):
                if r["launch_id"] not in ids:
                    out.append(r)
            else:
                open_.setdefault(str(r.get("name")), []).append(r)
        elif not r.get("launch_id"):
            starts = open_.get(str(r.get("name"))) or []
            if starts:
                starts.pop()
    return out + [s for starts in open_.values() for s in starts]


def crashed_row(start: Mapping, beat: Mapping | None, now: float) -> dict:
    """The record of a launch that ended with no end line: a crashed attempt, with the wall
    time from its start to its last heartbeat (unknown without one) and its CPU time unknown;
    the attempts its heartbeat says had finished before it are kept with their measurements.
    A heartbeat that says no attempt was running (the kill came before the first attempt or
    between two) adds no crashed attempt: none ran, so none is counted. Without a heartbeat
    an attempt is assumed to have run."""
    done = list((beat or {}).get("attempts_done") or [])
    running = (beat or {}).get("running") or {}
    between = beat is not None and not beat.get("running")
    alive = (beat or {}).get("alive_epoch")
    a_start = running.get("attempt_started_epoch")
    if a_start is None and alive is not None and start.get("started_epoch") is not None:
        # Between attempts: the next one had not started; count from the launch's start.
        a_start = float(start["started_epoch"]) + sum(float(x.get("wall_s") or 0) for x in done)
    crash_wall = (
        round(max(0.0, float(alive) - float(a_start)), 3)
        if alive is not None and a_start is not None
        else None
    )
    crashed = {
        "exit": None,
        "classification": "crashed",
        "wall_s": crash_wall,
        "cpu_s": None,
        "cpu_s_sampled_lower_bound": running.get("cpu_s_sampled_lower_bound"),
        "peak_rss_mib_tree_sampled": running.get("peak_rss_mib_tree_sampled"),
        "peak_threads_sampled": running.get("peak_threads_sampled"),
        "started_utc": _utc(float(a_start)) if a_start is not None else start.get("started_utc"),
    }
    attempts = done if between else [*done, crashed]
    walls = [x.get("wall_s") for x in attempts]
    ran = [x for x in done if "peak_rss_mib_process" in x]
    peaks = [x.get("peak_threads_sampled") for x in attempts if x.get("peak_threads_sampled")]
    return {
        "name": start.get("name"),
        "exit": None,
        "wall_s": round(sum(walls), 3) if all(isinstance(w, (int, float)) for w in walls) else None,
        "threads": start.get("threads"),
        "status": "crashed",
        "reason": (
            "the launch ended with no end record (power loss, a kill or an out-of-memory kill of "
            "the whole run)"
            + ("; no attempt was running" if between else "")
            + "; wall time to its last heartbeat"
            + (f" at {beat.get('alive_utc')}" if beat and beat.get("alive_utc") else ": none")
            + ", CPU time of the crashed attempt unknown"
        ),
        "schema": SCHEMA,
        "tier": start.get("tier"),
        "tier_planned": start.get("tier"),
        "freeze_fingerprint": start.get("freeze_fingerprint"),
        "classification": "crashed",
        # Only what was recorded: the finished attempts' CPU; the crashed attempt's is unknown.
        "cpu_s": None,
        "cpu_s_recorded_attempts": round(sum(float(x.get("cpu_s") or 0) for x in done), 3),
        "cpu_s_sampled_lower_bound": crashed["cpu_s_sampled_lower_bound"],
        "peak_rss_mib_process": max((x["peak_rss_mib_process"] for x in ran), default=None),
        "peak_rss_mib_tree_sampled": max(
            (
                x["peak_rss_mib_tree_sampled"]
                for x in attempts
                if x.get("peak_rss_mib_tree_sampled") is not None
            ),
            default=None,
        ),
        "peak_threads_sampled": max(peaks, default=None),
        "thread_total": start.get("thread_total"),
        "attempts": attempts,
        # Each attempt is restarted: the retries within the launch and, for the crashed one,
        # the next launch of the study.
        "restarts": len(attempts),
        "failures": [x.get("classification") for x in attempts if x.get("exit") != 0],
        "between_attempts": between,
        "pid": start.get("pid"),
        "launch_id": start.get("launch_id"),
        "started_utc": start.get("started_utc"),
        "last_alive_utc": (beat or {}).get("alive_utc"),
        "wall_source": "heartbeat" if alive is not None else "none recorded",
        "reconciled_utc": _utc(now),
        "evidence": "measured",
    }


def reconcile(steps: Path) -> list[dict]:
    """Append a ``crashed`` line for every unmatched start whose launcher is gone; returns
    them. Run before any new launch, so a crashed attempt is recorded and counted. Holds the
    program lock while it reads and appends (raises :class:`LaunchRefused` when another
    writer holds it), so one crash is never recorded twice."""
    lock = hold_lock(steps)
    try:
        rows = _read_rows(steps)
        out = []
        now = time.time()
        for start in unmatched_starts(rows):
            if _launcher_running(start.get("pid")):
                continue
            out.append(crashed_row(start, _heartbeat(steps, start), now))
        if out:
            append_rows(steps, out)
            for r in out:
                if r.get("launch_id"):
                    heartbeat_path(steps, str(r["launch_id"])).unlink(missing_ok=True)
        return out
    finally:
        if lock is not None:
            os.close(lock)


# An operator's signal that reaches the launcher process before launch() catches it itself.
_EARLY: dict = {}


def _early(signum: int, _frame: object) -> None:
    _EARLY.setdefault("signal", signal.Signals(signum).name)
    _EARLY.setdefault("signal_epoch", time.time())


def _end_by(name: str) -> int:
    """End this process by the operator's signal ``name`` (default action), so the shell that
    started it sees a death by that signal; 128 plus it if it is still alive."""
    n = signal.Signals[name]
    try:
        sys.stderr.flush()
    except OSError:
        pass
    signal.signal(n, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, [n])
    os.kill(os.getpid(), n)
    time.sleep(1)
    return 128 + int(n)


def record_row(
    steps: Path, name: str, code: int, status: str, reason: str, freeze: Path | None, **detail
) -> dict:
    """Append a line for a step that ran no command (skipped, not run, C's admission), with
    the freeze it was decided under."""
    row = {
        "name": name,
        "exit": code,
        "wall_s": 0.0,
        "threads": 0,
        "status": status,
        "reason": reason,
        "freeze_fingerprint": freeze_fingerprint(freeze) if freeze else None,
        "utc": _utc(time.time()),
        **detail,
        "evidence": "measured",
    }
    lock = hold_lock(steps)
    try:
        append_rows(steps, [row])
    finally:
        if lock is not None:
            os.close(lock)
    return row


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["blocked"], ["final"]):
        ap = argparse.ArgumentParser(
            description="did a study's launch end for good (done or blocked)"
        )
        ap.add_argument("--steps", type=Path, required=True)
        ap.add_argument("--name", required=True)
        ap.add_argument("--freeze", type=Path, required=True)
        args = ap.parse_args(argv[1:])
        row = final_end(args.steps, args.name, args.freeze)
        if row is None or (argv[0] == "blocked" and row.get("classification") != "blocked"):
            return 1
        print(row.get("classification") if row.get("classification") in FINAL else "done")
        if row.get("classification") == "blocked":
            _say(
                f"-- {args.name}: blocked under this freeze ({row.get('reason')}, exit 3): a "
                "registered check failed, and that result is final; it is not launched again"
            )
        else:
            _say(f"-- {args.name}: done in an earlier run under this freeze")
        return 0
    if argv[:1] == ["record"]:
        ap = argparse.ArgumentParser(description="record a step that ran no command")
        ap.add_argument("--steps", type=Path, required=True)
        ap.add_argument("--name", required=True)
        ap.add_argument("--exit", type=int, required=True)
        ap.add_argument("--status", required=True)
        ap.add_argument("--reason", required=True)
        ap.add_argument("--freeze", type=Path, default=None)
        ap.add_argument("--detail", default="{}", help="a JSON object of further fields")
        args = ap.parse_args(argv[1:])
        try:
            detail = json.loads(args.detail)
        except ValueError:
            detail = {"detail_text": args.detail}
        if not isinstance(detail, dict):
            detail = {"detail": detail}
        try:
            record_row(
                args.steps, args.name, args.exit, args.status, args.reason, args.freeze, **detail
            )
        except LaunchRefused as e:
            _say(str(e))
            return REFUSED
        return 0
    if argv[:1] == ["reconcile"]:
        ap = argparse.ArgumentParser(description="record crashed launches")
        ap.add_argument("--steps", type=Path, required=True)
        args = ap.parse_args(argv[1:])
        try:
            rows = reconcile(args.steps)
        except LaunchRefused as e:
            _say(str(e))
            return REFUSED
        for r in rows:
            what = (
                "recorded as crashed between attempts (none was running, none is counted)"
                if r.get("between_attempts")
                else "recorded as a crashed attempt"
            )
            _say(
                f"-- {r['name']}: launch {r.get('launch_id') or '?'} (pid {r.get('pid')}) ended "
                f"with no end record; {what}"
            )
        return 0
    if "--" not in argv:
        print("usage: python -m oal.program.launch [options] -- COMMAND ...", file=sys.stderr)
        return 2
    for sig in OPERATOR_SIGNALS:
        signal.signal(sig, _early)
    i = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--tier", required=True)
    ap.add_argument("--until-epoch", type=float, default=None)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--kill-after", type=int, default=60)
    ap.add_argument("--reason", default="")
    ap.add_argument("--thread-total", type=int, default=None)
    ap.add_argument("--tier-report", type=Path, default=None)
    ap.add_argument("--freeze", type=Path, default=None)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args(argv[:i])
    cmd = argv[i + 1 :]
    if not cmd:
        print("no command after --", file=sys.stderr)
        return 2
    try:
        row = _launch_from_args(cmd, args)
    except LaunchRefused as e:
        _say(str(e))
        sig = getattr(e, "operator_signal", None) or _EARLY.get("signal")
        return _end_by(sig) if sig else REFUSED
    if row.get("operator_signal") or _EARLY.get("signal"):
        return _end_by(row.get("operator_signal") or _EARLY["signal"])
    code = row["exit"]
    return code if 0 <= code < 256 else 128 + abs(code)


def _launch_from_args(cmd: Sequence[str], args: argparse.Namespace) -> dict:
    return launch(
        cmd,
        steps=args.steps,
        name=args.name,
        threads=args.threads,
        tier=args.tier,
        until=args.until_epoch,
        retries=args.retries,
        kill_after=args.kill_after,
        reason=args.reason,
        thread_total=args.thread_total,
        tier_report=args.tier_report,
        freeze=args.freeze,
        fresh=args.fresh,
    )


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import launch as _module  # noqa: PLW0406

    sys.exit(_module.main())
