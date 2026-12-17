"""One step of ``run_all.sh``, run and measured (ruling G of docs/amendments-before-freeze.md).

    python -m oal.program.launch --steps runs/program/steps.jsonl --name e --threads 8 \
        --tier 64x12 [--until-epoch T] [--retries 2] -- experiments/program/run_e.sh eval ...

Runs the command, retrying an **infrastructure failure** at most ``--retries`` times (default
two) with identical inputs: the same command, arguments and environment; the runners resume
from what they have written, so every row already written, including a genuine policy failure,
is kept. Never retried: success, a refusal (exit 2), a blocked check (exit 3), an operator's
interrupt (exit 130 without a window) and the end of a contingency window. A blocked check is
final across launches too: with ``--freeze`` each line records the freeze fingerprint, and
``blocked`` (``python -m oal.program.launch blocked --steps PATH --name X --freeze FREEZE``,
exit 0 when final) tells ``run_all.sh`` not to launch that study again under that freeze. Any other non-zero
exit (a crash, a signal, an out-of-memory kill, exit 1) is an infrastructure failure.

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
restarts the study. When the launch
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
whole-run kill); a crash inside the first attempt leaves at most two. The launcher reconciles
before it counts. Once three attempts are recorded, a further launch refuses before it runs
anything (exit 2, no line appended): it says what is recorded, and the work stays incomplete.
A launch whose earlier launch of that work ended with a refusal or a final verdict (done or
blocked) refuses the same way: neither is ever run again. An operator's interruption that the
launcher itself received (SIGINT or SIGTERM, recorded as ``operator_signal`` on the attempt
before the launcher exits; SIGTERM is passed on to the running command's process tree) is
recorded as ``interrupted`` and consumes no retry; an exit 130 the launcher received no signal
for is not demonstrably the operator's and counts. ``--fresh`` (development ``run_all.sh
--fresh`` only) starts the count again from that launch, which its ``started`` line records.
"""

from __future__ import annotations

import argparse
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
# retry budget of frozen work (see the module docstring).
FINAL = ("done", "blocked", "refused")
SPENDING = ("infrastructure failure", "crashed")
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
    """Send ``sig`` to ``root`` and every descendant it has now."""
    kids = _children()
    todo, seen = [root], set()
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            os.kill(pid, sig)
        except OSError:
            pass
        todo.extend(kids.get(pid, []))


def attempt(
    cmd: Sequence[str],
    until: float | None,
    kill_after: int,
    beat: Callable[[dict], None] | None = None,
    running: dict | None = None,
) -> dict:
    """Run once; measure. ``exit`` is the command's status (negative for a signal). ``beat``
    receives the running attempt's measurements every ``HEARTBEAT_S`` seconds. ``running``
    (the launch's signal state) receives the child's pid; a ``signal`` it holds (the operator's
    SIGINT or SIGTERM, which the launch's handler records) makes the attempt ``interrupted``
    with that ``operator_signal``, and a SIGTERM is passed on to the child's process tree."""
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
    p = subprocess.Popen(full)
    if running is not None:
        running["pid"] = p.pid
        if running.get("signal") == "SIGTERM":
            signal_tree(p.pid, signal.SIGTERM)
    peak_rss = 0.0
    peak_threads = peak_procs = 0
    status = None
    ru = None
    interrupted = False
    last_beat = 0.0
    while status is None:
        try:
            pid, st, usage = os.wait4(p.pid, os.WNOHANG)
            if pid:
                status, ru = st, usage
                break
            now = time.time()
            due = beat is not None and now - last_beat >= HEARTBEAT_S
            rss, th, pr, cpu = tree_sample_cpu(p.pid) if due else (*tree_sample(p.pid), None)
            peak_rss, peak_threads, peak_procs = (
                max(peak_rss, rss),
                max(peak_threads, th),
                max(peak_procs, pr),
            )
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
        except KeyboardInterrupt:
            interrupted = True  # the operator's interrupt reached the child's group too
    code = os.waitstatus_to_exitcode(status)
    p.returncode = code
    if running is not None:
        running.pop("pid", None)
    wall = time.time() - t0
    window_over = windowed and time.time() >= until - 1.0
    cls = classify(code, windowed=windowed, window_over=window_over)
    operator = (running or {}).get("signal") or ("SIGINT" if interrupted else None)
    if operator and cls in ("infrastructure failure", "interrupted"):
        cls = "interrupted"
    else:
        operator = None
    out = {"operator_signal": operator} if operator else {}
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
        "started_utc": datetime.fromtimestamp(t0, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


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


def blocked_final(steps: Path, name: str, freeze: Path) -> dict | None:
    """The last measured launch of ``name`` if it ended blocked (exit 3: a registered check
    failed) under the freeze record at ``freeze``: a genuine result, final like a completed
    gates record. ``run_all.sh`` never launches that study again for this freeze (development
    ``--fresh`` does). None otherwise."""
    fp = freeze_fingerprint(freeze)
    if not fp or not steps.exists():
        return None
    rows = _read_rows(steps)
    ended = [r for r in rows if r.get("name") == name and r.get("status") != "started"]
    if not ended:
        return None
    last = ended[-1]
    if last.get("classification") == "blocked" and last.get("freeze_fingerprint") == fp:
        return last
    return None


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
    will record (``crashed_row``), so a whole-run kill counts before it is reconciled."""
    rows = _read_rows(steps)

    def same(r: Mapping) -> bool:
        return (
            r.get("name") == name
            and r.get("freeze_fingerprint") == fingerprint
            and r.get("tier_planned", r.get("tier")) == tier
        )

    first = max(
        (
            i
            for i, r in enumerate(rows)
            if r.get("status") == "started" and r.get("fresh") and same(r)
        ),
        default=0,
    )
    ended = [r for r in rows[first:] if r.get("status") != "started" and same(r)]
    now = time.time()
    for start in unmatched_starts(rows[first:]):
        if same(start) and not _launcher_running(start.get("pid")):
            beat = None
            if start.get("launch_id"):
                try:
                    beat = json.loads(heartbeat_path(steps, str(start["launch_id"])).read_text())
                except (OSError, json.JSONDecodeError):
                    beat = None
            ended.append(crashed_row(start, beat, now))
    attempts = [a for r in ended for a in (r.get("attempts") or [])]
    return {
        "launches": len(ended),
        "attempts": len(attempts),
        "spent": spent(attempts),
        "spending": [a.get("classification") for a in attempts if spent([a])],
        "final": next((r for r in ended if r.get("classification") in FINAL), None),
    }


def refusal(name: str, fingerprint: str, tier: str, rec: Mapping, retries: int) -> str | None:
    """Why a launch of this frozen work must not start (``work_record``), or None."""
    where = f"under freeze {fingerprint[:16]} at tier {tier}"
    if rec["final"] is not None:
        f = rec["final"]
        return (
            f"-- {name}: a launch {where} already ended {f.get('classification')} (exit "
            f"{f.get('exit')}, launch {f.get('launch_id') or '?'}); a refusal or a final verdict "
            "is never run again, so this launch starts nothing"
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
    on both lines, so ``run_all.sh`` holds a blocked launch final for that freeze only, and its
    retries are counted over every launch of that work (``work_record``; raises
    :class:`LaunchRefused` before anything is written or run when none is left, or when the work
    ended for good). ``fresh`` (development ``--fresh``) starts the count again."""
    t_launch = time.time()
    fingerprint = freeze_fingerprint(freeze) if freeze else None
    launch_id = uuid.uuid4().hex
    steps.parent.mkdir(parents=True, exist_ok=True)
    prior = 0
    if fingerprint and not fresh:
        rec = work_record(steps, name, fingerprint, tier)
        why = refusal(name, fingerprint, tier, rec, retries)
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
    append_rows(steps, [start_row])
    attempts: list[dict] = []
    alive = heartbeat_path(steps, launch_id)

    def beat(running: dict | None = None) -> None:
        now = time.time()
        _write_atomic(
            alive,
            {
                **{k: start_row[k] for k in ("name", "pid", "launch_id", "started_epoch")},
                "alive_epoch": round(now, 3),
                "alive_utc": _utc(now),
                "attempts_done": attempts,
                "running": running,
            },
        )

    # The operator's SIGINT or SIGTERM, received by this launcher, is recorded on the attempt
    # (operator_signal) and ends the launch with its end line; it consumes no retry.
    running: dict = {}

    def operator(signum: int, _frame: object) -> None:
        running.setdefault("signal", signal.Signals(signum).name)
        if signum == signal.SIGTERM and running.get("pid"):
            signal_tree(running["pid"], signal.SIGTERM)

    handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            handlers[sig] = signal.signal(sig, operator)
        except ValueError:  # not the main thread: the default handling stays
            pass
    try:
        while True:
            if running.get("signal"):
                if not attempts:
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
            print(
                f"-- {name}: infrastructure failure (exit {a['exit']}); retry "
                f"{used} of {retries} with identical inputs",
                file=sys.stderr,
            )
    finally:
        for sig, h in handlers.items():
            signal.signal(sig, h)
    last = attempts[-1]
    ran = [x for x in attempts if "peak_rss_mib_process" in x]
    row = {
        # name and exit first: run_all.sh's done_before reads them in this order.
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
    append_rows(steps, [row])
    alive.unlink(missing_ok=True)
    return row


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
    the attempts its heartbeat says had finished before it are kept with their measurements."""
    done = list((beat or {}).get("attempts_done") or [])
    running = (beat or {}).get("running") or {}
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
    attempts = [*done, crashed]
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
            "the whole run); wall time to its last heartbeat"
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
    them. Run before any new launch, so a crashed attempt is recorded and counted."""
    rows = _read_rows(steps)
    out = []
    now = time.time()
    for start in unmatched_starts(rows):
        if _launcher_running(start.get("pid")):
            continue
        beat = None
        if start.get("launch_id"):
            path = heartbeat_path(steps, str(start["launch_id"]))
            try:
                beat = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                beat = None
        out.append(crashed_row(start, beat, now))
    if out:
        append_rows(steps, out)
        for r in out:
            if r.get("launch_id"):
                heartbeat_path(steps, str(r["launch_id"])).unlink(missing_ok=True)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["blocked"]:
        ap = argparse.ArgumentParser(description="is a study's blocked launch final")
        ap.add_argument("--steps", type=Path, required=True)
        ap.add_argument("--name", required=True)
        ap.add_argument("--freeze", type=Path, required=True)
        args = ap.parse_args(argv[1:])
        row = blocked_final(args.steps, args.name, args.freeze)
        if row is None:
            return 1
        print(
            f"-- {args.name}: blocked under this freeze ({row.get('reason')}, exit 3): a "
            "registered check failed, and that result is final; it is not launched again",
            file=sys.stderr,
        )
        return 0
    if argv[:1] == ["reconcile"]:
        ap = argparse.ArgumentParser(description="record crashed launches")
        ap.add_argument("--steps", type=Path, required=True)
        args = ap.parse_args(argv[1:])
        for r in reconcile(args.steps):
            print(
                f"-- {r['name']}: launch {r.get('launch_id') or '?'} (pid {r.get('pid')}) ended "
                "with no end record; recorded as a crashed attempt",
                file=sys.stderr,
            )
        return 0
    if "--" not in argv:
        print("usage: python -m oal.program.launch [options] -- COMMAND ...", file=sys.stderr)
        return 2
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
        print(str(e), file=sys.stderr)
        return REFUSED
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
