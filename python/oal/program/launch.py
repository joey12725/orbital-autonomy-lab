"""One step of ``run_all.sh``, run and measured (ruling G of docs/amendments-before-freeze.md).

    python -m oal.program.launch --steps runs/program/steps.jsonl --name e --threads 8 \
        --tier 64x12 [--until-epoch T] [--retries 2] -- experiments/program/run_e.sh eval ...

Runs the command, retrying an **infrastructure failure** at most ``--retries`` times (default
two) with identical inputs: the same command, arguments and environment; the runners resume
from what they have written, so every row already written, including a genuine policy failure,
is kept. Never retried: success, a refusal (exit 2), a blocked check (exit 3), an operator's
interrupt (exit 130 without a window) and the end of a contingency window. Any other non-zero
exit (a crash, a signal, an out-of-memory kill, exit 1) is an infrastructure failure.

With ``--until-epoch`` (a contingency window only; the registered plan has no outer timeout)
each attempt runs under coreutils ``timeout --signal=INT --kill-after=60`` until that time.

Before the first attempt it appends a ``started`` line (name, tier, threads, time): a study
counts as started from its launch, so a contingency recorded after an interruption never
treats it as unstarted work (ruling G: never reclassify a started matrix). When the launch
ends it appends one JSON line to ``--steps``, measured on this machine: every attempt's exit,
classification, wall time, CPU time (user + system of the command and every descendant it
waited for, from ``wait4``), peak resident memory of the largest single process (``wait4``)
and of the whole process tree (sampled every half second), and the peak number of threads
and processes of the tree (sampled). ``restarts`` counts the retries of this launch; a resumed
``run_all.sh`` adds a launch, so the timings count restarts across launches too.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = "oal.program.step/2"
REFUSED, BLOCKED, INTERRUPTED = 2, 3, 130
SAMPLE_S = 0.5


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
    kids = _children()
    todo, rss_kib, threads, procs = [root], 0, 0, 0
    while todo:
        pid = todo.pop()
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except OSError:
            continue
        procs += 1
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                rss_kib += int(line.split()[1])
            elif line.startswith("Threads:"):
                threads += int(line.split()[1])
        todo.extend(kids.get(pid, []))
    return rss_kib / 1024, threads, procs


def attempt(cmd: Sequence[str], until: float | None, kill_after: int) -> dict:
    """Run once; measure. ``exit`` is the command's status (negative for a signal)."""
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
    peak_rss = 0.0
    peak_threads = peak_procs = 0
    status = None
    ru = None
    interrupted = False
    while status is None:
        try:
            pid, st, usage = os.wait4(p.pid, os.WNOHANG)
            if pid:
                status, ru = st, usage
                break
            rss, th, pr = tree_sample(p.pid)
            peak_rss, peak_threads, peak_procs = (
                max(peak_rss, rss),
                max(peak_threads, th),
                max(peak_procs, pr),
            )
            time.sleep(SAMPLE_S)
        except KeyboardInterrupt:
            interrupted = True  # the operator's interrupt reached the child's group too
    code = os.waitstatus_to_exitcode(status)
    p.returncode = code
    wall = time.time() - t0
    window_over = windowed and time.time() >= until - 1.0
    cls = classify(code, windowed=windowed, window_over=window_over)
    if interrupted and cls == "infrastructure failure":
        cls = "interrupted"
    return {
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
) -> dict:
    """Run ``cmd`` as one launch of study ``name`` and append its measured row. ``tier`` is the
    plan's; ``tier_report`` names the record in which the runner states the tier it actually
    ran (F's freeze.json, C's manifest.json, D's plan.json), read when the launch wrote it.
    ``thread_total`` is the plan's sum of the study's configured pools (ruling G's ceiling read
    literally); the sampled peak of the process tree is recorded beside it, separately."""
    t_launch = time.time()
    steps.parent.mkdir(parents=True, exist_ok=True)
    with steps.open("a") as fh:
        fh.write(
            json.dumps(
                {
                    "name": name,
                    "exit": None,
                    "status": "started",
                    "schema": SCHEMA,
                    "tier": tier,
                    "threads": threads,
                    "started_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "evidence": "measured",
                }
            )
            + "\n"
        )
    attempts = []
    while True:
        a = attempt(cmd, until, kill_after)
        attempts.append(a)
        if a["classification"] != "infrastructure failure" or len(attempts) > retries:
            break
        print(
            f"-- {name}: infrastructure failure (exit {a['exit']}); retry "
            f"{len(attempts)} of {retries} with identical inputs",
            file=sys.stderr,
        )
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
    steps.parent.mkdir(parents=True, exist_ok=True)
    with steps.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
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
    args = ap.parse_args(argv[:i])
    cmd = argv[i + 1 :]
    if not cmd:
        print("no command after --", file=sys.stderr)
        return 2
    row = launch(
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
    )
    code = row["exit"]
    return code if 0 <= code < 256 else 128 + abs(code)


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import launch as _module  # noqa: PLW0406

    sys.exit(_module.main())
