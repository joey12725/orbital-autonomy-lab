"""Run a command several times and report its CPU time and peak memory.

    python tools/rusage.py [--runs 5] [--label NAME] [--json OUT] -- COMMAND [ARGS...]

The machine this project runs on is shared and loaded, so wall time is noise. This reports,
per run, user and system CPU seconds and peak resident memory of the command and all its
waited-for descendants (``os.wait4`` rusage), with the load average at the start and end of
the run, then the minimum over the runs. ``/usr/bin/time`` is not installed here.

Numbers are measured on the machine that runs the command and depend on its load.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time


def _load() -> str:
    with open("/proc/loadavg") as fh:
        return " ".join(fh.read().split()[:3])


def run_once(cmd: list[str]) -> dict:
    load0 = _load()
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd)
    _, status, ru = os.wait4(proc.pid, 0)
    wall = time.monotonic() - t0
    proc.returncode = os.waitstatus_to_exitcode(status)
    return {
        "exit": proc.returncode,
        "user_s": ru.ru_utime,
        "sys_s": ru.ru_stime,
        "cpu_s": ru.ru_utime + ru.ru_stime,
        "max_rss_mib": ru.ru_maxrss / 1024,
        "wall_s": wall,
        "minor_faults": ru.ru_minflt,
        "load_start": load0,
        "load_end": _load(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--label", default="")
    ap.add_argument("--json", help="append one JSON line with every run and the minimum")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command")
    runs = []
    for i in range(a.runs):
        r = run_once(cmd)
        runs.append(r)
        print(
            f"[{a.label}] run {i + 1}: cpu {r['cpu_s']:.2f} s (user {r['user_s']:.2f}, sys "
            f"{r['sys_s']:.2f}), peak rss {r['max_rss_mib']:.0f} MiB, wall {r['wall_s']:.2f} s, "
            f"load {r['load_start']} -> {r['load_end']}, exit {r['exit']}",
            file=sys.stderr,
        )
        if r["exit"] != 0:
            return r["exit"]
    best = {k: min(r[k] for r in runs) for k in ("cpu_s", "user_s", "sys_s", "max_rss_mib")}
    best["wall_s"] = min(r["wall_s"] for r in runs)
    print(
        f"[{a.label}] min of {len(runs)}: cpu {best['cpu_s']:.2f} s (user {best['user_s']:.2f}, "
        f"sys {best['sys_s']:.2f}), peak rss {best['max_rss_mib']:.0f} MiB, "
        f"wall {best['wall_s']:.2f} s"
    )
    if a.json:
        with open(a.json, "a") as fh:
            fh.write(json.dumps({"label": a.label, "cmd": cmd, "runs": runs, "min": best}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
