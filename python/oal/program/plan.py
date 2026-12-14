"""The run plan of protocol OAL-CPU-01 (decision record, "Run plan" and "Drop order").

    python -m oal.program.plan make --mode eval --workers 20 --budget-minutes 120
    python -m oal.program.plan get --mode eval e tier
    python -m oal.program.plan archive --exp a --run-dir runs/program/a/eval

``make`` writes ``<runs>/plan.json`` (``plan-dev.json`` for development) before the first
scored row. For each experiment it records the tier, the thread count, the start offset, the
wall cap, the projected wall time and the reason. Tiers follow the drop order and are frozen
from **measured** development throughput (seconds per unit read from the development runs)
with 20% headroom: the largest tier whose projected wall time fits its cap. Nothing held-out
is read. An evaluation plan is written once; once held-out rows exist it is never re-planned.

The author's timeline, as offsets from the start of the run (minutes), caps and threads at a
20-thread machine (scaled by ``workers / 20`` on a smaller one):

    A   0-25  8 threads, protected (1,024 x 216)
    B   0-25  4 threads, protected (640 x 192)
    F   0-45  8 threads
    E  10-55  up to 8 threads, bounded by memory
    C  45-105 6 threads (training, then validation and evaluation)
    D  45-105 6 threads (three trainers x 2)
    report 105-120

With ``--budget-minutes M`` the caps become min(author cap, M - 15 - start): the last 15
minutes stay with manifests, intervals and the report. Without a budget every experiment is
planned at its full tier and run in sequence, each with every thread (E with at most 8).

``archive`` keeps an interrupted protected run (A or B) as complete consecutive 64-parent
blocks from the first held-out parent (100000 for A, 210000 for B), plus the residual rows
and the missing parents, in ``archive.json`` and ``rows.archived.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCHEMA = "oal.program.plan/1"
HEADROOM = 1.2
REPORT_MINUTES = 15
GIB = 1 << 30
HOST_RESERVE_GIB = 5.0


@dataclass(frozen=True)
class Tier:
    name: str
    units: float  # cost units (see Spec.unit)
    env: Mapping[str, str]


@dataclass(frozen=True)
class Spec:
    letter: str
    start: int
    cap: int
    threads: int
    unit: str
    tiers: tuple[Tier, ...]
    protected: bool = False


E_ARMS_ALL = "all"
E_ARMS_E1 = ",".join(f"E1-{c}-{s}" for c in ("nominal", "tight") for s in ("0.75", "1.00", "1.25"))
E_ARMS_TWO = "E1-nominal-1.00,E1-nominal-1.25"

SPECS: dict[str, Spec] = {
    "a": Spec("a", 0, 25, 8, "scored row", (Tier("full", 1024 * 216, {}),), protected=True),
    "b": Spec("b", 0, 25, 4, "episode", (Tier("full", 640 * 192, {}),), protected=True),
    "f": Spec(
        "f",
        0,
        45,
        8,
        "corpus decision",
        (
            Tier("full", 3584 + 768 + 768 + 512, {"OAL_F_QUOTAS": "3584/768/768/512"}),
            Tier("half", 1792 + 384 + 384 + 256, {"OAL_F_QUOTAS": "1792/384/384/256"}),
            Tier("quarter", 896 + 192 + 192 + 128, {"OAL_F_QUOTAS": "896/192/192/128"}),
        ),
    ),
    # E costs in E1-arm equivalents: cold-start arms are priced from the measured ratio.
    "e": Spec(
        "e",
        10,
        45,
        8,
        "E1 arm",
        (
            Tier("64x12", 64 * 12, {"OAL_E_ARMS": E_ARMS_ALL}),
            Tier("64x6-E1", 64 * 6, {"OAL_E_ARMS": E_ARMS_E1}),
            Tier("64x2-nominal", 64 * 2, {"OAL_E_ARMS": E_ARMS_TWO}),
        ),
    ),
    "c": Spec(
        "c",
        45,
        60,
        6,
        "episode",
        tuple(
            Tier(f"{n}-parents", n * 8 * 15, {"OAL_C_PARENTS": str(n)}) for n in (1024, 512, 256)
        ),
    ),
    "d": Spec(
        "d",
        45,
        60,
        6,
        "trainer decision",
        (
            Tier("3-blocks", 3 * 3 * 1_000_000, {"OAL_D_SEEDS": "3101,3102,3103"}),
            Tier("2-blocks", 3 * 2 * 1_000_000, {"OAL_D_SEEDS": "3101,3102"}),
            Tier("1-block", 3 * 1 * 1_000_000, {"OAL_D_SEEDS": "3101"}),
        ),
    ),
}
ORDER = ("a", "b", "e", "f", "c", "d")


def _json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def measured_cost(runs: Path, letter: str) -> dict | None:
    """Measured development cost of one unit of ``letter``: CPU seconds per unit, from the
    development run's own record. None when nothing was measured."""
    d = runs / letter / "dev"
    if letter == "a":
        c = ((_json(d / "analysis" / "summary.json") or {}).get("cost")) or {}
        if c.get("worker_seconds_per_scored_row"):
            return {"cpu_s_per_unit": float(c["worker_seconds_per_scored_row"]), "source": str(d)}
    elif letter == "b":
        t = ((_json(d / "report" / "summary.json") or {}).get("throughput_measured")) or {}
        if t.get("cpu_s_per_episode"):
            return {"cpu_s_per_unit": float(t["cpu_s_per_episode"]), "source": str(d)}
    elif letter == "e":
        c = ((_json(d / "analysis.json") or {}).get("cost")) or {}
        if (c.get("E1") or {}).get("cpu_s_mean"):
            return {
                "cpu_s_per_unit": float(c["E1"]["cpu_s_mean"]),
                "cold_cpu_s": float((c.get("E2/E3") or {}).get("cpu_s_mean") or 0.0),
                "peak_rss_mib_per_worker": e_rss_per_worker(d),
                "source": str(d),
            }
    else:
        c = _json(d / "cost.json")
        if c and c.get("cpu_s_per_unit"):
            return {"cpu_s_per_unit": float(c["cpu_s_per_unit"]), "source": str(d / "cost.json")}
    return None


def e_rss_per_worker(run_dir: Path) -> float | None:
    """Peak resident memory per concurrent E arm, MiB: the process-wide peak of each
    ``oal-mission`` batch (``VmHWM``) divided by that batch's worker count; the largest."""
    best = None
    try:
        lines = (run_dir / "batches.jsonl").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        try:
            b = json.loads(line)
        except json.JSONDecodeError:
            continue
        if b.get("peak_rss_mib") and b.get("workers"):
            v = float(b["peak_rss_mib"]) / max(
                1, min(int(b["workers"]), int(b.get("arms_run") or 1))
            )
            best = v if best is None else max(best, v)
    return best


def tier_cpu_s(spec: Spec, tier: Tier, cost: Mapping) -> float:
    if spec.letter == "e":
        e1 = cost["cpu_s_per_unit"]
        cold = cost.get("cold_cpu_s", 0.0)
        if tier.name == "64x12":
            return 64 * (6 * e1 + 6 * cold)
        return tier.units * e1
    return tier.units * cost["cpu_s_per_unit"]


def mem_available_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024 / GIB
    except OSError:
        return None
    return None


def runner_present(letter: str, root: Path = REPO) -> bool:
    return (root / "experiments" / "program" / f"run_{letter}.sh").exists()


def make_plan(
    runs: Path,
    mode: str,
    workers: int,
    budget_minutes: float | None = None,
    *,
    mem_gib: float | None = None,
    non_e_gib: float = 0.0,
    root: Path = REPO,
) -> dict:
    """The plan for every experiment. Pure apart from reading the development costs."""
    scale = min(1.0, workers / 20)
    mem = mem_available_gib() if mem_gib is None else mem_gib
    exps: dict[str, dict] = {}
    for letter in ORDER:
        spec = SPECS[letter]
        if budget_minutes is None:  # one experiment at a time: each may use every thread
            threads = min(workers, 8) if letter == "e" else workers
        else:
            threads = max(1, math.floor(spec.threads * scale + 0.5))
        cap = float(spec.cap)
        if budget_minutes is not None:
            cap = min(cap, budget_minutes - REPORT_MINUTES - spec.start)
        entry: dict = {
            "start_minutes": spec.start if budget_minutes is not None else None,
            "cap_minutes": round(cap, 1) if budget_minutes is not None else None,
            "threads": threads,
            "protected": spec.protected,
            "unit": spec.unit,
        }
        if not runner_present(letter, root):
            entry.update(tier="not run", reason=f"runner absent (run_{letter}.sh)", env={})
            exps[letter] = entry
            continue
        cost = measured_cost(runs, letter)
        if letter == "e":
            rss = (cost or {}).get("peak_rss_mib_per_worker")
            if rss and mem is not None:
                fit = math.floor((mem - HOST_RESERVE_GIB - non_e_gib) / (float(rss) / 1024))
                entry["memory"] = {
                    "available_gib": round(mem, 2),
                    "host_reserve_gib": HOST_RESERVE_GIB,
                    "non_e_demand_gib": non_e_gib,
                    "peak_rss_gib_per_arm": round(float(rss) / 1024, 2),
                    "workers_that_fit": max(fit, 0),
                }
                threads = min(threads, max(fit, 0))
                entry["threads"] = threads
            if threads == 0:
                entry.update(
                    tier="omit",
                    reason="no E worker fits in memory after the host reserve (measured peak RSS)",
                    env={},
                )
                exps[letter] = entry
                continue
        if cost is None:
            if spec.protected or budget_minutes is None:
                t = spec.tiers[0]
                entry.update(
                    tier=t.name,
                    env=dict(t.env),
                    reason="no measured development cost; full tier"
                    + (" (protected)" if spec.protected else ""),
                    projected_minutes=None,
                )
            else:
                entry.update(
                    tier="omit", reason="no measured development cost to size a tier", env={}
                )
            exps[letter] = entry
            continue
        entry["measured"] = dict(cost)
        chosen = None
        for t in spec.tiers:
            proj = tier_cpu_s(spec, t, cost) / threads * HEADROOM / 60
            if budget_minutes is None or proj <= cap or spec.protected:
                chosen = (t, proj)
                break
        if chosen is None:
            entry.update(
                tier="omit",
                reason=(
                    "smallest tier projects "
                    f"{tier_cpu_s(spec, spec.tiers[-1], cost) / threads * HEADROOM / 60:.1f} min "
                    f"> cap {cap:.1f} min"
                ),
                env={},
            )
        else:
            t, proj = chosen
            over = budget_minutes is not None and proj > cap
            entry.update(
                tier=t.name,
                env=dict(t.env),
                projected_minutes=round(proj, 2),
                reason=(
                    "protected: runs to its cap, then archives complete 64-parent blocks"
                    if over
                    else "largest tier within its cap (measured throughput, 20% headroom)"
                    if budget_minutes is not None
                    else "full tier, no budget"
                ),
            )
        exps[letter] = entry
    return {
        "schema": SCHEMA,
        "mode": mode,
        "workers": workers,
        "budget_minutes": budget_minutes,
        "headroom": HEADROOM,
        "order": list(ORDER),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiments": exps,
        "note": "tiers frozen from measured development throughput; no held-out value read",
    }


def plan_path(runs: Path, mode: str) -> Path:
    return runs / ("plan.json" if mode == "eval" else "plan-dev.json")


def held_out_rows_exist(runs: Path) -> list[str]:
    out = []
    for letter in ORDER:
        d = runs / letter / "eval"
        if d.is_dir() and any(p.stat().st_size > 0 for p in d.glob("*.jsonl")):
            out.append(letter)
    return out


class PlanError(RuntimeError):
    pass


def write_plan(runs: Path, plan: dict, *, replan: bool = False) -> tuple[Path, str]:
    """Write the plan. The evaluation plan is kept once written (``"kept"``) and is refused
    when held-out rows exist without one."""
    path = plan_path(runs, plan["mode"])
    if plan["mode"] == "eval":
        if path.exists() and not replan:
            return path, "kept"
        rows = held_out_rows_exist(runs)
        if rows:
            raise PlanError(
                f"held-out rows already exist for {', '.join(rows)}: the plan must precede the "
                "first scored row and is never re-planned after it"
            )
    runs.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n")
    return path, "written"


# ----------------------------------------------------------------------------- archive

ARCHIVE = {"a": (100000, 216), "b": (210000, 192)}
BLOCK = 64


def archive(run_dir: Path, letter: str, per_parent: int | None = None) -> dict:
    """Archive an interrupted protected run as complete consecutive 64-parent blocks."""
    first, need = ARCHIVE[letter]
    need = per_parent or need
    rows_path = run_dir / "rows.jsonl"
    counts: Counter[int] = Counter()
    lines: list[tuple[int, str]] = []
    with rows_path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                seed = int(json.loads(line)["seed"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            counts[seed] += 1
            lines.append((seed, line if line.endswith("\n") else line + "\n"))
    n = 0
    while counts.get(first + n, 0) >= need:
        n += 1
    blocks = n // BLOCK
    last = first + blocks * BLOCK
    kept = [ln for s, ln in lines if first <= s < last]
    (run_dir / "rows.archived.jsonl").write_text("".join(kept))
    rec = {
        "schema": "oal.program.archive/1",
        "experiment": letter,
        "first_parent": first,
        "rows_per_parent": need,
        "complete_blocks": blocks,
        "archived_parents": [first, last - 1] if blocks else [],
        "archived_rows": len(kept),
        "residual_rows": len(lines) - len(kept),
        "missing_or_partial_parents": sorted(
            s for s in set(counts) | set(range(first, last)) if counts.get(s, 0) < need
        )[:200],
        "status": "archival prefix only: no formal decision (decision record, interruption rule)",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (run_dir / "archive.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--mode", choices=("dev", "eval"), required=True)
    m.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    m.add_argument("--workers", type=int, default=8)
    m.add_argument("--budget-minutes", type=float, default=None)
    m.add_argument("--non-e-gib", type=float, default=0.0)
    m.add_argument("--replan", action="store_true", help="development plans only")
    m.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    g = sub.add_parser("get")
    g.add_argument("--mode", choices=("dev", "eval"), required=True)
    g.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    g.add_argument("letter")
    g.add_argument("field")
    a = sub.add_parser("archive")
    a.add_argument("--exp", choices=tuple(ARCHIVE), required=True)
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--per-parent", type=int, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "make":
        plan = make_plan(
            args.runs, args.mode, args.workers, args.budget_minutes, non_e_gib=args.non_e_gib
        )
        if args.dry_run:
            shown, how, path = plan, "would write", plan_path(args.runs, args.mode)
        else:
            try:
                path, how = write_plan(args.runs, plan, replan=args.replan and args.mode == "dev")
            except PlanError as e:
                print(f"plan refused: {e}", file=sys.stderr)
                return 3
            shown = json.loads(path.read_text())
        print(f"{how} {path}")
        for letter in shown["order"]:
            e = shown["experiments"][letter]
            print(
                f"  {letter.upper()}: {e['tier']:>14}  threads {e['threads']:>2}  "
                f"cap {e.get('cap_minutes')}  projected {e.get('projected_minutes')}  "
                f"({e['reason']})"
            )
        return 0
    if args.cmd == "get":
        plan = _json(plan_path(args.runs, args.mode))
        if plan is None:
            return 2
        e = plan["experiments"][args.letter]
        v = e.get("env", {}).get(args.field) if args.field.startswith("OAL_") else e.get(args.field)
        print("" if v is None else v)
        return 0
    rec = archive(args.run_dir, args.exp, args.per_parent)
    print(json.dumps({k: rec[k] for k in ("complete_blocks", "archived_rows", "residual_rows")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
