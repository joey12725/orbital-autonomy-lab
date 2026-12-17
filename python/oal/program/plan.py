"""The run plan of protocol OAL-CPU-01 (ruling G of docs/amendments-before-freeze.md, with
ruling E for a late mission launch).

    python -m oal.program.plan make --mode eval [--workers 20]
    python -m oal.program.plan get --mode eval e tier
    python -m oal.program.plan contingency --mode eval --budget-minutes M --constraint TEXT
    python -m oal.program.plan e-launch --mode eval
    python -m oal.program.plan window --mode eval d
    python -m oal.program.plan archive --exp a --run-dir runs/program/a/eval

**The registered plan** (``make``) is uncapped and sequential: A, B, F, E, C, D in that order,
each at its full allocation (A 1,024 x 216, B 640 x 192, F 3,584/768/768/512, E 64 x 12,
C 1,024 parents, D three matched blocks of nine runs at 1,000,000 decisions), with no outer
timeout and no implicit trainer deadline. It is written to ``<runs>/plan.json``
(``plan-dev.json`` for development) before the first scored row and never re-planned once
held-out rows exist. Threads: ruling G's 20-thread total ceiling, read literally: every
study's configured pools together (its worker processes or threads plus each process's math
pool, idle or busy) stay at or below ``--workers``, itself at most 20. Each experiment runs
alone; its worker processes get single-threaded math pools, except C, whose evaluation workers
run beside the torch pool of its serial training (12 beside 8 at 20 threads), and D, whose
fixed layout (three trainers of six threads and the orchestrator's torch pool) needs all 20.
The plan states each study's sum (``thread_total``) and refuses a layout above ``--workers``
or the ceiling; the launcher records the sampled peak of the process tree separately. E at
most eight workers, admitted by ``oal-mission`` from its measured peak memory within what is available
less the 5 GiB host reserve and any measured concurrent demand. Each study has its own entry
gates; C additionally needs F's full production run (the F-to-C dependency). ``run_all.sh``
retries an infrastructure failure at most twice with identical inputs, never a refusal or a
blocked check, and records actual threads, peak memory, wall and CPU times, failures and
restarts (``oal.program.launch``). The plan also freezes the measured development costs
(``measured``), which only a contingency may read.

**The contingency** (``contingency``) is the only path to a smaller tier. It needs a
documented loss of resources independent of outcomes (``--constraint``) and fixes, once, the
end of the remaining window (``--budget-minutes`` from when it is recorded; a resume never
resets it). It reads only the plan's frozen development costs and which studies have started
(``steps.jsonl``, run directories with rows), never a result, and applies the drop order to
**unstarted** work until the sequential projection (20% headroom) fits: E to six E1 arms, then
the two nominal E1 arms; D to matched blocks of the first two registered trainer seeds, then the
first; C to the first 512, then
256 parents; F to half, then quarter quotas; otherwise the affected study is omitted (E, D, C,
F in that order). A and B stay protected at full size: they may run to the end of the window
and, if interrupted, archive complete consecutive 64-parent blocks. Reduced F blocks C's
evaluation; reduced C is a pilot only. Each unstarted study gets a window in the plan's order;
E's tier is fixed once, at its actual launch, by ruling E (``e-launch``): the window's
original end minus the actual launch time, against the frozen warm and cold arm costs, the
memory-admitted concurrency, the serial solo arm and the analysis, with 20% headroom,
searching downward from the planned tier; the selection is locked in
``e/<split>/tier-lock.json`` before the first arm and never reset on resume or shrunk after an
arm. D's training cap is the window's remainder less three minutes for checkpointing and
analysis, and D does not start training without a positive remainder (``window``).

``archive`` keeps an interrupted protected run (A or B) as complete consecutive 64-parent
blocks from the first held-out parent (the registry's ``split_eval`` start for A,
``incident_eval`` for B), plus the residual rows
and the missing parents, in ``archive.json`` and ``rows.archived.jsonl``. No verdict comes
from an archived prefix.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from oal.program import write_atomic

REPO = Path(__file__).resolve().parents[3]
SCHEMA = "oal.program.plan/3"
CONTINGENCY_SCHEMA = "oal.program.contingency/1"
E_LOCK_SCHEMA = "oal.program.e.tier-lock/1"
HEADROOM = 1.2
GIB = 1 << 30
HOST_RESERVE_GIB = 5.0
THREAD_CEILING = 20  # every configured pool of whatever runs, native and math pools included
E_MAX_WORKERS = 8
MAX_RETRIES = 2  # an infrastructure failure, identical inputs
D_RESERVE_MINUTES = 3.0  # of D's remaining window, for checkpointing and the analysis
# D: three trainers at once, two torch threads each (the protocol's thread budget for D):
# the busy threads the step row records. Its configured pools are oal.rl.pilot.thread_layout.
D_TORCH_THREADS = 6
C_TORCH_MAX = 8  # C's torch pool: min(evaluation workers, 8) (c_judgment.run)


@dataclass(frozen=True)
class Tier:
    name: str
    units: float  # cost units (see Spec.unit)
    env: Mapping[str, str]


@dataclass(frozen=True)
class Spec:
    letter: str
    unit: str
    tiers: tuple[Tier, ...]
    protected: bool = False


E_ARMS_ALL = "all"
E_ARMS_E1 = ",".join(f"E1-{c}-{s}" for c in ("nominal", "tight") for s in ("0.75", "1.00", "1.25"))
E_ARMS_TWO = "E1-nominal-1.00,E1-nominal-1.25"
# Arms per parent of each E tier, warm (E1) and cold (E2, E3).
E_TIER_ARMS = {"64x12": (6, 6), "64x6-E1": (6, 0), "64x2-nominal": (2, 0)}


def _registered() -> tuple[tuple[int, ...], dict[str, int]]:
    """The registered trainer seeds and the first parent of each namespace, from the seed
    registry (experiments/program/seeds.toml): the one place they are declared."""
    from . import seeds

    reg = seeds.load()
    trainers = next(
        tuple(int(t) for t in e["trainer_seeds"])
        for e in reg.get("stream", [])
        if e["name"] == "rl_interactions"
    )
    return trainers, {e["name"]: int(e["start"]) for e in reg.get("namespace", [])}


TRAINER_SEEDS, NAMESPACE_START = _registered()

SPECS: dict[str, Spec] = {
    "a": Spec("a", "scored row", (Tier("full", 1024 * 216, {}),), protected=True),
    "b": Spec("b", "episode", (Tier("full", 640 * 192, {}),), protected=True),
    "f": Spec(
        "f",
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
        "E1 arm",
        (
            Tier("64x12", 64 * 12, {"OAL_E_ARMS": E_ARMS_ALL}),
            Tier("64x6-E1", 64 * 6, {"OAL_E_ARMS": E_ARMS_E1}),
            Tier("64x2-nominal", 64 * 2, {"OAL_E_ARMS": E_ARMS_TWO}),
        ),
    ),
    "c": Spec(
        "c",
        "episode",
        tuple(
            Tier(f"{n}-parents", n * 8 * 15, {"OAL_C_PARENTS": str(n)}) for n in (1024, 512, 256)
        ),
    ),
    "d": Spec(
        "d",
        "trainer decision",
        tuple(
            Tier(
                f"{n}-block{'s' if n > 1 else ''}",
                3 * n * 1_000_000,
                {"OAL_D_SEEDS": ",".join(str(t) for t in TRAINER_SEEDS[:n])},
            )
            for n in (3, 2, 1)
        ),
    ),
}
# The registered order (ruling G): A, B, F, E, C, D.
ORDER = ("a", "b", "f", "e", "c", "d")
# Entry gates of each study (section 1.2), checked independently; C also needs F (below).
GATES = {
    "a": ("G0", "G1"),
    "b": ("G0", "G2"),
    "f": ("G0", "G4"),
    "e": ("G0", "G5"),
    "c": ("G0", "G3", "G4"),
    "d": ("G0", "G3"),
}
DEPENDS = {"c": ("f",)}  # the F-to-C dependency: C's evaluation needs F's full production run
# The drop order of a documented contingency (ruling G): each step lowers one unstarted
# study by one tier; then, if the projection still does not fit, studies are omitted.
DROP_STEPS = (("e", 1), ("e", 2), ("d", 1), ("d", 2), ("c", 1), ("c", 2), ("f", 1), ("f", 2))
DROP_OMIT = ("e", "d", "c", "f")
SKIPPED = ("omit", "not run")  # plan tiers that run_all.sh records as skipped


def _json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _utc(epoch: float | None = None) -> str:
    t = datetime.now(UTC) if epoch is None else datetime.fromtimestamp(epoch, UTC)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def measured_cost(runs: Path, letter: str) -> dict | None:
    """Measured development cost of one unit of ``letter``: CPU seconds per unit, from the
    development run's own record, read through the experiment's study interface
    (:func:`oal.program.report.study_for` ``.cost``), so the plan and the report read one
    number. A study without a cost may write ``runs/program/<x>/dev/cost.json``
    (``{"cpu_s_per_unit": ...}``). None when nothing was measured."""
    from .report import study_for

    d = runs / letter / "dev"
    study = study_for(letter, protocol_text="")
    c = study.cost(d) if hasattr(study, "cost") else None
    if c and c.get("seconds_per_unit"):
        out = {"cpu_s_per_unit": float(c["seconds_per_unit"]), "source": str(d)}
        if letter == "c":
            # The part of C no tier reduces (its own projection's split): the demonstration and
            # R*age episode runs, and training plus Python, which runs serially.
            out["fixed_cpu_s"] = float(c.get("fixed_cpu_s") or 0.0)
            out["fixed_serial_s"] = float(c.get("fixed_serial_s") or 0.0)
        if letter == "f":
            # Per planned corpus decision (FStudy.cost: build and audit wall x workers over
            # the tier's quota total); the exact-resume dry run is serial and fixed.
            out["fixed_serial_s"] = float(c["fixed_serial_s"])
            out["unit"] = c.get("unit")
        if letter == "e":
            # Cold-start arms not measured in development are priced as E1 arms (an upper
            # bound): an unmeasured cost is never taken as zero.
            cold = c.get("seconds_per_cold_arm")
            out["cold_cpu_s"] = float(cold) if cold else float(c["seconds_per_unit"])
            out["cold_measured"] = bool(cold)
            out["peak_rss_mib_per_worker"] = c.get("peak_rss_mib_per_worker")
            # Ruling E's serial parts: the heaviest arm, which oal-mission runs alone first to
            # measure its peak, and the analysis. None when not measured.
            a = (_json(d / "analysis.json") or {}).get("cost") or {}
            arms = [
                float(x["cpu_s_max"])
                for x in (a.get("per_arm") or {}).values()
                if x.get("cpu_s_max") is not None
            ]
            out["solo_arm_cpu_s"] = max(arms) if arms else None
            wall = a.get("analysis_wall_s")
            out["analysis_wall_s"] = float(wall) if wall is not None else None
        return out
    c = _json(d / "cost.json")
    if c and c.get("cpu_s_per_unit"):
        return {"cpu_s_per_unit": float(c["cpu_s_per_unit"]), "source": str(d / "cost.json")}
    return None


def e_rss_per_worker(run_dir: Path) -> float | None:
    """Peak resident memory per concurrent E arm, MiB, from the ``batches.jsonl`` that
    ``oal-mission`` writes: each batch's measured solo peak of one arm (``per_arm_peak_mib``),
    else its process-wide peak (``VmHWM``) divided by the workers it admitted; the largest."""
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
        if b.get("per_arm_peak_mib"):
            v = float(b["per_arm_peak_mib"])
        elif b.get("peak_rss_mib") and b.get("workers_admitted"):
            v = float(b["peak_rss_mib"]) / max(
                1, min(int(b["workers_admitted"]), int(b.get("arms_run") or 1))
            )
        else:
            continue
        best = v if best is None else max(best, v)
    return best


def tier_cpu_s(spec: Spec, tier: Tier, cost: Mapping) -> float:
    """CPU seconds of a tier's units, the part that more threads shorten."""
    if spec.letter == "e":
        warm, cold = E_TIER_ARMS[tier.name]
        return 64 * (warm * cost["cpu_s_per_unit"] + cold * cost.get("cold_cpu_s", 0.0))
    if spec.letter == "c":
        # C's demonstrations and R*age runs do not shrink with the tier.
        return cost.get("fixed_cpu_s", 0.0) + tier.units * cost["cpu_s_per_unit"]
    return tier.units * cost["cpu_s_per_unit"]


def tier_minutes(spec: Spec, tier: Tier, cost: Mapping, threads: int) -> float:
    """Projected wall minutes of a tier with the 20% headroom: its CPU seconds over its threads,
    plus what runs serially whatever the threads (C's training and Python stages, as C's own
    projection counts them: c_judgment.projected_wall_s)."""
    wall = tier_cpu_s(spec, tier, cost) / max(1, threads) + cost.get("fixed_serial_s", 0.0)
    return wall * HEADROOM / 60


def e_tier_minutes(tier: Tier, cost: Mapping, workers: int) -> float | None:
    """Ruling E's projection of one E tier, wall minutes with 20% headroom: the frozen warm and
    cold arm costs over the memory-admitted workers, plus the serial work (the heaviest arm,
    run alone first) and the analysis. None when a serial part was not measured: an unmeasured
    cost is never taken as zero."""
    solo, analysis = cost.get("solo_arm_cpu_s"), cost.get("analysis_wall_s")
    if solo is None or analysis is None or workers < 1:
        return None
    wall = tier_cpu_s(SPECS["e"], tier, cost) / workers + float(solo) + float(analysis)
    return wall * HEADROOM / 60


# A development run (and a test) may state the available memory instead of reading it; an
# evaluation plan always reads /proc/meminfo (e_launch ignores this there).
MEM_OVERRIDE = "OAL_MEM_AVAILABLE_GIB"


def mem_available_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024 / GIB
    except OSError:
        return None
    return None


def e_workers_that_fit(rss_mib: float | None, mem_gib: float | None, non_e_gib: float) -> int:
    """E workers that fit in memory: (available - 5 GiB host reserve - measured concurrent
    demand) / measured peak per arm, never more than eight. Without a measured peak or a
    reading of available memory, none: never an unbounded guess."""
    if not rss_mib or mem_gib is None:
        return 0
    fit = math.floor((mem_gib - HOST_RESERVE_GIB - non_e_gib) / (float(rss_mib) / 1024))
    return max(0, min(E_MAX_WORKERS, fit))


def runner_present(letter: str, root: Path = REPO) -> bool:
    return (root / "experiments" / "program" / f"run_{letter}.sh").exists()


def pools(letter: str, threads: int) -> dict[str, str]:
    """Math and native thread pools of one study's processes, so that the study's threads in
    total stay within its allocation: worker processes run single-threaded pools; C trains
    serially with a torch pool of min(threads, 8) beside its ``threads`` evaluation workers; D
    sets its own (two torch threads per trainer)."""
    single = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    }
    if letter == "c":
        m = str(min(threads, C_TORCH_MAX))
        return {**single, "OMP_NUM_THREADS": m, "MKL_NUM_THREADS": m, "OPENBLAS_NUM_THREADS": m}
    if letter == "d":
        return {
            **single,
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
        }
    return single


F_DRYRUN_THREADS = 6  # F's exact-resume dry run after the freeze: two processes x three threads


def d_thread_total() -> int:
    """D's configured pools, from the pilot's own constants (``oal.rl.pilot.thread_layout``)."""
    from oal.rl.pilot import thread_layout

    return int(thread_layout()["total"])


def thread_total(letter: str, threads: int) -> int:
    """The study's configured pools together, every native and math pool included, idle or
    busy (ruling G read literally): D's fixed layout (``d_thread_total``); C's evaluation
    workers (``threads``) beside the torch pool of its training (``min(threads, 8)``), which
    outlives the training in the same process; F's generation and audit (``threads``), or its
    two-process dry run (six) after them; otherwise the worker processes, each with a
    single-threaded math pool. The launcher's sampled peak, recorded separately, also counts
    the interpreters' own threads."""
    if letter == "d":
        return d_thread_total()
    if letter == "c":
        return threads + min(threads, C_TORCH_MAX)
    if letter == "f":
        return max(threads, F_DRYRUN_THREADS)
    return threads


def study_threads(letter: str, workers: int) -> int:
    """The ``threads`` a study is launched with under a cap of ``workers`` configured threads:
    E at most eight workers; D its fixed torch threads; C the most evaluation workers whose sum
    with the torch pool stays within the cap (12 beside 8 at 20); every other study the cap."""
    if letter == "e":
        return min(workers, E_MAX_WORKERS)
    if letter == "d":
        return D_TORCH_THREADS
    if letter == "c":
        return max(t for t in range(workers + 1) if thread_total("c", t) <= workers)
    return workers


def layout_problems(plan: Mapping) -> list[str]:
    """Why a plan's thread layout breaks ruling G: a study that runs (any tier but not run or
    omit) whose configured pools exceed the plan's ``workers`` or the 20-thread ceiling, or a
    study that would run with no thread at all."""
    cap = plan.get("workers")
    out = []
    if not isinstance(cap, int) or not 1 <= cap <= THREAD_CEILING:
        return [f"the plan's --workers {cap!r} is not 1 to {THREAD_CEILING}"]
    for letter, e in (plan.get("experiments") or {}).items():
        if e.get("tier") in SKIPPED:
            continue
        total, threads = e.get("thread_total"), e.get("threads")
        if not isinstance(total, int) or not isinstance(threads, int) or threads < 1:
            out.append(f"{letter.upper()} states no thread layout")
        elif total > min(cap, THREAD_CEILING):
            out.append(
                f"{letter.upper()}'s configured pools sum to {total} threads, above "
                + (
                    f"--workers {cap}"
                    if cap < THREAD_CEILING
                    else f"the {THREAD_CEILING}-thread ceiling"
                )
                + f" (ruling G counts every native and math pool); {letter.upper()} needs "
                f"--workers {total} or more"
            )
    return out


def dev_host_load(runs: Path, letter: str) -> dict | None:
    """The host's load while the development cost of ``letter`` was measured: the sampled
    1-minute load average (its maximum over the attempt) and the CPU count the launcher
    recorded on the last done development launch of the study (``steps-dev.jsonl``). A cost
    measured on a host loaded beyond its CPUs is no estimate of an unloaded one: the plan
    records it and warns, and refuses nothing. None when no load was recorded."""
    found = None
    try:
        lines = (runs / "steps-dev.jsonl").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(r, dict)
            and str(r.get("name", "")).split("@")[0] == letter
            and r.get("status") == "done"
            and r.get("host_load_1m_max_sampled") is not None
        ):
            found = r
    if found is None:
        return None
    load, cpus = float(found["host_load_1m_max_sampled"]), found.get("host_cpus")
    return {
        "load_1m_max_sampled": load,
        "cpus": cpus,
        "loaded": bool(cpus) and load > float(cpus),
    }


def make_plan(
    runs: Path,
    mode: str,
    workers: int,
    *,
    mem_gib: float | None = None,
    non_e_gib: float = 0.0,
    root: Path = REPO,
) -> dict:
    """The registered plan (ruling G): every study at its full tier, in order, uncapped. Pure
    apart from reading the development costs, which it freezes for a contingency."""
    if not 1 <= workers <= THREAD_CEILING:
        raise ValueError(f"--workers must be 1 to {THREAD_CEILING} (the thread ceiling)")
    mem = mem_available_gib() if mem_gib is None else mem_gib
    exps: dict[str, dict] = {}
    warnings: list[str] = []
    for letter in ORDER:
        spec = SPECS[letter]
        threads = study_threads(letter, workers)
        entry: dict = {
            "threads": threads,
            "thread_total": thread_total(letter, threads),
            "pools": pools(letter, threads),
            "protected": spec.protected,
            "unit": spec.unit,
            "gates": list(GATES[letter]),
            "depends_on": list(DEPENDS.get(letter, ())),
        }
        if letter == "c":
            entry["layout"] = (
                f"{threads} evaluation workers beside a torch pool of {min(threads, C_TORCH_MAX)}"
            )
        elif letter == "d":
            entry["layout"] = "three trainers x (2 torch + 2 step + 1 + 1 manifest) + 2 torch"
        if not runner_present(letter, root):
            entry.update(tier="not run", reason=f"runner absent (run_{letter}.sh)", env={})
            exps[letter] = entry
            continue
        cost = measured_cost(runs, letter)
        t = spec.tiers[0]
        entry.update(tier=t.name, env=dict(t.env), reason="registered full allocation, uncapped")
        if letter == "e":
            rss = (cost or {}).get("peak_rss_mib_per_worker")
            entry["memory"] = {
                "available_gib_at_plan": None if mem is None else round(mem, 2),
                "host_reserve_gib": HOST_RESERVE_GIB,
                "non_e_demand_gib": non_e_gib,
                "peak_rss_gib_per_arm": None if not rss else round(float(rss) / 1024, 3),
                "admission": "oal-mission admits workers at run time from its measured peak, "
                "within available memory less the host reserve, at most --workers",
            }
        if cost is not None:
            entry["measured"] = dict(cost)
            host = dev_host_load(runs, letter)
            entry["measured"]["host_load"] = host
            if host and host["loaded"]:
                warnings.append(
                    f"{letter.upper()}'s development cost was measured at a 1-minute load of "
                    f"{host['load_1m_max_sampled']:.1f} on {host['cpus']} CPUs: its projection "
                    "may overstate an unloaded run"
                )
            if letter == "e":
                proj = e_tier_minutes(t, cost, threads)
            else:
                proj = tier_minutes(spec, t, cost, threads)
            entry["projected_minutes"] = None if proj is None else round(proj, 2)
        else:
            entry["projected_minutes"] = None
        exps[letter] = entry
    plan = {
        "schema": SCHEMA,
        "kind": "registered",
        "mode": mode,
        "workers": workers,
        "thread_ceiling": THREAD_CEILING,
        "e_max_workers": E_MAX_WORKERS,
        "host_reserve_gib": HOST_RESERVE_GIB,
        "uncapped": True,
        "outer_timeout": None,
        "trainer_deadline": None,
        "retries": {
            "max": MAX_RETRIES,
            "of": "infrastructure failures only, with identical inputs; refusals (exit 2) and "
            "blocked checks (exit 3) are never retried; policy failures stay in the rows",
        },
        "headroom": HEADROOM,
        "order": list(ORDER),
        "created_utc": _utc(),
        "experiments": exps,
        "note": "uncapped sequential plan at full allocation (ruling G); the measured "
        "development costs are frozen here for a documented contingency only; no held-out "
        "value read",
        "threads_counted": "every configured pool of a study, native and math, idle or busy, "
        "at or below workers (ruling G's 20-thread total ceiling read literally)",
        "warnings": warnings,
    }
    bad = layout_problems(plan)
    if bad:
        raise ValueError("; ".join(bad))
    return plan


# ----------------------------------------------------------------------------- contingency


def started(runs: Path, mode: str) -> list[str]:
    """Studies that have started: a step record of any launch (the launcher writes a
    ``started`` line before the first attempt), or (evaluation) a held-out run directory at all
    (a runner binds it to the freeze, ``freeze-binding.json``, before it writes anything else;
    F writes no rows until its generation ends). A started study keeps its tier: the drop order
    only touches unstarted work. A development run directory also holds the development costs,
    so in development only the step records count."""
    split = "eval" if mode == "eval" else "dev"
    out = set()
    steps = runs / f"steps{'' if mode == 'eval' else '-' + mode}.jsonl"
    try:
        for line in steps.read_text().splitlines():
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = str(s.get("name", "")).split("@")[0]
            if name in SPECS and s.get("status") not in ("skipped", "not run"):
                out.add(name)
    except OSError:
        pass
    for letter in ORDER if split == "eval" else ():
        d = runs / letter / split
        if d.is_dir() and any(d.iterdir()):
            out.add(letter)
    return [x for x in ORDER if x in out]


def make_contingency(
    plan: Mapping,
    *,
    budget_minutes: float,
    constraint: str,
    started_: Sequence[str],
    now: float | None = None,
) -> dict:
    """The drop order applied to unstarted work under a documented loss of resources (ruling
    G), from the plan's frozen development costs only. Fixes the window's end once."""
    if not constraint or not constraint.strip():
        raise PlanError(
            "a contingency needs a documented loss of resources independent of outcomes "
            "(--constraint TEXT); without one the registered plan runs uncapped"
        )
    if budget_minutes <= 0:
        raise PlanError("--budget-minutes must be positive")
    now = time.time() if now is None else now
    exps = plan["experiments"]
    level: dict[str, int | str] = {}
    notes: dict[str, str] = {}
    for x in ORDER:
        e = exps[x]
        if x in started_ or e.get("tier") in SKIPPED:
            continue
        names = [t.name for t in SPECS[x].tiers]
        level[x] = names.index(e["tier"]) if e["tier"] in names else 0

    def projected(x: str) -> float | None:
        lv = level[x]
        if lv == "omit":
            return 0.0
        e = exps[x]
        cost = e.get("measured")
        if not cost:
            return None
        t = SPECS[x].tiers[int(lv)]
        if x == "e":
            return e_tier_minutes(t, cost, int(e["threads"]))
        m = tier_minutes(SPECS[x], t, cost, int(e["threads"]))
        return m + (D_RESERVE_MINUTES if x == "d" else 0.0)

    def blocked_c() -> None:
        f = level.get("f")
        if "c" in level and level["c"] != "omit" and isinstance(f, int) and f > 0:
            level["c"] = "omit"
            notes["c"] = "reduced F blocks C's evaluation (ruling G)"

    # An unmeasured cost cannot be sized: that study is omitted (never a guess), except a
    # protected one, which then runs to the end of the window.
    for x in list(level):
        if projected(x) is None and not SPECS[x].protected:
            level[x] = "omit"
            notes[x] = "no frozen development cost to size it (an unmeasured cost is never zero)"
    blocked_c()

    def total() -> float:
        return sum(projected(x) or 0.0 for x in level if not SPECS[x].protected) + sum(
            projected(x) or budget_minutes for x in level if SPECS[x].protected
        )

    applied: list[str] = []
    for x, lv in DROP_STEPS:
        if total() <= budget_minutes:
            break
        if x in level and level[x] != "omit" and int(level[x]) < lv:
            level[x] = lv
            applied.append(f"{x.upper()} to {SPECS[x].tiers[lv].name}")
            blocked_c()
    for x in DROP_OMIT:
        if total() <= budget_minutes:
            break
        if x in level and level[x] != "omit":
            level[x] = "omit"
            notes[x] = "omitted: its smallest tier does not fit the remaining window"
            applied.append(f"omit {x.upper()}")
            if x == "f" and "c" in level and level["c"] != "omit":
                level["c"] = "omit"
                notes["c"] = "F omitted: C's evaluation is blocked"
    end = now + 60 * budget_minutes
    cursor = now
    out: dict[str, dict] = {}
    for x in ORDER:
        if x not in level:
            continue
        lv = level[x]
        if lv == "omit":
            out[x] = {"tier": "omit", "env": {}, "reason": notes.get(x, "omitted")}
            continue
        t = SPECS[x].tiers[int(lv)]
        m = projected(x)
        if SPECS[x].protected:
            win_end = end  # protected: may run to the end of the window, then archive
        else:
            win_end = min(end, cursor + 60 * (m or 0.0))
        cursor = min(end, cursor + 60 * (m if m is not None else budget_minutes))
        out[x] = {
            "tier": t.name,
            "env": dict(t.env),
            "projected_minutes": None if m is None else round(m, 2),
            "window_end_epoch": round(win_end, 3),
            "window_end_utc": _utc(win_end),
            "reason": "protected at full size"
            if SPECS[x].protected
            else ("registered tier fits" if int(lv) == 0 else "reduced by the drop order"),
        }
    fits = total() <= budget_minutes
    return {
        "schema": CONTINGENCY_SCHEMA,
        "mode": plan["mode"],
        "constraint": constraint.strip(),
        "recorded_utc": _utc(now),
        "start_epoch": round(now, 3),
        "budget_minutes": budget_minutes,
        "end_epoch": round(end, 3),
        "end_utc": _utc(end),
        "costs": "the registered plan's frozen development costs (plan.json `measured`); no "
        "result read",
        "plan_created_utc": plan.get("created_utc"),
        "started": list(started_),
        "unchanged": [x for x in ORDER if x in started_],
        "drop_steps_applied": applied,
        "fits": fits,
        "experiments": out,
        "optional_work": "none scheduled by the plan, so nothing optional is dropped first",
        "note": "unstarted work only; A and B protected; reduced C is a pilot; reduced F blocks "
        "C; E's tier is fixed again at its actual launch (ruling E)",
    }


def contingency_path(runs: Path, mode: str) -> Path:
    return runs / ("contingency.json" if mode == "eval" else f"contingency-{mode}.json")


def write_contingency(runs: Path, rec: dict) -> tuple[Path, str]:
    """Record the contingency once: a resume follows the recorded one (its window end is never
    reset)."""
    path = contingency_path(runs, rec["mode"])
    if path.exists():
        return path, "kept"
    runs.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(rec, indent=2) + "\n")
    return path, "written"


def effective(plan: Mapping, contingency: Mapping | None, letter: str) -> dict:
    """The plan entry of ``letter`` with the contingency's tier and window, when one applies."""
    e = dict(plan["experiments"][letter])
    c = (contingency or {}).get("experiments", {}).get(letter)
    if c:
        e.update(c)
        e["contingency"] = True
    return e


# ----------------------------------------------------------------------------- ruling E


def e_lock_path(runs: Path, mode: str) -> Path:
    return runs / "e" / ("eval" if mode == "eval" else "dev") / "tier-lock.json"


def e_has_arms(runs: Path, mode: str) -> bool:
    d = runs / "e" / ("eval" if mode == "eval" else "dev")
    p = d / "rows.jsonl"
    return p.exists() and p.stat().st_size > 0


def e_launch(
    runs: Path,
    mode: str,
    *,
    now: float | None = None,
    mem_gib: float | None = None,
    non_e_gib: float = 0.0,
) -> dict:
    """E's tier, fixed once before its first arm and locked (ruling E). Without a contingency
    the registered tier (lateness has no effect). In a contingency: the window's original end
    minus the actual launch time, against the frozen costs, memory-admitted workers, serial
    solo arm and analysis with 20% headroom, searching downward from the planned tier, then
    omit. A lock is never recomputed; arms already run without a lock keep the planned tier."""
    path = e_lock_path(runs, mode)
    old = _json(path)
    if old:
        return old
    plan = _json(plan_path(runs, mode))
    if plan is None:
        raise PlanError(f"no plan at {plan_path(runs, mode)}")
    cont = _json(contingency_path(runs, mode))
    e = effective(plan, cont, "e")
    now = time.time() if now is None else now
    rec: dict = {
        "schema": E_LOCK_SCHEMA,
        "mode": mode,
        "locked_utc": _utc(now),
        "launch_epoch": round(now, 3),
        "planned_tier": e.get("tier"),
    }
    if e.get("tier") in SKIPPED:
        rec.update(tier="omit", arms=None, reason=e.get("reason", "not planned"))
    elif cont is None or "window_end_epoch" not in e:
        rec.update(
            tier=e["tier"],
            arms=e["env"].get("OAL_E_ARMS"),
            reason="registered uncapped plan: lateness has no effect",
        )
    elif e_has_arms(runs, mode):
        rec.update(
            tier=e["tier"],
            arms=e["env"].get("OAL_E_ARMS"),
            reason="arms already ran: the tier is never shrunk after an arm",
        )
    else:
        cost = e.get("measured") or plan["experiments"]["e"].get("measured") or {}
        source = "/proc/meminfo MemAvailable at launch"
        if mem_gib is None and mode != "eval" and os.environ.get(MEM_OVERRIDE):
            mem_gib, source = float(os.environ[MEM_OVERRIDE]), f"{MEM_OVERRIDE} (development)"
        elif mem_gib is not None:
            source = "given"
        mem = mem_available_gib() if mem_gib is None else mem_gib
        fit = e_workers_that_fit(cost.get("peak_rss_mib_per_worker"), mem, non_e_gib)
        workers = min(int(plan["experiments"]["e"]["threads"]), fit)
        remaining_min = (float(e["window_end_epoch"]) - now) / 60
        names = [t.name for t in SPECS["e"].tiers]
        start = names.index(e["tier"])
        tried = []
        chosen = None
        for t in SPECS["e"].tiers[start:]:
            proj = e_tier_minutes(t, cost, workers) if workers else None
            tried.append({"tier": t.name, "projected_minutes": proj})
            if proj is not None and proj <= remaining_min:
                chosen = t
                break
        rec["calculation"] = {
            "window_end_utc": e.get("window_end_utc"),
            "remaining_minutes": round(remaining_min, 3),
            "frozen_costs": {
                k: cost.get(k)
                for k in (
                    "cpu_s_per_unit",
                    "cold_cpu_s",
                    "cold_measured",
                    "solo_arm_cpu_s",
                    "analysis_wall_s",
                    "peak_rss_mib_per_worker",
                )
            },
            "memory": {
                "available_gib": None if mem is None else round(mem, 2),
                "available_source": source,
                "host_reserve_gib": HOST_RESERVE_GIB,
                "non_e_demand_gib": non_e_gib,
                "workers_that_fit": fit,
            },
            "workers": workers,
            "headroom": HEADROOM,
            "tiers_tried": tried,
        }
        if chosen is None:
            rec.update(
                tier="omit",
                arms=None,
                reason="no tier from the planned one down fits the remaining window",
            )
        else:
            rec.update(
                tier=chosen.name,
                arms=chosen.env["OAL_E_ARMS"],
                reason="largest tier from the planned one down that fits the remaining window",
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def e_arms_refusal(lock: Path, arms: str) -> str | None:
    """Why ``run_e.sh eval`` may not run ``arms`` (None when it may): an E tier lock exists and
    names another tier, or omits E (ruling E: the tier fixed at launch is never changed); or no
    lock exists and ``arms`` is a reduced tier, which only ruling E's recorded calculation
    (``e-launch``, through run_all.sh) may choose."""
    if not lock.exists():
        if arms != E_ARMS_ALL:
            return (
                f"refusing --arms {arms}: a reduced E tier runs only under the tier lock of "
                f"ruling E ({lock}, written by run_all.sh through `plan e-launch`); without "
                "one only the registered tier (all) runs"
            )
        return None
    try:
        rec = json.loads(lock.read_text())
    except ValueError:
        return f"the E tier lock {lock} is not valid JSON"
    locked = "omit" if rec.get("tier") == "omit" else (rec.get("arms") or E_ARMS_ALL)
    if locked != arms:
        return f"refusing --arms {arms}: the locked tier is {rec.get('tier')} ({locked}) in {lock}"
    return None


def window_left_minutes(
    runs: Path, mode: str, letter: str, now: float | None = None
) -> float | None:
    """Minutes left in ``letter``'s contingency window, None without a contingency."""
    plan = _json(plan_path(runs, mode))
    cont = _json(contingency_path(runs, mode))
    if plan is None or cont is None:
        return None
    e = effective(plan, cont, letter)
    if "window_end_epoch" not in e:
        return None
    now = time.time() if now is None else now
    return (float(e["window_end_epoch"]) - now) / 60


# ----------------------------------------------------------------------------- files


def plan_path(runs: Path, mode: str) -> Path:
    return runs / ("plan.json" if mode == "eval" else "plan-dev.json")


def held_out_rows_exist(runs: Path) -> list[str]:
    out = []
    for letter in ORDER:
        d = runs / letter / "eval"
        # D's held-out pilot writes under d/eval/pilot (R*'s rows; each trainer's under runs/).
        found = d.rglob("*.jsonl") if letter == "d" else d.glob("*.jsonl")
        if d.is_dir() and any(p.stat().st_size > 0 for p in found):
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
            kept = _json(path) or {}
            bad = (
                [f"schema {kept.get('schema')!r} is not {SCHEMA}"]
                if kept.get("schema") != SCHEMA
                else layout_problems(kept)
            )
            if bad:
                raise PlanError(
                    f"the kept evaluation plan {path} breaks ruling G's thread ceiling or "
                    f"predates its literal reading: {'; '.join(bad)}; move it aside before the "
                    "first scored row (never after)"
                )
            return path, "kept"
        rows = held_out_rows_exist(runs)
        if rows:
            raise PlanError(
                f"held-out rows already exist for {', '.join(rows)}: the plan must precede the "
                "first scored row and is never re-planned after it"
            )
    runs.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(plan, indent=2) + "\n")
    return path, "written"


# ----------------------------------------------------------------------------- archive

# From the first held-out parent of each protected study's namespace (the seed registry), the
# rows each parent holds.
ARCHIVE = {"a": (NAMESPACE_START["split_eval"], 216), "b": (NAMESPACE_START["incident_eval"], 192)}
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
        "created_utc": _utc(),
    }
    (run_dir / "archive.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


# ----------------------------------------------------------------------------- CLI


def _print_plan(plan: Mapping, cont: Mapping | None, how: str, path: Path) -> None:
    print(f"{how} {path}")
    kind = "contingency" if cont else plan.get("kind", "registered")
    print(f"  {kind} plan, {plan['workers']} threads, order {' '.join(plan['order']).upper()}")
    if cont:
        print(f"  constraint: {cont['constraint']}; window ends {cont['end_utc']}")
    for letter in plan["order"]:
        e = effective(plan, cont, letter)
        win = f"  window to {e['window_end_utc']}" if e.get("window_end_utc") else ""
        print(
            f"  {letter.upper()}: {e['tier']:>14}  threads {e['threads']:>2} "
            f"(pools {e.get('thread_total', '?'):>2})  "
            f"projected {e.get('projected_minutes')} min{win}  ({e['reason']})"
        )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="the registered plan")
    m.add_argument("--mode", choices=("dev", "eval"), required=True)
    m.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    m.add_argument("--workers", type=int, default=THREAD_CEILING)
    m.add_argument("--non-e-gib", type=float, default=0.0)
    m.add_argument("--replan", action="store_true", help="development plans only")
    m.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    c = sub.add_parser("contingency", help="the drop order under a documented constraint")
    c.add_argument("--mode", choices=("dev", "eval"), required=True)
    c.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    c.add_argument("--budget-minutes", type=float, required=True)
    c.add_argument("--constraint", required=True)
    c.add_argument("--dry-run", action="store_true")
    g = sub.add_parser("get")
    g.add_argument("--mode", choices=("dev", "eval"), required=True)
    g.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    g.add_argument("key", nargs="+", metavar="KEY", help="LETTER FIELD, or a plan field")
    el = sub.add_parser("e-launch", help="E's tier at its launch, locked (ruling E)")
    el.add_argument("--mode", choices=("dev", "eval"), required=True)
    el.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    el.add_argument("--non-e-gib", type=float, default=0.0)
    ca = sub.add_parser("check-e-arms", help="refuse arms other than E's locked tier")
    ca.add_argument("--lock", type=Path, required=True)
    ca.add_argument("--arms", required=True)
    w = sub.add_parser("window", help="minutes left in a study's contingency window")
    w.add_argument("--mode", choices=("dev", "eval"), required=True)
    w.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    w.add_argument("letter", choices=ORDER)
    a = sub.add_parser("archive")
    a.add_argument("--exp", choices=tuple(ARCHIVE), required=True)
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--per-parent", type=int, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "make":
        try:
            plan = make_plan(args.runs, args.mode, args.workers, non_e_gib=args.non_e_gib)
        except ValueError as e:
            print(f"plan refused: {e}", file=sys.stderr)
            return 2
        if args.dry_run:
            _print_plan(plan, None, "would write", plan_path(args.runs, args.mode))
            for w in plan["warnings"]:
                print(f"   warning: {w}", file=sys.stderr)
            return 0
        # The plan is bound to the program freeze it was made under (the checklist and the
        # report read a plan only for this freeze); the evaluation plan needs one.
        freeze = _json(args.runs / ("freeze.json" if args.mode == "eval" else "freeze-dev.json"))
        if freeze is None and args.mode == "eval":
            print(
                "plan refused: no evaluation freeze record; run experiments/program/freeze.sh "
                "eval first",
                file=sys.stderr,
            )
            return 2
        plan["freeze_fingerprint"] = (freeze or {}).get("fingerprint")
        plan["git_revision"] = (freeze or {}).get("git_revision")
        try:
            path, how = write_plan(args.runs, plan, replan=args.replan and args.mode == "dev")
        except PlanError as e:
            print(f"plan refused: {e}", file=sys.stderr)
            return 2
        written = json.loads(path.read_text())
        _print_plan(written, None, how, path)
        for w in written.get("warnings") or ():
            print(f"   warning: {w}", file=sys.stderr)
        return 0
    if args.cmd == "contingency":
        plan = _json(plan_path(args.runs, args.mode))
        if plan is None or plan.get("schema") != SCHEMA:
            print("contingency refused: no registered plan of this schema", file=sys.stderr)
            return 2
        old = _json(contingency_path(args.runs, args.mode))
        if old is not None:
            if (
                old.get("budget_minutes") != args.budget_minutes
                or old.get("constraint") != args.constraint.strip()
            ):
                print(
                    "   a contingency is already recorded: following it (its window end is "
                    "never reset)",
                    file=sys.stderr,
                )
            _print_plan(plan, old, "kept", contingency_path(args.runs, args.mode))
            return 0
        try:
            rec = make_contingency(
                plan,
                budget_minutes=args.budget_minutes,
                constraint=args.constraint,
                started_=started(args.runs, args.mode),
            )
        except PlanError as e:
            print(f"contingency refused: {e}", file=sys.stderr)
            return 2
        if args.dry_run:
            _print_plan(plan, rec, "would write", contingency_path(args.runs, args.mode))
            return 0
        path, how = write_contingency(args.runs, rec)
        _print_plan(plan, rec, how, path)
        return 0
    if args.cmd == "get":
        plan = _json(plan_path(args.runs, args.mode))
        if plan is None:
            return 2
        if len(args.key) == 1:  # a field of the plan itself (order, workers, ...)
            v = plan.get(args.key[0])
            print(" ".join(map(str, v)) if isinstance(v, list) else "" if v is None else v)
            return 0
        letter, fld = args.key[:2]
        e = effective(plan, _json(contingency_path(args.runs, args.mode)), letter)
        if fld.startswith("OAL_"):
            v = e.get("env", {}).get(fld)
        elif fld == "pools":
            v = " ".join(f"{k}={val}" for k, val in sorted(e.get("pools", {}).items()))
        else:
            v = e.get(fld)
        print("" if v is None else v)
        return 0
    if args.cmd == "e-launch":
        try:
            rec = e_launch(args.runs, args.mode, non_e_gib=args.non_e_gib)
        except PlanError as e:
            print(f"e-launch refused: {e}", file=sys.stderr)
            return 2
        print(rec["arms"] if rec.get("arms") else "omit")
        print(
            f"   E tier {rec['tier']} ({rec['reason']}), locked in "
            f"{e_lock_path(args.runs, args.mode)}",
            file=sys.stderr,
        )
        return 0
    if args.cmd == "check-e-arms":
        why = e_arms_refusal(args.lock, args.arms)
        if why:
            print(f"run_e.sh: {why}", file=sys.stderr)
            return 2
        return 0
    if args.cmd == "window":
        left = window_left_minutes(args.runs, args.mode, args.letter)
        print("" if left is None else f"{left:.3f}")
        return 0
    rec = archive(args.run_dir, args.exp, args.per_parent)
    print(json.dumps({k: rec[k] for k in ("complete_blocks", "archived_rows", "residual_rows")}))
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import plan as _module  # noqa: PLW0406

    sys.exit(_module.main())
