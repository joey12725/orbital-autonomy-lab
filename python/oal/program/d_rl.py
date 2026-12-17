"""Experiment D analysis: the reporting of protocol OAL-CPU-01, section 5, for RL pilots.

Reads one pilot (or harness-check) directory written by ``python -m oal.rl.pilot`` and
writes, for every algorithm and trainer seed separately:

- training decisions, episodes, waves and gradient updates; overshoot, elapsed time, CPU
  time and peak RSS; end-to-end decisions per second and the time spent in environment,
  inference, optimization and serialization (``runs.csv``);
- initial and final greedy evaluation share; differences from initialization and from the
  frozen strongest rule R* with descriptive paired-parent 95% intervals (50,000 whole-parent
  resamples, PCG64 seed 20261214); worst-5% episode mean and fifth percentile; applied-action
  mismatch, invalid proposals, fallbacks, stale choices and violations (``evaluation.csv``);
- across-training-seed standard deviation and range per method (``seeds.csv``);
- checkpoint restart equivalence (``restart_check`` in ``report.json``);
- training curves against submitted decisions (``training_curves.svg``).

Every row carries ``study_status = "pilot"`` and an ``evidence`` label. The output never
orders the methods: they appear in the protocol's listed order whatever their numbers, and
`order_methods` refuses. The mandatory caption is printed verbatim only when it is accurate
(all nine runs complete through the first complete wave at or past one million submitted
decisions, with initial, final and R* evaluations on the identical 256 parents, the
checkpoint restart check present and equivalent, a clean work tree and every run a
pilot-mode run at the registered budget); otherwise an accurate caption says what was run.
A directory that misses one of the last four conditions is a harness check (D row: "restart
mismatch ... shortened training ... are harness checks"), and its evidence label and caption
say so and why. The plan, every R* row, the restart check and every run must carry the same
build (commit, native module, `oal` binary, families; ``oal.rl.pilot.BUILD_KEYS``) and R*;
mixed or missing provenance is refused (amendment 1).

    python -m oal.program.d_rl RUN_DIR [--out RUN_DIR/report] [--resamples 50000]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

STUDY_STATUS = "pilot"
METHODS = ("ddqn", "ippo", "rippo")
METHOD_NAMES = {"ddqn": "Independent Double DQN", "ippo": "IPPO", "rippo": "Recurrent IPPO"}
BUDGET = 1_000_000
EVAL_PARENTS = 256
RESAMPLES = 50_000
BOOT_SEED = 20261214
# The build fields every artifact of one pilot must share (oal.rl.pilot.BUILD_KEYS).
BUILD_KEYS = (
    "git_commit",
    "oal_engine_sha256",
    "schema_digest",
    "oal_bin_sha256",
    "families_sha256",
)
CAPTION = (
    "Native-engine RL pilot. Three trainer seeds per method, one million submitted decisions "
    "per run, no native-engine hyperparameter search. Intervals describe evaluation-scenario "
    "variability conditional on these trained models. Results do not establish an algorithm "
    "ranking."
)
NO_ORDERING = (
    "No ordering of the methods is reported: protocol OAL-CPU-01 section 5 registers no "
    "ordering hypothesis, and even a complete nine-run pilot supports a pilot report only."
)


class AnalysisRefused(RuntimeError):
    """The inputs cannot support the requested output."""


def order_methods(*_args, **_kwargs):
    """The pilot never ranks methods (protocol section 5, 'Results do not establish an
    algorithm ranking')."""
    raise AnalysisRefused(NO_ORDERING)


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------


def _jsonl(path: Path) -> list[dict]:
    """A last line cut short by a killed trainer (no newline after it) is skipped; a line
    that does not parse anywhere else is refused."""
    from oal.rl.pilot import read_jsonl

    try:
        return read_jsonl(path)
    except ValueError as e:
        raise AnalysisRefused(str(e)) from None


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def load(root: Path) -> dict[str, Any]:
    root = Path(root)
    plan = _json(root / "plan.json")
    if plan is None:
        raise AnalysisRefused(f"{root}: no plan.json (not a pilot directory)")
    runs = {}
    for algo in METHODS:
        for seed in plan["trainer_seeds"]:
            d = root / "runs" / f"{algo}-{seed}"
            runs[(algo, int(seed))] = {
                "dir": d,
                "config": _json(d / "config.json"),
                "summary": _json(d / "summary.json"),
                "progress": _json(d / "progress.json"),
                "metrics": _jsonl(d / "metrics.jsonl"),
                "init": _jsonl(d / "eval_init.jsonl"),
                "final": _jsonl(d / "eval_final.jsonl"),
            }
    restart = _json(root / "restart_check" / "restart_check.json") or _json(
        root / "restart_check.json"
    )
    return {
        "root": root,
        "plan": plan,
        "runs": runs,
        "rstar": _jsonl(root / "rstar.jsonl"),
        "restart": restart,
    }


def check_inputs(data: dict) -> list[str]:
    """Refuse mock rows, broken pairing and mixed provenance; return notes on the rest."""
    notes = []
    plan = data["plan"]
    rows = list(data["rstar"])
    for r in data["runs"].values():
        rows += r["metrics"] + r["init"] + r["final"]
    if any(x.get("backend") == "mock" for x in rows):
        raise AnalysisRefused("mock-environment rows are harness checks and never results")
    parents = [int(x["seed"]) for x in data["rstar"]]
    if not parents:
        raise AnalysisRefused("no R* evaluation rows (rstar.jsonl)")
    if len(set(parents)) != len(parents):
        raise AnalysisRefused("R* evaluation repeats a parent")
    for key, r in data["runs"].items():
        for tag in ("init", "final"):
            got = [int(x["seed"]) for x in r[tag]]
            if got and got != parents:
                raise AnalysisRefused(f"{key} {tag}: evaluation parents differ from R*'s")
            conds = [x.get("condition") for x in r[tag]]
            want = [x.get("condition") for x in data["rstar"]]
            if got and conds != want:
                raise AnalysisRefused(f"{key} {tag}: parent conditions differ from R*'s")
    problems = provenance_problems(data)
    if problems:
        msg = "mixed provenance: " + "; ".join(problems)
        if plan.get("tier") != "harness":
            raise AnalysisRefused(msg)
        notes.append(msg)
    return notes


def _build(record: dict | None) -> tuple | None:
    if not record:
        return None
    return tuple(record.get(k) for k in BUILD_KEYS)


def provenance_problems(data: dict) -> list[str]:
    """Every source must carry the plan's build (BUILD_KEYS) and R* (amendment 1: only rows
    bound to the frozen inputs are usable): the plan itself, every R* row, the restart check
    and every run's fingerprint. Returns what differs or is missing."""
    plan = data["plan"]
    want = _build(plan)
    out = []
    if want is None or None in want:
        missing = [k for k in BUILD_KEYS if plan.get(k) is None]
        out.append(f"plan.json carries no build fingerprint ({', '.join(missing)})")
    bad = [r.get("seed") for r in data["rstar"] if _build(r) != want]
    if bad:
        out.append(f"{len(bad)} R* rows from another or an unrecorded build")
    if any(r.get("rule") != plan.get("rstar") for r in data["rstar"]):
        out.append("R* rows evaluated another rule than the plan's R*")
    rc = data.get("restart")
    if rc is not None:
        if _build(rc.get("build")) != want:
            out.append("restart check from another or an unrecorded build")
        if rc.get("rstar") != plan.get("rstar"):
            out.append("restart check ran another R* than the plan's")
    for key, r in sorted(data["runs"].items()):
        if not r.get("config"):
            continue
        fp = r["config"].get("fingerprint") or {}
        if _build(fp) != want:
            out.append(f"run {key[0]}-{key[1]} from another or an unrecorded build")
        if fp.get("uncontrolled_rule") != plan.get("rstar"):
            out.append(f"run {key[0]}-{key[1]} ran another R* than the plan's")
    return out


def harness_reasons(data: dict) -> list[str]:
    """Why a directory is a harness check and not pilot evidence (D row: 'Substitute families,
    shortened training, restart mismatch or unfinished waves are harness checks'; unfinished
    waves leave a run incomplete, which `completeness` reports). Empty for pilot evidence."""
    plan = data["plan"]
    if plan.get("tier") == "harness":
        return ["integration parents, unregistered trainer seed"]
    out = []
    rc = data.get("restart")
    if rc is None:
        out.append("checkpoint restart check missing")
    elif rc.get("equivalent") is not True:
        out.append("checkpoint restart check failed")
    configs = [r["config"] for r in data["runs"].values() if r.get("config")]
    if plan.get("git_dirty") is not False or any(c.get("git_dirty") is not False for c in configs):
        out.append("not run from a clean work tree")
    modes, budgets = set(), set()
    for r in data["runs"].values():
        if r.get("config"):
            fp = r["config"].get("fingerprint") or {}
            modes.add(fp.get("mode"))
            budgets.add(fp.get("budget"))
        if r.get("summary"):
            modes.add(r["summary"].get("mode"))
            budgets.add(r["summary"].get("budget_transitions"))
    if modes - {"pilot"}:
        out.append("runs not in pilot mode")
    if int(plan.get("budget", 0) or 0) != BUDGET or budgets - {BUDGET}:
        out.append("shortened training")
    return out


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------


def _labels(evidence: str) -> dict[str, str]:
    return {"study_status": STUDY_STATUS, "evidence": evidence}


def evidence_of(data: dict) -> str:
    """'simulated (native-engine RL pilot)' only when `harness_reasons` finds nothing."""
    reasons = harness_reasons(data)
    if reasons:
        return f"harness check ({'; '.join(reasons)})"
    return "simulated (native-engine RL pilot)"


def run_rows(data: dict) -> list[dict]:
    out = []
    ev = evidence_of(data)
    for algo in METHODS:
        for seed in data["plan"]["trainer_seeds"]:
            r = data["runs"][(algo, int(seed))]
            s = r["summary"] or {}
            p = r["progress"] or {}
            t = s.get("timing_s") or p.get("timing") or {}
            tot = s.get("training_totals") or {}
            row = {
                **_labels(ev),
                "method": METHOD_NAMES[algo],
                "algo": algo,
                "trainer_seed": int(seed),
                "status": s.get("status") or ("incomplete" if p else "not run"),
                "decisions": s.get("transitions", p.get("transitions")),
                "budget": s.get("budget_transitions"),
                "overshoot": s.get("overshoot"),
                "episodes": s.get("episodes"),
                "waves": s.get("waves", p.get("wave")),
                "gradient_updates": s.get("gradient_updates"),
                "elapsed_s": s.get("elapsed_s", p.get("wall_s")),
                "train_wall_s": s.get("train_wall_s"),
                "eval_wall_s": s.get("eval_wall_s"),
                "cpu_s": s.get("cpu_s", p.get("cpu_s")),
                "peak_rss_mib": s.get("peak_rss_mib", p.get("peak_rss_mib")),
                "decisions_per_s": s.get("decisions_per_s"),
                "environment_s": t.get("environment"),
                "env_generate_wait_s": t.get("env_generate_wait"),
                "env_construct_s": t.get("env_construct"),
                "env_engine_s": t.get("env_engine"),
                "inference_s": t.get("inference"),
                "optimization_s": t.get("optimization"),
                "serialization_s": t.get("serialization"),
                "restarts": s.get("restarts", p.get("restarts")),
                "train_applied_mismatch": tot.get("applied_mismatch"),
                "train_applied_none": tot.get("applied_none"),
                "train_policy_abstain": tot.get("proposed_abstain"),
                "train_engine_fallbacks": tot.get("engine_fallbacks"),
                "train_stale_choices": tot.get("stale_choices"),
                "train_hard_violations": tot.get("hard_violations"),
                # Invalid proposals cannot reach the engine: BatchEnv refuses a batch with one
                # before any episode changes, which stops the run.
                "train_invalid_proposals": 0 if s else None,
            }
            out.append(row)
    return out


def _sum(rows: list[dict], key: str) -> int:
    return int(sum(int(r.get(key, 0) or 0) for r in rows))


def eval_rows(data: dict, resamples: int = RESAMPLES) -> list[dict]:
    from oal.stats.paired import paired_difference
    from oal.stats.tails import worst_tail

    ev = evidence_of(data)
    rstar = np.array([r["split_share"] for r in data["rstar"]], float)
    out = []
    rt = worst_tail(rstar, 0.05)
    out.append(
        {
            **_labels(ev),
            "policy": "R* " + str(data["plan"].get("rstar")),
            "algo": "rstar",
            "trainer_seed": None,
            "checkpoint": "rule",
            "n_parents": len(rstar),
            "mean_split_share": float(rstar.mean()),
            "worst5_mean": rt.bottom_mean,
            "p05": rt.percentile,
            "fallbacks": _sum(data["rstar"], "fallbacks"),
            "stale_choices": _sum(data["rstar"], "stale_choices"),
            "hard_violations": _sum(data["rstar"], "hard_violations"),
        }
    )

    def interval(a, b, name, base):
        d = paired_difference(
            a,
            b,
            scale=100.0,
            n_resamples=resamples,
            seed=BOOT_SEED,
            confidence=0.95,
            policy=name,
            baseline=base,
        )
        return {"pp": d.estimate, "lo95": d.lower, "hi95": d.upper}

    for algo in METHODS:
        for seed in data["plan"]["trainer_seeds"]:
            r = data["runs"][(algo, int(seed))]
            if len(r["final"]) != len(rstar) or len(r["init"]) != len(rstar):
                out.append(
                    {
                        **_labels(ev),
                        "policy": f"{algo}-{seed}",
                        "algo": algo,
                        "trainer_seed": int(seed),
                        "checkpoint": "not evaluated",
                        "n_parents": 0,
                        "note": "run incomplete or not run: never evaluated on the parents",
                    }
                )
                continue
            init = np.array([x["split_share"] for x in r["init"]], float)
            fin = np.array([x["split_share"] for x in r["final"]], float)
            for tag, vals, rows in (("init", init, r["init"]), ("final", fin, r["final"])):
                t = worst_tail(vals, 0.05)
                row = {
                    **_labels(ev),
                    "policy": f"{algo}-{seed}-{tag}",
                    "algo": algo,
                    "trainer_seed": int(seed),
                    "checkpoint": tag,
                    "n_parents": len(vals),
                    "mean_split_share": float(vals.mean()),
                    "worst5_mean": t.bottom_mean,
                    "p05": t.percentile,
                    "decisions": _sum(rows, "transitions"),
                    "applied_mismatch": _sum(rows, "applied_mismatch"),
                    "policy_abstain": _sum(rows, "proposed_abstain"),
                    "invalid_proposals": 0,
                    "fallbacks": _sum(rows, "fallbacks"),
                    "stale_choices": _sum(rows, "stale_choices"),
                    "hard_violations": _sum(rows, "hard_violations"),
                }
                d = interval(vals, rstar, row["policy"], "R*")
                row.update(
                    minus_rstar_pp=d["pp"], minus_rstar_lo95=d["lo95"], minus_rstar_hi95=d["hi95"]
                )
                if tag == "final":
                    d = interval(fin, init, row["policy"], "init")
                    row.update(
                        minus_init_pp=d["pp"], minus_init_lo95=d["lo95"], minus_init_hi95=d["hi95"]
                    )
                out.append(row)
    return out


def seed_rows(data: dict, resamples: int = RESAMPLES) -> list[dict]:
    """Per method: across-training-seed SD and range of the final share and of final - R*,
    and the seed-averaged paired difference from R* (seeds averaged within parent first,
    protocol section 1.4 step 1). Descriptive."""
    from oal.stats.paired import paired_difference

    ev = evidence_of(data)
    rstar = np.array([r["split_share"] for r in data["rstar"]], float)
    out = []
    for algo in METHODS:
        finals = []
        for seed in data["plan"]["trainer_seeds"]:
            r = data["runs"][(algo, int(seed))]
            if len(r["final"]) == len(rstar):
                finals.append(np.array([x["split_share"] for x in r["final"]], float))
        row = {
            **_labels(ev),
            "method": METHOD_NAMES[algo],
            "algo": algo,
            "seeds_evaluated": len(finals),
            "seeds_planned": len(data["plan"]["trainer_seeds"]),
        }
        if finals:
            means = np.array([f.mean() for f in finals])
            diffs = 100 * (means - rstar.mean())
            row.update(
                final_mean_by_seed=[float(x) for x in means],
                final_sd_across_seeds=float(means.std(ddof=1)) if len(means) > 1 else None,
                final_range=[float(means.min()), float(means.max())],
                minus_rstar_pp_by_seed=[float(x) for x in diffs],
                minus_rstar_sd_across_seeds=float(diffs.std(ddof=1)) if len(diffs) > 1 else None,
            )
            avg = np.mean(finals, axis=0)
            d = paired_difference(
                avg, rstar, scale=100.0, n_resamples=resamples, seed=BOOT_SEED, confidence=0.95
            )
            row.update(
                seed_averaged_minus_rstar_pp=d.estimate,
                seed_averaged_lo95=d.lower,
                seed_averaged_hi95=d.upper,
            )
        out.append(row)
    return out


# The pilot's registered design: the full tier of the pilot's tiers (oal.rl.pilot.TIERS) trains
# every trainer seed of the seed registry (experiments/program/seeds.toml), read from both,
# never a copy of either.
FULL_TIER = "full"


def registered_full_tier() -> tuple[int, ...] | None:
    """The trainer seeds of the full tier: every trainer seed of the registry's RL stream, which
    the pilot's full tier must name. None when the two disagree: no plan is then the full
    design."""
    from oal.rl import pilot

    registered = tuple(int(s) for s in pilot.registered_trainer_seeds())
    tier = tuple(int(s) for s in pilot.TIERS.get(FULL_TIER, ()))
    return registered if registered and tier == registered else None


def completeness(data: dict) -> dict[str, Any]:
    """`full_pilot` (the registered caption) needs the full design, all nine runs complete and
    no harness reason; `harness_check` lists the harness reasons."""
    plan = data["plan"]
    reasons = harness_reasons(data)
    runs = data["runs"]
    n_rstar = len(data["rstar"])
    done = []
    budget = int(plan.get("budget", BUDGET))
    for r in runs.values():
        s = r["summary"] or {}
        ok = (
            s.get("status") == "complete"
            and int(s.get("transitions", 0)) >= budget
            and len(r["init"]) == n_rstar == len(r["final"])
        )
        done.append(ok)
    full = registered_full_tier()
    full_design = (
        full is not None
        and plan.get("tier") == FULL_TIER
        and tuple(int(s) for s in plan.get("trainer_seeds", [])) == full
        and n_rstar == EVAL_PARENTS
        and budget == BUDGET
    )
    planned = len(METHODS) * len(full or ())
    return {
        "runs_planned": len(runs),
        "runs_complete": int(sum(done)),
        "full_pilot": bool(full_design and all(done) and len(runs) == planned and not reasons),
        "harness_check": reasons,
        "tier": plan.get("tier"),
        "eval_parents": n_rstar,
    }


def figure_caption(state: dict) -> str:
    """The registered caption verbatim when accurate (D boundary: 'Use the section 5 caption
    only when accurate'), else an accurate one."""
    if state["full_pilot"]:
        return CAPTION
    if state.get("harness_check"):
        kind = f"harness check ({'; '.join(state['harness_check'])}), not pilot evidence"
    else:
        kind = "incomplete pilot"
    return (
        f"Native-engine RL {kind}. {state['runs_complete']} of {state['runs_planned']} planned "
        f"runs complete (tier {state['tier']}); the registered design is three trainer seeds "
        "per method and one million submitted decisions per run. No native-engine "
        "hyperparameter search. Intervals describe evaluation-scenario variability "
        "conditional on these trained models. Results do not establish an algorithm ranking."
    )


# ---------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# Seed colours: the report's categorical slots 1-3 (CSS classes s1-s3 override these fallbacks in
# light and dark mode); dashes are the secondary encoding, so a seed never relies on colour alone.
SEED_COLOURS = ("#257de0", "#f47230", "#00b894")
SEED_DASHES = ("", "7 4", "2 3")
CURVE_WINDOW = 25
CURVE_POINTS = 400


def _rolling(ys: np.ndarray, window: int) -> np.ndarray:
    c = np.cumsum(np.insert(ys, 0, 0.0))
    idx = np.arange(1, len(ys) + 1)
    k = np.minimum(idx, window)
    return (c[idx] - c[idx - k]) / k


def curve_caption(window: int = CURVE_WINDOW) -> str:
    """What the training-curve panels show, true of the figure whatever the pilot's state."""
    return (
        f"Training split share (0 to 1; rolling mean over {window} waves of 16 training "
        "episodes) against submitted decisions, one panel per method and one line per trainer "
        "seed. These are training-time curves on training scenarios, not the held-out greedy "
        "evaluation: they carry no interval and support no ranking."
    )


def training_curve_panels(
    data: dict, window: int = CURVE_WINDOW, points: int = CURVE_POINTS
) -> list[str]:
    """One self-contained SVG panel per method in protocol order: training split share against
    submitted decisions, one line per trainer seed, round ticks (0, 250k, ... 1M). Each panel is
    readable on its own, so narrow pages can stack them."""
    w, h = 340, 250
    left, right, top, bottom = 46, 12, 30, 44
    pw, ph = w - left - right, h - top - bottom
    xmax = max(
        [BUDGET] + [int(m["transitions"]) for r in data["runs"].values() for m in r["metrics"]]
    )
    step = 250_000
    xticks = list(range(0, xmax + 1, step))

    def sx(v: float) -> float:
        return left + pw * v / xmax

    def sy(v: float) -> float:
        return top + ph * (1 - min(1.0, max(0.0, v)))

    def xlab(v: int) -> str:
        return "0" if v == 0 else (f"{v / 1e6:g}M" if v % 1_000_000 == 0 else f"{v // 1000}k")

    out = []
    for algo in METHODS:
        name = METHOD_NAMES[algo]
        parts = [
            (
                f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" '
                f'aria-label="{_esc(name)}: training split share by submitted decisions" '
                'xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="13">'
                f"<title>{_esc(name)}: training split share by submitted decisions</title>"
            ),
            (
                f'<text class="cat" x="{left}" y="18" fill="#191919" font-weight="600">'
                f"{_esc(name)}</text>"
            ),
            '<g class="grid">',
        ]
        for v in (0.0, 0.25, 0.5, 0.75, 1.0):
            parts.append(
                f'<line x1="{left}" x2="{left + pw}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" '
                'stroke="#e7e7e7"/>'
            )
        parts.append('</g><g class="axis">')
        parts.append(
            f'<line x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}" stroke="#c2c2c2"/>'
            f'<line x1="{left}" x2="{left}" y1="{top}" y2="{top + ph}" stroke="#c2c2c2"/></g>'
        )
        for v in (0.0, 0.25, 0.5, 0.75, 1.0):
            parts.append(
                f'<text x="{left - 6}" y="{sy(v) + 4:.1f}" text-anchor="end" fill="#666">'
                f"{v:g}</text>"
            )
        for v in xticks:
            parts.append(
                f'<text x="{sx(v):.1f}" y="{top + ph + 17}" text-anchor="middle" fill="#666">'
                f"{xlab(v)}</text>"
            )
        parts.append(
            f'<text x="{left + pw / 2:.1f}" y="{h - 6}" text-anchor="middle" fill="#666">'
            "submitted decisions</text>"
        )
        for j, seed in enumerate(data["plan"]["trainer_seeds"]):
            ms = data["runs"][(algo, int(seed))]["metrics"]
            if not ms:
                continue
            xs = np.array([m["transitions"] for m in ms], float)
            ys = _rolling(np.array([m["train_share"] for m in ms], float), window)
            keep = np.unique(np.linspace(0, len(xs) - 1, min(points, len(xs))).round().astype(int))
            pts = " ".join(f"{sx(xs[i]):.1f},{sy(ys[i]):.1f}" for i in keep)
            dash = SEED_DASHES[j % len(SEED_DASHES)]
            parts.append(
                f'<polyline class="line s{j % 3 + 1}" points="{pts}" fill="none" '
                f'stroke="{SEED_COLOURS[j % 3]}" stroke-width="2"'
                + (f' stroke-dasharray="{dash}"' if dash else "")
                + f"><title>{_esc(name)}, trainer seed {seed}: final rolling mean "
                f"{ys[-1]:.3f}</title></polyline>"
            )
        parts.append("</svg>")
        out.append("".join(parts))
    return out


def seed_legend_swatch(j: int) -> str:
    """A short line in seed ``j``'s colour and dash, for HTML legends."""
    dash = SEED_DASHES[j % len(SEED_DASHES)]
    return (
        '<svg class="swatch" viewBox="0 0 28 10" width="28" height="10" aria-hidden="true">'
        f'<line class="line s{j % 3 + 1}" x1="1" x2="27" y1="5" y2="5" '
        f'stroke="{SEED_COLOURS[j % 3]}" stroke-width="2"'
        + (f' stroke-dasharray="{dash}"' if dash else "")
        + "/></svg>"
    )


def training_curves_svg(data: dict, caption: str, window: int = CURVE_WINDOW) -> str:
    """The panels of :func:`training_curve_panels` side by side in one standalone SVG, with a
    legend of trainer seeds and ``caption`` as its title."""
    panels = training_curve_panels(data, window)
    pw, ph = 340, 250
    width, height = pw * len(panels), ph + 40
    seeds = data["plan"]["trainer_seeds"]
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="13">'
        ),
        f"<title>{_esc(caption)}</title><desc>{_esc(curve_caption(window))}</desc>",
    ]
    for j, seed in enumerate(seeds):
        x = 46 + 150 * j
        dash = SEED_DASHES[j % len(SEED_DASHES)]
        parts.append(
            f'<line x1="{x}" x2="{x + 28}" y1="14" y2="14" stroke="{SEED_COLOURS[j % 3]}" '
            'stroke-width="2"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"
            f'<text x="{x + 34}" y="18" fill="#191919">trainer seed {seed}</text>'
        )
    for k, panel in enumerate(panels):
        inner = panel.replace(
            '<svg class="chart" ', f'<svg x="{k * pw}" y="40" width="{pw}" height="{ph}" ', 1
        )
        parts.append(inner)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})


def _fmt(v, nd=3) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isnan(v):
            return "-"
        return f"{v:.{nd}f}"
    return str(v)


def render_text(report: dict) -> str:
    st = report["state"]
    lines = [
        f"Experiment D - study_status: {STUDY_STATUS} - evidence: {report['evidence']}",
        (
            f"tier {st['tier']}: {st['runs_complete']} of {st['runs_planned']} runs complete; "
            f"evaluation parents {st['eval_parents']}"
        ),
        NO_ORDERING,
        "",
        "Runs (methods in protocol order; measured on this machine):",
    ]
    cols = (
        "algo",
        "trainer_seed",
        "status",
        "decisions",
        "overshoot",
        "episodes",
        "waves",
        "gradient_updates",
        "elapsed_s",
        "cpu_s",
        "peak_rss_mib",
        "decisions_per_s",
        "environment_s",
        "inference_s",
        "optimization_s",
        "serialization_s",
        "train_applied_mismatch",
        "train_stale_choices",
        "train_hard_violations",
    )
    lines.append(" | ".join(cols))
    for r in report["runs"]:
        lines.append(" | ".join(_fmt(r.get(c), 1) for c in cols))
    lines += [
        "",
        (
            "Greedy evaluation (simulated; differences in percentage points with "
            "descriptive paired-parent 95% intervals):"
        ),
    ]
    cols = (
        "policy",
        "n_parents",
        "mean_split_share",
        "worst5_mean",
        "p05",
        "minus_init_pp",
        "minus_init_lo95",
        "minus_init_hi95",
        "minus_rstar_pp",
        "minus_rstar_lo95",
        "minus_rstar_hi95",
        "applied_mismatch",
        "fallbacks",
        "stale_choices",
        "hard_violations",
    )
    lines.append(" | ".join(cols))
    for r in report["evaluation"]:
        lines.append(" | ".join(_fmt(r.get(c), 3) for c in cols))
    lines += ["", "Across training seeds (descriptive):"]
    for r in report["seeds"]:
        lines.append(
            f"{r['algo']}: seeds evaluated {r['seeds_evaluated']}/{r['seeds_planned']}, final "
            f"means {[round(x, 3) for x in r.get('final_mean_by_seed', [])]}, SD "
            f"{_fmt(r.get('final_sd_across_seeds'))}, range "
            f"{[round(x, 3) for x in r.get('final_range', [])]}, seed-averaged minus R* "
            f"{_fmt(r.get('seed_averaged_minus_rstar_pp'), 2)} pp "
            f"[{_fmt(r.get('seed_averaged_lo95'), 2)}, {_fmt(r.get('seed_averaged_hi95'), 2)}]"
        )
    rc = report.get("restart_check")
    lines += [
        "",
        "Checkpoint restart equivalence: "
        + (
            "not checked"
            if not rc
            else ("equivalent" if rc.get("equivalent") else "MISMATCH: the pilot is blocked")
        ),
    ]
    lines += ["", "Figure caption: " + report["caption"]]
    return "\n".join(lines) + "\n"


def analyze(root: Path, out: Path | None = None, resamples: int = RESAMPLES) -> dict:
    data = load(root)
    notes = check_inputs(data)
    out = Path(out) if out is not None else Path(root) / "report"
    out.mkdir(parents=True, exist_ok=True)
    state = completeness(data)
    caption = figure_caption(state)
    report = {
        **_labels(evidence_of(data)),
        "protocol": "OAL-CPU-01",
        "experiment": "D",
        "state": state,
        "caption": caption,
        "no_ordering": NO_ORDERING,
        "notes": notes,
        "runs": run_rows(data),
        "evaluation": eval_rows(data, resamples),
        "seeds": seed_rows(data, resamples),
        "restart_check": data["restart"],
        "bootstrap": {
            "resamples": resamples,
            "generator": "PCG64",
            "seed": BOOT_SEED,
            "confidence": 0.95,
            "kind": "descriptive, whole parents",
        },
    }
    _write_csv(out / "runs.csv", report["runs"])
    _write_csv(out / "evaluation.csv", report["evaluation"])
    _write_csv(out / "seeds.csv", report["seeds"])
    (out / "training_curves.svg").write_text(training_curves_svg(data, caption))
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    text = render_text(report)
    (out / "report.txt").write_text(text)
    report["text"] = text
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m oal.program.d_rl",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    args = ap.parse_args(argv)
    try:
        rep = analyze(Path(args.root), args.out, args.resamples)
    except AnalysisRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(rep["text"], end="")
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import d_rl as _module  # noqa: PLW0406

    raise SystemExit(_module.main())
