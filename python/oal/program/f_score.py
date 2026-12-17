"""Experiment F scoring, fixed before any model is trained (OAL-CPU-01 section 7 as amended by
the Experiment F rulings of 14 December 2026, "Add to §7 before the CPU gate").

Everything here is a function of the frozen corpus (`rows.jsonl` of a run directory) and, for a
model, of an answers file. No model is needed to compute the baseline table.

    python -m oal.program.f_score baselines RUN_DIR --unseal [--lock LOCK] [--out FILE]
    python -m oal.program.f_score score RUN_DIR ANSWERS --model NAME --unseal [--lock LOCK]
        [--seeds S1,S2,S3] [--out FILE]

`score` always writes its full result to RUN_DIR/scores/NAME.json, bound to the freeze record,
the model lock, the configuration, the sealed commitment, the answers file and its own entry of
the unsealing log (``binding``); --out writes a copy, as before.

Definitions (binding text in the ruling):

- M is the valid menu, O the outcome-optimal set (step-4 survivors), r the stratum rule's own
  choice. A row is *decisive* when O is a proper subset of M and *rule-out* when r is not in O.
  Reported for the development, test and hardware-holdout splits separately, each on all rows,
  decisive rows and rule-out rows, with row and parent counts.
- Strict accuracy: the answer is the selected ID. Set accuracy: the answer is in O. Indicators
  are averaged equally over rows (and over training seeds within a decision first).
- Share and focal-receipt regret: the best step-1 survivor's four-fork mean for that metric
  minus the chosen action's mean (receipt uses its own maximum irrespective of share). An unsafe
  choice (a candidate with a hard violation) keeps its observed means and is flagged. A missing
  or invalid choice is a miss for accuracy and makes regret unavailable.
- Four baselines: the unweighted training-majority target action type (lexical tie-break),
  always `run_local`, r, and the exact uniform expectation over M. A constant type takes the
  lowest matching ID, else the lowest valid ID.
- Interval: whole test parents resampled with replacement within strata (all paired rows kept),
  50,000 draws, PCG64 seed 20261214; each draw recomputes the decisive-row means and subtracts
  the highest of the four baseline means; the 2.5th and 97.5th percentiles are the 95% interval.
- A model is called better than the rule *on decisive offline test choices* only if that
  advantage's lower bound is strictly above zero, its all-test mean share regret is no greater
  than the rule's, it has zero hard violations and no primary prediction is missing or invalid.
  A primary prediction is one (test row, training seed) answer: an answers file is keyed by
  example ID and seed, the expected seeds are given (`--seeds`), and an absent answer is a
  missing prediction.

The audit seals the baseline table with every other protected value (`sealed/sealed.json`,
committed in freeze.json with a private nonce: `oal.program.f_seal`) and releases only pass or
fail. Both subcommands show sealed values, so both refuse, on every profile, unless `--unseal`
is given, the freeze record is schema oal.f.freeze/3, the model lock (`f_seal lock`) records
every planned contender as locked or irrevocably withdrawn and is the lock of every earlier
unsealing, and the sealed commitment verifies; the unsealing is logged before anything is
computed. `score` scores only a locked contender, with the seed set its lock declares
(`--seeds`, when given, must equal it); an answer for an unknown example, under an undeclared
seed or twice for one (example, seed) is refused, and every absent or invalid (example, seed)
answer is a miss that blocks primary superiority. The output carries the commitment and the
sealed baseline values it was checked against. Nothing here refills or tunes from a gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCORE_SCHEMA = "oal.f.score/1"
# Every scoring's full result, bound to the freeze, the model lock and its unsealing-log entry
# (RUN_DIR/scores/<model>.json): the record the report reads.
SCORES_DIR = "scores"
BASELINES = ("majority", "run_local", "rule", "uniform")
SUBSETS = ("all", "decisive", "rule_out")
REPORT_SPLITS = ("dev", "test", "holdout-hardware")


def action_type(entry: dict) -> str:
    a = entry["action"]
    return a if isinstance(a, str) else next(iter(a))


def _mean(xs) -> float:
    return math.fsum(float(x) for x in xs) / len(xs)


class Row:
    """The facts of one corpus row the scores need."""

    def __init__(self, row: dict):
        fork = row["fork"]
        lab = fork["label"]
        self.example_id = f"{row['parent']}:{row['episode']}:{row['decision']}:{row['teacher']}"
        self.parent = row["parent"]
        self.stratum = row["stratum"]
        self.family = row["family"]
        self.split = fork["audit"]["split"]
        self.menu = [int(c["id"]) for c in row["local"]["candidates"]]
        self.types = {int(c["id"]): action_type(c) for c in row["local"]["candidates"]}
        self.target = int(row["target"])
        self.optimal = set(lab["optimal"])
        self.rule = int(fork["rule_action"])
        self.decided_by = lab["decided_by"]
        self.bytes_excess = int(lab["bytes_excess"])
        self.unsafe = {int(c["id"]) for c in fork["candidates"] if any(c["violation"])}
        self.share = {int(c["id"]): _mean(c["share"]) for c in fork["candidates"]}
        self.receipt = {int(c["id"]): _mean(c["receipt"]) for c in fork["candidates"]}
        safe = [c for c in self.menu if c not in self.unsafe]
        self.best_share = max(self.share[c] for c in safe)
        self.best_receipt = max(self.receipt[c] for c in safe)
        self.decisive = len(self.optimal) < len(self.menu)
        self.rule_out = self.rule not in self.optimal
        self.fully_tied = self.optimal == set(self.menu)
        self.stochastic = bool(fork["audit"]["salt_changed_episode"])
        self.candidates = fork["candidates"]
        self.tolerance = fork.get("tie_tolerance", 1e-9)

    def subset(self, name: str) -> bool:
        return (
            name == "all"
            or (name == "decisive" and self.decisive)
            or (name == "rule_out" and self.rule_out)
        )

    def lowest_of_type(self, t: str) -> int:
        return next((c for c in self.menu if self.types[c] == t), self.menu[0])


def load_rows(run_dir: Path) -> list[Row]:
    with open(Path(run_dir) / "rows.jsonl", encoding="utf-8") as f:
        return [Row(json.loads(line)) for line in f if line.strip()]


def training_majority(rows: list[Row]) -> str:
    """The most frequent target action type among training rows, unweighted; ties broken
    lexically."""
    c = Counter(r.types[r.target] for r in rows if r.split == "train" and r.target in r.types)
    if not c:
        raise ValueError("no training rows: the majority baseline is undefined")
    return min(c, key=lambda t: (-c[t], t))


# ----------------------------------------------------------------------------
# Per-row outcomes of one choice (or the uniform expectation)
# ----------------------------------------------------------------------------


def _choice_outcome(r: Row, a: Any) -> dict:
    """Indicators and regrets of answer `a` on row `r`. None or an ID outside M is a miss with
    unavailable regret."""
    if a is None or type(a) is not int or a not in r.menu:
        return {
            "strict": 0.0,
            "set": 0.0,
            "rule_agree": 0.0,
            "share_regret": None,
            "receipt_regret": None,
            "unsafe": 0.0,
            "missing": 1.0 if a is None else 0.0,
            "invalid": 0.0 if a is None else 1.0,
        }
    return {
        "strict": float(a == r.target),
        "set": float(a in r.optimal),
        "rule_agree": float(a == r.rule),
        "share_regret": r.best_share - r.share[a],
        "receipt_regret": r.best_receipt - r.receipt[a],
        "unsafe": float(a in r.unsafe),
        "missing": 0.0,
        "invalid": 0.0,
    }


def _uniform_outcome(r: Row) -> dict:
    n = len(r.menu)
    return {
        "strict": 1.0 / n,
        "set": len(r.optimal) / n,
        "rule_agree": 1.0 / n,
        "share_regret": r.best_share - _mean([r.share[c] for c in r.menu]),
        "receipt_regret": r.best_receipt - _mean([r.receipt[c] for c in r.menu]),
        "unsafe": len(r.unsafe) / n,
        "missing": 0.0,
        "invalid": 0.0,
    }


def _avg_outcomes(outs: list[dict]) -> dict:
    """Average several seeds' outcomes of one decision; a regret is unavailable if any seed's
    is."""
    res = {}
    for k in outs[0]:
        vals = [o[k] for o in outs]
        res[k] = None if any(v is None for v in vals) else _mean(vals)
    return res


def baseline_outcomes(rows: list[Row], majority: str) -> dict[str, list[dict]]:
    return {
        "majority": [_choice_outcome(r, r.lowest_of_type(majority)) for r in rows],
        "run_local": [_choice_outcome(r, r.lowest_of_type("run_local")) for r in rows],
        "rule": [_choice_outcome(r, r.rule) for r in rows],
        "uniform": [_uniform_outcome(r) for r in rows],
    }


def summarize(rows: list[Row], outs: list[dict]) -> dict:
    """Means of every metric over the given rows (regret over rows where it is available)."""
    n = len(rows)
    if n == 0:
        return {"rows": 0, "parents": 0}
    out = {"rows": n, "parents": len({r.parent for r in rows})}
    for k in ("strict", "set", "rule_agree"):
        out[k] = _mean([o[k] for o in outs])
    for k in ("share_regret", "receipt_regret"):
        vals = [o[k] for o in outs if o[k] is not None]
        out[k] = _mean(vals) if vals else None
        out[f"{k}_unavailable"] = sum(o[k] is None for o in outs)
    out["unsafe"] = math.fsum(o["unsafe"] for o in outs)
    out["missing"] = math.fsum(o["missing"] for o in outs)
    out["invalid"] = math.fsum(o["invalid"] for o in outs)
    return out


def table(rows: list[Row], predictors: dict[str, list[dict]]) -> dict:
    """{split: {subset: {predictor: summary}}} over the reporting splits."""
    res: dict[str, dict] = {}
    for split in REPORT_SPLITS:
        idx = [i for i, r in enumerate(rows) if r.split == split]
        res[split] = {}
        for sub in SUBSETS:
            sel = [i for i in idx if rows[i].subset(sub)]
            res[split][sub] = {
                name: summarize([rows[i] for i in sel], [outs[i] for i in sel])
                for name, outs in predictors.items()
            }
    return res


# ----------------------------------------------------------------------------
# Teacher tie report and the rental gates
# ----------------------------------------------------------------------------


def _optimal_on(c_list: list[dict], sl: slice, tol: float) -> set[int]:
    from oal.ranker.demonstrations import fork_v1_label

    cut = [
        {k: (v[sl] if isinstance(v, list) else v) for k, v in c.items() if k != "mean"}
        for c in c_list
    ]
    lab = fork_v1_label(cut, tol)
    return set() if lab is None else set(lab["optimal"])


def tie_report(rows: list[Row]) -> dict:
    """Fully tied (O = M), index-decided and rule-out rates, the nominal-byte cost of rule
    preference, and among four-salt decisive rows of stochastic parents how often O differs
    between salts 1-2 and 3-4, by family."""
    by_split: dict[str, dict] = {}
    for split in ("all", *sorted({r.split for r in rows})):
        rs = [r for r in rows if split == "all" or r.split == split]
        if not rs:
            continue
        by_split[split] = {
            "rows": len(rs),
            "parents": len({r.parent for r in rs}),
            "fully_tied": _mean([r.fully_tied for r in rs]),
            "index_decided": _mean([r.decided_by == "index" for r in rs]),
            "rule_out": _mean([r.rule_out for r in rs]),
            "decisive": _mean([r.decisive for r in rs]),
            "decisive_rows": sum(r.decisive for r in rs),
            "rule_out_rows": sum(r.rule_out for r in rs),
            "decided_by": dict(Counter(r.decided_by for r in rs)),
            "rule_adds_bytes": _mean([r.decided_by == "rule" and r.bytes_excess > 0 for r in rs]),
            "mean_bytes_excess": _mean([r.bytes_excess for r in rs]),
            "target_action_type": dict(Counter(r.types[r.target] for r in rs)),
        }
    stochastic_parents = {r.parent for r in rows if r.stochastic}
    flips: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        if r.parent in stochastic_parents and r.decisive:
            a = _optimal_on(r.candidates, slice(0, 2), r.tolerance)
            b = _optimal_on(r.candidates, slice(2, 4), r.tolerance)
            flips[r.family].append(a != b)
    return {
        "by_split": by_split,
        "salt_block_flip": {
            "definition": "decisive (four-salt) rows of parents where a salt changed some "
            "continuation; O recomputed on salts 1-2 and on 3-4; a two-salt diagnostic, not the "
            "four-salt block comparison of the design study",
            "by_family": {
                f: {"rows": len(v), "differ": _mean(v)} for f, v in sorted(flips.items())
            },
        },
    }


def rental_gates(rows: list[Row], cfg: dict, tier: str) -> dict:
    """The four corpus gates of the ruling plus the tier, each pass/fail with its value."""
    g = cfg["rental_gates"]
    n = len(rows)
    index_share = _mean([r.decided_by == "index" for r in rows]) if n else None
    types = Counter(r.types[r.target] for r in rows)
    largest = max(types.values()) / n if n else None
    test = [r for r in rows if r.split == "test"]
    dec = sum(r.decisive for r in test)
    ro = sum(r.rule_out for r in test)
    checks = {
        "tier": {"value": tier, "required": g["tier"], "pass": tier == g["tier"]},
        "accepted_rows": {
            "value": n,
            "required": g["accepted_rows"],
            "pass": n == g["accepted_rows"],
        },
        "index_decided_share": {
            "value": index_share,
            "max": g["max_index_decided_share"],
            "pass": index_share is not None and index_share <= g["max_index_decided_share"],
        },
        "largest_action_type_share": {
            "value": largest,
            "max": g["max_largest_action_type_share"],
            "pass": largest is not None and largest <= g["max_largest_action_type_share"],
        },
        "test_rows": {
            "value": len(test),
            "required": g["test_rows"],
            "pass": len(test) == g["test_rows"],
        },
        "test_decisive": {
            "value": dec,
            "min": g["min_test_decisive"],
            "pass": dec >= g["min_test_decisive"],
        },
        "test_rule_out": {
            "value": ro,
            "min": g["min_test_rule_out"],
            "pass": ro >= g["min_test_rule_out"],
        },
    }
    return {"checks": checks, "pass": all(c["pass"] for c in checks.values())}


# ----------------------------------------------------------------------------
# Baselines and model scoring
# ----------------------------------------------------------------------------


def baseline_table(run_dir: Path) -> dict:
    rows = load_rows(run_dir)
    majority = training_majority(rows)
    return {
        "schema": SCORE_SCHEMA,
        "evidence": "simulated",
        "majority_type": majority,
        "table": table(rows, baseline_outcomes(rows, majority)),
        "ties": tie_report(rows),
    }


def read_answers(path: Path) -> dict[str, dict[Any, Any]]:
    """{example_id: {seed: answer}} from JSONL lines {"example_id", "answer", "seed"?} (a line
    without "seed" is seed 0). Keyed by seed, never by position: an absent (row, seed) answer
    stays absent and is scored as a missing prediction."""
    out: dict[str, dict[Any, Any]] = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            seed = d.get("seed", 0)
            if seed in out[d["example_id"]]:
                raise ValueError(f"{d['example_id']}: seed {seed} answered twice")
            out[d["example_id"]][seed] = d.get("answer")
    return dict(out)


def parse_seeds(text: str) -> tuple[Any, ...]:
    """`--seeds 1101,1102,1103`: integers where they parse, else the literal string, as the
    answers file's "seed" values are compared exactly."""
    seeds: list[Any] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            seeds.append(int(part))
        except ValueError:
            seeds.append(part)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds needs distinct seed values, got {text!r}")
    return tuple(seeds)


def cluster_bootstrap(
    rows: list[Row],
    values: dict[str, np.ndarray],
    model: str,
    baselines: tuple[str, ...],
    draws: int,
    seed: int,
) -> dict:
    """Paired whole-parent bootstrap within strata of (model decisive set accuracy) minus (the
    highest baseline decisive set accuracy), recomputed per draw. `values[name]` holds each
    row's set indicator; only decisive rows enter the means."""
    names = [model, *baselines]
    parents = sorted({r.parent for r in rows}, key=lambda p: (len(p), p))
    pidx = {p: i for i, p in enumerate(parents)}
    sums = np.zeros((len(parents), len(names)))
    counts = np.zeros(len(parents))
    stratum_of: dict[str, str] = {}
    for i, r in enumerate(rows):
        stratum_of[r.parent] = r.stratum
        if r.decisive:
            j = pidx[r.parent]
            counts[j] += 1
            sums[j] += [values[n][i] for n in names]
    rng = np.random.Generator(np.random.PCG64(seed))
    num = np.zeros((draws, len(names)))
    den = np.zeros(draws)
    for s in sorted(set(stratum_of.values())):
        members = np.array([pidx[p] for p in parents if stratum_of[p] == s])
        k = len(members)
        pick = rng.integers(0, k, size=(draws, k))
        w = np.zeros((draws, k))
        np.add.at(w, (np.arange(draws)[:, None], pick), 1.0)
        num += w @ sums[members]
        den += w @ counts[members]
    with np.errstate(invalid="ignore", divide="ignore"):
        means = num / den[:, None]
    diff = means[:, 0] - means[:, 1:].max(axis=1)
    empty = int(np.isnan(diff).sum())
    point_means = sums.sum(0) / counts.sum() if counts.sum() else np.full(len(names), np.nan)
    point = float(point_means[0] - point_means[1:].max()) if counts.sum() else None
    lo, hi = (
        (float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5)))
        if counts.sum()
        else (None, None)
    )
    return {
        "decisive_rows": int(counts.sum()),
        "parents": len(parents),
        "point": point,
        "lower": lo,
        "upper": hi,
        "empty_draws": empty,
        "draws": draws,
        "seed": seed,
        "rng": "PCG64",
        "best_baseline_point": names[1 + int(np.argmax(point_means[1:]))] if counts.sum() else None,
    }


def score_answers(
    run_dir: Path,
    answers: dict[str, dict[Any, Any]],
    model: str,
    cfg: dict,
    seeds: tuple[Any, ...] | None = None,
) -> dict:
    """The model's rows in the same table as the baselines, its seed summaries, the paired
    interval on decisive test rows and the prespecified verdict.

    `seeds` is the model's expected training seeds (the command line requires them). Every
    scored row is expected to have an answer from every seed: an absent (row, seed) answer is
    a missing primary prediction (scored as a miss, regret unavailable), so it blocks the
    verdict, as the ruling requires. Without `seeds`, every seed that appears anywhere in
    `answers` is expected on every row. An answer under any other seed is refused."""
    rows = load_rows(run_dir)
    majority = training_majority(rows)
    base = baseline_outcomes(rows, majority)
    if not all(isinstance(v, dict) for v in answers.values()):
        raise TypeError("answers must be {example_id: {seed: answer}}, as read_answers returns")
    known = {r.example_id for r in rows}
    unknown = sorted(set(answers) - known)
    if unknown:
        raise ValueError(f"answers for {len(unknown)} examples not in the corpus: {unknown[:3]}")
    present = {s for per_row in answers.values() for s in per_row}
    if seeds is None:
        seeds = tuple(sorted(present, key=lambda s: (str(type(s)), str(s)))) or (0,)
    unexpected = present - set(seeds)
    if unexpected:
        raise ValueError(
            f"answers under seeds {sorted(map(str, unexpected))} not in the expected seeds "
            f"{[str(s) for s in seeds]}"
        )
    outs = []
    # seed -> {row index: outcome}; read back by row index, never by position.
    per_seed: dict[Any, dict[int, dict]] = {s: {} for s in seeds}
    for i, r in enumerate(rows):
        given = answers.get(r.example_id) or {}
        seed_outs = []
        for s in seeds:
            o = _choice_outcome(r, given.get(s))
            per_seed[s][i] = o
            seed_outs.append(o)
        outs.append(_avg_outcomes(seed_outs))
    predictors = {model: outs, **base}
    tab = table(rows, predictors)
    test_idx = [i for i, r in enumerate(rows) if r.split == "test"]
    test_rows = [rows[i] for i in test_idx]
    values = {name: np.array([predictors[name][i]["set"] for i in test_idx]) for name in predictors}
    sc = cfg["scoring"]
    interval = cluster_bootstrap(
        test_rows, values, model, BASELINES, int(sc["draws"]), int(sc["seed"])
    )
    test_all = tab["test"]["all"]
    m, rule = test_all[model], test_all["rule"]
    # Primary predictions are (test row, seed) answers.
    primary_bad = sum(
        per_seed[s][i]["missing"] + per_seed[s][i]["invalid"] for s in seeds for i in test_idx
    )
    reasons = []
    if interval["decisive_rows"] == 0:
        reasons.append("no decisive test rows: no verdict")
    elif not (interval["lower"] is not None and interval["lower"] > 0):
        reasons.append("decisive set-accuracy advantage over the best baseline: lower bound <= 0")
    if primary_bad:
        reasons.append(
            f"{int(primary_bad)} test predictions (row, seed) missing or invalid "
            f"of {len(test_idx) * len(seeds)}"
        )
    if m.get("unsafe", 0) > 0:
        reasons.append("a test choice incurs a hard violation")
    if m.get("share_regret") is None or rule.get("share_regret") is None:
        reasons.append("all-test share regret unavailable")
    elif m["share_regret"] > rule["share_regret"]:
        reasons.append("all-test mean share regret is higher than the rule's")
    decisive_test = [i for i in test_idx if rows[i].decisive]
    seed_summaries = {
        str(s): summarize([rows[i] for i in decisive_test], [v[i] for i in decisive_test])
        for s, v in per_seed.items()
    }
    return {
        "schema": SCORE_SCHEMA,
        "evidence": "simulated",
        "model": model,
        "seeds": [str(s) for s in seeds],
        "majority_type": majority,
        "table": tab,
        "seed_summaries_decisive_test": seed_summaries,
        "decisive_test_advantage": interval,
        "better_than_rule_on_decisive_offline_test_choices": not reasons,
        "reasons": reasons,
        "scope": "offline choice quality only; neither the five-point service threshold of "
        "section 1.4 nor a freshness mechanism; a failed comparison cannot establish equivalence",
    }


# ----------------------------------------------------------------------------
# Rendering and the command line
# ----------------------------------------------------------------------------


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{100 * v:.1f}%" if pct else f"{v:.4f}"
    return str(v)


def markdown(doc: dict) -> str:
    """The table as markdown: one block per split and subset."""
    lines = []
    for split, subs in doc["table"].items():
        for sub, preds in subs.items():
            first = next(iter(preds.values()))
            if not first.get("rows"):
                lines.append(f"**{split} / {sub}**: no rows\n")
                continue
            lines.append(
                f"**{split} / {sub}** ({first['rows']} rows, {first['parents']} parents)\n"
            )
            lines.append(
                "| predictor | strict | set | share regret | receipt regret | rule agreement | unsafe |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for name, s in preds.items():
                lines.append(
                    f"| {name} | {_fmt(s['strict'], True)} | {_fmt(s['set'], True)} | "
                    f"{_fmt(s['share_regret'])} | {_fmt(s['receipt_regret'])} | "
                    f"{_fmt(s['rule_agree'], True)} | {_fmt(s['unsafe'])} |"
                )
            lines.append("")
    return "\n".join(lines)


def score_path(run_dir: Path, model: str) -> Path:
    """Where `score` writes the bound result of `model`."""
    if not model or "/" in model or model.startswith("."):
        raise ValueError(f"model name {model!r} cannot name a score file")
    return Path(run_dir) / SCORES_DIR / f"{model}.json"


def last_unsealing(run_dir: Path) -> tuple[dict, str]:
    """The unsealing log's last entry and the SHA-256 of its line (without the newline): the
    entry `f_seal.unseal` has just appended."""
    from oal.program import f_seal

    lines = (Path(run_dir) / f_seal.UNSEAL_LOG).read_bytes().splitlines()
    line = lines[-1]
    return json.loads(line), hashlib.sha256(line).hexdigest()


def write_bound_score(run_dir: Path, doc: dict, entry: dict, entry_sha256: str) -> Path:
    """Write the scoring's full result with its binding: the freeze record, the model lock, the
    configuration, the sealed commitment and the answers file as the unsealing-log entry records
    their hashes, the entry's time and the SHA-256 of its log line. Atomic (temporary file in the
    same directory, then rename); the file is readable by its owner only, like the log."""
    from oal.program import f_seal

    if entry.get("command") != "score" or entry.get("model") != doc.get("model"):
        raise ValueError("the last unsealing-log entry is not this scoring")
    binding = {
        k: entry.get(k)
        for k in ("freeze_sha256", "lock_sha256", "config_sha256", "commitment", "answers_sha256")
    }
    binding |= {"unsealed_utc": entry.get("unsealed_utc"), "unsealing_entry_sha256": entry_sha256}
    path = score_path(run_dir, str(doc["model"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc | {"binding": binding}, indent=2, sort_keys=True) + "\n")
    f_seal.restrict(tmp)
    tmp.replace(path)
    return path


def main(argv: list[str] | None = None) -> int:
    from oal.program import f_corpus as F
    from oal.program import f_seal

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baselines", help="the sealed four-baseline table of a frozen corpus")
    b.add_argument("dir", type=Path)
    b.add_argument("--out", type=Path, default=None)
    b.add_argument("--markdown", action="store_true")
    s = sub.add_parser(
        "score", help="score a locked contender's answers (its table includes every baseline)"
    )
    s.add_argument("dir", type=Path)
    s.add_argument("answers", type=Path)
    s.add_argument("--model", required=True)
    s.add_argument(
        "--seeds",
        default=None,
        type=parse_seeds,
        help="optional: must equal the seed set the model lock declares for --model",
    )
    s.add_argument("--out", type=Path, default=None)
    for p in (b, s):
        p.add_argument(
            "--config",
            type=Path,
            default=F.CONFIG,
            help="must be the configuration the corpus was frozen with (any other is refused)",
        )
        p.add_argument("--unseal", action="store_true", help="required: sealed values are shown")
        p.add_argument("--lock", type=Path, default=None, help="default RUN_DIR/model_lock.json")
    args = ap.parse_args(argv)
    if not args.unseal:
        print(
            f"`{args.cmd}` shows sealed values: it needs --unseal, the model lock and a logged "
            "unsealing",
            file=sys.stderr,
        )
        return 2
    try:
        cfg = F.load_config(args.config)
    except (ValueError, KeyError, OSError) as e:
        print(f"f_score: configuration refused: {e}", file=sys.stderr)
        return 2
    detail, answers = {}, None
    if args.cmd == "score":
        try:  # a malformed or duplicated answers file is refused before any unsealing
            detail = {"answers_sha256": _file_sha256(args.answers)}
            answers = read_answers(args.answers)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as e:
            print(f"f_score: {e}", file=sys.stderr)
            return 2
        # Whether an example is in the corpus is itself sealed (the held-out parent lists and
        # the outcome-dependent rejections): answers for unknown examples are refused only
        # after the logged unsealing (score_answers), never before it.
        # A --seeds that is not the lock's declared set is refused here (the lock is not sealed).
        lock_file = args.lock or args.dir / f_seal.LOCK_FILE
        try:
            pre = json.loads(lock_file.read_text())["contenders"][args.model]["seeds"]
        except (OSError, ValueError, KeyError, TypeError):
            pre = None
        if args.seeds is not None and pre is not None and tuple(args.seeds) != tuple(pre):
            print(
                f"f_score: --seeds {list(args.seeds)} is not the declared seed set {list(pre)}",
                file=sys.stderr,
            )
            return 2
    try:
        sealed, lock = f_seal.unseal(
            args.dir,
            cfg,
            command=args.cmd,
            lock_path=args.lock,
            model=args.model if args.cmd == "score" else None,
            detail=detail,
        )
    except f_seal.SealError as e:
        print(f"f_score: {e}", file=sys.stderr)
        return 2
    freeze_doc = json.loads((args.dir / "freeze.json").read_text())
    commit = freeze_doc["sealed"]["commitment"]
    base = baseline_table(args.dir)
    if json.loads(json.dumps(base)) != sealed.get("baselines"):
        print("f_score: the corpus no longer gives the sealed baseline table", file=sys.stderr)
        return 2
    if args.cmd == "baselines":
        doc = base | {"sealed_commitment": commit}
    else:
        declared = tuple(lock["contenders"][args.model]["seeds"])
        if args.seeds is not None and tuple(args.seeds) != declared:
            print(
                f"f_score: --seeds {list(args.seeds)} is not the declared seed set {list(declared)}",
                file=sys.stderr,
            )
            return 2
        try:
            doc = score_answers(args.dir, answers, args.model, cfg, declared)
        except (ValueError, TypeError) as e:
            print(f"f_score: {e}", file=sys.stderr)
            return 2
        doc |= {"sealed_commitment": commit, "declared_seeds": list(declared)}
        try:
            entry, entry_sha = last_unsealing(args.dir)
            write_bound_score(args.dir, doc, entry, entry_sha)
        except (OSError, ValueError, IndexError) as e:
            print(f"f_score: the bound score file was not written: {e}", file=sys.stderr)
            return 2
    text = markdown(doc) if getattr(args, "markdown", False) else json.dumps(doc, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import f_score as _module  # noqa: PLW0406

    sys.exit(_module.main())
