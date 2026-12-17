"""Experiment C (protocol OAL-CPU-01, section 4, as ruled in docs/amendments-before-freeze.md):
can a five-point weighted gain of a learned candidate ranker over the age rule ``R*age`` at
the matched focal decision be excluded?

Under ruling D the only verdicts a scored run with a valid comparison can give are
**"five-point gain excluded"** and **"five-point gain not excluded"**; an invalid or incomplete
comparison reads **"unavailable"** with its reasons; development and pilot runs give none.

    python -m oal.program.c_judgment run --split dev|eval --out DIR --bin PATH/oal-judgment \
        [--threads 8] [--parents N] [--f-corpus DIR] [--demo-parents N] \
        [--train-seeds 2101,2102,2103] [--epochs 60] [--freeze RECORD]
    python -m oal.program.c_judgment contender DIR     # C's entry for F's model lock
    python -m oal.program.c_judgment answers C_RUN F_RUN --out FILE [--lock L] [--config C]

``answers`` runs after F's model lock (``f_seal lock --c-run C_RUN``) and through F's logged
unsealing. Before unsealing it verifies C's learner lock, that F's lock holds the ``c_ranker``
entry recomputed from that very file, the locked full-view checkpoints (file and weights
hashes), threshold triple, preprocessing and native module, and F's stored rows and tensors
against the freeze record; any difference is refused (exit 2) and nothing is logged. It then
writes, owner-only and once, one JSONL answer ``{"example_id", "answer", "seed"}`` per sealed
(offline test and holdout) example and declared seed: the full section-4 ranker's applied
choice, fallback included, on the views, tensors and fallback rule
:func:`oal.program.c_corpus.from_export` builds, the function C fits and selects its thresholds
with, decided by :func:`ranker_act_blocks`, C's own decision. Rows that are not C's inputs block
(exit 3). ``python -m oal.program.f_score score F_RUN FILE --model c_ranker --unseal`` scores
the file.

Stages (each timed; every number labelled ``simulated`` or ``measured``):

1. **R*age.** Development only: on all 128 judgment-development parents x 8 cells compare the
   frozen ``R*`` (``edf_pull``) with ``edf_pull_age[b=B]``, B in {0, 0.5, 1, 2} reference service
   times, select the best weighted development mean (smaller penalty breaking ties) and freeze
   ``experiments/program/frozen/rstar_age.json``. The evaluation split reads the frozen file and
   regenerates the same development rows, which must hash to the frozen ``rows_sha256``.
2. **Fitting inputs** (ruling A). Evaluation trains only on Experiment F's frozen full corpus,
   through its split-specific exports (:mod:`oal.program.c_corpus`,
   :func:`oal.program.f_export.open_split`): 3,584 training and 768 development decisions of all
   four ordinary strata, joined by example id and native decision key, the menu verified, the
   same four-fork candidate means for all three views, each view the record projected by
   ``oal_policy::ablation::project``. Nothing is generated privately and nothing is split
   automatically. A development run either rehearses this path on a development F corpus
   (``--f-corpus``) or, without one, keeps its **pilot** path: private demonstrations from the
   integration namespace, partitioned by F's assignment (labelled pilot everywhere).
3. **Training.** The bootstrapped three-member candidate MLP (``oal.ranker.model``), two 64-unit
   layers, three heads, lr 0.001, batch 64, 60 epochs, uniform decision bootstraps and an
   unweighted loss, for each view (``full``, ``no_fresh``, ``no_msgs``) and training seed
   (2101-2103): 27 members.
4. **Thresholds.** 18 ``(std_max, margin_min, trouble_max)`` triples per view on the development
   decisions, scored by equal decision means over the four forks and the three training seeds.
   Among triples with zero violations across seeds and forks: highest mean share, then least
   fallback, then smallest ``std_max``, ``margin_min``, ``trouble_max``. An empty eligible grid
   blocks C. The fallback is the age rule on the judgment stratum and the base rule elsewhere,
   each on the view's projected record.
5. **Learner lock** (:mod:`oal.program.c_lock`). Before any judgment evaluation cell is
   generated: the learner pass of check 8 on the development pairs, then the lock of weights,
   preprocessing, thresholds, selection tables, training ids and source hashes. A rerun resumes
   from the lock and refuses a changed one.
6. **Evaluation.** Every parent of the split, all eight cells, 15 policies: the six rules with
   ``R*age`` in ``R*``'s slot and 3 views x 3 seeds; plain ``R*`` is reported outside the 15. A
   policy acts only at the focal decision; everything else is ``R*``, so each distinct focal
   action is run once per cell (physical runs) and shared by every policy that chose it (policy
   outcomes, counted separately).
7. **Analysis** (ruling D). Seeds averaged within parent and cell, the five paired contrasts with
   two-sided 99% paired-parent bootstrap intervals (50,000 resamples, PCG64 seed 20261214),
   equal-value and uniform-cell re-scorings, per-seed results, violations, diagnostics, ten-bin
   calibration and individual-outcome Brier scores from the four-fork fractions on the
   development decisions, and split-share error. Offline test calibration waits for F's logged
   unsealing (ruling C).

The gain is excluded only when the upper endpoint of weighted full minus ``R*age`` is strictly
below +5 points, with exact coverage of every parent, cell, policy and training seed, both valid
ablations, an age-capable comparator, a verified learner lock and F's production full corpus.
Any other valid comparison reads "five-point gain not excluded", whatever the estimate; an
invalid or incomplete one (an unmet requirement, a void or missing contrast 1) reads
"unavailable" with its reasons. Plain ``R*`` is reported separately. Containment in
[-2, +2] is described only when the whole interval fits. ``R*`` is read from ``frozen/rstar.json``
without a default and must be the rule ``oal-judgment`` runs (``edf_pull``, :data:`AGE_BASE`).

A contrast is **void** when a policy it compares has a hard violation, its ablation fails the
forbidden-change check, the full record registers the actual load, a cell it reads was rejected
or errored, its policies' rows are not exactly one per parent, cell and training seed, or it is
not computed on exactly the registered parents. A void contrast is published with its estimate,
reasons and n, but gets no endpoint sentence, no containment flag and no exclusion. A rejected
or errored evaluation parent-cell is recorded and listed; the analysis is still written.

Exit codes (the program's convention): 0 done; 2 refused before doing anything (a wrong or
stale input, a lock this run cannot resume from); 3 a registered check failed or blocked
(an empty eligible threshold grid, the learner pass of check 8, a rejected development pair
cell). Anything else is an infrastructure failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from oal.program import freeze as programfreeze
from oal.program import seeds as registry
from oal.program import write_atomic
from oal.ranker.calibration import calibration_report
from oal.ranker.demonstrations import DemoDataset
from oal.stats.paired import bootstrap_means, percentile_interval

SCHEMA = "oal.program.c/1"
AGE_SCHEMA = "oal.program.c.rstar_age/1"
MANIFEST_SCHEMA = "oal.program.c.manifest/1"
RSTAR_SCHEMA = "oal.program.a.rstar/1"
REPO = Path(__file__).resolve().parents[3]
FROZEN_RSTAR = REPO / "experiments" / "program" / "frozen" / "rstar.json"
FROZEN_AGE = REPO / "experiments" / "program" / "frozen" / "rstar_age.json"
# Passed to oal-judgment explicitly, so a binary built in another checkout never reads its own.
FAMILY = REPO / "scenarios" / "families" / "prereg-c-judgment.toml"

RESAMPLES = 50_000
BOOT_SEED = 20261214
CONFIDENCE = 0.99
FIVE = 5.0
TWO = 2.0
TRAIN_SEEDS = (2101, 2102, 2103)
TREATMENTS = ("full", "no_fresh", "no_msgs")
STD_MAX = (0.025, 0.05, 0.10)
MARGIN_MIN = (0.0, 0.01)
TROUBLE_MAX = (0.10, 0.25, 1.0)
GRID = [(s, m, t) for s in STD_MAX for m in MARGIN_MIN for t in TROUBLE_MAX]
AGE_GRID_MILLI = (0, 500, 1000, 2000)
DEMO_SALTS = (1, 2, 3, 4)
FULL_EVAL_PARENTS = 1024
TIERS = (1024, 512, 256)
# The development pairs of the learner check (and R*age's development comparison).
DEV_PAIR_PARENTS = 128
# Where a development pilot's private demonstrations come from: the integration namespace, the
# development source F's development profile uses too. Never the shared `demonstrations`
# stream: its parents are F's production corpus, test and hardware holdout included. The
# evaluation split never generates demonstrations (ruling A).
DEV_DEMO_NAMESPACE = "integration"
# Experiment F's corpus freeze (python/oal/program/f_audit.py FREEZE_SCHEMA).
F_FREEZE_SCHEMA = "oal.f.freeze/3"
# The rule oal-judgment runs everywhere but the focal choice, and the base R*age extends
# (oal_scenario::judgment_gen::RSTAR, oal_policy::age::BASE).
AGE_BASE = "edf_pull"
# Ruling A: all C treatments train on these many identical decisions of the frozen F corpus and
# choose thresholds on these many development decisions.
REGISTERED_TRAINING_DECISIONS = 3584
REGISTERED_VALIDATION_DECISIONS = 768
F_CORPUS_SOURCE = "f_frozen_corpus"
PRIVATE_SOURCE = "c_private_demonstrations"
# Demonstration parents F assigns to its test split or a held-out family: never generated by C.
SEALED = "sealed"
# Ruling D: the only two verdicts of a scored run.
EXCLUDED = "five-point gain excluded"
NOT_EXCLUDED = "five-point gain not excluded"
VERDICTS = (EXCLUDED, NOT_EXCLUDED)
# An invalid or incomplete comparison has neither reading: it is unavailable, with its reasons.
UNAVAILABLE = "unavailable"
SELECTION_RULE = (
    "among the 18 triples with zero violations across validation seeds and forks: highest mean "
    "share (equal decision means over the four forks and three training seeds, rounded to "
    "1e-12), then lowest fallback rate, then smallest std_max, margin_min, trouble_max; an "
    "empty eligible grid blocks C"
)


class Refused(ValueError):
    """A run this module will not start: a frozen input disagrees with the binary or is stale.
    The command exits :data:`EXIT_REFUSED`."""


class Blocked(Refused):
    """C cannot proceed: no threshold triple is free of violations, or the learner check failed.
    A genuine result of a registered check, never retried: the command exits
    :data:`EXIT_BLOCKED`."""


# The program's exit codes (python/oal/program/launch.py): 2 refused before doing anything, 3 a
# registered check failed or a gate blocks. Anything else is an infrastructure failure.
EXIT_REFUSED = 2
EXIT_BLOCKED = 3


RULES = ("local_only", "static_split", "greedy_pull", "rstar_age", "earliest_delivery")
AGES = (2, 90)


# ----- cells ------------------------------------------------------------------------------


def cell_label(age: int, advert_busy: bool, actual_busy: bool) -> str:
    lv = {False: "empty", True: "busy"}
    return f"age{age}-adv_{lv[advert_busy]}-act_{lv[actual_busy]}"


CELLS = tuple(cell_label(a, v, t) for a in AGES for v in (False, True) for t in (False, True))


def parse_cell(label: str) -> tuple[int, bool, bool]:
    age, adv, act = label.split("-")
    return int(age[3:]), adv == "adv_busy", act == "act_busy"


def cell_weight(label: str) -> float:
    """Section 4 weights: accurate fresh 0.225, inaccurate fresh 0.025, stale 0.125."""
    age, adv, act = parse_cell(label)
    acc = 0.9 if age == AGES[0] else 0.5
    return (acc if adv == act else 1 - acc) / 4


WEIGHTS = {c: cell_weight(c) for c in CELLS}
STALE_MISLEADING = tuple(
    c for c in CELLS if parse_cell(c)[0] == AGES[1] and parse_cell(c)[1] != parse_cell(c)[2]
)
FRESH_ACCURATE = tuple(
    c for c in CELLS if parse_cell(c)[0] == AGES[0] and parse_cell(c)[1] == parse_cell(c)[2]
)


def eval_cell_problems(rows: Sequence[Mapping]) -> list[dict]:
    """The evaluation parent-cells that cannot be scored: rejected by ``oal-judgment`` (the
    construction did not hold) or with an engine error in any candidate run. Each is recorded
    with its reason and voids every contrast whose cells include it (ruling D); the analysis is
    still published."""
    out = []
    for r in rows:
        why = None
        if "rejected" in r:
            why = f"rejected: {r['rejected']}"
        else:
            for k, runs in sorted((r.get("outcomes") or {}).items()):
                err = next((x for x in runs if "error" in x), None)
                if err is not None:
                    why = f"engine error in candidate {k} salt {err.get('salt')}: {err['error']}"
                    break
            if why is None and not r.get("outcomes"):
                why = "no outcomes"
        if why is not None:
            out.append({"parent": int(r["parent"]), "cell": r["cell"], "reason": why})
    return out


def split_of(parent: int) -> str:
    """The oal.split/1 assignment: SHA-256 of "oal.split/1:<parent>", first 8 bytes mod 10000;
    below 7000 train, below 8500 dev (validation), else test. Only half of F's assignment: a
    held-out family takes the whole parent first, so C partitions by :func:`f_partition`."""
    h = hashlib.sha256(f"oal.split/1:{int(parent)}".encode()).digest()
    u = int.from_bytes(h[:8], "big") % 10000
    return "train" if u < 7000 else ("dev" if u < 8500 else "test")


def demo_cell(parent: int) -> str:
    """The cell of a demonstration parent, drawn with the section 4 weights by a keyed hash."""
    h = hashlib.sha256(f"oal.c.cell/1:{int(parent)}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    acc = 0.0
    for c in CELLS:
        acc += WEIGHTS[c]
        if u < acc:
            return c
    return CELLS[-1]


# ----- native rows ------------------------------------------------------------------------


def load_frozen_rstar(path: Path | None = None) -> dict:
    """The frozen ``R*`` record, read without a default. Refuses a record whose ``rstar`` is not
    the rule the C construction and ``oal-judgment`` are built on (:data:`AGE_BASE`): the
    continuations, the generated manifests' default policy and ``R*age`` would otherwise
    silently stay ``edf_pull`` while the comparator is labelled from the file."""
    path = Path(path) if path is not None else FROZEN_RSTAR
    if not path.is_file():
        raise Refused(f"{path}: no frozen R* record")
    d = json.loads(path.read_text())
    if d.get("schema") != RSTAR_SCHEMA or not isinstance(d.get("rstar"), str):
        raise Refused(f"{path}: expected schema {RSTAR_SCHEMA} with an `rstar` spec")
    if d["rstar"] != AGE_BASE:
        raise Refused(
            f"{path}: the frozen R* is `{d['rstar']}`, but Experiment C's construction runs "
            f"`{AGE_BASE}` in every continuation and builds R*age on it; refusing rather than "
            "mixing them (rebuild the C construction for the new R* first)"
        )
    return d


def rule_specs(rstar_age: str | None = None) -> list[str]:
    frozen = load_frozen_rstar()
    specs = ["local_only", "static_split", "greedy_pull", frozen["rstar"], "earliest_delivery"]
    specs.append(frozen["resource_aware"])
    for b in AGE_GRID_MILLI:
        base = age_spec(b)
        specs += [base, f"{base}+no_fresh", f"{base}+no_msgs"]
    if rstar_age and rstar_age not in specs:
        specs.append(rstar_age)
    return specs


def age_spec(b_milli: int) -> str:
    whole, frac = divmod(int(b_milli), 1000)
    if frac == 0:
        return f"edf_pull_age[b={whole}]"
    return f"edf_pull_age[b={whole}.{f'{frac:03d}'.rstrip('0')}]"


def stage_key(inputs: Mapping[str, Any]) -> str:
    """The SHA-256 of a stage's inputs (canonical JSON): what a resumed stage must match."""
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True, default=_json_default).encode()
    ).hexdigest()


def _key_file(path: Path) -> Path:
    return Path(str(path) + ".key")


def stage_done(path: Path, key: str) -> bool:
    """Whether ``path`` is the finished output of a stage with this key. The key file is written
    only after the output is complete and removed before a stage starts again, so an output
    left by an interrupted stage, or by a stage with other inputs, is never reused."""
    k = _key_file(path)
    return Path(path).is_file() and k.is_file() and k.read_text().split("\n")[0] == key


def stage_record(path: Path) -> dict:
    """What a finished stage recorded beside its key (its measured wall time, for one)."""
    lines = _key_file(path).read_text().split("\n")
    return json.loads(lines[1]) if len(lines) > 1 and lines[1].strip() else {}


def _start_stage(path: Path) -> None:
    _key_file(path).unlink(missing_ok=True)


def _finish_stage(path: Path, key: str, record: Mapping | None = None) -> None:
    write_atomic(
        _key_file(path), key + "\n" + json.dumps(dict(record or {}), sort_keys=True) + "\n"
    )


def new_invocation() -> str:
    """A fresh id for one invocation of C (UTC start time and random bits), recorded beside
    every stage it measures."""
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + secrets.token_hex(4)


def run_rows(
    binary: Path,
    items: Sequence[tuple[int, str]],
    salts: Sequence[int],
    threads: int,
    out: Path,
    rules: Sequence[str] | None = None,
    rstar: str | None = None,
    bound: Mapping[str, Any] | None = None,
    invocation: str | None = None,
) -> tuple[list[dict], dict]:
    """Runs ``oal-judgment rows`` with the frozen ``R*`` (``--rstar``) and loads its output and
    measured cost, recording the ``invocation`` that measured it.

    A rerun resumes: rows already written by this binary (its SHA-256) for the same family,
    R*, items, salts and rules (and ``bound``: evaluation rows are bound to the learner lock)
    are read back instead of generated again (``stats["resumed"]``), with the cost and the
    invocation id their own run recorded (``None`` where it recorded none).
    The rows do not depend on the thread count. Anything else runs the binary afresh."""
    rstar = rstar if rstar is not None else load_frozen_rstar()["rstar"]
    rules = list(rules or rule_specs())
    out.parent.mkdir(parents=True, exist_ok=True)
    items_text = "".join(f"{p} {c}\n" for p, c in items)
    key = stage_key(
        {
            "stage": "oal-judgment rows",
            "binary_sha256": programfreeze.binary_sha256(binary),
            "family_sha256": file_sha256(FAMILY),
            "rstar": rstar,
            "items_sha256": hashlib.sha256(items_text.encode()).hexdigest(),
            "salts": [int(x) for x in salts],
            "rules": rules,
            **({"bound": dict(bound)} if bound else {}),
        }
    )
    stats_path = Path(str(out) + ".stats.json")
    if stage_done(out, key) and stats_path.is_file():
        rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
        stats = json.loads(stats_path.read_text())
        if stats.get("rstar") != rstar:
            raise RuntimeError(f"{out}: rows of R* {stats.get('rstar')!r}, not {rstar!r}")
        done = stage_record(out)
        stats["process_wall_s"] = done.get("process_wall_s")
        stats["invocation"] = done.get("invocation")
        stats["resumed"] = True
        return rows, stats
    _start_stage(out)
    items_path = out.with_suffix(".items")
    items_path.write_text(items_text)
    cmd = [
        str(binary),
        "rows",
        "--rstar",
        rstar,
        "--family",
        str(FAMILY),
        "--items",
        str(items_path),
        "--salts",
        ",".join(str(s) for s in salts),
        "--threads",
        str(threads),
        "--out",
        str(out),
    ]
    for r in rules:
        cmd += ["--rule", r]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    stats = json.loads(stats_path.read_text())
    if stats.get("rstar") != rstar:
        raise RuntimeError(f"{binary} ran R* {stats.get('rstar')!r}, not the frozen {rstar!r}")
    _finish_stage(out, key, {"process_wall_s": wall, "invocation": invocation})
    stats["process_wall_s"] = wall
    stats["invocation"] = invocation
    stats["resumed"] = False
    return rows, stats


def fit_rankers(
    out: Path,
    train,
    inputs: Mapping[str, Any],
    cfg,
    seeds_: Sequence[int],
    train_fn=None,
    save=None,
    load=None,
    dataset=None,
    invocation: str | None = None,
) -> tuple[dict[str, dict[int, Any]], dict[str, Path], list[dict]]:
    """Trains one ranker per view and training seed on ``train`` (a
    :class:`oal.program.c_corpus.FitSplit`, or whatever ``dataset(train, treatment)`` reads) and
    saves each to ``out/models``. A rerun before the learner lock exists resumes: a model
    already saved for the same inputs (``inputs``: the source and training ids; with the view,
    the seed, the configuration and the torch version) is loaded instead of trained again."""
    import torch

    from oal.ranker.model import load_ranker, save_ranker, train_ranker

    train_fn = train_fn or train_ranker
    save = save or save_ranker
    load = load or (lambda path: load_ranker(path).ensemble)
    dataset = dataset or (lambda fs, t: fs.dataset(t))
    models: dict[str, dict[int, Any]] = {t: {} for t in TREATMENTS}
    files: dict[str, Path] = {}
    per_model = []
    for t in TREATMENTS:
        ds = None
        for s in seeds_:
            m0 = time.perf_counter()
            path = out / "models" / f"ranker_{t}_s{s}.pt"
            key = stage_key(
                {
                    **inputs,
                    "stage": "ranker",
                    "treatment": t,
                    "seed": int(s),
                    "config": asdict(cfg),
                    "torch": torch.__version__,
                }
            )
            resumed = stage_done(path, key)
            if ds is None:
                ds = dataset(train, t)
            if resumed:
                ens = load(path)
                # The training time measured when the model was trained, and the invocation that
                # trained it: the cost projection stays a measurement of training, not of
                # loading, and knows where it was measured.
                done = stage_record(path)
                wall = float(done.get("wall_s", time.perf_counter() - m0))
                origin = done.get("invocation")
            else:
                _start_stage(path)
                ens, _hist = train_fn(ds, cfg, s)
                wall = time.perf_counter() - m0
                save(path, ens, cfg, {"treatment": t, "seed": s})
                _finish_stage(path, key, {"wall_s": wall, "invocation": invocation})
                origin = invocation
            per_model.append(
                {
                    "treatment": t,
                    "seed": s,
                    "wall_s": wall,
                    "decisions": len(ds),
                    "epochs": cfg.epochs,
                    "members": cfg.members,
                    "resumed": resumed,
                    "invocation": origin,
                }
            )
            files[f"ranker_{t}_s{s}"] = path
            models[t][s] = ens
    return models, files, per_model


def binary_identity(binary: Path, rstar: str) -> dict:
    """``oal-judgment identity``: the binary's R*, the R*age base and the family digest, with the
    binary's sha256. The binary refuses a frozen R* other than its own."""
    r = subprocess.run(
        [str(binary), "identity", "--rstar", rstar, "--family", str(FAMILY)],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        raise Refused(r.stderr.strip() or f"{binary} identity failed ({r.returncode})")
    ident = json.loads(r.stdout)
    if ident.get("rstar") != rstar or ident.get("rstar_age_base") != rstar:
        raise Refused(f"{binary}: R* {ident.get('rstar')!r} is not the frozen {rstar!r}")
    return {
        "sha256": programfreeze.binary_sha256(binary),
        "family_sha256": file_sha256(FAMILY),
        **ident,
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def demonstration_parents(split: str, n: int | None) -> tuple[list[int], str]:
    """The development pilot's candidate private demonstration parents and their source,
    before F's partition (:func:`f_partition`) seals any: the first ``n`` of the integration
    namespace (all of it by default), so a development run never generates a parent of F's
    production stream. The evaluation split never generates demonstrations (ruling A): it reads
    F's frozen exports."""
    if split != "dev":
        raise Refused(
            "the evaluation split generates no demonstrations: it trains only on Experiment F's "
            "frozen full corpus through its split exports (ruling A)"
        )
    ps = [int(x) for x in registry.expand(registry.load(), DEV_DEMO_NAMESPACE)]
    if n is not None and n > len(ps):
        raise Refused(
            f"--demo-parents {n}: a development run draws its demonstrations from the "
            f"{len(ps)} parents of the {DEV_DEMO_NAMESPACE} namespace"
        )
    return ps[: n or len(ps)], f"{DEV_DEMO_NAMESPACE} namespace"


def f_partition(parents: Sequence[int], cfg: Mapping | None = None) -> dict[str, list[int]]:
    """C's partition of candidate demonstration parents by Experiment F's own assignment
    (``f_corpus.assign``: a held-out family takes the whole parent, otherwise the
    ``oal.split/1`` split). F-train parents train the rankers, F-dev parents choose the
    thresholds, and every parent F assigns to its test split or to a held-out family (the
    hardware holdout) is ``sealed``: C never generates it. Section 7 keeps both offline test
    partitions sealed from all training and threshold fitting, and leakage check 1 requires no
    parent overlap with the hardware holdout; the partition is the shared dataset's, as the F
    training provision makes it (docs/amendments-experiment-f.md)."""
    from oal.program import f_corpus as F

    cfg = F.load_config() if cfg is None else cfg
    out: dict[str, list[int]] = {"train": [], "dev": [], SEALED: []}
    cache: dict = {}
    for p in parents:
        a = F.assign(dict(cfg), str(int(p)), cache)
        if a.kind == "holdout" or a.split not in ("train", "dev"):
            out[SEALED].append(int(p))
        else:
            out[a.split].append(int(p))
    return out


def demonstration_partition(split: str, n: int | None) -> tuple[dict[str, list[int]], str]:
    """The development pilot's training and validation demonstration parents: the candidates of
    :func:`demonstration_parents` partitioned by F's assignment (:func:`f_partition`), so no
    parent F assigns to its test split or a held-out family trains a ranker or chooses a
    threshold. Development only."""
    cands, source = demonstration_parents(split, n)
    return f_partition(cands), f"{source}, partitioned by F's assignment"


def f_corpus_problems(doc: Mapping | None) -> list[str]:
    """Why an Experiment F corpus freeze is not the sealed, audited production corpus the
    protocol's C run requires (amendments, conditions for not-available verdicts: "full
    audited F corpus, sealed partitions"; run plan: "seal corpus before C"). Empty when it
    is."""
    if doc is None:
        return ["no Experiment F corpus freeze (run_f.sh eval writes runs/program/f/eval)"]
    out = []
    if doc.get("schema") != F_FREEZE_SCHEMA:
        out.append(f"schema {doc.get('schema')!r}, not {F_FREEZE_SCHEMA}")
    if doc.get("profile") != "production":
        out.append(f"profile {doc.get('profile')!r}, not production (a development corpus)")
    if doc.get("tier") != "full":
        out.append(f"tier {doc.get('tier')!r}, not full (a reduced F blocks C)")
    if doc.get("status") != "frozen":
        reasons = "; ".join(doc.get("reasons") or [])
        out.append(
            f"status {doc.get('status')!r}, not frozen" + (f" ({reasons})" if reasons else "")
        )
    if not (doc.get("strata") or {}).get("judgment", {}).get("available"):
        out.append("no judgment stratum")
    if not re.fullmatch(r"[0-9a-f]{64}", str((doc.get("sealed") or {}).get("commitment"))):
        out.append("partitions not sealed (no sealed commitment)")
    leakage = (doc.get("checks") or {}).get("leakage") or {}
    passed = {k for k, v in leakage.items() if isinstance(v, Mapping) and v.get("status") == "pass"}
    if passed != {str(i) for i in range(1, 11)}:
        out.append("not all ten leakage checks passed (check 8 included)")
    if not (doc.get("git") or {}).get("clean"):
        out.append("frozen from a dirty work tree")
    return out


def f_corpus_record(run_dir: Path | None) -> dict:
    """What a C run records about Experiment F's corpus: its freeze file's hash, profile, tier,
    status and what keeps it from being the corpus the protocol requires."""
    if run_dir is None:
        return {"path": None, "problems": f_corpus_problems(None)}
    path = Path(run_dir) / "freeze.json"
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        doc = None
    return {
        "path": str(path),
        "freeze_sha256": file_sha256(path) if doc is not None else None,
        "profile": (doc or {}).get("profile"),
        "tier": (doc or {}).get("tier"),
        "status": (doc or {}).get("status"),
        "problems": f_corpus_problems(doc),
    }


def program_freeze_problems(record: Mapping | None, identity: Mapping, split: str) -> list[str]:
    """The program freeze record (oal.program.freeze, the one record of every runner) must hold
    this oal-judgment binary; a held-out run needs an evaluation freeze of a clean tree."""
    if record is None:
        return ["no program freeze record (run_c.sh binds the run with program_freeze)"]
    out = []
    held = (record.get("binaries_sha256") or {}).get("oal-judgment")
    if held != identity.get("sha256"):
        out.append(
            f"the program freeze record holds oal-judgment {str(held)[:16]}, not this binary "
            f"{str(identity.get('sha256'))[:16]}"
        )
    if split == "eval" and (record.get("mode") != "eval" or record.get("frozen") is not True):
        out.append("a held-out run needs an evaluation freeze of a clean tree")
    return out


# ----- outcome lookup ---------------------------------------------------------------------


def menu_index(row: Mapping, label: str) -> int | None:
    m = row["focal"]["menu"]
    return m.index(label) if label in m else None


def resolve_choice(row: Mapping, choice: int) -> int:
    """A rule's abstention (-1) gets the manifest fallback, defer."""
    if choice is None or int(choice) < 0:
        d = menu_index(row, "defer")
        if d is None:
            raise ValueError(f"{row['parent']} {row['cell']}: abstention without a defer entry")
        return d
    return int(choice)


def outcome(
    row: Mapping, choice: int, field: str = "share", salts: Sequence[int] | None = None
) -> float:
    """Mean of one outcome field over the row's salts (or the listed ones) for a candidate."""
    runs = row["outcomes"][str(int(choice))]
    vals = []
    for r in runs:
        if "error" in r:
            raise RuntimeError(f"{row['parent']} {row['cell']} candidate {choice}: {r['error']}")
        if salts is None or r["salt"] in salts:
            vals.append(float(r[field]))
    return float(np.mean(vals))


# ----- R*age ------------------------------------------------------------------------------


def parent_scores(
    rows: Sequence[Mapping], choose, field: str = "share"
) -> dict[int, dict[str, float]]:
    """Per parent: weighted, uniform and per-cell means of ``field`` under ``choose(row)``."""
    by: dict[int, dict[str, float]] = defaultdict(dict)
    for r in rows:
        by[int(r["parent"])][r["cell"]] = outcome(r, resolve_choice(r, choose(r)), field)
    out = {}
    for p, cells in by.items():
        if set(cells) != set(CELLS):
            raise ValueError(f"parent {p} lacks cells {sorted(set(CELLS) - set(cells))}")
        out[p] = {
            "weighted": sum(WEIGHTS[c] * v for c, v in cells.items()),
            "uniform": float(np.mean(list(cells.values()))),
            **cells,
        }
    return out


def age_comparison(rows: Sequence[Mapping], rstar: str) -> dict:
    """Section 4 strong-rule preparation on the development rows (all cells, salt 0)."""
    table = {}
    for b in AGE_GRID_MILLI:
        spec = age_spec(b)
        sc = parent_scores(rows, lambda r, s=spec: r["rules"][s])
        eq = parent_scores(rows, lambda r, s=spec: r["rules"][s], "equal_share")
        changed = sum(r["rules"][spec] != r["rules"][rstar] for r in rows)
        table[spec] = {
            "b_reference_services": b / 1000,
            "weighted_mean": float(np.mean([v["weighted"] for v in sc.values()])),
            "uniform_mean": float(np.mean([v["uniform"] for v in sc.values()])),
            "equal_value_weighted_mean": float(np.mean([v["weighted"] for v in eq.values()])),
            "per_cell_mean": {c: float(np.mean([v[c] for v in sc.values()])) for c in CELLS},
            "focal_choices_differing_from_rstar": int(changed),
        }
    base = parent_scores(rows, lambda r: r["rules"][rstar])
    best = max(AGE_GRID_MILLI, key=lambda b: (round(table[age_spec(b)]["weighted_mean"], 12), -b))
    selected = age_spec(best)
    zero = age_spec(0)
    return {
        "rstar": rstar,
        "rstar_weighted_mean": float(np.mean([v["weighted"] for v in base.values()])),
        "rstar_uniform_mean": float(np.mean([v["uniform"] for v in base.values()])),
        "grid": table,
        "selected": selected,
        "selected_b_milli": best,
        "zero_penalty_reproduces_rstar": table[zero]["focal_choices_differing_from_rstar"] == 0,
        "selected_changes_a_remote_choice": table[selected]["focal_choices_differing_from_rstar"]
        > 0,
        "age_capable": best > 0 and table[selected]["focal_choices_differing_from_rstar"] > 0,
        "selection_rule": "highest weighted development mean (section 4 cell weights), "
        "smaller penalty breaking ties (means rounded to 1e-12)",
        "parents": len(base),
        "cells": len(rows),
    }


def freeze_age(
    comparison: Mapping, rows_sha: str, identity: Mapping, path: Path = FROZEN_AGE
) -> dict:
    """Freezes R*age with the comparison, the R* it extends, the family digest and the identity
    (sha256) of the ``oal-judgment`` binary that produced the rows."""
    d = {
        "schema": AGE_SCHEMA,
        "protocol": "OAL-CPU-01",
        "evidence": "simulated",
        "seeds": {"namespace": "judgment_dev", "count": comparison["parents"]},
        "rstar_age": comparison["selected"],
        "rstar": comparison["rstar"],
        "family_digest": identity["family_digest"],
        "binary": {"name": "oal-judgment", "sha256": identity["sha256"]},
        "comparison": comparison,
        "rows_sha256": rows_sha,
    }
    path.write_text(json.dumps(d, indent=2) + "\n")
    return d


def load_frozen_age(
    path: Path = FROZEN_AGE, identity: Mapping | None = None, rstar: str | None = None
) -> dict:
    """The frozen R*age. With ``identity`` (the evaluation split), refuses a stale freeze: one
    that records no family digest or binary identity, or whose R*, family digest or binary differ
    from the ones about to be scored."""
    if not Path(path).is_file():
        raise Refused(f"{path}: no frozen R*age record (run run_c.sh dev first)")
    d = json.loads(Path(path).read_text())
    if d.get("schema") != AGE_SCHEMA or not isinstance(d.get("rstar_age"), str):
        raise Refused(f"{path}: expected schema {AGE_SCHEMA} with an `rstar_age` spec")
    if identity is None:
        return d
    frozen = {
        "rstar": d.get("rstar"),
        "family_digest": d.get("family_digest"),
        "binary sha256": (d.get("binary") or {}).get("sha256"),
    }
    now = {
        "rstar": rstar,
        "family_digest": identity.get("family_digest"),
        "binary sha256": identity.get("sha256"),
    }
    missing = [k for k, v in frozen.items() if not v]
    if missing:
        raise Refused(
            f"{path} is stale: it records no {', '.join(missing)}; rerun run_c.sh dev to refit "
            "and freeze R*age with this binary and family, and commit it"
        )
    changed = [f"{k} {frozen[k]} -> {now[k]}" for k in frozen if frozen[k] != now[k]]
    if changed:
        raise Refused(
            f"{path} is stale: R*age was refitted with a different {'; '.join(changed)}; "
            "rerun run_c.sh dev and commit the refreeze before a held-out run"
        )
    return d


# ----- datasets ---------------------------------------------------------------------------


OBS = ("self_job", "peers", "history", "candidates", "valid")


def _blocks(rows: Sequence[Mapping], treatment: str) -> dict[str, np.ndarray]:
    t = [r["tensors"][treatment] for r in rows]
    return {
        "self_job": np.asarray([x["self_job"] for x in t], np.float32),
        "peers": np.asarray([x["peers"] for x in t], np.float32),
        "history": np.asarray([x["history"] for x in t], np.float32),
        "candidates": np.asarray([x["candidates"] for x in t], np.float32),
        "valid": np.asarray([x["valid"] for x in t], bool),
    }


def demo_dataset(rows: Sequence[Mapping], treatment: str) -> DemoDataset:
    """One teacher record per focal decision: the projected tensors and, per candidate, the
    targets averaged over the four matched continuations."""
    b = _blocks(rows, treatment)
    n, menu = b["valid"].shape
    tg = {
        k: np.full((n, menu), np.nan, np.float32)
        for k in ("ontime", "trouble", "share", "share_std")
    }
    forked = np.zeros((n, menu), bool)
    for i, r in enumerate(rows):
        for k, runs in r["outcomes"].items():
            j = int(k)
            ok = [x for x in runs if "error" not in x]
            if not ok or not b["valid"][i, j]:
                continue
            forked[i, j] = True
            tg["ontime"][i, j] = np.mean([x["focal_qualifying"] for x in ok])
            tg["trouble"][i, j] = np.mean([x["focal_reserve"] for x in ok])
            sh = [x["share"] for x in ok]
            tg["share"][i, j] = np.mean(sh)
            tg["share_std"][i, j] = np.std(sh)
    return DemoDataset(
        **b,
        forked=forked,
        **tg,
        seed=np.asarray([int(r["parent"]) for r in rows], np.uint64),
        node=np.asarray([int(r["focal"]["node"]) for r in rows], np.uint64),
        seq=np.asarray([int(r["focal"]["seq"]) for r in rows], np.uint32),
        time_us=np.asarray([int(r["focal"]["time_us"]) for r in rows], np.int64),
        meta={"experiment": "C", "treatment": treatment, "continuations": len(DEMO_SALTS)},
    )


def k_effective(rows: Sequence[Mapping]) -> dict:
    """How many focal decisions have at least two distinct continuation digests for some
    candidate (the protocol's reseeding check: k_effective = 1 everywhere fails)."""
    eff = 0
    for r in rows:
        if any(len({x.get("digest") for x in runs}) >= 2 for runs in r["outcomes"].values()):
            eff += 1
    return {"decisions": len(rows), "with_distinct_continuations": eff}


# ----- the ranker at the focal decision ---------------------------------------------------


class _Precomputed:
    """The fallback rule's choices on the same projected records, row-aligned."""

    deterministic = True

    def __init__(self, choices: np.ndarray):
        self.choices = np.asarray(choices, np.int16)

    def act(self, batch) -> np.ndarray:
        return self.choices[np.asarray(batch.keys[:, 0], np.int64)]


def ranker_act_blocks(ens, blocks: Mapping[str, np.ndarray], fallback, triple) -> dict:
    """The ranker policy (``oal.ranker.model.RankerPolicy``) on one view's blocks with the
    fallback rule's choices on the same projected records. Returns choices, fallback flags and
    reasons."""
    from oal.env import DecisionBatch
    from oal.ranker.model import RankerPolicy

    n = len(blocks["valid"])
    keys = np.zeros((n, 3), np.uint64)
    keys[:, 0] = np.arange(n, dtype=np.uint64)
    batch = DecisionBatch(keys=keys, **{k: blocks[k] for k in OBS})
    std_max, margin_min, trouble_max = triple
    pol = RankerPolicy(
        ens,
        std_max=std_max,
        margin_min=margin_min,
        trouble_max=trouble_max,
        fallback=_Precomputed(np.asarray(fallback)),
    )
    choices, info = pol.act_with_info(batch)
    return {
        "choices": np.asarray(choices, np.int64),
        "fallback": np.asarray(info["policy_fallback"], bool),
        "reason": np.asarray(info.get("fallback_reason", np.full(n, "", object)), object),
        "counts": dict(pol.counts),
    }


def ranker_act(ens, rows: Sequence[Mapping], treatment: str, fallback_spec: str, triple) -> dict:
    """The ranker at every evaluation row's focal decision (``oal-judgment rows``), with the age
    rule's choice on the same projected record as fallback."""
    fb = np.asarray(
        [
            resolve_choice(
                r,
                r["rules"][
                    f"{fallback_spec}+{treatment}" if treatment != "full" else fallback_spec
                ],
            )
            for r in rows
        ]
    )
    return ranker_act_blocks(ens, _blocks(rows, treatment), fb, triple)


def predictions(ens, rows: Sequence[Mapping], treatment: str) -> dict[str, np.ndarray]:
    return predictions_blocks(ens, _blocks(rows, treatment))


def predictions_blocks(ens, b: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    from oal.ranker.model import candidate_features

    p = ens.predict(candidate_features(b["self_job"], b["peers"], b["history"], b["candidates"]))
    return {k: v.mean(0) for k, v in p.items()}


# ----- thresholds -------------------------------------------------------------------------


def threshold_table(models: Mapping[int, Any], val, treatment: str) -> list[dict]:
    """Every grid triple on the validation decisions (a :class:`oal.program.c_corpus.FitSplit`):
    per training seed the mean over decisions of the chosen candidate's four-fork mean share,
    the decisions whose chosen candidate violates in any fork, and the fallback rate; then the
    equal mean over seeds and the violations summed over seeds."""
    out = []
    rows = np.arange(len(val))
    for triple in GRID:
        per = {}
        for seed, ens in sorted(models.items()):
            act = ranker_act_blocks(ens, val.views[treatment], val.fallback[treatment], triple)
            ch = act["choices"]
            if not val.forked[rows, ch].all():
                raise RuntimeError(f"{treatment} seed {seed}: a choice outside the forked menu")
            per[seed] = {
                "mean_share": float(np.mean(val.targets["share"][rows, ch])),
                "violations": int(val.violation[rows, ch].sum()),
                "fallback_rate": float(np.mean(act["fallback"])),
            }
        out.append(
            {
                "std_max": triple[0],
                "margin_min": triple[1],
                "trouble_max": triple[2],
                "mean_share": float(np.mean([v["mean_share"] for v in per.values()])),
                "violations": int(sum(v["violations"] for v in per.values())),
                "fallback_rate": float(np.mean([v["fallback_rate"] for v in per.values()])),
                "per_seed": {str(k): v for k, v in per.items()},
                "decisions": len(val),
            }
        )
    return out


def choose_threshold(table: Sequence[Mapping]) -> dict:
    """Zero violations, then best mean (rounded to 1e-12), then least fallback, then ascending
    std_max, margin_min, trouble_max. An empty eligible grid blocks C (ruling A)."""
    ok = [t for t in table if t["violations"] == 0]
    if not ok:
        raise Blocked(
            f"no threshold triple of {len(table)} is free of violations across validation seeds "
            "and forks: an empty eligible grid blocks Experiment C (ruling A)"
        )
    return min(
        ok,
        key=lambda t: (
            -round(t["mean_share"], 12),
            round(t["fallback_rate"], 12),
            t["std_max"],
            t["margin_min"],
            t["trouble_max"],
        ),
    )


# ----- evaluation -------------------------------------------------------------------------


@dataclass
class PolicyRow:
    parent: int
    cell: str
    policy: str
    treatment: str | None
    seed: int | None
    choice: int
    action: str
    share: float
    equal_share: float
    focal_qualifying: float
    hard_violations: int
    fallback: bool = False
    reason: str = ""
    study_status: str = ""


def evaluate_rules(rows: Sequence[Mapping], specs: Mapping[str, str]) -> list[PolicyRow]:
    out = []
    for r in rows:
        for name, spec in specs.items():
            c = resolve_choice(r, r["rules"][spec])
            out.append(_policy_row(r, name, None, None, c))
    return out


def _policy_row(r, name, treatment, seed, c, fallback=False, reason="") -> PolicyRow:
    runs = r["outcomes"][str(int(c))]
    return PolicyRow(
        parent=int(r["parent"]),
        cell=r["cell"],
        policy=name,
        treatment=treatment,
        seed=seed,
        choice=int(c),
        action=r["focal"]["menu"][int(c)],
        share=outcome(r, c, "share"),
        equal_share=outcome(r, c, "equal_share"),
        focal_qualifying=outcome(r, c, "focal_qualifying"),
        hard_violations=int(max(x.get("hard_violations", 0) for x in runs)),
        fallback=bool(fallback),
        reason=str(reason),
    )


def evaluate_rankers(rows, models, thresholds, fallback_spec) -> list[PolicyRow]:
    out = []
    for t in TREATMENTS:
        triple = tuple(thresholds[t][k] for k in ("std_max", "margin_min", "trouble_max"))
        for seed, ens in models[t].items():
            act = ranker_act(ens, rows, t, fallback_spec, triple)
            for i, r in enumerate(rows):
                out.append(
                    _policy_row(
                        r,
                        f"ranker_{t}",
                        t,
                        seed,
                        act["choices"][i],
                        act["fallback"][i],
                        act["reason"][i],
                    )
                )
    return out


# ----- analysis ---------------------------------------------------------------------------


def _table(
    prows: Sequence[PolicyRow], field: str = "share"
) -> dict[str, dict[int, dict[str, float]]]:
    """policy -> parent -> cell -> value, training seeds averaged within parent and cell."""
    acc: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for p in prows:
        acc[p.policy][p.parent][p.cell].append(getattr(p, field))
    return {
        pol: {par: {c: float(np.mean(v)) for c, v in cells.items()} for par, cells in by.items()}
        for pol, by in acc.items()
    }


def _weighted(cells: Mapping[str, float]) -> float:
    return sum(WEIGHTS[c] * cells[c] for c in CELLS)


def _uniform(cells: Mapping[str, float]) -> float:
    return float(np.mean([cells[c] for c in CELLS]))


def _mean_of(cells: Mapping[str, float], group: Sequence[str]) -> float:
    return float(np.mean([cells[c] for c in group]))


def _parents_of(parents: Sequence[int] | Mapping[str, Sequence[int]], name: str) -> list[int]:
    """One parent list for every contrast, or each contrast's own (a mapping by name)."""
    return list(parents[name] if isinstance(parents, Mapping) else parents)


def contrast_values(
    tab, parents: Sequence[int] | Mapping[str, Sequence[int]], rule: str
) -> dict[str, np.ndarray]:
    """Per-parent values (points) of the five section 4 contrasts, each on ``parents`` or, given
    a mapping, on its own parents (:func:`contrast_parents`)."""
    full, nf, nm, ru = (
        tab.get("ranker_full", {}),
        tab.get("ranker_no_fresh", {}),
        tab.get("ranker_no_msgs", {}),
        tab.get(rule, {}),
    )

    def per(f):
        return f  # evaluated below, on the contrast's own parents

    fns = {
        "c1_full_minus_rule_weighted": per(lambda p: _weighted(full[p]) - _weighted(ru[p])),
        "c2_full_minus_no_fresh_weighted": per(lambda p: _weighted(full[p]) - _weighted(nf[p])),
        "c3_full_minus_no_msgs_weighted": per(lambda p: _weighted(full[p]) - _weighted(nm[p])),
        "c4_full_minus_rule_stale_misleading": per(
            lambda p: _mean_of(full[p], STALE_MISLEADING) - _mean_of(ru[p], STALE_MISLEADING)
        ),
        "c5_advantage_stale_misleading_minus_fresh_accurate": per(
            lambda p: (
                (_mean_of(full[p], STALE_MISLEADING) - _mean_of(ru[p], STALE_MISLEADING))
                - (_mean_of(full[p], FRESH_ACCURATE) - _mean_of(ru[p], FRESH_ACCURATE))
            )
        ),
    }
    return {
        k: 100.0 * np.asarray([f(p) for p in _parents_of(parents, k)], float)
        for k, f in fns.items()
    }


def intervals(
    values: Mapping[str, np.ndarray], resamples: int = RESAMPLES, seed: int = BOOT_SEED
) -> dict:
    """Two-sided 99% percentile intervals of the paired-parent bootstrap (PCG64 seeded with
    :data:`BOOT_SEED`, :data:`RESAMPLES` resamples) for each contrast. Contrasts on the same
    number of parents share their resampled rows; each column is bit-identical to a lone call
    (:func:`oal.stats.paired.bootstrap_means`). A contrast without parents gets no interval."""
    groups: dict[int, list[str]] = defaultdict(list)
    for k, v in values.items():
        if len(v):
            groups[len(v)].append(k)
    out = {}
    for names in groups.values():
        mat = np.column_stack([values[k] for k in names])
        boot = bootstrap_means(mat, resamples, seed)
        lo, hi = percentile_interval(boot, CONFIDENCE)
        for i, k in enumerate(names):
            out[k] = {
                "estimate": float(mat[:, i].mean()),
                "lower": float(lo[i]),
                "upper": float(hi[i]),
                "n": int(mat.shape[0]),
                "confidence": CONFIDENCE,
            }
    return {k: out[k] for k in values if k in out}


RULE_POLICIES = (
    "local_only",
    "static_split",
    "greedy_pull",
    "rstar_age",
    "earliest_delivery",
    "resource_aware",
)
REFERENCE_POLICY = "rstar_diagnostic"
C1 = "c1_full_minus_rule_weighted"
# The policies each contrast compares ("rule" is the comparator R*age).
CONTRAST_POLICIES = {
    C1: ("ranker_full", "rule"),
    "c2_full_minus_no_fresh_weighted": ("ranker_full", "ranker_no_fresh"),
    "c3_full_minus_no_msgs_weighted": ("ranker_full", "ranker_no_msgs"),
    "c4_full_minus_rule_stale_misleading": ("ranker_full", "rule"),
    "c5_advantage_stale_misleading_minus_fresh_accurate": ("ranker_full", "rule"),
}
# The cells each contrast reads (contrasts 1-3 weight all eight).
CONTRAST_CELLS = {
    C1: CELLS,
    "c2_full_minus_no_fresh_weighted": CELLS,
    "c3_full_minus_no_msgs_weighted": CELLS,
    "c4_full_minus_rule_stale_misleading": STALE_MISLEADING,
    "c5_advantage_stale_misleading_minus_fresh_accurate": STALE_MISLEADING + FRESH_ACCURATE,
}
# The weighted contrast each uniform-cell re-scoring belongs to.
UNIFORM_OF = {
    "c1_full_minus_rule_uniform": C1,
    "c2_full_minus_no_fresh_uniform": "c2_full_minus_no_fresh_weighted",
    "c3_full_minus_no_msgs_uniform": "c3_full_minus_no_msgs_weighted",
}
# Which ablation's validity each contrast needs (amendments.md row C: invalid ablations block
# the registered comparison).
CONTRAST_ABLATION = {
    "c2_full_minus_no_fresh_weighted": (
        "no_fresh_age_invariant",
        "the no_fresh ablation is invalid: its input changes with the age",
    ),
    "c3_full_minus_no_msgs_weighted": (
        "no_msgs_advert_invariant",
        "the no_msgs ablation is invalid: its input changes with the advertised load",
    ),
}


def within_two_points(ci: Mapping) -> bool:
    """Containment in [-2, +2] is described only when the whole interval fits."""
    return -TWO <= ci["lower"] and ci["upper"] <= TWO


def exclusion(
    ci: Mapping[str, Mapping],
    requirements: Mapping[str, bool],
    void: Mapping[str, bool],
    void_reasons: Mapping[str, Sequence[str]] | None = None,
) -> dict:
    """Ruling D's rule on the five contrasts: exclude the registered five-point gain only if the
    upper endpoint of weighted full minus R*age is strictly below +5 points, every requirement
    holds (exact coverage, both valid ablations, an age-capable comparator, the learner lock)
    and contrast 1 is not void. Any other valid comparison reads "five-point gain not
    excluded", whatever the estimate. An invalid or incomplete comparison (an unmet
    requirement, a void or missing contrast 1) reads "unavailable" with its reasons: neither
    reading. No affirmative reading exists.

    A void contrast (an invalid simulation, an invalid ablation, a rejected or errored cell, or
    a parent set other than the registered one) gets no endpoint sentence, no containment flag
    (``None``) and no exclusion: its reading gives the reasons and n. Contrast 1 of an
    unavailable comparison gets no endpoint sentence or containment flag either."""
    c1 = ci.get(C1)
    below = bool(c1 is not None and c1["upper"] < FIVE)
    unmet = sorted(k for k, v in requirements.items() if not v)
    voided = sorted(k for k, v in void.items() if v)
    excluded = below and not unmet and C1 not in voided
    reasons = {
        k: list((void_reasons or {}).get(k) or (["void"] if void.get(k) else [])) for k in void
    }
    why_unavailable = []
    if C1 in voided:  # a void contrast 1 often has no interval: name why it is void
        why_unavailable.append("contrast 1 is void: " + "; ".join(reasons.get(C1) or ["void"]))
    elif c1 is None:
        why_unavailable.append("contrast 1 is not computed")
    if unmet:
        why_unavailable.append("requirements not met: " + ", ".join(unmet))
    if C1 in voided:
        n = "0" if c1 is None else str(c1.get("n", "?"))
        c1_reading = (
            f"void ({'; '.join(reasons.get(C1) or ['void'])}; n = {n}): no endpoint or "
            "containment is described"
        )
    elif c1 is None:
        c1_reading = "contrast 1 is unavailable"
    elif unmet:
        c1_reading = (
            f"{UNAVAILABLE} (requirements not met: {', '.join(unmet)}; n = {c1.get('n', '?')}): "
            "no endpoint or containment is described"
        )
    else:
        c1_reading = f"upper endpoint {c1['upper']:+.2f} points is " + (
            "strictly below +5" if below else "not below +5"
        )
        if within_two_points(c1):
            c1_reading += "; the whole interval lies within [-2, +2]"
    return {
        "rule": "exclude the registered gain only if the two-sided 99% upper endpoint of "
        "weighted full minus R*age is strictly below +5 points, with exact coverage of every "
        "parent, cell, policy and training seed, both valid ablations, an age-capable "
        "comparator and a verified learner lock",
        "threshold_points": FIVE,
        "c1_upper": None if c1 is None else c1["upper"],
        "c1_upper_strictly_below_five": None if why_unavailable else below,
        "requirements": dict(requirements),
        "unmet": unmet,
        "void": dict(void),
        "void_reasons": reasons,
        "within_two_points": {
            k: (None if void.get(k) or (k == C1 and why_unavailable) else within_two_points(v))
            for k, v in ci.items()
        },
        "c1_reading": c1_reading,
        "unavailable_reasons": why_unavailable,
        "reading": (
            f"{UNAVAILABLE} ({'; '.join(why_unavailable)})"
            if why_unavailable
            else (EXCLUDED if excluded else NOT_EXCLUDED)
        ),
    }


def contrast_parents(
    prows: Sequence[PolicyRow],
    parents: Sequence[int],
    rule: str,
    seeds: Sequence[int],
    bad_cells: Sequence[Mapping] = (),
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Per contrast, the registered parents it can be computed on (each of its policies has a
    row in every one of its cells and none of those cells was rejected or errored), and how many
    of its policy-parent-cells there are not exactly one row per applicable training seed (rules:
    one row). A contrast is on the registered set only when it is computed on all of
    ``parents`` and that count is 0."""
    have: dict[tuple[str, int, str], Counter] = defaultdict(Counter)
    for r in prows:
        have[(r.policy, int(r.parent), r.cell)][None if r.seed is None else int(r.seed)] += 1
    bad = {(int(b["parent"]), b["cell"]) for b in bad_cells}
    want_seeds = Counter(int(s) for s in seeds)
    out, inexact = {}, {}
    for k, pols in CONTRAST_POLICIES.items():
        names = [rule if p == "rule" else p for p in pols]
        keys = [
            (pol, int(p), cell)
            for p in parents
            for pol in names
            for cell in CONTRAST_CELLS[k]
            if (int(p), cell) not in bad
        ]
        inexact[k] = sum(
            1
            for key in keys
            if have.get(key, Counter())
            != (want_seeds if key[0].startswith("ranker_") else Counter({None: 1}))
        )
        out[k] = [
            int(p)
            for p in parents
            if all(
                (int(p), cell) not in bad and have.get((pol, int(p), cell))
                for pol in names
                for cell in CONTRAST_CELLS[k]
            )
        ]
    return out, inexact


def contrast_void(
    hard_by_policy: Mapping[str, int],
    rule: str,
    ablation: Mapping[str, bool],
    bad_cells: Sequence[Mapping],
    parents_by_contrast: Mapping[str, Sequence[int]],
    registered: int,
    inexact: Mapping[str, int] | None = None,
) -> dict[str, list[str]]:
    """Why each contrast is void (empty when it is not), ruling D: any invalid simulation or
    broken pairing voids the affected comparison. A hard violation in a compared policy, the
    contrast's ablation failing its forbidden-change check, a full record that registers the
    actual load, a rejected or errored cell it reads, rows of its policies that are not exactly
    one per parent, cell and applicable training seed, or a parent set other than the registered
    one."""
    out = {}
    for k, pols in CONTRAST_POLICIES.items():
        why = []
        for pol in pols:
            name = rule if pol == "rule" else pol
            if hard_by_policy.get(name, 0) > 0:
                why.append(f"{hard_by_policy[name]} hard violations in {name}")
        if k in CONTRAST_ABLATION and not ablation.get(CONTRAST_ABLATION[k][0], False):
            why.append(CONTRAST_ABLATION[k][1])
        if not ablation.get("record_blind_to_actual_load", False):
            why.append("the full record registers the actual load")
        entered = [b for b in bad_cells if b["cell"] in CONTRAST_CELLS[k]]
        if entered:
            why.append(f"{len(entered)} rejected or errored evaluation parent-cells")
        off = (inexact or {}).get(k, 0)
        if off:
            why.append(
                f"{off} policy-parent-cells without exactly one row per applicable training seed"
            )
        n = len(parents_by_contrast.get(k) or [])
        if n != registered:
            why.append(f"computed on {n:,} of {registered:,} registered parents")
        out[k] = why
    return out


def coverage(prows: Sequence[PolicyRow], parents: Sequence[int], seeds: Sequence[int]) -> dict:
    """Exact coverage: every parent x cell x the 15 counted policies (six rules, three views x
    every training seed) exactly once, and the plain R* reference beside them."""
    expected = {(int(p), c, pol, None) for p in parents for c in CELLS for pol in RULE_POLICIES}
    expected |= {
        (int(p), c, f"ranker_{t}", int(s))
        for p in parents
        for c in CELLS
        for t in TREATMENTS
        for s in seeds
    }
    got = Counter(
        (int(r.parent), r.cell, r.policy, None if r.seed is None else int(r.seed))
        for r in prows
        if r.policy != REFERENCE_POLICY
    )
    ref = Counter((int(r.parent), r.cell) for r in prows if r.policy == REFERENCE_POLICY)
    missing = len(expected - set(got))
    unexpected = len(set(got) - expected)
    duplicated = sum(1 for v in got.values() if v > 1)
    reference = set(ref) == {(int(p), c) for p in parents for c in CELLS}
    return {
        "exact": missing == 0 and unexpected == 0 and duplicated == 0 and bool(parents),
        "missing": missing,
        "unexpected": unexpected,
        "duplicated": duplicated,
        "parents": len(parents),
        "cells": len(CELLS),
        "counted_policies": len(RULE_POLICIES) + len(TREATMENTS) * len(seeds),
        "training_seeds": [int(s) for s in seeds],
        "reference_rstar_complete": reference,
    }


def private_corpus(
    demo_parents: int,
    split_sizes: Mapping[str, int],
    demo_source: str = "integration namespace",
    sealed: int = 0,
) -> dict:
    """Provenance of the development pilot's private demonstration set (never the evaluation
    split's: ruling A). ``sealed`` counts the candidate parents F assigns to its test split or
    a held-out family, which C never generated."""
    return {
        "source": PRIVATE_SOURCE,
        "description": (
            f"private Experiment C demonstration set (development pilot): {demo_parents} "
            f"demonstration parents ({demo_source}), one judgment focal decision each, cell "
            "drawn with the section 4 weights; no ordinary strata; generated inside this run"
        ),
        "demo_parents": int(demo_parents),
        "demo_source": demo_source,
        "partition": "Experiment F's assignment: F-train trains, F-dev validates",
        "sealed_parents": int(sealed),
        "decisions": {k: int(v) for k, v in split_sizes.items()},
        "training_decisions": int(split_sizes.get("train", 0)),
        "validation_decisions": int(split_sizes.get("dev", 0)),
        "registered_training_decisions": REGISTERED_TRAINING_DECISIONS,
        "f_corpus_manifest_sha256": None,
        "f_production": False,
        "f_audited": False,
        "f_judgment_stratum": False,
    }


def f_corpus_provenance(source: Mapping, lock_sha256: str | None) -> dict:
    """Provenance of fitting inputs read from F's exports (:func:`oal.program.c_corpus.load`)."""
    tr = (source.get("exports") or {}).get("train") or {}
    dv = (source.get("exports") or {}).get("dev") or {}
    strata = sorted(set(tr.get("rows_by_stratum") or {}) | set(dv.get("rows_by_stratum") or {}))
    return {
        "source": F_CORPUS_SOURCE,
        "description": (
            f"Experiment F's frozen corpus ({source.get('profile')} profile, tier "
            f"{source.get('tier')}) through its train and dev exports: {tr.get('rows')} training "
            f"and {dv.get('rows')} development decisions of the strata {strata}"
        ),
        "f_freeze_sha256": source.get("freeze_sha256"),
        "f_corpus_manifest_sha256": tr.get("manifest_sha256"),
        "export_manifests_sha256": {
            "train": tr.get("manifest_sha256"),
            "dev": dv.get("manifest_sha256"),
        },
        "sealed_commitment": source.get("sealed_commitment"),
        "f_profile": source.get("profile"),
        "f_tier": source.get("tier"),
        "f_production": source.get("profile") == "production" and bool(source.get("production")),
        "f_audited": True,
        "f_judgment_stratum": "judgment" in strata,
        "strata": strata,
        "decisions": {"train": tr.get("rows"), "dev": dv.get("rows")},
        "training_decisions": tr.get("rows"),
        "validation_decisions": dv.get("rows"),
        "registered_training_decisions": REGISTERED_TRAINING_DECISIONS,
        "registered_validation_decisions": REGISTERED_VALIDATION_DECISIONS,
        "learner_lock_sha256": lock_sha256,
    }


def corpus_blockers(corpus: Mapping | None) -> list[str]:
    """Why the fitting inputs do not support a scored C run (empty when they do): ruling A
    trains every view on the 3,584 training decisions and selects thresholds on the 768
    development decisions of F's frozen, audited, production full corpus with all four
    ordinary strata, locked before evaluation."""
    if not corpus:
        return ["no training-corpus provenance"]
    if corpus.get("source") != F_CORPUS_SOURCE:
        src = corpus.get("source", "an unknown corpus")
        return [
            f"rankers not trained on the frozen, audited Experiment F corpus (trained on {src})"
        ]
    out = []
    if not corpus.get("f_corpus_manifest_sha256"):
        out.append("no F corpus manifest hash")
    if corpus.get("f_production") is not True:
        out.append("F corpus is not at production status")
    if corpus.get("f_tier", "full") != "full":
        out.append(f"F corpus tier {corpus.get('f_tier')!r}, not full")
    if corpus.get("f_audited") is not True:
        out.append("F corpus is not audited")
    if corpus.get("f_judgment_stratum") is not True:
        out.append("F corpus has no judgment stratum")
    if corpus.get("training_decisions") != REGISTERED_TRAINING_DECISIONS:
        out.append(
            f"{corpus.get('training_decisions')} training decisions, not "
            f"{REGISTERED_TRAINING_DECISIONS}"
        )
    if corpus.get("validation_decisions", REGISTERED_VALIDATION_DECISIONS) != (
        REGISTERED_VALIDATION_DECISIONS
    ):
        out.append(
            f"{corpus.get('validation_decisions')} development decisions, not "
            f"{REGISTERED_VALIDATION_DECISIONS}"
        )
    if "strata" in corpus and len(corpus["strata"]) != 4:
        out.append(f"strata {corpus['strata']}, not the four ordinary strata")
    if "learner_lock_sha256" in corpus and not corpus["learner_lock_sha256"]:
        out.append("no learner lock")
    return out


def study_status(split: str, parents: int, corpus: Mapping | None) -> str:
    """Development: ``pilot`` on private demonstrations, ``development`` on F's exports (a
    rehearsal). Evaluation: ``scored`` only on F's production full corpus at the full tier;
    ``pilot`` otherwise."""
    if split != "eval":
        src = (corpus or {}).get("source")
        return "development" if src == F_CORPUS_SOURCE else "pilot"
    if corpus_blockers(corpus) or parents < FULL_EVAL_PARENTS:
        return "pilot"
    return "scored"


def verdict(split: str, parents: int, ex: Mapping, corpus: Mapping | None) -> str:
    """Ruling D: a scored run with a valid comparison reads exactly "five-point gain excluded"
    or "five-point gain not excluded"; an invalid or incomplete one reads "unavailable" with its
    reasons; a development or pilot run has no verdict."""
    if split != "eval":
        return "no verdict: development seeds"
    why = corpus_blockers(corpus)
    if parents < FULL_EVAL_PARENTS:
        why.append(f"{parents} of {FULL_EVAL_PARENTS} held-out parents")
    if why:
        return f"no verdict: pilot ({'; '.join(why)})"
    reading = str(ex.get("reading") or "")
    if reading in VERDICTS or reading.startswith(f"{UNAVAILABLE} ("):
        return reading
    return f"{UNAVAILABLE} (the analysis records no valid reading)"


HEADROOM_LABEL = (
    "descriptive and in-sample (best actions chosen with hindsight on these rows, salt 0); not a "
    "bound on any contrast"
)


def headroom(rows: Sequence[Mapping]) -> dict:
    """A descriptive, in-sample design diagnostic, never a bound on any contrast: the weighted
    mean share of the best focal action chosen with hindsight on these very rows (salt 0) and
    progressively less information. `information_optimal` picks per parent, F's advert age and
    content but not F's actual load; `age_blind` drops the age; `message_blind` drops the
    advert; `oracle` also knows the actual load. The maxima are taken on the evaluated rows'
    own outcomes, so they are in-sample: they do not bound the held-out population (ruling D),
    and contrasts 2 and 3 compare two learned policies, which no information ceiling bounds.
    Only parents whose eight cells were all scored enter (``parents``)."""
    bad = {(b["parent"], b["cell"]) for b in eval_cell_problems(rows)}
    by: dict[int, dict[str, dict[str, float]]] = defaultdict(dict)
    for r in rows:
        if (int(r["parent"]), r["cell"]) in bad:
            continue
        menu = r["focal"]["menu"]
        by[int(r["parent"])][r["cell"]] = {menu[int(k)]: outcome(r, int(k)) for k in r["outcomes"]}
    by = {p: cells for p, cells in by.items() if set(cells) == set(CELLS)}

    def best(cells: Mapping[str, Mapping[str, float]], group) -> float:
        actions = set.intersection(*(set(cells[c]) for c in group))
        return max(sum(WEIGHTS[c] * cells[c][a] for c in group) for a in actions)

    out = {"oracle": [], "information_optimal": [], "age_blind": [], "message_blind": []}
    for cells in by.values():
        out["oracle"].append(sum(WEIGHTS[c] * max(cells[c].values()) for c in CELLS))
        out["message_blind"].append(best(cells, CELLS))
        ab = 0.0
        for adv in (False, True):
            ab += best(cells, [c for c in CELLS if parse_cell(c)[1] == adv])
        out["age_blind"].append(ab)
        io = 0.0
        for age in AGES:
            for adv in (False, True):
                io += best(cells, [c for c in CELLS if parse_cell(c)[:2] == (age, adv)])
        out["information_optimal"].append(io)
    return {k: (float(np.mean(v)) if v else None) for k, v in out.items()} | {
        "parents": len(by),
        "label": HEADROOM_LABEL,
    }


# What C withholds from every surface it offers for release when its rankers were fitted on
# Experiment F's corpus (ruling C): what F's sealed record holds back (oal.program.f_seal: "per-split
# and pooled label statistics, action balance, ties, rule agreement, the four-baseline table with
# its reconstructible subtotals", quota fill and parent lists) can be read or reconstructed from
# these C internals on F's development and training splits. Each: (what, why it is protected).
WITHHELD_F_DETAIL = (
    (
        (
            "the ten-bin calibration tables (bin counts and observed fractions), the number of "
            "forked development candidates and their outcome variance"
        ),
        (
            "outcome counts in bins of F's development split are reconstructible from them: F's "
            "per-split label statistics"
        ),
    ),
    (
        (
            "the threshold selection tables and each triple's development mean share, fallback "
            "rate and violations, pooled and per training seed"
        ),
        (
            "scores, rule agreement and violation counts on F's development split, which F "
            "seals with its baseline table"
        ),
    ),
    (
        (
            "the learner lock's training and validation example ids, native decision keys, "
            "distinct-parent counts by split and preprocessing statistics"
        ),
        "split memberships and split statistics of F's corpus",
    ),
)
RELEASED_C_DETAIL = (
    "the locked threshold triples; on the development decisions, each head's Brier score and "
    "ten-bin expected calibration error and the split-share error; the learner lock, model and "
    "weight digests"
)


def withholds_f_detail(corpus: Mapping | None) -> bool:
    """Whether the rankers were fitted on anything but C's own private demonstrations, so that
    :data:`WITHHELD_F_DETAIL` stays off every release surface."""
    return (corpus or {}).get("source") != PRIVATE_SOURCE


# C's files that hold :data:`WITHHELD_F_DETAIL` (or fitted weights) when its rankers were fitted
# on F's corpus: owner-only, as F's own held-back files are, so that a releaser who copies the
# run directory holds them back (the report's provenance section lists them).
HELD_BACK_FILES = (
    "analysis.json",
    "learner_lock.json",
    "check8_learner.json",
    "blocked.json",
    "models",
)


def hold_back(out: Path, from_f: bool) -> list[Path]:
    """Make C's held-back files under ``out`` owner-only when the rankers were fitted on F's
    corpus (``from_f``); C's private development demonstrations carry no F detail. Returns the
    paths restricted."""
    if not from_f:
        return []
    from oal.program import f_seal

    paths = [Path(out) / n for n in HELD_BACK_FILES if (Path(out) / n).exists()]
    f_seal.restrict(*paths)
    return paths


@contextmanager
def owner_only(from_f: bool):
    """While C writes one of :data:`HELD_BACK_FILES` (the fitted models included) after its
    rankers were fitted on F's corpus (``from_f``), every file and directory it creates is
    owner-only from its creation (umask 077), as F's own held-back files are; :func:`hold_back`
    then restricts what an earlier invocation left. C is single-threaded while it writes."""
    if not from_f:
        yield
        return
    old = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(old)


def withheld_text() -> str:
    """The sentence naming what C defers as protected F information, and what it releases."""
    return (
        "Deferred as protected Experiment F information (ruling C), kept out of every report: "
        + "; ".join(f"{what} ({why})" for what, why in WITHHELD_F_DETAIL)
        + ". They are released, if at all, only after F's joint model lock and a logged "
        "unsealing. Released here: " + RELEASED_C_DETAIL + "."
    )


DECOMPOSITION_LABEL = (
    "descriptive, computed from realised outcomes (hindsight), at salt zero on these "
    "evaluation rows: no bound on any "
    "population, no change to any verdict and no subgroup reading"
)
# The two terms of the decomposition a reader meets nowhere else, in one clause each.
DECOMPOSITION_TERMS = (
    "Salt zero is the parent's own future disturbances, never re-drawn; under the common "
    "continuation every focal choice is followed by the same fixed policies and that same "
    "future."
)
# H - U must reproduce the unrounded contrast 1 to numerical precision (points).
IDENTITY_TOLERANCE = 1e-9


def decomposition(
    rows: Sequence[Mapping],
    prows: Sequence[PolicyRow],
    parents: Sequence[int],
    c1: Mapping | None,
    c1_void: bool,
    rule: str = "rstar_age",
    seeds: Sequence[int] = TRAIN_SEEDS,
    *,
    unavailable: Sequence[str] = (),
) -> dict:
    """The descriptive decomposition of contrast 1 from the salt-zero evaluation and policy rows,
    on every parent-cell: R is R*age's share, L the full ranker's share averaged over the locked
    training seeds and M the largest realized share among the focal choices of the menu under
    the common continuation. H = 100 (M - R) is the opportunity left over R*age and U =
    100 (M - L) the part the ranker left unrealized; both are weighted with the section 4 cell
    weights within parent and averaged over whole parents, so H - U is contrast 1 and must
    reproduce its unrounded estimate. ``h_at_least_five`` is the fraction of parent-level H
    values of at least five points.

    Every stored choice is verified against the stored outcomes (its index, action and share).
    A fork is invalid when it is missing, has no single salt-zero run, errored, has a hard
    violation or a share outside [0, 1]. The reading (H, U and the fraction) is withheld, with
    the coverage and the reasons, when any registered parent is not covered, a fork is invalid,
    a choice does not verify, contrast 1 is void or unavailable, the comparison is unavailable
    (``unavailable``: the exclusion rule's reasons, :func:`exclusion`, such as an unmet
    requirement), or the identity fails. Descriptive and computed from realised outcomes (hindsight): it bounds no
    population, changes no verdict and licenses no subgroup reading."""
    registered = sorted({int(p) for p in parents})
    by_row = {(int(r["parent"]), r["cell"]): r for r in rows}
    want_seeds = sorted(int(s) for s in seeds)
    picks: dict[tuple[int, str], dict[str, list[PolicyRow]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for p in prows:
        if p.policy in (rule, "ranker_full"):
            picks[(int(p.parent), p.cell)][p.policy].append(p)
    invalid_forks: list[dict] = []
    mismatched: list[dict] = []
    uncovered: dict[int, str] = {}
    h_par: dict[int, float] = {}
    u_par: dict[int, float] = {}
    for parent in registered:
        h = u = 0.0
        for cell in CELLS:
            r = by_row.get((parent, cell))
            if r is None or "rejected" in r:
                uncovered.setdefault(parent, f"cell {cell} not scored")
                continue
            menu = list((r.get("focal") or {}).get("menu") or [])
            outs = r.get("outcomes") or {}
            shares: dict[int, float] = {}
            for i, action in enumerate(menu):
                runs = [x for x in outs.get(str(i)) or [] if x.get("salt") == 0]
                bad = None
                if len(runs) != 1:
                    bad = f"{len(runs)} salt-zero runs"
                elif "error" in runs[0]:
                    bad = f"engine error: {runs[0]['error']}"
                elif int(runs[0].get("hard_violations", 0)) > 0:
                    bad = f"{runs[0]['hard_violations']} hard violations"
                else:
                    s = float(runs[0].get("share", float("nan")))
                    if not 0.0 <= s <= 1.0:
                        bad = f"share {s} outside [0, 1]"
                    else:
                        shares[i] = s
                if bad is not None:
                    invalid_forks.append(
                        {"parent": parent, "cell": cell, "choice": i, "action": action, "why": bad}
                    )
            if not menu or set(outs) - {str(i) for i in range(len(menu))}:
                invalid_forks.append(
                    {
                        "parent": parent,
                        "cell": cell,
                        "choice": None,
                        "action": None,
                        "why": "the outcomes do not match the menu",
                    }
                )
            if not menu or len(shares) != len(menu) or len(outs) != len(menu):
                uncovered.setdefault(parent, f"cell {cell} has an invalid fork")
                continue
            got = picks.get((parent, cell)) or {}
            ru, full = got.get(rule) or [], got.get("ranker_full") or []
            if (
                len(ru) != 1
                or sorted(int(x.seed) for x in full if x.seed is not None) != want_seeds
                or len(full) != len(want_seeds)
            ):
                uncovered.setdefault(
                    parent, f"cell {cell}: not one {rule} row and one full-ranker row per seed"
                )
                continue
            ok = True
            for x in (*ru, *full):
                c = int(x.choice)
                if c not in shares or x.action != menu[c] or float(x.share) != shares[c]:
                    mismatched.append(
                        {
                            "parent": parent,
                            "cell": cell,
                            "policy": x.policy,
                            "seed": x.seed,
                            "choice": c,
                        }
                    )
                    ok = False
            if not ok:
                uncovered.setdefault(parent, f"cell {cell}: a choice does not match its outcome")
                continue
            m = max(shares.values())
            r_share = float(ru[0].share)
            l_share = float(np.mean([float(x.share) for x in full]))
            h += WEIGHTS[cell] * 100.0 * (m - r_share)
            u += WEIGHTS[cell] * 100.0 * (m - l_share)
        if parent not in uncovered:
            h_par[parent], u_par[parent] = h, u
    covered = sorted(h_par)
    reasons = []
    if len(covered) != len(registered):
        reasons.append(f"covers {len(covered)} of {len(registered)} registered parents")
    if invalid_forks:
        reasons.append(f"{len(invalid_forks)} invalid forks")
    if mismatched:
        reasons.append(f"{len(mismatched)} stored choices do not match their outcomes")
    if c1 is None:
        reasons.append("contrast 1 is unavailable")
    elif c1_void:
        reasons.append("contrast 1 is void")
    # The exclusion rule's own reasons (an unmet requirement): contrast 1 is not read, so its
    # decomposition is not read either. Its void or missing state is named above already.
    reasons.extend(
        f"the comparison is unavailable: {u}"
        for u in unavailable
        if not str(u).startswith("contrast 1 is")
    )
    h_mean = float(np.mean([h_par[p] for p in covered])) if covered else None
    u_mean = float(np.mean([u_par[p] for p in covered])) if covered else None
    identity = None
    if h_mean is not None and c1 is not None and not reasons:
        identity = abs((h_mean - u_mean) - float(c1["estimate"]))
        if not identity <= IDENTITY_TOLERANCE:
            reasons.append(f"H - U differs from the unrounded contrast 1 by {identity:.3g} points")
    withheld = bool(reasons)
    at_five = sum(1 for p in covered if h_par[p] >= FIVE)
    return {
        "label": DECOMPOSITION_LABEL,
        "registered_parents": len(registered),
        "covered_parents": len(covered),
        "uncovered": [{"parent": p, "why": w} for p, w in sorted(uncovered.items())],
        "invalid_forks": invalid_forks,
        "choice_mismatches": mismatched,
        "withheld": withheld,
        "reasons": reasons,
        "h_points": None if withheld else h_mean,
        "u_points": None if withheld else u_mean,
        "h_minus_u_points": None if withheld else h_mean - u_mean,
        "c1_estimate_points": None if c1 is None else float(c1["estimate"]),
        "identity_abs_error": identity,
        "h_at_least_five": None if withheld else at_five / len(covered),
        "h_at_least_five_parents": None if withheld else at_five,
        "weights": dict(WEIGHTS),
    }


DECOMPOSITION_READING = (
    "How to read it: a small H locates little realized opportunity over R*age at this "
    "decision; a large H with a large U shows opportunity the ranker left unrealized, with no "
    "inference that it was locally predictable."
)


def decomposition_text(d: Mapping | None, unavailable: Sequence[str] = ()) -> str:
    """The report's plain account of :func:`decomposition`: H and U side by side, the identity,
    the concentration and how to read them, or the coverage and why the reading is withheld.
    ``unavailable`` (the exclusion rule's reasons) withholds the reading too, also for a record
    written before the decomposition took them."""
    if not d:
        return "The descriptive decomposition of contrast 1 was not computed for this run."
    label = str(d.get("label") or DECOMPOSITION_LABEL)
    if "subgroup" not in label:
        label += " and no subgroup reading"
    head = (
        f"Decomposition of contrast 1 ({label}). {DECOMPOSITION_TERMS} "
        "On every parent-cell M is the largest realized share among the focal choices under the "
        "common continuation, R is R*age's share and L the full ranker's averaged over the "
        "locked training seeds; H = 100 (M − R) and U = 100 (M − L), cells weighted .225 "
        "(fresh accurate), .025 (fresh inaccurate) and .125 (stale), averaged over whole parents. "
    )
    cov = (
        f"{d.get('covered_parents', 0):,} of {d.get('registered_parents', 0):,} registered parents"
    )
    st = d.get("study_status")
    tag = f" Every value here is {st}." if st and st != "scored" else ""
    reasons = list(d.get("reasons") or [])
    reasons += [
        r
        for u in unavailable
        if not str(u).startswith("contrast 1 is")
        and (r := f"the comparison is unavailable: {u}") not in reasons
    ]
    if d.get("withheld") or reasons:
        return (
            head + f"Reading withheld ({'; '.join(reasons or ['incomplete'])}); "
            f"coverage {cov}." + tag
        )
    return (
        head + f"H = {d['h_points']:.2f} points and U = {d['u_points']:.2f} points over {cov}; "
        f"H − U = {d['h_minus_u_points']:+.2f} reproduces the unrounded contrast 1 (absolute "
        f"difference {d['identity_abs_error']:.1e} points). Parent-level H reaches five points "
        f"on {d['h_at_least_five_parents']:,} of {d['covered_parents']:,} parents "
        f"({100 * d['h_at_least_five']:.1f}%). " + DECOMPOSITION_READING + tag
    )


def ablation_validity(rows: Sequence[Mapping]) -> dict:
    """The forbidden-change checks on every evaluated parent: the no_fresh input is the same
    across ages, the no_msgs input the same across advertised loads, and no treatment sees the
    actual load."""
    by: dict[int, dict[str, Mapping]] = defaultdict(dict)
    for r in rows:
        by[int(r["parent"])][r["cell"]] = r["focal"]["record_digest"]
    fresh = msgs = actual = True
    for cells in by.values():
        for c, d in cells.items():
            age, adv, act = parse_cell(c)
            twins = (
                cell_label(AGES[0], adv, act),
                cell_label(age, False, act),
                cell_label(age, adv, False),
            )
            if any(t not in cells for t in twins):
                # The twin cell was rejected or errored: that pair cannot be checked, and every
                # contrast reading the cell is void already (eval_cell_problems lists it).
                continue
            fresh &= d["no_fresh"] == cells[cell_label(AGES[0], adv, act)]["no_fresh"]
            msgs &= d["no_msgs"] == cells[cell_label(age, False, act)]["no_msgs"]
            actual &= d["full"] == cells[cell_label(age, adv, False)]["full"]
    return {
        "no_fresh_age_invariant": bool(fresh),
        "no_msgs_advert_invariant": bool(msgs),
        "record_blind_to_actual_load": bool(actual),
    }


def diagnostics(prows: Sequence[PolicyRow]) -> dict:
    f_sel: dict[str, dict[str, float]] = defaultdict(dict)
    first: dict[str, Counter] = defaultdict(Counter)
    causes: dict[str, Counter] = defaultdict(Counter)
    groups: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for p in prows:
        key = p.policy if p.seed is None else f"{p.policy}_s{p.seed}"
        groups[(key, p.cell)].append(p.action.startswith("offer") and p.action.endswith(":F"))
        first[key][
            p.action.split(":")[0] + (":" + p.action.split(":")[1] if ":" in p.action else "")
        ] += 1
        if p.fallback:
            causes[key][p.reason or "fallback"] += 1
    for (key, cell), v in groups.items():
        f_sel[key][cell] = float(np.mean(v))
    return {
        "f_selection_by_cell": {k: dict(sorted(v.items())) for k, v in f_sel.items()},
        "first_action": {k: dict(v) for k, v in first.items()},
        "fallback_causes": {k: dict(v) for k, v in causes.items()},
    }


def calibration(ens, val, treatment: str) -> dict:
    """Ten-bin calibration and individual-outcome Brier scores of the receipt and reserve heads
    against the four-fork fractions, and the split-share prediction error, over every forked
    candidate of the development decisions (a :class:`oal.program.c_corpus.FitSplit`). Offline
    test calibration waits for F's logged unsealing (ruling C)."""
    pred = predictions_blocks(ens, val.views[treatment])
    m = val.forked
    out = {}
    for head in ("ontime", "trouble"):
        out[head] = calibration_report(
            pred[head][m],
            val.targets[head][m],
            n_bins=10,
            targets="fraction",
            continuations=len(DEMO_SALTS),
        )
    err = pred["share"][m] - val.targets["share"][m]
    out["share_error"] = {
        "mean_abs": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "n": int(m.sum()),
    }
    return out


def per_seed(prows: Sequence[PolicyRow], rule: str, parents: Sequence[int]) -> dict:
    """Each training seed's weighted mean and its paired difference to the rule."""
    tab = defaultdict(lambda: defaultdict(dict))
    for p in prows:
        if p.seed is not None:
            tab[(p.policy, p.seed)][p.parent][p.cell] = p.share
    ru = _table([p for p in prows if p.policy == rule])[rule]
    out = {}
    for (pol, seed), by in sorted(tab.items()):
        ps = [p for p in parents if set(by.get(p, {})) == set(CELLS)]
        if not ps:
            continue
        w = np.asarray([_weighted(by[p]) for p in ps])
        d = 100 * (w - np.asarray([_weighted(ru[p]) for p in ps]))
        out[f"{pol}_s{seed}"] = {
            "weighted_mean": float(w.mean()),
            "minus_rule_points": float(d.mean()),
            "parents": len(ps),
        }
    for t in TREATMENTS:
        vals = [v["weighted_mean"] for k, v in out.items() if k.startswith(f"ranker_{t}_s")]
        if vals:
            out[f"ranker_{t}_spread"] = {
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "range": float(max(vals) - min(vals)),
            }
    return out


def summarize_policies(tab, parents) -> dict:
    """Per policy over the listed parents where it has every cell (``parents`` says how many)."""
    out = {}
    for pol, by_all in sorted(tab.items()):
        ps = [p for p in parents if set(by_all.get(p, {})) == set(CELLS)]
        if not ps:
            continue
        by, parents_ = by_all, ps
        out[pol] = {
            "parents": len(parents_),
            "weighted_mean": float(np.mean([_weighted(by[p]) for p in parents_])),
            "uniform_mean": float(np.mean([_uniform(by[p]) for p in parents_])),
            "per_cell_mean": {c: float(np.mean([by[p][c] for p in parents_])) for c in CELLS},
        }
    return out


def _stamp(table: Mapping[str, Any], status: str) -> dict[str, Any]:
    """A copy of a table keyed by row name with ``study_status`` in every row (a mapping).
    Copies, so the inputs (thresholds, threshold tables hashed in the manifest) stay as they
    were."""
    return {
        k: ({**v, "study_status": status} if isinstance(v, Mapping) else v)
        for k, v in table.items()
    }


def _complete_parents(tab, parents: Sequence[int], rule: str) -> list[int]:
    need = ("ranker_full", "ranker_no_fresh", "ranker_no_msgs", rule)
    return [
        p
        for p in parents
        if all(set((tab.get(pol) or {}).get(p, {})) == set(CELLS) for pol in need)
    ]


def analyse(
    rows,
    prows,
    split,
    rule_name,
    models,
    thresholds,
    val,
    demo_rows_k,
    timings,
    extra,
    corpus,
    seeds=TRAIN_SEEDS,
    lock_verified=False,
    registered_parents=None,
) -> dict:
    """Ruling D's analysis of the evaluation rows (rejected or errored parent-cells included:
    they are recorded, void every contrast that reads them and are listed) and the policy rows
    of the scored cells. ``registered_parents`` is the split's parent list (default: the rows'
    parents); a contrast is described only on exactly that set."""
    all_rows = rows
    bad_cells = eval_cell_problems(rows)
    bad_set = {(b["parent"], b["cell"]) for b in bad_cells}
    rows = [r for r in rows if (int(r["parent"]), r["cell"]) not in bad_set]
    prows = [p for p in prows if (int(p.parent), p.cell) not in bad_set]
    parents = sorted(
        {int(x) for x in registered_parents}
        if registered_parents is not None
        else {int(r["parent"]) for r in rows} | {b["parent"] for b in bad_cells}
    )
    status = study_status(split, len(parents), corpus)
    hard_by_policy = Counter()
    for p in prows:
        hard_by_policy[p.policy] += int(p.hard_violations)
    hard = int(sum(v for k, v in hard_by_policy.items() if k != REFERENCE_POLICY))
    tab = _table(prows, "share")
    eq = _table(prows, "equal_share")
    cov = coverage(prows, parents, seeds)
    cov["rejected_or_errored_cells"] = len(bad_cells)
    cov["exact"] = bool(cov["exact"]) and not bad_cells
    complete = _complete_parents(tab, parents, rule_name)
    by_contrast, inexact = contrast_parents(prows, parents, rule_name, seeds, bad_cells)
    uni_parents = {u: by_contrast[k] for u, k in UNIFORM_OF.items()}
    ci = intervals(contrast_values(tab, by_contrast, rule_name))
    eq_ci = intervals(contrast_values(eq, by_contrast, rule_name))
    uni_ci = intervals(_uniform_contrasts(tab, uni_parents, rule_name))
    ablation = ablation_validity(rows)
    age = extra.get("rstar_age") or {}
    requirements = {
        "exact_coverage": bool(cov["exact"]) and len(complete) == len(parents),
        "no_fresh_valid": bool(ablation["no_fresh_age_invariant"]),
        "no_msgs_valid": bool(ablation["no_msgs_advert_invariant"]),
        "record_blind_to_actual_load": bool(ablation["record_blind_to_actual_load"]),
        "age_capable_comparator": bool(age.get("age_capable"))
        and bool(age.get("zero_penalty_reproduces_rstar")),
        "learner_lock_verified": bool(lock_verified),
    }
    void_reasons = contrast_void(
        hard_by_policy, rule_name, ablation, bad_cells, by_contrast, len(parents), inexact
    )
    void = {k: bool(v) for k, v in void_reasons.items()}
    ex = exclusion(ci, requirements, void, void_reasons)
    decomp = decomposition(
        all_rows,
        prows,
        parents,
        ci.get(C1),
        void[C1],
        rule_name,
        seeds,
        unavailable=ex["unavailable_reasons"],
    )
    # Every published interval carries its contrast's void flag, reasons and n.
    for tab_ci, owner in ((ci, None), (eq_ci, None), (uni_ci, UNIFORM_OF)):
        for k, v in tab_ci.items():
            base = owner[k] if owner else k
            v["void"] = void[base]
            v["void_reasons"] = list(void_reasons[base])
            v["registered_parents"] = len(parents)
    validity = {
        **ablation,
        "age_capable_comparator": requirements["age_capable_comparator"],
        "zero_penalty_reproduces_rstar": bool(age.get("zero_penalty_reproduces_rstar", False)),
        "all_five_contrasts": len(ci) == 5,
        "void_contrasts": sorted(k for k, v in void.items() if v),
        "complete_matrix": requirements["exact_coverage"],
        "learner_lock_verified": bool(lock_verified),
    }
    calib = (
        {t: {str(s): calibration(ens, val, t) for s, ens in models[t].items()} for t in TREATMENTS}
        if val is not None and models
        else {}
    )
    per_seed_tab = _stamp(per_seed(prows, rule_name, complete), status) if complete else {}
    ci, eq_ci, uni_ci = (_stamp(x, status) for x in (ci, eq_ci, uni_ci))
    thresholds = _stamp(thresholds, status)
    policies = _stamp(summarize_policies(tab, complete), status) if complete else {}
    eq_policies = _stamp(summarize_policies(eq, complete), status) if complete else {}
    head = headroom(rows)
    head["study_status"] = status
    n_counted = sum(1 for p in prows if p.policy != REFERENCE_POLICY)
    return {
        "schema": SCHEMA,
        "protocol": "OAL-CPU-01 section 4 under rulings A and D",
        "study_status": status,
        "training_corpus": dict(corpus or {}),
        "corpus_blockers": corpus_blockers(corpus),
        "split": split,
        "label": "development (simulated)"
        if split != "eval"
        else "held-out evaluation (simulated)",
        "evidence_kind": "simulated",
        "parents": len(parents),
        "parent_range": [parents[0], parents[-1]] if parents else [],
        "cells": list(CELLS),
        "weights": WEIGHTS,
        "rule_comparator": rule_name,
        "reference_policy": {
            "name": REFERENCE_POLICY,
            "note": "plain R*, reported outside the 15 counted policies",
        },
        "counts": {
            "policy_outcomes": n_counted,
            "registered_policy_outcomes": len(parents) * len(CELLS) * cov["counted_policies"],
            "reference_outcomes": sum(1 for p in prows if p.policy == REFERENCE_POLICY),
            "physical_runs": int((timings.get("evaluation") or {}).get("episode_runs", 0)),
            "note": "policy outcomes map onto the distinct focal-action runs; physical runs are "
            "counted separately",
        },
        "coverage": cov,
        "evaluation_cell_problems": bad_cells,
        "contrast_parents": {k: len(v) for k, v in by_contrast.items()},
        "policies": policies,
        "equal_value_policies": eq_policies,
        "contrasts": ci,
        "contrasts_equal_value": eq_ci,
        "contrasts_uniform_cells": uni_ci,
        "exclusion_rule": ex,
        "validity": validity,
        "verdict": verdict(split, len(parents), ex, corpus),
        "hard_violations": hard,
        "hard_violations_by_policy": dict(sorted(hard_by_policy.items())),
        "per_seed": per_seed_tab,
        "diagnostics": diagnostics(prows),
        "calibration": calib,
        "calibration_partition": "development decisions (offline test calibration waits for "
        "F's logged unsealing, ruling C)",
        "thresholds": thresholds,
        "k_effective": demo_rows_k,
        "headroom": head,
        "decomposition": {**decomp, "study_status": status},
        "timings_measured": timings,
        **extra,
    }


def _uniform_contrasts(tab, parents, rule) -> dict[str, np.ndarray]:
    """Contrasts 1-3 with every cell weighted 1/8: the diagnostic placebo (each on ``parents``
    or, given a mapping, on its own parents)."""
    full, nf, nm, ru = (
        tab.get("ranker_full", {}),
        tab.get("ranker_no_fresh", {}),
        tab.get("ranker_no_msgs", {}),
        tab.get(rule, {}),
    )
    k1, k2, k3 = UNIFORM_OF
    return {
        k1: 100
        * np.asarray([_uniform(full[p]) - _uniform(ru[p]) for p in _parents_of(parents, k1)]),
        k2: 100
        * np.asarray([_uniform(full[p]) - _uniform(nf[p]) for p in _parents_of(parents, k2)]),
        k3: 100
        * np.asarray([_uniform(full[p]) - _uniform(nm[p]) for p in _parents_of(parents, k3)]),
    }


# ----- report -----------------------------------------------------------------------------


def _ci(x: Mapping) -> str:
    return f"{x['estimate']:+.2f} [{x['lower']:+.2f}, {x['upper']:+.2f}]"


def corpus_text(a: Mapping) -> str:
    """The report's account of what the rankers were trained on, and what that allows."""
    c = a["training_corpus"]
    blockers = a.get("corpus_blockers") or corpus_blockers(c)
    if c.get("source") == PRIVATE_SOURCE:
        d = c.get("decisions", {})
        what = (
            "a private Experiment C demonstration set built by this development pilot: "
            f"{c['demo_parents']} demonstration parents ({c.get('demo_source')}), one judgment "
            f"focal decision each, {d.get('train', 0)} training / {d.get('dev', 0)} validation "
            "decisions on F's training and development parents, no ordinary strata; "
            f"{c.get('sealed_parents', 0)} candidate parents F assigns to its test split or "
            "hardware holdout were never generated"
        )
    else:
        what = c.get("description") or f"`{c.get('source')}`"
    text = (
        f"The rankers were trained on {what}. Ruling A trains every view on the same "
        f"{REGISTERED_TRAINING_DECISIONS:,} training decisions of Experiment F's frozen, "
        f"production full corpus (all four ordinary strata) and selects thresholds on its "
        f"{REGISTERED_VALIDATION_DECISIONS:,} development decisions only. "
    )
    if blockers:
        text += (
            "This run does not meet that (" + "; ".join(blockers) + "), so every number here is "
            f"**{a['study_status']}** and no verdict is drawn. "
        )
    text += (
        "Models, preprocessing, thresholds, selection tables, training ids and source hashes "
        "were locked in `learner_lock.json` before any evaluation cell was generated."
    )
    return text


def render(a: Mapping) -> str:
    lab = a["label"]
    st = a["study_status"]
    ex = a["exclusion_rule"]
    reading = ex["c1_reading"]
    if st != "scored":
        reading = f"{reading} ({st} estimate; no verdict)"
    lines = [
        "# Experiment C: can a five-point gain over R*age be excluded?",
        "",
        (
            f"**Verdict: {a['verdict']}.** study_status: **{st}**. Split `{a['split']}`, "
            f"{a['parents']:,} parents x 8 cells; every score below is {lab}, study_status {st}. "
            f"Rule comparator: `{a['rule_comparator']}` = `{a['rstar_age']['selected']}`."
        ),
        "",
        (
            "Ruling D registers this study for one reading only: the five-point gain of weighted "
            "full minus R*age is excluded when the two-sided 99% upper endpoint is strictly below "
            "+5 points and every requirement holds; any other valid comparison reads not "
            "excluded, whatever the estimate, and an invalid or incomplete comparison is "
            "unavailable, with its reasons. Plain R* is reported separately, outside the 15 "
            "counted policies."
        ),
        "",
        "## Training corpus and lock (study_status " + st + ")",
        "",
        corpus_text(a),
        "",
        (
            "## Contrasts (points, two-sided 99% paired-parent bootstrap, seeds averaged within "
            "parent)"
        ),
        "",
        (
            "| Contrast | n | Weighted (primary) | Equal-value jobs | Uniform cells "
            "| Within [-2, +2] | Void | study_status |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    uni = {UNIFORM_OF.get(k, k): v for k, v in a["contrasts_uniform_cells"].items()}
    reasons = ex.get("void_reasons") or {}
    for k in CONTRAST_POLICIES:
        v = a["contrasts"].get(k)
        u = uni.get(k)
        eqv = a["contrasts_equal_value"].get(k)
        within = ex["within_two_points"].get(k)
        void = "yes: " + "; ".join(reasons.get(k) or ["void"]) if ex["void"].get(k) else "no"
        if k == C1 and void == "no" and ex.get("unmet"):
            # An unmet requirement leaves contrast 1 unread: named here as its void reasons are.
            void = "no; unavailable: requirements not met: " + ", ".join(ex["unmet"])
        lines.append(
            f"| {k} | {v['n'] if v else 0} of {a['parents']} | {_ci(v) if v else 'not computed'} "
            f"| {_ci(eqv) if eqv else '-'} | {_ci(u) if u else '-'} "
            f"| {'-' if within is None else ('yes' if within else 'no')} "
            f"| {void} | {st} |"
        )
    lines += [
        "",
        f"Contrast 1: {reading}.",
        "",
        decomposition_text(a.get("decomposition"), ex.get("unavailable_reasons") or ()),
        "",
        (
            "A void contrast (an invalid simulation, an invalid ablation, a rejected or errored "
            "cell, or a parent set other than the registered one) is published with its "
            "estimate, reasons and n, without an endpoint reading, a containment flag or an "
            "exclusion (ruling D)."
        ),
        "",
        "Requirements: " + ", ".join(f"{k}={v}" for k, v in ex["requirements"].items()) + ".",
        "",
        "Counts: " + ", ".join(f"{k}={v}" for k, v in a["counts"].items() if k != "note") + ".",
        "",
        "Hard violations by policy: "
        + (", ".join(f"{k}={v}" for k, v in a["hard_violations_by_policy"].items()) or "none")
        + ".",
        "",
    ]
    lines += [
        "## Policies (weighted mean split share, " + lab + ")",
        "",
        "| Policy | Weighted | Uniform | " + " | ".join(CELLS) + " | study_status |",
        "|---" * (4 + len(CELLS)) + "|",
    ]
    for pol, v in a["policies"].items():
        name = f"{pol} (plain R*, reference outside the 15)" if pol == REFERENCE_POLICY else pol
        lines.append(
            f"| {name} | {v['weighted_mean']:.4f} | {v['uniform_mean']:.4f} | "
            + " | ".join(f"{v['per_cell_mean'][c]:.3f}" for c in CELLS)
            + f" | {v['study_status']} |"
        )
    bad = a.get("evaluation_cell_problems") or []
    if bad:
        lines += [
            "",
            f"## Evaluation cells not scored ({len(bad)}; each voids the contrasts that read it)",
            "",
        ] + [f"- parent {b['parent']} {b['cell']}: {b['reason']}" for b in bad]
    h = a["headroom"]

    def _f(x) -> str:
        return "-" if x is None else f"{x:.4f}"

    lines += [
        "",
        (
            "## Headroom (descriptive, in-sample; not a bound on any contrast; study_status "
            f"{h['study_status']})"
        ),
        "",
        (
            f"{lab}, {h.get('parents', 0)} parents with all eight cells scored: oracle "
            f"{_f(h['oracle'])}; information-optimal {_f(h['information_optimal'])}; age-blind "
            f"{_f(h['age_blind'])}; message-blind {_f(h['message_blind'])}. Each is the best "
            "focal action chosen with hindsight on these same rows (salt 0) at that level of "
            "information. These are in-sample descriptions: they bound no contrast, in this "
            "population or the held-out one, and contrasts 2 and 3 compare two learned policies, "
            "which no information level bounds."
        ),
    ]
    lines += ["", "## Validity and coverage", ""] + [
        f"- {k}: {v}" for k, v in a["validity"].items()
    ]
    lines += [f"- coverage: {json.dumps(a['coverage'], sort_keys=True)}"]
    chk = a.get("check8_learner") or {}
    if chk:
        lines += [
            (
                f"- learner pass of check 8: {chk.get('status')} (pairs {chk.get('pairs')}, "
                f"negative control caught {chk.get('negative_control', {}).get('caught')} of "
                f"{chk.get('negative_control', {}).get('pairs')}, discrepancies "
                f"{chk.get('discrepancy_count')})"
            )
        ]
    lines += [
        "",
        "## R*age (development, simulated)",
        "",
        "| Spec | Weighted | Uniform | Focal choices differing from R* | study_status |",
        "|---|---|---|---|---|",
    ]
    for spec, v in a["rstar_age"]["grid"].items():
        lines.append(
            f"| {spec} | {v['weighted_mean']:.4f} | {v['uniform_mean']:.4f} | "
            f"{v['focal_choices_differing_from_rstar']} | {st} |"
        )
    lines.append(
        f"| R* `{a['rstar_age']['rstar']}` | {a['rstar_age']['rstar_weighted_mean']:.4f} | "
        f"{a['rstar_age']['rstar_uniform_mean']:.4f} | 0 | {st} |"
    )
    lines += ["", f"## Per training seed (study_status {st})", ""] + [
        f"- {k}: {v}" for k, v in a["per_seed"].items()
    ]
    protected = withholds_f_detail(a.get("training_corpus"))
    lines += ["", f"## Thresholds (development decisions, study_status {st})", ""] + [
        f"- {t}: std_max={v['std_max']}, margin_min={v['margin_min']}, trouble_max={v['trouble_max']}"
        + (
            ""
            if protected
            else f" (validation mean {v['mean_share']:.4f}, fallback {v['fallback_rate']:.3f}, "
            f"violations {v['violations']})"
        )
        for t, v in a["thresholds"].items()
    ]
    if protected:
        lines += ["", withheld_text()]
    lines += [
        "",
        "## Measured cost",
        "",
        "```",
        # An analysis written before the host name was dropped still holds it: never rendered.
        json.dumps({k: v for k, v in a["timings_measured"].items() if k != "host"}, indent=1),
        "```",
        "",
    ]
    if a.get("projection"):
        lines += [
            "## Projected cost of the full run (projection from measured costs)",
            "",
            "```",
            json.dumps(a["projection"], indent=1),
            "```",
            "",
        ]
    return "\n".join(lines)


# ----- the command ------------------------------------------------------------------------


def _split_parents(split: str, n: int | None) -> list[int]:
    reg = registry.load()
    ns = "judgment_dev" if split == "dev" else "judgment_eval"
    ps = [int(x) for x in registry.expand(reg, ns)]
    if n is not None:
        if split == "eval" and n not in TIERS:
            raise Refused(f"eval tiers are {TIERS}, not {n}")
        ps = ps[:n]
    return ps


def _training_record(splits: Mapping[str, Any]) -> dict:
    return {
        s: {
            "decisions": len(fs),
            "example_ids_sha256": fs.ids_sha256(),
            "decision_keys_sha256": fs.keys_sha256(),
            "rows_by_stratum": dict(sorted(Counter(fs.strata).items())),
        }
        for s, fs in sorted(splits.items())
    }


def _private_splits(args, binary, threads, out, rstar, rstar_age, timings) -> tuple:
    """The development pilot's private demonstrations, partitioned by F's assignment."""
    from oal.program import c_corpus

    plan, source = demonstration_partition(args.split, args.demo_parents)
    demo_parents = plan["train"] + plan["dev"]
    t0 = time.perf_counter()
    rows, st = run_rows(
        binary,
        [(p, demo_cell(p)) for p in demo_parents],
        DEMO_SALTS,
        threads,
        out / "demo_rows.jsonl",
        rule_specs(rstar_age),
        rstar=rstar,
        invocation=timings.get("invocation"),
    )
    rejected = [r for r in rows if "rejected" in r]
    rows = [r for r in rows if "rejected" not in r]
    part_of = {p: s for s in ("train", "dev") for p in plan[s]}
    parts = {s: [r for r in rows if part_of[int(r["parent"])] == s] for s in ("train", "dev")}
    timings["demonstrations"] = {
        **st,
        "stage_wall_s": time.perf_counter() - t0,
        "rejected": len(rejected),
    }
    k_eff = k_effective(rows)
    if k_eff["with_distinct_continuations"] == 0:
        raise Blocked("k_effective = 1 on every demonstration: the four-continuation design fails")
    rules = {"rstar": rstar, "rstar_age": rstar_age}
    splits = {s: c_corpus.from_judgment_rows(parts[s], s, rules) for s in ("train", "dev")}
    corpus = private_corpus(
        len(demo_parents),
        {k: len(v) for k, v in parts.items()},
        source,
        sealed=len(plan[SEALED]),
    )
    lock_source = {
        "source": PRIVATE_SOURCE,
        "demo_rows_sha256": file_sha256(out / "demo_rows.jsonl"),
        "demo_parents": len(demo_parents),
        "demo_source": source,
    }
    demo = {
        "parents": len(demo_parents),
        "rejected": len(rejected),
        "split_sizes": {k: len(v) for k, v in parts.items()},
        "sealed_parents": len(plan[SEALED]),
        "partition": "Experiment F's assignment (f_corpus.assign)",
        "cell_counts": dict(Counter(r["cell"] for r in rows)),
        "salts": list(DEMO_SALTS),
    }
    return splits, corpus, lock_source, k_eff, demo


def _lock_kind(source: Mapping | None) -> str:
    src = (source or {}).get("source")
    if src == PRIVATE_SOURCE:
        return "development pilot (private demonstrations)"
    if src == F_CORPUS_SOURCE:
        return f"Experiment F corpus ({(source or {}).get('profile')} profile)"
    return f"unknown source {src!r}"


def resume_refusal(out: Path, lock: Mapping, source: Mapping, bad: Sequence[str]) -> str:
    """Why a run will not resume from the learner lock in ``out``, and what to do: a lock is
    never rewritten, so the directory has to be archived (moved aside) before a run with other
    inputs can use that output path."""
    out = Path(out)
    was, now = _lock_kind(lock.get("source")), _lock_kind(source)
    what = f"the lock was written by a {was} run; this run reads the {now}" if was != now else ""
    return (
        f"{out / 'learner_lock.json'}: refusing to resume: "
        + "; ".join(bad)
        + (f" ({what})" if what else "")
        + f". A learner lock is never rewritten. Archive the run directory {out} (move it "
        f"aside, for example to {out}.archived) and rerun; nothing in it was changed."
    )


def run(args) -> dict:
    import torch

    from oal.program import c_corpus, c_lock
    from oal.ranker.model import RankerConfig

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    threads = int(args.threads)
    torch.set_num_threads(min(threads, 8))
    # Every measured stage records the invocation that measured it; a stage reused on resume
    # keeps its own (project_cost projects from one invocation's stages only).
    invocation = new_invocation()
    # The machine as the CPU model and the thread count only: no host name (C's report is
    # released).
    timings: dict[str, Any] = {
        "threads": threads,
        "cpu_model": programfreeze.machine().get("cpu_model"),
        "invocation": invocation,
    }
    binary = Path(args.bin)
    if args.split == "eval" and not args.scored:
        raise Refused("held-out evaluation needs --scored (run_c.sh eval)")
    # R* without a default; it must be the rule oal-judgment runs, which refuses any other too.
    frozen = load_frozen_rstar()
    rstar = frozen["rstar"]
    ident = binary_identity(binary, rstar)
    eval_parents = _split_parents(args.split, args.parents)
    # The one program freeze record must hold this binary (eval: an evaluation freeze).
    if args.freeze and not Path(args.freeze).is_file():
        raise Refused(f"{args.freeze}: no program freeze record")
    program_record = json.loads(Path(args.freeze).read_text()) if args.freeze else None
    freeze_problems = program_freeze_problems(program_record, ident, args.split)
    if args.split == "eval" and freeze_problems:
        raise Refused("; ".join(freeze_problems))
    # Ruling A: the evaluation split trains only on F's frozen production full corpus.
    f_dir = Path(args.f_corpus) if args.f_corpus else None
    f_record = f_corpus_record(f_dir)
    if args.split == "eval" and f_record["problems"]:
        raise Refused(
            "the held-out run needs Experiment F's sealed production corpus: "
            + "; ".join(f_record["problems"])
        )
    if args.split == "eval" and args.demo_parents is not None:
        raise Refused("the evaluation split generates no private demonstrations (ruling A)")
    # A lock from a run on other fitting inputs (a development pilot's private demonstrations,
    # or F's exports) can never be resumed: refuse before anything is generated or rewritten,
    # frozen/rstar_age.json included. The full verification follows once the inputs are read.
    early = c_lock.read(out)
    this_source = (
        {"source": F_CORPUS_SOURCE, "profile": f_record.get("profile")}
        if f_dir is not None
        else {"source": PRIVATE_SOURCE}
    )
    if early is not None and (early.get("source") or {}).get("source") != this_source["source"]:
        raise Refused(
            resume_refusal(
                out, early, this_source, ["the lock's fitting inputs are not this run's"]
            )
        )

    if f_dir is not None:
        # F's two exports are opened (verified) before anything is generated, R*age's rows
        # included, so a refusal leaves nothing behind; c_corpus.load reads them in step 2.
        from oal.program import f_export

        for split in f_export.FIT_SPLITS:
            try:
                f_export.open_split(f_dir, split, production=args.split == "eval")
            except f_export.ExportError as e:
                raise Refused(f"Experiment F's exports: F's {split} export: {e}") from e

    # 1. R*age, and the development rows its learner check pairs.
    t0 = time.perf_counter()
    dev_parents = _split_parents("dev", None)
    pair_rows, st = run_rows(
        binary,
        [(p, "all") for p in dev_parents],
        [0],
        threads,
        out / "rstar_age_rows.jsonl",
        rstar=rstar,
        invocation=invocation,
    )
    pair_sha = file_sha256(out / "rstar_age_rows.jsonl")
    pair_bad = eval_cell_problems(pair_rows)
    if pair_bad:
        # R*age is compared, and the learner check paired, on every development parent and cell.
        raise Blocked(
            f"{len(pair_bad)} judgment development parent-cells were rejected or errored (e.g. "
            f"parent {pair_bad[0]['parent']} {pair_bad[0]['cell']}: {pair_bad[0]['reason']}): "
            "R*age and the learner pass of check 8 need all 128 x 8"
        )
    if args.split == "dev":
        comp = age_comparison(pair_rows, rstar)
        frozen_age = freeze_age(comp, pair_sha, ident, Path(args.frozen_age))
    else:
        # A held-out run refuses an R*age refitted with another family, binary or R*, and
        # development rows that do not replay byte for byte.
        frozen_age = load_frozen_age(Path(args.frozen_age), ident, rstar)
        if frozen_age.get("rows_sha256") != pair_sha:
            raise Refused(
                f"{args.frozen_age}: the development rows do not replay byte for byte "
                f"({str(frozen_age.get('rows_sha256'))[:16]} frozen, {pair_sha[:16]} now); "
                "rerun run_c.sh dev and commit the refreeze"
            )
        comp = frozen_age["comparison"]
    rstar_age = frozen_age["rstar_age"]
    rules = {"rstar": rstar, "rstar_age": rstar_age}
    timings["pair_rows"] = {**st, "stage_wall_s": time.perf_counter() - t0}

    # 2. Fitting inputs.
    t0 = time.perf_counter()
    demo_extra: dict = {}
    k_eff: dict = {"decisions": 0, "note": "F's corpus: k_effective is F's integrity check"}
    if f_dir is not None:
        try:
            splits, source = c_corpus.load(f_dir, rules, production=args.split == "eval")
        except c_corpus.CorpusRefused as e:
            raise Refused(f"Experiment F's exports: {e}") from e
        lock_source = source
    else:
        splits, corpus, lock_source, k_eff, demo_extra = _private_splits(
            args, binary, threads, out, rstar, rstar_age, timings
        )
    timings["fitting_inputs"] = {
        "stage_wall_s": time.perf_counter() - t0,
        "invocation": invocation,
    }

    seeds_ = [int(x) for x in str(args.train_seeds).split(",")]
    cfg = RankerConfig(epochs=int(args.epochs), threads=min(threads, 8))
    learner = {
        "model": "oal.ranker.model.RankerEnsemble",
        "config": asdict(cfg) | {"threads": None},
        "torch": torch.__version__,
        "treatments": list(TREATMENTS),
        "seeds": seeds_,
        "members_total": len(TREATMENTS) * len(seeds_) * cfg.members,
        "threshold_grid": [list(g) for g in GRID],
    }
    build_rec = {
        "oal_judgment_sha256": ident["sha256"],
        "family_sha256": ident.get("family_sha256"),
        "program_freeze_fingerprint": (program_record or {}).get("fingerprint"),
    }
    rule_rec = {
        "rstar": rstar,
        "rstar_age": rstar_age,
        "frozen_rstar_sha256": file_sha256(FROZEN_RSTAR),
        "frozen_rstar_age_rows_sha256": frozen_age.get("rows_sha256"),
        "fallback": "the age rule on the judgment stratum, the base rule elsewhere, each on the "
        "view's projected record",
    }
    training = _training_record(splits)

    # 3-5. Fit, select, check and lock, or resume from the lock.
    lock = c_lock.read(out)
    fit_cost_path = out / "fit_cost.json"
    if lock is not None:
        bad = c_lock.verify(
            out,
            lock,
            source=lock_source,
            rules=rule_rec,
            build=build_rec,
            learner=learner,
            training=training,
        )
        if bad:
            raise Refused(resume_refusal(out, lock, lock_source, bad))
        models = c_lock.load_models(out, lock)
        thresholds, tables, check = locked_choices(lock)
        fit_cost = json.loads(fit_cost_path.read_text()) if fit_cost_path.exists() else {}
        timings.update(fit_cost)
        timings["resumed_from_lock"] = True
    else:
        if (out / "eval_rows.jsonl").exists():
            raise Refused(
                f"{out}: evaluation rows exist without a learner lock; a run never fits after "
                "its evaluation (use a fresh output directory)"
            )
        t0 = time.perf_counter()
        with owner_only(f_dir is not None):
            models, model_files, per_model = fit_rankers(
                out,
                splits["train"],
                {"source": c_lock.sha(lock_source), "training": training["train"]},
                cfg,
                seeds_,
                invocation=invocation,
            )
        origins = sorted({str(m.get("invocation")) for m in per_model})
        fit_cost = {
            "training": {
                "stage_wall_s": time.perf_counter() - t0,
                "models": per_model,
                "epochs": cfg.epochs,
                "decisions": len(splits["train"]),
                "invocation": origins[0] if len(origins) == 1 else None,
                "invocations": origins,
            }
        }
        t0 = time.perf_counter()
        thresholds, tables = {}, {}
        for t in TREATMENTS:
            tables[t] = threshold_table(models[t], splits["dev"], t)
        blocked = {}
        for t in TREATMENTS:
            try:
                thresholds[t] = choose_threshold(tables[t])
            except Blocked as e:
                blocked[t] = str(e)
        fit_cost["thresholds"] = {
            "stage_wall_s": time.perf_counter() - t0,
            "decisions": len(splits["dev"]),
            "invocation": invocation,
        }
        if blocked:
            with owner_only(f_dir is not None):
                (out / "blocked.json").write_text(
                    json.dumps({"blocked": blocked, "selection_tables": tables}, indent=1) + "\n"
                )
            hold_back(out, f_dir is not None)
            raise Blocked("; ".join(f"{t}: {m}" for t, m in blocked.items()))
        t0 = time.perf_counter()
        check = c_lock.learner_check8(models, thresholds, pair_rows, rstar_age)
        fit_cost["check8_learner"] = {
            "stage_wall_s": time.perf_counter() - t0,
            "invocation": invocation,
        }
        with owner_only(f_dir is not None):
            (out / "check8_learner.json").write_text(json.dumps(check, indent=1) + "\n")
        hold_back(out, f_dir is not None)
        if check["status"] != "pass":
            raise Blocked(
                f"the learner pass of check 8 failed ({check['discrepancy_count']} "
                "discrepancies, see check8_learner.json): no lock, no evaluation"
            )
        feat = int(next(iter(models["full"].values())).features) if models["full"] else None
        locked_models = {}
        for m in per_model:
            name = f"ranker_{m['treatment']}_s{m['seed']}"
            path = model_files[name]
            locked_models[name] = {
                "path": str(Path(path).relative_to(out)),
                "sha256": file_sha256(path),
                "weights_sha256": c_lock.weights_sha256(models[m["treatment"]][m["seed"]]),
                "treatment": m["treatment"],
                "seed": int(m["seed"]),
            }
        lock = c_lock.build(
            profile=args.split,
            source=lock_source,
            training=training,
            rules=rule_rec,
            build=build_rec,
            learner=learner,
            preprocessing=c_corpus.preprocessing_record(feat),
            models=locked_models,
            thresholds=thresholds,
            tables=tables,
            selection_rule=SELECTION_RULE,
            check8=check,
        )
        with owner_only(f_dir is not None):
            c_lock.write(out, lock)
        hold_back(out, f_dir is not None)
        # From here on the run reads its choices as the lock holds them, exactly as a run
        # resumed from this lock does, so both write the same analysis bytes.
        lock = c_lock.read(out)
        thresholds, tables, check = locked_choices(lock)
        write_atomic(fit_cost_path, json.dumps(fit_cost, indent=1) + "\n")
        timings.update(fit_cost)
        timings["resumed_from_lock"] = False
    lock_sha = lock["lock_sha256"]
    if f_dir is not None:
        corpus = f_corpus_provenance(lock_source, lock_sha)
    status = study_status(args.split, len(eval_parents), corpus)

    manifest = run_manifest(args.split, status, ident, frozen_age, corpus, out, lock)
    manifest["program_freeze"] = {
        "path": args.freeze,
        "fingerprint": (program_record or {}).get("fingerprint"),
        "mode": (program_record or {}).get("mode"),
        "problems": freeze_problems,
    }
    manifest["f_corpus"] = f_record
    write_manifest(out, manifest)

    # 6. Evaluation: only after the lock verifies, and bound to it.
    if c_lock.problems(c_lock.read(out)) or c_lock.read(out)["lock_sha256"] != lock_sha:
        raise Refused("the learner lock does not verify: no evaluation cell is generated")
    t0 = time.perf_counter()
    eval_rows, st = run_rows(
        binary,
        [(p, "all") for p in eval_parents],
        [0],
        threads,
        out / "eval_rows.jsonl",
        rule_specs(rstar_age),
        rstar=rstar,
        bound={"learner_lock_sha256": lock_sha},
        invocation=invocation,
    )
    # A rejected or errored parent-cell is recorded and voids the contrasts that read it; the
    # analysis is still published with every such cell and its reason (ruling D).
    bad_cells = eval_cell_problems(eval_rows)
    bad_set = {(b["parent"], b["cell"]) for b in bad_cells}
    scored_rows = [r for r in eval_rows if (int(r["parent"]), r["cell"]) not in bad_set]
    specs = {
        "local_only": "local_only",
        "static_split": "static_split",
        "greedy_pull": "greedy_pull",
        "rstar_age": rstar_age,
        "earliest_delivery": "earliest_delivery",
        "resource_aware": frozen["resource_aware"],
        REFERENCE_POLICY: rstar,
    }
    prows = (
        evaluate_rules(scored_rows, specs)
        + evaluate_rankers(scored_rows, models, thresholds, rstar_age)
        if scored_rows
        else []
    )
    prows = [replace(p, study_status=status) for p in prows]
    timings["evaluation"] = {
        **st,
        "stage_wall_s": time.perf_counter() - t0,
        "policy_outcomes": len([p for p in prows if p.policy != REFERENCE_POLICY]),
    }
    (out / "policy_rows.jsonl").write_text("".join(json.dumps(asdict(p)) + "\n" for p in prows))

    # 7. Analysis.
    t0 = time.perf_counter()
    extra = {
        "rstar_age": comp,
        "rstar_age_frozen": rstar_age,
        "learner_lock": {"path": c_lock.LOCK_FILE, "lock_sha256": lock_sha},
        "check8_learner": check,
        "threshold_tables": tables,
        "train_seeds": seeds_,
        "epochs": cfg.epochs,
        "eval_rows_sha256": file_sha256(out / "eval_rows.jsonl"),
    }
    if demo_extra:
        extra["demonstrations"] = demo_extra
    manifest["evaluation"] = {
        "eval_rows_sha256": extra["eval_rows_sha256"],
        "policy_rows_sha256": file_sha256(out / "policy_rows.jsonl"),
        "parents": len(eval_parents),
        "rejected_or_errored_cells": len(bad_cells),
        "learner_lock_sha256": lock_sha,
    }
    write_manifest(out, manifest)
    extra["manifest"] = manifest
    a = analyse(
        eval_rows,
        prows,
        args.split,
        "rstar_age",
        models,
        thresholds,
        splits["dev"],
        k_eff,
        timings,
        extra,
        corpus,
        seeds=seeds_,
        lock_verified=True,
        registered_parents=eval_parents,
    )
    if a["study_status"] != status:
        raise RuntimeError(f"study_status {a['study_status']} != {status}")
    a["timings_measured"]["analysis_wall_s"] = time.perf_counter() - t0
    a["projection"] = project_cost(a["timings_measured"])
    with owner_only(withholds_f_detail(corpus)):
        (out / "analysis.json").write_text(json.dumps(a, indent=1, default=_json_default) + "\n")
    (out / "report.md").write_text(render(a))
    hold_back(out, withholds_f_detail(corpus))
    return a


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def thresholds_sha256(thresholds: Mapping[str, Mapping]) -> str:
    """sha256 of the chosen triples, canonical JSON (treatment -> [std_max, margin_min,
    trouble_max])."""
    triples = {
        t: [v["std_max"], v["margin_min"], v["trouble_max"]] for t, v in sorted(thresholds.items())
    }
    return hashlib.sha256(json.dumps(triples, sort_keys=True).encode()).hexdigest()


def run_manifest(
    split: str,
    status: str,
    identity: Mapping,
    frozen_age: Mapping,
    corpus: Mapping,
    out: Path,
    lock: Mapping,
) -> dict:
    """The run manifest (``manifest.json``): what was scored and with what. Written after the
    learner lock and before any evaluation row exists, then completed with the evaluation rows'
    hashes."""

    def rel(p: Path) -> str:
        try:
            return str(Path(p).resolve().relative_to(REPO))
        except ValueError:
            return str(p)

    dirty = _git("status", "--porcelain")
    return {
        "schema": MANIFEST_SCHEMA,
        "protocol": "OAL-CPU-01 section 4 under rulings A and D",
        "split": split,
        "study_status": status,
        "evidence": "simulated",
        "git_revision": _git("rev-parse", "HEAD"),
        "work_tree_clean": None if dirty is None else not dirty,
        "binary": dict(identity),
        "frozen_rstar": {
            "path": rel(FROZEN_RSTAR),
            "sha256": file_sha256(FROZEN_RSTAR),
            "rstar": identity["rstar"],
        },
        "frozen_rstar_age": {
            "rstar_age": frozen_age["rstar_age"],
            "rows_sha256": frozen_age.get("rows_sha256"),
            "family_digest": frozen_age.get("family_digest"),
            "binary_sha256": (frozen_age.get("binary") or {}).get("sha256"),
        },
        "training_corpus": dict(corpus),
        "learner_lock": {
            "path": str((Path(out) / "learner_lock.json").relative_to(out)),
            "sha256": file_sha256(Path(out) / "learner_lock.json"),
            "lock_sha256": lock["lock_sha256"],
        },
        "models": {
            k: {"path": v["path"], "sha256": v["sha256"]} for k, v in lock["models"].items()
        },
        "thresholds": dict(lock["thresholds"]),
        "thresholds_sha256": lock["thresholds_sha256"],
        "selection_tables_sha256": lock["selection_tables_sha256"],
        "preprocessing_sha256": lock["preprocessing_sha256"],
    }


def locked_choices(lock: Mapping) -> tuple[dict, dict, dict]:
    """The thresholds (each view's chosen row of its selection table), the selection tables
    and the learner pass of check 8, as the learner lock holds them. A fresh run reads them
    back from the lock it has just written, as a run resumed from that lock does, so the two
    write the same analysis, manifest and report bytes (the lock's JSON orders keys)."""
    thresholds = {t: dict(lock["thresholds"][t]) for t in TREATMENTS}
    for t in TREATMENTS:
        chosen = [
            r
            for r in lock["selection_tables"][t]
            if [r["std_max"], r["margin_min"], r["trouble_max"]]
            == [thresholds[t][k] for k in ("std_max", "margin_min", "trouble_max")]
        ]
        thresholds[t] = chosen[0]
    return thresholds, lock["selection_tables"], lock["check8_learner"]


def write_manifest(out: Path, manifest: Mapping) -> Path:
    path = Path(out) / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1, default=_json_default) + "\n")
    return path


def project_cost(t: Mapping) -> dict:
    """Projected wall time of the full run (ruling G) from this run's measurements, at the real
    counts: the 3,584 training and 768 development decisions, 27 members at 60 epochs, the 128 x
    8 development pair cells and 1,024 evaluation parents x 8 cells. Two parts are kept apart:

    - **fixed serial** work, which neither more threads nor fewer evaluation parents shorten:
      fitting (measured seconds per decision-epoch of one three-member model, times 3,584 x 60 x
      9 models), threshold selection (measured seconds per development decision, times 768), the
      learner check and the analysis (measured, not scaled);
    - **parallel** episode runs: the development pair cells once, and the runs per evaluation
      parent, at the measured CPU seconds per run.

    F's corpus is charged to F, never to C. :func:`projected_wall_s` gives any tier from it; the
    run plan sizes C with the same function. Labelled a projection.

    Every stage it adds must have been measured in one invocation (:func:`stage_invocations`):
    after a resume that reused a stage measured in another invocation (other load, other
    host), or a stage that records no invocation, there is no projection, only the stages'
    origins and the reason."""
    origins = stage_invocations(t)
    ids = set(origins.values())
    if len(ids) != 1 or None in ids:
        return {
            "label": "no projection: the measured stages do not come from one invocation",
            "invocations": origins,
            "reason": "a stage reused from another invocation, or measured without an "
            "invocation id, carries that invocation's time and host load; C projects from "
            "the stages of one invocation only",
        }
    ev = t["evaluation"]
    pr = t.get("pair_rows") or {}
    cpu_per_episode = (
        ev["wall_s"] * ev["threads"] + pr.get("wall_s", 0.0) * pr.get("threads", 0)
    ) / max(1, ev["episode_runs"] + pr.get("episode_runs", 0))
    runs_per_eval_row = ev["episode_runs"] / max(1, ev["rows"])
    fixed_runs = DEV_PAIR_PARENTS * len(CELLS) * runs_per_eval_row
    per_parent_runs = len(CELLS) * runs_per_eval_row
    tr = t.get("training") or {}
    models = tr.get("models") or []
    per_decision_epoch = sum(m["wall_s"] for m in models) / max(
        1, sum(m["decisions"] * m.get("epochs", tr.get("epochs", 60)) for m in models)
    )
    n_models = len(TREATMENTS) * len(TRAIN_SEEDS)
    fit_s = n_models * per_decision_epoch * REGISTERED_TRAINING_DECISIONS * 60
    th = t.get("thresholds") or {}
    validation_s = (
        th.get("stage_wall_s", 0.0)
        / max(1, th.get("decisions", 0))
        * REGISTERED_VALIDATION_DECISIONS
        if th.get("decisions")
        else 0.0
    )
    check_s = (t.get("check8_learner") or {}).get("stage_wall_s", 0.0)
    analysis_s = t.get("analysis_wall_s", 0.0)
    out = {
        "label": "projection from measured costs (development)",
        "invocation": next(iter(ids)),
        "counts": {
            "training_decisions": REGISTERED_TRAINING_DECISIONS,
            "validation_decisions": REGISTERED_VALIDATION_DECISIONS,
            "models": n_models,
            "members": n_models * 3,
            "epochs": 60,
            "development_pair_cells": DEV_PAIR_PARENTS * len(CELLS),
            "evaluation_cells": FULL_EVAL_PARENTS * len(CELLS),
            "policy_outcomes": FULL_EVAL_PARENTS * len(CELLS) * 15,
        },
        "episode_runs_full": int(fixed_runs + FULL_EVAL_PARENTS * per_parent_runs),
        "episode_runs_fixed": fixed_runs,
        "episode_runs_per_eval_parent": per_parent_runs,
        "cpu_s_per_episode": cpu_per_episode,
        "fixed_serial": {
            "fit_s": fit_s,
            "validation_s": validation_s,
            "learner_check_s": check_s,
            "analysis_s": analysis_s,
        },
        "fixed_serial_s": fit_s + validation_s + check_s + analysis_s,
        "training_s_full_serial": fit_s,
        "python_s_full": validation_s + check_s + analysis_s,
    }
    for th_ in (8, 20):
        out[f"wall_s_at_{th_}_threads"] = projected_wall_s(out, FULL_EVAL_PARENTS, th_)
    out["notes"] = (
        "policy outcomes (1,024 x 8 x 15 = 122,880) are served by the distinct focal-action runs "
        "and counted separately from them; serial work is never divided by threads nor scaled "
        "by evaluation parents; F's labelling is charged once, to F"
    )
    return out


def stage_invocations(t: Mapping) -> dict[str, str | None]:
    """The invocation that measured each stage :func:`project_cost` adds: the evaluation and
    development pair episode runs, every trained model, threshold selection, the learner check
    and the analysis (the invocation that writes it). None where a stage records none or is
    missing."""
    out: dict[str, str | None] = {"analysis": t.get("invocation")}
    for name in ("evaluation", "pair_rows", "thresholds", "check8_learner"):
        st = t.get(name)
        out[name] = st.get("invocation") if isinstance(st, Mapping) else None
    models = (t.get("training") or {}).get("models") or []
    if not models:
        out["training"] = None
    for m in models:
        out[f"model {m.get('treatment')} s{m.get('seed')}"] = m.get("invocation")
    return out


def projected_wall_s(p: Mapping, parents: int, threads: int) -> float:
    """Projected wall seconds of a C run on ``parents`` held-out parents at ``threads`` threads
    from a :func:`project_cost` projection: every episode run in parallel (the fixed development
    pair runs plus the runs per held-out parent), then the fixed serial part, which does not
    speed up with more threads and does not shrink with fewer parents."""
    runs = p["episode_runs_fixed"] + parents * p["episode_runs_per_eval_parent"]
    sim = runs * p["cpu_s_per_episode"] / max(1, threads)
    serial = p.get("fixed_serial_s")
    if serial is None:
        serial = p["training_s_full_serial"] + p.get("python_s_full", 0.0)
    return sim + serial


# ----- C's answers for F's sealed examples --------------------------------------------------

# The view F scores: the full section-4 ranker (amendments-experiment-f.md, "Use the full §4
# ranker"), its locked models and threshold triple, with the full record's fallback.
ANSWER_TREATMENT = "full"
TRIPLE_KEYS = ("std_max", "margin_min", "trouble_max")


def locked_answerer(
    c_run: Path,
    f_run: Path,
    cfg: Mapping,
    *,
    lock_path: Path | None = None,
    build: Mapping | None = None,
) -> dict:
    """Everything the answers need, verified before F is unsealed: C's intact learner lock in
    ``c_run``; F's model lock whose ``c_ranker`` entry is the one recomputed from that learner
    lock (``c_lock.contender``) and whose ``c_ranker_source`` names this very file; the native
    module that made F's corpus (``build``: default this process's); the locked full-view
    checkpoints (file and weights hashes), their seeds equal to the declared ones; the
    locked threshold triple; the preprocessing the lock holds; and F's stored rows and tensors
    with the hashes the freeze record holds. Raises :class:`Refused`."""
    from oal.program import c_corpus, c_lock, f_export, f_seal
    from oal.program import f_corpus as F

    c_run, f_run = Path(c_run), Path(f_run)
    try:
        learner = c_lock.read(c_run)
    except c_lock.LockRefused as e:
        raise Refused(str(e)) from e
    if learner is None:
        raise Refused(f"{c_run}: no {c_lock.LOCK_FILE} (C's learner lock)")
    bad = c_lock.problems(learner)
    if bad:
        raise Refused("C's learner lock: " + "; ".join(bad))
    entry = c_lock.contender(learner)
    lock_path = Path(lock_path) if lock_path else f_run / f_seal.LOCK_FILE
    try:
        model_lock = json.loads(lock_path.read_text())
        freeze = json.loads((f_run / "freeze.json").read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise Refused(f"F's model lock or freeze record unreadable: {e}") from e
    if not isinstance(model_lock, dict) or not isinstance(freeze, dict):
        raise Refused("F's model lock and freeze record must be JSON objects")
    held = (model_lock.get("contenders") or {}).get(f_seal.C_CONTENDER)
    if not isinstance(held, dict) or held.get("status") != "locked":
        raise Refused(f"F's model lock holds no locked {f_seal.C_CONTENDER}")
    if c_lock.canonical(held) != c_lock.canonical(entry):
        raise Refused(
            f"F's model lock's {f_seal.C_CONTENDER} entry is not the one C's learner lock in "
            f"{c_run} gives"
        )
    src = model_lock.get("c_ranker_source") or {}
    if src.get("learner_lock_file_sha256") != c_lock.file_sha256(c_run / c_lock.LOCK_FILE):
        raise Refused(f"{c_run / c_lock.LOCK_FILE} is not the learner lock F's model lock names")
    source = learner.get("source") or {}
    if source.get("freeze_sha256") != file_sha256(f_run / "freeze.json") or source.get(
        "sealed_commitment"
    ) != (freeze.get("sealed") or {}).get("commitment"):
        raise Refused("C's learner lock was not fitted on this F corpus's freeze")
    native = freeze.get("native") or {}
    build = f_export.current_build() if build is None else build
    if build is None or build.get("module_sha256") != native.get("module_sha256"):
        raise Refused("the native module differs from the one that made F's corpus")
    prep = learner.get("preprocessing") or {}
    if c_lock.canonical(c_corpus.preprocessing_record(prep.get("feature_dim"))) != (
        c_lock.canonical(prep)
    ):
        raise Refused(
            "the projection, encoding or features this build gives are not the preprocessing "
            "C's learner lock holds"
        )
    try:
        models = c_lock.load_models(c_run, learner)
    except (c_lock.LockRefused, OSError) as e:
        raise Refused(f"C's locked checkpoints: {e}") from e
    seeds = sorted((models.get(ANSWER_TREATMENT) or {}).keys())
    if seeds != list(entry["seeds"]):
        raise Refused(
            f"the locked {ANSWER_TREATMENT} models have seeds {seeds}, not the declared seed "
            f"set {entry['seeds']}"
        )
    th = learner["thresholds"].get(ANSWER_TREATMENT) or {}
    if set(th) != set(TRIPLE_KEYS):
        raise Refused(f"the learner lock holds no {ANSWER_TREATMENT} threshold triple")
    rules = learner.get("rules") or {}
    if not rules.get("rstar") or not rules.get("rstar_age"):
        raise Refused("the learner lock names no fallback rules")
    inputs = freeze.get("inputs") or {}
    if file_sha256(f_run / "rows.jsonl") != inputs.get("rows_sha256"):
        raise Refused("rows.jsonl is not the rows the freeze record holds")
    with np.load(f_run / "tensors.npz") as z:
        tensors = {k: z[k] for k in z.files}
    if F.arrays_sha256(tensors) != inputs.get("tensors_sha256"):
        raise Refused("tensors.npz is not the tensors the freeze record holds")
    return {
        "learner": learner,
        "entry": entry,
        "models": models[ANSWER_TREATMENT],
        "triple": tuple(float(th[k]) for k in TRIPLE_KEYS),
        "rules": {"rstar": rules["rstar"], "rstar_age": rules["rstar_age"]},
        "seeds": seeds,
        "tensors": tensors,
        "lock_path": lock_path,
        "cfg": cfg,
    }


def split_answers(
    rows: Sequence[Mapping],
    tensors: Mapping[str, np.ndarray],
    split: str,
    rules: Mapping[str, str],
    models: Mapping[int, Any],
    triple,
) -> list[dict]:
    """The locked full ranker's answer for every row of one split and every seed: the views,
    tensors and fallback are built by :func:`oal.program.c_corpus.from_export`, the function C
    fits and selects its thresholds with, and the choice is :func:`ranker_act_blocks`, C's own
    decision. ``rows`` and ``tensors`` are row-aligned; the answer is the chosen candidate's
    menu ID."""
    from oal.program import c_corpus, f_export
    from oal.qwen.dataset import example_id

    ids = [example_id(r) for r in rows]
    export = f_export.Export(split, list(rows), dict(tensors), None, {"example_ids": ids}, {})
    try:
        fs = c_corpus.from_export(export, rules)
    except c_corpus.CorpusRefused as e:
        raise Blocked(f"the {split} rows are not C's inputs: {e}") from e
    out = []
    at = np.arange(len(fs))
    for seed, ens in sorted(models.items()):
        act = ranker_act_blocks(
            ens, fs.views[ANSWER_TREATMENT], fs.fallback[ANSWER_TREATMENT], triple
        )
        ch = act["choices"]
        if len(fs) and not fs.forked[at, ch].all():
            raise Blocked(f"{split} seed {seed}: a choice outside the forked menu")
        for i, c in enumerate(ch):
            cand = rows[i]["local"]["candidates"][int(c)]
            out.append({"example_id": ids[i], "answer": int(cand["id"]), "seed": int(seed)})
    return out


def sealed_answers(a: Mapping, f_run: Path) -> list[dict]:
    """The answers for every sealed (offline test and holdout) row of ``f_run``, read only after
    the unsealing. One per example and declared seed, in row order then seed order."""
    from oal.program import f_corpus as F
    from oal.qwen.dataset import example_id

    rows = F.read_jsonl(Path(f_run) / "rows.jsonl")
    tens = a["tensors"]
    if any(len(v) != len(rows) for v in tens.values()):
        raise Blocked("rows.jsonl and tensors.npz are not row-aligned")
    by_split: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        s = r["fork"]["audit"]["split"]
        if s == "test" or s.startswith("holdout-"):
            by_split[s].append(i)
    if not by_split.get("test"):
        raise Blocked("the corpus holds no offline test rows")
    out = []
    for split in sorted(by_split, key=lambda s: (s != "test", s)):
        idx = np.asarray(by_split[split])
        out += split_answers(
            [rows[i] for i in idx],
            {k: v[idx] for k, v in tens.items()},
            split,
            a["rules"],
            a["models"],
            a["triple"],
        )
    pos = {example_id(r): i for i, r in enumerate(rows)}
    return sorted(out, key=lambda r: (pos[r["example_id"]], r["seed"]))


def write_answers(path: Path, answers: Sequence[Mapping]) -> str:
    """Write the answers file (owner-only) once; an existing file must be byte-identical.
    Returns its SHA-256."""
    from oal.program import f_seal

    path = Path(path)
    text = "".join(json.dumps(dict(r), sort_keys=True) + "\n" for r in answers)
    if path.exists():
        if path.read_text() != text:
            raise Refused(f"{path} exists and differs: answers are written once")
        return file_sha256(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)
    f_seal.restrict(path)
    return file_sha256(path)


def answers_command(
    c_run: Path,
    f_run: Path,
    out: Path,
    cfg: Mapping,
    *,
    lock_path: Path | None = None,
    build: Mapping | None = None,
) -> dict:
    """Verify everything (:func:`locked_answerer`), unseal F through its logged unsealing, then
    write the locked ranker's answers for F's sealed examples. Raises :class:`Refused` before
    the unsealing, :class:`Blocked` after it."""
    from oal.program import f_seal

    out = Path(out)
    if out.exists() and out.is_dir():
        raise Refused(f"{out} is a directory")
    a = locked_answerer(c_run, f_run, cfg, lock_path=lock_path, build=build)
    try:
        f_seal.unseal(
            f_run,
            dict(cfg),
            command="answers",
            lock_path=lock_path,
            model=f_seal.C_CONTENDER,
            detail={"learner_lock_sha256": a["learner"]["lock_sha256"]},
        )
    except f_seal.SealError as e:
        raise Refused(str(e)) from e
    answers = sealed_answers(a, f_run)
    sha = write_answers(out, answers)
    return {"answers": str(out), "sha256": sha, "model": f_seal.C_CONTENDER, "seeds": a["seeds"]}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def _refuse(message: str, code: int) -> int:
    """A refusal (:data:`EXIT_REFUSED`) or a blocking check (:data:`EXIT_BLOCKED`): the reason on
    stderr and the program's exit code, never ``SystemExit(str)`` (which exits 1, an
    infrastructure failure the launcher would retry)."""
    import sys

    print(message, file=sys.stderr)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="oal.program.c_judgment", description=__doc__.split("\n\n")[0]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the whole experiment on one split")
    r.add_argument("--split", choices=("dev", "eval"), required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--bin", required=True, help="the oal-judgment binary")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument(
        "--parents", type=int, default=None, help="evaluation parents (dev: first N; eval: a tier)"
    )
    r.add_argument(
        "--demo-parents",
        type=int,
        default=None,
        help=f"development pilot only: first N of the {DEV_DEMO_NAMESPACE} namespace "
        "(default all); never with --f-corpus",
    )
    r.add_argument("--train-seeds", default=",".join(str(s) for s in TRAIN_SEEDS))
    r.add_argument("--epochs", type=int, default=60)
    r.add_argument("--frozen-age", default=str(FROZEN_AGE))
    r.add_argument("--scored", action="store_true", help="held-out evaluation (run_c.sh eval)")
    r.add_argument("--freeze", help="the program freeze record (run_c.sh: PROGRAM_FREEZE_RECORD)")
    r.add_argument(
        "--f-corpus",
        help="Experiment F's corpus directory (eval: required, production full tier; dev: a "
        "development corpus to rehearse the F-to-C handoff on)",
    )
    k = sub.add_parser("contender", help="C's entry for F's model lock, from a learner lock")
    k.add_argument("dir", help="a C run directory holding learner_lock.json")
    w = sub.add_parser(
        "answers",
        help="after F's model lock, through its logged unsealing: the locked ranker's answers "
        "for F's sealed test and holdout examples (scored by f_score score --model c_ranker)",
    )
    w.add_argument("c_run", help="C's run directory holding the learner lock F's lock names")
    w.add_argument("f_run", help="F's frozen corpus directory holding model_lock.json")
    w.add_argument("--out", required=True, help="the answers file (JSONL), written once")
    w.add_argument("--lock", default=None, help="F's model lock (default F_RUN/model_lock.json)")
    w.add_argument(
        "--config",
        default=None,
        help="F's configuration; must be the one the corpus was frozen with (default "
        "f_corpus.toml)",
    )
    args = ap.parse_args(argv)
    if args.cmd == "answers":
        from oal.program import f_corpus as F

        try:
            fcfg = F.load_config(Path(args.config)) if args.config else F.load_config()
        except (ValueError, KeyError, OSError) as e:
            return _refuse(f"c_judgment refused: F's configuration: {e}", EXIT_REFUSED)
        try:
            doc = answers_command(
                Path(args.c_run),
                Path(args.f_run),
                Path(args.out),
                fcfg,
                lock_path=Path(args.lock) if args.lock else None,
            )
        except Blocked as e:
            return _refuse(f"c_judgment blocked: {e}", EXIT_BLOCKED)
        except Refused as e:
            return _refuse(f"c_judgment refused: {e}", EXIT_REFUSED)
        print(json.dumps(doc, indent=1))
        return 0
    if args.cmd == "contender":
        from oal.program import c_lock

        try:
            doc = c_lock.read(Path(args.dir))
            if doc is None:
                raise c_lock.LockRefused(f"{args.dir}: no {c_lock.LOCK_FILE}")
            print(json.dumps({"c_ranker": c_lock.contender(doc)}, indent=1, sort_keys=True))
        except c_lock.LockRefused as e:
            return _refuse(f"c_judgment refused: {e}", EXIT_REFUSED)
        return 0
    if args.split == "eval" and (
        args.demo_parents is not None
        or args.epochs != 60
        or args.train_seeds != ",".join(map(str, TRAIN_SEEDS))
    ):
        return _refuse(
            "c_judgment refused: the held-out run uses the registered training seeds "
            "(2101-2103) and 60 epochs, and trains only on Experiment F's frozen corpus: no "
            "private demonstration set (ruling A)",
            EXIT_REFUSED,
        )
    if args.f_corpus and args.demo_parents is not None:
        return _refuse(
            "c_judgment refused: --demo-parents is the development pilot's; F's corpus fixes "
            "the inputs",
            EXIT_REFUSED,
        )
    os.environ.setdefault("OMP_NUM_THREADS", str(min(args.threads, 8)))
    from oal.program import c_lock

    try:
        a = run(args)
    except Blocked as e:
        return _refuse(f"c_judgment blocked: {e}", EXIT_BLOCKED)
    except (Refused, c_lock.LockRefused) as e:
        return _refuse(f"c_judgment refused: {e}", EXIT_REFUSED)
    print(
        json.dumps(
            {
                "verdict": a["verdict"],
                "study_status": a["study_status"],
                "contrasts": a["contrasts"],
                "out": str(args.out),
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import c_judgment as _module  # noqa: PLW0406

    raise SystemExit(_module.main())
