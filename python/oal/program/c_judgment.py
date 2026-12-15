"""Experiment C (protocol OAL-CPU-01, section 4): does a numerical ranker exercise useful
judgment about stale messages?

One command runs the whole experiment on one seed split and writes ``analysis.json`` and
``report.md``::

    python -m oal.program.c_judgment run --split dev|eval --out DIR --bin PATH/oal-judgment \
        [--threads 8] [--parents N] [--demo-parents N] [--train-seeds 2101,2102,2103] [--epochs 60]

Stages (each timed, every number labelled ``simulated`` or ``measured``):

1. **R*age.** On all 128 judgment-development parents x 8 cells, compare the frozen ``R*``
   (``edf_pull``) with the age-penalty extensions ``edf_pull_age[b=B]``, B in {0, 0.5, 1, 2}
   reference service times. Select the best weighted development mean, smaller penalty breaking
   ties, and freeze ``experiments/program/frozen/rstar_age.json`` with the whole comparison
   (development split only; the evaluation split requires the frozen file).
2. **Demonstrations.** One focal decision per demonstration parent (``demo_seeds``), its cell
   drawn with the section 4 weights by a keyed hash. Every valid candidate is run to the end
   under each of four hidden-future salts with ``R*`` everywhere else (``oal-judgment rows``).
   Parents are partitioned by Experiment F's own assignment (:func:`demonstration_partition`):
   F-train parents train, F-dev parents validate, and a parent F assigns to its test split or
   hardware holdout is never generated; with F's frozen corpus its train and dev partitions are
   the source.
3. **Training.** The bootstrapped three-member candidate MLP (``oal.ranker.model``), two
   64-unit layers, three heads, lr 0.001, batch 64, 60 epochs, for each information treatment
   (``full``, ``no_fresh``, ``no_msgs``) and training seed (2101-2103). Every treatment's
   inputs are the engine record projected by ``oal_policy::ablation::project``.
4. **Thresholds.** One ``(std_max, margin_min, trouble_max)`` triple per treatment on the
   validation parents: zero violations, then best validation mean across seeds, then least
   fallback, then ascending std_max, margin_min, trouble_max. The fallback is ``R*age`` on the
   same projected record.
5. **Evaluation.** Every parent of the split, all eight cells, 15 policies: the six rules with
   ``R*age`` in ``R*``'s slot, and 3 treatments x 3 seeds. A policy acts only at the focal
   decision; everything else is ``R*``, so each distinct focal action is run once per cell and
   shared by every policy that chose it.
6. **Analysis.** Seeds are averaged within parent, then the five paired contrasts with 99%
   paired-parent bootstrap intervals (50,000 resamples, PCG64 seed 20261214) and the five-part
   evidence rule; per-seed results, F selections per cell, first actions, fallback causes,
   ten-bin calibration (validation decisions) with ``targets="fraction"`` and
   ``continuations=4``, individual-outcome
   Brier scores and split-share prediction error.

Development output is labelled development and never carries a verdict.

**Every run of this module is a pilot.** Section 4 trains the rankers on the shared dataset of
Experiment F: identical 3,584 training decisions of the frozen, audited F corpus with a judgment
stratum (the F training provision). That stratum does not exist yet, so the rankers here are
trained on a private demonstration set (stage 2: ``demo_seeds``, one judgment focal decision per
parent, no ordinary strata). Under F ruling 6 and deviation 54 a C run without the full audited
F corpus is a pilot whatever its size: :func:`verdict` takes the training-corpus provenance
(:func:`private_corpus`) and returns ``pilot`` unless :func:`corpus_blockers` is empty, and every
policy row and every table carries ``study_status = "pilot"`` (:func:`study_status`). An
evaluation run on fewer than 1,024 parents is a pilot too.

The rankers and thresholds are fitted inside the run that scores them (stages 2-4, on
demonstration parents, before any evaluation row exists); they are not loaded from an earlier
freeze. ``manifest.json`` records their hashes with the binary, the family digest and the frozen
rule files. ``R*`` is read from ``frozen/rstar.json`` without a default and must be the rule
``oal-judgment`` runs (``edf_pull``, :data:`AGE_BASE`): it is passed to the binary as
``--rstar``, and both refuse a different one. ``rstar_age.json`` records the family digest and
the binary identity it was refitted with; the evaluation split refuses a stale one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from oal.program import freeze as programfreeze
from oal.program import seeds as registry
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
DEFAULT_DEMO_PARENTS = 4096
# Where a development run's private demonstrations come from: the integration namespace, the
# development source F's development profile uses too. Never the shared `demonstrations`
# stream: its parents are F's production corpus, test and hardware holdout included.
DEV_DEMO_NAMESPACE = "integration"
# Experiment F's corpus freeze (python/oal/program/f_audit.py FREEZE_SCHEMA).
F_FREEZE_SCHEMA = "oal.f.freeze/3"
# The rule oal-judgment runs everywhere but the focal choice, and the base R*age extends
# (oal_scenario::judgment_gen::RSTAR, oal_policy::age::BASE).
AGE_BASE = "edf_pull"
# Section 4 / the F training provision: all C treatments train on these many identical
# decisions of the frozen, audited Experiment F corpus.
REGISTERED_TRAINING_DECISIONS = 3584
F_CORPUS_SOURCE = "f_frozen_corpus"
PRIVATE_SOURCE = "c_private_demonstrations"
# Demonstration parents F assigns to its test split or a held-out family: never generated by C.
SEALED = "sealed"


class Refused(ValueError):
    """A run this module will not start: a frozen input disagrees with the binary or is stale."""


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
    _key_file(path).write_text(key + "\n" + json.dumps(dict(record or {}), sort_keys=True) + "\n")


def run_rows(
    binary: Path,
    items: Sequence[tuple[int, str]],
    salts: Sequence[int],
    threads: int,
    out: Path,
    rules: Sequence[str] | None = None,
    rstar: str | None = None,
) -> tuple[list[dict], dict]:
    """Runs ``oal-judgment rows`` with the frozen ``R*`` (``--rstar``) and loads its output and
    measured cost.

    A rerun resumes: rows already written by this binary (its SHA-256) for the same family,
    R*, items, salts and rules are read back instead of generated again (``stats["resumed"]``).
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
        }
    )
    stats_path = Path(str(out) + ".stats.json")
    if stage_done(out, key) and stats_path.is_file():
        rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
        stats = json.loads(stats_path.read_text())
        if stats.get("rstar") != rstar:
            raise RuntimeError(f"{out}: rows of R* {stats.get('rstar')!r}, not {rstar!r}")
        stats["process_wall_s"] = 0.0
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
    _finish_stage(out, key)
    stats["process_wall_s"] = wall
    stats["resumed"] = False
    return rows, stats


def fit_rankers(
    out: Path,
    train_rows: Sequence[Mapping],
    inputs: Mapping[str, Any],
    cfg,
    seeds_: Sequence[int],
    train=None,
    save=None,
    load=None,
    dataset=None,
) -> tuple[dict[str, dict[int, Any]], dict[str, Path], list[dict]]:
    """Trains one ranker per treatment and training seed on ``train_rows`` and saves each to
    ``out/models``. A rerun resumes: a model already saved for the same inputs (``inputs``: the
    demonstration rows and partition it was trained on; with the treatment, the seed, the
    configuration and the torch version) is loaded instead of trained again."""
    import torch

    from oal.ranker.model import load_ranker, save_ranker, train_ranker

    train = train or train_ranker
    save = save or save_ranker
    load = load or (lambda path: load_ranker(path).ensemble)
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
            if resumed:
                ens = load(path)
                # The training time measured when the model was trained: the cost projection
                # stays a measurement of training, not of loading.
                wall = float(stage_record(path).get("wall_s", time.perf_counter() - m0))
            else:
                _start_stage(path)
                ds = ds if ds is not None else (dataset or demo_dataset)(train_rows, t)
                ens, _hist = train(ds, cfg, s)
                wall = time.perf_counter() - m0
                save(path, ens, cfg, {"treatment": t, "seed": s})
                _finish_stage(path, key, {"wall_s": wall})
            per_model.append(
                {
                    "treatment": t,
                    "seed": s,
                    "wall_s": wall,
                    "decisions": len(train_rows),
                    "resumed": resumed,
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
    """The candidate private demonstration parents and their source, before F's partition
    (:func:`demonstration_partition`) seals any. Development: the first ``n`` of the
    integration namespace (all of it by default), so a development run never generates a
    parent of F's production stream. Evaluation: ``demo_seeds(0:n)`` of the shared
    demonstrations stream (``n`` = 4,096)."""
    if split == "dev":
        ps = [int(x) for x in registry.expand(registry.load(), DEV_DEMO_NAMESPACE)]
        if n is not None and n > len(ps):
            raise Refused(
                f"--demo-parents {n}: a development run draws its demonstrations from the "
                f"{len(ps)} parents of the {DEV_DEMO_NAMESPACE} namespace"
            )
        return ps[: n or len(ps)], f"{DEV_DEMO_NAMESPACE} namespace"
    from oal.env import demo_seeds

    n = DEFAULT_DEMO_PARENTS if n is None else n
    return [int(x) for x in demo_seeds(range(int(n)))], f"demo_seeds(0:{n})"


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


def f_frozen_partition(run_dir: Path) -> dict[str, list[int]]:
    """F's frozen train and dev partitions, read from its corpus's ``parents.json`` and checked
    against the hash its freeze record holds. Test and holdout parents are not read."""
    run_dir = Path(run_dir)
    doc = json.loads((run_dir / "freeze.json").read_text())
    path = run_dir / "parents.json"
    want = (doc.get("inputs") or {}).get("parents_sha256")
    if not path.exists() or not want or file_sha256(path) != want:
        raise Refused(
            f"{path}: F's parent partition is missing or is not the one its freeze record "
            "holds (inputs.parents_sha256)"
        )
    splits = json.loads(path.read_text()).get("splits") or {}
    return {
        "train": [int(p) for p in splits.get("train", [])],
        "dev": [int(p) for p in splits.get("dev", [])],
        SEALED: [],
    }


def demonstration_partition(
    split: str, n: int | None, f_corpus: Mapping | None = None
) -> tuple[dict[str, list[int]], str]:
    """The training and validation demonstration parents and where they come from. With F's
    frozen, sealed corpus (``f_corpus`` without problems) its own train and dev partitions are
    the source; otherwise the candidates of :func:`demonstration_parents`, partitioned by F's
    assignment (:func:`f_partition`). Either way no parent F assigns to its test split or a
    held-out family trains a ranker or chooses a threshold."""
    if f_corpus and f_corpus.get("path") and not f_corpus.get("problems"):
        parts = f_frozen_partition(Path(f_corpus["path"]).parent)
        if n is not None:
            raise Refused("--demo-parents: F's frozen corpus fixes the demonstration parents")
        return parts, "F frozen corpus train/dev partitions (parents.json)"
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


def ranker_act(ens, rows: Sequence[Mapping], treatment: str, fallback_spec: str, triple) -> dict:
    """The ranker policy (``oal.ranker.model.RankerPolicy``) at every row's focal decision,
    with the fallback rule's choice on the same projected record. Returns choices, fallback
    flags and reasons, and the predictions."""
    from oal.env import DecisionBatch
    from oal.ranker.model import RankerPolicy

    b = _blocks(rows, treatment)
    n = len(rows)
    keys = np.zeros((n, 3), np.uint64)
    keys[:, 0] = np.arange(n, dtype=np.uint64)
    batch = DecisionBatch(keys=keys, **b)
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
    std_max, margin_min, trouble_max = triple
    pol = RankerPolicy(
        ens,
        std_max=std_max,
        margin_min=margin_min,
        trouble_max=trouble_max,
        fallback=_Precomputed(fb),
    )
    choices, info = pol.act_with_info(batch)
    return {
        "choices": np.asarray(choices, np.int64),
        "fallback": np.asarray(info["policy_fallback"], bool),
        "reason": np.asarray(info.get("fallback_reason", np.full(n, "", object)), object),
        "counts": dict(pol.counts),
    }


def predictions(ens, rows: Sequence[Mapping], treatment: str) -> dict[str, np.ndarray]:
    from oal.ranker.model import candidate_features

    b = _blocks(rows, treatment)
    p = ens.predict(candidate_features(b["self_job"], b["peers"], b["history"], b["candidates"]))
    return {k: v.mean(0) for k, v in p.items()}


# ----- thresholds -------------------------------------------------------------------------


def threshold_table(
    models: Mapping[int, Any], val_rows: Sequence[Mapping], treatment: str, fallback_spec: str
) -> list[dict]:
    """Validation mean share (over the four salts), violations and fallback rate of every
    grid triple, per training seed and averaged across seeds."""
    out = []
    for triple in GRID:
        per = {}
        for seed, ens in models.items():
            act = ranker_act(ens, val_rows, treatment, fallback_spec, triple)
            share = [outcome(r, c) for r, c in zip(val_rows, act["choices"], strict=True)]
            viol = sum(
                any(x.get("hard_violations", 0) for x in r["outcomes"][str(int(c))])
                for r, c in zip(val_rows, act["choices"], strict=True)
            )
            per[seed] = {
                "mean_share": float(np.mean(share)),
                "violations": int(viol),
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
            }
        )
    return out


def choose_threshold(table: Sequence[Mapping]) -> dict:
    """Zero violations, then best mean (rounded to 1e-12), then least fallback, then ascending
    std_max, margin_min, trouble_max."""
    ok = [t for t in table if t["violations"] == 0] or list(table)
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


def contrast_values(tab, parents: Sequence[int], rule: str) -> dict[str, np.ndarray]:
    """Per-parent values (points) of the five section 4 contrasts."""
    full, nf, nm, ru = (
        tab["ranker_full"],
        tab["ranker_no_fresh"],
        tab["ranker_no_msgs"],
        tab[rule],
    )

    def per(f):
        return 100.0 * np.asarray([f(p) for p in parents], float)

    return {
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


def intervals(
    values: Mapping[str, np.ndarray], resamples: int = RESAMPLES, seed: int = BOOT_SEED
) -> dict:
    names = list(values)
    mat = np.column_stack([values[k] for k in names])
    boot = bootstrap_means(mat, resamples, seed)
    lo, hi = percentile_interval(boot, CONFIDENCE)
    return {
        k: {
            "estimate": float(mat[:, i].mean()),
            "lower": float(lo[i]),
            "upper": float(hi[i]),
            "n": int(mat.shape[0]),
            "confidence": CONFIDENCE,
        }
        for i, k in enumerate(names)
    }


def evidence(ci: Mapping[str, Mapping], hard: int) -> dict:
    c1, c2, c3, c4, c5 = (ci[k] for k in sorted(ci))
    parts = {
        "c1_five_point_rule": c1["estimate"] >= FIVE and c1["lower"] > 0 and hard == 0,
        "c2_lower_above_zero": c2["lower"] > 0,
        "c3_lower_above_zero": c3["lower"] > 0,
        "c4_positive_lower_above_zero": c4["estimate"] > 0 and c4["lower"] > 0,
        "c5_positive_lower_above_zero": c5["estimate"] > 0 and c5["lower"] > 0,
        "no_hard_violations": hard == 0,
    }
    if c1["upper"] < FIVE:
        c1_reading = "rules out the prespecified five-point advantage"
    elif c1["lower"] > 0 and c1["estimate"] >= FIVE:
        c1_reading = "meets the five-point rule"
    elif c1["lower"] < 0 < c1["upper"] and c1["upper"] >= FIVE:
        c1_reading = "inconclusive (crosses zero and five points)"
    else:
        c1_reading = "below the five-point rule"
    if -TWO <= c1["lower"] and c1["upper"] <= TWO:
        c1_reading += "; matched within two points"
    return {"parts": parts, "useful_judgment": all(parts.values()), "c1_reading": c1_reading}


def private_corpus(
    demo_parents: int,
    split_sizes: Mapping[str, int],
    demo_source: str = "demo_seeds",
    sealed: int = 0,
) -> dict:
    """Provenance of the training corpus this module builds itself (stage 2): a private
    demonstration set, not the frozen Experiment F corpus. ``sealed`` counts the candidate
    parents F assigns to its test split or a held-out family, which C never generated."""
    return {
        "source": PRIVATE_SOURCE,
        "description": (
            f"private Experiment C demonstration set: {demo_parents} demonstration parents "
            f"({demo_source}), one judgment focal decision each, cell drawn with the section 4 "
            "weights; no ordinary strata; generated and trained inside this run"
        ),
        "demo_parents": int(demo_parents),
        "demo_source": demo_source,
        "partition": "Experiment F's assignment: F-train trains, F-dev validates",
        "sealed_parents": int(sealed),
        "decisions": {k: int(v) for k, v in split_sizes.items()},
        "training_decisions": int(split_sizes.get("train", 0)),
        "registered_training_decisions": REGISTERED_TRAINING_DECISIONS,
        "f_corpus_manifest_sha256": None,
        "f_production": False,
        "f_audited": False,
        "f_judgment_stratum": False,
    }


def corpus_blockers(corpus: Mapping | None) -> list[str]:
    """Why the training corpus does not support a confirmatory C verdict (empty when it does):
    section 4 and the F training provision require the rankers to be trained on identical
    3,584 decisions of the frozen, audited, production Experiment F corpus with a judgment
    stratum; F ruling 6 and deviation 54 make C a pilot otherwise."""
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
    if corpus.get("f_audited") is not True:
        out.append("F corpus is not audited")
    if corpus.get("f_judgment_stratum") is not True:
        out.append("F corpus has no judgment stratum")
    if corpus.get("training_decisions") != REGISTERED_TRAINING_DECISIONS:
        out.append(
            f"{corpus.get('training_decisions')} training decisions, not "
            f"{REGISTERED_TRAINING_DECISIONS}"
        )
    return out


def study_status(split: str, parents: int, corpus: Mapping | None) -> str:
    """``pilot`` whenever the training corpus is not the frozen F corpus or a held-out run is
    below the full tier; otherwise ``development`` or ``scored``."""
    if corpus_blockers(corpus) or (split == "eval" and parents < FULL_EVAL_PARENTS):
        return "pilot"
    return "scored" if split == "eval" else "development"


def verdict(split: str, parents: int, ev: Mapping, validity: Mapping, corpus: Mapping) -> str:
    if split != "eval":
        return "development only: no verdict on development seeds"
    why = corpus_blockers(corpus)
    if parents < FULL_EVAL_PARENTS:
        why.append(f"{parents} of {FULL_EVAL_PARENTS} held-out parents")
    if why:
        return (
            f"pilot: {'; '.join(why)}; no confirmatory verdict "
            "(F ruling 6, deviation log entries 54-55)"
        )
    if not all(validity.values()):
        bad = ", ".join(k for k, v in validity.items() if not v)
        return f"no mechanism verdict: {bad}"
    if ev["useful_judgment"]:
        return "evidence for useful judgment: all five section 4 conditions hold"
    if ev["parts"]["c1_five_point_rule"]:
        return "beneficial overall ranker result; no freshness mechanism claimed"
    return f"no evidence for useful judgment ({ev['c1_reading']})"


def headroom(rows: Sequence[Mapping]) -> dict:
    """Design diagnostics: the weighted mean share of the best focal action chosen with
    progressively less information, over the same runs (salt 0). `information_optimal` knows
    the parent, F's advert age and content but not F's actual load (the most any policy on the
    full record can reach in expectation); `age_blind` drops the age (the no_fresh ceiling);
    `message_blind` drops the advert (the no_msgs ceiling); `oracle` also knows the actual
    load. Differences between them bound contrasts 1-3."""
    by: dict[int, dict[str, dict[str, float]]] = defaultdict(dict)
    for r in rows:
        menu = r["focal"]["menu"]
        by[int(r["parent"])][r["cell"]] = {menu[int(k)]: outcome(r, int(k)) for k in r["outcomes"]}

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
    return {k: float(np.mean(v)) for k, v in out.items()} | {"parents": len(by)}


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
            fresh &= d["no_fresh"] == cells[cell_label(AGES[0], adv, act)]["no_fresh"]
            msgs &= d["no_msgs"] == cells[cell_label(age, False, act)]["no_msgs"]
            actual &= d["full"] == cells[cell_label(age, adv, False)]["full"]
    return {
        "no_fresh_age_invariant": fresh,
        "no_msgs_advert_invariant": msgs,
        "record_blind_to_actual_load": actual,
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


def calibration(ens, rows: Sequence[Mapping], treatment: str) -> dict:
    """Ten-bin calibration and individual-outcome Brier of the receipt and reserve heads over
    every forked candidate of the validation decisions (F's development parents; F's test
    partition is sealed from C), and split-share prediction error."""
    ds = demo_dataset(rows, treatment)
    pred = predictions(ens, rows, treatment)
    m = ds.forked
    out = {}
    for head, target in (("ontime", "ontime"), ("trouble", "trouble")):
        out[head] = calibration_report(
            pred[head][m],
            ds.arrays()[target][m],
            n_bins=10,
            targets="fraction",
            continuations=len(DEMO_SALTS),
        )
    err = pred["share"][m] - ds.share[m]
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
        w = np.asarray([_weighted(by[p]) for p in parents])
        d = 100 * (w - np.asarray([_weighted(ru[p]) for p in parents]))
        out[f"{pol}_s{seed}"] = {
            "weighted_mean": float(w.mean()),
            "minus_rule_points": float(d.mean()),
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
    out = {}
    for pol, by in sorted(tab.items()):
        out[pol] = {
            "weighted_mean": float(np.mean([_weighted(by[p]) for p in parents])),
            "uniform_mean": float(np.mean([_uniform(by[p]) for p in parents])),
            "per_cell_mean": {c: float(np.mean([by[p][c] for p in parents])) for c in CELLS},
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


def analyse(
    rows,
    prows,
    split,
    rule_name,
    models,
    thresholds,
    calibration_rows,
    demo_rows_k,
    timings,
    extra,
    corpus,
) -> dict:
    parents = sorted({int(r["parent"]) for r in rows})
    status = study_status(split, len(parents), corpus)
    hard = int(sum(p.hard_violations for p in prows))
    tab = _table(prows, "share")
    eq = _table(prows, "equal_share")
    vals = contrast_values(tab, parents, rule_name)
    ci = intervals(vals)
    eq_ci = intervals(contrast_values(eq, parents, rule_name))
    uni = {k: v for k, v in _uniform_contrasts(tab, parents, rule_name).items()}
    uni_ci = intervals(uni)
    ev = evidence(ci, hard)
    validity = {
        **ablation_validity(rows),
        "age_capable_comparator": bool(extra["rstar_age"]["age_capable"]),
        "zero_penalty_reproduces_rstar": bool(
            extra["rstar_age"].get("zero_penalty_reproduces_rstar", False)
        ),
        "all_five_contrasts": len(ci) == 5,
        "complete_matrix": all(len(by) == len(parents) for by in tab.values()),
    }
    calib = (
        {
            t: {str(s): calibration(ens, calibration_rows, t) for s, ens in models[t].items()}
            for t in TREATMENTS
        }
        if calibration_rows
        else {}
    )
    per_seed_tab = _stamp(per_seed(prows, rule_name, parents), status)
    ci, eq_ci, uni_ci = (_stamp(x, status) for x in (ci, eq_ci, uni_ci))
    thresholds = _stamp(thresholds, status)
    policies = _stamp(summarize_policies(tab, parents), status)
    eq_policies = _stamp(summarize_policies(eq, parents), status)
    head = headroom(rows)
    head["study_status"] = status
    return {
        "schema": SCHEMA,
        "protocol": "OAL-CPU-01 section 4",
        "study_status": status,
        "training_corpus": dict(corpus),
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
        "policies": policies,
        "equal_value_policies": eq_policies,
        "contrasts": ci,
        "contrasts_equal_value": eq_ci,
        "contrasts_uniform_cells": uni_ci,
        "evidence_rule": ev,
        "validity": validity,
        "verdict": verdict(split, len(parents), ev, validity, corpus),
        "hard_violations": hard,
        "per_seed": per_seed_tab,
        "diagnostics": diagnostics(prows),
        "calibration": calib,
        "calibration_partition": "validation (F's development parents; F's test is sealed)",
        "thresholds": thresholds,
        "k_effective": demo_rows_k,
        "headroom": head,
        "timings_measured": timings,
        **extra,
    }


def _uniform_contrasts(tab, parents, rule) -> dict[str, np.ndarray]:
    """Contrasts 1-3 with every cell weighted 1/8: the diagnostic placebo."""
    full, nf, nm, ru = (
        tab["ranker_full"],
        tab["ranker_no_fresh"],
        tab["ranker_no_msgs"],
        tab[rule],
    )
    return {
        "c1_full_minus_rule_uniform": 100
        * np.asarray([_uniform(full[p]) - _uniform(ru[p]) for p in parents]),
        "c2_full_minus_no_fresh_uniform": 100
        * np.asarray([_uniform(full[p]) - _uniform(nf[p]) for p in parents]),
        "c3_full_minus_no_msgs_uniform": 100
        * np.asarray([_uniform(full[p]) - _uniform(nm[p]) for p in parents]),
    }


# ----- report -----------------------------------------------------------------------------


def _ci(x: Mapping) -> str:
    return f"{x['estimate']:+.2f} [{x['lower']:+.2f}, {x['upper']:+.2f}]"


def corpus_text(a: Mapping) -> str:
    """The report's account of what the rankers were trained on and why that makes the run a
    pilot; also says that the run trains its own models and thresholds."""
    c = a["training_corpus"]
    blockers = a.get("corpus_blockers") or corpus_blockers(c)
    if c.get("source") == PRIVATE_SOURCE:
        d = c.get("decisions", {})
        what = (
            f"a private Experiment C demonstration set built by this run: {c['demo_parents']} "
            f"demonstration parents ({c.get('demo_source', 'demo_seeds')}), one judgment focal "
            "decision each, "
            f"{d.get('train', 0)} training / {d.get('dev', 0)} validation decisions on F's "
            "training and development parents, no ordinary strata; "
            f"{c.get('sealed_parents', 0)} candidate parents F assigns to its test split or "
            "hardware holdout were never generated"
        )
    else:
        what = f"`{c.get('source')}` (F corpus manifest {c.get('f_corpus_manifest_sha256')})"
    text = (
        f"The rankers were trained on {what}. Section 4 trains every C treatment on the shared "
        f"Experiment F dataset: identical {REGISTERED_TRAINING_DECISIONS:,} training decisions of "
        "the frozen, audited F corpus with a judgment stratum. "
    )
    if blockers:
        text += (
            "This run does not meet that (" + "; ".join(blockers) + "), so under F ruling 6 and "
            "deviation log entries 54-55 every number here is a **pilot**, whatever the number "
            "of held-out parents, and no confirmatory verdict is drawn. "
        )
    text += (
        "The models and threshold triples were trained and chosen inside this run, on "
        "demonstration parents only and before any evaluation row was generated; they were not "
        "loaded from an earlier freeze. Their hashes, the binary's, the family digest and the "
        "frozen rule files' are in `manifest.json`."
    )
    return text


def render(a: Mapping) -> str:
    lab = a["label"]
    st = a["study_status"]
    reading = a["evidence_rule"]["c1_reading"]
    if st == "pilot":
        reading = f"{reading} (pilot reading, not a confirmatory result)"
    lines = [
        "# Experiment C: judgment about stale messages",
        "",
        (
            f"**{a['verdict']}.** study_status: **{st}**. Split `{a['split']}`, "
            f"{a['parents']} parents x 8 cells; every score below is {lab}, study_status {st}. "
            f"Rule comparator: `{a['rule_comparator']}` = `{a['rstar_age']['selected']}`."
        ),
        "",
        "## Training corpus and freeze (study_status " + st + ")",
        "",
        corpus_text(a),
        "",
        "## Contrasts (points, 99% paired-parent bootstrap, seeds averaged within parent)",
        "",
        "| Contrast | Weighted (primary) | Equal-value jobs | Uniform cells | study_status |",
        "|---|---|---|---|---|",
    ]
    uni = {k.replace("_uniform", "_weighted"): v for k, v in a["contrasts_uniform_cells"].items()}
    for k, v in a["contrasts"].items():
        u = uni.get(k)
        lines.append(
            f"| {k} | {_ci(v)} | {_ci(a['contrasts_equal_value'][k])} | {_ci(u) if u else '-'} "
            f"| {v['study_status']} |"
        )
    lines += [
        "",
        "Evidence rule: " + ", ".join(f"{k}={v}" for k, v in a["evidence_rule"]["parts"].items()),
        "",
    ]
    lines += [f"Contrast 1 reading: {reading}.", ""]
    lines += [
        "## Policies (weighted mean split share, " + lab + ")",
        "",
        "| Policy | Weighted | Uniform | " + " | ".join(CELLS) + " | study_status |",
        "|---" * (4 + len(CELLS)) + "|",
    ]
    for pol, v in a["policies"].items():
        lines.append(
            f"| {pol} | {v['weighted_mean']:.4f} | {v['uniform_mean']:.4f} | "
            + " | ".join(f"{v['per_cell_mean'][c]:.3f}" for c in CELLS)
            + f" | {v['study_status']} |"
        )
    h = a["headroom"]
    lines += [
        "",
        f"## Headroom ({lab}, study_status {h['study_status']}, best action, less information)",
        "",
        (
            f"oracle {h['oracle']:.4f}; information-optimal {h['information_optimal']:.4f}; "
            f"age-blind {h['age_blind']:.4f}; message-blind {h['message_blind']:.4f}. "
            "The gaps bound what contrasts 1-3 can show in this population."
        ),
    ]
    lines += ["", "## Validity", ""] + [f"- {k}: {v}" for k, v in a["validity"].items()]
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
    lines += ["", f"## Thresholds (validation parents, study_status {st})", ""] + [
        f"- {t}: std_max={v['std_max']}, margin_min={v['margin_min']}, trouble_max={v['trouble_max']} "
        f"(validation mean {v['mean_share']:.4f}, fallback {v['fallback_rate']:.3f}, violations {v['violations']})"
        for t, v in a["thresholds"].items()
    ]
    lines += [
        "",
        "## Measured cost",
        "",
        "```",
        json.dumps(a["timings_measured"], indent=1),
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
            raise SystemExit(f"eval tiers are {TIERS}")
        ps = ps[:n]
    return ps


def run(args) -> dict:
    import torch

    from oal.ranker.model import RankerConfig

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    threads = int(args.threads)
    torch.set_num_threads(min(threads, 8))
    timings: dict[str, Any] = {
        "threads": threads,
        "host": platform.node(),
        "cpu": platform.processor() or platform.machine(),
    }
    binary = Path(args.bin)
    if args.split == "eval" and not args.scored:
        raise SystemExit("held-out evaluation needs --scored (run_c.sh eval)")
    # R* without a default; it must be the rule oal-judgment runs, which refuses any other too.
    frozen = load_frozen_rstar()
    rstar = frozen["rstar"]
    ident = binary_identity(binary, rstar)
    eval_parents = _split_parents(args.split, args.parents)
    # The one program freeze record must hold this binary (eval: an evaluation freeze).
    program_record = json.loads(Path(args.freeze).read_text()) if args.freeze else None
    freeze_problems = program_freeze_problems(program_record, ident, args.split)
    if args.split == "eval" and freeze_problems:
        raise Refused("; ".join(freeze_problems))
    # The protocol's C run reads Experiment F's sealed, audited production corpus; a held-out
    # run refuses to start without one (an unsealed or development corpus included).
    f_corpus = f_corpus_record(Path(args.f_corpus) if args.f_corpus else None)
    if args.split == "eval" and f_corpus["problems"]:
        raise Refused(
            "the held-out run needs Experiment F's sealed production corpus: "
            + "; ".join(f_corpus["problems"])
        )
    demo_plan, demo_source = demonstration_partition(args.split, args.demo_parents, f_corpus)
    demo_parents = demo_plan["train"] + demo_plan["dev"]

    # 1. R*age on all 128 development parents.
    t0 = time.perf_counter()
    if args.split == "dev":
        dev_parents = _split_parents("dev", None)
        rows_age, st = run_rows(
            binary,
            [(p, "all") for p in dev_parents],
            [0],
            threads,
            out / "rstar_age_rows.jsonl",
            rstar=rstar,
        )
        comp = age_comparison(rows_age, rstar)
        frozen_age = freeze_age(
            comp, file_sha256(out / "rstar_age_rows.jsonl"), ident, Path(args.frozen_age)
        )
        timings["rstar_age"] = {**st, "stage_wall_s": time.perf_counter() - t0}
    else:
        # A held-out run refuses an R*age refitted with another family, binary or R*.
        frozen_age = load_frozen_age(Path(args.frozen_age), ident, rstar)
        comp = frozen_age["comparison"]
    rstar_age = frozen_age["rstar_age"]

    # 2. Demonstrations.
    t0 = time.perf_counter()
    items = [(p, demo_cell(p)) for p in demo_parents]
    demo_rows, st = run_rows(
        binary,
        items,
        DEMO_SALTS,
        threads,
        out / "demo_rows.jsonl",
        rule_specs(rstar_age),
        rstar=rstar,
    )
    rejected = [r for r in demo_rows if "rejected" in r]
    demo_rows = [r for r in demo_rows if "rejected" not in r]
    # F's partition, never split_of alone: F's test and holdout parents were never generated.
    part_of = {p: s for s in ("train", "dev") for p in demo_plan[s]}
    parts = {s: [r for r in demo_rows if part_of[int(r["parent"])] == s] for s in ("train", "dev")}
    timings["demonstrations"] = {
        **st,
        "stage_wall_s": time.perf_counter() - t0,
        "rejected": len(rejected),
    }
    k_eff = k_effective(demo_rows)
    if k_eff["with_distinct_continuations"] == 0:
        raise SystemExit(
            "k_effective = 1 on every demonstration: the four-continuation design fails"
        )

    # 3. Training (a rerun loads the models it already trained on the same demonstrations).
    t0 = time.perf_counter()
    cfg = RankerConfig(epochs=int(args.epochs), threads=min(threads, 8))
    seeds_ = [int(s) for s in str(args.train_seeds).split(",")]
    models, model_files, per_model = fit_rankers(
        out,
        parts["train"],
        {
            "demo_rows_sha256": file_sha256(out / "demo_rows.jsonl"),
            "train_parents": sorted(demo_plan["train"]),
        },
        cfg,
        seeds_,
    )
    timings["training"] = {
        "stage_wall_s": time.perf_counter() - t0,
        "models": per_model,
        "epochs": cfg.epochs,
    }

    # 4. Thresholds.
    t0 = time.perf_counter()
    thresholds, tables = {}, {}
    for t in TREATMENTS:
        tab = threshold_table(models[t], parts["dev"], t, rstar_age)
        tables[t] = tab
        thresholds[t] = choose_threshold(tab)
    timings["thresholds"] = {"stage_wall_s": time.perf_counter() - t0}

    # The fitted models and thresholds are recorded before any evaluation row exists.
    corpus = private_corpus(
        len(demo_parents),
        {k: len(v) for k, v in parts.items()},
        demo_source,
        sealed=len(demo_plan[SEALED]),
    )
    status = study_status(args.split, len(eval_parents), corpus)
    manifest = run_manifest(
        args.split,
        status,
        ident,
        frozen_age,
        corpus,
        out,
        model_files,
        thresholds,
        tables,
    )
    manifest["program_freeze"] = {
        "path": args.freeze,
        "fingerprint": (program_record or {}).get("fingerprint"),
        "mode": (program_record or {}).get("mode"),
        "problems": freeze_problems,
    }
    manifest["f_corpus"] = f_corpus
    refit = refitted_after_evaluation(out, manifest)
    if refit and args.split == "eval":
        raise Refused(
            f"{out}: evaluation rows exist, and the {', '.join(refit)} fitted now differ from "
            "those recorded before them; a held-out run never refits after its evaluation"
        )
    write_manifest(out, manifest)

    # 5. Evaluation.
    t0 = time.perf_counter()
    eval_rows, st = run_rows(
        binary,
        [(p, "all") for p in eval_parents],
        [0],
        threads,
        out / "eval_rows.jsonl",
        rule_specs(rstar_age),
        rstar=rstar,
    )
    bad = [r for r in eval_rows if "rejected" in r]
    if bad:
        raise SystemExit(f"{len(bad)} evaluation parent-cells were rejected, e.g. {bad[0]}")
    specs = {
        "local_only": "local_only",
        "static_split": "static_split",
        "greedy_pull": "greedy_pull",
        "rstar_age": rstar_age,
        "earliest_delivery": "earliest_delivery",
        "resource_aware": frozen["resource_aware"],
        "rstar_diagnostic": rstar,
    }
    prows = evaluate_rules(eval_rows, specs) + evaluate_rankers(
        eval_rows, models, thresholds, rstar_age
    )
    prows = [replace(p, study_status=status) for p in prows]
    timings["evaluation"] = {
        **st,
        "stage_wall_s": time.perf_counter() - t0,
        "policy_episodes": len([p for p in prows if p.policy != "rstar_diagnostic"]),
    }
    (out / "policy_rows.jsonl").write_text("".join(json.dumps(asdict(p)) + "\n" for p in prows))

    # 6. Analysis.
    t0 = time.perf_counter()
    extra = {
        "rstar_age": comp,
        "rstar_age_frozen": rstar_age,
        "demonstrations": {
            "parents": len(demo_parents),
            "rejected": len(rejected),
            "split_sizes": {k: len(v) for k, v in parts.items()},
            "sealed_parents": len(demo_plan[SEALED]),
            "partition": "Experiment F's assignment (f_corpus.assign)",
            "cell_counts": dict(Counter(r["cell"] for r in demo_rows)),
            "salts": list(DEMO_SALTS),
        },
        "threshold_tables": tables,
        "train_seeds": seeds_,
        "epochs": cfg.epochs,
        "eval_rows_sha256": file_sha256(out / "eval_rows.jsonl"),
    }
    manifest["evaluation"] = {
        "eval_rows_sha256": extra["eval_rows_sha256"],
        "policy_rows_sha256": file_sha256(out / "policy_rows.jsonl"),
        "parents": len(eval_parents),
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
        parts["dev"],
        k_eff,
        timings,
        extra,
        corpus,
    )
    if a["study_status"] != status:
        raise RuntimeError(f"study_status {a['study_status']} != {status}")
    a["timings_measured"]["analysis_wall_s"] = time.perf_counter() - t0
    a["projection"] = project_cost(
        a["timings_measured"], len(eval_parents), len(demo_parents), len(seeds_)
    )
    (out / "analysis.json").write_text(json.dumps(a, indent=1, default=_json_default) + "\n")
    (out / "report.md").write_text(render(a))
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
    model_files: Mapping[str, Path],
    thresholds: Mapping[str, Mapping],
    tables: Mapping[str, Any],
) -> dict:
    """The run manifest (``manifest.json``): what was scored and with what. Written after the
    models and thresholds are fitted and before any evaluation row exists, then completed with
    the evaluation rows' hashes."""

    def rel(p: Path) -> str:
        try:
            return str(Path(p).resolve().relative_to(REPO))
        except ValueError:
            return str(p)

    dirty = _git("status", "--porcelain")
    return {
        "schema": MANIFEST_SCHEMA,
        "protocol": "OAL-CPU-01 section 4",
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
        "trained_in_run": True,
        "fitted_before_evaluation": True,
        "demo_rows_sha256": file_sha256(out / "demo_rows.jsonl"),
        "models": {
            k: {"path": str(Path(p).relative_to(out)), "sha256": file_sha256(p)}
            for k, p in sorted(model_files.items())
        },
        "thresholds": {
            t: {k: v[k] for k in ("std_max", "margin_min", "trouble_max")}
            for t, v in sorted(thresholds.items())
        },
        "thresholds_sha256": thresholds_sha256(thresholds),
        "threshold_tables_sha256": hashlib.sha256(
            json.dumps(tables, sort_keys=True, default=_json_default).encode()
        ).hexdigest(),
    }


def refitted_after_evaluation(out: Path, manifest: Mapping) -> list[str]:
    """What of the pre-evaluation manifest (demonstrations, models, thresholds) differs from
    the one a previous invocation recorded before its evaluation rows; empty when no
    evaluation rows exist yet. A resumed run reloads its models, so nothing differs."""
    old = Path(out) / "manifest.json"
    if not (Path(out) / "eval_rows.jsonl").is_file() or not old.is_file():
        return []
    prev = json.loads(old.read_text())
    now = json.loads(json.dumps(manifest, default=_json_default))
    return [k for k in ("demo_rows_sha256", "models", "thresholds") if prev.get(k) != now.get(k)]


def write_manifest(out: Path, manifest: Mapping) -> Path:
    path = Path(out) / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1, default=_json_default) + "\n")
    return path


def project_cost(t: Mapping, eval_parents: int, demo_parents: int, n_seeds: int) -> dict:
    """Projected wall time of the full run (1,024 held-out parents x 8 cells, the default
    demonstration count, three training seeds) at 8 and 20 threads, from this run's measured
    per-episode and per-model costs, split into the part that does not depend on the number of
    held-out parents (the demonstration and R*age episode runs, training one model at a time,
    the Python stages) and the episode runs per held-out parent. :func:`projected_wall_s` gives
    the wall time of any tier from it; the run plan sizes C with the same function. Labelled a
    projection."""
    ev = t["evaluation"]
    de = t["demonstrations"]
    cpu_per_episode = (ev["wall_s"] * ev["threads"] + de["wall_s"] * de["threads"]) / max(
        1, ev["episode_runs"] + de["episode_runs"]
    )
    runs_per_eval_row = ev["episode_runs"] / max(1, ev["rows"])
    runs_per_demo_row = de["episode_runs"] / max(1, de["rows"])
    # R*age development comparison (128 parents x 8 cells) is counted too: an upper bound for a
    # held-out run, which reads the frozen R*age instead.
    fixed_runs = DEFAULT_DEMO_PARENTS * runs_per_demo_row + 128 * 8 * runs_per_eval_row
    per_parent_runs = 8 * runs_per_eval_row
    full_runs = fixed_runs + FULL_EVAL_PARENTS * per_parent_runs
    models = t["training"]["models"]
    per_decision_epoch = sum(m["wall_s"] for m in models) / max(
        1, sum(m["decisions"] for m in models) * t["training"]["epochs"]
    )
    train_full = 9 * per_decision_epoch * DEFAULT_DEMO_PARENTS * 0.7 * 60
    py_overhead = t["thresholds"]["stage_wall_s"] + t.get("analysis_wall_s", 0.0)
    scale_py = (FULL_EVAL_PARENTS / max(1, eval_parents)) * 0.5 + (
        DEFAULT_DEMO_PARENTS / max(1, demo_parents)
    ) * 0.5
    out = {
        "label": "projection from measured costs",
        "episode_runs_full": int(full_runs),
        "episode_runs_fixed": fixed_runs,
        "episode_runs_per_eval_parent": per_parent_runs,
        "cpu_s_per_episode": cpu_per_episode,
        "training_s_full_serial": train_full,
        "python_s_full": py_overhead * scale_py,
    }
    for th in (8, 20):
        out[f"wall_s_at_{th}_threads"] = projected_wall_s(out, FULL_EVAL_PARENTS, th)
    out["notes"] = (
        "policy-episodes (1,024 x 8 x 15 = 122,880) are served by the distinct focal-action runs; "
        "Python stages scale with rows and are taken from this run"
    )
    return out


def projected_wall_s(p: Mapping, parents: int, threads: int) -> float:
    """Projected wall seconds of a C run on ``parents`` held-out parents at ``threads`` threads
    from a :func:`project_cost` projection: every episode run in parallel (the fixed
    demonstration and R*age runs plus the runs per held-out parent), then training, which runs
    one model at a time with up to 8 torch threads and is counted serially (it does not speed up
    with more threads), then the Python stages."""
    runs = p["episode_runs_fixed"] + parents * p["episode_runs_per_eval_parent"]
    sim = runs * p["cpu_s_per_episode"] / max(1, threads)
    return sim + p["training_s_full_serial"] + p.get("python_s_full", 0.0)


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
        help=f"dev: first N of the {DEV_DEMO_NAMESPACE} namespace (default all); "
        f"eval: {DEFAULT_DEMO_PARENTS}",
    )
    r.add_argument("--train-seeds", default=",".join(str(s) for s in TRAIN_SEEDS))
    r.add_argument("--epochs", type=int, default=60)
    r.add_argument("--frozen-age", default=str(FROZEN_AGE))
    r.add_argument("--scored", action="store_true", help="held-out evaluation (run_c.sh eval)")
    r.add_argument("--freeze", help="the program freeze record (run_c.sh: PROGRAM_FREEZE_RECORD)")
    r.add_argument("--f-corpus", help="Experiment F's corpus directory (eval: required, sealed)")
    args = ap.parse_args(argv)
    # The registered training seeds and epochs, and the default size of the private
    # demonstration set. That set is not the registered training data (the frozen F corpus), so
    # even these settings give a pilot (see the module docstring).
    fixed_settings = (
        args.demo_parents in (None, DEFAULT_DEMO_PARENTS)
        and args.epochs == 60
        and args.train_seeds == ",".join(map(str, TRAIN_SEEDS))
    )
    if args.split == "eval" and not fixed_settings:
        raise SystemExit(
            "the held-out run uses the registered training seeds (2101-2103) and 60 epochs, and "
            f"the default private demonstration set ({DEFAULT_DEMO_PARENTS:,} parents; a pilot "
            "corpus, not the frozen Experiment F corpus)"
        )
    os.environ.setdefault("OMP_NUM_THREADS", str(min(args.threads, 8)))
    try:
        a = run(args)
    except Refused as e:
        raise SystemExit(f"c_judgment refused: {e}") from None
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
    raise SystemExit(main())
