"""Experiment F: the frozen, fork-labelled demonstration corpus (protocol OAL-CPU-01, section 7).

One corpus feeds both the numerical ranker and the Qwen fine-tuning run. Every row is a local
decision of a native-engine behaviour episode run by the frozen strongest rule R*, labelled by
the amended fork-v1 teacher (revision `fork-v1/2`, the Experiment F rulings of 14 December
2026): one snapshot at the decision's barrier, every valid candidate tried under the same four
re-keyed hidden futures with R* deciding everything else, the outcome-optimal set O (steps
1-4), then the stratum rule's own choice r if it is in O, fewer nominal input bytes, the lowest
menu index. Configuration: experiments/program/f_corpus.toml.

    python -m oal.program.f_corpus run    --profile development --out DIR [--tier T] [--jobs 8]
    python -m oal.program.f_corpus assemble DIR [--into SUBDIR]
    python -m oal.program.f_corpus audit  DIR      # leakage checks, regeneration, gates, freeze
    python -m oal.program.f_corpus verify DIR      # recompute every hash of a freeze

Order of operations, fixed before any fork:

1. Parents come from the profile's source in index order (production: `demo_seeds(4096:100000)`,
   the registered stream without the prefix entry 185 excludes; development: the integration
   namespace).
2. Each parent's stratum, family, regime and split are keyed functions of the parent alone
   (`assign`). The split is the dataset tooling's SHA-256 rule (`oal.qwen.dataset.split_of`);
   a held-out family takes the whole parent. A parent is never moved to meet a quota. A1-A3
   and hardware regimes are two independent keyed draws (return 4:3:1:4, cut equiprobable).
3. The behaviour episode is run once to list eligible decisions (an island-role node with at
   least two valid menu entries; in the judgment stratum only Experiment C's focal decision:
   the holder of the family's focal job deciding on it at its release) and
   the stratum rule's choice r at each. At most four are selected by keyed priority
   (`SELECT_SCHEME`), never by outcome.
4. The episode is replayed; at each selected barrier one snapshot, the canonical record and the
   tensors are captured, then every (candidate, salt) continuation is forked.

Quotas are filled in parent index order. Speculative parents processed in parallel past a
filled quota are discarded the same way a serial run would skip them, and parents after the one
that fills the last quota are not recorded, so neither the corpus nor its ledger and counts
depend on `--jobs`. Every parent and every selected decision appears in `ledger.jsonl` with
its status, including rejected, oversize and quota-full ones.
"""

from __future__ import annotations

import argparse
import functools
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PROGRAM = REPO / "experiments" / "program"
CONFIG = PROGRAM / "f_corpus.toml"
CORPUS_SCHEMA = "oal.f.corpus/2"
SELECT_SCHEME = "oal.f.select/1"
STRATUM_SCHEME = "oal.f.stratum/1"
FAMILY_SCHEME = "oal.f.family/1"
# Two independent keyed draws per parent: `<scheme>:return:<parent>` and `<scheme>:cut:<parent>`.
REGIME_SCHEME = "oal.f.regime/2"
# Experiment C's controlled family (scenarios/families/prereg-c-judgment.toml) is built by its
# own generator, `crates/oal-scenario/src/judgment_gen.rs`, and its manifests by the
# `oal-judgment` binary. Its "regimes" are the eight matched cells of section 4.
JUDGMENT_GENERATOR = "judgment"
JUDGMENT_BINARY = "oal-judgment"
SPLITS = ("train", "dev", "test")
# The run's protected counts (quota fill, rejections by status, oversize and loss rates, stop
# values, parents considered, cost counts): owner-only, folded into the sealed document by the
# audit. run.json holds the non-outcome provenance and pass or fail only (ruling C).
RUN_SEALED = "run_sealed.json"
OBS = ("self_job", "peers", "history", "candidates", "valid")
# Exit codes, one convention for every runner and module of the program (the launcher's
# `oal.program.launch.classify`): 0 done; 2 refused before doing anything (wrong input, stale
# pin, missing lock); 3 a registered check failed or a gate blocks (a result, never retried).
# Anything else is an infrastructure failure, which the launcher may retry.
EXIT_REFUSED = 2
EXIT_BLOCKED = 3
# The first demonstration index a production corpus uses, not the registered stream's 0: earlier
# C development pilots generated judgment outcomes for indices 0-4,095, so that whole prefix is
# excluded from every split (deviation entry 185).
PRODUCTION_START = 4096


class Refused(ValueError):
    """A refusal before anything is done: the command line reports it and exits 2 (never as
    SystemExit(str), which exits 1 and would read as an infrastructure failure)."""


def library_only_main(module: str, argv: list[str] | None = None) -> int:
    """`python -m oal.program.<module>` for an F module that has no command line of its own:
    refused (exit 2), naming the commands that exist, so nothing reads as a check that passed."""
    print(
        f"{module} has no command line: use `python -m oal.program.f_corpus audit RUN` (the "
        "sealed builder), `python -m oal.program.f_corpus verify RUN` (recompute every hash and "
        "print the rental decision), `python -m oal.program.f_seal` or "
        f"`python -m oal.program.f_score`; nothing was checked (arguments: {argv or []})",
        file=sys.stderr,
    )
    return EXIT_REFUSED


# ----------------------------------------------------------------------------
# Configuration and keyed assignment
# ----------------------------------------------------------------------------


def load_config(path: Path | str = CONFIG) -> dict:
    """Read and check the corpus configuration, resolving each stratum's families, rule and
    availability (`_families`, `_available`, `_reason`)."""
    from oal.ranker.demonstrations import FORK_V1_REVISION, FORK_V1_SALTS, TIE_BREAK

    with Path(path).open("rb") as fh:
        cfg = tomllib.load(fh)
    if cfg.get("schema") != 2 or cfg.get("teacher") != "fork-v1":
        raise ValueError(f"{path}: schema 2 with teacher fork-v1 expected")
    if cfg.get("teacher_revision") != FORK_V1_REVISION:
        raise ValueError(f"{path}: teacher_revision must be {FORK_V1_REVISION}")
    if tuple(cfg.get("tie_break", ())) != TIE_BREAK:
        raise ValueError(f"{path}: tie_break must be {list(TIE_BREAK)} (the teacher's constant)")
    if cfg.get("salts") != list(FORK_V1_SALTS):
        raise ValueError(f"fork-v1 uses exactly the salts {list(FORK_V1_SALTS)} in order")
    names = [s["name"] for s in cfg["strata"]]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: a stratum name repeats")
    if sum(s["kind"] == "holdout" for s in cfg["strata"]) > 1:
        raise ValueError("at most one holdout stratum")
    for prof in cfg["profiles"].values():
        for t in prof["tiers"]:
            if t not in cfg["tiers"]:
                raise ValueError(f"profile tier {t} is not defined")
        if prof["default_tier"] not in prof["tiers"]:
            raise ValueError("a profile's default tier must be one of its tiers")
    for name, prof in cfg["profiles"].items():
        why = stream_range_problem(prof)
        if why:
            raise ValueError(f"{path}: profile {name}: {why}")
    if "full" not in cfg["tiers"]:
        raise ValueError("the full tier fixes the stratum weights and must exist")
    cfg["_path"] = str(Path(path).resolve())
    cfg["_rules"] = load_rules(cfg)
    for s in cfg["strata"]:
        _resolve_stratum(cfg, s)
    return cfg


def _program_path(p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else PROGRAM / p


def _repo_path(p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else REPO / p


def load_rules(cfg: dict) -> dict:
    """The rule specifications, read from the frozen files with no default: `rstar` (required)
    and `rstar_age` (None while its file is missing)."""
    path = _program_path(cfg["rstar_file"])
    if not path.is_file():
        raise Refused(f"{path} is missing: run experiments/program/run_a.sh dev first")
    doc = json.loads(path.read_text())
    if doc.get("schema") != "oal.program.a.rstar/1" or not isinstance(doc.get("rstar"), str):
        raise Refused(f"{path}: expected schema oal.program.a.rstar/1 with an `rstar` spec")
    rules = {"rstar": doc["rstar"], "rstar_age": None}
    files = {"rstar": str(path)}
    age = _program_path(cfg["rstar_age_file"])
    if age.is_file():
        d = json.loads(age.read_text())
        key = cfg["rstar_age_key"]
        if not isinstance(d.get(key), str):
            raise Refused(f"{age}: expected an `{key}` rule spec")
        rules["rstar_age"] = d[key]
        files["rstar_age"] = str(age)
    return rules | {"_files": files}


def _resolve_stratum(cfg: dict, s: dict) -> None:
    if s["kind"] not in ("ordinary", "holdout"):
        raise ValueError(f"stratum {s['name']}: kind must be ordinary or holdout")
    if s.get("regimes") not in ("mix", "family"):
        raise ValueError(f"stratum {s['name']}: regimes must be mix or family")
    if s.get("focal_rule") not in ("rstar", "rstar_age"):
        raise ValueError(f"stratum {s['name']}: focal_rule must be rstar or rstar_age")
    if "families_glob" in s:
        files = sorted(glob.glob(str(_repo_path(s["families_glob"]))))
        fams = []
        for f in files:
            with open(f, "rb") as fh:
                fams.append({"file": f, "name": tomllib.load(fh)["family"]["name"]})
    else:
        fams = [dict(f) for f in s.get("families", [])]
    reason = ""
    missing = [f["file"] for f in fams if not _repo_path(f["file"]).is_file()]
    if not fams:
        reason = f"no family file matches {s.get('families_glob', s.get('families'))}"
    elif missing:
        reason = f"family files missing: {missing}"
    elif cfg["_rules"][s["focal_rule"]] is None:
        reason = f"{cfg['rstar_age_file']} (R*_age) is missing"
    if not reason and any(is_judgment(_family_doc(f)) for f in fams):
        focal = s.get("focal") or {}
        if s["regimes"] != "family" or not {"role", "job", "trigger"} <= set(focal):
            raise ValueError(
                f"stratum {s['name']}: the judgment family needs regimes = 'family' and "
                "focal = {role, job, trigger}"
            )
    s["_families"] = fams
    s["_available"] = not reason
    s["_reason"] = reason
    s["_rule"] = cfg["_rules"][s["focal_rule"]]


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(Path(cfg["_path"]).read_bytes()).hexdigest()


def ordinary(cfg: dict) -> list[dict]:
    return [s for s in cfg["strata"] if s["kind"] == "ordinary"]


def holdout_stratum(cfg: dict) -> dict | None:
    return next((s for s in cfg["strata"] if s["kind"] == "holdout"), None)


def stratum(cfg: dict, name: str) -> dict:
    return next(s for s in cfg["strata"] if s["name"] == name)


def profile_tier(cfg: dict, profile: str, tier: str | None) -> str:
    prof = cfg["profiles"][profile]
    tier = tier or prof["default_tier"]
    if tier not in prof["tiers"]:
        raise Refused(f"tier {tier} is not allowed for the {profile} profile: {prof['tiers']}")
    return tier


def quotas(cfg: dict, tier: str) -> dict[tuple[str, str], int]:
    """Accepted rows per (split, stratum) for a tier: ordinary splits shared equally by the
    ordinary strata, the holdout quota to the holdout stratum. Unavailable strata keep their
    quota (it becomes the recorded shortfall)."""
    q = cfg["tiers"][tier]
    out: dict[tuple[str, str], int] = {}
    ords = ordinary(cfg)
    for split in SPLITS:
        if q[split] % len(ords):
            raise ValueError(f"quota {split}={q[split]} is not divisible by {len(ords)} strata")
        for s in ords:
            out[(split, s["name"])] = q[split] // len(ords)
    h = holdout_stratum(cfg)
    if h is not None:
        out[(holdout_split(h), h["name"])] = q["holdout"]
    return out


def holdout_split(stratum: dict) -> str:
    return f"holdout-{stratum['holdout_name']}"


def keyed_u64(scheme: str, *parts: Any) -> int:
    text = ":".join([scheme, *(str(p) for p in parts)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def keyed_unit(scheme: str, *parts: Any) -> float:
    return keyed_u64(scheme, *parts) / 2.0**64


def _pick(u: float, weighted: list[tuple[Any, float]]) -> Any:
    total = math.fsum(w for _, w in weighted)
    acc = 0.0
    for item, w in weighted:
        acc += w / total
        if u < acc:
            return item
    return weighted[-1][0]


def _family_doc(f: dict) -> dict:
    return _read_family(str(_repo_path(f["file"])), f["name"])


@functools.lru_cache(maxsize=64)
def _read_family(path: str, name: str) -> dict:
    with open(path, "rb") as fh:
        doc = tomllib.load(fh)
    if doc["family"]["name"] != name:
        raise ValueError(f"{path}: family name {doc['family']['name']} != {name}")
    return doc


def is_judgment(doc: dict) -> bool:
    """Whether a family file is built by Experiment C's judgment generator."""
    return doc["family"].get("generator") == JUDGMENT_GENERATOR


def judgment_cells(doc: dict) -> list[tuple[str, float]]:
    """The eight matched cells of the judgment family with their section 4 weights, in the
    generator's canonical order (`JudgmentFamily::cells`, `Cell::label`, `weight_ppm`): an equal
    mixture of ages and actual loads, adverts accurate with the age's conditional accuracy
    (90% at 2 s, 50% at 90 s), so 0.225 per accurate fresh cell, 0.025 per inaccurate fresh cell
    and 0.125 per stale cell."""
    c = doc["cells"]
    ages = list(c["ages_s"])
    if len(ages) != 2:
        raise ValueError("the judgment family has exactly two advertisement ages")
    out = []
    for age in ages:
        acc = int(c["fresh_accuracy_ppm"] if age == ages[0] else c["stale_accuracy_ppm"])
        for adv in ("empty", "busy"):
            for act in ("empty", "busy"):
                p = acc if adv == act else 1_000_000 - acc
                out.append((f"age{age}-adv_{adv}-act_{act}", (p // 4) / 1e6))
    if abs(math.fsum(w for _, w in out) - 1.0) > 1e-12:
        raise ValueError("the judgment cell weights must sum to one")
    return out


def regime_of(cfg: dict, s: dict, f: dict, parent: str) -> str:
    """The parent's regime in family `f` of stratum `s`. `mix`: return condition and cut
    length are independent keyed draws with the configured weights (labels `cNN_<return>`);
    `family`: the family file's own regime probabilities. For Experiment C's judgment family
    (`regimes = "family"` only) the regime is one of its eight cells, drawn with the section 4
    weights (`judgment_cells`): the protocol's judgment mixture."""
    doc = _family_doc(f)
    if is_judgment(doc):
        if s["regimes"] != "family":
            raise ValueError(f"{f['file']}: the judgment family takes regimes = 'family'")
        return _pick(keyed_unit(REGIME_SCHEME, "family", parent), judgment_cells(doc))
    labels = [r["label"] for r in doc["regimes"]]
    if s["regimes"] == "family":
        weighted = [(r["label"], float(r["probability"])) for r in doc["regimes"]]
        return _pick(keyed_unit(REGIME_SCHEME, "family", parent), weighted)
    mix = cfg["regime_mix"]
    ret = _pick(keyed_unit(REGIME_SCHEME, "return", parent), list(mix["return"].items()))
    cut = _pick(keyed_unit(REGIME_SCHEME, "cut", parent), list(mix["cut"].items()))
    label = f"{cut}_{ret}"
    if label not in labels:
        raise ValueError(f"{f['file']}: the regime mix needs regime {label}")
    return label


@dataclass(frozen=True)
class Assignment:
    parent: str
    stratum: str
    kind: str
    available: bool
    split: str
    family_file: str | None
    family: str | None
    regime: str | None


def assign(cfg: dict, parent: str, _cache: dict | None = None) -> Assignment:
    """Stratum, family, regime and split of a parent: keyed on the parent only. The stratum
    weights are the full tier's quotas whatever tier runs."""
    from oal.qwen.dataset import split_of

    q = cfg["tiers"]["full"]
    ords = ordinary(cfg)
    weights = [(s, (q["train"] + q["dev"] + q["test"]) / len(ords)) for s in ords]
    h = holdout_stratum(cfg)
    if h is not None:
        weights.append((h, float(q["holdout"])))
    s = _pick(keyed_unit(STRATUM_SCHEME, parent), weights)
    split = holdout_split(s) if s["kind"] == "holdout" else split_of(parent)
    if not s["_available"]:
        return Assignment(parent, s["name"], s["kind"], False, split, None, None, None)
    fams = s["_families"]
    f = (
        fams[0]
        if len(fams) == 1
        else _pick(keyed_unit(FAMILY_SCHEME, parent), [(x, 1.0) for x in fams])
    )
    key = (s["name"], f["name"], parent)
    cache = _cache if _cache is not None else {}
    if key not in cache:
        cache[key] = regime_of(cfg, s, f, parent)
    return Assignment(
        parent, s["name"], s["kind"], True, split, str(_repo_path(f["file"])), f["name"], cache[key]
    )


def stream_range_problem(prof: dict, reg: dict | None = None) -> str | None:
    """Why a profile drawn from a keyed stream of the seed registry is not that stream from
    :data:`PRODUCTION_START` (the prefix entry 185 excludes) to its registered stop, or None.
    Any other start, a stop before or past the registered index cap and an unregistered stream
    are refused. A profile drawn from an integer namespace is not checked here."""
    if "stream" not in prof:
        return None
    from oal.program import seeds as registry

    reg = registry.load() if reg is None else reg
    e = next((s for s in reg.get("stream", []) if s["name"] == prof["stream"]), None)
    if e is None or e.get("function") != "demo_seeds":
        return f"stream {prof['stream']!r} is not a registered demonstration stream"
    lo, hi = int(e["start"]), int(e["stop"])
    start, stop = int(prof["start"]), int(prof["stop"])
    if start != PRODUCTION_START or not lo <= start < hi:
        return (
            f"it starts at index {start}, not {PRODUCTION_START}: of the registered stream "
            f"{prof['stream']} ({lo}-{hi - 1}) only indices from {PRODUCTION_START} are eligible "
            "(entry 185)"
        )
    if stop != hi:
        return f"it stops at index {stop}, not at the registered index cap {hi}"
    return None


def outside_source(cfg: dict, profile: str, parents) -> list[str]:
    """The parents (seeds, as strings) that are not among the profile's source parents, joined
    by parent seed, never by position: a row or descendant of an excluded or unregistered
    parent is named whatever index it claims."""
    eligible = {str(seed) for _, seed in source_parents(cfg, profile)}
    return sorted({str(p) for p in parents} - eligible, key=lambda p: (len(p), p))


def source_parents(cfg: dict, profile: str) -> list[tuple[int, int]]:
    """(index, parent seed) of the profile's source, in index order: production starts at
    :data:`PRODUCTION_START`, so a position in this list is not an index."""
    from oal.env import demo_seeds

    src = cfg["profiles"][profile]
    idx = range(int(src["start"]), int(src["stop"]))
    if "stream" in src:
        if src["stream"] != "demonstrations":
            raise ValueError("only the demonstrations stream is a corpus source")
        return list(zip(idx, (int(s) for s in demo_seeds(idx)), strict=True))
    return [(i, i) for i in idx]


def source_namespace(cfg: dict, profile: str) -> str:
    src = cfg["profiles"][profile]
    return src.get("stream") or src["namespace"]


# ----------------------------------------------------------------------------
# One parent (runs in a worker process)
# ----------------------------------------------------------------------------


def oal_binary() -> Path:
    env = os.environ.get("OAL_BIN")
    if env:
        return Path(env)
    target = os.environ.get("CARGO_TARGET_DIR", str(REPO / "target"))
    return Path(target) / "release" / "oal"


def judgment_binary(binary: Path) -> Path:
    """`oal-judgment`, built beside `oal` (same cargo target)."""
    return Path(binary).parent / JUDGMENT_BINARY


def check_judgment_binary(cfg: dict, binary: Path) -> None:
    """With the judgment stratum available, `oal-judgment` must exist beside `oal` and accept
    the frozen R*: its construction and its continuations are built for one R*
    (`judgment_gen::RSTAR`), and it refuses any other rather than disagree silently."""
    for st in cfg["strata"]:
        if not st["_available"]:
            continue
        for f in st["_families"]:
            if not is_judgment(_family_doc(f)):
                continue
            jb = judgment_binary(binary)
            if not jb.exists():
                raise Refused(f"{jb} not found: build oal-cli (cargo build --release)")
            cmd = [str(jb), "identity", "--rstar", cfg["_rules"]["rstar"]]
            cmd += ["--family", str(_repo_path(f["file"]))]
            out = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if out.returncode != 0:
                raise Refused(f"stratum {st['name']}: {out.stderr.strip()[-500:]}")


# The parent whose judgment manifest `check_judgment_module` compares: an integration
# (development) parent, never a held-out one.
JUDGMENT_CHECK_PARENT = 1000


def check_judgment_module(cfg: dict, binary: Path) -> None:
    """With the judgment stratum available, the native module's in-process judgment generator
    (`oal_engine.JudgmentFamily`, which builds the stratum's parents) must be built for the
    frozen R*, as `check_judgment_binary` requires of `oal-judgment`: its manifest for a
    development parent names R* as every role's policy and is byte-identical to
    `oal-judgment manifest` for the same parent and cell."""
    for st in cfg["strata"]:
        if not st["_available"]:
            continue
        for f in st["_families"]:
            doc = _family_doc(f)
            if not is_judgment(doc):
                continue
            jf = _judgment_family(str(_repo_path(f["file"])))
            if jf is None:
                continue  # no in-process generator: the binary builds every parent
            cell = judgment_cells(doc)[0][0]
            text = jf.manifest(cell, JUDGMENT_CHECK_PARENT)
            rstar = cfg["_rules"]["rstar"]
            if tomllib.loads(text)["policy"]["default"] != rstar:
                raise Refused(
                    f"stratum {st['name']}: the native module's judgment generator is built for "
                    f"another R* than the frozen {rstar}"
                )
            given = generate_manifest(
                binary, str(_repo_path(f["file"])), f["name"], cell, JUDGMENT_CHECK_PARENT
            )
            if text != given:
                raise Refused(
                    f"stratum {st['name']}: the native module's judgment manifest is not "
                    "oal-judgment's (another build)"
                )


@functools.lru_cache(maxsize=16)
def _split_families(families_dir: str):
    import oal_engine

    if hasattr(oal_engine, "SplitFamilies"):
        return oal_engine.SplitFamilies(families_dir)
    return None


@functools.lru_cache(maxsize=16)
def _judgment_family(family_file: str):
    import oal_engine

    if hasattr(oal_engine, "JudgmentFamily"):
        return oal_engine.JudgmentFamily(family_file)
    return None


@functools.lru_cache(maxsize=1)
def _cached_native_layout() -> dict:
    from oal.env import native_layout

    return native_layout()


def generate_manifest(binary: Path, family_file: str, family: str, regime: str, seed: int) -> str:
    """The parent's manifest: `oal episode` for the split families, `oal-judgment manifest`
    (the regime is the cell) for Experiment C's judgment family. The audit's selected-barrier
    probe reads parents through these binaries and the text path, apart from the generator's
    in-process episodes (`_generate_episode`)."""
    if is_judgment(_read_family(str(family_file), family)):
        cmd = [str(judgment_binary(binary)), "manifest", "--parent", str(seed)]
        cmd += ["--cell", regime, "--family", str(family_file)]
    else:
        cmd = [str(binary), "episode", "--families", str(Path(family_file).parent)]
        cmd += ["--family", family, "--regime", regime, "--seed", str(seed)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise GeneratorRejected(out.stderr.strip()[-500:])
    return out.stdout


def _generate_episode(
    binary: Path, family_file: str, family: str, regime: str, seed: int, rule: str
):
    """Return `(env_source, manifest_text, assets, focal_ep)` using pre-resolved native
    episodes when available so neither behaviour nor fork environments re-parse TOML."""
    overrides = {"policy.default": rule}
    if is_judgment(_read_family(str(family_file), family)):
        jf = _judgment_family(str(family_file))
        if jf is not None and hasattr(jf, "episode_with_text"):
            try:
                ep = jf.episode_with_text(regime, int(seed), overrides)
            except RuntimeError as e:
                raise GeneratorRejected(str(e)[-500:]) from e
            return ep, ep.text, ep.all_assets, ep
    else:
        sf = _split_families(str(Path(family_file).parent))
        if sf is not None and hasattr(sf, "episode_with_text"):
            try:
                ep = sf.episode_with_text(family, regime, int(seed), overrides)
            except RuntimeError as e:
                raise GeneratorRejected(str(e)[-500:]) from e
            return ep, ep.text, ep.all_assets, ep
    manifest = generate_manifest(binary, family_file, family, regime, seed)
    return manifest, manifest, role_assets(manifest), None


def _resolve_focal_from_ep(focal: dict | None, ep, manifest: str) -> dict | None:
    if focal is None:
        return None
    if ep is not None and hasattr(ep, "focal_job"):
        try:
            holder, time_us, value = ep.focal_job(int(focal["job"]))
        except ValueError as e:
            raise GeneratorRejected(str(e)) from e
        if holder != focal["role"]:
            raise GeneratorRejected(f"the focal job is held by {holder}, not {focal['role']}")
        return {
            "role": focal["role"],
            "job": int(focal["job"]),
            "trigger": focal["trigger"],
            "time_us": int(time_us),
            "value": int(value),
        }
    return resolve_focal(focal, manifest)


class GeneratorRejected(RuntimeError):
    pass


def role_assets(manifest: str) -> dict[str, int]:
    doc = tomllib.loads(manifest)
    return {r["role"]: int(r["asset"]) for r in doc["population"]["roles"]}


def resolve_focal(focal: dict | None, manifest: str) -> dict | None:
    """The stratum's focal decision made concrete for one manifest. `focal = {job, role,
    trigger}` is Experiment C's focal decision (`oal-judgment`'s `drive_to_focal`): the holder
    of the job with id `job` deciding on that job, by `trigger`, at the job's release time. The
    holder must be `role`. Returns the role, the decision time in microseconds, the job's value
    (a record names its job by value, not id) and the trigger."""
    if focal is None:
        return None
    doc = tomllib.loads(manifest)
    jobs = [j for j in doc["scenario"]["jobs"] if int(j["first_id"]) == int(focal["job"])]
    if len(jobs) != 1:
        raise GeneratorRejected(f"the manifest has {len(jobs)} job blocks with id {focal['job']}")
    (job,) = jobs
    if job["holder"] != focal["role"]:
        raise GeneratorRejected(f"the focal job is held by {job['holder']}, not {focal['role']}")
    return {
        "role": focal["role"],
        "job": int(focal["job"]),
        "trigger": focal["trigger"],
        "time_us": round(float(job["release_s"]) * 1_000_000),
        "value": job["value"],
    }


_FLEET_LINE = re.compile(r'^fleet = "(/[^"\n]*)"$', re.MULTILINE)


def portable_manifest(text: str) -> str:
    """The manifest text with an absolute fleet path inside this checkout written relative to
    the scenarios directory, as the family files write it (and as the engine hashes it,
    `oal_scenario::portable_population`): what the ledger's `manifest_sha256` hashes, so it does
    not depend on where the checkout is. Any other text is returned unchanged."""
    repo = os.path.realpath(REPO)
    base = os.path.realpath(REPO / "scenarios")

    def sub(m: re.Match) -> str:
        path = os.path.realpath(m.group(1))
        if os.path.commonpath([path, repo]) != repo:
            return m.group(0)
        return f'fleet = "{Path(os.path.relpath(path, base)).as_posix()}"'

    return _FLEET_LINE.sub(sub, text)


def _sha(b: bytes | str) -> str:
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def _canon(obj: Any) -> bytes:
    from oal.qwen.canonical import canonical_bytes

    return canonical_bytes(obj)


def factory_for(manifest: str, rule: str, workers: int):
    from oal.env import make_env

    def f(n: int):
        return make_env(
            manifest,
            n,
            controlled="all",
            workers=workers,
            backend="native",
            overrides={"policy.default": rule},
        )

    return f


def behaviour_pass(
    env,
    seed: int,
    rule: str,
    focal_rule: str,
    asset_role: dict[int, str],
    roles: tuple[str, ...],
    min_actions: int,
    focal: dict | None,
):
    """Run the behaviour episode with R* (`rule`). Returns the eligible decisions as
    (barrier, node, seq, r, role, n_valid), the number of decisions, barriers and the outcome.

    r is `focal_rule`'s own choice at that decision, computed from the pre-decision local record
    (rule policies keep no memory: the choice is a function of the row). Eligible: a node with
    a role in `roles` and at least `min_actions` valid entries; with `focal` (judgment, made
    concrete by `resolve_focal`) only the first such decision of the focal role at the focal
    job's release time, with the focal trigger, on a job of the focal job's value. When the
    focal rule differs from R*, the focal rule applies the eligible decision in behaviour
    too."""
    from oal.env import outcome_rows

    b = env.reset(np.array([seed], np.uint64))
    barrier, rows, eligible = 0, 0, []
    focal_done = False
    while len(b):
        ch = np.asarray(env.rule_choices(rule), np.int16).copy()
        idx = [
            i
            for i in range(len(b))
            if asset_role.get(int(b.keys[i, 1])) in roles and int(b.valid[i].sum()) >= min_actions
        ]
        if focal is not None:
            keep = []
            cand = (
                []
                if focal_done
                else [i for i in idx if asset_role[int(b.keys[i, 1])] == focal["role"]]
            )
            recs = env.records_json(cand) if cand else []
            for i, rec in zip(cand, recs, strict=True):
                rec = json.loads(rec)
                if (
                    rec["now"] == focal["time_us"]
                    and rec["trigger"] == focal["trigger"]
                    and rec["job"]["value"] == focal["value"]
                ):
                    keep.append(i)
                    focal_done = True
                    break
            idx = keep
        if idx:
            fch = ch if focal_rule == rule else np.asarray(env.rule_choices(focal_rule), np.int16)
            for i in idx:
                node, seq = int(b.keys[i, 1]), int(b.keys[i, 2])
                r = int(fch[i])
                eligible.append((barrier, node, seq, r, asset_role[node], int(b.valid[i].sum())))
                ch[i] = r
        rows += len(b)
        b = env.step(ch)
        barrier += 1
    (out,) = outcome_rows(env.outcomes())
    return eligible, rows, barrier, out


def join_check(record: dict, tensors: dict[str, np.ndarray], layout: dict, time_us: int) -> list:
    """Problems joining a canonical record with the tensor row of the same barrier row."""
    cols = {b["name"]: [c["name"] for c in b.get("columns", [])] for b in layout["blocks"]}
    sj = dict(zip(cols["self_job"], tensors["self_job"], strict=True))
    errs = []
    if record["now"] != time_us:
        errs.append("record now differs from the row's observation time")
    k = 3_600_000_000
    now = record["now"]
    if not math.isclose(float(sj["clock"]), now / (abs(now) + k), rel_tol=1e-5, abs_tol=1e-6):
        errs.append("self_job.clock does not encode record.now")
    n = len(record["candidates"])
    valid = tensors["valid"]
    if int(valid.sum()) != n or not bool(valid[:n].all()):
        errs.append("valid is not the record's candidate prefix")
    cc = cols["candidates"]
    for i, c in enumerate(record["candidates"]):
        row = dict(zip(cc, tensors["candidates"][i], strict=True))
        a = c["action"]
        tag = a if isinstance(a, str) else next(iter(a))
        want = {
            "run_local": tag == "run_local",
            "offer": tag == "offer",
            "query": tag == "query",
            "defer": tag == "defer",
            "procedure": tag == "procedure",
        }
        if any(float(row[name]) != float(v) for name, v in want.items()):
            errs.append(f"candidate {i}: action one-hot differs from the record")
        peer = a[tag].get("peer") if isinstance(a, dict) and isinstance(a[tag], dict) else None
        tgt = 0.0 if peer is None else (peer + 1) / 4
        if not math.isclose(float(row["target"]), tgt, abs_tol=1e-6):
            errs.append(f"candidate {i}: target alias differs from the record")
        for name in ("finish", "staged", "slack"):
            if float(row[f"{name}_present"]) != float(c["estimate"][name] is not None):
                errs.append(f"candidate {i}: {name}_present differs from the record")
    return errs


def process_parent(task: dict) -> dict:
    """Behaviour, selection, capture and forks of one parent. Retries a failure twice with
    identical inputs and keeps the failure records."""
    failures = []
    for _attempt in range(3):
        try:
            return _process_parent(task) | {"failures": failures}
        except GeneratorRejected as e:
            return {"index": task["index"], "status": "generator_rejected", "reason": str(e)}
        except Exception as e:  # noqa: BLE001 - engine or process failure: retry identically
            failures.append(f"{type(e).__name__}: {e}"[:500])
    return {"index": task["index"], "status": "engine_error", "failures": failures}


def _process_parent(task: dict) -> dict:
    from oal.env import DecisionBatch
    from oal.qwen.dataset import byte_length, validate_row
    from oal.ranker.demonstrations import (
        FORK_V1,
        FORK_V1_REVISION,
        SHARE_TIE_TOLERANCE,
        TIE_BREAK,
        EngineRule,
        Focal,
        candidate_means,
        fork_continuations,
        fork_v1_label,
        tensor_row_sha256,
        transferred_input_bytes,
    )

    t0 = time.perf_counter()
    seed, parent, rule, focal_rule = task["seed"], task["parent"], task["rule"], task["focal_rule"]
    env_src, manifest, assets, ep_obj = _generate_episode(
        Path(task["oal_bin"]), task["family_file"], task["family"], task["regime"], seed, rule
    )
    asset_role = {a: r for r, a in assets.items()}
    f = factory_for(env_src, rule, 1)
    env = f(1)
    physics = str(env.physics_digest)
    eligible, n_rows, n_barriers, beh = behaviour_pass(
        env,
        seed,
        rule,
        focal_rule,
        asset_role,
        tuple(task["decision_roles"]),
        task["min_feasible_actions"],
        _resolve_focal_from_ep(task.get("focal"), ep_obj, manifest),
    )
    info = {(n, s): (r, role, nv) for _, n, s, r, role, nv in eligible}
    prio = {(n, s): keyed_u64(SELECT_SCHEME, parent, n, s) for _, n, s, *_ in eligible}
    chosen = sorted(eligible, key=lambda e: (prio[(e[1], e[2])], e[1], e[2]))
    chosen = chosen[: task["max_decisions_per_parent"]]
    t_beh = time.perf_counter() - t0

    # Replay with the same choices; capture snapshot, record and tensors at each selected
    # barrier.
    want: dict[int, list] = {}
    for barrier, n, s, *_ in chosen:
        want.setdefault(barrier, []).append((n, s))
    captured: dict[tuple[int, int], dict] = {}
    b = env.reset(np.array([seed], np.uint64))
    barrier = 0
    remaining = len(want)
    has_run_to_end = hasattr(env, "run_to_end_with_rule")
    while len(b):
        if barrier in want:
            blob = env.snapshot(0)
            batch_b = b if isinstance(b, DecisionBatch) else DecisionBatch.coerce(b)
            for n, s in want[barrier]:
                (i,) = np.flatnonzero((b.keys[:, 1] == n) & (b.keys[:, 2] == s))
                rec_json = env.records_json([int(i)])[0]
                captured[(n, s)] = {
                    "barrier": barrier,
                    "blob": blob,
                    "record_json": rec_json,
                    "tensors": {k: np.array(getattr(b, k)[i]) for k in OBS},
                    "tensor_sha256": tensor_row_sha256(batch_b, int(i)),
                    "time_us": int(b.time_us[i]),
                    "valid": [int(x) for x in np.flatnonzero(b.valid[i])],
                }
            remaining -= 1
            if remaining == 0 and focal_rule == rule and has_run_to_end:
                env.run_to_end_with_rule(rule)
                break
        if focal_rule != rule:
            ch = np.asarray(env.rule_choices(rule), np.int16).copy()
            for i in range(len(b)):
                key = (int(b.keys[i, 1]), int(b.keys[i, 2]))
                if key in info:
                    ch[i] = info[key][0]
        else:
            ch = env.rule_choices(rule)
        b = env.step(ch)
        barrier += 1
    (replay,) = [o for o in _outcomes(env)]
    if replay["digest"] != beh["digest"]:
        raise RuntimeError("the behaviour replay diverged from the first pass")

    t1 = time.perf_counter()
    keys = [(n, s) for _, n, s, *_ in chosen]
    focals = [
        Focal(n, s, captured[(n, s)]["blob"], tuple(captured[(n, s)]["valid"])) for n, s in keys
    ]
    # R* explicitly decides every other simultaneous and every later choice (never abstention).
    forks = fork_continuations(
        factory_for(env_src, rule, task["fork_workers"]),
        focals,
        tuple(task["salts"]),
        EngineRule(rule),
    )
    t_fork = time.perf_counter() - t1
    layout = _cached_native_layout()

    rows = []
    for (n, s), fr in zip(keys, forks["focals"], strict=True):
        cap = captured[(n, s)]
        r_action, role, n_valid = info[(n, s)]
        record = json.loads(cap["record_json"])
        audit = {
            "parent_index": task["index"],
            "source": task["source"],
            "split": task["split"],
            "node": n,
            "seq": s,
            "role": role,
            "n_valid": n_valid,
            "assets": assets,
            "barrier": cap["barrier"],
            "time_us": cap["time_us"],
            "selection_priority": prio[(n, s)],
            "snapshot_sha256": _sha(cap["blob"]),
            "record_sha256": _sha(_canon(record)),
            "tensor_sha256": cap["tensor_sha256"],
            "physics_digest": physics,
            "behaviour_digest": beh["digest"],
            "prefork_record_identical": fr["record_json"] == cap["record_json"],
            "prefork_tensor_identical": fr["tensor_sha256"] == cap["tensor_sha256"],
            "prefork_all_slots_identical": fr["prefork_identical"],
            "join_errors": join_check(record, cap["tensors"], layout, cap["time_us"]),
            "requested_applied": [[c["id"], c["applied_as"]] for c in fr["candidates"]],
            "candidate_applied": all(all(c["applied"]) for c in fr["candidates"]),
            "continuation_digests": [c["digest"] for c in fr["candidates"]],
            "continuation_digests_sha256": _sha(_canon([c["digest"] for c in fr["candidates"]])),
        }
        cands = []
        for c in fr["candidates"]:
            e = {
                "id": c["id"],
                "input_bytes": transferred_input_bytes(record, c["id"]),
                "share": c["share"],
                "receipt": c["receipt"],
                "trouble": c["trouble"],
                "violation": c["violation"],
            }
            cands.append(e | {"mean": candidate_means(e)})
        # Did the four hidden futures differ at all (any continuation digest), and did
        # they change a scored outcome of some candidate?
        audit["salt_changed_episode"] = any(len(set(c["digest"])) > 1 for c in fr["candidates"])
        audit["salt_changed_outcome"] = any(
            len(set(zip(c["share"], c["receipt"], c["trouble"], c["violation"], strict=True))) > 1
            for c in cands
        )
        menu = [c["id"] for c in record["candidates"]]
        label = fork_v1_label(cands, SHARE_TIE_TOLERANCE, r_action, TIE_BREAK)
        decisive = label is not None and len(label["optimal"]) < len(menu)
        weight = (
            float(task["qwen_decisive_train"]) if decisive and task["split"] == "train" else 1.0
        )
        row = {
            "schema": 1,
            "parent": parent,
            "episode": task["regime"],
            "decision": f"n{n}s{s}",
            "local": record,
            "target": None if label is None else label["target"],
            "teacher": FORK_V1,
            "weight": weight,
            "family": task["family"],
            "stratum": task["stratum"],
            "regime": task["regime"],
            "fork": {
                "revision": FORK_V1_REVISION,
                "rule": rule,
                "focal_rule": task["focal_rule_name"],
                "focal_rule_spec": focal_rule,
                "rule_action": r_action,
                "continuation": f"rule/{rule}",
                "salts": list(task["salts"]),
                "tie_tolerance": SHARE_TIE_TOLERANCE,
                "tie_break": list(TIE_BREAK),
                "candidates": cands,
                "label": label,
                "decisive": decisive,
                "audit": audit,
            },
        }
        status = "ok"
        detail = ""
        length = None
        if label is None:
            status = "all_candidates_violate"
        elif r_action not in menu:
            status, detail = "rule_choice_invalid", f"r = {r_action} is not in the menu {menu}"
        elif not audit["candidate_applied"]:
            status, detail = "not_applied", f"requested/applied {audit['requested_applied']}"
        elif not (
            audit["prefork_record_identical"]
            and audit["prefork_tensor_identical"]
            and audit["prefork_all_slots_identical"]
        ):
            status = "prefork_mismatch"
        elif audit["join_errors"]:
            status = "join_error"
            detail = "; ".join(audit["join_errors"])
        else:
            errors = validate_row(row)
            if errors:
                status, detail = "invalid_row", "; ".join(errors)
            else:
                length = byte_length(row)
                if length > task["max_length"]:
                    status = "oversize"
                    detail = f"{length} > {task['max_length']} utf8 bytes"
        rows.append(
            {
                "row": row,
                "status": status,
                "detail": detail,
                "length": length,
                "tensors": cap["tensors"],
            }
        )
    return {
        "index": task["index"],
        "status": "processed",
        "physics_digest": physics,
        "manifest_sha256": _sha(portable_manifest(manifest)),
        "assets": assets,
        "behaviour": {
            "split_share": float(beh["split_share"]),
            "digest": beh["digest"],
            "decisions": n_rows,
            "barriers": n_barriers,
            "hard_violations": int(beh["hard_violations"]),
        },
        "eligible": len(eligible),
        "selected": len(chosen),
        "rows": rows,
        "fork_transitions": forks["fork_transitions"],
        "continuations": forks["continuations"],
        "seconds": {"behaviour": t_beh, "fork": t_fork, "total": time.perf_counter() - t0},
    }


def _outcomes(env):
    from oal.env import outcome_rows

    return outcome_rows(env.outcomes())


def _init_worker() -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"


# ----------------------------------------------------------------------------
# The run: dispatch in index order, commit in index order
# ----------------------------------------------------------------------------


def stratum_task(cfg: dict, a: Assignment) -> dict:
    """The per-parent fields of a task: assignment, the stratum's focal rule and focal
    definition."""
    st = stratum(cfg, a.stratum)
    return {
        "parent": a.parent,
        "split": a.split,
        "stratum": a.stratum,
        "family": a.family,
        "family_file": a.family_file,
        "regime": a.regime,
        "focal_rule": st["_rule"],
        "focal_rule_name": st["focal_rule"],
        "focal": st.get("focal"),
    }


# ----------------------------------------------------------------------------
# Resuming F: the generation record
# ----------------------------------------------------------------------------

# The generation's outputs, each written to a temporary name and renamed into place (rows.jsonl
# last), then GENERATION, written the same way, binds them: their SHA-256 and what they were
# generated under (the program freeze the directory is bound to, the configuration, the rules,
# the profile, tier and parent cap). A directory without a valid record holds an interrupted
# generation, which restarts from nothing (generation is a pure function of the binding, so it
# reproduces the same bytes).
GENERATION = "generation.json"
GENERATION_SCHEMA = "oal.f.generation/1"
GENERATED = ("tensors.npz", "ledger.jsonl", RUN_SEALED, "run.json", "rows.jsonl")
# Files of the directory a restart keeps: the program freeze binding program_freeze wrote for
# this invocation (and the earlier bindings a development rebinding set aside).
KEEP_ON_RESTART = ("freeze-binding.json", "freeze-binding.*.json")
# A corpus whose sealed contents were opened, or locked against, is never regenerated or
# re-audited: f_seal's model lock and unsealing log.
USED = ("model_lock.json", "sealed/unsealed.jsonl")


def generation_binding(
    cfg: dict, profile: str, tier: str, max_parents: int | None, out: Path
) -> dict:
    """What a generation is bound to: rerunning with the same binding gives the same bytes."""
    from oal.program import freeze as programfreeze

    bound = programfreeze.binding(out) or {}
    rules = cfg["_rules"]
    return {
        "profile": profile,
        "tier": tier,
        "max_parents": max_parents,
        "source": source_namespace(cfg, profile),
        "config_sha256": config_sha256(cfg),
        "rule_files_sha256": {
            k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in rules["_files"].items()
        },
        "program_freeze_fingerprint": bound.get("fingerprint"),
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_record(path: Path) -> dict | None:
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def generation_problems(out: Path, binding: dict | None = None) -> list[str]:
    """Why the generation in `out` is not complete and bound to `binding` (every key given is
    compared; None compares only the outputs with their record). Empty when it is."""
    rec = _read_record(Path(out) / GENERATION)
    if rec is None:
        return ["no generation record (generation never finished)"]
    if rec.get("schema") != GENERATION_SCHEMA:
        return [f"generation record schema {rec.get('schema')!r} is not {GENERATION_SCHEMA}"]
    problems = []
    have = rec.get("binding") or {}
    for k, v in (binding or {}).items():
        if have.get(k) != v:
            problems.append(f"generated under another {k}")
    outputs = rec.get("outputs") or {}
    for name in GENERATED:
        path = Path(out) / name
        if not path.is_file() or outputs.get(name) != _file_sha256(path):
            problems.append(f"{name} is not the file its generation record binds")
    return problems


def prepare_generation(out: Path, binding: dict) -> str:
    """`"resume"` when `out` holds a complete generation bound to `binding` (generation is
    skipped; audit, verify and the dry run are redone), otherwise `"generate"` after removing
    whatever an interrupted or other generation left (development only: a production corpus
    generated under another binding, or whose files no longer match their record, is refused).
    A corpus with a model lock or an unsealing is refused in every profile."""
    out = Path(out)
    used = [name for name in USED if (out / name).exists()]
    if used:
        raise Refused(
            f"{out} holds {used}: its sealed contents were locked or opened, so it is never "
            "regenerated or re-audited"
        )
    rec = _read_record(out / GENERATION)
    if rec is not None:
        problems = generation_problems(out, binding)
        if not problems:
            return "resume"
        if binding["profile"] == "production":
            raise Refused(
                f"{out} holds a production corpus that is not this run's: "
                + "; ".join(problems)
                + ". A production corpus is generated once"
            )
    if out.exists():
        keep = {p for pat in KEEP_ON_RESTART for p in out.glob(pat)}
        for p in sorted(out.iterdir()):
            if p in keep:
                continue
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            else:
                p.unlink()
    return "generate"


def _atomic_write(path: Path, write) -> None:
    """Write `path` through `write(file object)` to a temporary name, flush it to disk and
    rename it into place, so a reader never sees a partial file."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class _Progress:
    """Progress of a generation on a fixed wall-clock cadence, from its own thread: one line
    with the nominal elapsed time every `cadence_s` seconds and nothing else. Lines are not tied
    to batches, parents or quota cells, whose counts depend on outcomes and stay sealed
    (ruling C)."""

    def __init__(self, log, cadence_s: float):
        self.log = log
        self.cadence_s = float(cadence_s)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        ticks = 0
        while not self._stop.wait(self.cadence_s):
            ticks += 1
            self.log(json.dumps({"elapsed_s": round(ticks * self.cadence_s, 3)}), file=sys.stderr)

    def __enter__(self):
        if self.cadence_s > 0 and math.isfinite(self.cadence_s):
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()


def run(
    cfg: dict,
    profile: str,
    out: Path,
    *,
    tier: str | None = None,
    jobs: int = 8,
    fork_workers: int = 1,
    max_parents: int | None = None,
    log=print,
    progress_s: float = 60.0,
) -> dict:
    """Generate the corpus into `out`, or resume one (`prepare_generation`): a complete
    generation bound to the same program freeze, configuration, rules, profile, tier and cap is
    kept and nothing is generated. Progress goes to `log` every `progress_s` seconds of wall
    time and carries the elapsed time only."""
    out.mkdir(parents=True, exist_ok=True)
    tier = profile_tier(cfg, profile, tier)
    rules = cfg["_rules"]
    binary = oal_binary()
    if not binary.exists():
        raise Refused(f"oal binary {binary} not found; build it or set OAL_BIN")
    check_judgment_binary(cfg, binary)
    check_judgment_module(cfg, binary)
    from oal.program import f_audit

    # F's decision recorded for this evaluation freeze stands: a directory that does not hold
    # it (deleted, moved, new) is never generated into again.
    rec = f_audit.recorded_decision(out)
    if rec is not None and not f_audit.holds_decision(out, rec):
        raise Refused(f_audit._stands(out, rec, ["it holds no freeze.json of that decision"]))
    binding = generation_binding(cfg, profile, tier, max_parents, out)
    if prepare_generation(out, binding) == "resume":
        log(
            json.dumps({"generation": "resumed: bound to this freeze and configuration"}),
            file=sys.stderr,
        )
        info = json.loads((out / "run.json").read_text())
        return info | json.loads((out / RUN_SEALED).read_text()) | {"resumed": True}
    from oal.qwen.dataset import SPLIT_SCHEME

    quota = quotas(cfg, tier)
    left = dict(quota)
    available = {s["name"] for s in cfg["strata"] if s["_available"]}
    max_length = int(cfg["max_tokens"]) - int(cfg["template_overhead"])
    parents = source_parents(cfg, profile)
    if max_parents is not None:
        parents = parents[:max_parents]
    common = {
        "rule": rules["rstar"],
        "salts": list(cfg["salts"]),
        "decision_roles": list(cfg["decision_roles"]),
        "min_feasible_actions": int(cfg["min_feasible_actions"]),
        "max_decisions_per_parent": int(cfg["max_decisions_per_parent"]),
        "max_length": max_length,
        "oal_bin": str(binary),
        "fork_workers": fork_workers,
        "source": source_namespace(cfg, profile),
        "qwen_decisive_train": float(cfg["weights"]["qwen_decisive_train"]),
    }
    cache: dict = {}
    ledger: list[dict] = []
    accepted: list[dict] = []
    tensors: list[dict] = []
    seen_state: dict[str, set] = {}
    stats = Counter()
    cost = Counter()
    sampled = Counter()
    lost = Counter()
    t_start = time.time()
    t0 = time.perf_counter()

    def open_quota() -> bool:
        return any(left[k] > 0 for k in left if k[1] in available)

    pos = 0
    chunk = max(1, jobs) * 4
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    with (
        _Progress(log, progress_s),
        ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=_init_worker) as pool,
    ):
        while pos < len(parents) and open_quota():
            start = pos
            batch = parents[pos : pos + chunk]
            pos += len(batch)
            plan = []
            for index, seed in batch:
                a = assign(cfg, str(seed), cache)
                key = (a.split, a.stratum)
                if not a.available or left[key] <= 0:
                    plan.append((index, seed, a, None))
                else:
                    task = common | stratum_task(cfg, a) | {"index": index, "seed": seed}
                    plan.append((index, seed, a, task))
            futures = {
                i: pool.submit(process_parent, t) for i, (_, _, _, t) in enumerate(plan) if t
            }
            for i, (index, seed, a, task) in enumerate(plan):
                # A serial run stops at the parent that fills the last open quota: the batch's
                # later parents are neither considered nor recorded, so the ledger, the counts
                # and parents_considered do not depend on --jobs (the batch size).
                if not open_quota():
                    pos = start + i
                    break
                key = (a.split, a.stratum)
                base = {
                    "kind": "parent",
                    "index": index,
                    "parent": str(seed),
                    "split": a.split,
                    "stratum": a.stratum,
                    "family": a.family,
                    "regime": a.regime,
                }
                if not a.available:
                    ledger.append(base | {"status": "stratum_unavailable"})
                    stats["stratum_unavailable"] += 1
                    continue
                if left[key] <= 0:
                    ledger.append(base | {"status": "quota_full_parent"})
                    stats["quota_full_parent"] += 1
                    continue
                res = futures[i].result()
                if res["status"] != "processed":
                    ledger.append(base | {k: v for k, v in res.items() if k != "index"})
                    stats[res["status"]] += 1
                    continue
                stats["processed"] += 1
                cost["behaviour_transitions"] += 2 * res["behaviour"]["decisions"]
                cost["fork_transitions"] += res["fork_transitions"]
                cost["continuations"] += res["continuations"]
                for k, v in res["seconds"].items():
                    cost[f"seconds_{k}"] += v
                ledger.append(
                    base
                    | {
                        "status": "processed",
                        "physics_digest": res["physics_digest"],
                        "manifest_sha256": res["manifest_sha256"],
                        "assets": res["assets"],
                        "behaviour": res["behaviour"],
                        "eligible": res["eligible"],
                        "selected": res["selected"],
                        "failures": res.get("failures", []),
                    }
                )
                states = seen_state.setdefault(str(seed), set())
                for r in res["rows"]:
                    row = r["row"]
                    eid = f"{row['parent']}:{row['episode']}:{row['decision']}:{row['teacher']}"
                    status = r["status"]
                    if status != "all_candidates_violate":
                        sampled[a.stratum] += 1
                    if status in ("oversize", "invalid_row"):
                        lost[a.stratum] += 1
                    if status == "oversize":
                        stats["sampled_oversize"] += 1
                    rec_sha = row["fork"]["audit"]["record_sha256"]
                    if status == "ok" and rec_sha in states:
                        status = "duplicate_state"
                    if status == "ok" and left[key] <= 0:
                        status = "quota_full"
                    entry = {
                        "kind": "decision",
                        "index": index,
                        "parent": str(seed),
                        "example_id": eid,
                        "split": a.split,
                        "stratum": a.stratum,
                        "status": status,
                        "detail": r["detail"],
                        "length": r["length"],
                        "target": row["target"],
                        "rule_action": row["fork"]["rule_action"],
                        "label": row["fork"]["label"],
                        "audit": row["fork"]["audit"],
                        "candidates": row["fork"]["candidates"],
                        "record_sha256": rec_sha,
                    }
                    ledger.append(entry)
                    stats[f"row_{status}"] += 1
                    if status != "ok":
                        continue
                    states.add(rec_sha)
                    left[key] -= 1
                    accepted.append(row)
                    tensors.append(r["tensors"])
    wall = time.perf_counter() - t0
    shortfall = {
        f"{k[0]}/{k[1]}": {"quota": quota[k], "accepted": quota[k] - left[k], "missing": left[k]}
        for k in quota
    }
    oversize_rate = stats["sampled_oversize"] / max(1, sum(sampled.values()))
    loss = {s: lost[s] / sampled[s] for s in sampled if sampled[s]}
    stop = []
    if oversize_rate > cfg["oversize_stop_rate"]:
        stop.append(f"oversize rate {oversize_rate:.4f} > {cfg['oversize_stop_rate']}")
    for s, v in loss.items():
        if v > cfg["stratum_loss_stop_rate"]:
            stop.append(f"stratum {s} lost {v:.4f} > {cfg['stratum_loss_stop_rate']}")
    stop_conditions = {
        "oversize_rate_within_stop_rate": oversize_rate <= cfg["oversize_stop_rate"],
        "stratum_loss_within_stop_rate": all(
            v <= cfg["stratum_loss_stop_rate"] for v in loss.values()
        ),
    }
    quotas_met = {f"{k[0]}/{k[1]}": left[k] == 0 for k in quota}
    sealed_info = {
        "parents_considered": pos,
        "shortfall": shortfall,
        "stats": dict(stats),
        "sampled": dict(sampled),
        "oversize_rate": oversize_rate,
        "stratum_loss": loss,
        "stop": stop,
        "cost_measured": dict(cost) | {"wall_s": wall},
    }
    run_info = {
        "schema": CORPUS_SCHEMA,
        "protocol": cfg["protocol"],
        "profile": profile,
        "evidence": "simulated",
        "source": source_namespace(cfg, profile),
        "config_sha256": config_sha256(cfg),
        "split_scheme": SPLIT_SCHEME,
        "select_scheme": SELECT_SCHEME,
        "stratum_scheme": STRATUM_SCHEME,
        "regime_scheme": REGIME_SCHEME,
        "rules": {k: v for k, v in rules.items() if k != "_files"},
        "rule_files_sha256": {
            k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in rules["_files"].items()
        },
        "strata": {
            st["name"]: {
                "available": st["_available"],
                "reason": st["_reason"],
                "families": st["_families"],
                "focal_rule": st["focal_rule"],
                "regimes": st["regimes"],
            }
            for st in cfg["strata"]
        },
        "salts": list(cfg["salts"]),
        "tier": tier,
        "tier_quotas": cfg["tiers"][tier],
        # The profile's first eligible index (production: PRODUCTION_START, entry 185) and its
        # index cap. A run.json written before index_start was recorded lacks it.
        "index_start": int(cfg["profiles"][profile]["start"]),
        "index_cap": int(cfg["profiles"][profile]["stop"]),
        "quotas": {f"{k[0]}/{k[1]}": v for k, v in quota.items()},
        "quotas_met": quotas_met,
        "stop_conditions": stop_conditions,
        "stopped": not all(stop_conditions.values()),
        "max_length_bytes": max_length,
        "jobs": jobs,
        "fork_workers": fork_workers,
        "cost": {"wall_s": wall},
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    # Every output is renamed into place whole, rows.jsonl last; the generation record that
    # binds them comes after all of them.
    _save_tensors(out / "tensors.npz", tensors)
    _write_jsonl(out / "ledger.jsonl", ledger)

    def sealed_json(f) -> None:
        os.fchmod(f.fileno(), 0o600)
        f.write((json.dumps(sealed_info, indent=2, sort_keys=True) + "\n").encode())

    _atomic_write(out / RUN_SEALED, sealed_json)
    _atomic_write(
        out / "run.json",
        lambda f: f.write((json.dumps(run_info, indent=2, sort_keys=True) + "\n").encode()),
    )
    _write_jsonl(out / "rows.jsonl", accepted)
    record = {
        "schema": GENERATION_SCHEMA,
        "binding": binding,
        "outputs": {name: _file_sha256(out / name) for name in GENERATED},
    }
    _atomic_write(
        out / GENERATION,
        lambda f: f.write((json.dumps(record, indent=2, sort_keys=True) + "\n").encode()),
    )
    # In-process callers (the audit's tests) get both; nothing protected is printed.
    return run_info | sealed_info


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    _atomic_write(path, lambda f: f.writelines(_canon(r) + b"\n" for r in rows))


def _save_tensors(path: Path, tensors: list[dict]) -> None:
    from oal.env import native_layout

    shapes = {b["name"]: tuple(b["shape"]) for b in native_layout()["blocks"]}
    arrays = {}
    for k in OBS:
        dt = np.bool_ if k == "valid" else np.float32
        arrays[k] = (
            np.stack([t[k] for t in tensors]).astype(dt)
            if tensors
            else np.zeros((0, *shapes[k]), dt)
        )
    _atomic_write(path, lambda f: np.savez_compressed(f, **arrays))


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def arrays_sha256(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Assembly: stored inputs (rows.jsonl, tensors.npz) -> Qwen splits + numeric companion
# ----------------------------------------------------------------------------


def assemble(run_dir: Path, dest: Path, cfg: dict) -> dict:
    """Build the Qwen JSONL splits with the dataset tooling and the numeric companion (one
    `DemoDataset` per split) from the stored rows and tensors. Pure function of the inputs.
    The written reports carry no label statistic; `_sealed` in the returned summary holds them
    for the sealed document."""
    from oal.qwen import dataset
    from oal.qwen.canonical import file_sha256
    from oal.ranker.demonstrations import TARGETS, DemoDataset

    dest.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(run_dir / "rows.jsonl")
    with np.load(run_dir / "tensors.npz") as z:
        tens = {k: z[k] for k in OBS}
    h = holdout_stratum(cfg)
    holdout = dataset.HoldoutSpec(
        {h["holdout_name"]: sorted({f["name"] for f in h["_families"]})}
        if h and h["_families"]
        else {}
    )
    max_length = int(cfg["max_tokens"]) - int(cfg["template_overhead"])
    built = dataset.build(list(enumerate(rows, start=1)), holdout=holdout, max_length=max_length)
    built.input_sha256 = file_sha256(run_dir / "rows.jsonl")
    if built.rejections:
        raise RuntimeError("the dataset tooling rejected accepted rows")
    index = {dataset.example_id(r): i for i, r in enumerate(rows)}
    # F's own whole-parent assignment decides every split (`assign`: the held-out hardware
    # stratum takes the parent first, the split hash only otherwise). The dataset tooling
    # re-derives a split from the family and the hash; any disagreement refuses the assembly
    # rather than letting an earlier partition rule move a row.
    acache: dict = {}
    for split, examples in built.splits.items():
        for e in examples:
            r = rows[index[e.example_id]]
            if not (split == r["fork"]["audit"]["split"] == assign(cfg, r["parent"], acache).split):
                raise RuntimeError(
                    f"{e.example_id}: the dataset split {split} is not F's assignment"
                )
    # Released row counts: the fitting splits only (ruling C); the rest are sealed.
    report = dataset.write(
        built, dest / "qwen", label_statistics=False, count_splits=("train", "dev")
    )
    numeric: dict[str, dict] = {}
    numeric_rows: dict[str, int] = {}
    (dest / "numeric").mkdir(exist_ok=True)
    for split, examples in sorted(built.splits.items()):
        idx = [index[e.example_id] for e in examples]
        menu = tens["valid"].shape[1]
        tgt = {k: np.full((len(idx), menu), np.nan, np.float32) for k in TARGETS}
        forked = np.zeros((len(idx), menu), bool)
        for j, i in enumerate(idx):
            for c in rows[i]["fork"]["candidates"]:
                m = c["id"]
                forked[j, m] = True
                tgt["ontime"][j, m] = np.mean(c["receipt"])
                tgt["trouble"][j, m] = np.mean(c["trouble"])
                tgt["share"][j, m] = np.mean(c["share"])
                tgt["share_std"][j, m] = np.std(c["share"])
        au = [rows[i]["fork"]["audit"] for i in idx]
        ds = DemoDataset(
            **{k: tens[k][idx] for k in OBS},
            forked=forked,
            **tgt,
            seed=np.array([int(rows[i]["parent"]) for i in idx], np.uint64),
            node=np.array([a["node"] for a in au], np.uint64),
            seq=np.array([a["seq"] for a in au], np.uint64),
            time_us=np.array([a["time_us"] for a in au], np.int64),
            meta={
                "schema": CORPUS_SCHEMA,
                "split": split,
                "teacher": "fork-v1",
                "teacher_revision": rows[idx[0]]["fork"]["revision"] if idx else None,
                "weights": "unweighted (the ranker's loss is not weighted; ruling 3)",
                "rule_action": [rows[i]["fork"]["rule_action"] for i in idx],
                "optimal": [rows[i]["fork"]["label"]["optimal"] for i in idx],
                "target": [rows[i]["target"] for i in idx],
                "k_effective": len(cfg["salts"]),
                "salts": list(cfg["salts"]),
                "example_ids": [e.example_id for e in examples],
                "backend": "native",
                "evidence": "simulated",
            },
        )
        ds.save(dest / "numeric" / f"{split}.npz")
        numeric_rows[split] = len(idx)
        numeric[split] = {
            "arrays_sha256": arrays_sha256(ds.arrays()),
            "meta_sha256": _sha(_canon(ds.meta)),
        }
    row_hashes = [
        {
            "example_id": dataset.example_id(r),
            "row_sha256": _sha(_canon(r)),
            "input_sha256": _sha(_canon(r["local"])),
            "action_sha256": _sha(
                _canon({"example_id": dataset.example_id(r), "target": r["target"]})
            ),
        }
        for r in rows
    ]
    _write_jsonl(dest / "row_hashes.jsonl", row_hashes)
    summary = {
        "dataset_sha256": report["dataset_sha256"],
        "split_sha256": report["split_sha256"],
        "qwen_files": report["files"],
        "numeric": numeric,
        "numeric_sha256": _sha(_canon(numeric)),
        "row_hashes_sha256": file_sha256(dest / "row_hashes.jsonl"),
        "tensors_sha256": arrays_sha256(tens),
        "rows_sha256": file_sha256(run_dir / "rows.jsonl"),
    }
    (dest / "assembly.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    # Label statistics and per-split row counts are returned for the sealed document only.
    return summary | {
        "_sealed": {
            "dataset_statistics": dataset.statistics(built),
            "numeric_rows": numeric_rows,
        }
    }


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Exit codes (the program's one convention): 0 done; 2 refused before anything was done
    (wrong input, another binding, a missing file); 3 a registered check failed or a stop
    condition was reached (a result, never retried); anything else is an infrastructure
    failure."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="generate the corpus, or resume a complete generation")
    r.add_argument("--profile", choices=("development", "production"), required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--config", type=Path, default=CONFIG)
    r.add_argument("--tier", default=None, help="quota tier (default: the profile's)")
    r.add_argument("--jobs", type=int, default=8)
    r.add_argument("--fork-workers", type=int, default=1)
    r.add_argument("--max-parents", type=int, default=None)
    r.add_argument(
        "--progress-s", type=float, default=60.0, help="wall-clock seconds between progress lines"
    )
    a = sub.add_parser("assemble", help="build the Qwen splits and numeric companion")
    a.add_argument("dir", type=Path)
    a.add_argument("--into", default="assembled")
    a.add_argument("--config", type=Path, default=CONFIG)
    u = sub.add_parser("audit", help="leakage checks, regeneration and freeze manifest")
    u.add_argument("dir", type=Path)
    u.add_argument("--config", type=Path, default=CONFIG)
    u.add_argument("--jobs", type=int, default=8)
    u.add_argument("--sample", type=float, default=0.01)
    v = sub.add_parser("verify", help="recompute the hashes of a freeze")
    v.add_argument("dir", type=Path)
    v.add_argument("--config", type=Path, default=CONFIG)
    d = sub.add_parser(
        "dryrun-record",
        help="write RUN/dryrun.json from the exact-resume dry run's output and read it back",
    )
    d.add_argument("dir", type=Path)
    d.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=None,
        help="the dry run's standard output (without it: read back the recorded result only)",
    )
    d.add_argument("--config", type=Path, default=CONFIG)
    k = sub.add_parser(
        "c-admission",
        help="exit 0 when the corpus admits Experiment C on its own evidence, 3 otherwise; "
        "writes RUN/c_admission.json whole",
    )
    k.add_argument("dir", type=Path)
    k.add_argument("--config", type=Path, default=CONFIG)
    k.add_argument(
        "--development", action="store_true", help="accept a development corpus (a rehearsal)"
    )
    args = ap.parse_args(argv)
    try:
        # The configuration's own checks raise ValueError (tomllib's errors are ValueErrors).
        cfg = load_config(args.config)
    except (ValueError, KeyError, OSError) as e:
        print(f"f_corpus {args.cmd}: configuration refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        if args.cmd == "run":
            info = run(
                cfg,
                args.profile,
                args.out,
                tier=args.tier,
                jobs=args.jobs,
                fork_workers=args.fork_workers,
                max_parents=args.max_parents,
                progress_s=args.progress_s,
            )
            print(
                json.dumps(
                    {
                        "quotas_met": all(info["quotas_met"].values()),
                        "stop_conditions": info["stop_conditions"],
                        "resumed": bool(info.get("resumed")),
                        "wall_s": round(info["cost"]["wall_s"], 1),
                    }
                )
            )
            return EXIT_BLOCKED if info["stopped"] else 0
        if args.cmd == "assemble":
            s = assemble(args.dir, args.dir / args.into, cfg)
            print(
                json.dumps({k: s[k] for k in ("dataset_sha256", "split_sha256", "numeric_sha256")})
            )
            os.chmod(args.dir / args.into, 0o700)
            return 0
        from oal.program import f_audit

        if args.cmd == "audit":
            ok = f_audit.audit_and_freeze(args.dir, cfg, jobs=args.jobs, sample=args.sample)
            return 0 if ok else EXIT_BLOCKED
        if args.cmd == "c-admission":
            production = not args.development
            problems, rental = f_audit.c_admission(args.dir, cfg, production=production)
            doc = f_audit.record_admission(args.dir, problems, rental, production=production)
            print(json.dumps(doc), file=sys.stderr)
            return 0 if not problems else EXIT_BLOCKED
        if args.cmd == "dryrun-record":
            if args.output is not None:
                f_audit.record_dryrun(args.dir, args.output.read_text(encoding="utf-8"))
            elif not (args.dir / f_audit.DRYRUN_FILE).exists():
                raise Refused(f"no recorded dry run in {args.dir} and no output to record")
            # The dry run's work and result are held back (predictions with dev targets).
            f_audit.hold_back(args.dir)
            result, why = f_audit.dryrun_condition(args.dir)
            print(json.dumps({"dryrun": result, "why": why}), file=sys.stderr)
            return 0 if result == "pass" else EXIT_BLOCKED
        ok = f_audit.verify_freeze(args.dir, cfg)
        return 0 if ok else EXIT_BLOCKED
    except (Refused, FileNotFoundError) as e:
        print(f"f_corpus {args.cmd}: refused: {e}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import f_corpus as _module  # noqa: PLW0406

    sys.exit(_module.main())
