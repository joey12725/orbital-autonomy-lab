"""Experiment C's learner lock and the learner pass of check 8 (rulings A and B of
docs/amendments-before-freeze.md, entries 78 and 83).

**The learner lock** (``learner_lock.json``, schema ``oal.program.c.learner_lock/1``) is written
once, after fitting and threshold selection and before any judgment evaluation cell is generated.
It holds, each with its SHA-256: every model file and its weights, the preprocessing, the chosen
threshold triples and the whole selection tables, the training and validation example ids and
native decision keys, the source (F's freeze record, sealed commitment and both export
manifests, or the development pilot's private rows), the rules and the build. ``lock_sha256`` is
the SHA-256 of the canonical lock without that field.

A run with a lock resumes from it: the models are loaded from the locked files after their hashes
verify, the thresholds are the locked ones, and nothing is refitted. A lock whose own hash, a
model file, or the source or build it names differs from the run's is refused; a lock is never
rewritten. Evaluation rows record the lock hash they were scored under.

**The learner pass of check 8** repeats F's paired-record check through C's own learner on the
development pairs (every judgment development parent in all eight cells, salt 0): for each age
pair the ``no_fresh`` and ``no_msgs`` views, for each advertised-load pair the ``no_msgs`` view,
and for each actual-load pair every view must give identical tensors (padding and mask included),
identical preprocessed features, identical predictions of every member of every locked model,
identical decisions under the locked thresholds and identical forced-fallback choices; and the
full view must register every age and advertised-load change. A deliberately leaky input (the
full view fed to the ``no_fresh`` models) must be caught on every age pair. It cannot substitute
for the builder's check 8, which F's freeze record must already hold as passed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from oal.program import write_atomic

LOCK_SCHEMA = "oal.program.c.learner_lock/1"
LOCK_FILE = "learner_lock.json"
CHECK_SCHEME = "oal.program.c.check8_learner/1"
TREATMENTS = ("full", "no_fresh", "no_msgs")
OBS = ("self_job", "peers", "history", "candidates", "valid")
# Which views must not see each pair's change, and which pairs the full view must register.
INVARIANT = {"age": ("no_fresh", "no_msgs"), "advert": ("no_msgs",), "actual": TREATMENTS}
REGISTERS = ("age", "advert")
# Thresholds no candidate can meet: every decision falls back.
FORCED_FALLBACK = (-1.0, 0.0, 1.0)


class LockRefused(ValueError):
    """A learner lock that cannot be written, verified or resumed from."""


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default).encode()


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def sha(obj: Any) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weights_sha256(ens) -> str:
    """SHA-256 of an ensemble's parameters (names, dtypes, shapes and bytes, in order)."""
    h = hashlib.sha256()
    for name, t in sorted(ens.state_dict().items()):
        a = t.detach().cpu().numpy()
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# The lock
# ----------------------------------------------------------------------------


def build(
    *,
    profile: str,
    source: Mapping,
    training: Mapping,
    rules: Mapping,
    build: Mapping,
    learner: Mapping,
    preprocessing: Mapping,
    models: Mapping[str, Mapping],
    thresholds: Mapping[str, Mapping],
    tables: Mapping[str, Any],
    selection_rule: str,
    check8: Mapping,
) -> dict:
    """The lock document (without timestamps, so a resumed fit of the same inputs is
    recognizable)."""
    triples = {
        t: {k: thresholds[t][k] for k in ("std_max", "margin_min", "trouble_max")}
        for t in sorted(thresholds)
    }
    doc = {
        "schema": LOCK_SCHEMA,
        "protocol": "OAL-CPU-01 section 4, ruling A",
        "profile": profile,
        "source": dict(source),
        "training": dict(training),
        "rules": dict(rules),
        "build": dict(build),
        "learner": dict(learner),
        "preprocessing": dict(preprocessing),
        "preprocessing_sha256": sha(preprocessing),
        "models": {k: dict(v) for k, v in sorted(models.items())},
        "thresholds": triples,
        "thresholds_sha256": sha(triples),
        "selection_tables": tables,
        "selection_tables_sha256": sha(tables),
        "selection_rule": selection_rule,
        "check8_learner": dict(check8),
    }
    doc["lock_sha256"] = sha(doc)
    return doc


def problems(doc: Any) -> list[str]:
    """Why ``doc`` is not an intact learner lock (empty when it is)."""
    if not isinstance(doc, dict):
        return ["no learner lock"]
    out = []
    if doc.get("schema") != LOCK_SCHEMA:
        out.append(f"schema {doc.get('schema')!r}, not {LOCK_SCHEMA}")
    body = {k: v for k, v in doc.items() if k != "lock_sha256"}
    if doc.get("lock_sha256") != sha(body):
        out.append("lock_sha256 does not match the lock's contents (the lock was changed)")
    for key, field in (
        ("preprocessing_sha256", "preprocessing"),
        ("thresholds_sha256", "thresholds"),
        ("selection_tables_sha256", "selection_tables"),
    ):
        if doc.get(key) != sha(doc.get(field)):
            out.append(f"{key} does not match")
    if (doc.get("check8_learner") or {}).get("status") != "pass":
        out.append("the learner pass of check 8 did not pass")
    if not doc.get("models"):
        out.append("no locked models")
    return out


def write(out: Path, doc: Mapping) -> Path:
    """Write the lock once. An existing lock must be byte-identical; anything else is refused."""
    path = Path(out) / LOCK_FILE
    bad = problems(dict(doc))
    if bad:
        raise LockRefused("learner lock refused: " + "; ".join(bad))
    text = json.dumps(doc, indent=1, sort_keys=True, default=_default) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise LockRefused(
                f"{path} exists and differs: a learner lock is written once and never changed"
            )
        return path
    write_atomic(path, text)
    return path


def read(out: Path) -> dict | None:
    path = Path(out) / LOCK_FILE
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise LockRefused(f"{path}: unreadable learner lock: {e}") from e


def verify(
    out: Path,
    doc: Mapping,
    *,
    source: Mapping,
    rules: Mapping,
    build: Mapping,
    learner: Mapping,
    training: Mapping | None = None,
) -> list[str]:
    """Why the run in ``out`` cannot resume from ``doc``: the lock must be intact, every model
    file must hash as locked, and the source, rules, build and learner settings must be the
    run's."""
    bad = problems(dict(doc))
    for k, want in (("source", source), ("rules", rules), ("build", build), ("learner", learner)):
        if sha(doc.get(k)) != sha(dict(want)):
            bad.append(f"the lock's {k} is not this run's")
    if training is not None and sha(doc.get("training")) != sha(dict(training)):
        bad.append("the lock's training and validation ids are not this run's")
    for name, m in (doc.get("models") or {}).items():
        p = Path(out) / m.get("path", "")
        if not p.is_file() or file_sha256(p) != m.get("sha256"):
            bad.append(f"model {name} is missing or differs from the locked file")
    return bad


def load_models(out: Path, doc: Mapping, load: Callable | None = None) -> dict[str, dict[int, Any]]:
    """The locked ensembles, after each file and its weights hash as locked."""
    from oal.ranker.model import load_ranker

    load = load or (lambda p: load_ranker(p).ensemble)
    models: dict[str, dict[int, Any]] = {}
    for _name, m in sorted((doc.get("models") or {}).items()):
        p = Path(out) / m["path"]
        if file_sha256(p) != m["sha256"]:
            raise LockRefused(f"{p} differs from the locked model")
        ens = load(p)
        if (
            m.get("weights_sha256")
            and hasattr(ens, "state_dict")
            and weights_sha256(ens) != m["weights_sha256"]
        ):
            raise LockRefused(f"{p}: the loaded weights differ from the locked weights")
        models.setdefault(m["treatment"], {})[int(m["seed"])] = ens
    return models


# ----------------------------------------------------------------------------
# F's model lock: C's contender entry
# ----------------------------------------------------------------------------


def contender(doc: Mapping) -> dict:
    """Experiment C's entry for F's model lock (``python -m oal.program.f_seal lock``): the
    locked checkpoints, preprocessing, thresholds, decoding and scoring, and the declared
    prediction seed set (the training seeds), all taken from an intact learner lock."""
    bad = problems(dict(doc))
    if bad:
        raise LockRefused("no contender entry from a broken learner lock: " + "; ".join(bad))
    seeds = sorted({int(m["seed"]) for m in doc["models"].values()})
    return {
        "status": "locked",
        "learner_lock_sha256": doc["lock_sha256"],
        "checkpoints": {k: m["sha256"] for k, m in doc["models"].items()},
        "preprocessing": {"sha256": doc["preprocessing_sha256"], **doc["preprocessing"]},
        "thresholds": doc["thresholds"],
        "decoding": "the full view's locked models and threshold triple (the full section-4 "
        "ranker), deterministic: the eligible candidate with the highest ensemble mean share "
        "(lowest index on ties); otherwise the fallback on the full record (R*age on the "
        "judgment stratum, R* elsewhere)",
        "scoring": "each declared seed's full-view model answers every sealed example once "
        "(python -m oal.program.c_judgment answers, after the model lock and through the "
        "logged unsealing); one answer per example and seed",
        "seeds": seeds,
    }


# ----------------------------------------------------------------------------
# The learner pass of check 8
# ----------------------------------------------------------------------------


def _blocks(row: Mapping, t: str) -> dict[str, np.ndarray]:
    x = row["tensors"][t]
    return {
        "self_job": np.asarray([x["self_job"]], np.float32),
        "peers": np.asarray([x["peers"]], np.float32),
        "history": np.asarray([x["history"]], np.float32),
        "candidates": np.asarray([x["candidates"]], np.float32),
        "valid": np.asarray([x["valid"]], bool),
    }


def _pairs(rows: Sequence[Mapping]) -> list[tuple[str, Mapping | None, Mapping | None]]:
    """Every age, advertised-load and actual-load pair of every parent, over all eight cells;
    a side the rows do not hold is None (a missing twin)."""
    from oal.program.c_judgment import AGES, CELLS, cell_label, parse_cell

    by: dict[int, dict[str, Mapping]] = {}
    for r in rows:
        by.setdefault(int(r["parent"]), {})[r["cell"]] = r
    out = []
    for _p, cells in sorted(by.items()):
        for cell in CELLS:
            age, adv, act = parse_cell(cell)
            r = cells.get(cell)
            if age == AGES[0]:
                out.append(("age", r, cells.get(cell_label(AGES[1], adv, act))))
            if not adv:
                out.append(("advert", r, cells.get(cell_label(age, True, act))))
            if not act:
                out.append(("actual", r, cells.get(cell_label(age, adv, True))))
    return out


def _leaky(row: Mapping, t: str) -> dict[str, np.ndarray]:
    """The negative control: the full view, dates and advertised content included, handed to
    a treatment that must not see them."""
    return _blocks(row, "full")


def learner_check8(
    models: Mapping[str, Mapping[int, Any]],
    thresholds: Mapping[str, Mapping],
    rows: Sequence[Mapping],
    rstar_age: str,
    *,
    view: Callable[[Mapping, str], dict] | None = None,
) -> dict:
    """The learner pass of check 8 on development rows (``oal-judgment rows``, salt 0, all eight
    cells of every parent). ``view(row, treatment)`` gives the blocks the learner reads
    (default: the row's projected tensors); tests substitute a leaky one."""
    from oal.program.c_judgment import CELLS, ranker_act_blocks, resolve_choice
    from oal.ranker.model import candidate_features

    view = view or _blocks
    pairs = _pairs(rows)
    counts = {k: 0 for k in INVARIANT}
    compared = {k: 0 for k in INVARIANT}
    registered = {k: 0 for k in REGISTERS}
    discrepancies: list[dict] = []
    leaky_caught = 0
    missing = 0

    def fb_choice(row, t):
        return resolve_choice(row, row["rules"][rstar_age if t == "full" else f"{rstar_age}+{t}"])

    def compare(a, b, t, see) -> list[str]:
        va, vb = see(a, t), see(b, t)
        diff = []
        for k in OBS:
            if va[k].shape != vb[k].shape or not np.array_equal(va[k], vb[k]):
                diff.append(f"tensor {k}")
        xa = candidate_features(va["self_job"], va["peers"], va["history"], va["candidates"])
        xb = candidate_features(vb["self_job"], vb["peers"], vb["history"], vb["candidates"])
        if xa.shape != xb.shape or not np.array_equal(xa, xb):
            diff.append("preprocessed features")
        if fb_choice(a, t) != fb_choice(b, t):
            diff.append("fallback rule choice")
        triple = tuple(thresholds[t][k] for k in ("std_max", "margin_min", "trouble_max"))
        for seed, ens in sorted((models.get(t) or {}).items()):
            pa, pb = ens.predict(xa), ens.predict(xb)
            for h in pa:
                if pa[h].shape != pb[h].shape or not np.array_equal(pa[h], pb[h]):
                    diff.append(f"seed {seed} {h} predictions")
            for name, tr in (("decision", triple), ("forced fallback", FORCED_FALLBACK)):
                da = ranker_act_blocks(ens, va, np.asarray([fb_choice(a, t)]), tr)
                db = ranker_act_blocks(ens, vb, np.asarray([fb_choice(b, t)]), tr)
                if (
                    int(da["choices"][0]) != int(db["choices"][0])
                    or bool(da["fallback"][0]) != bool(db["fallback"][0])
                    or str(da["reason"][0]) != str(db["reason"][0])
                ):
                    diff.append(f"seed {seed} {name}")
                if name == "forced fallback" and not (da["fallback"][0] and db["fallback"][0]):
                    diff.append(f"seed {seed} forced fallback did not fall back")
        return sorted(set(diff))

    for kind, a, b in pairs:
        if a is None or b is None:
            missing += 1
            continue
        counts[kind] += 1
        if kind in REGISTERS:
            fa, fb = _blocks(a, "full"), _blocks(b, "full")
            if any(not np.array_equal(fa[k], fb[k]) for k in OBS):
                registered[kind] += 1
            else:
                discrepancies.append(
                    {
                        "kind": kind,
                        "parent": a["parent"],
                        "cells": [a["cell"], b["cell"]],
                        "what": ["the full view does not register the change"],
                    }
                )
        if kind == "age" and compare(a, b, "no_fresh", _leaky):
            leaky_caught += 1
        for t in INVARIANT[kind]:
            diff = compare(a, b, t, view)
            compared[kind] += 1
            if diff:
                discrepancies.append(
                    {
                        "kind": kind,
                        "treatment": t,
                        "parent": a["parent"],
                        "cells": [a["cell"], b["cell"]],
                        "what": diff,
                    }
                )
    cells = {r["cell"] for r in rows}
    parents = {int(r["parent"]) for r in rows}
    seeds_ok = all(len(models.get(t) or {}) > 0 for t in TREATMENTS)
    status = (
        "pass"
        if (
            all(counts[k] > 0 for k in INVARIANT)
            and missing == 0
            and not discrepancies
            and cells == set(CELLS)
            and all(registered[k] == counts[k] for k in REGISTERS)
            and leaky_caught == counts["age"]
            and seeds_ok
        )
        else "fail"
    )
    return {
        "scheme": CHECK_SCHEME,
        "status": status,
        "parents": len(parents),
        "cells": sorted(cells),
        "pairs": counts,
        "views_compared": compared,
        "full_view_registers": registered,
        "missing_twins": missing,
        "negative_control": {
            "what": "full view fed to the no_fresh models",
            "caught": leaky_caught,
            "pairs": counts["age"],
        },
        "compared_exactly": [
            "tensor blocks with padding and the valid mask",
            "preprocessed candidate features",
            "every member's ontime, trouble and share predictions of every locked model",
            "the decision under the locked thresholds (choice, fallback flag and reason)",
            "the forced-fallback choice (every decision falls back)",
            "the projected fallback rule choice",
        ],
        "discrepancies": discrepancies[:50],
        "discrepancy_count": len(discrepancies),
        "rows_sha256": sha([[r["parent"], r["cell"], r["focal"]["record_digest"]] for r in rows]),
        "substitutes_builder_check": False,
    }
