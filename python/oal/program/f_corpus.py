"""Experiment F: the frozen, fork-labelled demonstration corpus (protocol OAL-CPU-01, section 7).

One corpus feeds both the numerical ranker and the Qwen fine-tuning run. Every row is a local
decision of a native-engine behaviour episode run by the frozen strongest rule R*, labelled by
the fork-v1 teacher: one snapshot at the decision's barrier, every valid candidate tried under
the same four re-keyed hidden futures with R* deciding everything else, and the six-step
tie-break of section 7 for the Qwen target. Configuration: experiments/program/f_corpus.toml.

    python -m oal.program.f_corpus run    --profile development --out DIR [--jobs 8]
    python -m oal.program.f_corpus assemble DIR [--into SUBDIR]
    python -m oal.program.f_corpus audit  DIR      # leakage checks, regeneration, freeze
    python -m oal.program.f_corpus verify DIR      # recompute every hash of a freeze

Order of operations, fixed before any fork:

1. Parents come from the profile's source in index order (production: `demo_seeds(0:100000)`;
   development: the integration namespace).
2. Each parent's stratum, family, regime and split are keyed functions of the parent alone
   (`assign`). The split is the dataset tooling's SHA-256 rule (`oal.qwen.dataset.split_of`);
   a held-out family takes the whole parent. A parent is never moved to meet a quota.
3. The behaviour episode is run once to list eligible decisions (an island-role node with at
   least two valid menu entries). At most four are selected by keyed priority
   (`SELECT_SCHEME`), never by outcome.
4. The episode is replayed; at each selected barrier one snapshot, the canonical record and the
   tensors are captured, then every (candidate, salt) continuation is forked.

Quotas are filled in parent index order. Speculative parents processed in parallel past a
filled quota are discarded the same way a serial run would skip them, so the corpus does not
depend on `--jobs`. Every parent and every selected decision appears in `ledger.jsonl` with
its status, including rejected, oversize and quota-full ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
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
CORPUS_SCHEMA = "oal.f.corpus/1"
SELECT_SCHEME = "oal.f.select/1"
STRATUM_SCHEME = "oal.f.stratum/1"
REGIME_SCHEME = "oal.f.regime/1"
SPLITS = ("train", "dev", "test")
OBS = ("self_job", "peers", "history", "candidates", "valid")


# ----------------------------------------------------------------------------
# Configuration and keyed assignment
# ----------------------------------------------------------------------------


def load_config(path: Path | str = CONFIG) -> dict:
    with Path(path).open("rb") as fh:
        cfg = tomllib.load(fh)
    if cfg.get("schema") != 1 or cfg.get("teacher") != "fork-v1":
        raise ValueError(f"{path}: schema 1 with teacher fork-v1 expected")
    names = [s["name"] for s in cfg["strata"]]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: a stratum name repeats")
    for s in cfg["strata"]:
        if s["kind"] not in ("ordinary", "holdout"):
            raise ValueError(f"stratum {s['name']}: kind must be ordinary or holdout")
        if s["status"] not in ("available", "missing"):
            raise ValueError(f"stratum {s['name']}: status must be available or missing")
        if s["status"] == "available" and not s["families"]:
            raise ValueError(f"stratum {s['name']}: an available stratum needs families")
    if sum(s["kind"] == "holdout" for s in cfg["strata"]) > 1:
        raise ValueError("at most one holdout stratum")
    if len(cfg["salts"]) != 4 or len(set(cfg["salts"])) != 4:
        raise ValueError("fork-v1 uses four distinct salts")
    cfg["_path"] = str(Path(path).resolve())
    return cfg


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(Path(cfg["_path"]).read_bytes()).hexdigest()


def ordinary(cfg: dict) -> list[dict]:
    return [s for s in cfg["strata"] if s["kind"] == "ordinary"]


def holdout_stratum(cfg: dict) -> dict | None:
    return next((s for s in cfg["strata"] if s["kind"] == "holdout"), None)


def quotas(cfg: dict, profile: str) -> dict[tuple[str, str], int]:
    """Accepted rows per (split, stratum): ordinary splits shared equally by the ordinary
    strata, the holdout quota to the holdout stratum. Missing strata keep their quota (it
    becomes the recorded shortfall)."""
    q = cfg["quotas"][profile]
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


def family_regimes(cfg: dict, stratum: dict) -> list[tuple[tuple[str, str, str], float]]:
    """((family file, family name, regime), weight) for a stratum: families equally
    weighted, regimes by the family file's own probabilities."""
    out = []
    fams = stratum["families"]
    for f in fams:
        path = REPO / f["file"]
        with path.open("rb") as fh:
            doc = tomllib.load(fh)
        if doc["family"]["name"] != f["name"]:
            raise ValueError(f"{path}: family name {doc['family']['name']} != {f['name']}")
        for r in doc["regimes"]:
            out.append(((str(path), f["name"], r["label"]), float(r["probability"]) / len(fams)))
    return out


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
    """Stratum, family, regime and split of a parent: keyed on the parent only."""
    from oal.qwen.dataset import split_of

    q = cfg["quotas"]["production"]
    ords = ordinary(cfg)
    weights = [(s, (q["train"] + q["dev"] + q["test"]) / len(ords)) for s in ords]
    h = holdout_stratum(cfg)
    if h is not None:
        weights.append((h, float(q["holdout"])))
    s = _pick(keyed_unit(STRATUM_SCHEME, parent), weights)
    split = holdout_split(s) if s["kind"] == "holdout" else split_of(parent)
    if s["status"] != "available":
        return Assignment(parent, s["name"], s["kind"], False, split, None, None, None)
    cache = _cache if _cache is not None else {}
    if s["name"] not in cache:
        cache[s["name"]] = family_regimes(cfg, s)
    file, fam, regime = _pick(keyed_unit(REGIME_SCHEME, parent), cache[s["name"]])
    return Assignment(parent, s["name"], s["kind"], True, split, file, fam, regime)


def source_parents(cfg: dict, profile: str) -> list[tuple[int, int]]:
    """(index, parent seed) of the profile's source, in index order."""
    from oal.env import demo_seeds

    src = cfg["sources"][profile]
    idx = range(int(src["start"]), int(src["stop"]))
    if "stream" in src:
        if src["stream"] != "demonstrations":
            raise ValueError("only the demonstrations stream is a corpus source")
        return list(zip(idx, (int(s) for s in demo_seeds(idx)), strict=True))
    return [(i, i) for i in idx]


def source_namespace(cfg: dict, profile: str) -> str:
    src = cfg["sources"][profile]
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


def generate_manifest(binary: Path, family_file: str, family: str, regime: str, seed: int) -> str:
    out = subprocess.run(
        [
            str(binary),
            "episode",
            "--families",
            str(Path(family_file).parent),
            "--family",
            family,
            "--regime",
            regime,
            "--seed",
            str(seed),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise GeneratorRejected(out.stderr.strip()[-500:])
    return out.stdout


class GeneratorRejected(RuntimeError):
    pass


def role_assets(manifest: str) -> dict[str, int]:
    doc = tomllib.loads(manifest)
    return {r["role"]: int(r["asset"]) for r in doc["population"]["roles"]}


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


def behaviour_pass(env, seed: int, rule: str, eligible_assets: set[int], min_actions: int):
    """Run the behaviour episode; return eligible decisions (barrier, node, seq), the number
    of decisions and the outcome."""
    from oal.env import outcome_rows

    b = env.reset(np.array([seed], np.uint64))
    barrier, rows, eligible = 0, 0, []
    while len(b):
        for i in range(len(b)):
            node, seq = int(b.keys[i, 1]), int(b.keys[i, 2])
            if node in eligible_assets and int(b.valid[i].sum()) >= min_actions:
                eligible.append((barrier, node, seq))
        rows += len(b)
        b = env.step(env.rule_choices(rule))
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
    from oal.env import DecisionBatch, native_layout
    from oal.qwen.dataset import byte_length, validate_row
    from oal.ranker.demonstrations import (
        FORK_V1,
        FORK_V1_REVISION,
        SHARE_TIE_TOLERANCE,
        Focal,
        fork_continuations,
        fork_v1_label,
        tensor_row_sha256,
        transferred_input_bytes,
    )

    t0 = time.perf_counter()
    seed, parent, rule = task["seed"], task["parent"], task["rule"]
    manifest = generate_manifest(
        Path(task["oal_bin"]), task["family_file"], task["family"], task["regime"], seed
    )
    roles = role_assets(manifest)
    eligible_assets = {roles[r] for r in task["decision_roles"] if r in roles}
    f = factory_for(manifest, rule, 1)
    env = f(1)
    physics = str(env.physics_digest)
    eligible, n_rows, n_barriers, beh = behaviour_pass(
        env, seed, rule, eligible_assets, task["min_feasible_actions"]
    )
    prio = {(n, s): keyed_u64(SELECT_SCHEME, parent, n, s) for _, n, s in eligible}
    chosen = sorted(eligible, key=lambda e: (prio[(e[1], e[2])], e[1], e[2]))
    chosen = chosen[: task["max_decisions_per_parent"]]
    t_beh = time.perf_counter() - t0

    # Replay; capture snapshot, record and tensors at each selected barrier.
    want = {}
    for barrier, n, s in chosen:
        want.setdefault(barrier, []).append((n, s))
    captured: dict[tuple[int, int], dict] = {}
    b = env.reset(np.array([seed], np.uint64))
    barrier = 0
    while len(b):
        if barrier in want:
            blob = env.snapshot(0)
            for n, s in want[barrier]:
                (i,) = np.flatnonzero((b.keys[:, 1] == n) & (b.keys[:, 2] == s))
                rec_json = env.records_json([int(i)])[0]
                captured[(n, s)] = {
                    "barrier": barrier,
                    "blob": blob,
                    "record_json": rec_json,
                    "tensors": {k: np.array(getattr(b, k)[i]) for k in OBS},
                    "tensor_sha256": tensor_row_sha256(DecisionBatch.coerce(b), int(i)),
                    "time_us": int(b.time_us[i]),
                    "valid": [int(x) for x in np.flatnonzero(b.valid[i])],
                }
        b = env.step(env.rule_choices(rule))
        barrier += 1
    (replay,) = [o for o in _outcomes(env)]
    if replay["digest"] != beh["digest"]:
        raise RuntimeError("the behaviour replay diverged from the first pass")

    t1 = time.perf_counter()
    keys = [(n, s) for _, n, s in chosen]
    focals = [
        Focal(n, s, captured[(n, s)]["blob"], tuple(captured[(n, s)]["valid"])) for n, s in keys
    ]
    forks = fork_continuations(
        factory_for(manifest, rule, task["fork_workers"]),
        focals,
        tuple(task["salts"]),
        None,
    )
    t_fork = time.perf_counter() - t1
    layout = native_layout()

    rows = []
    for (n, s), fr in zip(keys, forks["focals"], strict=True):
        cap = captured[(n, s)]
        record = json.loads(cap["record_json"])
        audit = {
            "parent_index": task["index"],
            "source": task["source"],
            "split": task["split"],
            "node": n,
            "seq": s,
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
            "candidate_applied": all(all(c["applied"]) for c in fr["candidates"]),
            "continuation_digests_sha256": _sha(_canon([c["digest"] for c in fr["candidates"]])),
        }
        cands = []
        for c in fr["candidates"]:
            cands.append(
                {
                    "id": c["id"],
                    "input_bytes": transferred_input_bytes(record, c["id"]),
                    "share": c["share"],
                    "receipt": c["receipt"],
                    "trouble": c["trouble"],
                    "violation": c["violation"],
                }
            )
        # Did the four hidden futures differ at all (any continuation digest), and did
        # they change a scored outcome of some candidate?
        audit["salt_changed_episode"] = any(len(set(c["digest"])) > 1 for c in fr["candidates"])
        audit["salt_changed_outcome"] = any(
            len(set(zip(c["share"], c["receipt"], c["trouble"], c["violation"], strict=True))) > 1
            for c in cands
        )
        label = fork_v1_label(cands, SHARE_TIE_TOLERANCE)
        row = {
            "schema": 1,
            "parent": parent,
            "episode": task["regime"],
            "decision": f"n{n}s{s}",
            "local": record,
            "target": None if label is None else label["target"],
            "teacher": FORK_V1,
            "weight": 1.0,
            "family": task["family"],
            "stratum": task["stratum"],
            "regime": task["regime"],
            "fork": {
                "revision": FORK_V1_REVISION,
                "rule": rule,
                "continuation": f"rule/{rule}",
                "salts": list(task["salts"]),
                "tie_tolerance": SHARE_TIE_TOLERANCE,
                "candidates": cands,
                "label": label,
                "audit": audit,
            },
        }
        status = "ok"
        detail = ""
        length = None
        if label is None:
            status = "all_candidates_violate"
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
        "manifest_sha256": _sha(manifest),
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


def run(
    cfg: dict,
    profile: str,
    out: Path,
    *,
    jobs: int = 8,
    fork_workers: int = 1,
    max_parents: int | None = None,
    log=print,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rstar = json.loads((PROGRAM / cfg["rstar_file"]).read_text())
    if rstar["rstar"] != cfg["rule"]:
        raise SystemExit(f"f_corpus.toml rule {cfg['rule']} is not the frozen R* {rstar['rstar']}")
    binary = oal_binary()
    if not binary.exists():
        raise SystemExit(f"oal binary {binary} not found; build it or set OAL_BIN")
    from oal.qwen.dataset import SPLIT_SCHEME

    quota = quotas(cfg, profile)
    left = dict(quota)
    available = {s["name"] for s in cfg["strata"] if s["status"] == "available"}
    max_length = int(cfg["max_tokens"]) - int(cfg["template_overhead"])
    parents = source_parents(cfg, profile)
    if max_parents is not None:
        parents = parents[:max_parents]
    common = {
        "rule": cfg["rule"],
        "salts": list(cfg["salts"]),
        "decision_roles": list(cfg["decision_roles"]),
        "min_feasible_actions": int(cfg["min_feasible_actions"]),
        "max_decisions_per_parent": int(cfg["max_decisions_per_parent"]),
        "max_length": max_length,
        "oal_bin": str(binary),
        "fork_workers": fork_workers,
        "source": source_namespace(cfg, profile),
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
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=_init_worker) as pool:
        while pos < len(parents) and open_quota():
            batch = parents[pos : pos + chunk]
            pos += len(batch)
            plan = []
            for index, seed in batch:
                a = assign(cfg, str(seed), cache)
                key = (a.split, a.stratum)
                if not a.available or left[key] <= 0:
                    plan.append((index, seed, a, None))
                else:
                    task = common | {
                        "index": index,
                        "seed": seed,
                        "parent": str(seed),
                        "split": a.split,
                        "stratum": a.stratum,
                        "family": a.family,
                        "family_file": a.family_file,
                        "regime": a.regime,
                    }
                    plan.append((index, seed, a, task))
            futures = {
                i: pool.submit(process_parent, t) for i, (_, _, _, t) in enumerate(plan) if t
            }
            for i, (index, seed, a, task) in enumerate(plan):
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
            done = {k: quota[k] - left[k] for k in quota}
            log(
                json.dumps(
                    {
                        "progress": pos,
                        "accepted": len(accepted),
                        "processed": stats["processed"],
                        "wall_s": round(time.perf_counter() - t0, 1),
                        "filled": {f"{k[0]}/{k[1]}": v for k, v in done.items() if v},
                    }
                ),
                file=sys.stderr,
            )
    wall = time.perf_counter() - t0
    _write_jsonl(out / "rows.jsonl", accepted)
    _write_jsonl(out / "ledger.jsonl", ledger)
    _save_tensors(out / "tensors.npz", tensors)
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
    run_info = {
        "schema": CORPUS_SCHEMA,
        "protocol": cfg["protocol"],
        "profile": profile,
        "evidence": "simulated",
        "source": source_namespace(cfg, profile),
        "parents_considered": pos,
        "config_sha256": config_sha256(cfg),
        "split_scheme": SPLIT_SCHEME,
        "select_scheme": SELECT_SCHEME,
        "stratum_scheme": STRATUM_SCHEME,
        "regime_scheme": REGIME_SCHEME,
        "rule": cfg["rule"],
        "salts": list(cfg["salts"]),
        "quotas": {f"{k[0]}/{k[1]}": v for k, v in quota.items()},
        "shortfall": shortfall,
        "stats": dict(stats),
        "sampled": dict(sampled),
        "oversize_rate": oversize_rate,
        "stratum_loss": loss,
        "stop": stop,
        "max_length_bytes": max_length,
        "jobs": jobs,
        "fork_workers": fork_workers,
        "cost_measured": dict(cost) | {"wall_s": wall},
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "run.json").write_text(json.dumps(run_info, indent=2, sort_keys=True) + "\n")
    return run_info


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "wb") as f:
        f.writelines(_canon(r) + b"\n" for r in rows)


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
    np.savez_compressed(path, **arrays)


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
    `DemoDataset` per split) from the stored rows and tensors. Pure function of the inputs."""
    from oal.qwen import dataset
    from oal.qwen.canonical import file_sha256
    from oal.ranker.demonstrations import TARGETS, DemoDataset

    dest.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(run_dir / "rows.jsonl")
    with np.load(run_dir / "tensors.npz") as z:
        tens = {k: z[k] for k in OBS}
    h = holdout_stratum(cfg)
    holdout = dataset.HoldoutSpec(
        {h["holdout_name"]: sorted({f["name"] for f in h["families"]})} if h else {}
    )
    if h and not h["families"]:
        holdout = dataset.HoldoutSpec({})
    max_length = int(cfg["max_tokens"]) - int(cfg["template_overhead"])
    built = dataset.build(list(enumerate(rows, start=1)), holdout=holdout, max_length=max_length)
    built.input_sha256 = file_sha256(run_dir / "rows.jsonl")
    report = dataset.write(built, dest / "qwen")
    if built.rejections:
        raise RuntimeError(f"the dataset tooling rejected {len(built.rejections)} accepted rows")
    index = {dataset.example_id(r): i for i, r in enumerate(rows)}
    numeric = {}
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
                "k_effective": len(cfg["salts"]),
                "salts": list(cfg["salts"]),
                "example_ids": [e.example_id for e in examples],
                "backend": "native",
                "evidence": "simulated",
            },
        )
        ds.save(dest / "numeric" / f"{split}.npz")
        numeric[split] = {
            "rows": len(idx),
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
        "statistics": report["statistics"],
    }
    (dest / "assembly.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="generate the corpus")
    r.add_argument("--profile", choices=("development", "production"), required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--config", type=Path, default=CONFIG)
    r.add_argument("--jobs", type=int, default=8)
    r.add_argument("--fork-workers", type=int, default=1)
    r.add_argument("--max-parents", type=int, default=None)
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
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "run":
        info = run(
            cfg,
            args.profile,
            args.out,
            jobs=args.jobs,
            fork_workers=args.fork_workers,
            max_parents=args.max_parents,
        )
        print(json.dumps({k: info[k] for k in ("stats", "shortfall", "stop", "cost_measured")}))
        return 3 if info["stop"] else 0
    if args.cmd == "assemble":
        s = assemble(args.dir, args.dir / args.into, cfg)
        print(json.dumps({k: s[k] for k in ("dataset_sha256", "split_sha256", "numeric_sha256")}))
        return 0
    from oal.program import f_audit

    if args.cmd == "audit":
        ok = f_audit.audit_and_freeze(args.dir, cfg, jobs=args.jobs, sample=args.sample)
        return 0 if ok else 4
    ok = f_audit.verify_freeze(args.dir, cfg)
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
