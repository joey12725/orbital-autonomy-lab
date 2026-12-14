"""Experiment F audit: the ten leakage checks, regeneration, double assembly and the freeze.

Protocol OAL-CPU-01, section 7 ("Required leakage checks", "Hashing and freezing"). Reads a
corpus run directory written by `oal.program.f_corpus run` and writes:

- `audit/leakage.json`: every check with status `pass`, `fail` or `not_applicable` and detail;
- `audit/duplicates.json`: the visible-observation hash intersection audit;
- `audit/regeneration.json`: an independent regeneration of a keyed ~1% parent sample;
- `assembly-a/`, `assembly-b/`: two assembly passes over the stored inputs;
- `parents.json`: parent lists per split with the hash-assignment scheme;
- `freeze.json`: the freeze manifest (schema `experiments/program/f_freeze.schema.json`).

A production freeze needs every check to pass, no stop condition, a clean tree and full quotas.
Anything else is recorded with status `not_frozen` (or `development` for the development
profile) and the reasons, never silently accepted.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from oal.program import f_corpus as F

FREEZE_SCHEMA = "oal.f.freeze/1"
REGEN_SCHEME = "oal.f.regen/1"
LABEL_RULE = (
    "1 exclude candidates with any hard violation; 2 highest mean split share "
    "(tolerance 1e-9); 3 higher focal qualifying-receipt probability; 4 lower executor "
    "reserve-crossing probability; 5 fewer transferred input bytes; 6 lowest menu index"
)


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check(cid: int, name: str, ok: bool | None, detail: Any) -> dict:
    status = "not_applicable" if ok is None else ("pass" if ok else "fail")
    return {"id": cid, "name": name, "status": status, "detail": detail}


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=F.REPO, capture_output=True, text=True, check=False)
    return out.stdout.strip()


# ----------------------------------------------------------------------------
# Leakage checks
# ----------------------------------------------------------------------------


def leakage_checks(run_dir: Path, cfg: dict, rows: list[dict], ledger: list[dict]) -> list:
    from oal.program import seeds as seedreg
    from oal.qwen.dataset import example_id, split_of
    from oal.qwen.render import UNITS_LEGEND, is_forbidden_key, messages_for, render_record

    info = json.loads((run_dir / "run.json").read_text())
    checks = []
    split_rows: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        split_rows[r["fork"]["audit"]["split"]].append(r)

    # 1. Parent overlap across splits, and against every other namespace of the registry.
    parent_split: dict[str, set] = defaultdict(set)
    for e in ledger:
        if e["kind"] == "parent":
            parent_split[e["parent"]].add(e["split"])
    for r in rows:
        parent_split[r["parent"]].add(r["fork"]["audit"]["split"])
    crossing = sorted(p for p, s in parent_split.items() if len(s) > 1)
    reg = seedreg.load()
    source = info["source"]
    corpus = np.array(sorted({int(p) for p in parent_split}), np.uint64)
    overlaps = {}
    in_source = True
    for name in seedreg.all_names(reg):
        exp = seedreg.expand(reg, name)
        hit = int(np.isin(corpus, exp).sum())
        if name == source:
            in_source = hit == len(corpus)
        elif hit:
            overlaps[name] = hit
    rehash = [
        p
        for p, s in parent_split.items()
        if not any(x.startswith("holdout-") for x in s) and s != {split_of(p)}
    ]
    checks.append(
        _check(
            1,
            "zero parent overlap across splits and other experiments' namespaces",
            not crossing and not overlaps and in_source and not rehash,
            {
                "parents": len(parent_split),
                "parents_in_several_splits": crossing[:10],
                "overlap_with_namespaces": overlaps,
                "all_parents_in_source_namespace": in_source,
                "source_namespace": source,
                "split_not_the_hash_rule": rehash[:10],
                "registry_sha256": _sha_file(seedreg.REGISTRY),
            },
        )
    )

    # 2. Snapshots and continuation descendants never shared across partitions.
    snap = defaultdict(set)
    desc = defaultdict(set)
    for e in ledger:
        if e["kind"] == "decision":
            snap[e["audit"]["snapshot_sha256"]].add((e["parent"], e["split"]))
            desc[e["audit"]["continuation_digests_sha256"]].add((e["parent"], e["split"]))
    # Two decisions at one barrier of one parent legitimately share the snapshot.
    shared = [
        h for h, s in snap.items() if len({x[1] for x in s}) > 1 or len({x[0] for x in s}) > 1
    ]
    shared_d = [h for h, s in desc.items() if len({x[1] for x in s}) > 1]
    checks.append(
        _check(
            2,
            "zero shared snapshots or continuation descendants across partitions",
            not shared and not shared_d,
            {
                "snapshots": len(snap),
                "snapshots_shared": len(shared),
                "descendant_sets": len(desc),
                "descendants_shared": len(shared_d),
            },
        )
    )

    # 3. No routing keys, asset IDs, seeds, counters, hidden causes, futures or outcomes in
    #    rendered inputs.
    problems = []
    for r in rows:
        eid = example_id(r)
        local = r["local"]
        bad = [k for k in _keys(local) if is_forbidden_key(k)]
        if bad:
            problems.append((eid, f"forbidden keys {bad[:3]}"))
        msgs = messages_for(local)
        user = msgs[1]["content"]
        rendered = render_record(local)
        if len(msgs) != 2 or not user.startswith(UNITS_LEGEND + "\n" + rendered.text + "\n"):
            problems.append((eid, "prompt holds more than the legend, record and ids"))
        au = r["fork"]["audit"]
        needles = [
            f"{r['family']}/{r['regime']}",
            r["regime"],
            r["family"],
            au["physics_digest"],
            au["behaviour_digest"],
            au["snapshot_sha256"],
        ]
        if len(r["parent"]) >= 12:  # a 64-bit keyed parent seed; short ids collide with numbers
            needles.append(r["parent"])
        text = msgs[0]["content"] + user
        leaked = [n for n in needles if n and n in text]
        if leaked:
            problems.append((eid, f"prompt contains {leaked}"))
        if not (au["prefork_record_identical"] and au["prefork_all_slots_identical"]):
            problems.append((eid, "record not captured before the fork"))
    checks.append(
        _check(
            3,
            "no routing keys, asset ids, seeds, counters, hidden faults, futures or outcomes "
            "in rendered inputs",
            not problems,
            {
                "rows": len(rows),
                "problems": problems[:10],
                "method": "strict schema renderer (every field named, forbidden keys refused); "
                "prompt = legend + record + valid ids only; scenario names, digests and keyed "
                "parent seeds absent from the text; record captured before any fork; the "
                "engine keeps routing keys and scenario.private out of records (crates/README.md)",
            },
        )
    )

    # 4. Targets inside the menu, ids equal indices, fork candidates = valid menu.
    bad4 = []
    for r in rows:
        ids = [c["id"] for c in r["local"]["candidates"]]
        if ids != list(range(len(ids))) or r["target"] not in ids:
            bad4.append(example_id(r))
        if [c["id"] for c in r["fork"]["candidates"]] != ids:
            bad4.append(example_id(r))
    checks.append(
        _check(4, "every target in the valid menu; menu ids equal indices", not bad4, bad4[:10])
    )

    # 5. Canonical records agree with the native barrier that produced the row.
    bad5 = [
        example_id(r)
        for r in rows
        if r["fork"]["audit"]["join_errors"]
        or not r["fork"]["audit"]["prefork_record_identical"]
        or not r["fork"]["audit"]["prefork_tensor_identical"]
    ]
    checks.append(
        _check(
            5,
            "canonical records agree with the native barrier (record-tensor join, re-observed)",
            not bad5,
            {"rows": len(rows), "failing": bad5[:10]},
        )
    )

    # 6. Visible-observation hash intersection across splits; same-state duplicates.
    dup = duplicate_audit(rows)
    (run_dir / "audit").mkdir(exist_ok=True)
    (run_dir / "audit" / "duplicates.json").write_text(json.dumps(dup, indent=2) + "\n")
    checks.append(
        _check(
            6,
            "visible-observation hash intersection audit; no duplicate copied from one state",
            dup["same_state_duplicates"] == 0,
            {k: v for k, v in dup.items() if k != "examples"},
        )
    )

    # 7. Swapping hidden futures leaves prompts, tensors, candidate order and delays unchanged.
    bad7 = [example_id(r) for r in rows if not r["fork"]["audit"]["prefork_all_slots_identical"]]
    checks.append(
        _check(
            7,
            "swapping hidden futures leaves prompts, tensors, candidate order and delays unchanged",
            not bad7,
            {
                "rows": len(rows),
                "failing": bad7[:10],
                "method": "every (candidate, salt) slot of every row re-observed after restore and "
                "reseed exposes a byte-identical record (including due, hence the decision delay) "
                "and tensor row; the regeneration sample repeats this for every row of the "
                "barrier under salts 0, 7 and 99",
            },
        )
    )

    # 8. Freshness-redacted estimates cannot reveal the age treatment.
    checks.append(
        _check(
            8,
            "assigned age treatment not reconstructible from a freshness-redacted field",
            None,
            "no freshness-redacted view exists in this corpus: the judgment stratum is missing "
            "and the no-freshness ablation belongs to Experiment C's ranker "
            "(oal.ranker / oal_policy::ablation); rerun when both exist",
        )
    )

    # 9. No test or held-out rows in normalization, prompt examples or balancing.
    from oal.ranker.demonstrations import FORK_V1_REVISION

    bad9 = []
    cache: dict = {}
    for r in rows:
        a = F.assign(cfg, r["parent"], cache)
        au = r["fork"]["audit"]
        if (a.split, a.stratum, a.family, a.regime) != (
            au["split"],
            r["stratum"],
            r["family"],
            r["regime"],
        ):
            bad9.append((example_id(r), "assignment is not the keyed function of the parent"))
        if au["selection_priority"] != F.keyed_u64(
            F.SELECT_SCHEME, r["parent"], au["node"], au["seq"]
        ):
            bad9.append((example_id(r), "selection priority is not keyed"))
        if r["fork"]["revision"] != FORK_V1_REVISION:
            bad9.append((example_id(r), "teacher revision differs"))
    checks.append(
        _check(
            9,
            "no test or held-out rows in normalization statistics, prompt examples or balancing",
            not bad9,
            {
                "problems": bad9[:10],
                "method": "prompts carry no examples (system + one user turn of the row's own "
                "record); split, stratum, family and regime are keyed on the parent and "
                "selection on (parent, node, seq) only, recomputed here for every row; quotas "
                "are per split and stratum and never read a label; the corpus computes no "
                "normalization statistics",
            },
        )
    )

    # 10. Preprocessing fitted on train only and frozen.
    checks.append(
        _check(
            10,
            "all preprocessing fitted on the training split and frozen",
            True,
            {
                "fitted_preprocessing": [],
                "method": "the corpus ships raw engine tensors and a fixed-revision renderer; "
                "the numeric companion is one file per split so a consumer fits only on "
                "numeric/train.npz; consumers must record what they fit",
            },
        )
    )
    return checks


def _keys(obj: Any):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def duplicate_audit(rows: list[dict]) -> dict:
    """Exact canonical-record hashes and normalized (rendered) observation hashes per split."""
    from oal.qwen.canonical import canonical_sha256
    from oal.qwen.render import render_record

    exact: dict[str, list] = defaultdict(list)
    norm: dict[str, list] = defaultdict(list)
    for r in rows:
        sp = r["fork"]["audit"]["split"]
        exact[canonical_sha256(r["local"])].append((r["parent"], sp))
        norm[hashlib.sha256(render_record(r["local"]).text.encode()).hexdigest()].append(
            (r["parent"], sp)
        )

    def summarize(table):
        within = sum(len(v) - 1 for v in table.values() if len(v) > 1)
        cross = [h for h, v in table.items() if len({x[1] for x in v}) > 1]
        same_parent = sum(len(v) - len({x[0] for x in v}) for v in table.values())
        natural = sum(1 for v in table.values() if len(v) > 1 and len({x[0] for x in v}) == len(v))
        return {
            "distinct": len(table),
            "repeated_rows": within,
            "cross_split_hashes": len(cross),
            "same_parent_repeats": same_parent,
            "natural_repeats_across_parents": natural,
        }

    e, n = summarize(exact), summarize(norm)
    return {
        "exact_record": e,
        "normalized_observation": n,
        "same_state_duplicates": e["same_parent_repeats"],
        "examples": [v for v in exact.values() if len(v) > 1][:10],
    }


# ----------------------------------------------------------------------------
# Regeneration of a keyed sample, with the hidden-future swap on whole barriers
# ----------------------------------------------------------------------------


def regen_sample(rows: list[dict], fraction: float) -> list[str]:
    parents = sorted({r["parent"] for r in rows}, key=lambda p: F.keyed_u64(REGEN_SCHEME, p))
    k = max(1, round(fraction * len(parents)))
    return parents[:k]


def _regen_task(task: dict) -> dict:
    res = F._process_parent(task)
    swap = barrier_swap_check(task)
    return {
        "rows": [r["row"] for r in res["rows"]],
        "statuses": [r["status"] for r in res["rows"]],
        "swap": swap,
    }


def barrier_swap_check(task: dict, salts=(0, 7, 99)) -> dict:
    """Restore the snapshot at each selected barrier under several salts; every row of the
    barrier must expose identical records, tensors and candidate order."""
    from oal.ranker.demonstrations import tensor_row_sha256

    manifest = F.generate_manifest(
        Path(task["oal_bin"]), task["family_file"], task["family"], task["regime"], task["seed"]
    )
    f = F.factory_for(manifest, task["rule"], 1)
    env = f(1)
    b = env.reset(np.array([task["seed"]], np.uint64))
    blobs = []
    barrier = 0
    while len(b) and len(blobs) < 4:
        if barrier % 7 == 0:
            blobs.append(env.snapshot(0))
        b = env.step(env.rule_choices(task["rule"]))
        barrier += 1
    checked, ok = 0, True
    for blob in blobs:
        fenv = f(len(salts))
        for j, s in enumerate(salts):
            fenv.restore(j, blob)
            fenv.reseed_future(j, s)
        ob = fenv.observe()
        recs = fenv.records_json()
        per = defaultdict(list)
        for i in range(len(ob)):
            j = int(ob.keys[i, 0])
            per[j].append(
                (int(ob.keys[i, 1]), int(ob.keys[i, 2]), recs[i], tensor_row_sha256(ob, i))
            )
        views = [per[j] for j in range(len(salts))]
        ok &= all(v == views[0] for v in views)
        checked += len(views[0])
    return {"barriers": len(blobs), "rows": checked, "identical": bool(ok)}


def regenerate(run_dir: Path, cfg: dict, rows: list[dict], fraction: float, jobs: int) -> dict:
    """Independently regenerate the rows of a keyed sample of parents from scratch and
    compare records, candidate targets and labels byte for byte."""
    from oal.qwen.canonical import canonical_bytes

    info = json.loads((run_dir / "run.json").read_text())
    sample = regen_sample(rows, fraction)
    by_parent = defaultdict(list)
    for r in rows:
        by_parent[r["parent"]].append(r)
    tasks = []
    for p in sample:
        r0 = by_parent[p][0]
        a = F.assign(cfg, p, {})
        tasks.append(
            {
                "rule": cfg["rule"],
                "salts": list(cfg["salts"]),
                "decision_roles": list(cfg["decision_roles"]),
                "min_feasible_actions": int(cfg["min_feasible_actions"]),
                "max_decisions_per_parent": int(cfg["max_decisions_per_parent"]),
                "max_length": info["max_length_bytes"],
                "oal_bin": str(F.oal_binary()),
                "fork_workers": 1,
                "source": info["source"],
                "index": r0["fork"]["audit"]["parent_index"],
                "seed": int(p),
                "parent": p,
                "split": a.split,
                "stratum": a.stratum,
                "family": a.family,
                "family_file": a.family_file,
                "regime": a.regime,
            }
        )
    import multiprocessing as mp

    with ProcessPoolExecutor(
        max_workers=max(1, min(jobs, len(tasks))), mp_context=mp.get_context("spawn")
    ) as pool:
        results = list(pool.map(_regen_task, tasks))
    compared, mismatches = 0, []
    swaps = []
    for p, res in zip(sample, results, strict=True):
        regen = {f"{r['parent']}:{r['episode']}:{r['decision']}": r for r in res["rows"]}
        swaps.append(res["swap"])
        for r in by_parent[p]:
            key = f"{r['parent']}:{r['episode']}:{r['decision']}"
            g = regen.get(key)
            compared += 1
            if g is None:
                mismatches.append((key, "not regenerated"))
                continue
            for field in ("local", "target"):
                if canonical_bytes(g[field]) != canonical_bytes(r[field]):
                    mismatches.append((key, field))
            for field in ("candidates", "label", "salts", "revision"):
                if canonical_bytes(g["fork"][field]) != canonical_bytes(r["fork"][field]):
                    mismatches.append((key, f"fork.{field}"))
    return {
        "scheme": REGEN_SCHEME,
        "fraction": fraction,
        "parents": sample,
        "rows_compared": compared,
        "mismatches": mismatches,
        "barrier_swap": {
            "barriers": sum(s["barriers"] for s in swaps),
            "rows": sum(s["rows"] for s in swaps),
            "identical": all(s["identical"] for s in swaps),
            "salts": [0, 7, 99],
        },
        "passed": compared > 0 and not mismatches and all(s["identical"] for s in swaps),
    }


# ----------------------------------------------------------------------------
# Corpus statistics
# ----------------------------------------------------------------------------


def corpus_statistics(rows: list[dict], ledger: list[dict]) -> dict:
    from oal.qwen.dataset import byte_length
    from oal.qwen.render import action_type

    by_split: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_split[r["fork"]["audit"]["split"]].append(r)

    def q(values):
        if not values:
            return {}
        v = np.sort(np.asarray(values))
        return {
            "n": len(v),
            "min": float(v[0]),
            "p50": float(np.quantile(v, 0.5)),
            "p95": float(np.quantile(v, 0.95)),
            "max": float(v[-1]),
            "mean": float(v.mean()),
        }

    out = {}
    for split, rs in sorted(by_split.items()):
        labels = [r["fork"]["label"] for r in rs]
        out[split] = {
            "rows": len(rs),
            "parents": len({r["parent"] for r in rs}),
            "strata": dict(Counter(r["stratum"] for r in rs)),
            "regimes": dict(Counter(r["regime"] for r in rs)),
            "target_action": dict(
                Counter(action_type(r["local"]["candidates"][r["target"]]) for r in rs)
            ),
            "target_index": dict(Counter(str(r["target"]) for r in rs)),
            "menu_size": dict(Counter(str(len(r["local"]["candidates"])) for r in rs)),
            "rendered_bytes": q([byte_length(r) for r in rs]),
            "examples_per_parent": dict(
                Counter(str(v) for v in Counter(r["parent"] for r in rs).values())
            ),
            "decided_by": dict(Counter(lab["decided_by"] for lab in labels)),
            "share_tie_rate": float(
                np.mean([lab["decided_by"] not in ("share", "only") for lab in labels])
            ),
            "full_tie_rate": float(np.mean([lab["decided_by"] == "index" for lab in labels])),
            "salt_changed_episode_rate": float(
                np.mean([r["fork"]["audit"]["salt_changed_episode"] for r in rs])
            ),
            "salt_changed_outcome_rate": float(
                np.mean([r["fork"]["audit"]["salt_changed_outcome"] for r in rs])
            ),
            "candidate_spread_share": q(
                [
                    max(np.mean(c["share"]) for c in r["fork"]["candidates"])
                    - min(np.mean(c["share"]) for c in r["fork"]["candidates"])
                    for r in rs
                ]
            ),
        }
    rejected = Counter(
        e["status"] for e in ledger if e["kind"] == "decision" and e["status"] != "ok"
    )
    parents = Counter(e["status"] for e in ledger if e["kind"] == "parent")
    return {"splits": out, "rejected_decisions": dict(rejected), "parents": dict(parents)}


# ----------------------------------------------------------------------------
# Freeze
# ----------------------------------------------------------------------------


def _strip_paths(summary: dict) -> dict:
    return {k: v for k, v in summary.items() if k not in ("statistics",)}


def audit_and_freeze(run_dir: Path, cfg: dict, *, jobs: int = 8, sample: float = 0.01) -> bool:
    import oal_engine

    from oal.qwen import dataset as qd
    from oal.qwen import render
    from oal.ranker.demonstrations import FORK_V1_REVISION, SHARE_TIE_TOLERANCE

    t0 = time.perf_counter()
    info = json.loads((run_dir / "run.json").read_text())
    rows = F.read_jsonl(run_dir / "rows.jsonl")
    ledger = F.read_jsonl(run_dir / "ledger.jsonl")
    (run_dir / "audit").mkdir(exist_ok=True)

    # Two assembly passes over the stored inputs must agree on every hash and file.
    a = F.assemble(run_dir, run_dir / "assembly-a", cfg)
    b = F.assemble(run_dir, run_dir / "assembly-b", cfg)
    files_a = {
        p.relative_to(run_dir / "assembly-a").as_posix(): _sha_file(p)
        for p in sorted((run_dir / "assembly-a").rglob("*"))
        if p.is_file() and p.suffix != ".npz"
    }
    files_b = {
        p.relative_to(run_dir / "assembly-b").as_posix(): _sha_file(p)
        for p in sorted((run_dir / "assembly-b").rglob("*"))
        if p.is_file() and p.suffix != ".npz"
    }
    double = {
        "identical": _strip_paths(a) == _strip_paths(b) and files_a == files_b,
        "dataset_sha256": a["dataset_sha256"],
        "numeric_sha256": a["numeric_sha256"],
    }

    checks = leakage_checks(run_dir, cfg, rows, ledger)
    regen = regenerate(run_dir, cfg, rows, sample, jobs) if rows else {"passed": False}
    (run_dir / "audit" / "regeneration.json").write_text(json.dumps(regen, indent=2) + "\n")
    leak = {"schema": "oal.f.leakage/1", "checks": checks}
    (run_dir / "audit" / "leakage.json").write_text(json.dumps(leak, indent=2) + "\n")

    parents: dict[str, list] = defaultdict(list)
    phys = {}
    for e in ledger:
        if e["kind"] == "parent" and e["status"] == "processed":
            phys[e["parent"]] = {
                "physics_digest": e["physics_digest"],
                "manifest_sha256": e["manifest_sha256"],
                "family": e["family"],
                "regime": e["regime"],
                "stratum": e["stratum"],
            }
    for r in rows:
        parents[r["fork"]["audit"]["split"]].append(r["parent"])
    parent_doc = {
        "scheme": {
            "split": qd.SPLIT_SCHEME,
            "bounds": list(qd.SPLIT_BOUNDS),
            "stratum": F.STRATUM_SCHEME,
            "regime": F.REGIME_SCHEME,
            "select": F.SELECT_SCHEME,
        },
        "source": info["source"],
        "splits": {k: sorted(set(v), key=int) for k, v in sorted(parents.items())},
        "processed": phys,
    }
    (run_dir / "parents.json").write_text(json.dumps(parent_doc, indent=2, sort_keys=True) + "\n")

    snapshot_audit = hashlib.sha256(
        "\n".join(
            sorted(e["audit"]["snapshot_sha256"] for e in ledger if e["kind"] == "decision")
        ).encode()
    ).hexdigest()
    outcome_audit = hashlib.sha256(
        "\n".join(
            sorted(
                e["audit"]["continuation_digests_sha256"] for e in ledger if e["kind"] == "decision"
            )
        ).encode()
    ).hexdigest()
    git_rev = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain")
    stats = corpus_statistics(rows, ledger)
    passed = all(c["status"] != "fail" for c in checks)
    full = all(v["missing"] == 0 for v in info["shortfall"].values())
    reasons = []
    if not passed:
        reasons.append("a leakage check failed")
    if not regen.get("passed"):
        reasons.append("independent regeneration failed")
    if not double["identical"]:
        reasons.append("two assembly passes differ")
    if info["stop"]:
        reasons.extend(info["stop"])
    if not full:
        reasons.append("quotas not met (see shortfall)")
    if dirty:
        reasons.append("work tree not clean")
    if any(c["status"] == "not_applicable" for c in checks):
        reasons.append("a leakage check is not applicable yet (see leakage.json)")
    status = (
        "development"
        if info["profile"] == "development"
        else ("frozen" if not reasons else "not_frozen")
    )
    engine_file = Path(oal_engine.__file__).parent
    so = sorted(engine_file.glob("*.so"))
    families = {
        f["file"]: _sha_file(F.REPO / f["file"]) for s in cfg["strata"] for f in s["families"]
    }
    freeze = {
        "schema": FREEZE_SCHEMA,
        "protocol": cfg["protocol"],
        "profile": info["profile"],
        "status": status,
        "reasons": reasons,
        "evidence": "simulated",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": {"revision": git_rev, "clean": not dirty},
        "config": {"path": "experiments/program/f_corpus.toml", "sha256": F.config_sha256(cfg)},
        "rstar": {
            "rule": cfg["rule"],
            "file_sha256": _sha_file(F.PROGRAM / cfg["rstar_file"]),
        },
        "teacher": {
            "name": "fork-v1",
            "revision": FORK_V1_REVISION,
            "continuation_policy": f"rule/{cfg['rule']} on every node (EngineRule, explicit menu "
            "index; never abstention)",
            "salts": list(cfg["salts"]),
            "k_effective": len(cfg["salts"]),
            "label_rule": LABEL_RULE,
            "share_tie_tolerance": SHARE_TIE_TOLERANCE,
        },
        "sampler": {
            "select_scheme": F.SELECT_SCHEME,
            "stratum_scheme": F.STRATUM_SCHEME,
            "regime_scheme": F.REGIME_SCHEME,
            "max_decisions_per_parent": cfg["max_decisions_per_parent"],
            "decision_roles": cfg["decision_roles"],
            "min_feasible_actions": cfg["min_feasible_actions"],
        },
        "native": {
            "obs_schema": str(oal_engine.OBS_SCHEMA),
            "schema_digest": str(oal_engine.schema_digest()),
            "module_sha256": _sha_file(so[0]) if so else None,
            "oal_cli_sha256": _sha_file(F.oal_binary()),
            "layout_sha256": hashlib.sha256(oal_engine.layout_json().encode()).hexdigest(),
        },
        "renderer": {
            "revision": render.RENDER_REVISION,
            "record_schema": render.RECORD_SCHEMA,
            "counter": "utf8_bytes",
            "max_tokens": cfg["max_tokens"],
            "template_overhead": cfg["template_overhead"],
            "tokenizer_revision": "not pinned: model.id and model.revision are TODO-PIN",
        },
        "inputs": {
            "families": families,
            "seeds_toml_sha256": _sha_file(F.PROGRAM / "seeds.toml"),
            "rows_sha256": a["rows_sha256"],
            "tensors_sha256": a["tensors_sha256"],
            "ledger_sha256": _sha_file(run_dir / "ledger.jsonl"),
            "parents_sha256": _sha_file(run_dir / "parents.json"),
        },
        "hashes": {
            "dataset_sha256": a["dataset_sha256"],
            "split_sha256": a["split_sha256"],
            "qwen_files": a["qwen_files"],
            "numeric_sha256": a["numeric_sha256"],
            "numeric": a["numeric"],
            "row_hashes_sha256": a["row_hashes_sha256"],
            "snapshot_audit_sha256": snapshot_audit,
            "outcome_audit_sha256": outcome_audit,
            "leakage_sha256": _sha_file(run_dir / "audit" / "leakage.json"),
        },
        "checks": {
            "leakage": {c["name"]: c["status"] for c in checks},
            "regeneration": {
                k: regen.get(k) for k in ("passed", "rows_compared", "fraction", "barrier_swap")
            },
            "double_assembly": double,
        },
        "quotas": info["quotas"],
        "shortfall": info["shortfall"],
        "stop": info["stop"],
        "oversize_rate": info["oversize_rate"],
        "stratum_loss": info["stratum_loss"],
        "statistics": stats,
        "cost_measured": info["cost_measured"] | {"audit_wall_s": time.perf_counter() - t0},
    }
    (run_dir / "freeze.json").write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": status,
                "reasons": reasons,
                "checks": freeze["checks"]["leakage"],
                "regeneration": freeze["checks"]["regeneration"]["passed"],
                "double_assembly": double["identical"],
            },
            indent=2,
        )
    )
    return passed and bool(regen.get("passed")) and double["identical"]


def verify_freeze(run_dir: Path, cfg: dict) -> bool:
    """Recompute the assembly from the stored inputs and compare with freeze.json."""
    freeze = json.loads((run_dir / "freeze.json").read_text())
    s = F.assemble(run_dir, run_dir / "assembly-verify", cfg)
    problems = []
    for k in ("dataset_sha256", "split_sha256", "numeric_sha256", "row_hashes_sha256"):
        if s[k] != freeze["hashes"][k]:
            problems.append(k)
    if s["qwen_files"] != freeze["hashes"]["qwen_files"]:
        problems.append("qwen_files")
    if s["rows_sha256"] != freeze["inputs"]["rows_sha256"]:
        problems.append("rows")
    if F.config_sha256(cfg) != freeze["config"]["sha256"]:
        problems.append("config")
    if _sha_file(run_dir / "ledger.jsonl") != freeze["inputs"]["ledger_sha256"]:
        problems.append("ledger")
    print(json.dumps({"verified": not problems, "problems": problems}))
    return not problems
