"""Experiment F leakage check 8: the freshness-redacted view cannot reveal the age treatment.

Ruling B of docs/amendments-before-freeze.md (entry 83). Runs inside the sealed builder
(`f_audit.audit_and_freeze`) on every accepted judgment row of every split:

- **Source.** The row's parent and cell are regenerated natively (`oal-judgment manifest`, R*
  to Experiment C's focal decision, E's decision on job 1 at its release, as the corpus run
  captures it) and the record, tensors and R*_age choice must equal the stored row.
- **Age twin.** The same parent, advertised load and actual load at the opposite advert age.
  Its release barrier is regenerated for the audit only: a twin is never added to the corpus,
  its exports or any split. The dates must change, the advertised content and the menu must
  not, and the full input must register the manipulation (record and tensors differ). Under
  `no_fresh` (and `no_msgs`) everything a learner or its fallback reads must be identical:
  the projected record (and so its dates, estimates, history and its length, menu order and
  the assigned delay `due - now`), every tensor block with its padding and mask, and the
  projected fallback choice (`R*_age+no_fresh`, `R*_age+no_msgs`).
- **Advert twin.** The same parent, age and actual load with the opposite advertised load: the
  full input registers it, the `no_msgs` projection and its fallback choice do not.
- **Actual-load twin.** The same parent, age and advert with the opposite actual load: the full
  focal record and tensors are unchanged (the hidden assignment is invisible).
- **Negative control.** A deliberately leaky estimate (the `no_fresh` projection with each
  candidate's true information age put back) must be caught on every age pair, so the
  comparison has power.
- **Experiment C's own path.** `oal-judgment rows`, which writes C's treatment tensors and
  ablated rule choices, must give the same tensors under all three treatments and the same
  choices for every source row.

The projection is `oal_policy::ablation::project`, called through `oal_engine.project_record`:
the one function C's treatments use, never a copy. Pair counts, record hashes and every
discrepancy go to the sealed archive; only pass or fail is released. A pass excludes the
tested leakage paths; it cannot establish that age is causally isolated in the simulator.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from oal.program import f_corpus as F

CHECK8_SCHEME = "oal.f.check8/1"
TREATMENTS = ("full", "no_fresh", "no_msgs")
PAIR_KINDS = ("age", "advert", "actual")
# Every aspect compared exactly between the two records of a pair.
COMPARED = (
    (
        "projected record JSON (byte for byte): dates, advertised content, own state, job, "
        "attempts, forecasts, history and its length, menu order, estimates, assigned delay"
    ),
    "tensor blocks self_job, peers, history, candidates (float32, padding rows included)",
    "valid mask (bool)",
    "projected fallback choice of the age rule under the treatment",
)
# Rendered fields: the Qwen renderer reads full records only, so no ablated record is rendered
# (ruling B: "rendered fields where used").
RENDERED = "not used: no ablated record is rendered"
DATE_PATHS = (
    "peers[].advert.sampled",
    "peers[].advert.received",
    "peers[].last_heard",
    "attempts[].evidence_at",
    "forecasts[].issued",
)


# ----------------------------------------------------------------------------
# Cells and twins
# ----------------------------------------------------------------------------


def parse_cell(label: str) -> tuple[int, str, str]:
    age, adv, act = label.split("-")
    if not (age.startswith("age") and adv.startswith("adv_") and act.startswith("act_")):
        raise ValueError(f"not a judgment cell label: {label}")
    return int(age[3:]), adv[4:], act[4:]


def cell_label(age: int, adv: str, act: str) -> str:
    return f"age{age}-adv_{adv}-act_{act}"


def twin(label: str, kind: str, ages: tuple[int, int]) -> str:
    """The cell paired with `label`: the opposite age, advertised load or actual load, with the
    other two factors held."""
    age, adv, act = parse_cell(label)
    flip = {"empty": "busy", "busy": "empty"}
    if kind == "age":
        return cell_label(ages[1] if age == ages[0] else ages[0], adv, act)
    if kind == "advert":
        return cell_label(age, flip[adv], act)
    if kind == "actual":
        return cell_label(age, adv, flip[act])
    raise ValueError(kind)


def family_ages(family_file: str, family: str) -> tuple[int, int]:
    ages = [int(a) for a in F._read_family(str(family_file), family)["cells"]["ages_s"]]
    if len(ages) != 2 or ages[0] == ages[1]:
        raise ValueError("the judgment family has exactly two distinct advert ages")
    return ages[0], ages[1]


# ----------------------------------------------------------------------------
# Native capture of the focal release barrier
# ----------------------------------------------------------------------------


def capture_focal(task: dict, cell: str, specs: tuple[str, ...]) -> dict:
    """Regenerate one parent-cell natively and capture Experiment C's focal decision exactly as
    the corpus run does (`f_corpus.behaviour_pass`: R* everywhere before it; the first decision
    of the focal role at the focal job's release, with the focal trigger and value, among the
    eligible island decisions). Returns the record JSON, its batch tensors and the choices of
    `specs` (through the environment for unablated specs and `oal_engine.rule_choice`, the
    same policies, for every spec)."""
    import oal_engine

    manifest = F.generate_manifest(
        Path(task["oal_bin"]), task["family_file"], task["family"], cell, task["seed"]
    )
    focal = F.resolve_focal(task["focal"], manifest)
    assets = F.role_assets(manifest)
    asset_role = {a: r for r, a in assets.items()}
    env = F.factory_for(manifest, task["rule"], 1)(1)
    b = env.reset(np.array([task["seed"]], np.uint64))
    roles = tuple(task["decision_roles"])
    while len(b):
        cand = [
            i
            for i in range(len(b))
            if asset_role.get(int(b.keys[i, 1])) in roles
            and asset_role[int(b.keys[i, 1])] == focal["role"]
            and int(b.valid[i].sum()) >= task["min_feasible_actions"]
        ]
        recs = env.records_json(cand) if cand else []
        for i, rec in zip(cand, recs, strict=True):
            r = json.loads(rec)
            if (
                r["now"] == focal["time_us"]
                and r["trigger"] == focal["trigger"]
                and r["job"]["value"] == focal["value"]
            ):
                env_choice = int(np.asarray(env.rule_choices(task["focal_rule"]))[i])
                return {
                    "cell": cell,
                    "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
                    "record_json": rec,
                    "tensors": {k: np.array(getattr(b, k)[i]) for k in F.OBS},
                    "choices": {s: int(oal_engine.rule_choice(s, rec)) for s in specs},
                    "env_focal_choice": env_choice,
                }
        b = env.step(np.asarray(env.rule_choices(task["rule"]), np.int16))
    raise F.GeneratorRejected(f"cell {cell}: no focal decision")


def projection(record_json: str, treatment: str) -> tuple[str, dict[str, np.ndarray]]:
    """C's projection of a record and its tensors: `oal_policy::ablation::project` and
    `oal_contract::to_tensors` through the native module."""
    import oal_engine

    pj = oal_engine.project_record(record_json, treatment)
    return pj, {k: np.asarray(v) for k, v in oal_engine.record_tensors(pj).items()}


def leaky_no_fresh(record_json: str) -> tuple[str, dict[str, np.ndarray]]:
    """A deliberately leaky estimate: the `no_fresh` projection with every candidate's true
    information age (the full record's `info_age`) put back. The check must catch it."""
    import oal_engine

    full = json.loads(record_json)
    proj = json.loads(oal_engine.project_record(record_json, "no_fresh"))
    for c, f in zip(proj["candidates"], full["candidates"], strict=True):
        c["estimate"]["info_age"] = f["estimate"]["info_age"]
    pj = json.dumps(proj, separators=(",", ":"))
    return pj, {k: np.asarray(v) for k, v in oal_engine.record_tensors(pj).items()}


def differences(a: tuple[str, dict], b: tuple[str, dict], valid_a=None, valid_b=None) -> list:
    """Every compared aspect on which two (record JSON, tensors) views differ."""
    (ja, ta), (jb, tb) = a, b
    out = []
    if ja != jb:
        out.append("record")
    ra, rb = json.loads(ja), json.loads(jb)
    if len(ra["history"]) != len(rb["history"]):
        out.append("history_length")
    if [c["action"] for c in ra["candidates"]] != [c["action"] for c in rb["candidates"]]:
        out.append("menu_order")
    if [c["estimate"] for c in ra["candidates"]] != [c["estimate"] for c in rb["candidates"]]:
        out.append("estimates")
    if ra["due"] - ra["now"] != rb["due"] - rb["now"]:
        out.append("assigned_delay")
    for k in F.OBS:
        x, y = np.asarray(ta[k]), np.asarray(tb[k])
        if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y):
            out.append(f"tensor.{k}")
    va, vb = np.asarray(ta["valid"]), np.asarray(tb["valid"])
    n = int(va.sum())
    if va.shape == vb.shape and int(vb.sum()) == n:
        pad_a, pad_b = np.asarray(ta["candidates"])[n:], np.asarray(tb["candidates"])[n:]
        if not np.array_equal(pad_a, pad_b):
            out.append("padding")
    return out


def _date_values(rec: dict) -> dict[str, list]:
    peers = rec["peers"]
    return {
        "peers[].advert.sampled": [p["advert"] and p["advert"]["sampled"] for p in peers],
        "peers[].advert.received": [p["advert"] and p["advert"]["received"] for p in peers],
        "peers[].last_heard": [p["last_heard"] for p in peers],
        "attempts[].evidence_at": [a["evidence_at"] for a in rec["attempts"]],
        "forecasts[].issued": [f["issued"] for f in rec["forecasts"]],
    }


def _advert_content(rec: dict) -> list:
    return [
        None
        if p["advert"] is None
        else {k: v for k, v in p["advert"].items() if k not in ("sampled", "received")}
        for p in rec["peers"]
    ]


def _projection_keeps_menu(full_json: str, proj_json: str) -> bool:
    full, proj = json.loads(full_json), json.loads(proj_json)
    same_menu = [c["action"] for c in full["candidates"]] == [
        c["action"] for c in proj["candidates"]
    ]
    now = proj["now"]
    history_cut = all(e["at"] == now and e["kind"] != "advert" for e in proj["history"])
    return same_menu and history_cut


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _specs(focal_rule: str) -> tuple[str, ...]:
    return (focal_rule, f"{focal_rule}+no_fresh", f"{focal_rule}+no_msgs")


def check_row(task: dict) -> dict:
    """Capture the source and its three twins and compare them (runs in a worker)."""
    ages = tuple(task["ages"])
    specs = _specs(task["focal_rule"])
    src = capture_focal(task, task["cell"], specs)
    twins = {k: capture_focal(task, twin(task["cell"], k, ages), specs) for k in PAIR_KINDS}
    problems: list[str] = []
    stored = task["stored"]
    # The source row.
    if F._canon(json.loads(src["record_json"])) != F._canon(stored["local"]):
        problems.append("source: the regenerated record is not the stored row's")
    for k in F.OBS:
        if not np.array_equal(np.asarray(src["tensors"][k]), np.asarray(stored["tensors"][k])):
            problems.append(f"source: tensor {k} is not the stored row's")
    if src["choices"][task["focal_rule"]] != stored["rule_action"]:
        problems.append("source: the age rule's choice is not the stored r")
    if src["env_focal_choice"] != src["choices"][task["focal_rule"]]:
        problems.append("source: the engine's and the binding's age-rule choices differ")
    views = {
        name: {t: projection(c["record_json"], t) for t in TREATMENTS}
        for name, c in [("source", src), *twins.items()]
    }
    full_src = json.loads(src["record_json"])
    hashes = {name: {t: _sha(v[t][0]) for t in TREATMENTS} for name, v in views.items()}
    pairs: dict[str, dict] = {}
    # Age twin.
    tw = twins["age"]
    full_tw = json.loads(tw["record_json"])
    d_src, d_tw = _date_values(full_src), _date_values(full_tw)
    age = {
        "cell": tw["cell"],
        "dates_changed": [p for p in DATE_PATHS if d_src[p] != d_tw[p]],
        "advert_content_unchanged": _advert_content(full_src) == _advert_content(full_tw),
        "common_menu": [c["action"] for c in full_src["candidates"]]
        == [c["action"] for c in full_tw["candidates"]],
        "full_registers": differences(views["source"]["full"], views["age"]["full"]),
        "no_fresh": differences(views["source"]["no_fresh"], views["age"]["no_fresh"]),
        "no_msgs": differences(views["source"]["no_msgs"], views["age"]["no_msgs"]),
        "fallback_no_fresh": [
            src["choices"][f"{task['focal_rule']}+no_fresh"],
            tw["choices"][f"{task['focal_rule']}+no_fresh"],
        ],
        "fallback_no_msgs": [
            src["choices"][f"{task['focal_rule']}+no_msgs"],
            tw["choices"][f"{task['focal_rule']}+no_msgs"],
        ],
        "leaky_estimate_caught": differences(
            leaky_no_fresh(src["record_json"]), leaky_no_fresh(tw["record_json"])
        ),
    }
    if not age["dates_changed"]:
        problems.append("age twin: no message date changed")
    if not age["advert_content_unchanged"]:
        problems.append("age twin: the advertised content changed")
    if not age["common_menu"]:
        problems.append("age twin: the menu differs")
    if "record" not in age["full_registers"] or not any(
        x.startswith("tensor.") for x in age["full_registers"]
    ):
        problems.append("age twin: the full input does not register the manipulation")
    if age["no_fresh"]:
        problems.append(f"age twin: no_fresh differs in {age['no_fresh']}")
    if age["no_msgs"]:
        problems.append(f"age twin: no_msgs differs in {age['no_msgs']}")
    if len(set(age["fallback_no_fresh"])) != 1:
        problems.append("age twin: the no_fresh fallback choice differs")
    if len(set(age["fallback_no_msgs"])) != 1:
        problems.append("age twin: the no_msgs fallback choice differs")
    caught = age["leaky_estimate_caught"]
    age["negative_control_detected"] = "record" in caught and any(
        x.startswith("tensor.") for x in caught
    )
    if not age["negative_control_detected"]:
        problems.append("negative control: the leaky estimate was not caught")
    pairs["age"] = age
    # Advert twin.
    tw = twins["advert"]
    adv = {
        "cell": tw["cell"],
        "advert_content_changed": _advert_content(full_src)
        != _advert_content(json.loads(tw["record_json"])),
        "full_registers": differences(views["source"]["full"], views["advert"]["full"]),
        "no_msgs": differences(views["source"]["no_msgs"], views["advert"]["no_msgs"]),
        "fallback_no_msgs": [
            src["choices"][f"{task['focal_rule']}+no_msgs"],
            tw["choices"][f"{task['focal_rule']}+no_msgs"],
        ],
    }
    if not adv["advert_content_changed"] or "record" not in adv["full_registers"]:
        problems.append("advert twin: the full input does not register the changed advert")
    if adv["no_msgs"]:
        problems.append(f"advert twin: no_msgs differs in {adv['no_msgs']}")
    if len(set(adv["fallback_no_msgs"])) != 1:
        problems.append("advert twin: the no_msgs fallback choice differs")
    pairs["advert"] = adv
    # Actual-load twin: the hidden assignment must not reach the focal record.
    tw = twins["actual"]
    act = {
        "cell": tw["cell"],
        "full": differences(views["source"]["full"], views["actual"]["full"]),
        "age_rule_choice": [src["choices"][task["focal_rule"]], tw["choices"][task["focal_rule"]]],
    }
    if act["full"]:
        problems.append(f"actual-load twin: the full focal record differs in {act['full']}")
    if len(set(act["age_rule_choice"])) != 1:
        problems.append("actual-load twin: the age rule's choice differs")
    pairs["actual"] = act
    # The projection keeps the physical menu and cuts history to the decision instant.
    for name, v in views.items():
        for t in ("no_fresh", "no_msgs"):
            if not _projection_keeps_menu(v["full"][0], v[t][0]):
                problems.append(f"{name}: the {t} projection changes the menu or keeps history")
    return {
        "example_id": task["example_id"],
        "parent": task["parent"],
        "split": task["split"],
        "cell": task["cell"],
        "twins": {k: twins[k]["cell"] for k in PAIR_KINDS},
        "manifests_sha256": {
            "source": src["manifest_sha256"],
            **{k: twins[k]["manifest_sha256"] for k in PAIR_KINDS},
        },
        "record_sha256": hashes,
        "source_tensors": {t: views["source"][t][1] for t in TREATMENTS},
        "source_choices": src["choices"],
        "pairs": pairs,
        "problems": problems,
    }


def _check_row_safe(task: dict) -> dict:
    try:
        return check_row(task)
    except Exception as e:  # noqa: BLE001 - an engine or generator failure is a discrepancy
        return {
            "example_id": task["example_id"],
            "parent": task["parent"],
            "split": task["split"],
            "cell": task["cell"],
            "problems": [f"capture failed: {type(e).__name__}: {e}"[:500]],
        }


# ----------------------------------------------------------------------------
# Experiment C's own path: oal-judgment rows
# ----------------------------------------------------------------------------


def c_path_crosscheck(cfg: dict, results: list[dict], family_file: str) -> dict:
    """Run `oal-judgment rows` (C's writer of treatment tensors and ablated rule choices) on
    every source parent-cell and compare its tensors and choices with the check's own."""
    st = F.stratum(cfg, "judgment")
    ok = [r for r in results if "source_tensors" in r]
    if not ok:
        return {"items": 0, "mismatches": [], "passed": False}
    jb = F.judgment_binary(F.oal_binary())
    specs = _specs(st["_rule"])
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as d:
        items = Path(d) / "items"
        items.write_text("".join(f"{r['parent']} {r['cell']}\n" for r in ok))
        out = Path(d) / "rows.jsonl"
        cmd = [str(jb), "rows", "--rstar", cfg["_rules"]["rstar"], "--items", str(items)]
        cmd += ["--salts", "0", "--family", str(family_file), "--out", str(out), "--threads", "2"]
        for s in specs:
            cmd += ["--rule", s]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            return {
                "items": len(ok),
                "mismatches": [("*", f"oal-judgment rows failed: {res.stderr.strip()[-300:]}")],
                "passed": False,
            }
        native = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
    mism = []
    for r, j in zip(ok, native, strict=True):
        key = f"{r['parent']} {r['cell']}"
        if int(j["parent"]) != int(r["parent"]) or j["cell"] != r["cell"] or "rejected" in j:
            mism.append((key, "oal-judgment did not regenerate this parent-cell"))
            continue
        for t in TREATMENTS:
            for k in F.OBS:
                want = np.asarray(r["source_tensors"][t][k])
                got = np.asarray(j["tensors"][t][k], dtype=want.dtype)
                if got.shape != want.shape or not np.array_equal(got, want):
                    mism.append((key, f"{t} tensor {k}"))
        for s in specs:
            if int(j["rules"][s]) != int(r["source_choices"][s]):
                mism.append((key, f"choice of {s}"))
    return {"items": len(ok), "mismatches": mism, "passed": not mism and len(native) == len(ok)}


def _tmp_root() -> str | None:
    import os

    return os.environ.get("TMPDIR") or None


# ----------------------------------------------------------------------------
# The check
# ----------------------------------------------------------------------------


def judgment_tasks(cfg: dict, rows: list[dict], tensors: dict[str, np.ndarray]) -> list[dict]:
    """One task per accepted judgment row of every split, with the stored row facts."""
    from oal.qwen.dataset import example_id

    tasks = []
    for i, r in enumerate(rows):
        st = F.stratum(cfg, r["stratum"])
        if not any(F.is_judgment(F._family_doc(f)) for f in st.get("_families", [])):
            continue
        a = F.assign(cfg, r["parent"], {})
        tasks.append(
            {
                "example_id": example_id(r),
                "parent": r["parent"],
                "seed": int(r["parent"]),
                "split": r["fork"]["audit"]["split"],
                "cell": r["regime"],
                "ages": list(family_ages(a.family_file, a.family)),
                "oal_bin": str(F.oal_binary()),
                "rule": cfg["_rules"]["rstar"],
                "focal_rule": st["_rule"],
                "decision_roles": list(cfg["decision_roles"]),
                "min_feasible_actions": int(cfg["min_feasible_actions"]),
                "stored": {
                    "local": r["local"],
                    "rule_action": r["fork"]["rule_action"],
                    "tensors": {k: tensors[k][i] for k in F.OBS},
                },
            }
            | {k: v for k, v in F.stratum_task(cfg, a).items() if k in ("family", "family_file")}
            | {"focal": st.get("focal")}
        )
    return tasks


def run_check8(cfg: dict, rows: list[dict], tensors: dict[str, np.ndarray], jobs: int = 2) -> dict:
    """Check 8 over every accepted judgment row. Returns the sealed archive; `passed` is the
    only bit the freeze releases."""
    import multiprocessing as mp

    tasks = judgment_tasks(cfg, rows, tensors)
    expected_splits = sorted(
        {s for (s, name), q in F.quotas(cfg, "full").items() if q and name == "judgment"}
    )
    results: list[dict] = []
    if tasks:
        with ProcessPoolExecutor(
            max_workers=max(1, min(jobs, len(tasks))), mp_context=mp.get_context("spawn")
        ) as pool:
            results = list(pool.map(_check_row_safe, tasks, chunksize=4))
    family_file = tasks[0]["family_file"] if tasks else None
    cross = (
        c_path_crosscheck(cfg, results, family_file)
        if tasks
        else {"items": 0, "mismatches": [], "passed": False}
    )
    return summarize(results, cross, expected_splits)


def summarize(results: list[dict], cross: dict, expected_splits: list[str]) -> dict:
    """The archive and the verdict: every row checked without discrepancy, both ages and all
    four advertised/actual load combinations exercised, the negative control caught on every
    age pair, C's path identical, and a judgment row in every split the judgment stratum
    fills. Anything else, including no rows at all, fails."""
    discrepancies = [(r["example_id"], p) for r in results for p in r["problems"]]
    cells = Counter(r["cell"] for r in results)
    # Exercised by accepted rows themselves (every row's age twin also has the other age).
    ages, combos = set(), set()
    for r in results:
        a, adv, act = parse_cell(r["cell"])
        ages.add(a)
        combos.add((adv, act))
    splits = Counter(r["split"] for r in results)
    pairs = {k: sum(k in (r.get("pairs") or {}) for r in results) for k in PAIR_KINDS}
    detected = sum(
        bool(((r.get("pairs") or {}).get("age") or {}).get("negative_control_detected"))
        for r in results
    )
    reasons = []
    if not results:
        reasons.append("vacuous: no accepted judgment row")
    if discrepancies:
        reasons.append("discrepancies")
    if len(ages) < 2:
        reasons.append("both ages not exercised by accepted rows")
    if len(combos) < 4:
        reasons.append("not every advertised/actual load combination exercised")
    if results and detected != len(results):
        reasons.append("the negative control was not caught on every age pair")
    if not cross.get("passed"):
        reasons.append("Experiment C's path (oal-judgment rows) disagrees or did not run")
    missing = [s for s in expected_splits if not splits.get(s)]
    if missing:
        reasons.append(f"no judgment row in splits {missing}")
    archive_rows = [{k: v for k, v in r.items() if k != "source_tensors"} for r in results]
    return {
        "scheme": CHECK8_SCHEME,
        "passed": not reasons,
        "reasons": reasons,
        "rows": len(results),
        "rows_by_split": dict(sorted(splits.items())),
        "pairs": pairs,
        "source_cells": dict(sorted(cells.items())),
        "ages_exercised": sorted(ages),
        "load_combinations_exercised": sorted(f"adv_{a}/act_{b}" for a, b in combos),
        "negative_control": {"age_pairs": pairs["age"], "detected": detected},
        "c_path": cross,
        "discrepancies": discrepancies,
        "compared_exactly": list(COMPARED),
        "rendered_fields": RENDERED,
        "projection": "oal_policy::ablation::project via oal_engine.project_record",
        "rows_detail": archive_rows,
        "scope": "a pass excludes the tested leakage paths; it cannot establish that age is "
        "causally isolated in the simulator",
    }


def to_jsonable(obj: Any) -> Any:
    """Archive form: numpy values become lists and numbers."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


if __name__ == "__main__":
    import sys

    sys.exit(F.library_only_main("f_check8", sys.argv[1:]))
