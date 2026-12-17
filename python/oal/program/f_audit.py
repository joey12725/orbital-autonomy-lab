"""Experiment F audit: the ten leakage checks, regeneration, double assembly and the freeze.

Protocol OAL-CPU-01, section 7 ("Required leakage checks", "Hashing and freezing"), with
rulings A to C of docs/amendments-before-freeze.md. Reads a corpus run directory written by
`oal.program.f_corpus run` and writes:

- `assembly-a/`, `assembly-b/`: two assembly passes over the stored inputs;
- `exports/train/`, `exports/dev/`, `exports/qwen/`: the split-specific inputs of a fitting
  process and the rental bundle (`oal.program.f_export`, ruling A);
- `parents.json`: the train and development parent lists with the assignment scheme;
- `sealed/sealed.json` and its private nonce (`oal.program.f_seal`, ruling C): every value
  behind an outcome-dependent gate, the label statistics, the four-baseline table, the
  detailed leakage, regeneration and check 8 archives (`oal.program.f_check8`, ruling B);
- `freeze.json`: the released record, schema `oal.f.freeze/3`
  (`experiments/program/f_freeze.schema.json`): pass or fail, provenance, fixed quotas,
  integrity status and commitments, nothing else; a copy of it is sealed with the decision;
- under an evaluation freeze, one line of the program's decision record
  `runs/program/f-decisions.jsonl` (`record_decision`, before freeze.json is renamed into
  place): the decision exists for the program freeze from that line on;
- `c_admission.json` (`f_corpus c-admission`): whether the corpus admits Experiment C.

Every file the release list holds back (`f_seal.RELEASE_LIST`) is owner-only before the
decision is published (`hold_back`).

A production freeze needs all ten checks to pass (check 8 included: missing or vacuous
evidence fails), every integrity check, no stop condition, a clean tree, every stratum, full
quotas and the build binding. A build missing a stratum stays at `development` status (F
ruling 6); anything else short of that is `not_frozen` with the failing properties named.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from oal.program import f_corpus as F

FREEZE_SCHEMA = "oal.f.freeze/3"
REGEN_SCHEME = "oal.f.regen/2"
LABEL_RULE = (
    "1 remove candidates with a hard violation in any of four matched forks (empty: reject); "
    "2 retain mean split shares within 1e-9 of the maximum; 3 retain the maximum mean focal "
    "qualifying receipt; 4 retain the minimum mean executor reserve crossing, the survivors are "
    "O; 5 if the stratum rule's own choice r is in O select it; 6 otherwise minimize nominal "
    "input bytes within O (job input for an offer, else 0); 7 lowest menu index"
)
CHECK8_NAME = (
    "assigned age treatment not reconstructible from the freshness-redacted view (paired "
    "native records, no_fresh and no_msgs projections, hidden-load invariance)"
)
# Salts of the hidden-future swap at the actual selected barriers: the identity, two foreign
# salts and one of the teacher's.
SWAP_SALTS = (0, 7, 99, 1)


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


def leakage_checks(
    run_dir: Path, cfg: dict, rows: list[dict], ledger: list[dict], check8: dict | None = None
) -> list:
    """The ten leakage checks. `check8` is the result of `f_check8.run_check8` on these rows;
    without it check 8 fails (missing evidence blocks the freeze, ruling B). Every detail
    returned here is sealed; only the statuses are released."""
    from oal.program import seeds as seedreg
    from oal.qwen.dataset import example_id
    from oal.qwen.render import (
        SYSTEM_INSTRUCTION,
        UNITS_LEGEND,
        RenderError,
        messages_for,
        render_record,
    )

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
    # F's whole-parent assignment (`f_corpus.assign`: the held-out hardware stratum takes the
    # parent first, the split hash only otherwise), never the split hash alone.
    acache: dict = {}
    rehash = [p for p, s in parent_split.items() if s != {F.assign(cfg, p, acache).split}]
    # Every parent, of the ledger and of every row and so of every descendant, joined by seed
    # to the profile's eligible source (production excludes the prefix entry 185 names).
    ineligible = F.outside_source(cfg, info["profile"], parent_split)
    checks.append(
        _check(
            1,
            "zero parent overlap across splits and other experiments' namespaces",
            not crossing and not overlaps and in_source and not rehash and not ineligible,
            {
                "parents_outside_profile_source": ineligible[:10],
                "parents": len(parent_split),
                "parents_in_several_splits": crossing[:10],
                "overlap_with_namespaces": overlaps,
                "all_parents_in_source_namespace": in_source,
                "source_namespace": source,
                "split_not_fs_assignment": rehash[:10],
                "registry_sha256": _sha_file(seedreg.REGISTRY),
            },
        )
    )

    # 2. Snapshots and continuation descendants never shared across partitions, checked on
    #    every individual continuation identity (not a grouped digest), and repeated
    #    observations told apart from repeated physical states.
    snap = defaultdict(set)
    desc = defaultdict(set)
    obs = defaultdict(set)
    for e in ledger:
        if e["kind"] != "decision":
            continue
        where = (e["parent"], e["split"])
        snap[e["audit"]["snapshot_sha256"]].add(where)
        obs[e["record_sha256"]].add(where)
        for per_c in e["audit"]["continuation_digests"]:
            for d in per_c:
                desc[d].add(where)
    # Two decisions at one barrier of one parent legitimately share the snapshot.
    shared = [
        h for h, v in snap.items() if len({x[1] for x in v}) > 1 or len({x[0] for x in v}) > 1
    ]
    shared_d = [h for h, v in desc.items() if len({x[1] for x in v}) > 1]
    shared_d_parents = [h for h, v in desc.items() if len({x[0] for x in v}) > 1]
    rep_obs = {h: v for h, v in obs.items() if len(v) > 1}
    checks.append(
        _check(
            2,
            "zero shared snapshots or continuation descendants across partitions",
            not shared and not shared_d,
            {
                "snapshots": len(snap),
                "snapshots_shared": len(shared),
                "continuation_identities": len(desc),
                "continuation_identities_across_partitions": len(shared_d),
                "continuation_identities_across_parents": len(shared_d_parents),
                "repeated_observations": len(rep_obs),
                "repeated_observations_across_partitions": sum(
                    len({x[1] for x in v}) > 1 for v in rep_obs.values()
                ),
                "repeated_physical_states": sum(
                    len(v) > 1 and len({x[0] for x in v}) > 1 for v in snap.values()
                ),
                "method": "every (candidate, salt) continuation digest of every logged decision "
                "mapped to its partitions; a repeated observation is one canonical record seen "
                "at several decisions, a repeated physical state one engine snapshot",
            },
        )
    )

    # 3. No routing keys, asset IDs, seeds, counters, salts, hidden causes, futures or outcomes
    #    in rendered inputs: structural on the renderer's input, then exact on every
    #    identifier the row actually used, then a metadata perturbation through the trainer's
    #    own encoding path.
    problems = []
    used_counts = Counter()
    for r in rows:
        eid = example_id(r)
        local = r["local"]
        problems.extend((eid, p) for p in record_structure_problems(local))
        try:
            msgs = messages_for(local)
            rendered = render_record(local)
        except RenderError as e:
            problems.append((eid, f"the strict renderer refuses the record: {e}"))
            continue
        user = msgs[1]["content"]
        if len(msgs) != 2 or msgs[0]["content"] != SYSTEM_INSTRUCTION:
            problems.append((eid, "the prompt is not the fixed system turn and one user turn"))
        if not user.startswith(UNITS_LEGEND + "\n" + rendered.text + "\n"):
            problems.append((eid, "prompt holds more than the legend, record and ids"))
        ids = row_identifiers(r)
        used_counts.update(k for k, v in ids.items() if v)
        text = msgs[0]["content"] + user
        strings = list(_string_leaves(local))
        for kind, values in ids.items():
            for v in values:
                sv = str(v)
                if any(sv in x for x in strings):
                    problems.append((eid, f"{kind} {sv} inside a string field of the record"))
                if len(sv) >= TEXT_SEARCH_MIN and sv in text:
                    problems.append((eid, f"{kind} {sv} in the prompt text"))
        bad = perturbation_problems(r)
        if bad:
            problems.append((eid, bad))
        au = r["fork"]["audit"]
        if not (au["prefork_record_identical"] and au["prefork_all_slots_identical"]):
            problems.append((eid, "record not captured before the fork"))
    checks.append(
        _check(
            3,
            "no routing keys, asset ids, seeds, counters, salts, hidden faults, futures or "
            "outcomes in rendered inputs",
            not problems,
            {
                "rows": len(rows),
                "problems": problems[:10],
                "identifier_kinds_checked": dict(used_counts),
                "method": "(a) allowlist: every leaf path of the renderer's input is a field of "
                "record schema 1 (oal.qwen.render.FIELDS) and no key is forbidden; the only "
                "identity-typed leaves are node-local aliases (render units peer and job), "
                "checked against the record's own peer list and alias range; (b) exact "
                "containment: every seed, asset id, routing key (slot, node, sequence), "
                "barrier counter, selection priority, salt, digest and scenario name the row "
                "used is absent from every string leaf, and every one of at least "
                f"{TEXT_SEARCH_MIN} characters is absent from the prompt text (shorter "
                "numbers are covered by (a), never by a text search); (c) the trainer's own "
                "encoding (oal.qwen.train_lora.encode_row) gives identical prompt token ids "
                "when every non-input field of the row (parent and short seed, episode, "
                "decision, family, regime, stratum, teacher, weight, target, fork) is perturbed "
                "with the observation fixed; (d) the regeneration sample replays the actual "
                "selected barriers with the scenario name (family, regime and seed) perturbed",
            },
        )
    )

    # 4. Targets inside the menu, ids equal indices, fork candidates = valid menu, and every
    #    row's eligibility, r, O, label, costs and weight recomputed.
    bad4 = []
    for r in rows:
        ids = [c["id"] for c in r["local"]["candidates"]]
        if ids != list(range(len(ids))) or r["target"] not in ids:
            bad4.append((example_id(r), "target or menu ids"))
        if [c["id"] for c in r["fork"]["candidates"]] != ids:
            bad4.append((example_id(r), "fork candidates are not the menu"))
        bad4.extend((example_id(r), p) for p in row_validation_problems(r, cfg))
    checks.append(
        _check(
            4,
            "every target in the valid menu; menu ids equal indices; eligibility, r, O, label, "
            "costs and weight valid on every row",
            not bad4,
            {"rows": len(rows), "problems": bad4[:10]},
        )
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
    checks.append(
        _check(
            6,
            "visible-observation hash intersection audit; no duplicate copied from one state",
            dup["same_state_duplicates"] == 0,
            dup,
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
                "reseed exposes a byte-identical record (including due, hence the assigned "
                "delay) and tensor row; the regeneration sample repeats this at the actual "
                f"selected barriers under salts {list(SWAP_SALTS)} for every row of the barrier "
                "(complete prompts, tensors, routing order)",
            },
        )
    )

    # 8. Freshness-redacted estimates cannot reveal the age treatment (ruling B): paired
    #    native records of every accepted judgment row (f_check8). Missing or vacuous evidence
    #    fails.
    if check8 is None:
        checks.append(
            _check(
                8,
                CHECK8_NAME,
                False,
                {"reasons": ["missing: check 8 did not run (f_check8.run_check8)"]},
            )
        )
    else:
        checks.append(_check(8, CHECK8_NAME, bool(check8.get("passed")), check8))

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
        if au["split"] != "train" and r["weight"] != 1.0:
            bad9.append((example_id(r), "a non-training row carries a loss weight"))
    invariant = heldout_label_invariance(rows, cfg)
    if not invariant["unchanged"]:
        bad9.append(("*", "changing held-out labels changed a training-side artefact"))
    checks.append(
        _check(
            9,
            "no test or held-out rows in normalization statistics, prompt examples or balancing",
            not bad9,
            {
                "problems": bad9[:10],
                "heldout_label_invariance": invariant,
                "method": "prompts carry no examples (system + one user turn of the row's own "
                "record, check 3); split, stratum, family and regime are keyed on the parent and "
                "selection on (parent, node, seq) only, recomputed here for every row; quotas "
                "are per split and stratum and never read a label; balancing weights are the "
                "Qwen loss weights, nonunit only on decisive training rows; every held-out "
                "label (target, O, r, outcomes) is perturbed and the training weights, the "
                "training-majority baseline and the (empty) fitted preprocessing recomputed",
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


# Identifiers shorter than this are never text-searched (they collide with ordinary numbers
# in the prompt); the structural checks cover them.
TEXT_SEARCH_MIN = 5
# Record fields whose values are identities: node-local aliases (render units peer and job).
PEER_ALIAS_PATHS = ("attempts[].peer", "history[].peer", "candidates[].action.peer")
JOB_ALIAS_PATHS = ("job.alias", "history[].job")
ALIAS_LIMIT = 1 << 16


def _leaf_paths(obj: Any, prefix: str = ""):
    """(path, value) of every leaf, with list indices collapsed to `[]` and a candidate's
    action variant collapsed (`candidates[].action.peer` for any variant's peer)."""
    if prefix == "candidates[].action" and isinstance(obj, dict) and len(obj) == 1:
        body = next(iter(obj.values()))
        if isinstance(body, dict):
            for k, v in body.items():
                yield from _leaf_paths(v, f"{prefix}.{k}")
        else:
            yield prefix, body
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaf_paths(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaf_paths(v, f"{prefix}[]")
    else:
        yield prefix, obj


def _allowed_paths() -> set[str]:
    from oal.qwen.render import FIELDS

    out = set()
    for ctx, keys in FIELDS.items():
        for k in keys:
            out.add(f"{ctx}.{k}" if ctx else k)
    return out


def record_structure_problems(local: dict) -> list[str]:
    """Structural check of the renderer's input: allowlisted fields only, no forbidden key,
    identity-typed leaves are node-local aliases."""
    from oal.qwen.render import is_forbidden_key

    allowed = _allowed_paths()
    probs = []
    bad_keys = sorted({k for k in _keys(local) if is_forbidden_key(k)})
    if bad_keys:
        probs.append(f"forbidden keys {bad_keys[:3]}")
    peers = [p["alias"] for p in local.get("peers", [])]
    if len(set(peers)) != len(peers) or any(not (0 <= a < 4) for a in peers):
        probs.append("peer aliases are not distinct node-local aliases p0-p3")
    for path, v in _leaf_paths(local):
        if path not in allowed and not path.startswith("candidates[].action"):
            probs.append(f"field {path} is not in record schema 1")
        if path in PEER_ALIAS_PATHS and v is not None and v not in peers:
            probs.append(f"{path} = {v} names no peer of the record")
        if path in JOB_ALIAS_PATHS and v is not None and not (0 <= v < ALIAS_LIMIT):
            probs.append(f"{path} = {v} is not a node-local job alias")
    return probs


def row_identifiers(r: dict) -> dict[str, list]:
    """Every identifier the row's generation used, by kind."""
    from oal.ranker.demonstrations import FORK_V1_SALTS

    au = r["fork"]["audit"]
    return {
        "parent_seed": [r["parent"]],
        "asset_id": sorted(set(au.get("assets", {}).values())),
        "routing_key": [0, au["node"], au["seq"]],
        "counter": [au["barrier"], au["parent_index"]],
        "selection_priority": [au["selection_priority"]],
        "salt": sorted({*FORK_V1_SALTS, *SWAP_SALTS}),
        "digest": [
            au["physics_digest"],
            au["behaviour_digest"],
            au["snapshot_sha256"],
            au["continuation_digests_sha256"],
            *[d for c in au.get("continuation_digests", []) for d in c],
        ],
        "scenario_name": [
            r["family"],
            r["regime"],
            r["stratum"],
            f"{r['family']}/{r['regime']}",
            f"{r['family']}/{r['regime']}/{r['parent']}",
        ],
    }


def _string_leaves(obj: Any):
    for _p, v in _leaf_paths(obj):
        if isinstance(v, str):
            yield v


class _RecordingTokenizer:
    """A stand-in tokenizer for the trainer's encoding path: the chat template is the JSON of
    the messages and every byte is a token, so equal ids mean an equal prompt."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
        return json.dumps(messages, sort_keys=True) + ("<gen>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [0] if text == "<eot>" else list(text.encode("utf-8"))}

    def convert_tokens_to_ids(self, _tok):
        return 0


def perturbation_problems(r: dict) -> str | None:
    """Encode the row and a copy with every non-input field perturbed (the observation fixed)
    through oal.qwen.train_lora.encode_row; the prompt ids must be identical."""
    from oal.qwen.train_lora import encode_row

    cfg = {"chat": {"template_kwargs": {}, "end_of_turn": "<eot>"}}
    tok = _RecordingTokenizer()
    other = json.loads(json.dumps(r))
    short = str(int(r["parent"]) % 9973 + 1) if r["parent"].isdigit() else "1"
    other.update(
        {
            "parent": short,
            "episode": "c99_perturbed",
            "decision": "n0s0",
            "family": "perturbed_family",
            "regime": "c99_perturbed",
            "stratum": "perturbed",
            "teacher": "perturbed",
            "weight": 7.0,
            "target": next(c["id"] for c in r["local"]["candidates"] if c["id"] != r["target"]),
            "fork": {"perturbed": True},
        }
    )
    a = encode_row(tok, r | {"_example_id": "a"}, cfg)
    b = encode_row(tok, other | {"_example_id": "b"}, cfg)
    if a.input_ids[: a.prompt_len] != b.input_ids[: b.prompt_len]:
        return "perturbing non-input metadata changed the trainer's prompt"
    return None


def row_validation_problems(r: dict, cfg: dict) -> list[str]:
    """Eligibility, r, O, label, costs and weight of one row, recomputed."""
    from oal.ranker.demonstrations import transferred_input_bytes, validate_fork

    au = r["fork"]["audit"]
    probs = []
    menu = [c["id"] for c in r["local"]["candidates"]]
    if au.get("role") not in cfg["decision_roles"]:
        probs.append(f"role {au.get('role')} is not an island decision role")
    elif au.get("assets", {}).get(au["role"]) != au["node"]:
        probs.append("the decision's node is not its role's asset")
    if au.get("n_valid") != len(menu) or len(menu) < int(cfg["min_feasible_actions"]):
        probs.append("fewer feasible actions than required, or the menu is not the valid set")
    st = F.stratum(cfg, r["stratum"])
    if st.get("focal") and au.get("role") != st["focal"]["role"]:
        probs.append("not the stratum's focal role")
    if (
        r["fork"].get("focal_rule_spec") != st["_rule"]
        or r["fork"].get("rule") != cfg["_rules"]["rstar"]
    ):
        probs.append("rule specifications differ from the frozen files")
    probs.extend(validate_fork(r["fork"], menu, r["target"]))
    for c in r["fork"]["candidates"]:
        if c["input_bytes"] != transferred_input_bytes(r["local"], c["id"]):
            probs.append(f"candidate {c['id']}: nominal bytes differ from the record")
    decisive = len(r["fork"]["label"]["optimal"]) < len(menu)
    want = (
        float(cfg["weights"]["qwen_decisive_train"]) if decisive and au["split"] == "train" else 1.0
    )
    if r["fork"].get("decisive") != decisive or r["weight"] != want:
        probs.append(f"weight {r['weight']} or decisive flag is not the ruling's ({want})")
    return probs


def heldout_label_invariance(rows: list[dict], cfg: dict) -> dict:
    """Perturb every non-training row's label (target, O, r and outcomes) and recompute the
    training-side artefacts: they must not change."""
    import tempfile

    from oal.program import f_score

    def artefacts(rs: list[dict]) -> dict:
        with tempfile.TemporaryDirectory() as d:
            _write_rows(Path(d), rs)
            loaded = f_score.load_rows(Path(d))
        train = [r for r in rs if r["fork"]["audit"]["split"] == "train"]
        return {
            "train_weights": [r["weight"] for r in train],
            "training_majority": f_score.training_majority(loaded) if train else None,
            "fitted_preprocessing": [],
            "prompt_examples": [],
        }

    base = artefacts(rows)
    other = json.loads(json.dumps(rows))
    for r in other:
        if r["fork"]["audit"]["split"] == "train":
            continue
        ids = [c["id"] for c in r["local"]["candidates"]]
        r["target"] = ids[-1] if r["target"] != ids[-1] else ids[0]
        r["fork"]["rule_action"] = r["target"]
        r["fork"]["label"] = r["fork"]["label"] | {"target": r["target"], "optimal": ids}
        for c in r["fork"]["candidates"]:
            c["share"] = [1.0 - x for x in c["share"]]
    pert = artefacts(other)
    return {
        "unchanged": base == pert,
        "perturbed_rows": sum(r["fork"]["audit"]["split"] != "train" for r in rows),
    }


def _write_rows(d: Path, rows: list[dict]) -> None:
    with open(d / "rows.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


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
    from oal.qwen.render import RenderError, render_record

    exact: dict[str, list] = defaultdict(list)
    norm: dict[str, list] = defaultdict(list)
    for r in rows:
        sp = r["fork"]["audit"]["split"]
        exact[canonical_sha256(r["local"])].append((r["parent"], sp))
        try:
            text = render_record(r["local"]).text
        except RenderError:
            text = "unrenderable:" + canonical_sha256(r["local"])
        norm[hashlib.sha256(text.encode()).hexdigest()].append((r["parent"], sp))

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


def regen_sample(
    considered: list[str], processed: set[str], with_rows: set[str], fraction: float
) -> list[str]:
    """The regeneration sample (`REGEN_RULE`): every parent the generation considered, in the
    order of its keyed hash, and the shortest prefix of that order that holds
    `max(1, round(fraction x considered))` parents, `max(1, round(fraction x processed))` of
    the parents the generator processed and one parent with an accepted row. The order depends
    on the parent alone, so a parent the generator rejected or gave no row is drawn exactly as
    often as one with rows."""
    order = sorted(considered, key=lambda p: (F.keyed_u64(REGEN_SCHEME, p), int(p)))
    k = max(1, round(fraction * len(order)))
    need = max(1, round(fraction * len(processed))) if processed else 0
    need_rows = 1 if with_rows else 0
    out: list[str] = []
    n_proc = n_rows = 0
    for p in order:
        if len(out) >= k and n_proc >= need and n_rows >= need_rows:
            break
        out.append(p)
        n_proc += p in processed
        n_rows += p in with_rows
    return out


# The sample rule as the sealed record states it.
REGEN_RULE = (
    "the parents the generation considered (its ledger's parent entries: the first "
    "parents_considered of the profile's source parents, in index order, whatever the generator "
    "decided for them) ordered by keyed_u64('oal.f.regen/2', parent); the sample is the shortest "
    "prefix of that order holding at least max(1, round(fraction x considered)) parents, "
    "max(1, round(fraction x processed)) parents the generator processed and one parent with "
    "an accepted row"
)
# What the regeneration compares, field by field, between a stored row (and the ledger's
# decision entry) and its reference: every field of the row, of its fork block and of its audit
# block (`regen_mismatches`), and every field of the ledger's entries (`ledger_mismatches`).
# The parent entry's retry log (`failures`) is the only field not compared: a retried engine
# failure leaves no trace in the rows.
LEDGER_PARENT_UNCOMPARED = ("failures",)


def _text_env(manifest: str, rule: str, n: int = 1):
    """An engine parsed from the manifest text (never an in-process generated episode), every
    role deciding by `rule` unless the caller submits otherwise."""
    from oal.env import make_env

    return make_env(
        manifest, n, controlled="all", workers=1, backend="native",
        overrides={"policy.default": rule},
    )  # fmt: skip


def _step_to_end(env, rule: str, batch) -> None:
    """Step every remaining decision with `rule`'s choices, one barrier at a time in Python."""
    while len(batch):
        batch = env.step(np.asarray(env.rule_choices(rule), np.int16))


def reference_parent(task: dict) -> dict:
    """One parent recomputed on the reference path, which shares none of the generator's fast
    paths:

    - the manifest is the binaries' text (`f_corpus.generate_manifest`: `oal episode`, or
      `oal-judgment manifest` for the judgment family), parsed by the engine from text, never
      the in-process `SplitFamilies` or `JudgmentFamily` episode; the focal decision is read
      from that text (`resolve_focal`);
    - the behaviour pass and the replay step one barrier at a time in Python with
      `rule_choices` (no `run_to_end_with_rule`);
    - every (candidate, salt) continuation has an engine of its own with one slot, restored with
      `restore` and re-keyed with `reseed_future` (no `restore_many`), and is stepped to its end
      in Python with `rule_choices`;
    - its outcomes are read in Python from `outcomes()` (no `fork_outcomes`).

    Selection (the keyed priority), the label rule (`fork_v1_label`) and the input bytes are the
    registered definitions, not fast paths. Every selected decision is recomputed, whatever the
    generator decided for it, with the row it would store and its own verdict on that row
    (`reference_status`: accepted, or the reason it is rejected), so a defect that only rejects
    rows is compared too. Returns {"parent": the parent's ledger fields, "decisions": [{row,
    status, detail, length}] in selection order, "rows": the rows alone, "seconds": wall
    time}."""
    from oal.env import outcome_rows
    from oal.ranker.demonstrations import (
        FORK_V1,
        FORK_V1_REVISION,
        SHARE_TIE_TOLERANCE,
        TIE_BREAK,
        candidate_means,
        fork_v1_label,
        tensor_row_sha256,
        transferred_input_bytes,
    )

    t0 = time.perf_counter()
    seed, parent, rule, focal_rule = task["seed"], task["parent"], task["rule"], task["focal_rule"]
    manifest = F.generate_manifest(
        Path(task["oal_bin"]), task["family_file"], task["family"], task["regime"], seed
    )
    assets = F.role_assets(manifest)
    asset_role = {a: r for r, a in assets.items()}
    env = _text_env(manifest, rule)
    physics = str(env.physics_digest)
    eligible, n_rows, n_barriers, beh = F.behaviour_pass(
        env, seed, rule, focal_rule, asset_role, tuple(task["decision_roles"]),
        task["min_feasible_actions"], F.resolve_focal(task.get("focal"), manifest),
    )  # fmt: skip
    info = {(n, s): (r, role, nv) for _, n, s, r, role, nv in eligible}
    prio = {(n, s): F.keyed_u64(F.SELECT_SCHEME, parent, n, s) for _, n, s, *_ in eligible}
    chosen = sorted(eligible, key=lambda e: (prio[(e[1], e[2])], e[1], e[2]))
    chosen = chosen[: task["max_decisions_per_parent"]]
    want: dict[int, list] = defaultdict(list)
    for barrier, n, s, *_ in chosen:
        want[barrier].append((n, s))
    # The replay, stepped to the very end in Python.
    captured: dict[tuple[int, int], dict] = {}
    b = env.reset(np.array([seed], np.uint64))
    barrier = 0
    while len(b):
        if barrier in want:
            blob = env.snapshot(0)
            for n, s in want[barrier]:
                (i,) = np.flatnonzero((b.keys[:, 1] == n) & (b.keys[:, 2] == s))
                captured[(n, s)] = {
                    "barrier": barrier,
                    "blob": blob,
                    "record_json": env.records_json([int(i)])[0],
                    "tensors": {k: np.array(getattr(b, k)[i]) for k in F.OBS},
                    "tensor_sha256": tensor_row_sha256(b, int(i)),
                    "time_us": int(b.time_us[i]),
                    "valid": [int(x) for x in np.flatnonzero(b.valid[i])],
                }
        ch = np.asarray(env.rule_choices(rule), np.int16).copy()
        if focal_rule != rule:
            for i in range(len(b)):
                key = (int(b.keys[i, 1]), int(b.keys[i, 2]))
                if key in info:
                    ch[i] = info[key][0]
        b = env.step(ch)
        barrier += 1
    (replay,) = outcome_rows(env.outcomes())
    if replay["digest"] != beh["digest"]:
        raise RuntimeError("the reference replay diverged from its behaviour pass")

    layout = F._cached_native_layout()
    decisions = []
    for _, n, s, *_ in chosen:
        cap = captured[(n, s)]
        r_action, role, n_valid = info[(n, s)]
        record = json.loads(cap["record_json"])
        cands, applied, digests = [], [], []
        for c in cap["valid"]:
            per = {"share": [], "receipt": [], "trouble": [], "violation": [], "digest": []}
            got = []
            for salt in task["salts"]:
                fenv = _text_env(manifest, rule)
                fenv.restore(0, cap["blob"])
                fenv.reseed_future(0, int(salt))
                fb = fenv.observe()
                (i,) = np.flatnonzero((fb.keys[:, 1] == n) & (fb.keys[:, 2] == s))
                if fenv.records_json([int(i)])[0] != cap["record_json"]:
                    raise RuntimeError(f"{parent} n{n}s{s}: the restored record differs")
                if tensor_row_sha256(fb, int(i)) != cap["tensor_sha256"]:
                    raise RuntimeError(f"{parent} n{n}s{s}: the restored tensors differ")
                ch = np.asarray(fenv.rule_choices(rule), np.int16).copy()
                ch[i] = c
                fb = fenv.step(ch)
                got.append(int(np.asarray(fenv.last_applied, np.int16)[i]))
                _step_to_end(fenv, rule, fb)
                (o,) = outcome_rows(fenv.outcomes())
                receipt, trouble = o["decision_outcomes"][(n, s)]
                per["share"].append(float(o["split_share"]))
                per["receipt"].append(int(bool(receipt)))
                per["trouble"].append(int(bool(trouble)))
                per["violation"].append(int(o["hard_violations"] > 0))
                per["digest"].append(str(o["digest"]))
            applied.append([c, got])
            digests.append(per.pop("digest"))
            e = {"id": c, "input_bytes": transferred_input_bytes(record, c)}
            e |= {k: per[k] for k in ("share", "receipt", "trouble", "violation")}
            cands.append(e | {"mean": candidate_means(e)})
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
            "snapshot_sha256": F._sha(cap["blob"]),
            "record_sha256": F._sha(F._canon(record)),
            "tensor_sha256": cap["tensor_sha256"],
            "physics_digest": physics,
            "behaviour_digest": beh["digest"],
            # Every continuation restored the same record and tensors (checked above).
            "prefork_record_identical": True,
            "prefork_tensor_identical": True,
            "prefork_all_slots_identical": True,
            "join_errors": F.join_check(record, cap["tensors"], layout, cap["time_us"]),
            "requested_applied": applied,
            "candidate_applied": all(all(g == c for g in got) for c, got in applied),
            "continuation_digests": digests,
            "continuation_digests_sha256": F._sha(F._canon(digests)),
            "salt_changed_episode": any(len(set(d)) > 1 for d in digests),
            "salt_changed_outcome": any(len(set(_outcome_tuples(c))) > 1 for c in cands),
        }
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
        status, detail, length = reference_status(row, task["max_length"])
        decisions.append({"row": row, "status": status, "detail": detail, "length": length})
    parent_fields = {
        "status": "processed",
        "physics_digest": physics,
        "manifest_sha256": F._sha(F.portable_manifest(manifest)),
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
    }
    return {
        "parent": parent_fields,
        "decisions": decisions,
        "rows": [d["row"] for d in decisions],
        "seconds": time.perf_counter() - t0,
    }


def _outcome_tuples(c: dict) -> list[tuple]:
    """One candidate's (share, receipt, trouble, violation) under each salt."""
    return list(zip(c["share"], c["receipt"], c["trouble"], c["violation"], strict=True))


def reference_status(row: dict, max_length: int) -> tuple[str, str, int | None]:
    """The reference's own verdict on one recomputed row, in the generator's order of reasons:
    (status, detail, byte length). `ok` is an acceptable row; the quota and the parent's
    repeated states are applied afterwards, in ledger order (`expected_ledger`)."""
    from oal.qwen.dataset import byte_length, validate_row

    fork, audit = row["fork"], row["fork"]["audit"]
    menu = [c["id"] for c in row["local"]["candidates"]]
    if fork["label"] is None:
        return "all_candidates_violate", "", None
    if fork["rule_action"] not in menu:
        return "rule_choice_invalid", f"r = {fork['rule_action']} is not in the menu {menu}", None
    if not audit["candidate_applied"]:
        return "not_applied", f"requested/applied {audit['requested_applied']}", None
    if not (
        audit["prefork_record_identical"]
        and audit["prefork_tensor_identical"]
        and audit["prefork_all_slots_identical"]
    ):
        return "prefork_mismatch", "", None
    if audit["join_errors"]:
        return "join_error", "; ".join(audit["join_errors"]), None
    errors = validate_row(row)
    if errors:
        return "invalid_row", "; ".join(errors), None
    length = byte_length(row)
    if length > max_length:
        return "oversize", f"{length} > {max_length} utf8 bytes", length
    return "ok", "", length


def expected_ledger(
    base: dict, ref: dict, left: dict[tuple[str, str], int]
) -> tuple[list[dict], dict[tuple[str, str], int]]:
    """The ledger entries the generation must have written for one parent the reference path
    recomputed, given the open quotas when the generation reached it (`ledger_replay`): its
    parent entry and one decision entry per selected decision, the quota and the parent's
    repeated states applied in selection order. Returns the entries and the quotas after
    it."""
    left = dict(left)
    entries = [base | ref["parent"]]
    key = (base["split"], base["stratum"])
    states: set[str] = set()
    for d in ref["decisions"]:
        row = d["row"]
        fork = row["fork"]
        status = d["status"]
        rec_sha = fork["audit"]["record_sha256"]
        if status == "ok" and rec_sha in states:
            status = "duplicate_state"
        if status == "ok" and left[key] <= 0:
            status = "quota_full"
        entries.append(
            {
                "kind": "decision",
                "index": base["index"],
                "parent": base["parent"],
                "example_id": f"{row['parent']}:{row['episode']}:{row['decision']}:"
                f"{row['teacher']}",
                "split": base["split"],
                "stratum": base["stratum"],
                "status": status,
                "detail": d["detail"],
                "length": d["length"],
                "target": row["target"],
                "rule_action": fork["rule_action"],
                "label": fork["label"],
                "audit": fork["audit"],
                "candidates": fork["candidates"],
                "record_sha256": rec_sha,
            }
        )
        if status == "ok":
            states.add(rec_sha)
            left[key] -= 1
    return entries, left


def _diff_fields(a: dict, b: dict, prefix: str = "") -> list[str]:
    """Every field (one level, `prefix`-named) where two dicts differ, a field present in one
    only included."""
    from oal.qwen.canonical import canonical_bytes

    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b or canonical_bytes(a[k]) != canonical_bytes(b[k]):
            out.append(f"{prefix}{k}")
    return out


def regen_mismatches(stored: list[dict], regenerated: list[dict]) -> list[tuple[str, str]]:
    """(example key, field) for every field of the row, its fork block and its audit block
    where a regenerated row differs from the stored row, and every stored row with no
    regenerated counterpart."""

    def key(r: dict) -> str:
        return f"{r['parent']}:{r['episode']}:{r['decision']}"

    regen = {key(r): r for r in regenerated}
    out = []
    for r in stored:
        k = key(r)
        g = regen.get(k)
        if g is None:
            out.append((k, "not regenerated"))
            continue
        top = {f: v for f, v in r.items() if f != "fork"}
        out += [(k, f) for f in _diff_fields(top, {f: v for f, v in g.items() if f != "fork"})]
        fr, fg = r.get("fork") or {}, g.get("fork") or {}
        out += [
            (k, f)
            for f in _diff_fields(
                {f: v for f, v in fr.items() if f != "audit"},
                {f: v for f, v in fg.items() if f != "audit"},
                "fork.",
            )
        ]
        out += [(k, f) for f in _diff_fields(fr.get("audit") or {}, fg.get("audit") or {},
                                             "fork.audit.")]  # fmt: skip
    return out


def ledger_mismatches(actual: list[dict], expected: list[dict]) -> list[tuple[str, str]]:
    """(key, what) for every difference between one parent's ledger entries and the entries
    the reference path expects (`expected_ledger`, or a parent entry alone for a parent the
    generator never processed): its parent entry field by field (the retry log aside), and its
    decision entries in order, field by field, with every missing or extra decision named."""
    out: list[tuple[str, str]] = []
    if not actual or not expected:
        return [("ledger", "no parent entry" if not actual else "no reference entry")]
    pa, pe = actual[0], expected[0]
    who = f"parent {pe.get('parent')}"
    drop = set(LEDGER_PARENT_UNCOMPARED)
    out += [
        (who, f)
        for f in _diff_fields(
            {k: v for k, v in pa.items() if k not in drop},
            {k: v for k, v in pe.items() if k not in drop},
        )
    ]
    da, de = actual[1:], expected[1:]
    for i in range(max(len(da), len(de))):
        if i >= len(da):
            out.append((de[i]["example_id"], "decision missing from the ledger"))
        elif i >= len(de):
            out.append((da[i].get("example_id", f"{who} decision {i}"), "decision not selected"))
        else:
            k = de[i]["example_id"]
            out += [(k, f) for f in _diff_fields(da[i], de[i])]
    return out


def _regen_task(task: dict) -> dict:
    """One sampled parent in a fresh worker: its decisions on the reference path
    (`reference_parent`) and the probes at its selected barriers. A parent the reference path
    cannot reproduce (a restored record that differs, a replay that diverges) is reported with
    its reason, never a crash of the audit; a parent the binaries refuse is reported as
    rejected, as the generator records it."""
    failed = {"swap_identical": False, "salt0_identity": False}
    failed |= {"barriers": 0, "rows": 0, "selected": 0, "scenario_name_invariant": False}
    try:
        ref = reference_parent(task)
    except F.GeneratorRejected as e:
        empty = {"barriers": 0, "rows": 0, "selected": 0, "swap_identical": True}
        probe = empty | {"salt0_identity": True, "scenario_name_invariant": True}
        return {
            "status": "generator_rejected",
            "reason": str(e),
            "rows": [],
            "probe": probe,
            "seconds": 0.0,
        }
    except (RuntimeError, ValueError, KeyError) as e:
        return {
            "status": "reference_error",
            "rows": [],
            "probe": failed,
            "seconds": 0.0,
            "error": f"{type(e).__name__}: {e}",
        }
    keys = [(r["fork"]["audit"]["node"], r["fork"]["audit"]["seq"]) for r in ref["rows"]]
    barriers = sorted({r["fork"]["audit"]["barrier"] for r in ref["rows"]})
    probe = selected_barrier_probe(task, barriers, keys)
    return ref | {"status": "processed", "probe": probe}


def _replay_to(task: dict, manifest: str, barriers: list[int]):
    """Replay the behaviour episode (R*, with the focal rule at the stratum's focal decision)
    and return the snapshot at each requested barrier."""
    from oal.program.f_corpus import behaviour_pass

    f = F.factory_for(manifest, task["rule"], 1)
    env = f(1)
    assets = F.role_assets(manifest)
    asset_role = {a: r for r, a in assets.items()}
    eligible, *_ = behaviour_pass(
        env,
        task["seed"],
        task["rule"],
        task["focal_rule"],
        asset_role,
        tuple(task["decision_roles"]),
        task["min_feasible_actions"],
        F.resolve_focal(task.get("focal"), manifest),
    )
    override = {(n, s): r for _, n, s, r, *_ in eligible}
    want = set(barriers)
    blobs = {}
    b = env.reset(np.array([task["seed"]], np.uint64))
    barrier = 0
    while len(b) and len(blobs) < len(want):
        if barrier in want:
            blobs[barrier] = env.snapshot(0)
        ch = np.asarray(env.rule_choices(task["rule"]), np.int16).copy()
        if task["focal_rule"] != task["rule"]:
            for i in range(len(b)):
                k = (int(b.keys[i, 1]), int(b.keys[i, 2]))
                if k in override:
                    ch[i] = override[k]
        b = env.step(ch)
        barrier += 1
    return f, blobs


def _views(fenv, n_slots: int) -> list[list]:
    from oal.qwen.render import messages_for
    from oal.ranker.demonstrations import tensor_row_sha256

    ob = fenv.observe()
    recs = fenv.records_json()
    per = defaultdict(list)
    for i in range(len(ob)):
        j = int(ob.keys[i, 0])
        rec = json.loads(recs[i])
        per[j].append(
            (
                int(ob.keys[i, 1]),
                int(ob.keys[i, 2]),
                json.dumps(messages_for(rec)),
                rec["due"] - rec["now"],
                tensor_row_sha256(ob, i),
            )
        )
    return [per[j] for j in range(n_slots)]


def selected_barrier_probe(task: dict, barriers: list[int], keys: list) -> dict:
    """At the actual selected barriers of a parent: (1) restore under SWAP_SALTS, every row of
    the barrier must expose identical prompts, delays, tensors and order; (2) salt 0 must
    reproduce the unsalted continuation under identical actions; (3) the scenario name
    (family, regime and seed) perturbed with the physics fixed must leave the selected rows'
    prompts and tensors unchanged."""
    manifest = F.generate_manifest(
        Path(task["oal_bin"]), task["family_file"], task["family"], task["regime"], task["seed"]
    )
    f, blobs = _replay_to(task, manifest, barriers)
    swap_ok, rows_checked, salt0_ok = True, 0, True
    for barrier in barriers:
        blob = blobs[barrier]
        fenv = f(len(SWAP_SALTS))
        for j, s in enumerate(SWAP_SALTS):
            fenv.restore(j, blob)
            fenv.reseed_future(j, s)
        views = _views(fenv, len(SWAP_SALTS))
        swap_ok &= all(v == views[0] for v in views) and bool(views[0])
        rows_checked += len(views[0])
        # Salt 0 is the identity: restore with and without reseed_future(0), same actions.
        z = f(2)
        z.restore(0, blob)
        z.restore(1, blob)
        z.reseed_future(1, 0)
        b = z.observe()
        while len(b):
            b = z.step(z.rule_choices(task["rule"]))
        from oal.env import outcome_rows

        d = {int(o["episode"]): o["digest"] for o in outcome_rows(z.outcomes())}
        salt0_ok &= d[0] == d[1]
    # Scenario-name perturbation: the manifest's name carries family, regime and the parent seed.
    name = f"{task['family']}/{task['regime']}/{task['seed']}"
    other = f"perturbed_family/c99_perturbed/{int(task['seed']) % 9973 + 1}"
    renamed = manifest.replace(f'name = "{name}"', f'name = "{other}"')
    name_ok = renamed != manifest
    if name_ok:
        a_f, a_blobs = _replay_to(task, manifest, barriers)
        b_task = dict(task)
        b_f, b_blobs = _replay_to(b_task, renamed, barriers)
        for barrier in barriers:
            va, vb = a_f(1), b_f(1)
            va.restore(0, a_blobs[barrier])
            vb.restore(0, b_blobs[barrier])
            name_ok &= _views(va, 1) == _views(vb, 1)
    return {
        "barriers": len(barriers),
        "rows": rows_checked,
        "selected": len(keys),
        "swap_identical": bool(swap_ok),
        "salt0_identity": bool(salt0_ok),
        "scenario_name_invariant": bool(name_ok),
    }


def ledger_replay(
    run_dir: Path, cfg: dict, info: dict, ledger: list[dict], rows: list[dict]
) -> dict:
    """Replay the generation's bookkeeping over its whole ledger, recomputing everything that
    needs no engine:

    - the parents considered are the profile's source parents in index order (up to the
      generation's parent cap), one parent entry each, `parents_considered` of them, and each
      parent entry's split, stratum, family and regime are `f_corpus.assign`'s; indices are
      absolute (production starts at `f_corpus.PRODUCTION_START`), and an entry below the
      source's first index, past its last, renumbered (its index is another parent's) or
      after a skipped eligible parent is named, as is a decision whose row claims another
      parent index;
    - the order in which the quotas closed: no parent was considered after every open quota
      closed; a parent of an unavailable stratum, or of a cell whose quota was full when the
      generation reached it, was not processed, and every other parent was; an otherwise
      acceptable decision is `duplicate_state` exactly when its record repeats an accepted one
      of its parent and `quota_full` exactly when its cell was full; a generation that stopped
      before its last source parent stopped because every open quota had closed;
    - the accepted decisions, in ledger order, are rows.jsonl's rows, with the same labels,
      candidates and audit fields.

    Returns {"problems": [...], "considered": [parents], "statuses": {parent: status},
    "with_rows": [...], "open_at": {parent: open quotas when the generation reached it},
    "entries": {parent: its ledger entries}}."""
    from oal.qwen.canonical import canonical_bytes

    problems: list[str] = []
    rec = F._read_record(Path(run_dir) / F.GENERATION) or {}
    cap = (rec.get("binding") or {}).get("max_parents")
    source = F.source_parents(cfg, info["profile"])
    # The source's absolute indices: production starts at f_corpus.PRODUCTION_START, so a
    # position in `population` is not an index.
    first, last = source[0][0], source[-1][0]
    seed_at = dict(source)
    population = source[: int(cap)] if cap is not None else source
    sealed = _read_json(Path(run_dir) / F.RUN_SEALED)
    left = dict(F.quotas(cfg, info["tier"]))
    available = {s["name"] for s in cfg["strata"] if s["_available"]}
    released = {n for n, st in (info.get("strata") or {}).items() if st.get("available")}
    if released != available:
        problems.append("the strata available to the generation are not the configuration's")

    def open_quota() -> bool:
        return any(v > 0 for k, v in left.items() if k[1] in available)

    entries: dict[str, list[dict]] = {}
    order: list[str] = []
    statuses: dict[str, str] = {}
    open_at: dict[str, dict] = {}
    accepted: list[dict] = []
    cache: dict = {}
    current: dict | None = None
    states: set[str] = set()
    for e in ledger:
        if e.get("kind") == "parent":
            i = len(order)
            p = str(e.get("parent"))
            idx = e.get("index")
            if not isinstance(idx, int) or isinstance(idx, bool):
                problems.append(f"parent entry {i} ({p}) has no integer index")
            elif idx < first:
                problems.append(
                    f"parent entry {i} ({p}): index {idx} lies below the source's first "
                    f"index {first}"
                )
            elif idx > last:
                problems.append(
                    f"parent entry {i} ({p}): index {idx} lies beyond the source's last "
                    f"index {last}"
                )
            elif str(seed_at[idx]) != p:
                problems.append(
                    f"parent entry {i} ({p}) is renumbered: index {idx} is parent {seed_at[idx]}"
                )
            elif i >= len(population):
                problems.append(
                    f"parent entry {i} ({p}, index {idx}) lies past the generation's "
                    f"{len(population)} source parents"
                )
            elif idx != population[i][0]:
                problems.append(
                    f"parent entry {i} ({p}, index {idx}) is not source parent {i} (index "
                    f"{population[i][0]}): an eligible parent is skipped or repeated"
                )
            if not open_quota():
                problems.append(f"parent {p} considered after every open quota closed")
            if p in entries:
                problems.append(f"parent {p} has two parent entries")
            order.append(p)
            entries[p] = [e]
            statuses[p] = str(e.get("status"))
            open_at[p] = {f"{k[0]}/{k[1]}": v for k, v in left.items()}
            a = F.assign(cfg, p, cache)
            want = {"split": a.split, "stratum": a.stratum, "family": a.family, "regime": a.regime}
            if not a.available:
                want = {"split": a.split, "stratum": a.stratum}
            bad = [k for k, v in want.items() if e.get(k) != v]
            if bad:
                problems.append(f"parent {p}: {bad} are not the assignment's")
            if not a.available:
                expect = {"stratum_unavailable"}
            elif left[(a.split, a.stratum)] <= 0:
                expect = {"quota_full_parent"}
            else:
                expect = {"processed", "generator_rejected", "engine_error"}
            if e.get("status") not in expect:
                problems.append(f"parent {p}: status {e.get('status')}, expected {sorted(expect)}")
            current = e
            states = set()
            continue
        if e.get("kind") != "decision":
            problems.append(f"a ledger entry of unknown kind {e.get('kind')!r}")
            continue
        if (
            current is None
            or current.get("status") != "processed"
            or e.get("index") != current.get("index")
            or str(e.get("parent")) != str(current.get("parent"))
        ):
            problems.append(f"decision {e.get('example_id')} follows no processed parent entry")
            continue
        if (e.get("audit") or {}).get("parent_index") != current.get("index"):
            problems.append(
                f"decision {e.get('example_id')}: its row's parent index is not its parent's"
            )
        entries[str(current["parent"])].append(e)
        key = (current["split"], current["stratum"])
        status = e.get("status")
        if status in ("ok", "duplicate_state", "quota_full"):
            rec_sha = e.get("record_sha256")
            want_status = (
                "duplicate_state"
                if rec_sha in states
                else ("quota_full" if left[key] <= 0 else "ok")
            )
            if status != want_status:
                problems.append(f"decision {e.get('example_id')}: {status}, expected {want_status}")
            if status == "ok":
                states.add(rec_sha)
                left[key] -= 1
                accepted.append(e)
    if sealed.get("parents_considered") != len(order):
        problems.append("parents_considered is not the number of parent entries")
    if len(order) < len(population) and open_quota():
        problems.append("the generation stopped with a quota open and source parents left")
    if len(accepted) != len(rows):
        problems.append("the accepted decisions are not rows.jsonl's rows")
    for e, r in zip(accepted, rows, strict=False):
        eid = f"{r['parent']}:{r['episode']}:{r['decision']}:{r['teacher']}"
        fork = r["fork"]
        stored = {
            "example_id": eid,
            "record_sha256": fork["audit"]["record_sha256"],
            "target": r["target"],
            "rule_action": fork["rule_action"],
            "label": fork["label"],
            "audit": fork["audit"],
            "candidates": fork["candidates"],
        }
        if any(canonical_bytes(e.get(k)) != canonical_bytes(v) for k, v in stored.items()):
            problems.append(f"accepted decision {e.get('example_id')} is not its stored row")
    with_rows = sorted({str(e["parent"]) for e in accepted}, key=int)
    return {
        "problems": problems,
        "considered": order,
        "statuses": statuses,
        "with_rows": with_rows,
        "open_at": open_at,
        "entries": entries,
    }


def regenerate(run_dir: Path, cfg: dict, rows: list[dict], fraction: float, jobs: int) -> dict:
    """Independently recompute what the generator decided for a keyed sample of the parents it
    considered (`regen_sample`, `REGEN_RULE`), on the reference path (`reference_parent`: none
    of the generator's fast paths), and compare byte for byte:

    - the whole ledger's bookkeeping first (`ledger_replay`): the parents considered, their
      assignment, the order in which the quotas closed and the accepted rows;
    - for every sampled parent the generator processed or rejected, its parent entry and every
      selected decision's entry (`expected_ledger`, `ledger_mismatches`): records, r, O, labels,
      costs, weights, candidate outcomes, continuation digests, applied actions, the barrier's
      inputs and the status with its reason, so a decision rejected, missing or extra, or a
      parent with no row, is a mismatch; the stored rows field by field (`regen_mismatches`);
    - for a sampled parent the generator never processed (an unavailable stratum or a full
      quota), the replay's verdict;

    and probe the actual selected barriers (hidden-future swap, salt-0 identity, scenario-name
    perturbation). Everything it returns is sealed."""
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run.json").read_text())
    ledger = F.read_jsonl(run_dir / "ledger.jsonl")
    replay = ledger_replay(run_dir, cfg, info, ledger, rows)
    processed = {p for p, st in replay["statuses"].items() if st == "processed"}
    sample = regen_sample(replay["considered"], processed, set(replay["with_rows"]), fraction)
    by_parent = defaultdict(list)
    for r in rows:
        by_parent[r["parent"]].append(r)
    tasks, engine = [], []
    cache: dict = {}
    for p in sample:
        a = F.assign(cfg, p, cache)
        if replay["statuses"].get(p) not in ("processed", "generator_rejected", "engine_error"):
            continue
        first = replay["entries"][p][0]
        tasks.append(
            {
                "rule": cfg["_rules"]["rstar"],
                "salts": list(cfg["salts"]),
                "decision_roles": list(cfg["decision_roles"]),
                "min_feasible_actions": int(cfg["min_feasible_actions"]),
                "max_decisions_per_parent": int(cfg["max_decisions_per_parent"]),
                "max_length": info["max_length_bytes"],
                "oal_bin": str(F.oal_binary()),
                "fork_workers": 1,
                "source": info["source"],
                "qwen_decisive_train": float(cfg["weights"]["qwen_decisive_train"]),
                "index": first["index"],
                "seed": int(p),
            }
            | F.stratum_task(cfg, a)
        )
        engine.append(p)
    import multiprocessing as mp

    results = []
    if tasks:
        with ProcessPoolExecutor(
            max_workers=max(1, min(jobs, len(tasks))), mp_context=mp.get_context("spawn")
        ) as pool:
            results = list(pool.map(_regen_task, tasks))
    mismatches: list[tuple[str, str]] = [("ledger", p) for p in replay["problems"]]
    compared = decisions = 0
    probes = []
    for p, res in zip(engine, results, strict=True):
        probes.append(res["probe"])
        actual = replay["entries"][p]
        base = {k: actual[0].get(k) for k in ("kind", "index", "parent", "split", "stratum",
                                               "family", "regime")}  # fmt: skip
        status = replay["statuses"][p]
        if res["status"] == "reference_error":
            if status != "engine_error":
                mismatches.append((p, f"reference path failed: {res['error'][:300]}"))
            continue
        if res["status"] == "generator_rejected":
            if status != "generator_rejected":
                mismatches.append((p, f"the binaries refuse a parent the ledger has {status}"))
            continue
        if status != "processed":
            mismatches.append((p, f"the reference processed a parent the ledger has {status}"))
            continue
        left = {tuple(k.split("/", 1)): v for k, v in replay["open_at"][p].items()}
        expected, _ = expected_ledger(base, res, left)
        mismatches += ledger_mismatches(actual, expected)
        mismatches += regen_mismatches(by_parent.get(p, []), res["rows"])
        compared += len(by_parent.get(p, []))
        decisions += len(res["decisions"])
    probe = {
        "barriers": sum(x["barriers"] for x in probes),
        "rows": sum(x["rows"] for x in probes),
        "swap_identical": all(x["swap_identical"] for x in probes),
        "salt0_identity": all(x["salt0_identity"] for x in probes),
        "scenario_name_invariant": all(x["scenario_name_invariant"] for x in probes),
        "salts": list(SWAP_SALTS),
    }
    return {
        "scheme": REGEN_SCHEME,
        "rule": REGEN_RULE,
        "path": "reference: binary text manifests, one restored slot per continuation, "
        "Python stepping with rule_choices, outcomes from outcomes()",
        "fraction": fraction,
        "considered": len(replay["considered"]),
        "parents": sample,
        "parents_by_status": dict(Counter(replay["statuses"][p] for p in sample)),
        "seconds": [round(float(res["seconds"]), 3) for res in results],
        "rows_compared": compared,
        "decisions_compared": decisions,
        "ledger_problems": replay["problems"],
        "mismatches": mismatches,
        "selected_barrier_probe": probe,
        "passed": compared > 0
        and decisions > 0
        and not mismatches
        and probe["swap_identical"]
        and probe["salt0_identity"]
        and probe["scenario_name_invariant"],
    }


def tensor_check(rows: list[dict], tens: dict) -> dict:
    """tensors.npz against rows.jsonl, recomputed from the stored arrays (never a flag the
    generator wrote): exactly the five blocks, one row per stored row, the stored dtypes, and
    for every row i the SHA-256 of tensors.npz row i (`tensor_row_sha256`, the hash taken at
    the barrier) equal to rows[i]'s `fork.audit.tensor_sha256`, and its blocks equal to the
    contract encoding of rows[i]'s stored record (`oal_engine.record_tensors`, what C checks
    when it fits)."""
    import oal_engine

    from oal.ranker.demonstrations import tensor_row_sha256

    problems: list[str] = []
    if sorted(tens) != sorted(F.OBS):
        problems.append(f"tensors.npz holds {sorted(tens)}, not {sorted(F.OBS)}")
        return {"passed": False, "rows": len(rows), "problems": problems}
    for k in F.OBS:
        want = np.bool_ if k == "valid" else np.float32
        if len(tens[k]) != len(rows):
            problems.append(f"{k}: {len(tens[k])} tensor rows for {len(rows)} stored rows")
        if tens[k].dtype != want:
            problems.append(f"{k}: dtype {tens[k].dtype}, not {np.dtype(want)}")
    if problems:
        return {"passed": False, "rows": len(rows), "problems": problems}

    class _Row:  # the five blocks of tensors.npz, as tensor_row_sha256 reads a batch
        pass

    view = _Row()
    for k in F.OBS:
        setattr(view, k, tens[k])
    hashed = encoded = 0
    for i, r in enumerate(rows):
        eid = f"{r['parent']}:{r['episode']}:{r['decision']}"
        if tensor_row_sha256(view, i) != r["fork"]["audit"]["tensor_sha256"]:
            problems.append(f"{eid}: tensors.npz row {i} does not hash to the row's tensor_sha256")
        else:
            hashed += 1
        full = oal_engine.record_tensors(json.dumps(r["local"]))
        if any(not np.array_equal(np.asarray(full[k]), tens[k][i]) for k in F.OBS):
            problems.append(f"{eid}: tensors.npz row {i} is not the encoding of the stored record")
        else:
            encoded += 1
    return {
        "passed": not problems and bool(rows),
        "rows": len(rows),
        "hash_equal": hashed,
        "encoding_equal": encoded,
        "problems": problems[:50],
        "problem_count": len(problems),
    }


def stochastic_probe(rows: list[dict]) -> dict:
    """Matched histories, four streams and changed future draws on a stochastic row: the first
    row (in example order) where a salt changed some continuation."""
    for r in sorted(rows, key=lambda x: (int(x["parent"]), x["decision"])):
        au = r["fork"]["audit"]
        if not au["salt_changed_episode"]:
            continue
        distinct = [len(set(d)) for d in au["continuation_digests"]]
        return {
            "example": f"{r['parent']}:{r['episode']}:{r['decision']}",
            "salts": r["fork"]["salts"],
            "matched_histories": bool(au["prefork_all_slots_identical"]),
            "streams_per_candidate": [len(d) for d in au["continuation_digests"]],
            "distinct_futures_per_candidate": distinct,
            "passed": bool(au["prefork_all_slots_identical"])
            and all(len(d) == 4 for d in au["continuation_digests"])
            and max(distinct) > 1,
        }
    return {"passed": False, "reason": "no stochastic row in the corpus: unverified"}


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
            "index_decided_rate": float(np.mean([lab["decided_by"] == "index" for lab in labels])),
            "fully_tied_rate": float(
                np.mean(
                    [
                        len(lab["optimal"]) == len(r["local"]["candidates"])
                        for r, lab in zip(rs, labels, strict=True)
                    ]
                )
            ),
            "decisive_rows": int(sum(r["fork"]["decisive"] for r in rs)),
            "rule_out_rows": int(sum(not lab["rule_in_optimal"] for lab in labels)),
            "rule_action": dict(
                Counter(action_type(r["local"]["candidates"][r["fork"]["rule_action"]]) for r in rs)
            ),
            "label_differs_from_rule": float(
                np.mean([r["target"] != r["fork"]["rule_action"] for r in rs])
            ),
            "rule_adds_bytes_rate": float(
                np.mean([lab["decided_by"] == "rule" and lab["bytes_excess"] > 0 for lab in labels])
            ),
            "mean_bytes_excess": float(np.mean([lab["bytes_excess"] for lab in labels])),
            "weights": dict(Counter(str(r["weight"]) for r in rs)),
            "regimes_by_stratum": {
                st: dict(Counter(r["regime"] for r in rs if r["stratum"] == st))
                for st in sorted({r["stratum"] for r in rs})
            },
            "salt_exposure_by_stratum": {
                st: {
                    "rows": sum(r["stratum"] == st for r in rs),
                    "salt_changed_episode": float(
                        np.mean(
                            [
                                r["fork"]["audit"]["salt_changed_episode"]
                                for r in rs
                                if r["stratum"] == st
                            ]
                        )
                    ),
                    "deterministic_futures": float(
                        np.mean(
                            [
                                not r["fork"]["audit"]["salt_changed_episode"]
                                for r in rs
                                if r["stratum"] == st
                            ]
                        )
                    ),
                }
                for st in sorted({r["stratum"] for r in rs})
            },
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
    realized = Counter(
        (e["stratum"], e["regime"]) for e in ledger if e["kind"] == "parent" and e.get("regime")
    )
    return {
        "splits": out,
        "rejected_decisions": dict(rejected),
        "parents": dict(parents),
        "realized_parent_regimes": {f"{k[0]}/{k[1]}": v for k, v in sorted(realized.items())},
    }


# ----------------------------------------------------------------------------
# Freeze: the evidence, the sealed document and the released record
# ----------------------------------------------------------------------------

DISCLOSURE = (
    "oal.f.freeze/3 releases pass or fail for every outcome-dependent gate, non-outcome "
    "provenance, the fixed quotas, integrity status and commitments. Every value, count and "
    "label statistic behind them is in sealed/sealed.json, committed with a private nonce, "
    "until the model lock and a logged unsealing (python -m oal.program.f_seal, f_score)."
)


def hold_back(run_dir: Path) -> list[str]:
    """Owner-only access (`f_seal.restrict`) for every entry of F's run directory that the
    release list holds back while the joint lock is pending (`f_seal.RELEASE_LIST`: raw rows,
    ledger, tensors, the sealed generation detail, assemblies, audit logs, every export, the
    sealed train/dev memberships, the dry run's work and result, the sealed files, the model
    lock and answers). Their readers (C through `f_export.open_split`, the dry run, the report,
    a resumed audit) run as the owner. Returns the names restricted."""
    from oal.program import f_seal

    run_dir = Path(run_dir)
    held = []
    for p in sorted(run_dir.iterdir()) if run_dir.is_dir() else []:
        probe = f"f/{run_dir.name}/{p.name}" + ("/-" if p.is_dir() else "")
        got = f_seal.release_status(probe)
        if got is not None and got[0] == f_seal.HOLD:
            f_seal.restrict(p)
            held.append(p.name)
    return held


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _clock() -> float:
    return time.perf_counter()


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def collect_evidence(
    run_dir: Path, cfg: dict, rows: list[dict], ledger: list[dict], tens: dict, *, jobs: int,
    sample: float,
) -> dict:  # fmt: skip
    """The native evidence of the sealed builder: check 8 on every accepted judgment row, the
    ten leakage checks, the regeneration sample with its barrier probes, the stochastic probe."""
    from oal.program import f_check8

    c8 = f_check8.run_check8(cfg, rows, tens, jobs=jobs) if rows else None
    checks = leakage_checks(run_dir, cfg, rows, ledger, check8=c8)
    regen = regenerate(run_dir, cfg, rows, sample, jobs) if rows else {"passed": False}
    return {"checks": checks, "regeneration": regen, "stochastic_probe": stochastic_probe(rows)}


def audit_refusals(run_dir: Path, cfg: dict) -> list[str]:
    """Why the sealed builder must not run on `run_dir` with `cfg`: the rows must be a complete
    generation (`f_corpus.generation_problems`) bound to this configuration and to the program
    freeze the directory is bound to now, and nothing sealed may have been locked or opened."""
    from oal.program import freeze as programfreeze

    run_dir = Path(run_dir)
    used = [name for name in F.USED if (run_dir / name).exists()]
    if used:
        why = f"{used} exist: a corpus whose sealed contents were locked or opened is never "
        return [why + "re-audited"]
    bound = programfreeze.binding(run_dir) or {}
    want = {
        "config_sha256": F.config_sha256(cfg),
        "program_freeze_fingerprint": bound.get("fingerprint"),
    }
    return F.generation_problems(run_dir, want)


def decision_passed(released: dict) -> bool:
    """The audit's pass bits as a released record states them: all ten leakage checks pass and
    the regeneration, the double assembly and the stored tensors check out."""
    checks = released.get("checks") or {}
    leak = checks.get("leakage") or {}
    integ = checks.get("integrity") or {}
    return (
        bool(leak)
        and all((c or {}).get("status") == "pass" for c in leak.values())
        and all(
            integ.get(k) is True for k in ("regeneration", "double_assembly", "tensors_match_rows")
        )
    )


# ----------------------------------------------------------------------------
# The program's record of F's decision (outside the corpus directory)
# ----------------------------------------------------------------------------

# Beside the evaluation program freeze record (runs/program/f-decisions.jsonl): one line per
# audit decision of F made under an evaluation freeze, appended once. Development runs keep
# none and stay repeatable.
DECISIONS = "f-decisions.jsonl"
DECISION_SCHEMA = "oal.f.decision/1"
STAGED = ".freeze.json.tmp"


def decision_log(run_dir: Path) -> Path | None:
    """The program decision record of F's run directory: beside the program freeze record the
    directory is bound to, for an evaluation freeze only (None otherwise)."""
    from oal.program import freeze as programfreeze

    bound = programfreeze.binding(run_dir) or {}
    if bound.get("mode") != "eval" or not bound.get("freeze") or not bound.get("fingerprint"):
        return None
    return Path(bound["freeze"]).parent / DECISIONS


def recorded_decision(run_dir: Path) -> dict | None:
    """The decision recorded for the program freeze `run_dir` is bound to (the first complete
    line with its fingerprint; a line cut by a kill while it was appended is no decision), or
    None."""
    from oal.program import freeze as programfreeze

    log = decision_log(run_dir)
    if log is None or not log.exists():
        return None
    fingerprint = (programfreeze.binding(run_dir) or {}).get("fingerprint")
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # a fragment a kill left: kept for audit, never a decision
        if (
            isinstance(rec, dict)
            and rec.get("schema") == DECISION_SCHEMA
            and rec.get("program_freeze_fingerprint") == fingerprint
        ):
            return rec
    return None


def _decision_line(run_dir: Path, released: dict, freeze_sha: str) -> dict:
    from oal.program import freeze as programfreeze

    checks = released.get("checks") or {}
    return {
        "schema": DECISION_SCHEMA,
        "program_freeze_fingerprint": (programfreeze.binding(run_dir) or {}).get("fingerprint"),
        "corpus": Path(run_dir).name,
        "commitment": (released.get("sealed") or {}).get("commitment"),
        "freeze_sha256": freeze_sha,
        "passed": decision_passed(released),
        "status": released.get("status"),
        "leakage": {k: (v or {}).get("status") for k, v in (checks.get("leakage") or {}).items()},
        "integrity": checks.get("integrity"),
        "quotas_met": (released.get("quotas_met") or {}).get("all"),
        "recorded_utc": _now(),
    }


def record_decision(run_dir: Path, released: dict, freeze_sha: str) -> dict:
    """Append F's decision to the program decision record, under an exclusive lock, as one
    whole line flushed to disk. From this line on the decision exists for the program freeze,
    whatever later happens to the corpus directory. A decision already recorded for this freeze
    (a concurrent audit) is refused and nothing is appended."""
    import fcntl

    log = decision_log(run_dir)
    line = _decision_line(run_dir, released, freeze_sha)
    with open(log, "ab+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if recorded_decision(run_dir) is not None:
            raise F.Refused(f"{log} already records F's decision for this program freeze")
        f.seek(0, 2)
        lead = b""
        if f.tell():
            f.seek(-1, 2)
            lead = b"" if f.read(1) == b"\n" else b"\n"  # keep a cut fragment on its own line
        f.write(lead + (json.dumps(line, sort_keys=True) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    return line


def holds_decision(run_dir: Path, rec: dict) -> bool:
    """Whether `run_dir` holds the recorded decision's freeze.json (in place, or staged by a
    publication a kill cut short)."""
    return any(
        p.is_file() and F._file_sha256(p) == rec.get("freeze_sha256")
        for p in (Path(run_dir) / "freeze.json", Path(run_dir) / STAGED)
    )


def _stands(run_dir: Path, rec: dict, why: list[str]) -> str:
    verdict = "passed" if rec.get("passed") else "failed"
    return (
        f"F's audit decision for this program freeze is recorded in {decision_log(run_dir)} "
        f"(commitment {str(rec.get('commitment'))[:16]}, freeze.json sha256 "
        f"{str(rec.get('freeze_sha256'))[:16]}, {verdict}): that decision stands and no audit of "
        f"this work decides again. {run_dir} does not hold it (" + "; ".join(why) + "), so F is "
        "incomplete or failed under this freeze"
    )


def decision_problems(run_dir: Path, doc: dict) -> list[str]:
    """Why the released record `doc` of `run_dir` is not the decision its builder made (names,
    never values). Empty when it is: the sealed contents verify against its commitment, every
    released field equals the copy sealed with the decision (check statuses, status, reasons,
    quotas, rental bits, tier, input hashes: `f_seal.released_differences`) and, under an
    evaluation freeze, the program decision record holds this very record (its commitment and
    its SHA-256)."""
    from oal.program import f_seal

    run_dir = Path(run_dir)
    out = []
    try:
        sealed = f_seal.read_sealed(run_dir, doc)
        if f_seal.RELEASED_KEY not in sealed:
            out.append("the sealed decision binds no released record (an older builder)")
    except (f_seal.SealError, ValueError) as e:
        out.append(f"it does not verify against its commitment ({e})")
    if decision_log(run_dir) is not None:
        rec = recorded_decision(run_dir)
        path = run_dir / "freeze.json"
        sha = F._file_sha256(path) if path.is_file() else None
        if rec is None:
            out.append(f"no decision is recorded for it in the program ({DECISIONS})")
        elif rec.get("freeze_sha256") != sha or rec.get("commitment") != (
            doc.get("sealed") or {}
        ).get("commitment"):
            out.append(f"it is not the decision the program recorded ({DECISIONS})")
        else:
            # Every bit of the recorded line, against the line this record makes.
            want = _decision_line(run_dir, doc, sha)
            differ = sorted(
                k for k in want if k not in ("corpus", "recorded_utc") and rec.get(k) != want[k]
            )
            if differ:
                out.append(
                    f"the program's record of the decision ({DECISIONS}) differs from it in "
                    + ", ".join(differ)
                )
    return out


def completed_decision(run_dir: Path, cfg: dict) -> dict | None:
    """The released record of the audit decision already completed in `run_dir` (pass or fail),
    verified, or None when no decision exists. A decision exists once the program decision
    record holds it (an evaluation freeze) or, in development, once freeze.json exists. A
    decision that exists is never recomputed or replaced: one this directory does not hold
    (freeze.json missing, cut, tampered, another rows file, another configuration or program
    freeze, released fields that differ from the sealed copy) is refused (exit 2) and stands.
    A kill after the program recorded the decision and before its freeze.json was renamed into
    place leaves the staged record: it is put in place when it is the recorded one."""
    from oal.program import freeze as programfreeze

    run_dir = Path(run_dir)
    path = run_dir / "freeze.json"
    rec = recorded_decision(run_dir)
    staged = run_dir / STAGED
    if (
        rec is not None
        and not path.exists()
        and staged.is_file()
        and F._file_sha256(staged) == rec.get("freeze_sha256")
    ):
        os.replace(staged, path)
    if not path.exists():
        if rec is not None:
            raise F.Refused(_stands(run_dir, rec, ["no freeze.json"]))
        return None
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        doc = None
    problems = []
    if not isinstance(doc, dict) or doc.get("schema") != FREEZE_SCHEMA:
        problems.append(f"freeze.json is not one {FREEZE_SCHEMA} record")
    else:
        problems += decision_problems(run_dir, doc)
        if (doc.get("config") or {}).get("sha256") != F.config_sha256(cfg):
            problems.append("it was made with another configuration")
        rows = run_dir / "rows.jsonl"
        if not rows.is_file() or (doc.get("inputs") or {}).get("rows_sha256") != F._file_sha256(
            rows
        ):
            problems.append("it was made on other rows")
        bound = (programfreeze.binding(run_dir) or {}).get("fingerprint")
        if (doc.get("program_freeze") or {}).get("fingerprint") != bound:
            problems.append("it was made under another program freeze")
    if problems:
        if rec is not None:
            raise F.Refused(_stands(run_dir, rec, problems))
        raise F.Refused(
            f"{path} holds a completed audit decision that is never recomputed or replaced, "
            "but " + "; ".join(problems) + ": F's audit in this directory is incomplete or failed"
        )
    return doc


def audit_and_freeze(run_dir: Path, cfg: dict, *, jobs: int = 8, sample: float = 0.01) -> bool:
    """The sealed builder on a complete, bound generation (refused otherwise: exit 2). Once a
    decision exists (`completed_decision`), a later call verifies it and returns its pass bits:
    it never adjudicates again, writes no new nonce, commitment or freeze.json, so a failure
    stays a failure and a pass a pass. Under an evaluation freeze the program's decision record
    (`recorded_decision`) makes this hold whatever happened to the corpus directory (deleted,
    moved, regenerated, cut or edited): such a directory is refused and the recorded decision
    stands. An audit interrupted before its decision existed is completed."""
    run_dir = Path(run_dir)
    problems = audit_refusals(run_dir, cfg)
    if problems:
        rec = recorded_decision(run_dir)
        if rec is not None and not holds_decision(run_dir, rec):
            raise F.Refused(_stands(run_dir, rec, problems))
        raise F.Refused("the sealed builder refuses this corpus: " + "; ".join(problems))
    decided = completed_decision(run_dir, cfg)
    if decided is not None:
        hold_back(run_dir)
        kept = {"decision": "kept: completed earlier and verified against its commitment"}
        print(json.dumps(kept | console_summary(decided), indent=2))
        return decision_passed(decided)
    t0 = _clock()
    rows = F.read_jsonl(run_dir / "rows.jsonl")
    ledger = F.read_jsonl(run_dir / "ledger.jsonl")
    with np.load(run_dir / "tensors.npz") as z:
        tens = {k: z[k] for k in F.OBS}
    evidence = collect_evidence(run_dir, cfg, rows, ledger, tens, jobs=jobs, sample=sample)
    released = finalize(run_dir, cfg, evidence, t0=t0, jobs=jobs)
    return decision_passed(released)


def released_gates(gates: dict | None) -> dict:
    """The corpus gates as released: pass or fail and the fixed threshold, never the value."""
    if not gates:
        return {"pass": False, "checks": {}}
    keep = ("required", "min", "max")
    return {
        "pass": bool(gates["pass"]),
        "checks": {
            name: {"pass": bool(g["pass"]), **{k: g[k] for k in keep if k in g}}
            for name, g in gates["checks"].items()
        },
    }


def finalize(
    run_dir: Path, cfg: dict, evidence: dict, *, t0: float | None = None, jobs: int | None = None
) -> dict:
    """Assemble twice, export the fitting splits, seal every value and write the released
    freeze record (schema /3). Prints the released summary only. `jobs` is the audit's worker
    count, recorded beside its wall time: a resumed generation's audit may run with other
    workers than the generation did (the generation binding does not include them)."""
    import oal_engine

    from oal.program import f_check8, f_export, f_score, f_seal
    from oal.program import freeze as programfreeze
    from oal.qwen import dataset as qd
    from oal.qwen import render
    from oal.ranker.demonstrations import FORK_V1_REVISION, SHARE_TIE_TOLERANCE

    t0 = _clock() if t0 is None else t0
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run.json").read_text())
    run_sealed = _read_json(run_dir / F.RUN_SEALED)
    rows = F.read_jsonl(run_dir / "rows.jsonl")
    ledger = F.read_jsonl(run_dir / "ledger.jsonl")
    with np.load(run_dir / "tensors.npz") as z:
        tens = {k: z[k] for k in F.OBS}
    checks = evidence["checks"]
    regen = evidence["regeneration"]
    stoch = evidence["stochastic_probe"]

    # Two assembly passes over the stored inputs must agree on every hash and file.
    a = F.assemble(run_dir, run_dir / "assembly-a", cfg)
    b = F.assemble(run_dir, run_dir / "assembly-b", cfg)

    def files(d: Path) -> dict:
        return {
            p.relative_to(d).as_posix(): _sha_file(p)
            for p in sorted(d.rglob("*"))
            if p.is_file() and p.suffix != ".npz"
        }

    double = {
        "identical": a == b and files(run_dir / "assembly-a") == files(run_dir / "assembly-b")
    }
    # tensors.npz against the rows, recomputed here from the stored arrays.
    tensors = tensor_check(rows, tens)
    exports = f_export.write_exports(run_dir, cfg, info, rows, tens, run_dir / "assembly-a")

    split_parents: dict[str, set] = defaultdict(set)
    for r in rows:
        split_parents[r["fork"]["audit"]["split"]].add(r["parent"])
    splits = {k: sorted(v, key=int) for k, v in sorted(split_parents.items())}
    # Released: the fitting splits' parents (C's partition). Sealed: the rest.
    parent_doc = {
        "scheme": {
            "split": qd.SPLIT_SCHEME,
            "bounds": list(qd.SPLIT_BOUNDS),
            "stratum": F.STRATUM_SCHEME,
            "regime": F.REGIME_SCHEME,
            "select": F.SELECT_SCHEME,
            "assignment": "f_corpus.assign (held-out hardware takes the whole parent first)",
        },
        "source": info["source"],
        "splits": {k: splits.get(k, []) for k in f_export.FIT_SPLITS},
    }
    (run_dir / "parents.json").write_text(json.dumps(parent_doc, indent=2, sort_keys=True) + "\n")
    processed = {
        e["parent"]: {
            "physics_digest": e["physics_digest"],
            "manifest_sha256": e["manifest_sha256"],
            "family": e["family"],
            "regime": e["regime"],
            "stratum": e["stratum"],
        }
        for e in ledger
        if e["kind"] == "parent" and e["status"] == "processed"
    }

    def digest_of(values) -> str:
        return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()

    decisions = [e for e in ledger if e["kind"] == "decision"]
    snapshot_audit = digest_of(e["audit"]["snapshot_sha256"] for e in decisions)
    outcome_audit = digest_of(e["audit"]["continuation_digests_sha256"] for e in decisions)
    git_rev = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain")
    parents_count = {k: len(v) for k, v in splits.items()}
    parents_ok = all(len(split_parents[k]) >= -(-sum(
        r["fork"]["audit"]["split"] == k for r in rows) // 4) for k in split_parents)  # fmt: skip
    shortfall = run_sealed.get("shortfall") or {}
    cells_met = {cell: v.get("missing") == 0 for cell, v in sorted(shortfall.items())}
    quotas_met = {"all": bool(cells_met) and all(cells_met.values()), "cells": cells_met}
    stop_ok = info.get("stop_conditions") or {}
    unavailable = [n for n, st in info["strata"].items() if not st["available"]]
    leak_pass = len(checks) == 10 and all(c["status"] == "pass" for c in checks)
    probe = regen.get("selected_barrier_probe") or {}
    integrity = {
        "regeneration": bool(regen.get("passed")),
        "selected_barrier_probe": bool(
            probe.get("swap_identical")
            and probe.get("salt0_identity")
            and probe.get("scenario_name_invariant")
        ),
        "stochastic_probe": bool(stoch.get("passed")),
        "double_assembly": bool(double["identical"]),
        "tensors_match_rows": bool(tensors["passed"]),
        "distinct_parents_per_split": bool(parents_ok),
        "stop_conditions": bool(stop_ok) and all(stop_ok.values()),
    }
    # Released reasons name the failing property, never a value.
    reasons = []
    if not leak_pass:
        failing = [c["id"] for c in checks if c["status"] != "pass"]
        reasons.append(f"leakage checks {failing} did not pass")
    for name, ok in integrity.items():
        if not ok:
            reasons.append(f"integrity check {name} did not pass")
    if not quotas_met["all"]:
        reasons.append("quotas not met")
    if dirty:
        reasons.append("work tree not clean")
    if unavailable:
        reasons.append(f"strata unavailable: {unavailable}")
    # The one program freeze record holds the build: the corpus directory must be bound to it
    # (run_f.sh calls program_freeze) and the record must hold the binaries that built it.
    build = programfreeze.build_identity(F.oal_binary())
    bound = programfreeze.binding(run_dir) or {}
    record = _read_json(Path(bound["freeze"])) if bound.get("freeze") else {}
    program_freeze = {
        "path": bound.get("freeze"),
        "fingerprint": bound.get("fingerprint"),
        "mode": bound.get("mode"),
        "frozen": bound.get("frozen"),
        "holds_this_build": bool(record)
        and record.get("fingerprint") == bound.get("fingerprint")
        and all((record.get("binaries_sha256") or {}).get(k) == v for k, v in build.items()),
    }
    if not program_freeze["holds_this_build"]:
        reasons.append("the program freeze record does not hold the binaries that built it")
    if info["profile"] == "production":
        if not bound:
            reasons.append("the corpus directory is not bound to the program freeze record")
        elif bound.get("mode") != "eval" or bound.get("frozen") is not True:
            reasons.append("the corpus was bound by an invocation that was not frozen")
    if info["profile"] == "development" or unavailable:
        status = "development"  # F ruling 6: an incomplete build stays at development status
    else:
        status = "frozen" if not reasons else "not_frozen"

    scored = f_score.load_rows(run_dir) if rows else []
    gates = f_score.rental_gates(scored, cfg, info["tier"]) if rows else None
    has_train = any(r.split == "train" for r in scored)
    baselines = f_score.baseline_table(run_dir) if has_train else None
    rental = rental_conditions(status, info, checks, regen, double, gates, stoch)
    sealed_doc = {
        "protocol": cfg["protocol"],
        "profile": info["profile"],
        "tier": info["tier"],
        "run": run_sealed,
        "statistics": corpus_statistics(rows, ledger),
        "dataset_statistics": a["_sealed"]["dataset_statistics"],
        "numeric_rows": a["_sealed"]["numeric_rows"],
        "rental_gates": gates,
        "baselines": baselines,
        "leakage": checks,
        "regeneration": regen,
        "stochastic_probe": stoch,
        "tensors": tensors,
        "parents": {
            "count_by_split": parents_count,
            "held_out": {k: v for k, v in splits.items() if k not in f_export.FIT_SPLITS},
            "processed": processed,
        },
        "reasons_detail": list(run_sealed.get("stop") or []),
    }

    families = {
        str(Path(f["file"]).resolve().relative_to(F.REPO)): _sha_file(F._repo_path(f["file"]))
        for st in cfg["strata"]
        for f in st["_families"]
    }
    rules = cfg["_rules"]
    labels_sha = hashlib.sha256(
        b"".join(
            F._canon(
                {
                    "example_id": qd.example_id(r),
                    "target": r["target"],
                    "label": r["fork"]["label"],
                    "rule_action": r["fork"]["rule_action"],
                    "weight": r["weight"],
                }
            )
            for r in rows
        )
    ).hexdigest()
    audit_sha = hashlib.sha256(b"".join(F._canon(r["fork"]["audit"]) for r in rows)).hexdigest()
    released = {
        "schema": FREEZE_SCHEMA,
        "protocol": cfg["protocol"],
        "profile": info["profile"],
        "tier": info["tier"],
        "tier_quotas": info["tier_quotas"],
        # Absent from a run.json written before it was recorded: the record then lacks it too.
        **({"index_start": info["index_start"]} if "index_start" in info else {}),
        "index_cap": info["index_cap"],
        "status": status,
        "reasons": reasons,
        "evidence": "simulated",
        "created": _now(),
        "disclosure": DISCLOSURE,
        "source": {"namespace": info["source"]},
        "git": {"revision": git_rev, "clean": not dirty},
        "program_freeze": program_freeze,
        "config": {"path": "experiments/program/f_corpus.toml", "sha256": F.config_sha256(cfg)},
        "rstar": {"rule": rules["rstar"], "file_sha256": _sha_file(rules["_files"]["rstar"])},
        "rules": {
            "rstar": rules["rstar"],
            "rstar_age": rules["rstar_age"],
            "files_sha256": {k: _sha_file(v) for k, v in rules["_files"].items()},
            "focal_rule_by_stratum": {st["name"]: st["focal_rule"] for st in cfg["strata"]},
        },
        "strata": info["strata"],
        "teacher": {
            "name": "fork-v1",
            "revision": FORK_V1_REVISION,
            "tie_break": cfg["tie_break"],
            "continuation_policy": f"rule/{rules['rstar']} on every other simultaneous and every "
            "later choice (EngineRule, explicit menu index; never abstention)",
            "salts": list(cfg["salts"]),
            "k_effective": len(cfg["salts"]),
            "label_rule": LABEL_RULE,
            "share_tie_tolerance": SHARE_TIE_TOLERANCE,
            "qwen_loss_weights": {
                "decisive_train": cfg["weights"]["qwen_decisive_train"],
                "otherwise": 1.0,
                "ranker": "unweighted",
            },
        },
        "sampler": {
            "select_scheme": F.SELECT_SCHEME,
            "stratum_scheme": F.STRATUM_SCHEME,
            "family_scheme": F.FAMILY_SCHEME,
            "regime_scheme": F.REGIME_SCHEME,
            "regime_mix": cfg["regime_mix"],
            "max_decisions_per_parent": cfg["max_decisions_per_parent"],
            "decision_roles": cfg["decision_roles"],
            "min_feasible_actions": cfg["min_feasible_actions"],
        },
        "native": {
            "obs_schema": str(oal_engine.OBS_SCHEMA),
            "schema_digest": str(oal_engine.schema_digest()),
            "module_sha256": programfreeze.native_sha256(oal_engine.__file__),
            "oal_cli_sha256": programfreeze.binary_sha256(F.oal_binary()),
            "binaries_sha256": build,
            "layout_sha256": hashlib.sha256(oal_engine.layout_json().encode()).hexdigest(),
            "projection": "oal_policy::ablation::project (oal_engine.project_record)",
        },
        "renderer": {
            "revision": render.RENDER_REVISION,
            "record_schema": render.RECORD_SCHEMA,
            "counter": "utf8_bytes, prompt plus the longest valid response",
            "max_tokens": cfg["max_tokens"],
            "template_overhead": cfg["template_overhead"],
            "max_length_bytes": info["max_length_bytes"],
            "assumed_bytes_per_token": ">= 1.0 (byte-level BPE)",
            "tokenizer_revision": "not pinned: model.id and model.revision are TODO-PIN; "
            "python -m oal.qwen.token_fit runs on the GPU host",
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
            "labels_sha256": labels_sha,
            "audit_fields_sha256": audit_sha,
            "snapshot_audit_sha256": snapshot_audit,
            "outcome_audit_sha256": outcome_audit,
        },
        "exports": exports,
        "checks": {
            "leakage": {str(c["id"]): {"name": c["name"], "status": c["status"]} for c in checks},
            "integrity": integrity,
        },
        "quotas": info["quotas"],
        "quotas_met": quotas_met,
        "rental": {k: v for k, v in rental.items() if k != "corpus_gates"}
        | {"corpus_gates": released_gates(gates)},
        "model_lock": {
            "schema": f_seal.LOCK_SCHEMA,
            "planned_contenders": list(f_seal.planned_contenders(cfg)),
            "rule": "every planned contender locked or irrevocably withdrawn before any sealed "
            "value is shown; scoring and baseline display need the lock and a logged unsealing",
        },
        "cost_measured": {
            "corpus_wall_s": (info.get("cost") or {}).get("wall_s"),
            "audit_wall_s": _clock() - t0,
            "audit_jobs": jobs,
        },
    }
    # Every released field is sealed with the decision (f_seal.read_sealed compares them), so
    # an edited pass bit, status, reason, quota, rental bit, tier or input hash is refused.
    sealed_doc[f_seal.RELEASED_KEY] = f_seal.released_view(released)
    released["sealed"] = f_seal.write_sealed(run_dir, f_check8.to_jsonable(sealed_doc))
    publish_decision(run_dir, released)
    print(json.dumps(console_summary(released), indent=2))
    return released


def publish_decision(run_dir: Path, released: dict) -> None:
    """Make the decision exist, in an order a kill between any two writes leaves either no
    decision (the next audit completes one) or exactly one (the next audit keeps it):

    1. freeze.json staged whole under a temporary name and flushed (no decision yet);
    2. every held-back file owner-only (`hold_back`), before anything is published;
    3. under an evaluation freeze, the decision appended to the program's record
       (`record_decision`): from here the decision exists for the program freeze;
    4. the staged record renamed into place (a kill before it leaves the staged file, which
       `completed_decision` puts in place when it is the recorded one). In development, the
       decision exists from this step."""
    run_dir = Path(run_dir)
    text = (json.dumps(released, indent=2, sort_keys=True) + "\n").encode()
    staged = run_dir / STAGED
    with open(staged, "wb") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    hold_back(run_dir)
    if decision_log(run_dir) is not None:
        record_decision(run_dir, released, hashlib.sha256(text).hexdigest())
    os.replace(staged, run_dir / "freeze.json")


def console_summary(released: dict) -> dict:
    """What the builder prints: the released record's verdicts only."""
    return {
        "status": released["status"],
        "reasons": released["reasons"],
        "leakage": {k: v["status"] for k, v in released["checks"]["leakage"].items()},
        "integrity": released["checks"]["integrity"],
        "quotas_met": released["quotas_met"]["all"],
        "rental_gates": {
            k: v["pass"] for k, v in released["rental"]["corpus_gates"]["checks"].items()
        },
        "rental": released["rental"]["decision"],
        "sealed_commitment": released["sealed"]["commitment"],
    }


def rental_conditions(status, info, checks, regen, double, gates, stoch) -> dict:
    """Every machine-checkable rental condition of the ruling, and the ones only the GPU host
    or a later step can verify (listed as unverified, which means no-go)."""
    conds = {
        "production_status_frozen": status == "frozen" and info["profile"] == "production",
        "all_ten_leakage_checks_pass": len(checks) == 10
        and all(c["status"] == "pass" for c in checks),
        "regeneration_1pct_passed": bool(regen.get("passed")),
        "stochastic_probe_passed": bool(stoch.get("passed")),
        "double_assembly_identical": bool(double["identical"]),
        "corpus_gates_pass": bool(gates and gates["pass"]),
    }
    unverified = [
        "weighted 20 versus fresh-process 10+10 exact resume on the frozen rows (dryrun.json)",
        (
            "token fit of every accepted prompt with every valid response, pinned template and "
            "one end token at 3,072 tokens per rental size (python -m oal.qwen.token_fit)"
        ),
        "model and tokenizer pins, access and licence, LoRA and lock checks",
        "launch and termination rehearsal, independent watchdog, no persistent volume",
        "fresh quote within the $20 compute and $25 monthly ceilings",
    ]
    ok = all(conds.values())
    return {
        "conditions": conds,
        "corpus_gates": gates,
        "unverified": unverified,
        "decision": "eligible for consideration (imitation research only)"
        if ok and not unverified
        else "no-go",
        "scope": "a pass permits consideration for imitation research alone, never delivery "
        "evidence on this distribution (ruling 5)",
    }


DRYRUN_FILE = "dryrun.json"


def record_dryrun(run_dir: Path, text: str) -> dict:
    """Write `RUN/dryrun.json` from the exact-resume dry run's standard output
    (`oal.qwen.dryrun`): the one JSON object it prints, alone, so the file is JSON a reader can
    load. Anything after the object other than the dry run's own verdict line is refused, as is
    output without an object."""
    try:
        doc, end = json.JSONDecoder().raw_decode(text.lstrip())
    except ValueError as e:
        raise F.Refused(f"the dry run printed no JSON object: {e}") from e
    if not isinstance(doc, dict):
        raise F.Refused("the dry run printed no JSON object")
    rest = [line for line in text.lstrip()[end:].splitlines() if line.strip()]
    if any(not line.startswith(("PASS ", "FAIL ")) for line in rest) or len(rest) > 1:
        raise F.Refused(f"the dry run printed more than its result and verdict: {rest[:2]}")
    path = Path(run_dir) / DRYRUN_FILE
    F._atomic_write(
        path, lambda f: f.write((json.dumps(doc, indent=2, sort_keys=True) + "\n").encode())
    )
    return doc


def dryrun_condition(run_dir: Path, freeze: dict | None = None) -> tuple[str, str]:
    """The rental condition "weighted 20 versus fresh-process 10+10 exact resume on the frozen
    rows" read from `RUN/dryrun.json`, as (result, why): `pass` only when the file is one JSON
    object that passed, with every check true, resumed in a fresh process and ran on the frozen
    Qwen export (its dataset SHA-256 is the freeze record's `exports.qwen.dataset_sha256`);
    `unverified` without a file or on other rows; `fail` otherwise."""
    run_dir = Path(run_dir)
    if freeze is None:
        freeze = _read_json(run_dir / "freeze.json")
    path = run_dir / DRYRUN_FILE
    if not path.exists():
        return "unverified", f"{DRYRUN_FILE}: no dry run on this corpus"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "fail", f"{DRYRUN_FILE} is not one JSON object"
    if not isinstance(doc, dict):
        return "fail", f"{DRYRUN_FILE} is not one JSON object"
    frozen = ((freeze.get("exports") or {}).get("qwen") or {}).get("dataset_sha256")
    used = (doc.get("dataset") or {}).get("dataset_sha256")
    if not frozen or used != frozen:
        return "unverified", f"{DRYRUN_FILE} ran on other rows than the frozen Qwen export"
    checks = doc.get("checks") or {}
    bad = sorted(k for k, v in checks.items() if v is not True)
    if (
        doc.get("passed") is True
        and checks
        and checks.get("resumed_in_fresh_process") is True
        and not bad
    ):
        return "pass", f"{DRYRUN_FILE}: passed, resumed in a fresh process, on the frozen export"
    return "fail", f"{DRYRUN_FILE}: " + (", ".join(bad) + " failed" if bad else "not passed")


def verify_freeze(run_dir: Path, cfg: dict) -> bool:
    """Recompute the assembly and the exports from the stored inputs, check the sealed
    commitment and compare with freeze.json. Refuses an older freeze schema. Prints only
    verdicts and the names of what differs."""
    run_dir = Path(run_dir)
    freeze = _read_json(run_dir / "freeze.json")
    problems = verify_problems(run_dir, cfg)
    print(
        json.dumps(
            {
                "verified": not problems,
                "problems": problems,
                "status": freeze.get("status"),
                # A successful reassembly of a development manifest cannot pass the rental gate.
                "rental_decision": (freeze.get("rental") or {}).get("decision", "no-go"),
            }
        )
    )
    return not problems


# What `verify_problems` names for the rental alone: the Qwen files of the assembly and the
# rental bundle exports/qwen. Experiment C reads neither.
RENTAL_ONLY = ("qwen_files", "exports/qwen/")


def rental_only(problem: str) -> bool:
    return problem == RENTAL_ONLY[0] or problem.startswith(RENTAL_ONLY[1])


def c_admission(
    run_dir: Path, cfg: dict, *, production: bool = True, build: dict | None = None
) -> tuple[list[str], dict]:
    """Whether F's corpus admits Experiment C, on its own evidence and whatever F's exit status
    was: (problems, rental). Empty problems admit C: a completed audit decision whose released
    record passes every corpus check C relies on (`f_export.freeze_problems`: status frozen,
    all ten leakage checks, integrity, quotas, strata, a clean tree, the sealed commitment and
    the build binding), every verification of the stored inputs against it except the ones that
    concern the rental alone (`rental_only`: the Qwen files and bundle), and both exports C reads
    opened by the verifying reader. A failed exact-resume dry run or a defect of the Qwen bundle
    leaves the rental no-go and C admitted; `rental` states both. A missing audit, a bad corpus
    or a defect in an export C reads is a problem. Prints nothing."""
    from oal.program import f_export

    run_dir = Path(run_dir)
    if not (run_dir / "freeze.json").exists():
        return ["no audit decision (freeze.json): F's audit is missing"], {}
    freeze = _read_json(run_dir / "freeze.json")
    problems = f_export.freeze_problems(freeze, run_dir, production=production)
    verified = verify_problems(run_dir, cfg)
    problems += [f"verification: {p}" for p in verified if not rental_only(p)]
    if not problems:
        for split in f_export.FIT_SPLITS:
            try:
                f_export.open_split(run_dir, split, production=production, build=build)
            except f_export.ExportError as e:
                problems.append(f"export {split}: {e}")
    dryrun, why = dryrun_condition(run_dir, freeze)
    rental = {
        "decision": (freeze.get("rental") or {}).get("decision", "no-go"),
        "dryrun": dryrun,
        "dryrun_why": why,
        "rental_only_verification_problems": [p for p in verified if rental_only(p)],
    }
    if dryrun != "pass" or rental["rental_only_verification_problems"]:
        rental["decision"] = "no-go"
    return problems, rental


ADMISSION_FILE = "c_admission.json"
ADMISSION_SCHEMA = "oal.f.c_admission/1"


def record_admission(run_dir: Path, problems: list[str], rental: dict, *, production: bool) -> dict:
    """Write `RUN/c_admission.json` whole (renamed into place): whether F's corpus admits
    Experiment C, why not (properties only, never a value), the rental state, and the freeze
    record and program freeze it was decided on. The launcher and the report read it."""
    from oal.program import freeze as programfreeze

    run_dir = Path(run_dir)
    path = run_dir / "freeze.json"
    freeze = _read_json(path)
    rec = recorded_decision(run_dir) if run_dir.is_dir() else None
    doc = {
        "schema": ADMISSION_SCHEMA,
        "c_admitted": not problems,
        "problems": list(problems),
        "rental": rental,
        "production": bool(production),
        "freeze_sha256": F._file_sha256(path) if path.is_file() else None,
        "sealed_commitment": (freeze.get("sealed") or {}).get("commitment"),
        "status": freeze.get("status"),
        "audit_passed": decision_passed(freeze) if freeze else None,
        "program_freeze_fingerprint": (programfreeze.binding(run_dir) or {}).get("fingerprint"),
        "recorded_decision": None
        if rec is None
        else {k: rec.get(k) for k in ("commitment", "freeze_sha256", "passed", "status")},
        "checked_utc": _now(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    F._atomic_write(run_dir / ADMISSION_FILE, lambda f: f.write(text.encode()))
    return doc


def verify_problems(run_dir: Path, cfg: dict) -> list[str]:
    """What `verify_freeze` finds different between freeze.json and its stored inputs (names
    only, never a value); empty when everything verifies."""
    from oal.program import f_export, f_score, f_seal

    run_dir = Path(run_dir)
    freeze = _read_json(run_dir / "freeze.json")
    problems = []
    if freeze.get("schema") != FREEZE_SCHEMA:
        problems.append(f"freeze schema {freeze.get('schema')!r} refused: {FREEZE_SCHEMA} needed")
    else:
        s = F.assemble(run_dir, run_dir / "assembly-verify", cfg)
        for k in ("dataset_sha256", "split_sha256", "numeric_sha256", "row_hashes_sha256"):
            if s[k] != freeze["hashes"][k]:
                problems.append(k)
        if s["qwen_files"] != freeze["hashes"]["qwen_files"]:
            problems.append("qwen_files")
        if s["rows_sha256"] != freeze["inputs"]["rows_sha256"]:
            problems.append("rows")
        if s["tensors_sha256"] != freeze["inputs"]["tensors_sha256"]:
            problems.append("tensors")
        with np.load(run_dir / "tensors.npz") as z:
            stored = {k: z[k] for k in z.files}
        if not tensor_check(F.read_jsonl(run_dir / "rows.jsonl"), stored)["passed"]:
            problems.append("tensors.npz does not match the rows")
        if F.config_sha256(cfg) != freeze["config"]["sha256"]:
            problems.append("config")
        # The planned contenders the record released, recomputed from the configuration.
        if f_seal.contender_plan_problems(freeze, cfg):
            problems.append("model_lock.planned_contenders")
        if _sha_file(run_dir / "ledger.jsonl") != freeze["inputs"]["ledger_sha256"]:
            problems.append("ledger")
        if _sha_file(run_dir / "parents.json") != freeze["inputs"]["parents_sha256"]:
            problems.append("parents")
        for split in f_export.FIT_SPLITS:
            m = run_dir / f_export.EXPORTS / split / "manifest.json"
            want = ((freeze.get("exports") or {}).get(split) or {}).get("manifest_sha256")
            if not m.exists() or _sha_file(m) != want:
                problems.append(f"exports/{split}")
        bundle = run_dir / f_export.EXPORTS / f_export.BUNDLE
        for name, digest in (((freeze.get("exports") or {}).get("qwen") or {}).get("files") or {
                }).items():  # fmt: skip
            if not (bundle / name).exists() or _sha_file(bundle / name) != digest:
                problems.append(f"exports/qwen/{name}")
        # The commitment, every released field against its sealed copy, the program's record.
        decided = decision_problems(run_dir, freeze)
        problems += [f"decision: {p}" for p in decided]
        if not decided:
            base = f_seal.read_sealed(run_dir, freeze).get("baselines")
            if base is not None:
                fresh = json.loads(json.dumps(f_score.baseline_table(run_dir)))
                if F._canon(fresh) != F._canon(base):
                    problems.append("sealed baseline table")
        hold_back(run_dir)
    return problems


if __name__ == "__main__":
    import sys

    sys.exit(F.library_only_main("f_audit", sys.argv[1:]))
