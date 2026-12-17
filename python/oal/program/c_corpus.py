"""Experiment C's fitting inputs: Experiment F's split exports, joined and projected (ruling A of
docs/amendments-before-freeze.md, entries 77, 79 and 80).

All three information treatments train on exactly the same accepted training decisions of F's
frozen corpus (3,584 at the full tier, all four ordinary strata) and choose their thresholds on
its development decisions (768) only. They are read through :func:`oal.program.f_export.open_split`,
the one reader of a fitting split: it verifies the freeze record, the build binding, every hash,
the quotas, F's whole-parent assignment with hardware precedence and the seed registry, and it
refuses the offline test and hardware-holdout splits outright. C never opens a combined file.

For every row this module then

- joins the row to its tensors and its numeric companion by **example id** and by **native
  decision key** (parent, node, sequence) and checks that the stored full-view tensors are the
  contract encoding of the stored record (``oal_engine.record_tensors``);
- verifies the **menu**: the record's candidates, the valid mask and the forked candidates are
  the same entries, and the projected views keep it;
- builds the three views with the one projection C uses everywhere
  (``oal_policy::ablation::project`` through ``oal_engine.project_record``) and the contract
  encoding, on every stratum alike;
- takes the **same four-fork candidate means** for all three views (receipt, reserve crossing
  and split share, from the row's fork-v1 continuations) and checks them against F's numeric
  companion where it exists;
- computes the fallback on the treatment's projected record: the age rule ``R*age`` on the
  judgment stratum and the base rule ``R*`` on the other strata (``oal_engine.rule_choice``);
  on the full view it must equal the rule action F stored.

Row weights of the corpus (the Qwen trainer's decisive up-weighting) are never read: the ranker
keeps uniform decision bootstraps and an unweighted loss.

Preprocessing is the contract's fixed column scaling (every column mapped into [-1, 1] by a
declared scale, `oal_contract::tensor`) followed by :func:`oal.ranker.model.candidate_features`.
No statistic is estimated from any data, so nothing is fitted on validation, offline test or
holdout rows; :func:`preprocessing_record` states it and the learner lock hashes it.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

TREATMENTS = ("full", "no_fresh", "no_msgs")
OBS = ("self_job", "peers", "history", "candidates", "valid")
JUDGMENT_STRATUM = "judgment"
PREPROCESS_SCHEME = "oal.program.c.preprocess/1"
F_CORPUS_SOURCE = "f_frozen_corpus"
REGISTERED = {"train": 3584, "dev": 768}


class CorpusRefused(ValueError):
    """F's exports cannot be C's fitting inputs."""


@dataclass
class FitSplit:
    """One fitting split, every view row-aligned: ``ids[i]``, ``keys[i]``, ``views[t][k][i]``,
    ``fallback[t][i]`` and the four-fork means ``targets[k][i, candidate]`` (NaN where a
    candidate was not forked)."""

    split: str
    ids: list[str]
    keys: list[tuple[int, int, int]]
    strata: list[str]
    views: dict[str, dict[str, np.ndarray]]
    fallback: dict[str, np.ndarray]
    forked: np.ndarray
    targets: dict[str, np.ndarray]
    violation: np.ndarray
    source: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.ids)

    def dataset(self, treatment: str):
        """The ranker's training set for one view: its tensors and the shared four-fork means."""
        from oal.ranker.demonstrations import DemoDataset

        b = self.views[treatment]
        return DemoDataset(
            **{k: b[k] for k in OBS},
            forked=self.forked,
            ontime=self.targets["ontime"],
            trouble=self.targets["trouble"],
            share=self.targets["share"],
            share_std=self.targets["share_std"],
            seed=np.asarray([k[0] for k in self.keys], np.uint64),
            node=np.asarray([k[1] for k in self.keys], np.uint64),
            seq=np.asarray([k[2] for k in self.keys], np.uint32),
            time_us=np.zeros(len(self.keys), np.int64),
            meta={"experiment": "C", "treatment": treatment, "split": self.split},
        )

    def ids_sha256(self) -> str:
        return _sha_json(self.ids)

    def keys_sha256(self) -> str:
        return _sha_json([list(k) for k in self.keys])


def _sha_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def preprocessing_record(feature_dim: int | None = None) -> dict:
    """The preprocessing every C treatment uses, fixed before fitting: the projection, the
    contract encoding with its fixed scales and the candidate feature assembly. Nothing is
    estimated from data."""
    import oal_engine

    from oal.ranker import model

    return {
        "scheme": PREPROCESS_SCHEME,
        "projection": "oal_policy::ablation::project (oal_engine.project_record), per treatment, "
        "on every stratum, in fitting, validation and inference",
        "encoding": "oal_contract::to_tensors with its fixed column scales "
        "(oal_engine.record_tensors)",
        "layout_digest": oal_engine.schema_digest(),
        "features": "oal.ranker.model.candidate_features",
        "features_code_sha256": hashlib.sha256(
            inspect.getsource(model.candidate_features).encode()
        ).hexdigest(),
        "fitted_statistics": None,
        "fitted_on": "the training split only; no statistic is estimated from any rows",
        "feature_dim": feature_dim,
        "row_weights": "not used: uniform decision bootstraps, unweighted loss",
    }


def fallback_spec(stratum: str, rules: Mapping[str, str]) -> str:
    """The age rule on the judgment stratum, the base rule on every ordinary split stratum."""
    return rules["rstar_age"] if stratum == JUDGMENT_STRATUM else rules["rstar"]


def from_export(export, rules: Mapping[str, str]) -> FitSplit:
    """Join, verify and project one opened export (:class:`oal.program.f_export.Export`)."""
    import oal_engine

    from oal.qwen.dataset import example_id
    from oal.ranker.demonstrations import DemoDataset

    rows = export.rows
    tens = export.tensors
    n = len(rows)
    problems: list[str] = []
    manifest_ids = list(export.example_ids)
    if len(manifest_ids) != n or any(len(v) != n for v in tens.values()):
        raise CorpusRefused(f"{export.split}: rows, tensors and example ids are not aligned")
    numeric = DemoDataset.load(export.numeric_path) if export.numeric_path else None
    if numeric is not None and (
        len(numeric) != n or list(numeric.meta.get("example_ids") or []) != manifest_ids
    ):
        problems.append("the numeric companion is not row-aligned with the export")
    menu = tens["valid"].shape[1]
    views = {t: {k: np.zeros_like(tens[k]) for k in OBS} for t in TREATMENTS}
    fallback = {t: np.zeros(n, np.int16) for t in TREATMENTS}
    forked = np.zeros((n, menu), bool)
    targets = {
        k: np.full((n, menu), np.nan, np.float32)
        for k in ("ontime", "trouble", "share", "share_std")
    }
    violation = np.zeros((n, menu), bool)
    ids, keys, strata = [], [], []
    for i, row in enumerate(rows):
        eid = example_id(row)
        audit = row["fork"]["audit"]
        key = (int(row["parent"]), int(audit["node"]), int(audit["seq"]))
        if eid != manifest_ids[i]:
            problems.append(f"row {i}: example id {eid} is not the manifest's {manifest_ids[i]}")
        if row["decision"] != f"n{key[1]}s{key[2]}":
            problems.append(f"{eid}: decision {row['decision']} is not its native key {key}")
        if (
            numeric is not None
            and (
                int(numeric.seed[i]),
                int(numeric.node[i]),
                int(numeric.seq[i]),
            )
            != key
        ):
            problems.append(f"{eid}: the numeric companion's decision key differs")
        ids.append(eid)
        keys.append(key)
        strata.append(row["stratum"])
        rec = json.dumps(row["local"])
        full = oal_engine.record_tensors(rec)
        for k in OBS:
            if not np.array_equal(np.asarray(full[k]), tens[k][i]):
                problems.append(f"{eid}: stored {k} is not the encoding of the stored record")
                break
        n_menu = len(row["local"]["candidates"])
        valid = [int(x) for x in np.flatnonzero(tens["valid"][i])]
        fork_ids = [int(c["id"]) for c in row["fork"]["candidates"]]
        if valid != list(range(n_menu)) or sorted(fork_ids) != valid:
            problems.append(
                f"{eid}: menu mismatch (record {n_menu} entries, valid {valid}, forked {fork_ids})"
            )
        for c in row["fork"]["candidates"]:
            j = int(c["id"])
            forked[i, j] = True
            targets["ontime"][i, j] = np.mean(c["receipt"])
            targets["trouble"][i, j] = np.mean(c["trouble"])
            targets["share"][i, j] = np.mean(c["share"])
            targets["share_std"][i, j] = np.std(c["share"])
            violation[i, j] = any(bool(v) for v in c["violation"])
        spec = fallback_spec(row["stratum"], rules)
        for t in TREATMENTS:
            proj = oal_engine.project_record(rec, t)
            pt = oal_engine.record_tensors(proj)
            for k in OBS:
                views[t][k][i] = np.asarray(pt[k])
            if not np.array_equal(views[t]["valid"][i], tens["valid"][i]):
                problems.append(f"{eid}: the {t} projection changed the menu")
            choice = int(oal_engine.rule_choice(spec, proj))
            if choice < 0 or choice >= n_menu:
                problems.append(f"{eid}: the {t} fallback {spec} gave no menu entry ({choice})")
            fallback[t][i] = choice
        if int(fallback["full"][i]) != int(row["fork"]["rule_action"]):
            problems.append(
                f"{eid}: the fallback {spec} on the full record chose {int(fallback['full'][i])}, "
                f"F stored r = {row['fork']['rule_action']}"
            )
    if numeric is not None:
        for k in ("ontime", "trouble", "share", "share_std"):
            if not np.array_equal(getattr(numeric, k), targets[k], equal_nan=True):
                problems.append(f"the four-fork means ({k}) differ from F's numeric companion")
        if not np.array_equal(numeric.forked, forked):
            problems.append("the forked candidates differ from F's numeric companion")
    if len(set(ids)) != len(ids) or len(set(keys)) != len(keys):
        problems.append(f"{export.split}: a repeated example id or decision key")
    if problems:
        raise CorpusRefused(f"{export.split}: " + "; ".join(problems[:8]))
    return FitSplit(
        split=export.split,
        ids=ids,
        keys=keys,
        strata=strata,
        views=views,
        fallback=fallback,
        forked=forked,
        targets=targets,
        violation=violation,
        source={
            "rows": n,
            "rows_by_stratum": dict(sorted(Counter(strata).items())),
            "parents": len({k[0] for k in keys}),
        },
    )


def load(
    run_dir: Path,
    rules: Mapping[str, str],
    *,
    production: bool,
    build: dict | None = None,
    eval_namespaces: Sequence[str] = ("judgment_eval",),
) -> tuple[dict[str, FitSplit], dict]:
    """C's two fitting splits from F's frozen corpus at ``run_dir``, verified and projected,
    and the source record the learner lock binds. Only ``train`` and ``dev`` are ever opened.

    Production requires the registered counts (3,584 and 768), all four ordinary strata in both
    splits and no parent shared with C's evaluation namespace; a development rehearsal accepts
    any tier with every other check unchanged."""
    from oal.program import f_corpus as F
    from oal.program import f_export
    from oal.program import seeds as registry

    run_dir = Path(run_dir)
    out: dict[str, FitSplit] = {}
    exports = {}
    for split in f_export.FIT_SPLITS:
        try:
            exports[split] = f_export.open_split(run_dir, split, production=production, build=build)
        except f_export.ExportError as e:
            raise CorpusRefused(f"F's {split} export: {e}") from e
    cfg = F.load_config()
    want = sorted(s["name"] for s in F.ordinary(cfg))
    problems = []
    reg = registry.load()
    for split, ex in exports.items():
        fs = from_export(ex, rules)
        got = sorted(fs.source["rows_by_stratum"])
        if got != want:
            problems.append(f"{split}: strata {got}, not the four ordinary strata {want}")
        if production and len(fs) != REGISTERED[split]:
            problems.append(f"{split}: {len(fs)} decisions, not {REGISTERED[split]}")
        # The actual loader ids against the sealed assignment and the evaluation registry.
        acache: dict = {}
        moved = [k[0] for k in fs.keys if F.assign(cfg, str(k[0]), acache).split != split]
        if moved:
            problems.append(f"{split}: parents {moved[:5]} are not F's {split} assignment")
        if production:
            # By parent seed: no parent outside F's eligible production source (entry 185
            # excludes the stream's prefix) and no descendant of one.
            outside = F.outside_source(cfg, "production", (k[0] for k in fs.keys))
            if outside:
                problems.append(
                    f"{split}: {len(outside)} parents ({', '.join(outside[:5])}) are not in "
                    "F's production source"
                )
        ids = np.asarray(sorted({k[0] for k in fs.keys}), np.uint64)
        for ns in eval_namespaces:
            hit = int(np.isin(ids, registry.expand(reg, ns)).sum())
            if hit:
                problems.append(f"{split}: {hit} parents are in C's evaluation namespace {ns}")
        out[split] = fs
    if problems:
        raise CorpusRefused("; ".join(problems))
    freeze_path = run_dir / "freeze.json"
    doc = exports["train"].freeze
    source = {
        "source": F_CORPUS_SOURCE,
        "path": str(run_dir),
        "freeze_sha256": hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
        "schema": doc.get("schema"),
        "profile": doc.get("profile"),
        "tier": doc.get("tier"),
        "status": doc.get("status"),
        "sealed_commitment": (doc.get("sealed") or {}).get("commitment"),
        "rows_sha256": (doc.get("inputs") or {}).get("rows_sha256"),
        "exports": {
            s: {
                "manifest_sha256": hashlib.sha256(
                    (run_dir / f_export.EXPORTS / s / "manifest.json").read_bytes()
                ).hexdigest(),
                "rows": len(fs),
                "example_ids_sha256": fs.ids_sha256(),
                "decision_keys_sha256": fs.keys_sha256(),
                "rows_by_stratum": fs.source["rows_by_stratum"],
                "parents": fs.source["parents"],
            }
            for s, fs in out.items()
        },
        "production": bool(production),
        "registered": dict(REGISTERED),
    }
    return out, source


def from_judgment_rows(rows: Sequence[Mapping], split: str, rules: Mapping[str, str]) -> FitSplit:
    """The development pilot's private demonstrations (``oal-judgment rows``, four salts) in
    the same form: judgment stratum only, the age rule's projected-record choice as fallback."""
    n = len(rows)
    menu = len(rows[0]["tensors"]["full"]["valid"]) if rows else 4
    views = {}
    for t in TREATMENTS:
        tt = [r["tensors"][t] for r in rows]
        views[t] = {
            "self_job": np.asarray([x["self_job"] for x in tt], np.float32),
            "peers": np.asarray([x["peers"] for x in tt], np.float32),
            "history": np.asarray([x["history"] for x in tt], np.float32),
            "candidates": np.asarray([x["candidates"] for x in tt], np.float32),
            "valid": np.asarray([x["valid"] for x in tt], bool),
        }
    forked = np.zeros((n, menu), bool)
    targets = {
        k: np.full((n, menu), np.nan, np.float32)
        for k in ("ontime", "trouble", "share", "share_std")
    }
    violation = np.zeros((n, menu), bool)
    fallback = {t: np.zeros(n, np.int16) for t in TREATMENTS}
    spec = rules["rstar_age"]
    for i, r in enumerate(rows):
        for k, runs in r["outcomes"].items():
            j = int(k)
            ok = [x for x in runs if "error" not in x]
            if not ok or not views["full"]["valid"][i, j]:
                continue
            forked[i, j] = True
            targets["ontime"][i, j] = np.mean([x["focal_qualifying"] for x in ok])
            targets["trouble"][i, j] = np.mean([x["focal_reserve"] for x in ok])
            sh = [x["share"] for x in ok]
            targets["share"][i, j] = np.mean(sh)
            targets["share_std"][i, j] = np.std(sh)
            violation[i, j] = any(x.get("hard_violations", 0) for x in runs)
        for t in TREATMENTS:
            c = r["rules"][spec if t == "full" else f"{spec}+{t}"]
            fallback[t][i] = _resolve(r, c)
    return FitSplit(
        split=split,
        ids=[f"{int(r['parent'])}:{r['cell']}" for r in rows],
        keys=[(int(r["parent"]), int(r["focal"]["node"]), int(r["focal"]["seq"])) for r in rows],
        strata=[JUDGMENT_STRATUM] * n,
        views=views,
        fallback=fallback,
        forked=forked,
        targets=targets,
        violation=violation,
        source={"rows": n, "rows_by_stratum": {JUDGMENT_STRATUM: n}},
    )


def _resolve(row: Mapping, choice) -> int:
    if choice is None or int(choice) < 0:
        menu = row["focal"]["menu"]
        if "defer" not in menu:
            raise ValueError(f"{row['parent']} {row['cell']}: abstention without a defer entry")
        return menu.index("defer")
    return int(choice)
