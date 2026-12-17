"""Experiment F: the fork-v1/2 label, the keyed sampler and its tiers, the regime mix, the
judgment and hardware strata, a small native corpus run, double assembly, the leakage checks,
the sealed baselines, the rental gates and the freeze. Development seeds only: production
parents appear as ids and their keyed assignment, never generated."""

from __future__ import annotations

import json
import os
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from oal.env import native_available
from oal.program import f_corpus as F
from oal.qwen.dataset import split_of
from oal.ranker.demonstrations import (
    FORK_V1_REVISION,
    SHARE_TIE_TOLERANCE,
    TIE_BREAK,
    candidate_means,
    fork_v1_label,
    validate_fork,
)


def cand(i, share, receipt=(0, 0, 0, 0), trouble=(0, 0, 0, 0), violation=(0, 0, 0, 0), b=0):
    c = {
        "id": i,
        "input_bytes": b,
        "share": list(share),
        "receipt": list(receipt),
        "trouble": list(trouble),
        "violation": list(violation),
    }
    return c | {"mean": candidate_means(c)}


S = (0.5, 0.5, 0.5, 0.5)


@pytest.mark.parametrize(
    ("cands", "rule", "target", "decided_by", "optimal"),
    [
        ([cand(0, S), cand(1, (0.5, 0.5, 0.5, 0.75))], 0, 1, "share", [1]),
        ([cand(0, S), cand(1, S, receipt=(1, 0, 0, 0))], 0, 1, "receipt", [1]),
        ([cand(0, S, trouble=(1, 0, 0, 0)), cand(1, S)], 0, 1, "trouble", [1]),
        # Rule preference inside O comes before bytes (ruling 1).
        ([cand(0, S), cand(1, S, b=5)], 1, 1, "rule", [0, 1]),
        ([cand(0, S, b=5), cand(1, S)], 0, 0, "rule", [0, 1]),
        # r outside O: bytes, then the index.
        ([cand(0, S, b=5), cand(1, S), cand(2, (0, 0, 0, 0))], 2, 1, "input_bytes", [0, 1]),
        ([cand(0, S), cand(1, S), cand(2, (0, 0, 0, 0))], 2, 0, "index", [0, 1]),
        ([cand(0, (1, 1, 1, 1), violation=(0, 1, 0, 0)), cand(1, S)], 0, 1, "violation", [1]),
        ([cand(0, S), cand(1, (0.5, 0.5, 0.5, 0.5 + 1e-12))], 2, 0, "index", [0, 1]),  # tolerance
    ],
)
def test_the_amended_tie_break(cands, rule, target, decided_by, optimal):
    label = fork_v1_label(cands, rule_action=rule)
    assert (label["target"], label["decided_by"], label["optimal"]) == (target, decided_by, optimal)
    assert label["rule_in_optimal"] == (rule in optimal)


def test_the_tie_break_is_one_switchable_constant_and_rule_costs_are_reported():
    assert TIE_BREAK == ("rule", "input_bytes", "index")
    assert FORK_V1_REVISION == "fork-v1/2"
    cands = [cand(0, S), cand(1, S, b=7)]
    new = fork_v1_label(cands, rule_action=1)
    old = fork_v1_label(cands, rule_action=1, tie_break=("input_bytes", "index"))
    assert (new["target"], new["bytes_excess"]) == (1, 7)
    assert (old["target"], old["decided_by"], old["bytes_excess"]) == (0, "input_bytes", 0)


def test_rows_where_every_candidate_violates_are_rejected():
    assert (
        fork_v1_label([cand(0, S, violation=(1, 0, 0, 0)), cand(1, S, violation=(0, 0, 0, 1))])
        is None
    )


def _fork(cands, rule):
    return {
        "revision": FORK_V1_REVISION,
        "salts": [1, 2, 3, 4],
        "tie_tolerance": 1e-9,
        "rule_action": rule,
        "candidates": cands,
        "label": fork_v1_label(cands, rule_action=rule),
    }


def test_validate_fork_recomputes_r_o_label_and_means():
    cands = [cand(0, S), cand(1, S, receipt=(1, 1, 0, 0))]
    fork = _fork(cands, 0)
    assert validate_fork(fork, [0, 1], 1) == []
    assert any("not the fork-v1 label" in e for e in validate_fork(fork, [0, 1], 0))
    assert any("every menu id" in e for e in validate_fork(fork, [0, 1, 2], 1))
    assert any("k_effective = 1" in e for e in validate_fork(fork | {"salts": [1]}, [0, 1], 1))
    assert validate_fork(fork | {"salts": [2, 1, 3, 4]}, [0, 1], 1)  # order is exact
    assert validate_fork(fork | {"rule_action": -1}, [0, 1], 1)  # abstention is no rule choice
    bad = json.loads(json.dumps(fork))
    bad["label"]["optimal"] = [0, 1]
    assert any("recomputed label" in e for e in validate_fork(bad, [0, 1], 1))
    bad = json.loads(json.dumps(fork))
    bad["candidates"][0]["mean"]["share"] = 0.9
    assert any("stored means" in e for e in validate_fork(bad, [0, 1], 1))


# ----------------------------------------------------------------------------
# Configuration, tiers, keyed assignment and the regime mix
# ----------------------------------------------------------------------------


def test_assignment_is_keyed_on_the_parent_only_and_ignores_the_tier():
    cfg = F.load_config()
    a = [F.assign(cfg, str(p)) for p in range(1000, 1200)]
    b = [F.assign(cfg, str(p), {}) for p in range(1000, 1200)]
    assert a == b
    strata = {x.stratum for x in a}
    assert {"A1", "A2", "A3", "hardware"} <= strata
    for x in a:
        if x.kind == "ordinary":
            assert x.split == split_of(x.parent)
        else:
            assert x.split == "holdout-hardware"


@pytest.mark.parametrize(
    ("tier", "rows"),
    [
        ("full", (3584, 768, 768, 512)),
        ("half", (1792, 384, 384, 256)),
        ("quarter", (896, 192, 192, 128)),
    ],
)
def test_the_author_fixed_tiers(tier, rows):
    cfg = F.load_config()
    q = F.quotas(cfg, tier)
    for split, n in zip(("train", "dev", "test"), rows, strict=False):
        per = [v for (s, _), v in q.items() if s == split]
        assert sum(per) == n and len(set(per)) == 1 and len(per) == 4  # four equal strata
    assert sum(v for (s, _), v in q.items() if s.startswith("holdout-")) == rows[3]
    assert F.profile_tier(cfg, "production", None) == "full"
    assert F.profile_tier(cfg, "production", tier) == tier
    with pytest.raises(F.Refused):
        F.profile_tier(cfg, "production", "smoke")  # below quarter is harness only
    assert cfg["profiles"]["production"]["stop"] == 100000  # the index cap


def test_the_regime_mix_is_4_3_1_4_with_equiprobable_cuts_in_every_split():
    cfg = F.load_config()
    ret, cut, by_split = Counter(), Counter(), Counter()
    for p in range(60000):
        a = F.assign(cfg, f"x{p}")
        if a.stratum not in ("A1", "A2", "A3", "hardware"):
            continue
        c, r = a.regime.split("_")
        ret[r] += 1
        cut[c] += 1
        by_split[(a.split, r)] += 1
    n = sum(ret.values())
    for r, w in {"ample": 4, "scarce": 3, "impossible": 1, "uncut": 4}.items():
        assert abs(ret[r] / n - w / 12) < 0.01, (r, ret[r] / n)
    for c in ("c02", "c10", "c30"):
        assert abs(cut[c] / n - 1 / 3) < 0.01
    for split in ("train", "test", "holdout-hardware"):
        tot = sum(v for (s, _), v in by_split.items() if s == split)
        assert abs(by_split[(split, "impossible")] / tot - 1 / 12) < 0.02


def test_the_hardware_family_is_a3_with_only_the_declared_hardware_shift():
    a3 = tomllib.loads((F.REPO / "scenarios/families/prereg-a/prereg-a3.toml").read_text())
    hw = tomllib.loads((F.REPO / "scenarios/families/prereg-f/f-hardware.toml").read_text())
    assert hw["regimes"] == a3["regimes"]
    diff = {k for k in set(a3["base"]) | set(hw["base"]) if a3["base"].get(k) != hw["base"].get(k)}
    assert diff == {
        "cooling_ppm",
        "fleet",
        "island_asset_min",
        "island_asset_max",
        "far_asset_offset",
    }
    assert hw["base"]["island_asset_min"] >= 1000 and hw["base"]["far_asset_offset"] == 1000
    assert hw["base"]["cooling_ppm"]["max"] <= a3["base"]["cooling_ppm"]["min"]
    fleet = tomllib.loads((F.REPO / "experiments/fleet/holdout.toml").read_text())
    assert fleet["population"] == 2000 and [t["name"] for t in fleet["types"]] == ["compute"]


def _config_variant(tmp_path: Path, name: str, old: str, new: str) -> Path:
    text = F.CONFIG.read_text()
    assert text.count(old) == 1, old
    p = tmp_path / name
    p.write_text(text.replace(old, new))
    return p


# Experiment C's eight cells and their section 4 weights (accurate fresh 0.225, inaccurate
# fresh 0.025, stale 0.125), in the generator's canonical order.
SECTION_4_CELLS = [
    ("age2-adv_empty-act_empty", 0.225),
    ("age2-adv_empty-act_busy", 0.025),
    ("age2-adv_busy-act_empty", 0.025),
    ("age2-adv_busy-act_busy", 0.225),
    ("age90-adv_empty-act_empty", 0.125),
    ("age90-adv_empty-act_busy", 0.125),
    ("age90-adv_busy-act_empty", 0.125),
    ("age90-adv_busy-act_busy", 0.125),
]


def test_the_judgment_stratum_waits_for_its_family_and_rule(tmp_path):
    """Unavailable while no family file matches or R*_age is not frozen; with Experiment C's
    family and the frozen R*_age in the tree it is available, decided by R*_age."""
    glob = 'families_glob = "scenarios/families/prereg-c*.toml"'
    p = _config_variant(tmp_path, "a.toml", glob, glob.replace("prereg-c", "no-such-family"))
    j = F.stratum(F.load_config(p), "judgment")
    assert not j["_available"] and "no-such-family" in j["_reason"]
    age = 'rstar_age_file = "frozen/rstar_age.json"'
    p = _config_variant(tmp_path, "b.toml", age, 'rstar_age_file = "frozen/nope.json"')
    j = F.stratum(F.load_config(p), "judgment")
    assert not j["_available"] and "R*_age" in j["_reason"]
    cfg = F.load_config()
    j = F.stratum(cfg, "judgment")
    frozen = json.loads((F.PROGRAM / "frozen/rstar_age.json").read_text())["rstar_age"]
    assert j["_available"] and j["_rule"] == frozen
    assert [f["name"] for f in j["_families"]] == ["prereg-c-judgment"]
    a = next(
        F.assign(cfg, str(p))
        for p in range(1000, 2000)
        if F.assign(cfg, str(p)).stratum == "judgment"
    )
    assert a.available and a.family == "prereg-c-judgment" and a.split == split_of(a.parent)
    assert a.regime in dict(SECTION_4_CELLS)


def test_the_judgment_regimes_are_the_eight_cells_with_the_section_4_weights():
    """The judgment mixture is the protocol's (section 4), not a regime table: one of the eight
    matched cells, a keyed draw of the parent with the cell weights."""
    cfg = F.load_config()
    j = F.stratum(cfg, "judgment")
    doc = tomllib.loads(Path(j["_families"][0]["file"]).read_text())
    assert F.is_judgment(doc) and "regimes" not in doc
    cells = F.judgment_cells(doc)
    assert [c for c, _ in cells] == [c for c, _ in SECTION_4_CELLS]
    assert [w for _, w in cells] == pytest.approx([w for _, w in SECTION_4_CELLS], abs=1e-12)
    # The frozen R*_age refit scored exactly these cells.
    refit = json.loads((F.PROGRAM / "frozen/rstar_age.json").read_text())
    grid = next(iter(refit["comparison"]["grid"].values()))
    assert set(grid["per_cell_mean"]) == set(dict(cells))
    seen, n = Counter(), 0
    for p in range(40000):
        a = F.assign(cfg, f"x{p}")
        if a.stratum == "judgment":
            assert a.regime == F.assign(cfg, f"x{p}", {}).regime  # keyed on the parent only
            seen[a.regime] += 1
            n += 1
    for cell, w in SECTION_4_CELLS:
        assert abs(seen[cell] / n - w) < 0.012, (cell, seen[cell] / n)


def test_the_judgment_stratum_refuses_a_binary_built_for_another_rstar():
    """oal-judgment's construction and continuations are built for one R*; the corpus run
    refuses rather than label with another."""
    _need_native()
    if not F.judgment_binary(F.oal_binary()).exists():
        pytest.skip("oal-judgment not built")
    cfg = F.load_config()
    F.check_judgment_binary(cfg, F.oal_binary())
    cfg["_rules"] = cfg["_rules"] | {"rstar": "greedy_pull"}
    with pytest.raises(F.Refused, match="judgment"):
        F.check_judgment_binary(cfg, F.oal_binary())


def test_the_judgment_stratum_refuses_a_module_built_for_another_rstar(monkeypatch):
    """The judgment parents are built in process by the native module's JudgmentFamily, so the
    module is held to the frozen R* too, and must give oal-judgment's manifest byte for byte."""
    _need_native()
    if not F.judgment_binary(F.oal_binary()).exists():
        pytest.skip("oal-judgment not built")
    cfg = F.load_config()
    F.check_judgment_module(cfg, F.oal_binary())
    (fam,) = F.stratum(cfg, "judgment")["_families"]
    real = F._judgment_family(str(F._repo_path(fam["file"])))
    rstar = cfg["_rules"]["rstar"]

    class Other:
        def __init__(self, edit):
            self.edit = edit

        def manifest(self, cell, parent):
            text = real.manifest(cell, parent)
            edited = self.edit(text)
            assert edited != text
            return edited

    for edit, why in (
        (lambda t: t.replace(f'default = "{rstar}"', 'default = "greedy_pull"'), "another R"),
        (lambda t: t + "\n# another build\n", "not oal-judgment's"),
    ):
        monkeypatch.setattr(F, "_judgment_family", lambda _path, e=edit: Other(e))
        with pytest.raises(F.Refused, match=why):
            F.check_judgment_module(cfg, F.oal_binary())


# ----------------------------------------------------------------------------
# A small native corpus
# ----------------------------------------------------------------------------


def _need_native():
    if not native_available():
        pytest.skip("oal_engine is not built")
    if not F.oal_binary().exists():
        pytest.skip("oal binary not built (set OAL_BIN or CARGO_TARGET_DIR)")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    _need_native()
    out = tmp_path_factory.mktemp("f") / "run"
    cfg = F.load_config()
    info = F.run(cfg, "development", out, jobs=2, max_parents=12, log=lambda *a, **k: None)
    return cfg, out, info


def test_small_native_corpus_run(corpus):
    cfg, out, info = corpus
    rows = F.read_jsonl(out / "rows.jsonl")
    ledger = F.read_jsonl(out / "ledger.jsonl")
    assert rows and info["stats"]["processed"] > 0
    assert info["source"] == "integration" and info["tier"] == "smoke"
    per_parent = Counter()
    for r in rows:
        per_parent[r["parent"]] += 1
        fork = r["fork"]
        assert r["teacher"] == "fork-v1" and fork["salts"] == [1, 2, 3, 4]
        assert fork["revision"] == "fork-v1/2" and fork["rule"] == cfg["_rules"]["rstar"]
        assert r["target"] == fork["label"]["target"]
        menu = [c["id"] for c in r["local"]["candidates"]]
        assert validate_fork(fork, menu, r["target"]) == []
        assert fork["rule_action"] in menu
        assert len(menu) >= 2 and fork["audit"]["role"] in ("D", "E", "F")
        assert fork["audit"]["prefork_all_slots_identical"]
        assert fork["audit"]["join_errors"] == [] and fork["audit"]["candidate_applied"]
        split = fork["audit"]["split"]
        want = 3.0 if split == "train" and fork["decisive"] else 1.0
        assert r["weight"] == want
    assert max(per_parent.values()) <= 4
    idx = [e["index"] for e in ledger if e["kind"] == "parent"]
    assert idx == sorted(idx) and len(idx) == info["parents_considered"]
    # Experiment C's family is in the tree: the judgment stratum takes one row per parent, at
    # E's focal decision.
    assert info["strata"]["judgment"]["available"]
    judgment = [r for r in rows if r["family"] == "prereg-c-judgment"]
    assert judgment and all(per_parent[r["parent"]] == 1 for r in judgment)
    assert all(r["local"]["trigger"] == "release" for r in judgment)
    assert all(r["fork"]["audit"]["role"] == "E" for r in judgment)
    train = sum(r["fork"]["audit"]["split"] == "train" for r in judgment)
    assert info["shortfall"]["train/judgment"]["accepted"] == train


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _no_values(obj, path="") -> list[str]:
    """Released keys that would carry a protected value (ruling C)."""
    banned = {"rows", "accepted", "missing", "shortfall", "value", "statistics", "table",
              "parents_considered", "oversize_rate", "stratum_loss", "detail", "rows_by_split"}  # fmt: skip
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += [f"{path}.{k}"] if k in banned else []
            out += _no_values(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += _no_values(v, f"{path}[{i}]")
    return out


def test_double_assembly_freeze_gates_and_sealed_baselines(corpus):
    from oal.program import f_audit, f_score, f_seal

    cfg, out, _ = corpus
    a = F.assemble(out, out / "x", cfg)
    b = F.assemble(out, out / "y", cfg)
    for k in ("dataset_sha256", "split_sha256", "numeric_sha256", "row_hashes_sha256"):
        assert a[k] == b[k]
    rows_sha = _sha(out / "rows.jsonl")
    ok = f_audit.audit_and_freeze(out, cfg, jobs=2, sample=0.2)
    # Twelve parents cannot exercise every judgment cell and split: check 8 fails, so the audit
    # does not pass, and the corpus rows are untouched (no twin is ever added).
    assert not ok
    assert _sha(out / "rows.jsonl") == rows_sha
    freeze = json.loads((out / "freeze.json").read_text())
    schema = json.loads((F.PROGRAM / "f_freeze.schema.json").read_text())
    assert set(schema["required"]) <= set(freeze)
    for key, sub in schema["properties"].items():
        if isinstance(sub, dict) and "required" in sub:
            assert set(sub["required"]) <= set(freeze[key]), key
    assert freeze["schema"] == schema["properties"]["schema"]["const"] == "oal.f.freeze/3"
    assert freeze["status"] == "development" and freeze["tier"] == "smoke"
    assert freeze["teacher"]["revision"] == "fork-v1/2"
    assert freeze["teacher"]["tie_break"] == ["rule", "input_bytes", "index"]
    integ = freeze["checks"]["integrity"]
    assert integ["regeneration"] and integ["selected_barrier_probe"] and integ["double_assembly"]
    assert integ["tensors_match_rows"]
    leak = freeze["checks"]["leakage"]
    assert sorted(leak, key=int) == [str(i) for i in range(1, 11)]
    assert leak["8"]["status"] == "fail" and any(
        "leakage checks [8]" in r for r in freeze["reasons"]
    )
    assert {v["status"] for k, v in leak.items() if k != "8"} <= {"pass", "not_applicable"}
    # Gates: pass or fail and the fixed threshold only; a development smoke corpus is no-go.
    gates = freeze["rental"]["corpus_gates"]["checks"]
    assert set(gates) >= {"index_decided_share", "largest_action_type_share", "test_decisive"}
    assert not gates["tier"]["pass"] and freeze["rental"]["decision"] == "no-go"
    # Nothing protected is released: no value, count, statistic, shortfall or detail.
    assert _no_values(freeze) == []
    # Every value is in the sealed document, bound by the released commitment.
    sealed = f_seal.read_sealed(out, freeze)
    assert sealed["baselines"] == json.loads(json.dumps(f_score.baseline_table(out)))
    assert sealed["rental_gates"]["checks"]["test_decisive"]["value"] >= 0
    c8 = next(c for c in sealed["leakage"] if c["id"] == 8)["detail"]
    assert c8["scheme"] == "oal.f.check8/1" and c8["rows"] > 0 and c8["c_path"]["passed"]
    assert c8["discrepancies"] == [] and c8["negative_control"]["detected"] == c8["rows"]
    assert c8["pairs"] == {"age": c8["rows"], "advert": c8["rows"], "actual": c8["rows"]}
    assert any("exercised" in r or "splits" in r for r in c8["reasons"])
    # Held-out parents are sealed; parents.json releases the fitting splits only.
    parents = json.loads((out / "parents.json").read_text())["splits"]
    assert set(parents) == {"train", "dev"} and sealed["parents"]["held_out"]
    assert (out / "assembly-a" / "qwen" / "report.json").exists()
    rep = json.loads((out / "assembly-a" / "qwen" / "report.json").read_text())["statistics"]
    assert set(rep["splits"]) == {"train", "dev"} and rep["label_statistics"] == "sealed"
    assert not (out / "audit" / "leakage.json").exists()
    assert f_audit.verify_freeze(out, cfg)
    # The verifier refuses an older schema, and a record whose planned contenders are not the
    # frozen configuration's.
    old = out / "freeze.json"
    keep = old.read_text()
    old.write_text(json.dumps(json.loads(keep) | {"schema": "oal.f.freeze/2"}))
    try:
        assert not f_audit.verify_freeze(out, cfg)
        edited = json.loads(keep)
        edited["model_lock"]["planned_contenders"] = ["c_ranker"]
        old.write_text(json.dumps(edited))
        assert not f_audit.verify_freeze(out, cfg)
    finally:
        old.write_text(keep)


def test_run_and_freeze_records_name_the_first_eligible_index(corpus):
    """run.json and the released freeze record carry the profile's first eligible index
    (index_start) beside its index cap; production's is PRODUCTION_START. The field is optional
    in the schema: records written before it was added lack it."""
    from oal.program import f_audit

    cfg, out, _ = corpus
    prof = cfg["profiles"]["development"]
    run = json.loads((out / "run.json").read_text())
    assert (run["index_start"], run["index_cap"]) == (int(prof["start"]), int(prof["stop"]))
    assert int(cfg["profiles"]["production"]["start"]) == F.PRODUCTION_START == 4096
    if not (out / "freeze.json").exists():
        f_audit.audit_and_freeze(out, cfg, jobs=2, sample=0.2)
    freeze = json.loads((out / "freeze.json").read_text())
    assert (freeze["index_start"], freeze["index_cap"]) == (run["index_start"], run["index_cap"])
    schema = json.loads((F.PROGRAM / "f_freeze.schema.json").read_text())
    assert schema["properties"]["index_start"]["type"] == "integer"
    assert "index_start" not in schema["required"] and "index_cap" in schema["required"]


def _c_learner_lock(crun: Path, fdir: Path, cfg: dict) -> dict:
    """A development learner lock fitted on the corpus's training rows exactly as C fits (its
    views from c_corpus.from_export, two tiny full-view models) and its threshold chosen on the
    development rows by C's own selection; bound to the corpus's freeze."""
    import numpy as np

    from oal.program import c_corpus, c_lock, f_export
    from oal.program import c_judgment as c
    from oal.qwen.dataset import example_id
    from oal.ranker.model import RankerConfig, save_ranker, train_ranker

    rows = F.read_jsonl(fdir / "rows.jsonl")
    with np.load(fdir / "tensors.npz") as z:
        tens = {k: z[k] for k in z.files}
    rules = {"rstar": cfg["_rules"]["rstar"], "rstar_age": cfg["_rules"]["rstar_age"]}
    fit = {}
    for split in ("train", "dev"):
        idx = [i for i, r in enumerate(rows) if r["fork"]["audit"]["split"] == split]
        sub = [rows[i] for i in idx]
        ex = f_export.Export(
            split,
            sub,
            {k: v[idx] for k, v in tens.items()},
            None,
            {"example_ids": [example_id(r) for r in sub]},
            {},
        )
        fit[split] = c_corpus.from_export(ex, rules)
    rcfg = RankerConfig(epochs=3, threads=1)
    models, files = {}, {}
    for s in (2101, 2102):
        ens = train_ranker(fit["train"].dataset("full"), rcfg, s)[0]
        path = crun / "models" / f"ranker_full_s{s}.pt"
        save_ranker(path, ens, rcfg, {"treatment": "full", "seed": s})
        models[s] = ens
        files[f"ranker_full_s{s}"] = {
            "path": f"models/{path.name}",
            "sha256": c_lock.file_sha256(path),
            "weights_sha256": c_lock.weights_sha256(ens),
            "treatment": "full",
            "seed": s,
        }
    table = c.threshold_table(models, fit["dev"], "full")
    triple = min(table, key=lambda t: (t["violations"], -t["mean_share"]))
    freeze = json.loads((fdir / "freeze.json").read_text())
    lock = c_lock.build(
        profile="dev",
        source={
            "source": c_corpus.F_CORPUS_SOURCE,
            "freeze_sha256": c_lock.file_sha256(fdir / "freeze.json"),
            "sealed_commitment": freeze["sealed"]["commitment"],
        },
        training={"train": {"decisions": len(fit["train"])}},
        rules=rules,
        build={},
        learner={"seeds": [2101, 2102]},
        preprocessing=c_corpus.preprocessing_record(int(models[2101].features)),
        models=files,
        thresholds={"full": {k: triple[k] for k in c.TRIPLE_KEYS}},
        tables={"full": table},
        selection_rule=c.SELECTION_RULE,
        check8={"status": "pass"},
    )
    c_lock.write(crun, lock)
    return {"lock": lock, "fit": fit, "models": models, "rules": rules, "triple": triple}


def test_cs_answers_for_the_sealed_examples_are_its_own_choices_and_f_scores_them(
    corpus, tmp_path, capsys
):
    """`c_judgment answers` refuses before F's model lock and anything not locked, opens F only
    through the logged unsealing, writes one answer per sealed example and declared seed, built
    by the projection, tensors and fallback C fits with and decided by C's own decision, and
    `f_score score` scores the file with no missing prediction."""
    import shutil

    import numpy as np

    from oal.env import DecisionBatch
    from oal.program import c_judgment as c
    from oal.program import c_lock, f_audit, f_score, f_seal
    from oal.qwen.dataset import example_id
    from oal.ranker.model import RankerPolicy

    cfg, src, _ = corpus
    if not (src / "freeze.json").exists():
        f_audit.audit_and_freeze(src, cfg, jobs=2, sample=0.2)
    d = tmp_path / "f"
    shutil.copytree(src, d)
    crun = tmp_path / "c"
    crun.mkdir()
    fit = _c_learner_lock(crun, d, cfg)
    out = tmp_path / "answers.jsonl"
    argv = ["answers", str(crun), str(d), "--out", str(out)]
    # Before F's model lock: refused, nothing unsealed.
    assert c.main(argv) == c.EXIT_REFUSED
    assert not out.exists() and not (d / f_seal.UNSEAL_LOG).exists()
    qwen = {
        n: {"status": "withdrawn", "irrevocable": True, "reason": "rehearsal"}
        for n in f_seal.planned_contenders(cfg)
        if n != "c_ranker"
    }
    f_seal.write_lock(d, qwen, cfg=cfg, c_run=crun)
    # A checkpoint that is not the locked one, or another C run, is refused before unsealing.
    model = crun / "models" / "ranker_full_s2102.pt"
    keep = model.read_bytes()
    model.write_bytes(keep + b"\0")
    assert c.main(argv) == c.EXIT_REFUSED
    model.write_bytes(keep)
    other = tmp_path / "c-other"
    shutil.copytree(crun, other)
    lk = json.loads((other / c_lock.LOCK_FILE).read_text())
    (other / c_lock.LOCK_FILE).write_text(json.dumps(lk) + "\n")
    assert c.main(["answers", str(other), str(d), "--out", str(out)]) == c.EXIT_REFUSED
    assert "is not the learner lock F's model lock names" in capsys.readouterr().err
    assert not out.exists() and not (d / f_seal.UNSEAL_LOG).exists()

    capsys.readouterr()
    assert c.main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["sha256"] == f_seal.file_sha256(out) and printed["seeds"] == [2101, 2102]
    assert (out.stat().st_mode & 0o777) == 0o600
    log = F.read_jsonl(d / f_seal.UNSEAL_LOG)
    assert [(e["command"], e["model"]) for e in log] == [("answers", "c_ranker")]
    answers = f_score.read_answers(out)
    rows = F.read_jsonl(d / "rows.jsonl")
    sealed = [
        i
        for i, r in enumerate(rows)
        if r["fork"]["audit"]["split"] == "test"
        or r["fork"]["audit"]["split"].startswith("holdout-")
    ]
    assert sealed and set(answers) == {example_id(rows[i]) for i in sealed}
    assert all(set(v) == {2101, 2102} for v in answers.values())
    # C's own decision, independently: the locked policy on F's stored full-view tensors with
    # the rule F stored as the fallback, gives the same answer for every example and seed.
    with np.load(d / "tensors.npz") as z:
        tens = {k: z[k][sealed] for k in z.files}
    triple = fit["triple"]
    for seed, ens in fit["models"].items():
        keys = np.zeros((len(sealed), 3), np.uint64)
        keys[:, 0] = np.arange(len(sealed))
        fb = np.asarray([rows[i]["fork"]["rule_action"] for i in sealed])
        pol = RankerPolicy(
            ens,
            std_max=triple["std_max"],
            margin_min=triple["margin_min"],
            trouble_max=triple["trouble_max"],
            fallback=c._Precomputed(fb),
        )
        ch = pol.act(DecisionBatch(keys=keys, **{k: tens[k] for k in c.OBS}))
        for j, i in enumerate(sealed):
            want = rows[i]["local"]["candidates"][int(ch[j])]["id"]
            assert answers[example_id(rows[i])][seed] == want
    # The same where the ranker itself chooses (the loosest grid triple, never falling back on
    # disagreement or margin): the answers path equals the policy on the stored tensors.
    loose = (0.10, 0.0, 1.0)
    split_rows = [rows[i] for i in sealed]
    for split in sorted({r["fork"]["audit"]["split"] for r in split_rows}):
        at = [j for j, r in enumerate(split_rows) if r["fork"]["audit"]["split"] == split]
        got = c.split_answers(
            [split_rows[j] for j in at],
            {k: v[at] for k, v in tens.items()},
            split,
            fit["rules"],
            fit["models"],
            loose,
        )
        for seed, ens in fit["models"].items():
            keys = np.zeros((len(at), 3), np.uint64)
            keys[:, 0] = np.arange(len(at))
            fb = np.asarray([split_rows[j]["fork"]["rule_action"] for j in at])
            pol = RankerPolicy(ens, *loose, fallback=c._Precomputed(fb))
            ch, info = pol.act_with_info(
                DecisionBatch(keys=keys, **{k: tens[k][at] for k in c.OBS})
            )
            assert (~info["policy_fallback"]).any()
            want = [split_rows[j]["local"]["candidates"][int(x)]["id"] for j, x in zip(at, ch)]
            assert [a["answer"] for a in got if a["seed"] == seed] == want
    # The same path on the development rows reproduces C's own threshold selection of the locked
    # triple seed by seed (its mean share and fallback rate on those views).
    dev = [i for i, r in enumerate(rows) if r["fork"]["audit"]["split"] == "dev"]
    with np.load(d / "tensors.npz") as z:
        dt = {k: z[k][dev] for k in z.files}
    got = c.split_answers(
        [rows[i] for i in dev],
        dt,
        "dev",
        fit["rules"],
        fit["models"],
        tuple(triple[k] for k in c.TRIPLE_KEYS),
    )

    def four_fork_share(i, a):
        cand = next(x for x in rows[i]["fork"]["candidates"] if x["id"] == a)
        return np.float32(np.mean(cand["share"]))

    for seed in (2101, 2102):
        mine = [a["answer"] for a in got if a["seed"] == seed]
        means = [four_fork_share(i, a) for i, a in zip(dev, mine, strict=True)]
        share = float(np.mean(np.asarray(means, np.float32)))
        assert share == triple["per_seed"][str(seed)]["mean_share"]
    # F scores the file: every (test row, seed) answered, none missing or invalid.
    scored = tmp_path / "score.json"
    rc = f_score.main(
        ["score", str(d), str(out), "--model", "c_ranker", "--unseal", "--out", str(scored)]
    )
    assert rc == 0
    doc = json.loads(scored.read_text())
    assert doc["declared_seeds"] == [2101, 2102]
    assert not any("missing or invalid" in r for r in doc["reasons"])
    # Written once: a second run gives the same bytes; a different file is never overwritten.
    assert c.main(argv) == 0
    out.write_text("{}\n")
    assert c.main(argv) == c.EXIT_REFUSED


def test_answers_are_scored_with_misses_invalid_and_a_deterministic_interval(corpus):
    """f_score scores an answers file later: the teacher's own targets, a missing answer and
    an out-of-menu answer, with the paired parent bootstrap reproducible from its seed."""
    import copy

    from oal.program import f_score

    cfg, out, _ = corpus
    cfg = copy.deepcopy(cfg)
    cfg["scoring"]["draws"] = 2000
    rows = f_score.load_rows(out)
    test = [r for r in rows if r.split == "test"]
    assert test
    oracle = {r.example_id: {0: r.target} for r in rows}
    a = f_score.score_answers(out, oracle, "oracle", cfg)
    b = f_score.score_answers(out, oracle, "oracle", cfg)
    assert a["decisive_test_advantage"] == b["decisive_test_advantage"]
    t = a["table"]["test"]["all"]["oracle"]
    assert t["strict"] == 1.0 and t["set"] == 1.0 and t["missing"] == 0 and t["invalid"] == 0
    assert t["share_regret"] <= a["table"]["test"]["all"]["rule"]["share_regret"] + 1e-12
    assert not any("missing" in x or "regret is higher" in x for x in a["reasons"])
    broken = dict(oracle)
    broken[test[0].example_id] = {0: None}
    broken[test[-1].example_id] = {0: max(test[-1].menu) + 7}
    c = f_score.score_answers(out, broken, "broken", cfg)
    assert not c["better_than_rule_on_decisive_offline_test_choices"]
    assert any("missing or invalid" in x for x in c["reasons"])
    cell = c["table"]["test"]["all"]["broken"]
    assert cell["missing"] > 0 and cell["invalid"] > 0


def test_leakage_checks_catch_tampered_rows(corpus):
    from oal.program import f_audit

    cfg, out, _ = corpus
    rows = F.read_jsonl(out / "rows.jsonl")
    ledger = F.read_jsonl(out / "ledger.jsonl")
    bad = json.loads(json.dumps(rows))
    au = bad[0]["fork"]["audit"]
    au["split"] = "test" if au["split"] != "test" else "train"
    bad[1]["target"] = 7
    bad[2]["fork"]["audit"]["prefork_all_slots_identical"] = False
    checks = {c["id"]: c["status"] for c in f_audit.leakage_checks(out, cfg, bad, ledger)}
    assert checks[1] == "fail"
    assert checks[4] == "fail"
    assert checks[7] == "fail"
    assert checks[9] == "fail"


def test_check_3_is_exact_on_short_seeds_assets_and_unknown_fields(corpus):
    from oal.program import f_audit

    cfg, out, _ = corpus
    rows = F.read_jsonl(out / "rows.jsonl")
    ledger = F.read_jsonl(out / "ledger.jsonl")
    assert all(len(r["parent"]) == 4 for r in rows)  # short integration seeds
    ok = {c["id"]: c for c in f_audit.leakage_checks(out, cfg, rows, ledger)}
    assert ok[3]["status"] == "pass"
    assert ok[3]["detail"]["identifier_kinds_checked"]["parent_seed"] == len(rows)
    for tamper in (
        lambda r: r["local"]["own"].__setitem__("seed", 1),  # a forbidden key
        lambda r: r["local"]["own"].__setitem__("extra", 1),  # a field outside schema 1
        lambda r: r["local"].__setitem__("trigger", f"advert {r['parent']}"),  # a short seed
        lambda r: r["local"]["own"].__setitem__("mode", r["family"]),  # a scenario name
        lambda r: r["local"]["peers"][0].__setitem__("alias", 9),  # not a node-local alias
    ):
        bad = json.loads(json.dumps(rows))
        tamper(bad[0])
        checks = {c["id"]: c["status"] for c in f_audit.leakage_checks(out, cfg, bad, ledger)}
        assert checks[3] == "fail"


def test_check_2_follows_individual_continuations_and_check_9_weights(corpus):
    from oal.program import f_audit

    cfg, out, _ = corpus
    rows = F.read_jsonl(out / "rows.jsonl")
    ledger = F.read_jsonl(out / "ledger.jsonl")
    dec = [e for e in ledger if e["kind"] == "decision"]
    other = next(e for e in dec if e["split"] != dec[0]["split"])
    bad_ledger = json.loads(json.dumps(ledger))
    target = next(e for e in bad_ledger if e.get("example_id") == other["example_id"])
    target["audit"]["continuation_digests"][0][0] = dec[0]["audit"]["continuation_digests"][0][1]
    checks = {c["id"]: c["status"] for c in f_audit.leakage_checks(out, cfg, rows, bad_ledger)}
    assert checks[2] == "fail"
    bad = json.loads(json.dumps(rows))
    held = next(r for r in bad if r["fork"]["audit"]["split"] != "train")
    held["weight"] = 3.0
    checks = {c["id"]: c["status"] for c in f_audit.leakage_checks(out, cfg, bad, ledger)}
    assert checks[9] == "fail" and checks[4] == "fail"


def _audit_task(cfg: dict, out: Path, rows: list[dict], parent: str) -> dict:
    """The task the audit's regeneration builds for one parent (f_audit.regenerate)."""
    info = json.loads((out / "run.json").read_text())
    r0 = next(r for r in rows if r["parent"] == parent)
    return {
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
        "index": r0["fork"]["audit"]["parent_index"],
        "seed": int(parent),
    } | F.stratum_task(cfg, F.assign(cfg, parent, {}))


def _one_parent_per_stratum(rows: list[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in sorted(rows, key=lambda r: int(r["parent"])):
        out.setdefault(r["stratum"], r["parent"])
    return out


def test_check_1_expands_the_registry_streams_through_their_definition(corpus, monkeypatch):
    """Check 1 finds a corpus parent shared with another namespace or stream by expanding the
    registry through the stream functions themselves (oal.env), so a parent drawn from a
    changed stream definition is still found; nothing keeps a copy of the definition."""
    import numpy as np

    import oal.env as E
    from oal.mock_env import keyed_u64
    from oal.program import f_audit
    from oal.program import seeds as seedreg

    cfg, out, _ = corpus
    rows = F.read_jsonl(out / "rows.jsonl")
    ledger = F.read_jsonl(out / "ledger.jsonl")
    real = seedreg.load()

    def registry():  # the registered ranges, a stream of an unregistered trainer seed and a
        # far range, for this test only (the registered streams are left out for speed)
        reg = json.loads(json.dumps(real))
        reg["stream"] = []
        reg["stream"].append(
            {
                "name": "test_stream",
                "function": "derive_seeds",
                "trainer_seeds": [3999],
                "max_waves": 40,
                "episodes_per_wave": 16,
            }
        )
        reg.setdefault("namespace", []).append(
            {"name": "test_range", "start": 2_000_000, "stop": 2_000_010}
        )
        return reg

    monkeypatch.setattr(seedreg, "load", registry)

    def check1(extra: list[int]) -> dict:
        led = ledger + [
            {"kind": "parent", "parent": str(p), "split": "train", "status": "processed"}
            for p in extra
        ]
        (c,) = [c for c in f_audit.leakage_checks(out, cfg, rows, led) if c["id"] == 1]
        return c

    assert check1([])["status"] == "pass"
    c = check1([int(E.derive_seeds(3999, 17, 16)[5])])
    assert c["status"] == "fail" and "test_stream" in c["detail"]["overlap_with_namespaces"]
    c = check1([2_000_005])
    assert c["status"] == "fail" and "test_range" in c["detail"]["overlap_with_namespaces"]

    def changed(seed, wave, n):  # the stream's definition changes (another key)
        return np.array(
            [keyed_u64(0x7472616F, seed, wave, i) | E.TRAIN_SEED_BIT for i in range(n)],
            np.uint64,
        )

    monkeypatch.setattr(E, "derive_seeds", changed)
    c = check1([int(changed(3999, 17, 16)[5])])
    assert c["status"] == "fail" and "test_stream" in c["detail"]["overlap_with_namespaces"]


def test_the_perturbation_check_encodes_an_independent_copy(corpus, monkeypatch):
    """The perturbed row shares no object with the original: an encoder that keeps state on
    the record object it is given (here a memo keyed by the record's identity, standing in
    for any cache or in-place write) must still expose a prompt that depends on metadata."""
    import copy
    import dataclasses

    import oal.qwen.train_lora as TL
    from oal.program import f_audit

    _, out, _ = corpus
    row = copy.deepcopy(F.read_jsonl(out / "rows.jsonl")[0])
    assert f_audit.perturbation_problems(row) is None
    real = TL.encode_row
    memo: dict[int, int] = {}

    def memo_encode(tok, r, c):
        hint = memo.setdefault(id(r["local"]), r["target"])
        e = real(tok, r, c)
        return dataclasses.replace(e, input_ids=(hint, *e.input_ids))

    monkeypatch.setattr(TL, "encode_row", memo_encode)
    assert f_audit.perturbation_problems(row) is not None


def test_regeneration_runs_apart_from_the_auditors_process(corpus, monkeypatch):
    """The keyed regeneration runs every task in a fresh spawned worker, at any job count and
    sample size: a generator changed in the auditor's own process (state, caches, a patched
    function) cannot reach the regenerated rows."""
    from oal.program import f_audit

    cfg, out, _ = corpus
    rows = F.read_jsonl(out / "rows.jsonl")
    real = F._process_parent

    def tampered(task):
        res = real(task)
        for r in res["rows"]:
            menu = [c["id"] for c in r["row"]["local"]["candidates"]]
            r["row"]["target"] = next(i for i in menu if i != r["row"]["target"])
        return res

    monkeypatch.setattr(F, "_process_parent", tampered)
    res = f_audit.regenerate(out, cfg, rows, 0.05, jobs=1)
    assert res["rows_compared"] > 0 and res["mismatches"] == [] and res["passed"]


def test_the_selected_barrier_probe_reads_parents_apart_from_the_generator(corpus, monkeypatch):
    """The probe reads each parent through the binaries and the manifest text, restores and
    reseeds one slot at a time and steps the salt-0 continuation in Python: none of the
    generator's in-process episodes, batched restores or native continuations."""
    import oal.env as E
    from oal.program import f_audit

    cfg, out, _ = corpus
    rows = F.read_jsonl(out / "rows.jsonl")

    def forbidden(*_a, **_k):
        raise AssertionError("the probe used a generator fast path")

    for name in ("_generate_episode", "_split_families", "_judgment_family"):
        monkeypatch.setattr(F, name, forbidden)
    for name in ("restore_many", "run_to_end_with_rule"):
        monkeypatch.setattr(E.NativeEnv, name, forbidden, raising=False)
    for parent in _one_parent_per_stratum(rows).values():
        rs = [r for r in rows if r["parent"] == parent]
        barriers = sorted({r["fork"]["audit"]["barrier"] for r in rs})
        keys = [(r["fork"]["audit"]["node"], r["fork"]["audit"]["seq"]) for r in rs]
        probe = f_audit.selected_barrier_probe(_audit_task(cfg, out, rows, parent), barriers, keys)
        assert probe["swap_identical"] and probe["salt0_identity"], parent
        assert probe["scenario_name_invariant"] and probe["rows"] > 0, parent


def _wrong_run_to_end(monkeypatch):
    """A multi-slot continuation that runs another rule (the bug class of a rule instance
    shared across slots): single-slot engines are spared, as the behaviour replay is."""
    import oal.env as E

    def bad(self, rule):
        other = "greedy_pull" if self.num_episodes > 1 else rule
        return self._inner.run_to_end_with_rule(other)

    monkeypatch.setattr(E.NativeEnv, "run_to_end_with_rule", bad, raising=False)


def _wrong_restore_many(monkeypatch):
    """Batched restores that re-key every slot with the next salt (a reseed-order bug)."""
    import oal.env as E

    def bad(self, blobs, plan):
        return self._inner.restore_many(blobs, [(j, fi, int(s) + 1) for j, fi, s in plan])

    monkeypatch.setattr(E.NativeEnv, "restore_many", bad, raising=False)


def _wrong_fork_outcomes(monkeypatch):
    """Native fork outcomes read back under the neighbouring slot (a slot-to-focal bug)."""
    import oal.env as E

    def bad(self, keys):
        rows = list(self._inner.fork_outcomes(keys))
        n = len(rows)
        return [(rows[(j + 1) % n][0], *rows[j][1:]) for j in range(n)]

    monkeypatch.setattr(E.NativeEnv, "fork_outcomes", bad, raising=False)


def _wrong_episode(monkeypatch):
    """An in-process episode built for the wrong parent."""
    real = F._generate_episode

    def bad(binary, family_file, family, regime, seed, rule):
        return real(binary, family_file, family, regime, seed + 1, rule)

    monkeypatch.setattr(F, "_generate_episode", bad)


@pytest.mark.parametrize(
    "mutate", [_wrong_run_to_end, _wrong_restore_many, _wrong_fork_outcomes, _wrong_episode]
)
def test_the_regeneration_catches_a_wrong_generator_fast_path(corpus, monkeypatch, mutate):
    """The audit's regeneration task runs the reference path, which shares none of
    the generator's fast paths. With a fast path made wrong in the very process that runs both
    (so the generator and the regeneration see the same defect), the generator's rows change,
    the regeneration still reproduces the correct stored rows, and the comparison reports the
    generator's rows as mismatches."""
    from oal.program import f_audit

    cfg, out, _ = corpus
    rows = F.read_jsonl(out / "rows.jsonl")
    mutate(monkeypatch)
    # The first parent (in index order) whose rows the defect changes.
    for parent in sorted({r["parent"] for r in rows}, key=int):
        stored = [r for r in rows if r["parent"] == parent]
        task = _audit_task(cfg, out, rows, parent)
        wrong = [r["row"] for r in F._process_parent(task)["rows"]]
        if f_audit.regen_mismatches(stored, wrong):
            break
    else:
        pytest.fail("the mutation must change the generator's rows of some parent")
    regen = f_audit._regen_task(task)
    assert f_audit.regen_mismatches(stored, regen["rows"]) == []
    assert f_audit.regen_mismatches(wrong, regen["rows"])
    assert regen["probe"]["swap_identical"] and regen["probe"]["salt0_identity"]


def test_the_reference_path_uses_no_generator_fast_path(corpus, monkeypatch):
    """The regeneration's reference rows come from the binaries' text manifests, one restored
    slot per continuation and Python stepping: every fast path forbidden, they still equal the
    stored rows on a parent of every stratum."""
    import oal.env as E
    from oal.program import f_audit

    cfg, out, _ = corpus
    rows = F.read_jsonl(out / "rows.jsonl")

    def forbidden(*_a, **_k):
        raise AssertionError("the reference path used a generator fast path")

    for name in ("_generate_episode", "_split_families", "_judgment_family", "_process_parent"):
        monkeypatch.setattr(F, name, forbidden)
    for name in ("restore_many", "run_to_end_with_rule", "fork_outcomes"):
        monkeypatch.setattr(E.NativeEnv, name, forbidden, raising=False)
    for parent in _one_parent_per_stratum(rows).values():
        stored = [r for r in rows if r["parent"] == parent]
        ref = f_audit.reference_parent(_audit_task(cfg, out, rows, parent))
        assert f_audit.regen_mismatches(stored, ref["rows"]) == [], parent


class _InProcess:
    """The generator's worker pool run in this process, so a defect patched in here reaches
    the generator (the regeneration's own pool still spawns fresh workers)."""

    def __init__(self, max_workers=None, mp_context=None, initializer=None):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args):
        from concurrent.futures import Future

        fut = Future()
        fut.set_result(fn(*args))
        return fut


def _rejecting_fork_outcomes(monkeypatch):
    """A fork fast-path defect that only rejects: every continuation of a decision with exactly
    three candidates reads back as violating, so those decisions become
    `all_candidates_violate` and some parents give no row; every row that remains is
    correct."""
    import oal.env as E

    def bad(self, keys):
        rows = list(self._inner.fork_outcomes(keys))
        per = Counter(map(tuple, keys))
        return [
            (ep, share, 1 if per[tuple(keys[ep])] == 3 * 4 else viol, dig, lbl)
            for ep, share, viol, dig, lbl in rows
        ]

    monkeypatch.setattr(E.NativeEnv, "fork_outcomes", bad, raising=False)


def test_the_regeneration_catches_a_defect_that_only_rejects(corpus, tmp_path, monkeypatch):
    """A defect that only rejects decisions leaves every stored row correct, so comparing the
    accepted rows alone passes it. The regeneration compares everything the generator decided
    for its sample (every selected decision's entry, status and reason, and parents with no
    row), drawn from every parent considered: it reports the rejections."""
    from oal.program import f_audit

    cfg, clean, _ = corpus
    out = tmp_path / "run"
    with monkeypatch.context() as m:
        _rejecting_fork_outcomes(m)
        m.setattr(F, "ProcessPoolExecutor", _InProcess)
        F.run(cfg, "development", out, jobs=2, max_parents=12, log=lambda *a, **k: None)
    ledger = F.read_jsonl(out / "ledger.jsonl")
    status = Counter(e["status"] for e in ledger if e["kind"] == "decision")
    assert status["all_candidates_violate"] > 0
    rows = F.read_jsonl(out / "rows.jsonl")
    clean_rows = {f_audit.F._canon(r) for r in F.read_jsonl(clean / "rows.jsonl")}
    # Every stored row is still a correct row: the old comparison had nothing to report.
    assert rows and all(F._canon(r) in clean_rows for r in rows)
    with_rows = {r["parent"] for r in rows}
    assert len(with_rows) < 12  # some parents gave no row at all
    res = f_audit.regenerate(out, cfg, rows, 1.0, jobs=2)
    assert not res["passed"]
    rejected = {e["example_id"] for e in ledger if e["status"] == "all_candidates_violate"}
    flagged = {k for k, what in res["mismatches"] if what == "status"}
    assert flagged == rejected
    assert set(res["parents"]) - with_rows  # parents with no row were drawn and compared
    assert res["rows_compared"] == len(rows) and res["ledger_problems"] == []
    # The clean generation passes the same comparison.
    clean_res = f_audit.regenerate(clean, cfg, F.read_jsonl(clean / "rows.jsonl"), 1.0, jobs=2)
    assert clean_res["passed"] and clean_res["mismatches"] == [], clean_res["mismatches"][:5]
    assert clean_res["decisions_compared"] == sum(
        1 for e in F.read_jsonl(clean / "ledger.jsonl") if e["kind"] == "decision"
    )
    assert clean_res["rule"] == f_audit.REGEN_RULE and clean_res["scheme"] == "oal.f.regen/2"


def test_the_regeneration_sample_draws_from_every_parent_considered():
    """The sample is fixed by the parent's hash over every parent considered, whatever the
    generator decided: rejected parents and parents with no row are drawn as often as any, and
    the prefix grows only until it holds its share of processed parents and a parent with a
    row."""
    from oal.program import f_audit

    considered = [str(p) for p in range(1000, 1400)]
    order = sorted(considered, key=lambda p: F.keyed_u64(f_audit.REGEN_SCHEME, p))
    # Every parent processed and with rows: exactly the first round(1%) of the keyed order.
    every = set(considered)
    assert f_audit.regen_sample(considered, every, every, 0.01) == order[:4]
    # No row in the first four: the prefix extends to the first parent with a row.
    none_rows = set(considered) - set(order[:4])
    assert f_audit.regen_sample(considered, every, none_rows, 0.01) == order[:5]
    # Few processed parents: the prefix extends in keyed order until it holds its share.
    processed = set(order[100:])
    got = f_audit.regen_sample(considered, processed, processed, 0.01)
    assert got == order[: 100 + 3]
    assert len(set(got) - processed) == 100  # parents the generator never processed are drawn
    # A different fraction or population keeps the hash order.
    half = set(considered[::2])
    assert (
        f_audit.regen_sample(considered[::2], half, half, 0.02)
        == [p for p in order if p in half][:4]
    )


def test_the_ledger_replay_checks_the_order_in_which_quotas_closed(corpus, monkeypatch):
    """The bookkeeping the generator did without the engine is replayed over the whole
    ledger: the parents considered and their assignment, which quota was full when, repeated
    states, and the accepted decisions against rows.jsonl."""
    import copy

    from oal.program import f_audit

    cfg, out, _ = corpus
    info = json.loads((out / "run.json").read_text())
    rows = F.read_jsonl(out / "rows.jsonl")
    ledger = F.read_jsonl(out / "ledger.jsonl")
    clean = f_audit.ledger_replay(out, cfg, info, ledger, rows)
    assert clean["problems"] == [] and len(clean["considered"]) == 12

    def problems(edit, rows=rows, info=info):
        led = copy.deepcopy(ledger)
        edit(led)
        return f_audit.ledger_replay(out, cfg, info, led, rows)["problems"]

    ok = [i for i, e in enumerate(ledger) if e["status"] == "ok"]
    first_parent = next(i for i, e in enumerate(ledger) if e["kind"] == "parent")

    def set_status(i, st):
        return lambda led: led[i].update(status=st)

    # An acceptable decision marked as a full quota or a repeated state, an accepted one
    # dropped, a parent skipped, a parent's assignment changed, a parent dropped.
    assert any("expected ok" in p for p in problems(set_status(ok[0], "quota_full")))
    assert any("expected ok" in p for p in problems(set_status(ok[0], "duplicate_state")))
    assert any("rows.jsonl" in p for p in problems(set_status(ok[0], "oversize")))
    assert any("expected" in p for p in problems(set_status(first_parent, "quota_full_parent")))
    assert any("assignment" in p for p in problems(lambda led: led[first_parent].update(
        regime="c99_other")))  # fmt: skip
    assert any("source parent" in p for p in problems(lambda led: led.pop(first_parent)))
    # The quotas: with every cell already full, the first parent should not have been processed
    # and nothing should have been considered after it.
    real = F.quotas
    monkeypatch.setattr(F, "quotas", lambda c, t: dict.fromkeys(real(c, t), 0))
    got = f_audit.ledger_replay(out, cfg, info, ledger, rows)["problems"]
    assert any("after every open quota closed" in p for p in got)


# ----------------------------------------------------------------------------
# The production source: indices 4,096 to 99,999 (entry 185), on fabricated ledgers that carry
# ids and their keyed assignment only (no production parent is generated)
# ----------------------------------------------------------------------------


def test_production_starts_at_4096_and_any_other_start_or_stop_is_refused(tmp_path, capsys):
    """The production profile is the registered demonstration stream from index 4,096, the
    prefix entry 185 excludes, to the registered cap; the configuration with any other start,
    or another stop, is refused before anything runs. The development profile keeps its own
    range."""
    from oal.env import demo_seeds

    cfg = F.load_config()
    prod, dev = cfg["profiles"]["production"], cfg["profiles"]["development"]
    assert (prod["stream"], prod["start"], prod["stop"]) == ("demonstrations", 4096, 100000)
    assert F.PRODUCTION_START == 4096 and F.stream_range_problem(prod) is None
    assert (dev["namespace"], dev["start"], dev["stop"]) == ("integration", 1000, 2000)
    src = F.source_parents(cfg, "production")
    assert src[0] == (4096, int(demo_seeds([4096])[0]))
    assert src[-1] == (99999, int(demo_seeds([99999])[0]))
    assert len(src) == 95904
    assert F.source_parents(cfg, "development") == [(i, i) for i in range(1000, 2000)]
    for i, (start, stop, why) in enumerate(
        [
            (0, 100000, "starts at index 0, not 4096"),
            (4095, 100000, "starts at index 4095"),
            (4097, 100000, "starts at index 4097"),
            (4096, 100001, "not at the registered index cap 100000"),
            (4096, 99999, "not at the registered index cap 100000"),
        ]
    ):
        path = _config_variant(
            tmp_path,
            f"range{i}.toml",
            "start = 4096\nstop = 100000\n",
            f"start = {start}\nstop = {stop}\n",
        )
        with pytest.raises(ValueError, match=why):
            F.load_config(path)
        out = tmp_path / f"run{i}"
        rc = F.main(["run", "--profile", "production", "--config", str(path), "--out", str(out)])
        assert rc == 2 and why in capsys.readouterr().err
        assert not out.exists()


def _production_ledger(cfg: dict, d: Path, n: int) -> tuple[Path, dict, list[dict]]:
    """A run directory and a ledger of the first `n` production source parents, as the
    generator records a parent the binaries reject (or a stratum that is unavailable): ids and
    their keyed assignment only, so the replay needs no engine and no parent is generated."""
    d.mkdir(parents=True)
    (d / F.GENERATION).write_text(json.dumps({"binding": {"max_parents": n}}))
    (d / F.RUN_SEALED).write_text(json.dumps({"parents_considered": n}))
    ledger = []
    for index, seed in F.source_parents(cfg, "production")[:n]:
        a = F.assign(cfg, str(seed))
        e = {"kind": "parent", "index": index, "parent": str(seed), "split": a.split}
        e["stratum"] = a.stratum
        if a.available:
            e |= {"family": a.family, "regime": a.regime, "status": "generator_rejected"}
        else:
            e["status"] = "stratum_unavailable"
        ledger.append(e)
    strata = {s["name"]: {"available": s["_available"]} for s in cfg["strata"]}
    return d, {"profile": "production", "tier": "full", "strata": strata}, ledger


def _entry(cfg: dict, index: int, seed: int | None = None) -> dict:
    from oal.env import demo_seeds

    seed = int(demo_seeds([index])[0]) if seed is None else seed
    a = F.assign(cfg, str(seed))
    return {
        "kind": "parent",
        "index": index,
        "parent": str(seed),
        "split": a.split,
        "stratum": a.stratum,
        "family": a.family,
        "regime": a.regime,
        "status": "generator_rejected" if a.available else "stratum_unavailable",
    }


def test_the_ledger_replay_refuses_prefix_renumbered_skipped_and_out_of_range_parents(tmp_path):
    """The audit replays the ledger against the production source by absolute index: the first
    entry is index 4,096, and an entry below it (a parent of the excluded prefix), past the
    last index 99,999, renumbered (its index names another parent) or after a skipped eligible
    parent is refused, as is a decision whose row claims another parent index."""
    import copy

    from oal.program import f_audit

    cfg = F.load_config()
    run, info, ledger = _production_ledger(cfg, tmp_path / "run", 8)
    assert ledger[0]["index"] == 4096
    assert f_audit.ledger_replay(run, cfg, info, ledger, [])["problems"] == []

    def problems(edit) -> list[str]:
        led = copy.deepcopy(ledger)
        edit(led)
        return f_audit.ledger_replay(run, cfg, info, led, [])["problems"]

    def has(got: list[str], words: str) -> bool:
        return any(words in p for p in got)

    from oal.env import demo_seeds

    old = int(demo_seeds([4095])[0])  # the last parent of the excluded prefix
    assert problems(lambda led: led.__setitem__(0, _entry(cfg, 4096))) == []  # the control
    # A parent of the excluded prefix, at its own index (or index 0's), or renumbered into the
    # first eligible index.
    assert has(problems(lambda led: led.__setitem__(0, _entry(cfg, 4095))), "lies below")
    assert has(problems(lambda led: led.__setitem__(0, _entry(cfg, 0))), "lies below")
    assert has(problems(lambda led: led.__setitem__(0, _entry(cfg, 4096, seed=old))), "renumbered")
    # Renumbered: the parent seed kept, its index moved.
    assert has(problems(lambda led: led[0].update(index=4097)), "renumbered")
    # A skipped eligible parent.
    assert has(problems(lambda led: led.pop(1)), "skipped or repeated")
    # Past the stream's last index.
    assert has(problems(lambda led: led.append(_entry(cfg, 100000))), "lies beyond")
    # A decision whose row carries another parent index (a descendant renumbered).
    led = copy.deepcopy(ledger)
    j = next(i for i, e in enumerate(led) if e["status"] == "generator_rejected")
    led[j]["status"] = "processed"
    dec = {"kind": "decision", "index": led[j]["index"], "parent": led[j]["parent"]}
    dec |= {"example_id": "x", "status": "oversize", "audit": {"parent_index": led[j]["index"]}}
    led.insert(j + 1, dec)
    assert f_audit.ledger_replay(run, cfg, info, led, [])["problems"] == []
    led[j + 1]["audit"]["parent_index"] = 4095
    got = f_audit.ledger_replay(run, cfg, info, led, [])["problems"]
    assert has(got, "its row's parent index is not its parent's")


def test_the_last_production_index_is_replayed_and_nothing_past_it(tmp_path):
    """A ledger that considers every eligible parent ends at index 99,999 and is accepted; one
    more entry past the cap is refused, with no extension past it."""
    from oal.program import f_audit

    cfg = F.load_config()
    n = len(F.source_parents(cfg, "production"))
    run, info, ledger = _production_ledger(cfg, tmp_path / "run", n)
    assert (ledger[0]["index"], ledger[-1]["index"]) == (4096, 99999)
    assert f_audit.ledger_replay(run, cfg, info, ledger, [])["problems"] == []
    got = f_audit.ledger_replay(run, cfg, info, [*ledger, _entry(cfg, 100000)], [])["problems"]
    assert any("lies beyond the source's last index 99999" in p for p in got)


def test_no_descendant_of_an_excluded_parent_enters_joined_by_parent_seed(tmp_path, monkeypatch):
    """Check 1 joins every parent of the ledger and of every row (and so every descendant) to
    the profile's eligible source by its seed (`f_corpus.outside_source`, which C's loader
    uses too): a parent of the excluded prefix is in the registered stream, so only this join
    refuses it, whatever index or position it claims."""
    from oal.env import demo_seeds
    from oal.program import f_audit
    from oal.program import seeds as seedreg

    cfg = F.load_config()
    old, first, last, past = (int(s) for s in demo_seeds([4095, 4096, 99999, 100000]))
    got = F.outside_source(cfg, "production", [str(first), last, old, 1500, past])
    assert got == sorted([str(old), "1500", str(past)], key=lambda p: (len(p), p))
    assert F.outside_source(cfg, "development", ["1000", "1999", str(first)]) == [str(first)]

    real = seedreg.load()

    def registry():  # the registered demonstration stream only (the RL stream left out for speed)
        reg = json.loads(json.dumps(real))
        reg["stream"] = [s for s in reg["stream"] if s["name"] == "demonstrations"]
        return reg

    monkeypatch.setattr(seedreg, "load", registry)
    run, _, ledger = _production_ledger(cfg, tmp_path / "run", 3)
    (run / "run.json").write_text(json.dumps({"profile": "production", "source": "demonstrations"}))

    def check1(led: list[dict], rows: list[dict]) -> dict:
        (c,) = [c for c in f_audit.leakage_checks(run, cfg, rows, led) if c["id"] == 1]
        return c

    assert check1(ledger, [])["status"] == "pass"
    # The excluded parent's entry claims the first eligible index: refused by its seed.
    c = check1([_entry(cfg, 4096, seed=old), *ledger[1:]], [])
    assert c["status"] == "fail" and c["detail"]["parents_outside_profile_source"] == [str(old)]
    assert c["detail"]["all_parents_in_source_namespace"] is True  # the registry alone passes it


def test_rows_and_the_ledger_do_not_depend_on_the_checkout_path(corpus, tmp_path, monkeypatch):
    """The same parent generated from a second copy of the tree at another path: the manifest
    texts differ only in the absolute fleet path, while the physics digest (stored in every split
    row), the in-process episode's digest and the ledger's manifest hash are the same."""
    import shutil

    cfg, out, _ = corpus
    copy = tmp_path / "elsewhere" / "checkout"
    copy.mkdir(parents=True)
    shutil.copy2(F.REPO / "Cargo.toml", copy / "Cargo.toml")
    shutil.copytree(F.REPO / "scenarios", copy / "scenarios")
    shutil.copytree(F.REPO / "experiments" / "fleet", copy / "experiments" / "fleet",
                    ignore=shutil.ignore_patterns("target", "*.csv", "src", "tests"))  # fmt: skip
    rows = F.read_jsonl(out / "rows.jsonl")
    ledger = {e["parent"]: e for e in F.read_jsonl(out / "ledger.jsonl") if e["kind"] == "parent"}
    for stratum in ("A1", "hardware"):
        parent = next(r["parent"] for r in rows if r["stratum"] == stratum)
        t = _audit_task(cfg, out, rows, parent)
        family_file = Path(t["family_file"])
        moved = copy / family_file.relative_to(F.REPO)
        args = (t["family"], t["regime"], t["seed"])
        here = F.generate_manifest(Path(t["oal_bin"]), str(family_file), *args)
        monkeypatch.setenv("OAL_REPO", str(copy))
        there = F.generate_manifest(Path(t["oal_bin"]), str(moved), *args)
        # The copy may itself lie inside this checkout (the gate's default temporary directory).
        assert here != there and str(copy) in there
        assert str(F.REPO) not in there.replace(str(copy), "")
        d_there = str(F.factory_for(there, t["rule"], 1)(1).physics_digest)
        monkeypatch.setenv("OAL_REPO", str(F.REPO))
        d_here = str(F.factory_for(here, t["rule"], 1)(1).physics_digest)
        assert d_here == d_there, stratum
        stored = {r["fork"]["audit"]["physics_digest"] for r in rows if r["parent"] == parent}
        assert stored == {d_here}, stratum
        # The ledger hashes the text with the fleet written relative to scenarios/.
        portable = F.portable_manifest(here)
        assert str(F.REPO) not in portable and 'fleet = "../experiments/fleet/' in portable
        assert ledger[parent]["manifest_sha256"] == F._sha(portable)
    assert F.portable_manifest('fleet = "/elsewhere/x.toml"\n') == 'fleet = "/elsewhere/x.toml"\n'


def test_in_process_episodes_match_the_generator_binaries(corpus):
    """The generator's in-process episodes are the binaries' manifests: the same text, role
    assets, focal job and physics, on one parent of every stratum in the corpus."""
    cfg, out, _ = corpus
    rows = F.read_jsonl(out / "rows.jsonl")
    for parent in _one_parent_per_stratum(rows).values():
        t = _audit_task(cfg, out, rows, parent)
        args = (Path(t["oal_bin"]), t["family_file"], t["family"], t["regime"], t["seed"])
        text = F.generate_manifest(*args)
        src, ep_text, assets, ep = F._generate_episode(*args, t["rule"])
        assert ep is not None, "the native module has no in-process generator"
        assert ep_text == text, parent
        assert dict(assets) == F.role_assets(text), parent
        focal = t.get("focal")
        assert F._resolve_focal_from_ep(focal, ep, ep_text) == F.resolve_focal(focal, text)
        a = F.factory_for(src, t["rule"], 1)(1)
        b = F.factory_for(text, t["rule"], 1)(1)
        assert str(a.physics_digest) == str(b.physics_digest), parent


def test_the_judgment_stratum_labels_experiment_cs_focal_decision(tmp_path):
    """One decision per judgment parent: E's decision on the focal job at its release (T =
    decision_s), on the four-way menu, decided by R*_age in behaviour and as r, R* elsewhere.
    Its fork-v1 continuations score what oal-judgment scores for the same parent and cell."""
    import subprocess

    _need_native()
    jb = F.judgment_binary(F.oal_binary())
    if not jb.exists():
        pytest.skip("oal-judgment not built")
    cfg = F.load_config()
    st = F.stratum(cfg, "judgment")
    family = st["_families"][0]["file"]
    fam = tomllib.loads(Path(family).read_text())
    parents = [p for p in range(1000, 1100) if F.assign(cfg, str(p)).stratum == "judgment"][:3]
    assert parents
    tasks = []
    for p in parents:
        a = F.assign(cfg, str(p))
        tasks.append(
            {
                "rule": cfg["_rules"]["rstar"],
                "salts": [1, 2, 3, 4],
                "decision_roles": ["D", "E", "F"],
                "min_feasible_actions": 2,
                "max_decisions_per_parent": 4,
                "max_length": 3008,
                "oal_bin": str(F.oal_binary()),
                "fork_workers": 1,
                "source": "integration",
                "qwen_decisive_train": 3.0,
                "index": p,
                "seed": p,
            }
            | F.stratum_task(cfg, a)
        )
    (tmp_path / "items").write_text("".join(f"{t['seed']} {t['regime']}\n" for t in tasks))
    cmd = [str(jb), "rows", "--rstar", cfg["_rules"]["rstar"], "--items", str(tmp_path / "items")]
    cmd += ["--salts", "1,2,3,4", "--rule", st["_rule"], "--family", family]
    subprocess.run([*cmd, "--out", str(tmp_path / "rows.jsonl")], check=True, capture_output=True)
    native = {
        int(j["parent"]): j
        for j in map(json.loads, (tmp_path / "rows.jsonl").read_text().splitlines())
    }
    for t in tasks:
        res = F._process_parent(t)
        assert res["status"] == "processed" and len(res["rows"]) == 1, res.get("reason")
        row = res["rows"][0]["row"]
        fork, local = row["fork"], row["local"]
        assert row["family"] == "prereg-c-judgment" and row["regime"] == t["regime"]
        assert fork["audit"]["role"] == "E" and local["trigger"] == "release"
        assert local["now"] == fam["timeline"]["decision_s"] * 1_000_000
        menu = [c["action"] for c in local["candidates"]]
        assert menu[0] == "run_local" and menu[-1] == "defer" and len(menu) == 4
        assert fork["focal_rule"] == "rstar_age" and fork["focal_rule_spec"] == st["_rule"]
        assert fork["rule"] == cfg["_rules"]["rstar"]
        assert fork["continuation"] == f"rule/{fork['rule']}"
        j = native[t["seed"]]
        assert j["cell"] == t["regime"] and j["focal"]["time_us"] == local["now"]
        assert fork["rule_action"] == j["rules"][st["_rule"]]
        for c in fork["candidates"]:
            outs = sorted(j["outcomes"][str(c["id"])], key=lambda o: o["salt"])
            assert c["share"] == pytest.approx([o["share"] for o in outs], abs=1e-12), c["id"]


# ----- check 8 (ruling B): paired native records on every judgment cell ------------------------


@pytest.fixture(scope="module")
def judgment_rows():
    """One accepted judgment row per cell of Experiment C's family (both ages, every advertised
    and actual load), on integration parents of the train, dev and test splits."""
    import numpy as np

    from oal.program import f_check8

    _need_native()
    if not F.judgment_binary(F.oal_binary()).exists():
        pytest.skip("oal-judgment not built")
    cfg = F.load_config()
    by_split = {}
    for p in range(1000, 2000):
        a = F.assign(cfg, str(p))
        if a.stratum == "judgment":
            by_split.setdefault(a.split, a)
        if len(by_split) == 3:
            break
    assert set(by_split) == {"train", "dev", "test"}
    cells = [
        f_check8.cell_label(age, adv, act)
        for age in (2, 90)
        for adv in ("empty", "busy")
        for act in ("empty", "busy")
    ]
    rows, tens = [], []
    for i, cell in enumerate(cells):
        a = by_split[("train", "dev", "test")[i % 3]]
        task = (
            {
                "rule": cfg["_rules"]["rstar"],
                "salts": [1, 2, 3, 4],
                "decision_roles": ["D", "E", "F"],
                "min_feasible_actions": 2,
                "max_decisions_per_parent": 4,
                "max_length": 3008,
                "oal_bin": str(F.oal_binary()),
                "fork_workers": 1,
                "source": "integration",
                "qwen_decisive_train": 3.0,
                "index": int(a.parent),
                "seed": int(a.parent),
            }
            | F.stratum_task(cfg, a)
            | {"regime": cell}
        )
        res = F._process_parent(task)
        assert res["status"] == "processed" and len(res["rows"]) == 1, res.get("reason")
        rows.append(res["rows"][0]["row"])
        tens.append(res["rows"][0]["tensors"])
    tensors = {k: np.stack([t[k] for t in tens]) for k in F.OBS}
    tasks = f_check8.judgment_tasks(cfg, rows, tensors)
    results = [f_check8.check_row(t) for t in tasks]
    return cfg, rows, tensors, tasks, results


def test_check8_passes_on_paired_native_records_of_every_cell(judgment_rows, corpus):
    from oal.program import f_audit, f_check8

    cfg, rows, tensors, tasks, results = judgment_rows
    before = json.dumps(rows, sort_keys=True)
    assert len(tasks) == len(rows) == 8
    for r in results:
        assert r["problems"] == [], (r["cell"], r["problems"])
        age = r["pairs"]["age"]
        assert age["dates_changed"] and age["advert_content_unchanged"] and age["common_menu"]
        assert "record" in age["full_registers"] and age["negative_control_detected"]
        assert age["no_fresh"] == age["no_msgs"] == [] and r["pairs"]["actual"]["full"] == []
        assert r["pairs"]["advert"]["advert_content_changed"]
        assert r["pairs"]["advert"]["no_msgs"] == []
    cross = f_check8.c_path_crosscheck(cfg, results, tasks[0]["family_file"])
    assert cross["passed"] and cross["mismatches"] == [] and cross["items"] > 0
    summary = f_check8.summarize(results, cross, ["dev", "test", "train"])
    assert summary["passed"], summary["reasons"]
    assert summary["ages_exercised"] == [2, 90] and len(summary["load_combinations_exercised"]) == 4
    assert summary["pairs"] == {"age": 8, "advert": 8, "actual": 8}
    assert summary["negative_control"] == {"age_pairs": 8, "detected": 8}
    assert summary["compared_exactly"] and summary["discrepancies"] == []
    # The full builder entry point agrees, in worker processes, and never adds a twin.
    full = f_check8.run_check8(cfg, rows, tensors, jobs=2)
    assert full["passed"] and full["rows"] == 8
    assert json.dumps(rows, sort_keys=True) == before
    # With check 8 present and passing, check 8 passes among the ten.
    checks = f_audit.leakage_checks(corpus[1], cfg, [], [], check8=full)
    assert len(checks) == 10 and next(c for c in checks if c["id"] == 8)["status"] == "pass"


def test_check8_fails_on_a_leaky_estimate_and_on_any_source_discrepancy(judgment_rows, monkeypatch):
    """The deliberately leaky estimate (each candidate's true information age put back into the
    no_fresh projection) must fail check 8; so must a stored row that is not the regenerated
    native record."""
    from oal.program import f_check8

    _, _, _, tasks, results = judgment_rows
    task = next(t for t in tasks if t["cell"].startswith("age90"))
    real = f_check8.projection

    def leaky(record_json, treatment):
        if treatment == "no_fresh":
            return f_check8.leaky_no_fresh(record_json)
        return real(record_json, treatment)

    monkeypatch.setattr(f_check8, "projection", leaky)
    bad = f_check8.check_row(task)
    assert any(p.startswith("age twin: no_fresh differs") for p in bad["problems"]), bad
    summary = f_check8.summarize([bad, *results[1:]], {"passed": True}, ["dev", "test", "train"])
    assert not summary["passed"] and "discrepancies" in summary["reasons"]
    monkeypatch.setattr(f_check8, "projection", real)
    for tamper, why in (
        (lambda t: t["stored"].__setitem__("rule_action", t["stored"]["rule_action"] ^ 1), "r"),
        (lambda t: t["stored"]["tensors"]["candidates"].__setitem__((0, 0), 99.0), "tensor"),
        (lambda t: t["stored"]["local"].__setitem__("now", 1), "record"),
    ):
        t = json.loads(json.dumps({k: v for k, v in task.items() if k != "stored"}))
        t["stored"] = {
            "local": json.loads(json.dumps(task["stored"]["local"])),
            "rule_action": task["stored"]["rule_action"],
            "tensors": {k: v.copy() for k, v in task["stored"]["tensors"].items()},
        }
        tamper(t)
        out = f_check8.check_row(t)
        assert any(p.startswith("source:") and why in p for p in out["problems"]), out["problems"]


def test_a_missing_vacuous_or_partial_check8_blocks_the_freeze(judgment_rows, corpus):
    from oal.program import f_audit, f_check8

    cfg, _, _, tasks, results = judgment_rows
    ok = {"passed": True, "items": 1, "mismatches": []}
    splits = ["dev", "test", "train"]
    assert f_check8.summarize(results, ok, splits)["passed"]
    cases = {
        "vacuous": f_check8.summarize([], {"passed": False}, splits),
        "both ages": f_check8.summarize(
            [r for r in results if r["cell"].startswith("age90")], ok, splits
        ),
        "combination": f_check8.summarize(
            [r for r in results if "adv_empty-act_empty" in r["cell"]], ok, splits
        ),
        "path": f_check8.summarize(results, {"passed": False}, splits),
        "splits": f_check8.summarize(results, ok, [*splits, "holdout-hardware"]),
    }
    for why, summary in cases.items():
        assert not summary["passed"] and any(why in r for r in summary["reasons"]), why
        checks = f_audit.leakage_checks(corpus[1], cfg, [], [], check8=summary)
        assert next(c for c in checks if c["id"] == 8)["status"] == "fail"
    missing = f_audit.leakage_checks(corpus[1], cfg, [], [], check8=None)
    c8 = next(c for c in missing if c["id"] == 8)
    assert len(missing) == 10 and c8["status"] == "fail" and "missing" in json.dumps(c8)
    # One shared projection: check 8 and Experiment C both call oal_policy::ablation::project.
    import oal_engine

    rec = tasks[0]["stored"]["local"]
    assert f_check8.projection(json.dumps(rec), "no_fresh")[0] == oal_engine.project_record(
        json.dumps(rec), "no_fresh"
    )


# ----- the sealed builder's released surfaces and the export reader (rulings A and C) ---------

CLEAN_AT = "2026-12-15T00:00:00Z"


def _evidence() -> dict:
    """Fixture evidence: all ten checks and every probe pass (what the builder would hold)."""
    names = {8: "check 8 fixture"}
    return {
        "checks": [
            {"id": i, "name": names.get(i, f"check {i}"), "status": "pass", "detail": {"n": i}}
            for i in range(1, 11)
        ],
        "regeneration": {
            "passed": True,
            "selected_barrier_probe": {
                "swap_identical": True,
                "salt0_identity": True,
                "scenario_name_invariant": True,
            },
        },
        "stochastic_probe": {"passed": True},
    }


def _bound_finalize(run, cfg, monkeypatch, tmp_path):
    """Run the sealed builder over `run` with fixture evidence, a clean tree, a fixed clock and
    a program freeze record that holds this build."""
    from oal.program import f_audit
    from oal.program import freeze as programfreeze

    rec = tmp_path / "program-freeze.json"
    if not rec.exists():
        build = programfreeze.build_identity(F.oal_binary())
        rec.write_text(json.dumps({"fingerprint": "f" * 64, "binaries_sha256": build}))
    bound = {"freeze": str(rec), "fingerprint": "f" * 64, "mode": "dev", "frozen": False}
    monkeypatch.setattr(programfreeze, "binding", lambda d: bound)
    monkeypatch.setattr(f_audit, "_now", lambda: CLEAN_AT)
    monkeypatch.setattr(f_audit, "_clock", lambda: 0.0)
    monkeypatch.setattr(f_audit, "_git", lambda *a: "" if a[0] == "status" else "c" * 40)
    return f_audit.finalize(run, cfg, _evidence())


def _copy_run(corpus, dest: Path) -> Path:
    import shutil

    out = corpus[1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out, dest, ignore=shutil.ignore_patterns("x", "y", "assembly-*", "exports",
                                                             "sealed", "audit"))  # fmt: skip
    for p in [dest, *dest.rglob("*")]:
        p.chmod(0o700 if p.is_dir() else 0o600)
    # Fixture fill: every quota cell met, so both fixtures release the same pass bits.
    sealed = json.loads((dest / F.RUN_SEALED).read_text())
    sealed["shortfall"] = {k: v | {"missing": 0} for k, v in sealed["shortfall"].items()}
    (dest / F.RUN_SEALED).write_text(json.dumps(sealed))
    return dest


def _mask(text: str) -> str:
    import re

    return re.sub(r"[0-9a-f]{64}", "<sha256>", text)


def test_protected_counts_never_reach_a_released_surface(corpus, tmp_path, monkeypatch, capsys):
    """Ruling C: two fixtures with different protected counts (B's test rows choose another
    rule action, so its rule agreement, rule-out counts and baseline table differ) and identical
    pass bits give byte-identical released surfaces once commitments and hashes (64 hex
    digits) are masked: freeze.json, the console, the report, both assemblies, the rental
    bundle and its lambda rehearsal manifest. The sealed documents differ."""
    from oal.program import f_seal
    from oal.program import report as rp

    sys_path_lambda = F.REPO / "jobs" / "lambda"
    import importlib.util

    spec = importlib.util.spec_from_file_location("lambda_freeze", sys_path_lambda / "freeze.py")
    lfreeze = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lfreeze)

    cfg = corpus[0]
    runs = {}
    for name in ("A", "B"):
        run = _copy_run(corpus, tmp_path / name / "f" / "dev")
        if name == "B":
            rows = F.read_jsonl(run / "rows.jsonl")
            changed = 0
            for r in rows:
                if r["fork"]["audit"]["split"] == "test":
                    # Another rule choice, with the fork-v1 label recomputed for it, so the row
                    # stays valid: rule agreement, rule-out and the baselines change.
                    fork = r["fork"]
                    menu = [c["id"] for c in r["local"]["candidates"]]
                    fork["rule_action"] = next(m for m in menu if m != fork["rule_action"])
                    tol = fork.get("tie_tolerance", SHARE_TIE_TOLERANCE)
                    fork["label"] = fork_v1_label(fork["candidates"], tol, fork["rule_action"])
                    r["target"] = fork["label"]["target"]
                    assert validate_fork(fork, menu, r["target"]) == []
                    changed += 1
            assert changed
            # And one test row fewer: the test row count differs too.
            import numpy as np

            drop = max(i for i, r in enumerate(rows) if r["fork"]["audit"]["split"] == "test")
            with np.load(run / "tensors.npz") as z:
                tens = {k: np.delete(z[k], drop, axis=0) for k in F.OBS}
            np.savez_compressed(run / "tensors.npz", **tens)
            del rows[drop]
            F._write_jsonl(run / "rows.jsonl", rows)
        capsys.readouterr()
        released = _bound_finalize(run, cfg, monkeypatch, tmp_path)
        console = capsys.readouterr().out
        study = rp.FStudy("")
        st = study.status(run)
        (table,) = study.tables(run)
        conf = tmp_path / name / "config.json"
        conf.write_text((sys_path_lambda / "configs" / "qwen3.5-2b.json").read_text())
        m = lfreeze.write(conf, run / "exports" / "qwen", tmp_path / name / "m.json",
                          rehearsal=True, f_freeze=run / "freeze.json")  # fmt: skip
        surfaces = {
            "freeze.json": (run / "freeze.json").read_text(),
            "console": console,
            "report": json.dumps(
                [
                    st.state,
                    st.reason,
                    st.qualifiers,
                    st.counts,
                    table.html,
                    table.caption,
                    study.cost(run),
                ]
            ),
            "lambda": json.dumps(
                [
                    m["f_freeze"]["summary"],
                    m["f_freeze"]["problems"],
                    {k: v for k, v in m["dataset"].items() if k != "path"},
                ],
                sort_keys=True,
            ),
            "parents.json": (run / "parents.json").read_text(),
            "run.json": (run / "run.json").read_text(),
        }
        for rel in ("assembly-a", "assembly-b", "exports"):
            for f in sorted((run / rel).rglob("*.json")):
                surfaces[f.relative_to(run).as_posix()] = f.read_text()
        assert released["sealed"]["commitment"] in surfaces["freeze.json"]
        runs[name] = (run, surfaces, f_seal.read_sealed(run, released))
    (_, sa, da), (_, sb, db) = runs["A"], runs["B"]
    assert sorted(sa) == sorted(sb)
    for key in sa:
        assert _mask(sa[key]) == _mask(sb[key]), key
    # The protected values do differ, under seal.
    assert da["baselines"] != db["baselines"]
    assert da["rental_gates"] != db["rental_gates"]
    assert da["numeric_rows"]["test"] == db["numeric_rows"]["test"] + 1
    assert da["dataset_statistics"] != db["dataset_statistics"]
    # And the commitments differ (private nonces), so nothing is learned from them either.
    fa = json.loads(sa["freeze.json"])["sealed"]["commitment"]
    assert fa != json.loads(sb["freeze.json"])["sealed"]["commitment"]


def test_the_export_reader_opens_only_verified_fitting_splits(corpus, tmp_path, monkeypatch):
    """Ruling A: a fitting process reads train or dev only, and only from a freeze record of
    the current schema with all ten checks, integrity, quotas, seal and build binding, with
    every hash, quota and parent verified."""
    import shutil

    from oal.program import f_export

    cfg = corpus[0]
    run = _copy_run(corpus, tmp_path / "run")
    rows = F.read_jsonl(run / "rows.jsonl")
    # The fixture corpus fills its own quotas (the real tiers are checked by the smoke run).
    have = Counter((r["fork"]["audit"]["split"], r["stratum"]) for r in rows)
    real_quotas = F.quotas

    def quotas(c, tier):
        return {k: have.get(k, 0) for k in real_quotas(c, tier)}

    monkeypatch.setattr(F, "quotas", quotas)
    _bound_finalize(run, cfg, monkeypatch, tmp_path)
    build = f_export.current_build()
    for split in ("train", "dev"):
        ex = f_export.open_split(run, split, production=False, build=build)
        assert (
            ex.split == split
            and ex.rows
            and all(r["fork"]["audit"]["split"] == split for r in ex.rows)
        )
        assert len(ex.example_ids) == len(ex.rows) == len(ex.tensors["valid"])
    for split in ("test", "holdout-hardware"):
        with pytest.raises(f_export.ExportError, match="not exported"):
            f_export.open_split(run, split, production=False, build=build)
    with pytest.raises(f_export.ExportError, match="development corpus"):
        f_export.open_split(run, "train", build=build)
    # Nothing in the exports or the bundle holds a test or held-out row.
    names = {p.name for p in (run / "exports").rglob("*")}
    assert not any(n.startswith(("test", "holdout")) for n in names)

    def refused(edit, why, split="train", b=build):
        trial = tmp_path / f"trial-{len(list(tmp_path.glob('trial-*')))}"
        shutil.copytree(run, trial)
        edit(trial)
        with pytest.raises(f_export.ExportError, match=why):
            f_export.open_split(trial, split, production=False, build=b)

    def freeze_edit(fn):
        def edit(d):
            doc = json.loads((d / "freeze.json").read_text())
            fn(doc)
            (d / "freeze.json").write_text(json.dumps(doc))

        return edit

    refused(freeze_edit(lambda d: d.update(schema="oal.f.freeze/2")), "older is refused")
    refused(freeze_edit(lambda d: d["checks"]["leakage"]["8"].update(status="fail")), r"\[8\]")
    refused(freeze_edit(lambda d: d["checks"]["leakage"].pop("8")), "all ten")
    refused(freeze_edit(lambda d: d["checks"]["integrity"].update(regeneration=False)), "integrity")
    refused(freeze_edit(lambda d: d["quotas_met"].update(all=False)), "quotas not met")
    refused(freeze_edit(lambda d: d["sealed"].update(commitment=None)), "not sealed")
    refused(freeze_edit(lambda d: d["git"].update(clean=False)), "dirty")
    refused(freeze_edit(lambda d: d["program_freeze"].update(holds_this_build=False)), "build")
    other = {"binaries_sha256": {"oal": "0" * 64}, "module_sha256": build["module_sha256"]}
    refused(lambda d: None, "differs from the build", b=other)
    refused(lambda d: None, "native module", b=build | {"module_sha256": "0" * 64})

    def append(name):
        def edit(d):
            with open(d / "exports" / "train" / name, "a") as f:
                f.write("\n")

        return edit

    refused(append("rows.jsonl"), "rows.jsonl differs")
    refused(append("manifest.json"), "not the one the freeze record holds")

    def parents(d):
        doc = json.loads((d / "parents.json").read_text())
        doc["splits"]["train"] = doc["splits"]["train"][1:]
        (d / "parents.json").write_text(json.dumps(doc))

    refused(parents, "sealed partition")
    monkeypatch.setattr(F, "quotas", lambda c, t: {k: v + 1 for k, v in quotas(c, t).items()})
    refused(lambda d: None, "quotas")


def test_a_rental_only_failure_leaves_a_valid_corpus_admitting_c(corpus, tmp_path, monkeypatch):
    """Ruling C: "A failed rental gate alone leaves a valid full corpus usable for C." A failed
    exact-resume dry run or a defect of the Qwen bundle alone is recorded and makes the rental
    no-go, while the corpus still admits C (`c_admission`, what run_all.sh asks when F did not
    end done). A bad corpus, a defect in an export C reads or a missing audit blocks C."""
    import shutil

    from oal.program import f_audit, f_export

    cfg = corpus[0]
    run = _copy_run(corpus, tmp_path / "run")
    rows = F.read_jsonl(run / "rows.jsonl")
    have = Counter((r["fork"]["audit"]["split"], r["stratum"]) for r in rows)
    real_quotas = F.quotas
    monkeypatch.setattr(F, "quotas", lambda c, t: {k: have.get(k, 0) for k in real_quotas(c, t)})
    _bound_finalize(run, cfg, monkeypatch, tmp_path)
    build = f_export.current_build()

    def admission(d):
        return f_audit.c_admission(d, cfg, production=False, build=build)

    problems, rental = admission(run)
    assert problems == [] and rental["decision"] == "no-go" and rental["dryrun"] == "unverified"
    # The dry run failed: recorded (exit 3, dryrun.json), the rental no-go, C admitted.
    frozen = json.loads((run / "freeze.json").read_text())["exports"]["qwen"]["dataset_sha256"]
    failed = {
        "passed": False,
        "checks": {"resumed_in_fresh_process": False, "weighted_loss_matches": True},
        "dataset": {"dataset_sha256": frozen},
    }
    out = tmp_path / "dryrun.out"
    out.write_text(json.dumps(failed) + "\nFAIL - pipeline correctness only\n")
    assert F.main(["dryrun-record", str(run), str(out)]) == 3
    problems, rental = admission(run)
    assert problems == [] and rental["dryrun"] == "fail" and rental["decision"] == "no-go"
    assert F.main(["c-admission", str(run), "--development"]) == 0
    # The admission is one record in F's run directory, written whole, for the launcher and the
    # report: admitted, why not, the rental state and the decision it was made on.
    rec = json.loads((run / f_audit.ADMISSION_FILE).read_text())
    assert rec["schema"] == f_audit.ADMISSION_SCHEMA
    assert rec["c_admitted"] is True and rec["problems"] == [] and rec["production"] is False
    assert rec["rental"]["dryrun"] == "fail" and rec["rental"]["decision"] == "no-go"
    assert rec["freeze_sha256"] == _sha(run / "freeze.json")
    assert (
        rec["sealed_commitment"]
        == json.loads((run / "freeze.json").read_text())["sealed"]["commitment"]
    )
    assert rec["audit_passed"] is True
    assert F.main(["c-admission", str(run)]) == 3  # a development corpus admits no held-out C
    rec = json.loads((run / f_audit.ADMISSION_FILE).read_text())
    assert rec["c_admitted"] is False and rec["production"] is True and rec["problems"]
    assert not list(run.glob(f".{f_audit.ADMISSION_FILE}*"))  # renamed into place

    def trial(edit):
        d = tmp_path / f"trial-{len(list(tmp_path.glob('trial-*')))}"
        shutil.copytree(run, d)
        edit(d)
        return d

    def append(rel):
        def edit(d):
            with open(d / rel, "a") as f:
                f.write("\n")

        return edit

    # The Qwen bundle alone is damaged: the verification fails (F ends blocked), C admitted.
    bundle = min((run / "exports" / "qwen").glob("*.jsonl")).name
    d = trial(append(f"exports/qwen/{bundle}"))
    assert f_audit.verify_problems(d, cfg) == [f"exports/qwen/{bundle}"]
    problems, rental = admission(d)
    assert problems == [] and rental["rental_only_verification_problems"]
    assert rental["decision"] == "no-go"
    # An export C reads, the corpus itself, or the audit: C is blocked.
    d = trial(append("exports/train/rows.jsonl"))
    assert admission(d)[0]
    assert F.main(["c-admission", str(d), "--development"]) == 3
    d = trial(append("rows.jsonl"))
    assert any("verification: rows" in p for p in admission(d)[0])

    def failing_leakage(d):
        doc = json.loads((d / "freeze.json").read_text())
        doc["checks"]["leakage"]["3"]["status"] = "fail"
        (d / "freeze.json").write_text(json.dumps(doc))

    assert any("leakage checks [3]" in p for p in admission(trial(failing_leakage))[0])
    d = trial(lambda d: (d / "freeze.json").unlink())
    assert admission(d)[0] == ["no audit decision (freeze.json): F's audit is missing"]
    assert F.main(["c-admission", str(d), "--development"]) == 3
    rec = json.loads((d / f_audit.ADMISSION_FILE).read_text())
    assert rec["c_admitted"] is False and rec["freeze_sha256"] is None
    assert rec["problems"] == ["no audit decision (freeze.json): F's audit is missing"]


def test_fs_run_directory_is_all_listed_and_its_held_back_files_are_owner_only(
    corpus, tmp_path, monkeypatch, request
):
    """Every file F's run directory holds after the audit, the verification, C's admission and
    the dry run's record is in the release list, and every one the list holds back (rows,
    ledger, tensors, assemblies, every export with the rental bundle, parents.json, the dry
    run's work and result, the sealed files) is owner-only, made so by the program before the
    decision is published. A relaunch that keeps the decision, and the dry run's read-back,
    restrict them again (a kill before the restriction leaves nothing open for good)."""
    import os as _os
    import stat

    from oal.program import f_audit, f_seal

    umask = _os.umask(0o022)
    request.addfinalizer(lambda: _os.umask(umask))
    d = _generation_copy(corpus, tmp_path / "f" / "dev")
    _audit_fixture(monkeypatch, _evidence())
    assert F.main(["audit", str(d), "--jobs", "1"]) == 0
    assert F.main(["verify", str(d)]) == 0
    F.main(["c-admission", str(d), "--development"])
    frozen = json.loads((d / "freeze.json").read_text())["exports"]["qwen"]["dataset_sha256"]
    (d / "dryrun" / "run-a").mkdir(parents=True)
    (d / "dryrun" / "predictions-a.jsonl").write_text('{"target": "x"}\n')
    out = tmp_path / "dryrun.out"
    out.write_text(
        json.dumps(
            {
                "passed": True,
                "checks": {"resumed_in_fresh_process": True},
                "dataset": {"dataset_sha256": frozen},
            }
        )
        + "\nPASS - pipeline correctness only\n"
    )
    assert F.main(["dryrun-record", str(d), str(out)]) == 0

    def check() -> dict:
        modes = {}
        for p in sorted(d.rglob("*")):
            rel = p.relative_to(d).as_posix()
            if p.is_file():
                got = f_seal.release_status(f"f/dev/{rel}")
                assert got is not None, rel
                modes[rel] = (got[0], stat.S_IMODE(p.stat().st_mode))
        held = {r: m for r, (s, m) in modes.items() if s == f_seal.HOLD}
        for name in ("rows.jsonl", "parents.json", "dryrun.json", "sealed/nonce"):
            assert name in held, name
        assert any(r.startswith("exports/qwen/") for r in held)
        assert any(r.startswith("dryrun/") for r in held)
        assert all(m == 0o600 for m in held.values()), held
        return modes

    modes = check()
    assert modes["freeze.json"][0] == f_seal.RELEASE
    assert modes[f_audit.ADMISSION_FILE][0] == f_seal.RELEASE
    for p in d.rglob("*"):
        p.chmod(0o755 if p.is_dir() else 0o644)
    _no_second_adjudication(monkeypatch)
    assert F.main(["audit", str(d), "--jobs", "1"]) == 0  # kept, and restricted again
    for p in (d / "dryrun", d / "dryrun.json"):
        p.chmod(0o755 if p.is_dir() else 0o644)
    assert F.main(["dryrun-record", str(d)]) == 0  # read back, and restricted again
    check()
    for p in d.iterdir():
        held = f_seal.release_status(f"f/dev/{p.name}" + ("/-" if p.is_dir() else ""))
        if held[0] == f_seal.HOLD and p.is_dir():
            assert stat.S_IMODE(p.stat().st_mode) == 0o700, p.name


def test_the_audit_compares_the_stored_tensors_with_the_rows(corpus, tmp_path, monkeypatch):
    """tensors.npz is checked against rows.jsonl from the stored arrays themselves: two rows'
    tensors swapped (as a generator writing them out of step would leave them), or one row's
    blocks cast, fail the builder's integrity and the verifier, with the generation rebound."""
    import numpy as np

    from oal.program import f_audit

    cfg = corpus[0]
    run = _copy_run(corpus, tmp_path / "run")
    rows = F.read_jsonl(run / "rows.jsonl")
    with np.load(run / "tensors.npz") as z:
        tens = {k: z[k] for k in z.files}
    clean = f_audit.tensor_check(rows, tens)
    assert clean["passed"] and clean["hash_equal"] == clean["encoding_equal"] == len(rows)
    i, j = next(
        (i, j)
        for i in range(len(rows))
        for j in range(i + 1, len(rows))
        if rows[i]["stratum"] == rows[j]["stratum"]
        and not np.array_equal(tens["peers"][i], tens["peers"][j])
    )
    swapped = {k: v.copy() for k, v in tens.items()}
    for k in F.OBS:
        swapped[k][[i, j]] = swapped[k][[j, i]]
    bad = f_audit.tensor_check(rows, swapped)
    assert not bad["passed"] and bad["problem_count"] == 4
    cast = {k: v.copy() for k, v in tens.items()}
    cast["candidates"][i] = cast["candidates"][i].astype(np.float16).astype(np.float32) + 1e-3
    assert not f_audit.tensor_check(rows, cast)["passed"]
    assert not f_audit.tensor_check(rows, {k: v[:-1] for k, v in tens.items()})["passed"]
    assert not f_audit.tensor_check(rows, {k: v for k, v in tens.items() if k != "valid"})["passed"]

    # The builder: the same corpus with its tensors swapped fails integrity, the clean one passes.
    have = Counter((r["fork"]["audit"]["split"], r["stratum"]) for r in rows)
    real_quotas = F.quotas
    monkeypatch.setattr(F, "quotas", lambda c, t: {k: have.get(k, 0) for k in real_quotas(c, t)})
    released = _bound_finalize(run, cfg, monkeypatch, tmp_path)
    assert released["checks"]["integrity"]["tensors_match_rows"]
    assert f_audit.verify_freeze(run, cfg)
    bad_run = _copy_run(corpus, tmp_path / "swapped")
    np.savez_compressed(bad_run / "tensors.npz", **swapped)
    released = _bound_finalize(bad_run, cfg, monkeypatch, tmp_path)
    assert not released["checks"]["integrity"]["tensors_match_rows"]
    assert "integrity check tensors_match_rows did not pass" in released["reasons"]
    # The verifier recomputes it too: tensors swapped after a clean freeze are reported.
    np.savez_compressed(run / "tensors.npz", **swapped)
    assert not f_audit.verify_freeze(run, cfg)


def test_the_assembly_refuses_a_split_that_is_not_fs_assignment(corpus, tmp_path, monkeypatch):
    """The unfinished point of the last review: nothing in F may follow an earlier partition.
    A row whose stored split disagrees with F's whole-parent assignment refuses the assembly,
    and check 1 compares with `assign`, not the bare split hash."""
    from oal.program import f_audit

    cfg = corpus[0]
    run = _copy_run(corpus, tmp_path / "run")
    rows = F.read_jsonl(run / "rows.jsonl")
    ledger = F.read_jsonl(run / "ledger.jsonl")
    hw = [r for r in rows if r["stratum"] == "hardware"]
    assert hw and all(r["fork"]["audit"]["split"] == "holdout-hardware" for r in hw)
    # The hardware parents' bare hash split is an ordinary split: only `assign` is right.
    assert any(split_of(r["parent"]) != "holdout-hardware" for r in hw)
    checks = {c["id"]: c for c in f_audit.leakage_checks(run, cfg, rows, ledger)}
    assert checks[1]["status"] == "pass"
    moved = json.loads(json.dumps(rows))
    victim = next(r for r in moved if r["fork"]["audit"]["split"] == "train")
    victim["fork"]["audit"]["split"] = "dev"
    checks = {c["id"]: c for c in f_audit.leakage_checks(run, cfg, moved, ledger)}
    assert checks[1]["status"] == "fail"
    F._write_jsonl(run / "rows.jsonl", moved)
    with pytest.raises(RuntimeError, match="not F's assignment"):
        F.assemble(run, run / "assembly-x", cfg)


# ----------------------------------------------------------------------------
# Resuming F, progress output and exit codes
# ----------------------------------------------------------------------------


def _generation_copy(corpus, dest: Path) -> Path:
    """The corpus fixture's generation (outputs and record) alone, in a directory of its own."""
    import shutil

    out = corpus[1]
    dest.mkdir(parents=True)
    for name in (*F.GENERATED, F.GENERATION):
        shutil.copy2(out / name, dest / name)
        (dest / name).chmod(0o600)
    return dest


def _fixture_run(d: Path, **kw):
    """F.run with the corpus fixture's own arguments (so the same binding)."""
    kw.setdefault("log", lambda *a, **k: None)
    return F.run(F.load_config(), "development", d, jobs=2, max_parents=12, **kw)


def test_a_complete_generation_resumes_and_an_interrupted_one_restarts(
    corpus, tmp_path, monkeypatch
):
    """Resuming F. A rerun with the same binding skips generation and leaves every
    file as it was; a directory whose generation did not finish (no record, a partial rows file,
    a temporary file, a stale audit output) restarts from nothing and gives the same bytes."""
    d = _generation_copy(corpus, tmp_path / "run")
    before = {name: (d / name).read_bytes() for name in F.GENERATED}

    def no_generation(*_a, **_k):
        raise AssertionError("a bound, complete generation was generated again")

    monkeypatch.setattr(F, "ProcessPoolExecutor", no_generation)
    res = _fixture_run(d)
    assert res["resumed"] and res["tier"] == "smoke"
    assert {name: (d / name).read_bytes() for name in F.GENERATED} == before
    monkeypatch.undo()

    (d / F.GENERATION).unlink()
    (d / "rows.jsonl").write_bytes(before["rows.jsonl"][:100])
    (d / ".ledger.jsonl.tmp").write_bytes(b"partial")
    (d / "assembly-a").mkdir()
    (d / "freeze-binding.json").write_text("{}")
    res = _fixture_run(d)
    assert not res.get("resumed")
    # The data reproduce byte for byte (run.json and run_sealed.json also hold wall times).
    for name in ("rows.jsonl", "ledger.jsonl", "tensors.npz"):
        assert (d / name).read_bytes() == before[name], name
    assert sorted(p.name for p in d.iterdir()) == sorted(
        [*F.GENERATED, F.GENERATION, "freeze-binding.json"]
    )
    assert F.generation_problems(d, F.generation_binding(F.load_config(), "development",
                                                         "smoke", 12, d)) == []  # fmt: skip


def test_a_generation_killed_midway_restarts_and_reproduces_the_same_bytes(corpus, tmp_path):
    """A generation killed with SIGKILL (its own process group: the run and its workers) while
    it runs leaves no generation record; the rerun gives the fixture's bytes."""
    import os
    import signal
    import subprocess
    import sys

    d = tmp_path / "killed"
    code = (
        "import pathlib, sys\n"
        "from oal.program import f_corpus as F\n"
        "F.run(F.load_config(), 'development', pathlib.Path(sys.argv[1]), jobs=2,\n"
        "      max_parents=12, progress_s=0.2)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(d)],
        cwd=F.REPO / "python",
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    try:
        line = proc.stderr.readline()  # the first progress line: generation is under way
        assert json.loads(line) == {"elapsed_s": 0.2}, line
        assert not (d / F.GENERATION).exists()
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        proc.stderr.close()
    assert proc.returncode == -signal.SIGKILL
    assert not (d / F.GENERATION).exists()
    _fixture_run(d)
    for name in ("rows.jsonl", "ledger.jsonl", "tensors.npz"):
        assert (d / name).read_bytes() == (corpus[1] / name).read_bytes(), name


def test_another_binding_restarts_development_and_is_refused_in_production(corpus, tmp_path):
    """A development directory generated under another binding starts over; a production one is
    refused (exit 2 from the command line) and left untouched, as is any directory whose
    sealed contents were locked or opened. Nothing here generates a production parent:
    `prepare_generation` decides before any parent is processed."""
    cfg = F.load_config()
    d = _generation_copy(corpus, tmp_path / "run")
    binding = F.generation_binding(cfg, "development", "smoke", 12, d)
    assert F.prepare_generation(d, binding) == "resume"
    keep = {p.name: p.read_bytes() for p in d.iterdir()}

    # Production: another configuration, a changed output or another tier is refused.
    rec = json.loads((d / F.GENERATION).read_text())
    prod = binding | {"profile": "production", "tier": "full", "max_parents": None}
    (d / F.GENERATION).write_text(json.dumps(rec | {"binding": prod}))
    keep[F.GENERATION] = (d / F.GENERATION).read_bytes()
    assert F.prepare_generation(d, prod) == "resume"
    for other in (prod | {"config_sha256": "0" * 64}, prod | {"tier": "half"}):
        with pytest.raises(F.Refused, match="generated once"):
            F.prepare_generation(d, other)
    (d / "rows.jsonl").write_bytes(keep["rows.jsonl"] + b"\n")
    with pytest.raises(F.Refused, match="rows.jsonl is not the file"):
        F.prepare_generation(d, prod)
    (d / "rows.jsonl").write_bytes(keep["rows.jsonl"])
    assert {p.name: p.read_bytes() for p in d.iterdir()} == keep

    # A used corpus is refused in every profile.
    for name in F.USED:
        (d / name).parent.mkdir(exist_ok=True)
        (d / name).write_text("{}")
        for b in (prod, binding):
            with pytest.raises(F.Refused, match="never regenerated"):
                F.prepare_generation(d, b)
        (d / name).unlink()

    # Development: another binding starts over (the program freeze binding stays).
    (d / F.GENERATION).write_text(json.dumps(rec))
    (d / "freeze-binding.json").write_text("{}")
    assert F.prepare_generation(d, binding | {"config_sha256": "0" * 64}) == "generate"
    assert [p.name for p in d.iterdir()] == ["freeze-binding.json"]


class _Killed(BaseException):
    """The process is killed here: nothing after this point runs."""


def _audit_fixture(monkeypatch, evidence: dict) -> None:
    """The sealed builder with fixture evidence, a clean tree and a fixed clock."""
    from oal.program import f_audit

    monkeypatch.setattr(f_audit, "_now", lambda: CLEAN_AT)
    monkeypatch.setattr(f_audit, "_clock", lambda: 0.0)
    monkeypatch.setattr(f_audit, "_git", lambda *a: "" if a[0] == "status" else "c" * 40)
    monkeypatch.setattr(f_audit, "collect_evidence", lambda *a, **k: evidence)


def _no_second_adjudication(monkeypatch) -> None:
    from oal.program import f_audit, f_seal

    def never(*_a, **_k):
        raise AssertionError("a completed audit decision was adjudicated again")

    monkeypatch.setattr(f_audit, "collect_evidence", never)
    monkeypatch.setattr(f_audit, "finalize", never)
    monkeypatch.setattr(f_seal, "write_sealed", never)


def _decision(d: Path) -> dict:
    from oal.program import f_audit

    freeze = d / "freeze.json"
    doc = json.loads(freeze.read_text())
    return {
        "freeze_sha256": _sha(freeze),
        "commitment": doc["sealed"]["commitment"],
        "sealed": (d / "sealed/sealed.json").read_bytes(),
        "nonce": (d / "sealed/nonce").read_bytes(),
        "leakage": {k: v["status"] for k, v in doc["checks"]["leakage"].items()},
        "integrity": doc["checks"]["integrity"],
        "passed": f_audit.decision_passed(doc),
    }


def test_a_completed_audit_decision_is_never_recomputed_or_replaced(corpus, tmp_path, monkeypatch):
    """F's audit decision, pass or fail, is final once it exists. A launch killed after the
    sealing and the released freeze.json, before the launcher wrote its completion row, is
    relaunched: the audit verifies the decision against its commitment and returns its pass
    bits with the same commitment, the same freeze.json bytes and no second adjudication (no
    evidence collected, nothing sealed, no new nonce). A completed failure stays a failure.
    An audit killed after sealing but before its freeze.json existed made no decision: the
    relaunch completes it."""
    from oal.program import f_audit

    cfg = F.load_config()
    d = _generation_copy(corpus, tmp_path / "run")
    _audit_fixture(monkeypatch, _evidence())
    # Killed between the sealing and the released record: no decision exists yet.
    real_replace = os.replace

    def killed_at_freeze(src, dst):
        if Path(dst).name == "freeze.json":
            raise _Killed
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", killed_at_freeze)
    with pytest.raises(_Killed):
        f_audit.audit_and_freeze(d, cfg, jobs=1)
    assert (d / "sealed/sealed.json").exists() and not (d / "freeze.json").exists()
    assert f_audit.completed_decision(d, cfg) is None
    monkeypatch.setattr(os, "replace", real_replace)
    assert F.main(["audit", str(d), "--jobs", "1"]) == 0  # the interrupted audit is completed
    first = _decision(d)
    assert first["passed"] is True
    # Killed later (the verification or the dry run), before the launcher's completion row:
    # the relaunch keeps the decision.
    monkeypatch.setattr(f_audit, "_now", lambda: "2027-01-01T00:00:00Z")
    _no_second_adjudication(monkeypatch)
    assert F.main(["audit", str(d), "--jobs", "1"]) == 0
    assert _decision(d) == first
    assert F.main(["verify", str(d)]) == 0
    assert f_audit.completed_decision(d, cfg)["sealed"]["commitment"] == first["commitment"]

    # A completed failure stays a failure, whatever a second audit would have found.
    monkeypatch.undo()
    d2 = _generation_copy(corpus, tmp_path / "failed")
    failing = _evidence()
    failing["checks"][2]["status"] = "fail"
    _audit_fixture(monkeypatch, failing)
    assert F.main(["audit", str(d2), "--jobs", "1"]) == 3
    failed = _decision(d2)
    assert failed["passed"] is False and failed["leakage"]["3"] == "fail"
    _audit_fixture(monkeypatch, _evidence())  # a rerun that would now pass
    _no_second_adjudication(monkeypatch)
    assert F.main(["audit", str(d2), "--jobs", "1"]) == 3
    assert _decision(d2) == failed

    # A decision that does not verify against its commitment, or cannot be read, is refused
    # (exit 2), never replaced.
    nonce = (d2 / "sealed/nonce").read_bytes()
    (d2 / "sealed/nonce").write_text("0" * 64 + "\n")
    assert F.main(["audit", str(d2), "--jobs", "1"]) == 2
    (d2 / "sealed/nonce").write_bytes(nonce)
    text = (d2 / "freeze.json").read_bytes()
    (d2 / "freeze.json").write_bytes(text[: len(text) // 2])
    with pytest.raises(F.Refused, match="never recomputed or replaced"):
        f_audit.audit_and_freeze(d2, cfg, jobs=1)
    assert (d2 / "freeze.json").read_bytes() == text[: len(text) // 2]


# Every released field that decides anything is bound to the sealed decision (F1).
DECIDING_FIELDS = (
    ("checks", "leakage", "3", "status"),
    ("checks", "leakage", "8", "status"),
    ("checks", "integrity", "regeneration"),
    ("checks", "integrity", "double_assembly"),
    ("checks", "integrity", "tensors_match_rows"),
    ("checks", "integrity", "stop_conditions"),
    ("status",),
    ("reasons",),
    ("quotas", "train/A1"),
    ("quotas_met", "all"),
    ("tier",),
    ("tier_quotas",),
    ("profile",),
    ("rental", "decision"),
    ("rental", "conditions", "all_ten_leakage_checks_pass"),
    ("rental", "corpus_gates", "pass"),
    ("inputs", "rows_sha256"),
    ("inputs", "parents_sha256"),
    ("hashes", "dataset_sha256"),
    ("exports", "train", "manifest_sha256"),
    ("config", "sha256"),
    ("program_freeze", "fingerprint"),
    ("program_freeze", "holds_this_build"),
    ("git", "clean"),
    ("model_lock", "planned_contenders"),
    ("sealed", "commitment"),
)


def _flip(value):
    """Another value of the same kind: a pass bit turned, a hash or a name changed."""
    if isinstance(value, bool):
        return not value
    if value == "pass":
        return "fail"
    if value == "fail":
        return "pass"
    if isinstance(value, str):
        return ("0" if value[:1] != "0" else "1") + value[1:]
    if isinstance(value, int):
        return value + 1
    if isinstance(value, list):
        return value[:-1] if value else ["edited"]
    if isinstance(value, dict):
        return {**value, "edited": 1}
    raise AssertionError(f"no flip for {value!r}")


def _set(doc: dict, path: tuple, value) -> None:
    for k in path[:-1]:
        doc = doc[k]
    doc[path[-1]] = value


def _get(doc: dict, path: tuple):
    for k in path:
        doc = doc[k]
    return doc


def test_every_released_field_that_decides_is_bound_to_the_sealed_decision(
    corpus, tmp_path, monkeypatch
):
    """A completed decision's freeze.json is checked against the copy of the released record
    sealed with it. Each deciding field flipped in turn (check statuses, status, reasons,
    quotas, rental bits, tier, the hashes of the inputs, the commitment) is refused by the
    resume path (`completed_decision`, exit 2), verify (exit 3), C's admission, the export
    reader's `freeze_problems` and `open_split` (what C reads). A failed decision edited to read
    as a pass is refused the same way: its pass bits are never returned."""
    import shutil

    from oal.program import f_audit, f_export

    cfg = corpus[0]
    run = _copy_run(corpus, tmp_path / "run")
    rows = F.read_jsonl(run / "rows.jsonl")
    have = Counter((r["fork"]["audit"]["split"], r["stratum"]) for r in rows)
    real_quotas = F.quotas
    monkeypatch.setattr(F, "quotas", lambda c, t: {k: have.get(k, 0) for k in real_quotas(c, t)})
    _bound_finalize(run, cfg, monkeypatch, tmp_path)
    build = f_export.current_build()
    original = json.loads((run / "freeze.json").read_text())
    # Untouched, the decision admits C on every path.
    assert f_audit.completed_decision(run, cfg)["sealed"] == original["sealed"]
    assert f_audit.verify_problems(run, cfg) == []
    assert f_audit.c_admission(run, cfg, production=False, build=build)[0] == []
    assert f_export.freeze_problems(original, run, production=False) == []
    f_export.open_split(run, "train", production=False, build=build)
    for path in DECIDING_FIELDS:
        d = tmp_path / ("flip-" + "-".join(path).replace("/", "_"))
        shutil.copytree(run, d)
        doc = json.loads((d / "freeze.json").read_text())
        _set(doc, path, _flip(_get(doc, path)))
        (d / "freeze.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        name = ".".join(path)
        with pytest.raises(F.Refused, match="never recomputed or replaced"):
            f_audit.completed_decision(d, cfg)
        assert any(p.startswith("decision: ") for p in f_audit.verify_problems(d, cfg)), name
        assert F.main(["verify", str(d)]) == 3, name
        problems = f_audit.c_admission(d, cfg, production=False, build=build)[0]
        assert any("decision: " in p for p in problems), name
        assert F.main(["c-admission", str(d), "--development"]) == 3, name
        assert any(
            p.startswith("decision: ") for p in f_export.freeze_problems(doc, d, production=False)
        ), name
        with pytest.raises(f_export.ExportError, match="decision: "):
            f_export.open_split(d, "train", production=False, build=build)
        if path[0] != "sealed":  # an edited field is named (never its value)
            assert name in "; ".join(f_audit.decision_problems(d, doc)), name
        shutil.rmtree(d)

    # The reviewer's case: a failed decision whose released bits were edited to a pass.
    monkeypatch.undo()
    d = _generation_copy(corpus, tmp_path / "failed")
    failing = _evidence()
    failing["checks"][2]["status"] = "fail"
    _audit_fixture(monkeypatch, failing)
    assert F.main(["audit", str(d), "--jobs", "1"]) == 3
    doc = json.loads((d / "freeze.json").read_text())
    doc["checks"]["leakage"]["3"]["status"] = "pass"
    doc["reasons"] = []
    (d / "freeze.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    _no_second_adjudication(monkeypatch)
    with pytest.raises(F.Refused, match=r"checks\.leakage\.3\.status"):
        f_audit.completed_decision(d, F.load_config())
    assert F.main(["audit", str(d), "--jobs", "1"]) == 2
    assert F.main(["verify", str(d)]) == 3
    assert F.main(["c-admission", str(d), "--development"]) == 3


# ----------------------------------------------------------------------------
# One decision per program freeze, recorded outside the corpus directory (F2)
# ----------------------------------------------------------------------------

EVAL_FP = "e" * 64


def _eval_bound(monkeypatch, tmp_path: Path, mode: str = "eval") -> Path:
    """Every directory bound to one program freeze of `mode` in tmp_path/program (what run_f.sh
    makes with program_freeze before each step). Returns the program directory."""
    from oal.program import freeze as programfreeze

    program = tmp_path / "program"
    program.mkdir(parents=True, exist_ok=True)
    rec = program / ("freeze.json" if mode == "eval" else "freeze-dev.json")
    rec.write_text(json.dumps({"fingerprint": EVAL_FP, "mode": mode}))
    bound = {"freeze": str(rec), "fingerprint": EVAL_FP, "mode": mode, "frozen": mode == "eval"}
    monkeypatch.setattr(programfreeze, "binding", lambda d: dict(bound))
    return program


def _eval_generation(corpus, dest: Path) -> Path:
    """The fixture's generation in `dest`, its record bound to the program freeze EVAL_FP."""
    d = _generation_copy(corpus, dest)
    rec = json.loads((d / F.GENERATION).read_text())
    rec["binding"]["program_freeze_fingerprint"] = EVAL_FP
    (d / F.GENERATION).write_text(json.dumps(rec))
    return d


def _records(program: Path) -> list[dict]:
    from oal.program import f_audit

    log = program / f_audit.DECISIONS
    out = []
    for line in log.read_text().splitlines() if log.exists() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _held_back_modes(d: Path) -> dict[str, int]:
    """The mode of every entry of F's run directory the release list holds back."""
    import stat

    from oal.program import f_seal

    out = {}
    for p in sorted(d.iterdir()):
        got = f_seal.release_status(f"f/eval/{p.name}" + ("/-" if p.is_dir() else ""))
        if got and got[0] == f_seal.HOLD:
            out[p.name] = stat.S_IMODE(p.stat().st_mode)
            for q in p.rglob("*") if p.is_dir() else []:
                out[str(q.relative_to(d))] = stat.S_IMODE(q.stat().st_mode)
    return out


def _owner_only(d: Path) -> None:
    modes = _held_back_modes(d)
    assert {"rows.jsonl", "ledger.jsonl", "exports", "parents.json", "sealed"} <= set(modes)
    assert all(m in (0o600, 0o700) for m in modes.values()), modes


KILL_POINTS = ("exports", "sealed", "staged", "torn", "recorded", "renamed")


@pytest.mark.parametrize("kill", KILL_POINTS)
def test_a_kill_between_any_two_writes_leaves_no_decision_or_exactly_one(
    corpus, tmp_path, monkeypatch, request, kill
):
    """The writes that make F's decision exist under an evaluation freeze, in order: the
    exports, the sealed document, freeze.json staged, the held-back files restricted, one line
    of the program's decision record (runs/program/f-decisions.jsonl), freeze.json renamed into
    place. A kill before the record's line is complete leaves no decision: the next audit
    completes one (a line cut by the kill stays, apart, and decides nothing). A kill after it
    leaves exactly one, which the next audit keeps and verify verifies, without a second
    adjudication. Either way the program records exactly one decision, the one freeze.json
    holds, and every held-back file is owner-only."""
    import os as _os

    from oal.program import f_audit, f_export, f_seal

    umask = _os.umask(0o022)  # files are created readable by others unless restricted
    request.addfinalizer(lambda: _os.umask(umask))
    program = _eval_bound(monkeypatch, tmp_path)
    d = _eval_generation(corpus, tmp_path / "f" / "eval")
    _audit_fixture(monkeypatch, _evidence())
    real = {"sealed": f_seal.write_sealed, "record": f_audit.record_decision, "os": _os.replace}

    def after(fn):
        def killed(*a, **k):
            fn(*a, **k)
            raise _Killed

        return killed

    def before(*_a, **_k):
        raise _Killed

    def torn(run_dir, released, sha):
        with open(program / f_audit.DECISIONS, "ab") as f:
            f.write(b'{"schema": "oal.f.decision/1", "program_freeze_fing')
        raise _Killed

    def renamed(src, dst):
        real["os"](src, dst)
        if Path(dst).name == "freeze.json":
            raise _Killed

    patch = {
        "exports": (f_export, "write_exports", before),
        "sealed": (f_seal, "write_sealed", after(real["sealed"])),
        "staged": (f_audit, "hold_back", before),
        "torn": (f_audit, "record_decision", torn),
        "recorded": (f_audit, "record_decision", after(real["record"])),
        "renamed": (_os, "replace", renamed),
    }[kill]
    original = getattr(*patch[:2])
    monkeypatch.setattr(*patch)
    with pytest.raises(_Killed):
        f_audit.audit_and_freeze(d, F.load_config(), jobs=1)
    monkeypatch.setattr(*patch[:2], original)
    decided = _records(program)
    assert len(decided) == (1 if kill in ("recorded", "renamed") else 0)
    if decided:
        assert not (d / "freeze.json").exists() or kill == "renamed"
        _no_second_adjudication(monkeypatch)
    assert F.main(["audit", str(d), "--jobs", "1"]) == 0
    after_relaunch = _records(program)
    assert len(after_relaunch) == 1
    doc = json.loads((d / "freeze.json").read_text())
    assert after_relaunch[0]["freeze_sha256"] == _sha(d / "freeze.json")
    assert after_relaunch[0]["commitment"] == doc["sealed"]["commitment"]
    assert after_relaunch[0]["passed"] is True
    if decided:
        assert after_relaunch == decided
    if kill == "torn":  # the fragment is kept on a line of its own
        lines = (program / f_audit.DECISIONS).read_text().splitlines()
        assert len(lines) == 2 and lines[0].endswith("program_freeze_fing")
    assert not (d / f_audit.STAGED).exists()
    assert F.main(["verify", str(d)]) == 0
    _owner_only(d)


def test_a_recorded_decision_stands_whatever_happens_to_the_corpus_directory(
    corpus, tmp_path, monkeypatch, capsys
):
    """Under an evaluation freeze F decides once: with the program's record present, no audit
    of the same work decides again whether freeze.json was deleted, cut or edited, the
    directory deleted, moved aside and generated anew, or the sealed builder called directly.
    Each refusal (exit 2) says that the recorded decision stands and that F is incomplete or
    failed, never to move the corpus away; the record keeps its one line. A development freeze
    keeps no program record, and a development rerun decides again (repeatable)."""
    import shutil

    from oal.program import f_audit

    cfg = F.load_config()
    program = _eval_bound(monkeypatch, tmp_path)
    d = _eval_generation(corpus, tmp_path / "f" / "eval")
    failing = _evidence()
    failing["checks"][2]["status"] = "fail"
    _audit_fixture(monkeypatch, failing)
    assert F.main(["audit", str(d), "--jobs", "1"]) == 3
    (first,) = _records(program)
    assert first["passed"] is False and first["leakage"]["3"] == "fail"
    assert first["freeze_sha256"] == _sha(d / "freeze.json")
    text = (d / "freeze.json").read_bytes()
    _audit_fixture(monkeypatch, _evidence())  # a second adjudication would now pass
    _no_second_adjudication(monkeypatch)
    capsys.readouterr()

    def refused() -> str:
        assert F.main(["audit", str(d), "--jobs", "1"]) == 2
        err = capsys.readouterr().err
        assert "stands" in err and "incomplete or failed" in err, err
        assert "move" not in err, err
        assert _records(program) == [first]
        return err

    assert F.main(["audit", str(d), "--jobs", "1"]) == 3  # kept: a failure stays a failure
    # A directory that holds the decision but was locked is refused as before: its decision is
    # intact, so the refusal does not call F incomplete.
    (d / "model_lock.json").write_text("{}")
    assert F.main(["audit", str(d), "--jobs", "1"]) == 2
    err = capsys.readouterr().err
    assert "never re-audited" in err and "incomplete or failed" not in err, err
    (d / "model_lock.json").unlink()
    (d / "freeze.json").unlink()
    refused()
    (d / "freeze.json").write_bytes(text[: len(text) // 2])
    refused()
    doc = json.loads(text)
    doc["checks"]["leakage"]["3"]["status"] = "pass"
    doc["reasons"] = []
    (d / "freeze.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    refused()
    (d / "freeze.json").write_bytes(text)
    (d / "sealed" / "nonce").write_text("0" * 64 + "\n")
    refused()
    # Moved aside (or deleted) and generated anew at the same place.
    shutil.move(d, tmp_path / "aside")
    with pytest.raises(F.Refused, match="stands"):
        _fixture_run(d)
    assert not any(d.iterdir())  # nothing was generated
    d.rmdir()
    _eval_generation(corpus, d)  # a generation made anyway
    refused()
    # The sealed builder itself, called on the new directory, publishes nothing.
    monkeypatch.undo()
    _eval_bound(monkeypatch, tmp_path)
    _audit_fixture(monkeypatch, _evidence())
    with pytest.raises(F.Refused, match="already records"):
        f_audit.finalize(d, cfg, _evidence())
    assert not (d / "freeze.json").exists() and _records(program) == [first]
    with pytest.raises(F.Refused, match="stands"):
        f_audit.completed_decision(d, cfg)
    # Development: no program record; deleting the decision lets a rerun decide again.
    monkeypatch.undo()
    dev = _eval_bound(monkeypatch, tmp_path / "dev", mode="dev")
    e = _eval_generation(corpus, tmp_path / "dev" / "f" / "dev")
    _audit_fixture(monkeypatch, failing)
    assert F.main(["audit", str(e), "--jobs", "1"]) == 3
    (e / "freeze.json").unlink()
    _audit_fixture(monkeypatch, _evidence())
    assert F.main(["audit", str(e), "--jobs", "1"]) == 0
    assert not (dev / f_audit.DECISIONS).exists()


def test_every_bit_of_the_programs_decision_line_is_checked(corpus, tmp_path, monkeypatch):
    """The program's record of F's decision was compared with freeze.json by its hash and its
    commitment only: a failed decision's line edited to `passed: true` and leakage check 3
    `pass` went unnoticed, and C's admission record republished it. Every bit of the line is
    compared now (the pass bit, status, leakage, integrity, quotas): an edited one is named
    and verify fails (exit 3)."""
    from oal.program import f_audit

    program = _eval_bound(monkeypatch, tmp_path)
    d = _eval_generation(corpus, tmp_path / "f" / "eval")
    failing = _evidence()
    failing["checks"][2]["status"] = "fail"
    _audit_fixture(monkeypatch, failing)
    assert F.main(["audit", str(d), "--jobs", "1"]) == 3
    doc = json.loads((d / "freeze.json").read_text())
    log = program / f_audit.DECISIONS
    text = log.read_text()
    (first,) = _records(program)
    assert first["passed"] is False and f_audit.decision_problems(d, doc) == []
    for field, value in (
        ("passed", True),
        ("leakage", {**first["leakage"], "3": "pass"}),
        ("status", "passed"),
        ("integrity", {**(first["integrity"] or {}), "edited": True}),
        ("quotas_met", not first["quotas_met"]),
    ):
        assert value != first[field]
        log.write_text(json.dumps({**first, field: value}, sort_keys=True) + "\n")
        problems = "; ".join(f_audit.decision_problems(d, doc))
        assert f"differs from it in {field}" in problems, (field, problems)
        assert F.main(["verify", str(d)]) == 3, field
    log.write_text(text)
    assert f_audit.decision_problems(d, doc) == []


def test_the_audit_refuses_a_generation_it_is_not_bound_to(corpus, tmp_path):
    """The sealed builder runs on a complete generation bound to its own configuration and
    program freeze only; anything else is refused (exit 2), as is a used corpus."""
    from oal.program import f_audit

    d = _generation_copy(corpus, tmp_path / "run")
    other = tmp_path / "other.toml"
    other.write_text(F.CONFIG.read_text().replace("seed = 20261214", "seed = 1"))
    with pytest.raises(F.Refused, match="config_sha256"):
        f_audit.audit_and_freeze(d, F.load_config(other), jobs=1)
    assert F.main(["audit", str(d), "--config", str(other), "--jobs", "1"]) == 2
    (d / "freeze-binding.json").write_text(json.dumps({"fingerprint": "f" * 64}))
    with pytest.raises(F.Refused, match="program_freeze_fingerprint"):
        f_audit.audit_and_freeze(d, F.load_config(), jobs=1)
    (d / "freeze-binding.json").unlink()
    (d / "model_lock.json").write_text("{}")
    assert F.main(["audit", str(d), "--jobs", "1"]) == 2
    (d / "model_lock.json").unlink()
    (d / "rows.jsonl").write_bytes(b"")
    with pytest.raises(F.Refused, match="rows.jsonl is not the file"):
        f_audit.audit_and_freeze(d, F.load_config(), jobs=1)
    assert not (d / "freeze.json").exists()


def test_the_dry_run_result_is_json_alone_and_read_back_as_its_rental_condition(tmp_path, capsys):
    """run_f.sh keeps the dry run's JSON object alone in dryrun.json (its verdict line goes to
    stderr) and reads it back: pass only when it passed, resumed in a fresh process and ran on
    the frozen Qwen export; exit 3 otherwise."""
    from oal.program import f_audit

    d = tmp_path / "run"
    d.mkdir()
    frozen = "d" * 64
    (d / "freeze.json").write_text(json.dumps({"exports": {"qwen": {"dataset_sha256": frozen}}}))
    good = {
        "passed": True,
        "checks": {"resumed_in_fresh_process": True, "weighted_loss_matches": True},
        "dataset": {"dataset_sha256": frozen},
    }
    out = tmp_path / "dryrun.out"

    def record(doc, tail="PASS - pipeline correctness only\n"):
        out.write_text(json.dumps(doc, indent=2) + "\n" + tail)
        return F.main(["dryrun-record", str(d), str(out)])

    assert record(good) == 0
    assert json.loads((d / "dryrun.json").read_text()) == good  # JSON alone
    assert f_audit.dryrun_condition(d)[0] == "pass"
    assert '"dryrun": "pass"' in capsys.readouterr().err
    failed = good | {"passed": False, "checks": good["checks"] | {"weighted_loss_matches": False}}
    assert record(failed, "FAIL - pipeline correctness only\n") == 3
    assert f_audit.dryrun_condition(d) == ("fail", "dryrun.json: weighted_loss_matches failed")
    not_fresh = good | {"checks": {"resumed_in_fresh_process": False}}
    assert record(not_fresh) == 3
    other = good | {"dataset": {"dataset_sha256": "e" * 64}}
    assert record(other) == 3 and f_audit.dryrun_condition(d)[0] == "unverified"
    # Output that is not one object and its verdict is refused, and nothing is written.
    (d / "dryrun.json").unlink()
    assert record(good, "PASS - pipeline correctness only\nmore\n") == 2
    out.write_text("Traceback (most recent call last):\n")
    assert F.main(["dryrun-record", str(d), str(out)]) == 2
    assert not (d / "dryrun.json").exists()
    assert f_audit.dryrun_condition(d)[0] == "unverified"
    # A file holding the verdict line after the object (the old runner's) is not JSON: fail.
    (d / "dryrun.json").write_text(json.dumps(good) + "\nPASS - pipeline correctness only\n")
    assert f_audit.dryrun_condition(d)[0] == "fail"
    runner = (F.PROGRAM / "run_f.sh").read_text()
    assert '>"$OUT/dryrun.json"' not in runner and "f_corpus dryrun-record" in runner


def test_a_recorded_dry_run_is_read_back_and_never_rerun(tmp_path, capsys):
    """Once the exact-resume dry run's result is recorded on the frozen export, a relaunched
    run_f.sh reads it back (`dryrun-record RUN` without an output) and never runs or removes
    it: a failure stays a failure. Without a recorded result the read-back refuses (exit 2)."""
    from oal.program import f_audit

    d = tmp_path / "run"
    d.mkdir()
    frozen = "d" * 64
    (d / "freeze.json").write_text(json.dumps({"exports": {"qwen": {"dataset_sha256": frozen}}}))
    assert F.main(["dryrun-record", str(d)]) == 2
    failed = {
        "passed": False,
        "checks": {"resumed_in_fresh_process": True, "weighted_loss_matches": False},
        "dataset": {"dataset_sha256": frozen},
    }
    out = tmp_path / "dryrun.out"
    out.write_text(json.dumps(failed) + "\nFAIL - pipeline correctness only\n")
    assert F.main(["dryrun-record", str(d), str(out)]) == 3
    recorded = (d / f_audit.DRYRUN_FILE).read_bytes()
    assert F.main(["dryrun-record", str(d)]) == 3
    assert (d / f_audit.DRYRUN_FILE).read_bytes() == recorded
    assert '"dryrun": "fail"' in capsys.readouterr().err
    runner = (F.PROGRAM / "run_f.sh").read_text()
    assert "if [[ $DRYRUN == 1 && -f $OUT/dryrun.json ]]; then" in runner
    assert 'program_py -m oal.program.f_corpus dryrun-record "$OUT"\n' in runner
    assert not [ln for ln in runner.splitlines() if "rm " in ln and "dryrun.json" in ln]


def test_progress_is_elapsed_time_on_a_wall_clock_cadence(tmp_path):
    """Progress lines come from a clock, never from the batch loop: none at all for
    a run shorter than the cadence, whatever the number of parents and batches, and with a
    short cadence each line carries the nominal elapsed time and nothing else."""
    _need_native()
    cfg = F.load_config()
    logs = {}
    for name, n, cadence in (("a", 8, 1e9), ("b", 4, 1e9), ("c", 8, 0.05)):
        lines: list[str] = []
        F.run(cfg, "development", tmp_path / name, jobs=1, max_parents=n,
              log=lambda *a, _l=lines, **k: _l.append(a[0]), progress_s=cadence)  # fmt: skip
        logs[name] = lines
    assert logs["a"] == logs["b"] == []
    assert logs["c"], "a run of several batches outlasts a 0.05 s cadence"
    for i, line in enumerate(logs["c"], start=1):
        assert json.loads(line) == {"elapsed_s": round(i * 0.05, 3)}, line


def test_the_ledger_and_counts_do_not_depend_on_the_workers(tmp_path):
    """A generation that fills every quota stops at the parent that fills the last one, as a
    serial run does: the parents after it in the last batch are not recorded. The rows, the
    tensors, the ledger, parents_considered and the counts are then the same for any --jobs, so
    a restarted or resumed generation reproduces them whatever its workers (before, the ledger
    kept a tail of quota_full_parent entries as long as the batch, 4 x jobs)."""
    _need_native()
    cfg = F.load_config()
    seen = {}
    for jobs in (1, 3):
        out = tmp_path / f"j{jobs}"
        F.run(cfg, "development", out, jobs=jobs, log=lambda *a, **k: None, progress_s=0)
        sealed = json.loads((out / F.RUN_SEALED).read_text())
        assert all(json.loads((out / "run.json").read_text())["quotas_met"].values())
        seen[jobs] = (
            [(out / n).read_bytes() for n in ("rows.jsonl", "ledger.jsonl", "tensors.npz")],
            sealed["parents_considered"],
            sealed["stats"],
        )
    assert seen[1] == seen[3]
    ledger = [json.loads(line) for line in (tmp_path / "j1" / "ledger.jsonl").open()]
    last = max(e["index"] for e in ledger)
    assert seen[1][1] == last - min(e["index"] for e in ledger) + 1


def test_refusals_exit_2_and_checks_exit_3_never_a_bare_system_exit(tmp_path, capsys):
    """The program's exit codes: a refused input exits 2 with its reason, never as
    SystemExit(str) (exit 1, an infrastructure failure the launcher would retry)."""
    out = tmp_path / "run"
    rc = F.main(["run", "--profile", "production", "--out", str(out), "--tier", "smoke"])
    assert rc == 2 and "not allowed" in capsys.readouterr().err
    assert not out.exists() or not any(out.iterdir())
    bad = tmp_path / "bad.toml"
    bad.write_text("schema = 1\n")
    assert F.main(["verify", str(out), "--config", str(bad)]) == 2
    assert F.main(["audit", str(tmp_path / "nothing")]) == 2
    assert issubclass(F.Refused, ValueError) and not issubclass(F.Refused, SystemExit)


@pytest.mark.parametrize("module", ["f_audit", "f_check8", "f_export"])
def test_an_f_library_module_has_no_command_line_that_could_read_as_a_pass(module):
    """`python -m oal.program.f_audit verify RUN` used to print nothing and exit 0.
    Every F module without a command line of its own refuses (exit 2) and names the real
    commands."""
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, "-m", f"oal.program.{module}", "verify", "somewhere"],
        cwd=F.REPO / "python",
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 2, r.stderr
    assert "python -m oal.program.f_corpus verify RUN" in r.stderr and r.stdout == ""
