"""Experiment F: the fork-v1/2 label, the keyed sampler and its tiers, the regime mix, the
judgment and hardware strata, a small native corpus run, double assembly, the leakage checks,
the sealed baselines, the rental gates and the freeze. Development seeds only."""

from __future__ import annotations

import json
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from oal.env import native_available
from oal.program import f_corpus as F
from oal.qwen.dataset import split_of
from oal.ranker.demonstrations import (
    FORK_V1_REVISION,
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
    with pytest.raises(SystemExit):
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
    with pytest.raises(SystemExit, match="judgment"):
        F.check_judgment_binary(cfg, F.oal_binary())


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


def test_double_assembly_freeze_gates_and_sealed_baselines(corpus):
    from oal.program import f_audit, f_score

    cfg, out, _ = corpus
    a = F.assemble(out, out / "x", cfg)
    b = F.assemble(out, out / "y", cfg)
    for k in ("dataset_sha256", "split_sha256", "numeric_sha256", "row_hashes_sha256"):
        assert a[k] == b[k]
    ok = f_audit.audit_and_freeze(out, cfg, jobs=2, sample=0.2)
    assert ok
    freeze = json.loads((out / "freeze.json").read_text())
    schema = json.loads((F.PROGRAM / "f_freeze.schema.json").read_text())
    assert set(schema["required"]) <= set(freeze)
    for key, sub in schema["properties"].items():
        if isinstance(sub, dict) and "required" in sub:
            assert set(sub["required"]) <= set(freeze[key]), key
    assert freeze["schema"] == schema["properties"]["schema"]["const"]
    assert freeze["status"] == "development" and freeze["tier"] == "smoke"
    assert freeze["teacher"]["revision"] == "fork-v1/2"
    assert freeze["teacher"]["tie_break"] == ["rule", "input_bytes", "index"]
    probe = freeze["checks"]["regeneration"]["selected_barrier_probe"]
    assert probe["swap_identical"] and probe["salt0_identity"] and probe["scenario_name_invariant"]
    assert freeze["checks"]["double_assembly"]["identical"]
    # Gates: machine-checked, and a development smoke corpus can never be eligible.
    gates = freeze["rental"]["corpus_gates"]["checks"]
    assert set(gates) >= {"index_decided_share", "largest_action_type_share", "test_decisive"}
    assert not gates["tier"]["pass"] and freeze["rental"]["decision"] == "no-go"
    # The baseline table is sealed: freeze.json holds only its hash.
    sealed = freeze["hashes"]["baselines_sealed"]
    assert (out / sealed["path"]).is_file() and "table" not in json.dumps(freeze["rental"])
    assert sealed["sha256"] == f_score.seal(out)["sha256"]  # deterministic
    leak = json.loads((out / "audit" / "leakage.json").read_text())["checks"]
    assert len(leak) == 10
    assert {c["status"] for c in leak} <= {"pass", "not_applicable"}
    assert f_audit.verify_freeze(out, cfg)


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
