"""Experiment F: the fork-v1 label, the keyed sampler, a small native corpus run, double
assembly, the leakage checks and the freeze. Development seeds only."""

from __future__ import annotations

import json

import pytest

from oal.env import native_available
from oal.program import f_corpus as F
from oal.qwen.dataset import split_of
from oal.ranker.demonstrations import fork_v1_label, validate_fork


def cand(i, share, receipt=(0, 0, 0, 0), trouble=(0, 0, 0, 0), violation=(0, 0, 0, 0), b=0):
    return {
        "id": i,
        "input_bytes": b,
        "share": list(share),
        "receipt": list(receipt),
        "trouble": list(trouble),
        "violation": list(violation),
    }


S = (0.5, 0.5, 0.5, 0.5)


@pytest.mark.parametrize(
    ("cands", "target", "decided_by"),
    [
        ([cand(0, S), cand(1, (0.5, 0.5, 0.5, 0.75))], 1, "share"),
        ([cand(0, S), cand(1, S, receipt=(1, 0, 0, 0))], 1, "receipt"),
        ([cand(0, S, trouble=(1, 0, 0, 0)), cand(1, S)], 1, "trouble"),
        ([cand(0, S, b=5), cand(1, S)], 1, "input_bytes"),
        ([cand(0, S), cand(1, S)], 0, "index"),
        ([cand(0, (1, 1, 1, 1), violation=(0, 1, 0, 0)), cand(1, S)], 1, "only"),
        ([cand(0, S), cand(1, (0.5, 0.5, 0.5, 0.5 + 1e-12))], 0, "index"),  # within tolerance
    ],
)
def test_fork_v1_tie_break(cands, target, decided_by):
    label = fork_v1_label(cands)
    assert (label["target"], label["decided_by"]) == (target, decided_by)


def test_rows_where_every_candidate_violates_are_rejected():
    assert (
        fork_v1_label([cand(0, S, violation=(1, 0, 0, 0)), cand(1, S, violation=(0, 0, 0, 1))])
        is None
    )


def test_validate_fork_recomputes_the_label():
    cands = [cand(0, S), cand(1, S, receipt=(1, 1, 0, 0))]
    fork = {
        "revision": "fork-v1/1",
        "salts": [1, 2, 3, 4],
        "tie_tolerance": 1e-9,
        "candidates": cands,
        "label": fork_v1_label(cands),
    }
    assert validate_fork(fork, [0, 1], 1) == []
    assert any("not the fork-v1 label" in e for e in validate_fork(fork, [0, 1], 0))
    assert any("every menu id" in e for e in validate_fork(fork, [0, 1, 2], 1))
    assert any("k_effective = 1" in e for e in validate_fork(fork | {"salts": [1]}, [0, 1], 1))


def test_assignment_is_keyed_on_the_parent_only():
    cfg = F.load_config()
    a = [F.assign(cfg, str(p)) for p in range(1000, 1200)]
    b = [F.assign(cfg, str(p), {}) for p in range(1000, 1200)]
    assert a == b
    strata = {x.stratum for x in a}
    assert {"A1", "A2", "A3"} <= strata
    for x in a:
        if x.kind == "ordinary":
            assert x.split == split_of(x.parent)
    # Quotas sum to the protocol's totals.
    q = F.quotas(cfg, "production")
    assert sum(v for (s, _), v in q.items() if s == "train") == 3584
    assert sum(v for (s, _), v in q.items() if s == "dev") == 768
    assert sum(v for (s, _), v in q.items() if s == "test") == 768
    assert sum(v for (s, _), v in q.items() if s.startswith("holdout-")) == 512


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    if not native_available():
        pytest.skip("oal_engine is not built")
    if not F.oal_binary().exists():
        pytest.skip("oal binary not built (set OAL_BIN or CARGO_TARGET_DIR)")
    out = tmp_path_factory.mktemp("f") / "run"
    cfg = F.load_config()
    info = F.run(cfg, "development", out, jobs=2, max_parents=10, log=lambda *a, **k: None)
    return cfg, out, info


def test_small_native_corpus_run(corpus):
    _cfg, out, info = corpus
    rows = F.read_jsonl(out / "rows.jsonl")
    ledger = F.read_jsonl(out / "ledger.jsonl")
    assert rows and info["stats"]["processed"] > 0
    assert info["source"] == "integration"
    per_parent = {}
    for r in rows:
        per_parent[r["parent"]] = per_parent.get(r["parent"], 0) + 1
        assert r["teacher"] == "fork-v1" and r["fork"]["salts"] == [1, 2, 3, 4]
        assert r["target"] == r["fork"]["label"]["target"]
        assert (
            validate_fork(r["fork"], [c["id"] for c in r["local"]["candidates"]], r["target"]) == []
        )
        assert len(r["local"]["candidates"]) >= 2
        assert r["fork"]["audit"]["prefork_all_slots_identical"]
        assert r["fork"]["audit"]["join_errors"] == []
        assert r["fork"]["audit"]["candidate_applied"]
    assert max(per_parent.values()) <= 4
    # Parents in index order, and every one accounted for in the ledger.
    idx = [e["index"] for e in ledger if e["kind"] == "parent"]
    assert idx == sorted(idx) and len(idx) == info["parents_considered"]
    assert {e["status"] for e in ledger if e["kind"] == "parent"} <= {
        "processed", "stratum_unavailable", "quota_full_parent", "generator_rejected",
        "engine_error",
    }  # fmt: skip
    assert info["shortfall"]["train/judgment"]["accepted"] == 0  # a missing stratum


def test_double_assembly_and_freeze(corpus):
    from oal.program import f_audit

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
    assert freeze["status"] == "development"
    assert freeze["teacher"]["k_effective"] == 4
    assert freeze["checks"]["regeneration"]["passed"]
    assert freeze["checks"]["double_assembly"]["identical"]
    leak = json.loads((out / "audit" / "leakage.json").read_text())["checks"]
    assert len(leak) == 10
    assert {c["status"] for c in leak} <= {"pass", "not_applicable"}
    assert f_audit.verify_freeze(out, cfg)


def test_leakage_checks_catch_a_tampered_row(corpus):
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
