"""Experiment C's fitting inputs, learner lock and learner check (rulings A and B of
docs/amendments-before-freeze.md): oal.program.c_corpus and oal.program.c_lock, and the run's
order of fit, lock and evaluation.

Fixtures are development parents only (the integration and judgment_dev namespaces); no number
here is a result. Native tests skip when the native module or `oal-judgment` is not built."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from oal.program import c_judgment as c
from oal.program import c_lock

REPO = Path(__file__).resolve().parents[2]
RULES = {"rstar": "edf_pull", "rstar_age": "edf_pull_age[b=0.5]"}


def _need_native():
    pytest.importorskip("oal_engine")


def _binary() -> Path | None:
    cands = [os.environ.get("OAL_JUDGMENT_BIN")]
    if os.environ.get("OAL_BIN"):
        cands.append(str(Path(os.environ["OAL_BIN"]).parent / "oal-judgment"))
    if os.environ.get("CARGO_TARGET_DIR"):
        cands.append(str(Path(os.environ["CARGO_TARGET_DIR"]) / "release" / "oal-judgment"))
    cands.append(str(REPO / "target" / "release" / "oal-judgment"))
    for x in cands:
        if x and Path(x).is_file() and os.access(x, os.X_OK):
            return Path(x)
    return None


# ----- F's exports as C reads them ----------------------------------------------------------


@pytest.fixture(scope="module")
def f_exports():
    """F rows of every ordinary stratum on integration parents F assigns to train and to dev,
    produced by F's own per-parent function, and the two Export objects a verified
    open_split would return."""
    from oal.program import f_corpus as F
    from oal.program import f_export
    from oal.qwen.dataset import example_id

    _need_native()
    if not F.judgment_binary(F.oal_binary()).exists():
        pytest.skip("oal-judgment not built")
    cfg = F.load_config()
    want = {(s["name"], sp) for s in F.ordinary(cfg) for sp in ("train", "dev")}
    picked = {}
    for p in range(1000, 2000):
        a = F.assign(cfg, str(p))
        key = (a.stratum, a.split)
        if a.kind == "ordinary" and key in want and key not in picked:
            picked[key] = a
        if len(picked) == len(want):
            break
    assert set(picked) == want
    out = {"train": ([], []), "dev": ([], [])}
    for (_stratum, split), a in sorted(picked.items()):
        task = {
            "rule": cfg["_rules"]["rstar"],
            "salts": [1, 2, 3, 4],
            "decision_roles": ["D", "E", "F"],
            "min_feasible_actions": 2,
            "max_decisions_per_parent": 2,
            "max_length": 3008,
            "oal_bin": str(F.oal_binary()),
            "fork_workers": 1,
            "source": "integration",
            "qwen_decisive_train": 3.0,
            "index": int(a.parent),
            "seed": int(a.parent),
        } | F.stratum_task(cfg, a)
        res = F._process_parent(task)
        assert res["status"] == "processed", res
        for r in res["rows"]:
            if r["status"] == "ok":
                out[split][0].append(r["row"])
                out[split][1].append(r["tensors"])
    exports = {}
    for split, (rows, tens) in out.items():
        assert {r["stratum"] for r in rows} == {s["name"] for s in F.ordinary(cfg)}
        tensors = {k: np.stack([t[k] for t in tens]) for k in F.OBS}
        manifest = {"split": split, "example_ids": [example_id(r) for r in rows]}
        exports[split] = f_export.Export(split, rows, tensors, None, manifest, {})
    return exports


def _copy(ex, **over):
    import copy

    from oal.program import f_export

    d = {
        "split": ex.split,
        "rows": copy.deepcopy(ex.rows),
        "tensors": {k: v.copy() for k, v in ex.tensors.items()},
        "numeric_path": ex.numeric_path,
        "manifest": copy.deepcopy(ex.manifest),
        "freeze": ex.freeze,
    }
    return f_export.Export(**(d | over))


def test_the_fitting_inputs_join_by_example_id_and_native_key_and_verify_the_menu(f_exports):
    """Ruling A: every row is joined to its tensors by example id and native decision key, its
    stored tensors must be the contract encoding of its stored record, and the record's menu,
    the valid mask and the forked candidates must be the same entries. Each defect refuses."""
    from oal.program import c_corpus

    ex = f_exports["train"]
    fs = c_corpus.from_export(ex, RULES)
    assert len(fs) == len(ex.rows) and fs.ids == ex.manifest["example_ids"]
    assert [k[0] for k in fs.keys] == [int(r["parent"]) for r in ex.rows]
    bad = _copy(ex)
    bad.manifest["example_ids"] = list(reversed(bad.manifest["example_ids"]))
    with pytest.raises(c_corpus.CorpusRefused, match="example id"):
        c_corpus.from_export(bad, RULES)
    bad = _copy(ex)
    bad.rows[0]["decision"] = "n0s0"
    with pytest.raises(c_corpus.CorpusRefused, match="native key"):
        c_corpus.from_export(bad, RULES)
    bad = _copy(ex)
    bad.tensors["candidates"][1] += 0.25
    with pytest.raises(c_corpus.CorpusRefused, match="not the encoding"):
        c_corpus.from_export(bad, RULES)
    bad = _copy(ex)
    bad.rows[2]["fork"]["candidates"] = bad.rows[2]["fork"]["candidates"][:-1]
    with pytest.raises(c_corpus.CorpusRefused, match="menu mismatch"):
        c_corpus.from_export(bad, RULES)
    bad = _copy(ex)
    r0 = bad.rows[0]["fork"]
    r0["rule_action"] = (r0["rule_action"] + 1) % len(bad.rows[0]["local"]["candidates"])
    with pytest.raises(c_corpus.CorpusRefused, match="F stored r"):
        c_corpus.from_export(bad, RULES)


def test_the_fallback_is_the_age_rule_on_judgment_and_the_base_rule_elsewhere(f_exports):
    """Each view's fallback is the stratum's rule on that view's projected record: R*age on the
    judgment stratum, R* elsewhere. The views are the one projection C uses everywhere."""
    import oal_engine

    from oal.program import c_corpus

    for ex in f_exports.values():
        fs = c_corpus.from_export(ex, RULES)
        assert "judgment" in fs.strata and set(fs.strata) - {"judgment"}
        for i, row in enumerate(ex.rows):
            rec = json.dumps(row["local"])
            spec = RULES["rstar_age"] if row["stratum"] == "judgment" else RULES["rstar"]
            assert c_corpus.fallback_spec(row["stratum"], RULES) == spec
            for t in c_corpus.TREATMENTS:
                proj = oal_engine.project_record(rec, t)
                assert fs.fallback[t][i] == oal_engine.rule_choice(spec, proj)
                if t != "full":
                    assert fs.fallback[t][i] == oal_engine.rule_choice(f"{spec}+{t}", rec)
                tt = oal_engine.record_tensors(proj)
                for k in c_corpus.OBS:
                    assert np.array_equal(fs.views[t][k][i], np.asarray(tt[k])), (t, k)
        # The other stratum's rule would differ somewhere: the choice by stratum matters.
        swapped = {"rstar": RULES["rstar_age"], "rstar_age": RULES["rstar"]}
        with pytest.raises(c_corpus.CorpusRefused):
            c_corpus.from_export(ex, swapped)


def test_all_three_views_share_the_four_fork_means_and_ignore_row_weights(f_exports):
    """The same four-fork candidate means for every view; F's row weights (the Qwen trainer's
    decisive up-weighting) never reach the ranker's data, which keeps uniform bootstraps and an
    unweighted loss."""
    from oal.program import c_corpus

    ex = f_exports["train"]
    fs = c_corpus.from_export(ex, RULES)
    ds = {t: fs.dataset(t) for t in c_corpus.TREATMENTS}
    for k in ("ontime", "trouble", "share", "share_std", "forked"):
        a = getattr(ds["full"], k)
        for t in ("no_fresh", "no_msgs"):
            assert np.array_equal(a, getattr(ds[t], k), equal_nan=True), (k, t)
    for i, row in enumerate(ex.rows):
        for cand in row["fork"]["candidates"]:
            j = int(cand["id"])
            assert ds["full"].share[i, j] == pytest.approx(np.mean(cand["share"]))
            assert ds["full"].ontime[i, j] == pytest.approx(np.mean(cand["receipt"]))
    heavy = _copy(ex)
    for r in heavy.rows:
        r["weight"] = 7.0
    fs2 = c_corpus.from_export(heavy, RULES)
    for t in c_corpus.TREATMENTS:
        assert all(
            np.array_equal(v, fs2.dataset(t).arrays()[k], equal_nan=True)
            for k, v in ds[t].arrays().items()
        )


def test_c_opens_only_fs_train_and_dev_exports_and_checks_counts_strata_and_namespaces(
    f_exports, monkeypatch, tmp_path
):
    """C reads F only through open_split, only train and dev, production for evaluation. A
    production load needs the registered 3,584 and 768 decisions; the loader ids must be F's
    assignment of that split and outside C's evaluation namespace."""
    from oal.program import c_corpus, f_export

    calls = []

    def spy(run_dir, split, *, production=True, build=None):
        calls.append((split, production))
        if split not in f_export.FIT_SPLITS:
            raise AssertionError("C asked for a sealed split")
        return f_exports[split]

    monkeypatch.setattr(f_export, "open_split", spy)
    (tmp_path / "freeze.json").write_text("{}")
    for s in f_export.FIT_SPLITS:
        (tmp_path / "exports" / s).mkdir(parents=True)
        (tmp_path / "exports" / s / "manifest.json").write_text("{}")
    splits, source = c_corpus.load(tmp_path, RULES, production=False)
    assert set(splits) == {"train", "dev"}
    assert calls == [("train", False), ("dev", False)]
    assert source["exports"]["train"]["rows"] == len(f_exports["train"].rows)
    calls.clear()
    with pytest.raises(c_corpus.CorpusRefused, match="not 3584"):
        c_corpus.load(tmp_path, RULES, production=True)
    assert calls == [("train", True), ("dev", True)]
    with pytest.raises(c_corpus.CorpusRefused, match="evaluation namespace integration"):
        c_corpus.load(tmp_path, RULES, production=False, eval_namespaces=("integration",))
    monkeypatch.setattr(
        f_export,
        "open_split",
        lambda run_dir, split, **k: f_exports["dev" if split == "train" else "train"],
    )
    with pytest.raises(c_corpus.CorpusRefused, match="not F's train assignment"):
        c_corpus.load(tmp_path, RULES, production=False)

    def refuse(run_dir, split, **k):
        raise f_export.ExportError("refused: check 8 failed")

    monkeypatch.setattr(f_export, "open_split", refuse)
    with pytest.raises(c_corpus.CorpusRefused, match="check 8"):
        c_corpus.load(tmp_path, RULES, production=True)


def test_a_production_load_refuses_parents_outside_fs_eligible_source(monkeypatch, tmp_path):
    """C's production fitting parents must be F's eligible production source, joined by parent
    seed: a row of a demonstration parent below index 4,096 (the prefix entry 185 excludes) is
    refused whatever split, stratum or index it claims. The parents here are ids only: no
    parent is generated."""
    from oal.env import demo_seeds
    from oal.program import c_corpus, f_export
    from oal.program import f_corpus as F

    cfg = F.load_config()
    strata = sorted(s["name"] for s in F.ordinary(cfg))
    excluded, first = (int(s) for s in demo_seeds([4_095, 4_096]))

    def fit_split(ex, rules):
        keys = [(p, 0, 0) for p in ex]
        return c_corpus.FitSplit(
            split="x",
            ids=[str(k) for k in keys],
            keys=keys,
            strata=strata,
            views={},
            fallback={},
            forked=np.zeros(0),
            targets={},
            violation=np.zeros(0),
            source={"rows_by_stratum": dict.fromkeys(strata, 1), "parents": len(keys)},
        )

    monkeypatch.setattr(f_export, "open_split", lambda run_dir, split, **k: [excluded, first])
    monkeypatch.setattr(c_corpus, "from_export", fit_split)
    with pytest.raises(c_corpus.CorpusRefused, match="not in F's production source") as e:
        c_corpus.load(tmp_path, RULES, production=True)
    named = re.findall(
        r"(\w+): (\d+) parents \(([\d, ]+)\) are not in F's production", str(e.value)
    )
    assert named == [("train", "1", str(excluded)), ("dev", "1", str(excluded))]
    monkeypatch.setattr(f_export, "open_split", lambda run_dir, split, **k: [first])
    with pytest.raises(c_corpus.CorpusRefused) as e:
        c_corpus.load(tmp_path, RULES, production=True)
    assert "production source" not in str(e.value)  # refused only for its counts and splits


# ----- the learner lock ---------------------------------------------------------------------


def _lock(tmp_path: Path, **over) -> dict:
    (tmp_path / "models").mkdir(exist_ok=True)
    models = {}
    for t in c.TREATMENTS:
        f = tmp_path / "models" / f"ranker_{t}_s2101.pt"
        f.write_bytes(t.encode())
        models[f"ranker_{t}_s2101"] = {
            "path": f"models/{f.name}",
            "sha256": c_lock.file_sha256(f),
            "treatment": t,
            "seed": 2101,
        }
    kw = {
        "profile": "dev",
        "source": {"source": "f_frozen_corpus", "freeze_sha256": "a" * 64},
        "training": {"train": {"decisions": 128}, "dev": {"decisions": 32}},
        "rules": dict(RULES),
        "build": {"oal_judgment_sha256": "b" * 64},
        "learner": {"seeds": [2101], "epochs": 60},
        "preprocessing": {"scheme": "fixture", "fitted_statistics": None},
        "models": models,
        "thresholds": {
            t: {"std_max": 0.025, "margin_min": 0.0, "trouble_max": 0.1} for t in c.TREATMENTS
        },
        "tables": {t: [{"std_max": 0.025}] for t in c.TREATMENTS},
        "selection_rule": c.SELECTION_RULE,
        "check8": {"status": "pass"},
    }
    return c_lock.build(**(kw | over))


def test_the_learner_lock_is_written_once_and_any_change_is_refused(tmp_path):
    """Ruling A: weights, preprocessing, thresholds, selection tables, training ids and source
    hashes are locked; a lock is never rewritten, and a changed field, model file, source or
    build is refused on resume."""
    lock = _lock(tmp_path)
    assert c_lock.problems(lock) == []
    path = c_lock.write(tmp_path, lock)
    assert c_lock.write(tmp_path, lock) == path  # the identical lock: a resume
    other = _lock(
        tmp_path,
        thresholds={
            t: {"std_max": 0.05, "margin_min": 0.0, "trouble_max": 0.1} for t in c.TREATMENTS
        },
    )
    with pytest.raises(c_lock.LockRefused, match="written once"):
        c_lock.write(tmp_path, other)
    for field, value in (
        ("thresholds", {"full": {"std_max": 1.0}}),
        ("preprocessing", {"scheme": "other"}),
        ("selection_tables", {}),
        ("training", {"train": {"decisions": 1}}),
        ("source", {"source": "elsewhere"}),
    ):
        bad = json.loads(path.read_text())
        bad[field] = value
        assert any("lock_sha256" in p for p in c_lock.problems(bad)), field
    failed = _lock(tmp_path, check8={"status": "fail"})
    with pytest.raises(c_lock.LockRefused, match="check 8"):
        c_lock.write(tmp_path / "models", failed)
    want = {k: lock[k] for k in ("source", "rules", "build", "learner", "training")}
    assert c_lock.verify(tmp_path, lock, **want) == []
    assert c_lock.verify(tmp_path, lock, **(want | {"source": {"source": "x"}}))
    assert c_lock.verify(tmp_path, lock, **(want | {"build": {"oal_judgment_sha256": "c"}}))
    for field in ("rules", "learner"):
        assert any(field in p for p in c_lock.verify(tmp_path, lock, **(want | {field: {}})))
    other_ids = {"train": {"decisions": 128, "ids_sha256": "e" * 64}, "dev": {"decisions": 32}}
    assert c_lock.verify(tmp_path, lock, **(want | {"training": other_ids})) == [
        "the lock's training and validation ids are not this run's"
    ]
    (tmp_path / "models" / "ranker_full_s2101.pt").write_bytes(b"retrained")
    assert any("ranker_full_s2101" in p for p in c_lock.verify(tmp_path, lock, **want))
    with pytest.raises(c_lock.LockRefused, match="differs from the locked model"):
        c_lock.load_models(tmp_path, lock, load=lambda p: object())


def test_cs_contender_entry_opens_f_only_with_every_other_contender_settled(tmp_path):
    """C's entry for F's model lock comes from an intact learner lock and satisfies F's lock
    fields; C's lock alone does not open F while another contender is pending."""
    from oal.program import f_corpus as F
    from oal.program import f_seal

    lock = _lock(tmp_path)
    entry = c_lock.contender(lock)
    assert entry["status"] == "locked" and entry["seeds"] == [2101]
    assert entry["learner_lock_sha256"] == lock["lock_sha256"]
    for k in f_seal.LOCKED_FIELDS:
        assert entry[k], k
    cfg = F.load_config()
    freeze = {"sealed": {"commitment": "e" * 64}}
    doc = {
        "schema": f_seal.LOCK_SCHEMA,
        "corpus": {"freeze_sha256": "f" * 64, "sealed_commitment": "e" * 64},
        "contenders": {"c_ranker": entry},
    }
    pending = f_seal.lock_problems(doc, freeze, "f" * 64, cfg)
    assert pending and all("pending" in p for p in pending)
    for name in f_seal.planned_contenders(cfg):
        if name != "c_ranker":
            doc["contenders"][name] = {
                "status": "withdrawn",
                "irrevocable": True,
                "reason": "rehearsal",
            }
    assert f_seal.lock_problems(doc, freeze, "f" * 64, cfg) == []
    broken = dict(lock, thresholds={})
    with pytest.raises(c_lock.LockRefused):
        c_lock.contender(broken)


def test_the_model_lock_recomputes_cs_entry_from_cs_own_learner_lock(tmp_path):
    """F's model lock takes C's entry from C's own learner lock (`f_seal lock --c-run`): a
    locked c_ranker without C's run, an entry that differs from the lock's, or a learner lock
    fitted on another freeze is refused; and unsealing re-derives the entry, so a learner lock
    changed after the model lock opens nothing."""
    from oal.program import f_seal
    from tests.test_f_seal import CFG, WITHDRAWN, _run

    d = _run(tmp_path / "f")
    freeze = json.loads((d / "freeze.json").read_text())
    source = {
        "source": "f_frozen_corpus",
        "freeze_sha256": f_seal.file_sha256(d / "freeze.json"),
        "sealed_commitment": freeze["sealed"]["commitment"],
    }
    crun = tmp_path / "c"
    crun.mkdir()
    lock = _lock(crun, source=source)
    c_lock.write(crun, lock)
    entry = c_lock.contender(lock)
    qwen = {n: WITHDRAWN for n in f_seal.planned_contenders(CFG) if n != "c_ranker"}
    out = tmp_path / "trial.json"
    with pytest.raises(f_seal.SealError, match="names no learner lock"):
        f_seal.write_lock(d, qwen | {"c_ranker": entry}, out, cfg=CFG)
    junk = {"status": "locked", "seeds": [1]} | {k: "junk" for k in f_seal.LOCKED_FIELDS}
    with pytest.raises(f_seal.SealError, match="differs from C's own learner lock"):
        f_seal.write_lock(d, qwen | {"c_ranker": junk}, out, cfg=CFG, c_run=crun)
    elsewhere = tmp_path / "c-elsewhere"
    elsewhere.mkdir()
    c_lock.write(elsewhere, _lock(elsewhere, source=source | {"freeze_sha256": "a" * 64}))
    with pytest.raises(f_seal.SealError, match="not fitted on this freeze"):
        f_seal.write_lock(d, qwen, out, cfg=CFG, c_run=elsewhere)
    assert not out.exists()
    # Omitted from the contenders file, the entry is C's own; the lock opens the corpus.
    path = f_seal.write_lock(d, qwen, cfg=CFG, c_run=crun)
    written = json.loads(path.read_text())
    assert written["contenders"]["c_ranker"] == entry
    assert written["c_ranker_source"]["learner_lock_sha256"] == lock["lock_sha256"]
    f_seal.unseal(d, CFG, command="baselines")
    # A learner lock rewritten after the model lock is refused at the next unsealing.
    text = (crun / c_lock.LOCK_FILE).read_text()
    (crun / c_lock.LOCK_FILE).write_text(json.dumps(json.loads(text)) + "\n")
    with pytest.raises(f_seal.SealError, match="changed after the model lock"):
        f_seal.unseal(d, CFG, command="baselines")
    # A hand-written lock that names no C run cannot open the corpus either.
    (crun / c_lock.LOCK_FILE).write_text(text)
    bare = dict(written)
    del bare["c_ranker_source"]
    (d / f_seal.LOCK_FILE).write_text(json.dumps(bare))
    with pytest.raises(f_seal.SealError, match="names no learner lock"):
        f_seal.unseal(d, CFG, command="baselines")


# ----- the learner pass of check 8 ----------------------------------------------------------


@pytest.fixture(scope="module")
def pair_rows(tmp_path_factory):
    b = _binary()
    if b is None:
        pytest.skip("oal-judgment is not built")
    out = tmp_path_factory.mktemp("cpairs") / "rows.jsonl"
    rows, _ = c.run_rows(b, [(300000, "all"), (300001, "all")], [0], 2, out)
    demo, _ = c.run_rows(
        b, [(p, "all") for p in (300002, 300003)], c.DEMO_SALTS, 2, out.with_name("d.jsonl")
    )
    return rows, demo


def _tiny_models(demo):
    from oal.program import c_corpus
    from oal.ranker.model import RankerConfig, train_ranker

    fs = c_corpus.from_judgment_rows(demo, "train", RULES)
    models = {
        t: {
            s: train_ranker(fs.dataset(t), RankerConfig(epochs=2, threads=1), s)[0]
            for s in (2101, 2102)
        }
        for t in c.TREATMENTS
    }
    th = {t: {"std_max": 0.1, "margin_min": 0.0, "trouble_max": 1.0} for t in c.TREATMENTS}
    return models, th


def test_the_learner_pass_of_check_8_passes_on_matched_development_pairs(pair_rows):
    rows, demo = pair_rows
    models, th = _tiny_models(demo)
    r = c_lock.learner_check8(models, th, rows, RULES["rstar_age"])
    assert r["status"] == "pass", r["discrepancies"]
    assert r["pairs"] == {"age": 8, "advert": 8, "actual": 8}
    assert r["views_compared"] == {"age": 16, "advert": 8, "actual": 24}
    assert r["full_view_registers"] == {"age": 8, "advert": 8}
    assert r["negative_control"]["caught"] == 8 and not r["substitutes_builder_check"]


def test_the_learner_pass_of_check_8_fails_on_a_leaky_input_or_a_missing_twin(pair_rows):
    """Without the comparison a leaky view would pass: feeding the full view to the no_fresh
    and no_msgs models is caught on the pairs, and a pair without its twin fails the check."""
    rows, demo = pair_rows
    models, th = _tiny_models(demo)
    r = c_lock.learner_check8(models, th, rows, RULES["rstar_age"], view=c_lock._leaky)
    assert r["status"] == "fail" and r["discrepancy_count"] > 0
    kinds = {d["kind"] for d in r["discrepancies"]}
    assert {"age", "advert"} <= kinds
    what = {w for d in r["discrepancies"] for w in d["what"]}
    assert any(w.endswith("predictions") for w in what)
    r = c_lock.learner_check8(models, th, rows[1:], RULES["rstar_age"])
    assert r["status"] == "fail" and r["missing_twins"] > 0


# ----- the run: fit, lock, then evaluate; resume from the lock ------------------------------


def _args(tmp_path, **over):
    import argparse

    d = {
        "out": str(tmp_path / "out"),
        "threads": 2,
        "bin": str(_binary()),
        "split": "dev",
        "scored": False,
        "parents": 2,
        "freeze": None,
        "f_corpus": None,
        "demo_parents": 60,
        "frozen_age": str(tmp_path / "rstar_age.json"),
        "train_seeds": "2101",
        "epochs": 1,
    }
    return argparse.Namespace(**(d | over))


def test_the_run_locks_before_evaluating_resumes_from_the_lock_and_refuses_a_changed_one(
    tmp_path, monkeypatch, capsys
):
    """The learner lock exists and verifies before any evaluation cell is generated; the
    evaluation rows are keyed to it; a rerun loads the locked models without training; a
    changed lock or model file is refused; an empty eligible grid blocks before any lock."""
    _need_native()
    if _binary() is None:
        pytest.skip("oal-judgment is not built")
    from oal.ranker import model

    dev = [int(x) for x in c.registry.expand(c.registry.load(), "judgment_dev")][:3]
    real_split = c._split_parents
    monkeypatch.setattr(
        c,
        "_split_parents",
        lambda split, n: dev if split == "dev" and n is None else real_split(split, n),
    )
    real_rows = c.run_rows
    order = []

    def rows_spy(binary, items, salts, threads, out, rules=None, rstar=None, bound=None, **kw):
        lock = c_lock.read(Path(out).parent)
        order.append((Path(out).name, lock is not None and not c_lock.problems(lock), bound))
        return real_rows(binary, items, salts, threads, out, rules, rstar, bound, **kw)

    monkeypatch.setattr(c, "run_rows", rows_spy)
    a = c.run(_args(tmp_path))
    out = tmp_path / "out"
    first = {n: (out / n).read_bytes() for n in ("analysis.json", "manifest.json", "report.md")}
    lock = c_lock.read(out)
    assert c_lock.problems(lock) == []
    ev = [o for o in order if o[0] == "eval_rows.jsonl"]
    assert ev == [("eval_rows.jsonl", True, {"learner_lock_sha256": lock["lock_sha256"]})]
    assert all(not ok for name, ok, _ in order if name != "eval_rows.jsonl")
    assert a["learner_lock"]["lock_sha256"] == lock["lock_sha256"]
    assert a["exclusion_rule"]["requirements"]["learner_lock_verified"]
    assert a["study_status"] == "pilot" and a["verdict"].startswith("no verdict")
    assert len(lock["models"]) == 3 and lock["check8_learner"]["status"] == "pass"
    assert len(lock["selection_tables"]["full"]) == 18
    # Resume: the locked models are loaded, nothing is trained.
    trained = []
    monkeypatch.setattr(model, "train_ranker", lambda *x, **k: trained.append(1))
    again = c.run(_args(tmp_path))
    assert not trained and again["timings_measured"]["resumed_from_lock"] is True
    assert again["contrasts"] == a["contrasts"]
    # The same bytes as the uninterrupted run apart from timing records: the manifest whole,
    # the analysis without its measured timings and cost projection (in key order), and the
    # report's learner check line. A fresh run used to keep its in-memory key order.
    assert (out / "manifest.json").read_bytes() == first["manifest.json"]

    def untimed(b: bytes) -> str:
        d = json.loads(b)
        return json.dumps(
            {k: v for k, v in d.items() if k not in ("timings_measured", "projection")}
        )

    assert untimed((out / "analysis.json").read_bytes()) == untimed(first["analysis.json"])

    def check_line(b: bytes) -> list[str]:
        return [x for x in b.decode().splitlines() if "learner pass of check 8" in x]

    assert check_line((out / "report.md").read_bytes()) == check_line(first["report.md"])
    # A changed lock is refused.
    text = (out / c_lock.LOCK_FILE).read_text()
    doc = json.loads(text)
    doc["thresholds"]["full"]["std_max"] = 0.1
    (out / c_lock.LOCK_FILE).write_text(json.dumps(doc))
    with pytest.raises(c.Refused, match="refusing to resume"):
        c.run(_args(tmp_path))
    (out / c_lock.LOCK_FILE).write_text(text)
    pt = out / lock["models"]["ranker_full_s2101"]["path"]
    pt.write_bytes(pt.read_bytes() + b"\0")
    with pytest.raises(c.Refused, match="differs from the locked file"):
        c.run(_args(tmp_path))
    # Changed fitting inputs (another demonstration set) do not resume from this lock either.
    with pytest.raises(c.Refused, match="source"):
        c.run(_args(tmp_path, demo_parents=50))
    # Through the command: exit 2 (refused, never retried), naming the directory to archive.
    argv = ["run", "--split", "dev", "--out", str(out), "--bin", str(_binary())]
    argv += ["--threads", "2", "--parents", "2", "--demo-parents", "50", "--train-seeds", "2101"]
    argv += ["--epochs", "1", "--frozen-age", str(tmp_path / "rstar_age.json")]
    capsys.readouterr()
    assert c.main(argv) == c.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "refusing to resume" in err and f"Archive the run directory {out}" in err
    # An empty eligible grid blocks: no lock, no evaluation rows.
    monkeypatch.undo()
    monkeypatch.setattr(
        c,
        "_split_parents",
        lambda split, n: dev if split == "dev" and n is None else real_split(split, n),
    )
    real_table = c.threshold_table

    def violating(models, val, t):
        return [r | {"violations": 1} for r in real_table(models, val, t)]

    monkeypatch.setattr(c, "threshold_table", violating)
    fresh = tmp_path / "blocked"
    with pytest.raises(c.Blocked, match="empty eligible grid"):
        c.run(_args(tmp_path, out=str(fresh)))
    assert (fresh / "blocked.json").exists()
    assert not (fresh / c_lock.LOCK_FILE).exists() and not (fresh / "eval_rows.jsonl").exists()


def test_a_rejected_or_errored_evaluation_cell_is_published_not_fatal(tmp_path, monkeypatch):
    """Ruling D: a rejected parent-cell or an engine error in a candidate run after the lock
    voids the contrasts that read it; the run still writes analysis.json and report.md with
    every such cell and its reason."""
    _need_native()
    if _binary() is None:
        pytest.skip("oal-judgment is not built")
    dev = [int(x) for x in c.registry.expand(c.registry.load(), "judgment_dev")][:3]
    real_split = c._split_parents
    monkeypatch.setattr(
        c,
        "_split_parents",
        lambda split, n: dev if split == "dev" and n is None else real_split(split, n),
    )
    real_rows = c.run_rows
    hit = {}

    def damaged(binary, items, salts, threads, out, rules=None, rstar=None, bound=None, **kw):
        rows, st = real_rows(binary, items, salts, threads, out, rules, rstar, bound, **kw)
        if Path(out).name == "eval_rows.jsonl":
            rows[0] = {"parent": rows[0]["parent"], "cell": rows[0]["cell"], "rejected": "test"}
            hit["k"] = min(rows[9]["outcomes"])
            rows[9]["outcomes"][hit["k"]] = [{"salt": 0, "error": "engine error (test)"}]
        return rows, st

    monkeypatch.setattr(c, "run_rows", damaged)
    a = c.run(_args(tmp_path))
    out = tmp_path / "out"
    saved = json.loads((out / "analysis.json").read_text())
    assert [b["reason"] for b in saved["evaluation_cell_problems"]] == [
        "rejected: test",
        f"engine error in candidate {hit['k']} salt 0: engine error (test)",
    ]
    assert a["exclusion_rule"]["void"][c.C1] and not a["coverage"]["exact"]
    reading = a["exclusion_rule"]["reading"]
    assert reading not in c.VERDICTS and reading.startswith(f"{c.UNAVAILABLE} (contrast 1 is void")
    assert saved["manifest"]["evaluation"]["rejected_or_errored_cells"] == 2
    report = (out / "report.md").read_text()
    assert "## Evaluation cells not scored (2" in report and "rejected: test" in report


def test_a_rejected_development_pair_cell_blocks_with_exit_3(tmp_path, monkeypatch, capsys):
    """R*age and the learner pass of check 8 need every development parent in all eight cells:
    a rejected one is a failed registered check (exit 3, never retried), not a crash."""
    _need_native()
    if _binary() is None:
        pytest.skip("oal-judgment is not built")

    def rows(binary, items, salts, threads, out, rules=None, rstar=None, bound=None, **kw):
        Path(out).write_text("{}\n")
        return [{"parent": 300000, "cell": c.CELLS[0], "rejected": "no release at T"}], {}

    monkeypatch.setattr(c, "run_rows", rows)
    with pytest.raises(c.Blocked, match="1 judgment development parent-cells were rejected"):
        c.run(_args(tmp_path))
    argv = ["run", "--split", "dev", "--out", str(tmp_path / "o"), "--bin", str(_binary())]
    assert c.main([*argv, "--frozen-age", str(tmp_path / "age.json")]) == c.EXIT_BLOCKED == 3
    assert "c_judgment blocked" in capsys.readouterr().err
    assert not (tmp_path / "age.json").exists()


def test_a_rehearsal_over_a_pilot_lock_is_refused_before_anything_runs(tmp_path, capsys):
    """run_c.sh dev --f-corpus into the directory of an earlier pilot: exit 2 before any row is
    generated or frozen/rstar_age.json rewritten, naming the directory to archive."""
    if _binary() is None:
        pytest.skip("oal-judgment is not built")
    out = tmp_path / "c" / "dev"
    out.mkdir(parents=True)
    (out / c_lock.LOCK_FILE).write_text(json.dumps({"source": {"source": c.PRIVATE_SOURCE}}))
    age = tmp_path / "rstar_age.json"
    argv = ["run", "--split", "dev", "--out", str(out), "--bin", str(_binary())]
    argv += ["--f-corpus", str(tmp_path / "f"), "--frozen-age", str(age)]
    assert c.main(argv) == c.EXIT_REFUSED
    err = capsys.readouterr().err
    assert f"Archive the run directory {out}" in err
    assert "development pilot" in err and "Experiment F corpus" in err
    assert not age.exists() and sorted(p.name for p in out.iterdir()) == [c_lock.LOCK_FILE]
    # And the other way round: a pilot run into an F rehearsal's directory.
    (out / c_lock.LOCK_FILE).write_text(json.dumps({"source": {"source": c.F_CORPUS_SOURCE}}))
    assert c.main(argv[:7] + ["--frozen-age", str(age)]) == c.EXIT_REFUSED
    assert f"Archive the run directory {out}" in capsys.readouterr().err
    assert not age.exists()


def test_evaluation_rows_without_a_lock_are_never_fitted_after(tmp_path, monkeypatch):
    """A directory holding evaluation rows but no lock is refused before anything is fitted."""
    _need_native()
    if _binary() is None:
        pytest.skip("oal-judgment is not built")
    dev = [int(x) for x in c.registry.expand(c.registry.load(), "judgment_dev")][:2]
    real_split = c._split_parents
    monkeypatch.setattr(
        c,
        "_split_parents",
        lambda split, n: dev if split == "dev" and n is None else real_split(split, n),
    )
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "eval_rows.jsonl").write_text("{}\n")
    with pytest.raises(c.Refused, match="without a learner lock"):
        c.run(_args(tmp_path))
    assert not (tmp_path / "out" / "models").exists()


# ----- ruling G: the cost projection --------------------------------------------------------


def _measured(inv: str = "i1") -> dict:
    """Stage timings as one invocation `inv` of C records them."""
    return {
        "invocation": inv,
        "evaluation": {
            "wall_s": 2.0,
            "threads": 4,
            "episode_runs": 400,
            "rows": 100,
            "invocation": inv,
        },
        "pair_rows": {"wall_s": 1.0, "threads": 4, "episode_runs": 200, "invocation": inv},
        "training": {
            "epochs": 2,
            "models": [
                {
                    "wall_s": 1.0,
                    "decisions": 100,
                    "epochs": 2,
                    "treatment": t,
                    "seed": s,
                    "invocation": inv,
                }
                for t in c.TREATMENTS
                for s in (2101, 2102, 2103)
            ],
        },
        "thresholds": {"stage_wall_s": 3.0, "decisions": 30, "invocation": inv},
        "check8_learner": {"stage_wall_s": 5.0, "invocation": inv},
        "analysis_wall_s": 7.0,
    }


def test_the_cost_projection_keeps_the_fixed_serial_part_apart_at_the_real_counts():
    t = _measured()
    p = c.project_cost(t)
    assert p["invocation"] == "i1"
    fit = 9 * (1.0 / (100 * 2)) * 3584 * 60
    assert p["fixed_serial"]["fit_s"] == pytest.approx(fit)
    assert p["fixed_serial"]["validation_s"] == pytest.approx(3.0 / 30 * 768)
    assert p["fixed_serial_s"] == pytest.approx(fit + 76.8 + 5.0 + 7.0)
    assert p["counts"]["training_decisions"] == 3584 and p["counts"]["members"] == 27
    assert p["counts"]["policy_outcomes"] == 122_880
    assert p["episode_runs_per_eval_parent"] == pytest.approx(8 * 4)
    assert p["episode_runs_fixed"] == pytest.approx(128 * 8 * 4)
    serial = p["fixed_serial_s"]
    for parents in (1024, 256):
        for threads in (8, 20):
            par = (
                (p["episode_runs_fixed"] + parents * p["episode_runs_per_eval_parent"])
                * p["cpu_s_per_episode"]
                / threads
            )
            assert c.projected_wall_s(p, parents, threads) == pytest.approx(par + serial)
    # The report's cost reads the same split.
    from oal.program.report import CStudy

    class _A(CStudy):
        @staticmethod
        def _analysis(run_dir):
            return {"projection": p}

    cost = _A("").cost(Path("."))
    assert cost["fixed_serial_s"] == pytest.approx(serial)


def test_the_cost_projection_uses_the_stages_of_one_invocation_or_says_it_could_not():
    """After a resume, reused stages carry another invocation's time and host load: the
    projection adds stages of one invocation only, and otherwise gives none, naming each
    stage's origin (the report then has no measured C cost to show or plan with)."""
    from oal.program.report import CStudy

    assert c.project_cost(_measured())["cpu_s_per_episode"] > 0
    mixed = _measured("i2")
    mixed["training"]["models"][0]["invocation"] = "i1"  # one model reused from i1
    lost = _measured()
    lost["pair_rows"]["invocation"] = None  # rows read back from a run that recorded none
    gone = _measured()
    del gone["thresholds"]  # a lock resumed without its fit costs
    for t in (mixed, lost, gone):
        p = c.project_cost(t)
        assert p["label"].startswith("no projection") and "cpu_s_per_episode" not in p, p
        assert set(p["invocations"]) >= {"analysis", "evaluation", "pair_rows"}

        class _A(CStudy):
            @staticmethod
            def _analysis(run_dir, p=p):
                return {"projection": p}

        assert _A("").cost(Path(".")) is None
    assert c.project_cost(mixed)["invocations"]["model full s2101"] == "i1"


# ----- ruling D: wording --------------------------------------------------------------------


FORBIDDEN = (
    "useful judgment",
    "useful-judgment",
    "useful_judgment",
    "evidence for useful",
    "freshness mechanism",
    "mechanism verdict",
    "causal",
    "meets the five-point",
    "beneficial overall",
)


def test_no_affirmative_or_causal_wording_on_any_c_surface():
    """Ruling D retires the affirmative useful-judgment and mechanism claims: none of C's code,
    runner, report text or the READMEs that describe it use that wording."""
    files = [
        REPO / "python" / "oal" / "program" / "c_judgment.py",
        REPO / "python" / "oal" / "program" / "c_corpus.py",
        REPO / "python" / "oal" / "program" / "c_lock.py",
        REPO / "experiments" / "program" / "run_c.sh",
        REPO / "experiments" / "program" / "README.md",
        REPO / "README.md",
        REPO / "docs" / "README.md",
    ]
    for f in files:
        text = f.read_text().lower()
        hits = [w for w in FORBIDDEN if w in text]
        assert not hits, (f, hits)
    from oal.program import report

    for _name, rule in report.DECISIONS["c"]:
        assert not [w for w in FORBIDDEN if w in rule.lower()]
