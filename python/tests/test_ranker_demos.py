"""Forked demonstrations, ranker training, the fallback policy and checkpoints."""

import json

import numpy as np
import pytest
import torch

from oal.env import AbstainPolicy, RandomValidPolicy, env_factory
from oal.ranker import (
    DemoConfig,
    DemoDataset,
    RankerConfig,
    RankerPolicy,
    generate_demonstrations,
    load_ranker,
    predict_dataset,
    save_ranker,
    train_ranker,
)
from oal.train import ranker as ranker_cli
from oal.train.common import MOCK_NOTICE

torch.set_num_threads(2)
CFG = DemoConfig(k_continuations=2, sample_prob=0.25, seed=5, behaviour="random")


@pytest.fixture(scope="module")
def demos():
    return generate_demonstrations(env_factory(backend="mock"), [11, 12, 13], CFG)


def test_demonstrations_identical_on_rerun(demos, tmp_path):
    again = generate_demonstrations(env_factory(backend="mock"), [11, 12, 13], CFG)
    assert len(demos) > 5
    assert demos.equals(again)
    assert demos.meta == again.meta
    other = generate_demonstrations(
        env_factory(backend="mock"),
        [11, 12, 13],
        DemoConfig(k_continuations=2, sample_prob=0.25, seed=6, behaviour="random"),
    )
    assert not demos.equals(other), "decision sampling depends on the config seed"
    demos.save(tmp_path / "d.npz")
    assert DemoDataset.load(tmp_path / "d.npz").equals(demos)


def test_every_valid_candidate_is_forked(demos):
    assert np.array_equal(demos.forked, demos.valid)
    f = demos.forked
    for name in ("ontime", "trouble", "share"):
        v = getattr(demos, name)
        assert np.all(np.isnan(v[~f]))
        assert np.all((v[f] >= 0) & (v[f] <= 1))
    # ontime and trouble are means over K=2 matched continuations.
    assert set(np.unique(demos.ontime[f]).tolist()) <= {0.0, 0.5, 1.0}
    assert demos.meta["k_effective"] == 2
    assert demos.meta["fork_transitions"] > demos.meta["behaviour_transitions"] > 0
    # Candidates differ: at least one decision has a spread in share across candidates.
    spread = np.nanmax(demos.share, 1) - np.nanmin(demos.share, 1)
    assert np.any(spread > 0)


def test_training_policy_fallback_and_checkpoint(demos, tmp_path):
    cfg = RankerConfig(epochs=25, threads=2)
    ens, hist = train_ranker(demos, cfg, seed=0)
    m0 = [h["loss"] for h in hist if h["member"] == 0]
    assert m0[-1] < m0[0]
    again, _ = train_ranker(demos, cfg, seed=0)
    p1, p2 = predict_dataset(ens, demos), predict_dataset(again, demos)
    assert all(np.array_equal(p1[k], p2[k]) for k in p1), "training is deterministic"
    assert not np.array_equal(p1["share"][0], p1["share"][1]), "members differ (bootstrap)"

    env = env_factory(backend="mock")(4)
    b = env.reset(np.arange(4))
    pol = RankerPolicy(ens, std_max=1.0)
    choices, info = pol.act_with_info(b)
    assert np.all(b.valid[np.arange(len(b)), choices])
    assert not info["policy_fallback"].any()

    strict = RankerPolicy(ens, std_max=0.0)  # any disagreement falls back
    choices, info = strict.act_with_info(b)
    assert info["policy_fallback"].all() and np.all(choices == -1)
    assert strict.counts["fallbacks"] == len(b) == strict.counts["disagreement"]

    margin = RankerPolicy(ens, std_max=1.0, margin_min=10.0)
    choices, info = margin.act_with_info(b)
    multi = b.valid.sum(1) > 1
    assert np.all(info["policy_fallback"] == multi)
    assert margin.counts["small_margin"] == int(multi.sum())

    trouble = RankerPolicy(ens, std_max=1.0, trouble_max=-1.0)
    trouble.act_with_info(b)
    assert trouble.counts["no_eligible"] == len(b)

    save_ranker(tmp_path / "r.pt", ens, cfg)
    loaded = load_ranker(tmp_path / "r.pt", std_max=1.0)
    assert np.array_equal(loaded.act(b), pol.act(b))


def test_ranker_cli(tmp_path):
    out = tmp_path / "rk"
    rc = ranker_cli.main(
        [
            # Past the registered demonstration stream (0:100000), so even the mock backend
            # never runs an episode at a registered demonstration seed.
            "--demo-episodes",
            "100000:100004",
            "--k",
            "2",
            "--sample-prob",
            "0.2",
            "--epochs",
            "3",
            "--seed",
            "1",
            "--out",
            str(out),
            "--backend",
            "mock",
            "--eval-seeds",
            "50:54",
            "--val-fraction",
            "0.25",
            "--quiet",
        ]
    )
    assert rc == 0
    for name in (
        "config.json",
        "demos.npz",
        "metrics.jsonl",
        "calibration.json",
        "checkpoints/ranker.pt",
        "eval.jsonl",
        "summary.json",
    ):
        assert (out / name).exists(), name
    s = json.loads((out / "summary.json").read_text())
    assert s["notice"] == MOCK_NOTICE
    assert s["labeling"]["fork_transitions"] > 0
    assert s["evaluation"]["ranker_minus_rule"]["n"] == 4
    for name in ("metrics.jsonl", "eval.jsonl"):
        rows = [json.loads(x) for x in (out / name).read_text().splitlines()]
        assert rows and all(r["backend"] == "mock" and r["notice"] == MOCK_NOTICE for r in rows)
    for target in ("ontime", "trouble"):
        c = s["calibration"][target]
        assert c["continuations"] == 2
        assert c["brier"] >= c["brier_vs_soft_target"]


def test_ranker_cli_refuses_a_dataset_on_evaluation_seeds(tmp_path):
    """A reused dataset is checked by the seeds it actually contains."""
    ds = generate_demonstrations(env_factory(backend="mock"), [0, 1, 2, 3], CFG)
    ds.save(tmp_path / "d.npz")
    args = ["--dataset", str(tmp_path / "d.npz"), "--epochs", "1", "--seed", "0"]
    args += ["--backend", "mock", "--quiet", "--out"]
    with pytest.raises(SystemExit, match="overlap"):
        ranker_cli.main([*args, str(tmp_path / "a"), "--eval-seeds", "0:4"])
    with pytest.raises(SystemExit, match="overlap"):  # the default evaluation seeds too
        ranker_cli.main([*args, str(tmp_path / "b")])
    assert ranker_cli.main([*args, str(tmp_path / "c"), "--eval-seeds", "100:102"]) == 0


def test_continuation_policy_must_be_deterministic():
    """A stochastic continuation policy would draw differently for each candidate in
    the same continuation k, so the labels would not be matched."""
    f = env_factory(backend="mock")
    with pytest.raises(ValueError, match="deterministic"):
        generate_demonstrations(f, [11], CFG, continuation_policy=RandomValidPolicy(0))

    class Undeclared:
        def act(self, batch):
            return AbstainPolicy().act(batch)

    with pytest.raises(ValueError, match="deterministic"):
        generate_demonstrations(f, [11], CFG, continuation_policy=Undeclared())
    ds = generate_demonstrations(f, [11], CFG, continuation_policy=AbstainPolicy())
    assert ds.meta["k_effective"] == CFG.k_continuations
