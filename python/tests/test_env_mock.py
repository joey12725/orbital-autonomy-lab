"""Contract conformance of MockSplitEnv against crates/README.md (oal.obs/1, BatchEnv)."""

import json
import sys
import types
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oal.env import (
    BLOCKS,
    REQUIRED_OUTCOME_KEYS,
    AbstainPolicy,
    BatchEnv,
    DecisionBatch,
    NativeEnv,
    RandomValidPolicy,
    as_act_fn,
    collect_episodes,
    make_env,
    native_available,
)
from oal.mock_env import SLOT_DEFER, SLOT_LOCAL, SLOT_OFFER0, MockConfig, MockSplitEnv

torch.set_num_threads(2)


def run(env, policy, seeds):
    """Run all slots to the end; return (batches, outcomes dict)."""
    batches = [env.reset(seeds)]
    outs = []
    while len(batches[-1]):
        batches.append(env.step(policy.act(batches[-1])))
        o = env.outcomes()
        if len(o["episode"]):
            outs.append(o)
    merged = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    return batches, merged


def test_protocol_and_metadata():
    env = MockSplitEnv(3)
    assert isinstance(env, BatchEnv)
    assert env.num_episodes == 3
    assert env.schema_digest.startswith("mock-")
    for name in ("self_job", "peers", "history", "candidates"):
        assert len(env.feature_names[name]) == env.shapes[name][-1]


def test_make_env_falls_back_to_mock_when_native_missing():
    if native_available():
        pytest.skip("native module present")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        env = make_env(None, 2)
    assert isinstance(env, MockSplitEnv)
    assert any("not results" in str(x.message) for x in w)
    with pytest.raises(ImportError):
        make_env(None, 2, backend="native")


def test_shapes_dtypes_and_mask_semantics():
    env = MockSplitEnv(8)
    batches, _ = run(env, RandomValidPolicy(0), np.arange(8))
    for b in batches[:-1]:
        assert isinstance(b, DecisionBatch)
        b.validate(env.shapes)
        assert b.keys.dtype == np.uint64 and b.valid.dtype == np.bool_
        assert b.valid.any(axis=1).all(), "every row offers at least one valid entry"
        assert not b.valid[:, SLOT_DEFER + 1 :].any(), "padding is false"
        assert np.all(b.candidates[:, SLOT_DEFER + 1 :] == 0.0)
        assert np.all(np.abs(b.self_job) < 50) and np.all(np.abs(b.candidates) < 50)
    last = batches[-1]
    assert len(last) == 0
    last.validate(env.shapes)


def test_row_ordering_and_barriers():
    env = MockSplitEnv(6)
    batches, _ = run(env, RandomValidPolicy(1), np.arange(100, 106))
    seen_seq = {}
    for b in batches[:-1]:
        order = np.lexsort((b.keys[:, 2], b.keys[:, 1], b.time_us, b.keys[:, 0]))
        assert np.array_equal(order, np.arange(len(b))), "rows sorted by episode, time, node, seq"
        for ep in np.unique(b.keys[:, 0]):
            rows = b.keys[:, 0] == ep
            assert len(np.unique(b.time_us[rows])) == 1, "one barrier per episode per batch"
        for ep, node, seq in b.keys.tolist():
            prev = seen_seq.get((ep, node), -1)
            assert seq == prev + 1, "node-local decision sequence counts per node"
            seen_seq[(ep, node)] = seq


def test_outcomes_keys_and_once_only():
    env = MockSplitEnv(5)
    _, out = run(env, AbstainPolicy(), np.arange(5))
    for k in REQUIRED_OUTCOME_KEYS:
        assert k in out
    assert sorted(out["episode"].tolist()) == list(range(5))
    assert np.all((out["split_share"] >= 0) & (out["split_share"] <= 1))
    assert np.all(out["on_time_share"] >= out["split_share"])
    assert np.all(out["fallbacks"] == out["decisions"]), "abstaining on every row falls back"
    assert env.done.all()
    assert len(env.outcomes()["episode"]) == 0, "each episode is reported once"


def test_invalid_choices_raise_and_abstentions_fall_back_to_rule():
    env = MockSplitEnv(1)
    b = env.reset([7])
    bad = np.full(len(b), env.shapes["valid"][0] - 1, np.int16)  # the last slot is padding
    with pytest.raises(ValueError):
        env.step(bad)
    again = env.observe()
    assert np.array_equal(again.self_job, b.self_job), "a refused step changes nothing"
    env.step(np.full(len(b), -1, np.int16))
    applied = env.last_applied
    assert np.all((applied >= 0) & (applied < env.shapes["valid"][0]))
    assert all(b.valid[i, a] for i, a in enumerate(applied))
    while len(b := env.observe()):
        env.step(np.full(len(b), -1, np.int16))
    o = env.outcomes()
    assert o["abstentions"][0] >= 1
    assert o["fallbacks"][0] == o["abstentions"][0]


def test_step_length_checked():
    env = MockSplitEnv(2)
    b = env.reset([1, 2])
    with pytest.raises(ValueError):
        env.step(np.zeros(len(b) + 1, np.int16))
    with pytest.raises(ValueError):
        env.reset([1])


def test_determinism_and_seed_dependence():
    a = run(MockSplitEnv(4), RandomValidPolicy(3), np.arange(4))[1]
    b = run(MockSplitEnv(4), RandomValidPolicy(3), np.arange(4))[1]
    c = run(MockSplitEnv(4), RandomValidPolicy(3), np.arange(4, 8))[1]
    assert np.array_equal(a["digest"], b["digest"])
    assert np.array_equal(a["split_share"], b["split_share"])
    assert not np.array_equal(a["digest"], c["digest"])


def test_snapshot_restore_is_deterministic():
    env = MockSplitEnv(1)
    b = env.reset([42])
    pol = RandomValidPolicy(9)
    for _ in range(5):
        b = env.step(pol.act(b))
    blob = env.snapshot(0)
    obs_at_snapshot = env.observe()
    state = pol.rng.bit_generator.state

    def finish(env, b):
        while len(b):
            b = env.step(pol.act(b))
        return env.outcomes()

    first = finish(env, b)
    env.restore(0, blob)
    with pytest.raises(RuntimeError):
        env.step(np.zeros(len(obs_at_snapshot), np.int16))
    again = env.observe()
    for k in BLOCKS:
        assert np.array_equal(getattr(again, k), getattr(obs_at_snapshot, k))
    pol.rng.bit_generator.state = state
    second = finish(env, again)
    assert first["digest"][0] == second["digest"][0]
    assert first["split_share"][0] == second["split_share"][0]
    # Restore into another slot of another environment.
    other = MockSplitEnv(3)
    other.reset([1, 2, 3])
    other.restore(2, blob)
    rows = other.observe()
    mine = rows.keys[:, 0] == 2
    assert np.array_equal(rows.self_job[mine], obs_at_snapshot.self_job)


def test_hidden_future_is_not_observable():
    env = MockSplitEnv(1)
    b0 = env.reset([5])
    env.reseed_future(0, 99)  # redraws the hidden reconnection time and window
    b1 = env.observe()
    for k in BLOCKS:
        assert np.array_equal(getattr(b0, k), getattr(b1, k))


def _fork_pair(seed, cfg):
    """Fork 'run here' against 'offer' at the first decision offering both, with the
    same snapshot and hidden-future salt. Return each fork's ack-loss draws."""
    env = MockSplitEnv(1, config=cfg)
    b = env.reset([seed])
    while len(b):
        both = b.valid[:, SLOT_LOCAL] & b.valid[:, SLOT_OFFER0]
        if both.any():
            break
        b = env.step(np.full(len(b), -1, np.int16))
    else:
        return None
    row = int(np.flatnonzero(both)[0])
    blob = env.snapshot(0)
    forks = MockSplitEnv(2, config=cfg)
    forks.reset([seed, seed])
    for j in range(2):
        forks.restore(j, blob)
        forks.reseed_future(j, 1)
    fb = forks.observe()
    choices = np.full(len(fb), -1, np.int16)
    choices[np.flatnonzero(fb.keys[:, 0] == 0)[row]] = SLOT_LOCAL
    choices[np.flatnonzero(fb.keys[:, 0] == 1)[row]] = SLOT_OFFER0
    fb = forks.step(choices)
    while len(fb):
        fb = forks.step(np.full(len(fb), -1, np.int16))
    return [{d[:4]: d[4] for d in forks._episodes[j].ack_draws} for j in range(2)]


def test_forks_share_ack_loss_of_the_same_transfer():
    """A physical transfer (sender, receiver, job, attempt) must draw the same ack
    loss in every fork, whatever earlier choices changed the sender's transfer count."""
    cfg = MockConfig(ack_loss_prob=(0.3, 0.5))
    common = differ = 0
    for seed in range(40, 70):
        pair = _fork_pair(seed, cfg)
        if pair is None:
            continue
        a, b = pair
        for key in a.keys() & b.keys():
            common += 1
            differ += a[key] != b[key]
    assert common > 100, common
    assert differ == 0, f"{differ} of {common} shared transfers changed their ack loss"


def test_controlled_subset_and_records():
    env = MockSplitEnv(4, controlled=["E"])
    batches, out = run(env, RandomValidPolicy(0), np.arange(4))
    nodes = np.concatenate([b.keys[:, 1] for b in batches[:-1]])
    assert set(nodes.tolist()) == {4}
    assert np.all(out["decisions"] >= out["fallbacks"])
    env2 = MockSplitEnv(2)
    b = env2.reset([0, 1])
    recs = env2.records_json()
    assert len(recs) == len(b)
    rec = json.loads(recs[0])
    assert rec["schema"] == "oal.obs/1" and len(rec["peers"]) == 4
    assert "split_share" not in json.dumps(rec), "no reward or outcome in a record"


def test_manifest_mock_table(tmp_path):
    p = tmp_path / "m.toml"
    p.write_text("[scenario]\nname = 'x'\n[mock]\nholder_jobs = [5, 6]\ndefer_s = 10.0\n")
    cfg = MockConfig.from_manifest(p)
    assert cfg.holder_jobs == (5, 6) and cfg.defer_s == 10.0
    p.write_text("[mock]\nnot_a_field = 1\n")
    with pytest.raises(ValueError):
        MockConfig.from_manifest(p)


class _FakeNativeBatchEnv:
    """Stands in for oal_engine.BatchEnv without any extension: batches are plain
    attribute bags without time_us, and there is no last_applied or observe."""

    def __init__(self, manifest, num_episodes, controlled="all", workers=0):
        self._m = MockSplitEnv(num_episodes, controlled=controlled)
        self.num_episodes = num_episodes
        self.feature_names = self._m.feature_names
        self.schema_digest = self._m.schema_digest
        self.shapes = self._m.shapes

    @property
    def done(self):
        return self._m.done.tolist()

    @staticmethod
    def _plain(b):
        return SimpleNamespace(**{k: getattr(b, k) for k in BLOCKS})

    def reset(self, seeds):
        return self._plain(self._m.reset(seeds))

    def step(self, choices):
        assert choices.dtype == np.int16
        return self._plain(self._m.step(choices))

    def outcomes(self):
        o = self._m.outcomes()
        return {k: v for k, v in o.items() if k not in ("end_time_us", "decision_outcomes")}

    def records_json(self, rows=None):
        return self._m.records_json(rows)

    def snapshot(self, episode):
        return self._m.snapshot(episode)

    def restore(self, episode, blob):
        self._m.restore(episode, blob)


def test_native_path_degrades_without_extensions(monkeypatch):
    fake = types.ModuleType("oal_engine")
    fake.BatchEnv = _FakeNativeBatchEnv
    monkeypatch.setitem(sys.modules, "oal_engine", fake)
    assert native_available()
    with pytest.raises(ValueError):
        make_env(None, 2)
    env = make_env("unused.toml", 2)
    assert isinstance(env, NativeEnv) and isinstance(env, BatchEnv)
    assert not hasattr(env, "observe") and not hasattr(env, "last_applied")
    ro = collect_episodes(env, as_act_fn(RandomValidPolicy(0)), [1, 2])
    tr = ro.transitions
    assert np.array_equal(tr.applied, tr.proposed)
    assert np.isnan(tr.elapsed_s).all()
    assert tr.reward[tr.done].min() >= 0 and np.all(tr.reward[~tr.done] == 0)
