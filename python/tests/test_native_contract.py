"""One set of contract assertions run against both MockSplitEnv and oal_engine.BatchEnv.

Every test takes the `make` fixture, which builds either backend with the same
arguments. The native parameter is skipped when `oal_engine` is not importable.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from oal.env import (
    BLOCKS,
    KEY_WIDTH,
    OBS_DTYPES,
    REQUIRED_OUTCOME_KEYS,
    AbstainPolicy,
    BatchEnv,
    DecisionBatch,
    RandomValidPolicy,
    flat_feature_names,
    make_env,
    native_available,
    obs_shapes,
)

SPLIT24 = Path(__file__).resolve().parents[2] / "scenarios" / "split24.toml"


@pytest.fixture(params=["mock", "native"])
def make(request):
    if request.param == "native" and not native_available():
        pytest.skip("oal_engine is not built")

    def build(n, controlled="all", workers=2):
        return make_env(SPLIT24, n, controlled=controlled, workers=workers, backend=request.param)

    build.backend = request.param
    return build


def run(env, policy, seeds):
    """Run every slot to the end; return (batches, merged outcomes)."""
    batches = [env.reset(seeds)]
    outs = [env.outcomes()]
    while len(batches[-1]):
        batches.append(env.step(policy.act(batches[-1])))
        outs.append(env.outcomes())
    outs = [o for o in outs if len(o["episode"])]
    merged = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    return batches, merged


def test_metadata_and_shapes(make):
    env = make(3)
    assert isinstance(env, BatchEnv)
    assert env.num_episodes == 3
    shapes = obs_shapes(env)
    assert set(shapes) == set(BLOCKS)
    assert shapes["keys"] == (KEY_WIDTH,)
    assert isinstance(env.feature_names, dict)
    for name in ("self_job", "peers", "history", "candidates"):
        assert len(env.feature_names[name]) == shapes[name][-1]
    assert "history.present" in flat_feature_names(env.feature_names)
    assert isinstance(env.schema_digest, str) and env.schema_digest


def test_shapes_dtypes_and_mask_semantics(make):
    env = make(4)
    batches, _ = run(env, RandomValidPolicy(0), np.arange(4))
    shapes = obs_shapes(env)
    assert len(batches) > 2
    for b in batches:
        assert isinstance(b, DecisionBatch)
        b.validate(shapes)
        for k in BLOCKS:
            assert getattr(b, k).dtype == OBS_DTYPES[k]
        assert b.time_us is not None and b.time_us.dtype == np.int64
        assert np.all(np.abs(b.self_job) < 50) and np.all(np.abs(b.candidates) < 50)
    assert len(batches[-1]) == 0


def test_masked_entries_are_refused_and_nothing_changes(make):
    env = make(2)
    b = env.reset([3, 4])
    menu = obs_shapes(env)["valid"][0]
    ok = RandomValidPolicy(0).act(b)
    masked = [
        (i, int(np.flatnonzero(~b.valid[i])[0])) for i in range(len(b)) if not b.valid[i].all()
    ]
    assert masked, "split24 and the mock both pad their menus"
    bad = ok.copy()
    bad[masked[0][0]] = masked[0][1]
    for choices in (bad, np.full(len(b), menu, np.int16), np.full(len(b), -2, np.int16), ok[:-1]):
        with pytest.raises(ValueError):
            env.step(choices)
        again = env.observe()
        for k in BLOCKS:
            assert np.array_equal(getattr(again, k), getattr(b, k)), k
    nxt = env.step(ok)
    assert len(env.last_applied) == len(b)
    assert isinstance(nxt, DecisionBatch)


def test_abstention_applies_a_valid_entry_and_counts_a_fallback(make):
    env = make(2)
    _, out = run(env, AbstainPolicy(), [5, 6])
    assert np.all(out["fallbacks"] == out["decisions"]), "every row abstained"
    assert np.all(out["fallbacks"] >= 1)
    env2 = make(1)
    b = env2.reset([5])
    env2.step(np.full(len(b), -1, np.int16))
    applied = env2.last_applied
    assert applied.dtype == np.int16 and applied.shape == (len(b),)
    for i, a in enumerate(applied):
        assert a == -1 or b.valid[i, a]


def test_row_ordering_and_keys(make):
    env = make(5)
    batches, _ = run(env, RandomValidPolicy(1), np.arange(100, 105))
    seen = {}
    for b in batches[:-1]:
        order = np.lexsort((b.keys[:, 2], b.keys[:, 1], b.time_us, b.keys[:, 0]))
        assert np.array_equal(order, np.arange(len(b))), "rows sorted by episode, time, node, seq"
        assert np.all(b.keys[:, 0] < 5), "keys[:, 0] is the slot index"
        for ep in np.unique(b.keys[:, 0]):
            assert len(np.unique(b.time_us[b.keys[:, 0] == ep])) == 1, "one barrier per episode"
        for ep, node, seq in b.keys.tolist():
            assert seq > seen.get((ep, node), -1), "node-local sequence increases"
            seen[(ep, node)] = seq


def test_outcomes_keys_once_only_and_only_after_the_end(make):
    env = make(3)
    b = env.reset([1, 2, 3])
    assert len(env.outcomes()["episode"]) == 0, "nothing is reported before an episode ends"
    assert not env.done.any()
    _, out = run(env, AbstainPolicy(), [1, 2, 3])
    for k in (*REQUIRED_OUTCOME_KEYS, "end_time_us", "decision_outcomes", "abstentions"):
        assert k in out, k
    assert sorted(out["episode"].tolist()) == [0, 1, 2], "outcome episode is the slot index"
    assert out["seed"].dtype == np.uint64 and out["digest"].dtype.kind == "U"
    assert np.all((out["split_share"] >= 0) & (out["split_share"] <= 1))
    assert np.all(out["on_time_share"] >= out["split_share"])
    for labels in out["decision_outcomes"]:
        assert labels and all(
            isinstance(k, tuple) and len(k) == 2 and len(v) == 2 for k, v in labels.items()
        )
    assert env.done.all()
    assert len(env.outcomes()["episode"]) == 0, "each episode is reported once"
    assert len(b) > 0


def test_determinism_and_digests(make):
    a = run(make(3), RandomValidPolicy(3), [7, 8, 9])[1]
    b = run(make(3), RandomValidPolicy(3), [7, 8, 9])[1]
    assert np.array_equal(a["digest"], b["digest"])
    assert np.array_equal(a["split_share"], b["split_share"])


def test_snapshot_restore_and_observe(make):
    env = make(1)
    b = env.reset([42])
    pol = RandomValidPolicy(9)
    for _ in range(3):
        b = env.step(pol.act(b))
    assert len(b)
    blob = env.snapshot(0)
    at_snapshot = env.observe()
    state = pol.rng.bit_generator.state

    def finish(e, batch):
        while len(batch):
            batch = e.step(pol.act(batch))
        return e.outcomes()

    first = finish(env, b)
    env.restore(0, blob)
    with pytest.raises(RuntimeError):
        env.step(np.zeros(len(at_snapshot), np.int16))
    again = env.observe()
    for k in BLOCKS:
        assert np.array_equal(getattr(again, k), getattr(at_snapshot, k)), k
    pol.rng.bit_generator.state = state
    second = finish(env, again)
    assert first["digest"][0] == second["digest"][0]
    # Into another slot of another environment: rows carry the new slot index.
    other = make(3)
    other.reset([1, 2, 3])
    other.restore(2, blob)
    rows = other.observe()
    mine = rows.keys[:, 0] == 2
    assert np.array_equal(rows.self_job[mine], at_snapshot.self_job)
    assert np.array_equal(rows.keys[mine, 1:], at_snapshot.keys[:, 1:])


def test_reseed_future_is_invisible_now(make):
    env = make(1)
    b0 = env.reset([5])
    env.reseed_future(0, 99)
    b1 = env.observe()
    for k in BLOCKS:
        assert np.array_equal(getattr(b0, k), getattr(b1, k))


def test_reset_episodes_keeps_the_other_slots(make):
    env = make(3)
    b = env.reset([1, 2, 3])
    before = b.select(b.keys[:, 0] != 1)
    after = env.reset_episodes([1], [77])
    kept = after.select(after.keys[:, 0] != 1)
    for k in BLOCKS:
        assert np.array_equal(getattr(kept, k), getattr(before, k))
    assert (after.keys[:, 0] == 1).any()
    with pytest.raises(ValueError):
        env.reset_episodes([0, 0], [1, 2])


def test_controlled_subset_and_records(make):
    roles = ["E"]
    env = make(2, controlled=roles)
    batches, out = run(env, RandomValidPolicy(0), [0, 1])
    nodes = {int(n) for b in batches[:-1] for n in b.keys[:, 1]}
    assert len(nodes) == 1, "only the controlled role exposes rows"
    assert np.all(out["decisions"] >= out["fallbacks"])
    env2 = make(2)
    b = env2.reset([0, 1])
    recs = env2.records_json()
    assert len(recs) == len(b)
    assert len(env2.records_json([0])) == 1
    text = json.dumps([json.loads(r) for r in recs])
    assert "split_share" not in text and "qualifying" not in text, "no outcome in a record"
