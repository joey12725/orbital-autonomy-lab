"""G4 on the native engine (protocol OAL-CPU-01, Experiment F): snapshot, restore and
replay; hidden-future salts on a lossy link; outcome timing; the record-tensor join;
abstention versus the frozen strongest rule as the continuation policy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from oal.env import make_env, native_available, outcome_rows, rule_outcomes

pytestmark = pytest.mark.skipif(not native_available(), reason="oal_engine is not built")

REPO = Path(__file__).resolve().parents[2]
SPLIT24 = REPO / "scenarios" / "split24.toml"
RSTAR = json.loads((REPO / "experiments" / "program" / "frozen" / "rstar.json").read_text())[
    "rstar"
]
A2 = REPO / "scenarios" / "families" / "prereg-a" / "prereg-a2.toml"
# A development parent (integration namespace) whose A2 draw has 15% receipt loss.
LOSSY = {"family": "prereg_a2", "regime": "c10_ample", "seed": 1001}


def native(manifest, n, **overrides):
    return make_env(manifest, n, controlled="all", workers=1, backend="native", overrides=overrides)


@pytest.fixture(scope="module")
def lossy_manifest():
    from oal.program import f_corpus as F

    binary = F.oal_binary()
    if not binary.exists():
        pytest.skip(f"oal binary {binary} not built (set OAL_BIN or CARGO_TARGET_DIR)")
    text = F.generate_manifest(binary, str(A2), LOSSY["family"], LOSSY["regime"], LOSSY["seed"])
    assert 'kind = "receipt"' in text and "probability_ppm = 150000" in text
    return text


def _observation(env):
    b = env.observe()
    blocks = {k: np.array(getattr(b, k)) for k in ("keys", "self_job", "candidates", "valid")}
    return env.records_json(), blocks


def test_snapshot_restore_observe_and_replay_give_the_same_digest():
    env = native(SPLIT24, 1, **{"policy.default": RSTAR})
    b = env.reset([7])
    for _ in range(4):
        b = env.step(env.rule_choices(RSTAR))
    blob = env.snapshot(0)
    recs, blocks = _observation(env)
    while len(b):
        b = env.step(env.rule_choices(RSTAR))
    (want,) = outcome_rows(env.outcomes())

    again = native(SPLIT24, 2, **{"policy.default": RSTAR})
    again.restore(1, blob)  # a slot that was never reset
    again.reset([7, 9])
    again.restore(0, blob)
    again.restore(1, blob)
    b = again.observe()
    rows0 = np.flatnonzero(b.keys[:, 0] == 0)
    rows1 = np.flatnonzero(b.keys[:, 0] == 1)
    assert [again.records_json()[i] for i in rows0] == recs
    assert [again.records_json()[i] for i in rows1] == recs
    assert np.array_equal(b.self_job[rows0], blocks["self_job"])
    assert np.array_equal(b.candidates[rows1], blocks["candidates"])
    while len(b):
        b = again.step(again.rule_choices(RSTAR))
    got = {int(r["episode"]): r for r in outcome_rows(again.outcomes())}
    assert got[0]["digest"] == got[1]["digest"] == want["digest"]
    assert got[0]["decision_outcomes"] == want["decision_outcomes"]


def test_reseed_future_on_a_lossy_link(lossy_manifest):
    seed = LOSSY["seed"]
    env = native(lossy_manifest, 1, **{"policy.default": RSTAR})
    env.reset(np.array([seed], np.uint64))
    env.step(env.rule_choices(RSTAR))
    blob = env.snapshot(0)
    past, _ = _observation(env)
    salts = [None, 0, 1, 2, 3, 4]
    forks = native(lossy_manifest, len(salts), **{"policy.default": RSTAR})
    for j, s in enumerate(salts):
        forks.restore(j, blob)
        if s is not None:
            forks.reseed_future(j, s)
    b = forks.observe()
    recs = forks.records_json()
    for j in range(len(salts)):
        rows = np.flatnonzero(b.keys[:, 0] == j)
        assert [recs[i] for i in rows] == past, "re-keying the future leaves the past untouched"
    while len(b):
        b = forks.step(forks.rule_choices(RSTAR))
    out = {int(r["episode"]): r for r in outcome_rows(forks.outcomes())}
    base = out[0]
    assert out[1]["digest"] == base["digest"], "salt 0 is the identity"
    changed = [
        s
        for j, s in enumerate(salts)
        if s not in (None, 0)
        and out[j]["digest"] != base["digest"]
        and out[j]["decision_outcomes"] != base["decision_outcomes"]
    ]
    assert len(changed) >= 2, f"salts that changed a later receipt draw: {changed}"


def test_salt_zero_is_the_identity_and_the_teacher_uses_salts_one_to_four(lossy_manifest):
    """Salt 0 reproduces the unsalted continuation under identical actions (checked on the
    stochastic lossy parent, where any other salt changes later draws), so the teacher reserves
    it for that check and forks four fresh futures 1-4 in that order."""
    from oal.ranker.demonstrations import FORK_V1_SALTS

    assert FORK_V1_SALTS == (1, 2, 3, 4)
    env = native(lossy_manifest, 1, **{"policy.default": RSTAR})
    env.reset(np.array([LOSSY["seed"]], np.uint64))
    for _ in range(3):
        env.step(env.rule_choices(RSTAR))
    blob = env.snapshot(0)
    pair = native(lossy_manifest, 2, **{"policy.default": RSTAR})
    pair.restore(0, blob)
    pair.restore(1, blob)
    pair.reseed_future(1, 0)
    b = pair.observe()
    while len(b):
        choices = pair.rule_choices(RSTAR)
        rows0 = [i for i in range(len(b)) if int(b.keys[i, 0]) == 0]
        rows1 = [i for i in range(len(b)) if int(b.keys[i, 0]) == 1]
        assert [int(choices[i]) for i in rows0] == [int(choices[i]) for i in rows1]
        b = pair.step(choices)
    a, z = sorted(outcome_rows(pair.outcomes()), key=lambda o: int(o["episode"]))
    assert a["digest"] == z["digest"] and a["decision_outcomes"] == z["decision_outcomes"]


def test_decision_outcomes_are_readable_only_after_the_episode_ends():
    env = native(SPLIT24, 1, **{"policy.default": RSTAR})
    b = env.reset([4])
    steps = 0
    while len(b):
        out = env.outcomes()
        assert len(out["digest"]) == 0 and len(out["decision_outcomes"]) == 0
        b = env.step(env.rule_choices(RSTAR))
        steps += 1
    (row,) = outcome_rows(env.outcomes())
    assert steps > 0 and len(row["decision_outcomes"]) > 0
    assert len(env.outcomes()["digest"]) == 0, "an outcome is reported once"


def test_record_json_and_tensor_rows_of_a_barrier_join_without_ambiguity():
    from oal.env import native_layout
    from oal.program.f_corpus import join_check

    layout = native_layout()
    env = native(SPLIT24, 3, **{"policy.default": RSTAR})
    b = env.reset([1, 2, 3])
    joined = 0
    while len(b):
        recs = [json.loads(r) for r in env.records_json()]
        assert len(recs) == len(b)
        keys = {(int(k[0]), int(k[1]), int(k[2])) for k in b.keys}
        assert len(keys) == len(b), "routing keys identify the rows of a barrier"
        for i, rec in enumerate(recs):
            tensors = {k: np.array(getattr(b, k)[i]) for k in ("self_job", "candidates", "valid")}
            assert join_check(rec, tensors, layout, int(b.time_us[i])) == []
            joined += 1
        # Each row of records_json(rows=[i]) is row i of the full list.
        if len(b) > 1:
            assert env.records_json([len(b) - 1]) == [env.records_json()[-1]]
        b = env.step(env.rule_choices(RSTAR))
    assert joined > 20


def test_abstention_applies_the_manifest_fallback_not_the_rule():
    env = native(SPLIT24, 1, **{"policy.default": RSTAR})
    b = env.reset([3])
    while len(b):
        recs = [json.loads(r) for r in env.records_json()]
        b2 = env.step(np.full(len(b), -1, np.int16))
        for i, rec in enumerate(recs):
            applied = int(env.last_applied[i])
            assert rec["candidates"][applied]["action"] == "defer"  # split24 fallback
        b = b2
    (abstain,) = outcome_rows(env.outcomes())
    assert abstain["abstentions"] > 0 and abstain["fallbacks"] == abstain["abstentions"]
    rule = rule_outcomes(SPLIT24, RSTAR, [3])[0]
    assert abstain["digest"] != rule["digest"]


def test_continuation_policy_is_the_frozen_strongest_rule_supplied_directly():
    from oal.ranker.demonstrations import (
        AbstainPolicy,
        DemoConfig,
        EngineRule,
        Focal,
        default_rule_policy,
        fork_continuations,
        generate_demonstrations,
    )

    assert RSTAR == "edf_pull"
    want = rule_outcomes(SPLIT24, RSTAR, [5])[0]
    env = native(SPLIT24, 1)  # the manifest default is greedy_pull, not R*
    rule = EngineRule(RSTAR)
    b = env.reset([5])
    while len(b):
        b = env.step(rule.choices(env, b))
    assert outcome_rows(env.outcomes())[0]["digest"] == want["digest"]
    assert isinstance(default_rule_policy(env, RSTAR), EngineRule)

    def factory(n):
        return native(SPLIT24, n)

    with pytest.raises(ValueError, match="fallback"):
        generate_demonstrations(factory, [5], DemoConfig(), continuation_policy=AbstainPolicy())
    b = env.reset([5])
    focal = Focal(
        int(b.keys[0, 1]),
        int(b.keys[0, 2]),
        env.snapshot(0),
        tuple(int(i) for i in np.flatnonzero(b.valid[0])),
    )
    with pytest.raises(ValueError, match="fallback"):
        fork_continuations(factory, [focal], continuation=AbstainPolicy())
    with pytest.raises(ValueError, match="k_effective = 1"):
        fork_continuations(factory, [focal], salts=(1,))
    # Every candidate sees the same four futures; the focal row gets the candidate, all
    # other rows and later decisions get R*.
    res = fork_continuations(factory, [focal], continuation=EngineRule(RSTAR))
    (f,) = res["focals"]
    assert f["prefork_identical"]
    assert [c["id"] for c in f["candidates"]] == list(focal.candidates)
    for c in f["candidates"]:
        assert all(c["applied"]) and len(c["share"]) == 4
    assert res["continuations"] == 4 * len(focal.candidates)
