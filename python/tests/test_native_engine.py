"""The native environment against the engine's own conformance results: rule-only
episodes, worker-count independence, replay, forks and the hidden-future salt."""

from pathlib import Path

import numpy as np
import pytest

from oal.env import (
    BLOCKS,
    RandomValidPolicy,
    make_env,
    native_available,
    outcome_rows,
    rule_outcomes,
    rule_policies,
)

pytestmark = pytest.mark.skipif(not native_available(), reason="oal_engine is not built")

SPLIT24 = Path(__file__).resolve().parents[2] / "scenarios" / "split24.toml"
CAPS = {"local_only": 6, "static_split": 22, "greedy_pull": 24}


def native(n, workers=2, controlled="all", manifest=SPLIT24, **overrides):
    return make_env(
        manifest, n, controlled=controlled, workers=workers, backend="native", overrides=overrides
    )


def play(env, seeds, policy):
    b = env.reset(seeds)
    seen = [b]
    while len(b):
        b = env.step(policy.act(b))
        seen.append(b)
    out = {int(r["episode"]): r for r in outcome_rows(env.outcomes())}
    return [out[i]["digest"] for i in range(len(seeds))], seen


def test_rule_only_episodes_match_the_conformance_counts():
    assert set(rule_policies()) == set(CAPS)
    for w in (0, 7, 12, 23, 30):
        for policy, cap in CAPS.items():
            rows = rule_outcomes(
                SPLIT24, policy, [0, 1, 2], {"scenario.params.return_window_s": w}, workers=2
            )
            for r in rows:
                assert r["split_delivered"] == min(cap, w), (policy, w)
                assert r["on_time_cohort"] == min(cap, w), (policy, w)
                assert r["split_share"] == pytest.approx(min(cap, w) / 24)
                assert r["fallbacks"] == 0 and r["hard_violations"] == 0
            # split24 makes no random draws, but a node's peer aliases are a
            # permutation keyed by the seed, so digests may differ by seed while
            # every score is the same. Each seed's digest is reproducible.
            again = rule_outcomes(
                SPLIT24, policy, [0, 1, 2], {"scenario.params.return_window_s": w}, workers=1
            )
            assert [r["digest"] for r in again] == [r["digest"] for r in rows]
            keys = ("split_share", "on_time_share", "split_delivered", "decisions")
            assert len({tuple(r[k] for k in keys) for r in rows}) == 1


LAYOUT = (
    Path(__file__).resolve().parents[2] / "crates" / "oal-contract" / "fixtures" / "layout.json"
)


def test_shapes_names_and_digest_come_from_the_contract_layout():
    import json

    import oal_engine

    from oal.env import KEY_COLUMNS, OBS_SCHEMA, native_layout

    doc = json.loads(LAYOUT.read_text())
    assert native_layout() == doc, "the committed layout fixture is the engine's layout"
    assert oal_engine.OBS_SCHEMA == OBS_SCHEMA == doc["schema"]
    env = native(1)
    assert env.layout == doc
    assert env.schema_digest == oal_engine.schema_digest() == doc["schema_digest"]
    blocks = {b["name"]: b for b in doc["blocks"]}
    assert tuple(blocks) == BLOCKS
    assert env.shapes == {k: tuple(b["shape"]) for k, b in blocks.items()}
    assert oal_engine.shapes() == env.shapes
    assert tuple(c["name"] for c in blocks["keys"]["columns"]) == KEY_COLUMNS
    names = {k: [c["name"] for c in b["columns"]] for k, b in blocks.items()}
    assert env.feature_names == {k: names[k] for k in env.feature_names}
    assert set(env.feature_names) == {"self_job", "peers", "history", "candidates"}
    b = env.reset([0])
    for k in BLOCKS:
        assert getattr(b, k).shape[1:] == env.shapes[k]
    assert np.all(np.abs(b.self_job) <= 1) and np.all(np.abs(b.candidates) <= 1)


def test_rule_choices_through_python_reproduce_the_rule_run():
    for policy in CAPS:
        want = rule_outcomes(SPLIT24, policy, [0])[0]["digest"]
        env = native(1, **{"policy.default": policy})
        b = env.reset([0])
        while len(b):
            c = env.rule_choices(policy)
            assert np.array_equal(c, env.rule_choices())
            b = env.step(c)
            assert np.array_equal(env.last_applied, c)
        assert env.outcomes()["digest"][0] == want, policy


def test_worker_count_does_not_change_anything():
    seeds = np.arange(20, 36, dtype=np.uint64)
    d1, b1 = play(native(16, workers=1), seeds, RandomValidPolicy(4))
    d8, b8 = play(native(16, workers=8), seeds, RandomValidPolicy(4))
    assert d1 == d8
    assert len(b1) == len(b8)
    for x, y in zip(b1, b8, strict=True):
        for k in BLOCKS:
            assert np.array_equal(getattr(x, k), getattr(y, k))
    assert len(set(d1)) > 1


def test_replay_and_fork_from_a_snapshot():
    env = native(1)
    b = env.reset([5])
    pol = RandomValidPolicy(6)
    for _ in range(3):
        b = env.step(pol.act(b))
    blob = env.snapshot(0)
    later = []
    while len(b):
        c = pol.act(b)
        later.append(c)
        b = env.step(c)
    original = env.outcomes()["digest"][0]

    forks = native(3)
    forks.reset([5, 5, 5])
    for j in range(3):
        forks.restore(j, blob)
    fb = forks.observe()
    first = True
    k = 0
    while len(fb):
        c = np.full(len(fb), -1, np.int16)
        for j in range(3):
            rows = np.flatnonzero(fb.keys[:, 0] == j)
            if not len(rows):
                continue
            if j < 2:  # slots 0 and 1 replay the recorded choices
                c[rows] = later[k]
            elif first:  # slot 2 forks: abstain once, then the rule
                c[rows] = -1
            else:
                c[rows] = forks.rule_choices()[rows]
        first = False
        k += 1
        fb = forks.step(c)
    out = {int(r["episode"]): r["digest"] for r in outcome_rows(forks.outcomes())}
    assert out[0] == original and out[1] == original, "a restored episode replays exactly"
    assert out[2] != original, "a different choice gives a different episode"


def injected_manifest(tmp_path):
    """split24 with hidden 50% delays on the island adverts to E."""
    text = SPLIT24.read_text()
    fleet = (SPLIT24.parent / "../experiments/fleet/mixed.toml").resolve()
    text = text.replace("../experiments/fleet/mixed.toml", str(fleet))
    blocks = []
    for sender in ("D", "F"):
        for nth in range(12):
            blocks.append(
                "[[scenario.private.injections]]\n"
                f'sender = "{sender}"\nto = "E"\nkind = "advert"\nnth = {nth}\n'
                'effect = "delay"\ndelay_s = 40\nprobability_ppm = 500000\n'
            )
    text = text.replace("[scenario.private]\nfaults = []\ninjections = []\n", "")
    text += "\n[scenario.private]\nfaults = []\n\n" + "\n".join(blocks)
    path = tmp_path / "split24_delays.toml"
    path.write_text(text)
    return path


def test_reseed_future_rekeys_only_the_future(tmp_path):
    m = injected_manifest(tmp_path)
    env = native(1, manifest=m)
    env.reset([3])
    env.step(env.rule_choices())
    blob = env.snapshot(0)
    salts = [None, 0, 5, 5, 6]
    forks = native(len(salts), manifest=m)
    forks.reset([3] * len(salts))
    for j, s in enumerate(salts):
        forks.restore(j, blob)
        if s is not None:
            forks.reseed_future(j, s)
    b = forks.observe()
    while len(b):
        b = forks.step(forks.rule_choices())
    d = {int(r["episode"]): r["digest"] for r in outcome_rows(forks.outcomes())}
    assert d[0] == d[1], "salt 0 is the identity"
    assert d[2] == d[3], "the same salt gives the same future"
    assert d[0] != d[2] and d[2] != d[4], "salts change the hidden future"


def test_manifest_text_and_bad_arguments(tmp_path):
    import oal_engine

    text = SPLIT24.read_text().replace(
        "../experiments/fleet/mixed.toml",
        str((SPLIT24.parent / "../experiments/fleet/mixed.toml").resolve()),
    )
    env = oal_engine.BatchEnv(text, 2, controlled=["E"], workers=1)
    assert len(env.reset([1, 2])) > 0
    with pytest.raises(ValueError):
        oal_engine.BatchEnv(str(SPLIT24), 1, controlled=["Z"])
    with pytest.raises(ValueError):
        oal_engine.BatchEnv(str(SPLIT24), 1, controlled="some")
    with pytest.raises(ValueError):
        oal_engine.BatchEnv(str(tmp_path / "missing.toml"), 1)
    with pytest.raises(ValueError):
        oal_engine.BatchEnv(str(SPLIT24), 1, overrides={"policy.default": "oracle"})
    with pytest.raises(ValueError):
        env.reset([1])
    with pytest.raises(ValueError):
        env.step(np.array([0.5]))
    with pytest.raises(ValueError):
        env.snapshot(5)
    with pytest.raises(ValueError):
        env.restore(0, b"not a snapshot")
    assert env.rust_seconds > 0 and env.workers == 1
