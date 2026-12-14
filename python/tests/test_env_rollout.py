"""Credit assignment of the rollout collector on a hand-built trace."""

import numpy as np
import pytest

from oal.env import (
    OBS_DTYPES,
    DecisionBatch,
    collect_episodes,
    nstep_targets,
    returns_to_go,
)
from oal.mock_env import MOCK_SHAPES

S = 1_000_000

# (slot, node, seq, time_s, row id). Row id is written into self_job[0].
SCRIPT = [
    [(0, 10, 0, 0, 1), (0, 11, 0, 0, 2), (1, 10, 0, 0, 3)],
    [(0, 10, 1, 5, 4), (1, 10, 1, 7, 5)],
    [(0, 10, 2, 9, 6)],
    [],
]
# Outcomes released after each step (index = step number, 1-based).
ENDS = {2: [(1, 0.25, 20)], 3: [(0, 0.75, 30)]}


def make_batch(rows):
    b = len(rows)
    arrays = {k: np.zeros((b, *shape), OBS_DTYPES[k]) for k, shape in MOCK_SHAPES.items()}
    arrays["valid"][:, :3] = True
    for i, (slot, node, seq, _, rid) in enumerate(rows):
        arrays["keys"][i] = (slot, node, seq)
        arrays["self_job"][i, 0] = rid
    return DecisionBatch(**arrays, time_us=np.array([r[3] * S for r in rows], np.int64))


class ScriptedEnv:
    """Replays SCRIPT. An abstention is applied as slot 2 (the 'rule')."""

    num_episodes = 2
    feature_names: tuple = ()
    schema_digest = "scripted"
    shapes = MOCK_SHAPES

    def __init__(self):
        self.step_no = 0
        self.pending = []
        self.ended = set()
        self.last_applied = None

    @property
    def done(self):
        return np.array([s in self.ended for s in range(2)])

    def reset(self, seeds):
        assert len(seeds) == 2
        self.step_no = 0
        return make_batch(SCRIPT[0])

    def step(self, choices):
        assert len(choices) == len(SCRIPT[self.step_no])
        self.last_applied = np.where(np.asarray(choices) < 0, 2, choices).astype(np.int16)
        self.step_no += 1
        self.pending = ENDS.get(self.step_no, [])
        for slot, _, _ in self.pending:
            self.ended.add(slot)
        return make_batch(SCRIPT[self.step_no])

    def outcomes(self):
        p, self.pending = self.pending, []
        return {
            "episode": np.array([x[0] for x in p], np.int64),
            "seed": np.array([x[0] + 100 for x in p], np.uint64),
            "split_share": np.array([x[1] for x in p]),
            "end_time_us": np.array([x[2] * S for x in p], np.int64),
        }


def policy(batch):
    rid = batch.self_job[:, 0]
    choices = np.where(rid == 4, -1, 1).astype(np.int16)  # row 4 abstains
    return choices, {"row_id": rid.copy()}


def test_hand_built_trace():
    ro = collect_episodes(ScriptedEnv(), policy, [100, 101])
    tr = ro.transitions
    assert ro.num_transitions == len(tr) == 6
    assert tr.extras["row_id"].tolist() == [1, 2, 3, 4, 5, 6]
    rid = tr.self_job[:, 0].tolist()
    assert rid == [1, 2, 3, 4, 5, 6]
    nxt = tr.next_self_job[:, 0].tolist()
    # Each transition runs to the same node's next decision in the same episode.
    assert nxt == [4, 0, 5, 6, 0, 0]
    assert tr.done.tolist() == [False, True, False, False, True, True]
    assert np.all(tr.next_valid[tr.done] == False)
    # Reward only on each participating node's last transition, R after the episode.
    assert tr.reward.tolist() == [0.0, 0.75, 0.0, 0.0, 0.25, 0.75]
    assert tr.elapsed_s.tolist() == [5.0, 30.0, 7.0, 4.0, 13.0, 21.0]
    assert tr.proposed.tolist() == [1, 1, 1, -1, 1, 1]
    assert tr.applied.tolist() == [1, 1, 1, 2, 1, 1]
    assert tr.seed.tolist() == [100, 100, 101, 100, 101, 100]
    assert [o["episode"] for o in ro.outcomes] == [0, 1]


def test_returns_and_nstep_targets():
    tr = collect_episodes(ScriptedEnv(), policy, [100, 101]).transitions
    assert returns_to_go(tr).tolist() == pytest.approx([0.75, 0.75, 0.25, 0.75, 0.25, 0.75])
    g, boot, disc = nstep_targets(tr, n=2)
    # Chain (slot 0, node 10) = transitions 0, 3, 5.
    assert g[0] == 0.0 and boot[0] == 3 and disc[0] == 1.0
    assert g[3] == pytest.approx(0.75) and boot[3] == -1
    assert g[5] == pytest.approx(0.75) and boot[5] == -1
    # Chain (slot 1, node 10) = transitions 2, 4.
    assert g[2] == pytest.approx(0.25) and boot[2] == -1
    g5, boot5, _ = nstep_targets(tr, n=5)
    assert np.all(boot5 == -1) and g5.tolist() == pytest.approx(returns_to_go(tr).tolist())


def test_rejects_wrong_choice_count():
    def bad(batch):
        return np.zeros(len(batch) + 1, np.int16), {}

    with pytest.raises(ValueError):
        collect_episodes(ScriptedEnv(), bad, [100, 101])


class NoChoiceEnv(ScriptedEnv):
    """Like ScriptedEnv, but the decision with row id 4 offers no valid slot."""

    @staticmethod
    def _mask(b):
        b.valid[b.self_job[:, 0] == 4] = False
        return b

    def reset(self, seeds):
        return self._mask(super().reset(seeds))

    def step(self, choices):
        return self._mask(super().step(choices))


def test_bootstrap_skips_an_observation_without_choice():
    """Chain (slot 0, node 10) = transitions 0, 3, 5 with returns 0.75. Transition 3
    (row 4) offers no valid slot, so a 1-step target for transition 0 must not
    bootstrap from it (an empty max) but extend to row 6."""
    tr = collect_episodes(NoChoiceEnv(), policy, [100, 101]).transitions
    assert not tr.next_valid[0].any()
    g, boot, disc = nstep_targets(tr, n=1)
    assert boot[0] == 3 and disc[0] == 1.0 and g[0] == 0.0
    assert tr.next_self_job[boot[0], 0] == 6 and tr.next_valid[boot[0]].any()
    # The old behaviour, kept behind the flag, bootstraps from the empty row.
    _, boot_old, _ = nstep_targets(tr, n=1, extend_past_no_choice=False)
    assert boot_old[0] == 0

    from oal.rl.ddqn import nstep_items

    items = nstep_items(tr, n=1, gamma=1.0)
    first = int(np.flatnonzero(items["self_job"][:, 0] == 1)[0])
    assert items["boot_self_job"][first, 0] == 6 and items["disc"][first] == 1.0
    assert items["boot_valid"][first].any()
