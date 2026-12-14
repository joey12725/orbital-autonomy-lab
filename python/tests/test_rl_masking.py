"""Masked action selection and the shared network's per-row independence."""

import numpy as np
import pytest
import torch

from oal.env import DecisionBatch, env_factory, flat_feature_names
from oal.mock_env import MockSplitEnv
from oal.rl import DDQNConfig, DDQNTrainer, IPPOConfig, IPPOTrainer, RLPolicy
from oal.rl.common import sample_rows
from oal.rl.networks import (
    build_net,
    history_presence_column,
    masked_argmax,
    masked_log_softmax,
    to_tensors,
)

torch.set_num_threads(2)
NAMES = flat_feature_names(MockSplitEnv(1).feature_names)
SHAPES = MockSplitEnv(1).shapes
HIST = SHAPES["history"]


def random_masks(rng, n):
    valid = rng.random((n, 8)) < 0.4
    valid[:5] = False  # rows with nothing valid
    return valid


def test_masked_argmax_never_picks_invalid():
    rng = np.random.default_rng(0)
    valid = random_masks(rng, 2000)
    scores = torch.from_numpy(rng.normal(0, 100, (2000, 8)).astype(np.float32))
    # Make invalid slots look best.
    scores = torch.where(torch.from_numpy(valid), scores, scores.abs() + 1e6)
    a = masked_argmax(scores, torch.from_numpy(valid)).numpy()
    has = valid.any(1)
    assert np.all(a[~has] == -1)
    assert np.all(valid[np.flatnonzero(has), a[has]])


def test_sampling_never_picks_invalid():
    rng = np.random.default_rng(1)
    valid = random_masks(rng, 4000)
    logits = torch.from_numpy(rng.normal(0, 5, (4000, 8)).astype(np.float32))
    logits = torch.where(torch.from_numpy(valid), logits, torch.full_like(logits, 50.0))
    p = masked_log_softmax(logits, torch.from_numpy(valid)).exp().double().numpy()
    for _ in range(5):
        a = sample_rows(p, valid, rng)
        has = valid.any(1)
        assert np.all(a[~has] == -1)
        assert np.all(valid[np.flatnonzero(has), a[has]])


def collect_batches(n=6):
    env = env_factory(backend="mock")(4)
    b = env.reset(np.arange(4))
    out = []
    while len(b) and len(out) < n:
        out.append(b)
        b = env.step(np.full(len(b), -1, np.int16))
    return out


def test_policies_choose_valid_slots_on_mock():
    f = env_factory(backend="mock")
    ddqn = DDQNTrainer(f, DDQNConfig(episodes_per_wave=2), 0)
    ippo = IPPOTrainer(f, IPPOConfig(episodes_per_wave=2), 0)
    for b in collect_batches():
        for choices in (
            ddqn.act(b)[0],
            ippo.act(b)[0],
            ippo.policy(greedy=True).act(b),
            RLPolicy(ippo.net, "ippo", greedy=False, seed=3).act(b),
        ):
            assert np.all(b.valid[np.arange(len(b)), choices])


def test_rows_are_independent_of_batch_composition():
    for recurrent in (False, True):
        net = build_net(0, 64, recurrent, 32, feature_names=NAMES, shapes=SHAPES)
        b = DecisionBatch.coerce(collect_batches(1)[0])
        obs = to_tensors(b.obs())
        with torch.no_grad():
            scores, value = net.forward_obs(obs)
            for i in range(len(b)):
                one = to_tensors(b.select([i]).obs())
                s1, v1 = net.forward_obs(one)
                torch.testing.assert_close(s1[0], scores[i], atol=1e-6, rtol=0)
                torch.testing.assert_close(v1[0], value[i], atol=1e-6, rtol=0)


def test_gru_ignores_absent_history_slots():
    net = build_net(0, 64, True, 32, feature_names=NAMES, shapes=SHAPES)
    rng = np.random.default_rng(2)
    h = rng.normal(size=(1, *HIST)).astype(np.float32)
    h[0, :, 0] = 1.0
    h[0, :3] = 0.0  # three absent (padding) slots, then five events
    full = net.encode_history(torch.from_numpy(h))
    short = net.encode_history(torch.from_numpy(h[:, 3:]))
    torch.testing.assert_close(full, short)


def test_gru_presence_column_is_found_by_name():
    """The GRU gate follows `history.present` wherever the engine puts it."""
    hist = [n for n in NAMES if n.startswith("history.")]
    assert history_presence_column(NAMES) == hist.index("history.present")
    assert history_presence_column(MockSplitEnv(1).feature_names, SHAPES) == hist.index(
        "history.present"
    )
    # Move the presence column to position 5 of the history block.
    moved = [n for n in hist if n != "history.present"]
    moved.insert(5, "history.present")
    names = [n for n in NAMES if not n.startswith("history.")] + moved
    assert history_presence_column(names) == 5
    net = build_net(0, 64, True, 32, feature_names=names, shapes=SHAPES)
    rng = np.random.default_rng(2)
    h = rng.normal(size=(1, *HIST)).astype(np.float32)
    h[0, :, 5] = 1.0
    h[0, :3] = 0.0
    h[0, :3, 0] = 1.0  # column 0 is no longer the presence flag
    full = net.encode_history(torch.from_numpy(h))
    short = net.encode_history(torch.from_numpy(h[:, 3:]))
    torch.testing.assert_close(full, short)
    with pytest.raises(ValueError):
        history_presence_column([n for n in NAMES if n != "history.present"] + ["history.x"])
    with pytest.raises(ValueError):
        build_net(0, 64, True, 32, shapes=SHAPES)  # no feature names: refuse rather than guess


def test_recurrent_checkpoint_keeps_presence_column(tmp_path):
    from oal.rl import RecurrentIPPOConfig, RecurrentIPPOTrainer, load_policy

    t = RecurrentIPPOTrainer(
        env_factory(backend="mock"), RecurrentIPPOConfig(episodes_per_wave=2), 0
    )
    t.save(tmp_path / "r.pt")
    pol = load_policy(tmp_path / "r.pt")
    assert int(pol.net.presence_col) == history_presence_column(NAMES)
