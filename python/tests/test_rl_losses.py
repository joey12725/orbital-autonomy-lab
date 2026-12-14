"""The Double DQN target and the PPO loss terms on hand-set numbers.

The learning smoke tests only show that some signal flows; these pin down the
algorithms themselves, so a plain-DQN target, an ignored next-state mask, a
flipped entropy sign, a missing baseline or a missing clip fails here.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import oal.rl.ddqn as ddqn_mod
import oal.rl.ippo as ippo_mod
from oal.env import (
    CAND_DIM,
    HIST_DIM,
    HIST_LEN,
    MAX_CANDIDATES,
    MAX_PEERS,
    PEER_DIM,
    SELF_DIM,
    env_factory,
)
from oal.rl import DDQNConfig, DDQNTrainer, IPPOConfig, IPPOTrainer
from oal.rl.ddqn import double_dqn_target
from oal.rl.ippo import advantages, ppo_loss

torch.set_num_threads(2)


class FixedQ(torch.nn.Module):
    """Returns preset scores for row id self_job[:, 0]."""

    def __init__(self, table):
        super().__init__()
        self.table = torch.tensor(table, dtype=torch.float32)

    def forward_obs(self, obs):
        rid = obs["self_job"][:, 0].long()
        return self.table[rid], torch.zeros(len(rid))


def obs_rows(valid):
    valid = np.asarray(valid, bool)
    b = len(valid)
    obs = {
        "self_job": torch.zeros(b, SELF_DIM),
        "peers": torch.zeros(b, MAX_PEERS, PEER_DIM),
        "history": torch.zeros(b, HIST_LEN, HIST_DIM),
        "candidates": torch.zeros(b, MAX_CANDIDATES, CAND_DIM),
        "valid": torch.from_numpy(valid),
    }
    obs["self_job"][:, 0] = torch.arange(b, dtype=torch.float32)
    return obs


def pad(x, fill=0.0):
    return list(x) + [fill] * (MAX_CANDIDATES - len(x))


def test_double_dqn_target_uses_online_argmax_under_next_mask_and_target_value():
    #           slot:    0     1     2
    online = [pad([1.0, 5.0, 3.0]), pad([2.0, 1.0]), pad([9.0]), pad([0.0, 4.0])]
    target = [pad([40.0, 20.0, 30.0]), pad([7.0, 8.0]), pad([6.0]), pad([1.0, 2.0])]
    valid = [
        pad([True, False, True], False),  # slot 1 is best online but invalid
        pad([True, True], False),
        pad([], False),  # no valid slot: no continuation value
        pad([True, True], False),
    ]
    ret = torch.tensor([0.1, 0.75, 0.2, 0.0])
    disc = torch.tensor([1.0, 0.0, 1.0, 0.5])  # row 1 terminal, row 3 discounted
    y = double_dqn_target(FixedQ(online), FixedQ(target), obs_rows(valid), ret, disc)
    # Row 0: online argmax over valid {0, 2} is 2; the target net values it at 30.
    # Plain DQN would give 40, an ignored mask 20, swapped networks 1.
    expected = [0.1 + 30.0, 0.75, 0.2, 0.0 + 0.5 * 2.0]
    torch.testing.assert_close(y, torch.tensor(expected))


def test_ddqn_update_regresses_applied_q_on_the_double_dqn_target(monkeypatch):
    t = DDQNTrainer(
        env_factory(backend="mock"),
        DDQNConfig(episodes_per_wave=2, batch_size=16, learning_starts=1, max_grad_norm=1e9),
        seed=0,
    )
    t.replay.add(ddqn_mod.nstep_items(t.collect(t.act).transitions, 5, 1.0))
    seen = {}

    def spy(online, target, boot, ret, disc):
        assert online is t.net and target is t.target
        y = double_dqn_target(online, target, boot, ret, disc)
        seen["y"], seen["ret"], seen["disc"] = y, ret, disc
        return y

    monkeypatch.setattr(ddqn_mod, "double_dqn_target", spy)
    state = t.rng.bit_generator.state
    batch = t.replay.sample(t.rng, 16)
    t.rng.bit_generator.state = state
    obs = ddqn_mod.to_tensors({k: batch[k] for k in ddqn_mod.OBS_FIELDS})
    with torch.no_grad():
        q, _ = t.net.forward_obs(obs)
        q_a = q.gather(1, torch.from_numpy(batch["action"])[:, None]).squeeze(1)
    loss = t.update()
    torch.testing.assert_close(seen["ret"], torch.from_numpy(batch["ret"]))
    torch.testing.assert_close(seen["disc"], torch.from_numpy(batch["disc"]))
    expected = F.huber_loss(q_a, seen["y"], delta=t.config.huber_delta)
    assert loss == pytest.approx(float(expected), rel=1e-5)


def test_advantage_subtracts_the_baseline():
    ret = np.array([1.0, 1.0, 0.0])
    v = np.array([0.5, 0.8, 0.1])
    raw = advantages(ret, v, normalize=False)
    np.testing.assert_allclose(raw, [0.5, 0.2, -0.1], rtol=1e-6)
    a = np.array([0.5, 0.2, -0.1])
    np.testing.assert_allclose(
        advantages(ret, v, normalize=True), (a - a.mean()) / (a.std() + 1e-8), atol=1e-6
    )


def _ppo_case():
    valid = torch.tensor([pad([True, True, True], False), pad([True, True], False)])
    scores = torch.tensor([pad([0.5, -0.2, 1.0]), pad([0.3, 0.0])], requires_grad=True)
    action = torch.tensor([0, 1])
    with torch.no_grad():
        logp = torch.log_softmax(scores.masked_fill(~valid, -1e9), 1).gather(1, action[:, None])
    # Ratios 1.5 (outside the clip, positive advantage) and 0.5 (outside, negative).
    old_logp = logp.squeeze(1) - torch.log(torch.tensor([1.5, 0.5]))
    adv = torch.tensor([1.0, -1.0])
    value = torch.tensor([0.4, 0.9], requires_grad=True)
    ret = torch.tensor([1.0, 0.0])
    return scores, value, valid, action, old_logp, adv, ret


def test_ppo_loss_terms_on_known_numbers():
    scores, value, valid, action, old_logp, adv, ret = _ppo_case()
    loss, terms = ppo_loss(scores, value, valid, action, old_logp, adv, ret, 0.2, 0.5, 0.1)
    loss, terms = loss.detach(), {k: v.detach() for k, v in terms.items()}
    # Clipped surrogate: min(1.5*1, 1.2*1) = 1.2 and min(0.5*-1, 0.8*-1) = -0.8.
    assert float(terms["policy_loss"]) == pytest.approx(-(1.2 - 0.8) / 2, abs=1e-5)
    assert float(terms["value_loss"]) == pytest.approx((0.6**2 + 0.9**2) / 2, abs=1e-6)
    ent = []
    for row, n in ((np.array([0.5, -0.2, 1.0]), 3), (np.array([0.3, 0.0]), 2)):
        p = np.exp(row[:n] - row[:n].max())
        p /= p.sum()
        ent.append(-(p * np.log(p)).sum())
    assert float(terms["entropy"]) == pytest.approx(np.mean(ent), abs=1e-5)
    assert float(terms["clip_frac"]) == 1.0
    # The entropy term is a bonus: it lowers the loss.
    expected = -0.2 + 0.5 * (0.6**2 + 0.9**2) / 2 - 0.1 * np.mean(ent)
    assert float(loss) == pytest.approx(expected, abs=1e-5)


def test_ppo_clip_stops_the_policy_gradient_outside_the_trust_region():
    scores, value, valid, action, old_logp, adv, ret = _ppo_case()
    loss, _ = ppo_loss(scores, value, valid, action, old_logp, adv, ret, 0.2, 0.0, 0.0)
    loss.backward()
    assert torch.all(scores.grad == 0), "both ratios are clipped: no policy gradient"
    # Inside the clip the gradient flows.
    scores, value, valid, action, old_logp, adv, ret = _ppo_case()
    loss, _ = ppo_loss(scores, value, valid, action, old_logp, adv, ret, 0.9, 0.0, 0.0)
    loss.backward()
    assert scores.grad.abs().sum() > 0


def test_ippo_iteration_feeds_baseline_advantages_to_the_loss(monkeypatch):
    calls = {"adv": [], "loss_adv": [], "loss_ret": []}

    def adv_spy(ret, old_value, normalize):
        out = advantages(ret, old_value, normalize)
        calls["adv"].append((np.array(ret), np.array(old_value), out))
        return out

    def loss_spy(scores, value, valid, action, old_logp, adv, ret, *rest):
        calls["loss_adv"].append(adv.numpy().copy())
        calls["loss_ret"].append(ret.numpy().copy())
        return ppo_loss(scores, value, valid, action, old_logp, adv, ret, *rest)

    monkeypatch.setattr(ippo_mod, "advantages", adv_spy)
    monkeypatch.setattr(ippo_mod, "ppo_loss", loss_spy)
    t = IPPOTrainer(
        env_factory(backend="mock"),
        IPPOConfig(episodes_per_wave=2, epochs=1, minibatch_size=100_000),
        seed=0,
    )
    t.iteration()
    ((ret, old_v, out),) = calls["adv"]
    assert np.all((ret >= 0) & (ret <= 1)) and np.any(old_v != 0)
    assert len(calls["loss_adv"]) == 1
    np.testing.assert_allclose(np.sort(calls["loss_adv"][0]), np.sort(out), rtol=1e-6)
    np.testing.assert_allclose(np.sort(calls["loss_ret"][0]), np.sort(ret), rtol=1e-6)
