"""The shared candidate-scoring network used by every conventional RL baseline.

One set of weights serves all homogeneous nodes. Each row is one node's own
observation; rows never exchange information (no cross-agent attention), and no
layer normalizes across the batch, so a row's output does not depend on which
other rows share its batch.

Structure:
  context   = MLP(self_job, flattened peers, history encoding)     two 64-unit layers
  history   = flattened 8x8 window, or a GRU (32 units) run over the same
              window from a zero state for every row (reset per window)
  score_i   = MLP([context, candidate_i])                           one per menu slot
  value     = Linear(context)                                       scalar critic head
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn

from oal.env import CAND_DIM, HIST_DIM, HIST_LEN, MAX_PEERS, OBS_FIELDS, PEER_DIM, SELF_DIM

NEG_INF = -1e9


def to_tensors(obs: Mapping[str, np.ndarray]) -> dict[str, torch.Tensor]:
    out = {}
    for k in OBS_FIELDS:
        a = np.asarray(obs[k])
        out[k] = torch.from_numpy(
            np.ascontiguousarray(a, dtype=bool if k == "valid" else np.float32)
        )
    return out


class CandidateScorer(nn.Module):
    def __init__(self, hidden: int = 64, recurrent: bool = False, gru_hidden: int = 32):
        super().__init__()
        self.recurrent = recurrent
        if recurrent:
            self.gru = nn.GRUCell(HIST_DIM, gru_hidden)
            hist_out = gru_hidden
        else:
            self.gru = None
            hist_out = HIST_LEN * HIST_DIM
        ctx_in = SELF_DIM + MAX_PEERS * PEER_DIM + hist_out
        self.context = nn.Sequential(
            nn.Linear(ctx_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
        )
        self.scorer = nn.Sequential(
            nn.Linear(hidden + CAND_DIM, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )
        self.critic = nn.Linear(hidden, 1)

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        if self.gru is None:
            return history.flatten(1)
        h = history.new_zeros(history.shape[0], self.gru.hidden_size)
        for t in range(history.shape[1]):
            x = history[:, t]
            present = x[:, :1]
            h = present * self.gru(x, h) + (1.0 - present) * h  # absent slots leave h unchanged
        return h

    def forward(self, self_job, peers, history, candidates):
        ctx = self.context(
            torch.cat([self_job, peers.flatten(1), self.encode_history(history)], dim=1)
        )
        n = candidates.shape[1]
        pair = torch.cat([ctx.unsqueeze(1).expand(-1, n, -1), candidates], dim=2)
        scores = self.scorer(pair).squeeze(-1)
        value = self.critic(ctx).squeeze(-1)
        return scores, value

    def forward_obs(self, obs: Mapping[str, torch.Tensor]):
        return self(obs["self_job"], obs["peers"], obs["history"], obs["candidates"])


def build_net(seed: int, hidden: int, recurrent: bool, gru_hidden: int) -> CandidateScorer:
    """Initialize from a private stream so the global torch RNG is left untouched."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return CandidateScorer(hidden=hidden, recurrent=recurrent, gru_hidden=gru_hidden)


def masked(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return scores.masked_fill(~valid, NEG_INF)


def masked_argmax(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Argmax over valid slots; -1 (abstain) for rows with no valid slot."""
    idx = masked(scores, valid).argmax(dim=1)
    return torch.where(valid.any(dim=1), idx, torch.full_like(idx, -1))


def masked_log_softmax(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Log-probabilities over valid slots. Rows with no valid slot are treated as
    uniform over all slots so the result stays finite; such rows abstain."""
    any_valid = valid.any(dim=1, keepdim=True)
    v = torch.where(any_valid, valid, torch.ones_like(valid))
    return torch.log_softmax(masked(scores, v), dim=1)


def masked_entropy(logp: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    p = logp.exp()
    return -(torch.where(valid, p * logp, torch.zeros_like(p))).sum(dim=1)
