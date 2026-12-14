"""The shared candidate-scoring network used by every conventional RL baseline.

One set of weights serves all homogeneous nodes. Each row is one node's own
observation; rows never exchange information (no cross-agent attention), and no
layer normalizes across the batch, so a row's output does not depend on which
other rows share its batch.

Structure:
  context   = MLP(self_job, flattened peers, history encoding)     two 64-unit layers
  history   = flattened event window, or a GRU (32 units) run over the same
              window from a zero state for every row (reset per window). The GRU
              skips absent slots using the `history.present` column, located by
              name in the engine's `feature_names` (columns are otherwise opaque)

Every width comes from the environment's `shapes` (block -> per-row shape), so
the network follows the engine's layout without edits.
  score_i   = MLP([context, candidate_i])                           one per menu slot
  value     = Linear(context)                                       scalar critic head
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from oal.env import OBS_FIELDS, Shapes, candidate_dim, context_dim, flat_feature_names, obs_shapes

NEG_INF = -1e9


def to_tensors(obs: Mapping[str, np.ndarray]) -> dict[str, torch.Tensor]:
    out = {}
    for k in OBS_FIELDS:
        a = np.asarray(obs[k])
        out[k] = torch.from_numpy(
            np.ascontiguousarray(a, dtype=bool if k == "valid" else np.float32)
        )
    return out


PRESENCE_FEATURE = "history.present"


def history_presence_column(feature_names: Any, shapes: Shapes | None = None) -> int:
    """Index of the presence flag within a history event, found by name.

    `feature_names` is the engine's mapping of block -> column names (or the flat
    `array.column` list). Raises ValueError when the history block does not
    match the width in `shapes` (when given) or has no presence column, rather
    than gating the GRU on an arbitrary feature.
    """
    if feature_names is None:
        raise ValueError("feature_names are required to locate the history presence column")
    hist = [n for n in flat_feature_names(feature_names) if n.startswith("history.")]
    if shapes is not None and len(hist) != obs_shapes(shapes)["history"][-1]:
        width = obs_shapes(shapes)["history"][-1]
        raise ValueError(f"expected {width} history columns, found {len(hist)}")
    if PRESENCE_FEATURE not in hist:
        raise ValueError(f"feature_names has no {PRESENCE_FEATURE!r} column")
    return hist.index(PRESENCE_FEATURE)


class CandidateScorer(nn.Module):
    def __init__(
        self,
        shapes: Shapes,
        hidden: int = 64,
        recurrent: bool = False,
        gru_hidden: int = 32,
        presence_col: int | None = None,
    ):
        super().__init__()
        self.shapes = obs_shapes(shapes)
        self.recurrent = recurrent
        hist_dim = self.shapes["history"][1]
        if recurrent:
            if presence_col is None or not 0 <= presence_col < hist_dim:
                raise ValueError(
                    "the recurrent encoder needs the history presence column; "
                    "pass history_presence_column(env.feature_names)"
                )
            self.gru = nn.GRUCell(hist_dim, gru_hidden)
            # Saved with the weights, so a checkpoint carries the column it was trained on.
            self.register_buffer("presence_col", torch.tensor(int(presence_col)))
            ctx_in = context_dim(self.shapes, history_out=gru_hidden)
        else:
            self.gru = None
            ctx_in = context_dim(self.shapes)
        self.context = nn.Sequential(
            nn.Linear(ctx_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
        )
        self.scorer = nn.Sequential(
            nn.Linear(hidden + candidate_dim(self.shapes), hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )
        self.critic = nn.Linear(hidden, 1)

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        if self.gru is None:
            return history.flatten(1)
        h = history.new_zeros(history.shape[0], self.gru.hidden_size)
        for t in range(history.shape[1]):
            x = history[:, t]
            col = int(self.presence_col)
            present = x[:, col : col + 1]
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


def build_net(
    seed: int,
    hidden: int,
    recurrent: bool,
    gru_hidden: int,
    feature_names: Any = None,
    presence_col: int | None = None,
    shapes: Shapes | None = None,
) -> CandidateScorer:
    """Initialize from a private stream so the global torch RNG is left untouched.

    `shapes` is the environment's per-row block shapes (`env.shapes`). A
    recurrent net needs `feature_names` (or an explicit `presence_col`, e.g.
    from a checkpoint) to locate the history presence column.
    """
    if shapes is None:
        raise ValueError("build_net needs the environment's shapes (env.shapes)")
    if recurrent and presence_col is None:
        presence_col = history_presence_column(feature_names, shapes)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return CandidateScorer(
            shapes,
            hidden=hidden,
            recurrent=recurrent,
            gru_hidden=gru_hidden,
            presence_col=presence_col if recurrent else None,
        )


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
