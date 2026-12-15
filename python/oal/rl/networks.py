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
import torch.nn.functional as F
from torch import nn

from oal.env import OBS_FIELDS, Shapes, candidate_dim, context_dim, flat_feature_names, obs_shapes

NEG_INF = -1e9


def _as_tensor(arr: Any, dtype: np.dtype) -> torch.Tensor:
    if isinstance(arr, np.ndarray) and arr.dtype == dtype and arr.flags.c_contiguous:
        return torch.from_numpy(arr)
    return torch.from_numpy(np.ascontiguousarray(np.asarray(arr), dtype=dtype))


_BOOL_DTYPE = np.dtype(np.bool_)
_F32_DTYPE = np.dtype(np.float32)


def to_tensors(obs: Mapping[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: _as_tensor(obs[k], _BOOL_DTYPE if k == "valid" else _F32_DTYPE) for k in OBS_FIELDS}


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
            self._presence_col = int(presence_col)
            self.register_buffer("presence_col", torch.tensor(self._presence_col))
            ctx_in = context_dim(self.shapes, history_out=gru_hidden)
        else:
            self.gru = None
            self._presence_col = -1
            ctx_in = context_dim(self.shapes)
        self.context = nn.Sequential(
            nn.Linear(ctx_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
        )
        self.scorer = nn.Sequential(
            nn.Linear(hidden + candidate_dim(self.shapes), hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )
        self.critic = nn.Linear(hidden, 1)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if self.gru is not None:
            self._presence_col = int(self.presence_col)

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        if self.gru is None:
            return history.flatten(1)
        col = self._presence_col
        pres = history[:, :, col]
        w_ih = self.gru.weight_ih
        w_hh = self.gru.weight_hh
        b_ih = self.gru.bias_ih
        b_hh = self.gru.bias_hh
        h = history.new_zeros(history.shape[0], self.gru.hidden_size)
        if history.shape[1] == 0:
            return h
        if bool((pres == 1.0).all()):
            for x in history.unbind(1):
                h = torch._VF.gru_cell(x, h, w_ih, w_hh, b_ih, b_hh)
            return h
        for x, p in zip(history.unbind(1), pres.unbind(1)):
            if not bool(p.any()):
                continue
            g = torch._VF.gru_cell(x, h, w_ih, w_hh, b_ih, b_hh)
            if bool((p == 1.0).all()):
                h = g
            else:
                p1 = p.unsqueeze(1)
                h = p1 * g + (1.0 - p1) * h  # absent slots leave h unchanged
        return h

    def forward(self, self_job, peers, history, candidates):
        c0, c2 = self.context[0], self.context[2]
        s0, s2 = self.scorer[0], self.scorer[2]
        cr = self.critic
        inp = torch.cat((self_job, peers.flatten(1), self.encode_history(history)), dim=1)
        ctx = torch.tanh(F.linear(inp, c0.weight, c0.bias))
        ctx = torch.tanh(F.linear(ctx, c2.weight, c2.bias))
        n = candidates.shape[1]
        pair = torch.cat((ctx.unsqueeze(1).expand(-1, n, -1), candidates), dim=2)
        scores = F.linear(torch.tanh(F.linear(pair, s0.weight, s0.bias)), s2.weight, s2.bias)
        value = F.linear(ctx, cr.weight, cr.bias)
        return scores.squeeze(-1), value.squeeze(-1)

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
    return torch.where(valid.any(dim=1), idx, -1)


def masked_log_softmax(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Log-probabilities over valid slots. Rows with no valid slot are treated as
    uniform over all slots so the result stays finite; such rows abstain."""
    any_valid = valid.any(dim=1, keepdim=True)
    v = torch.where(any_valid, valid, True)
    return torch.log_softmax(masked(scores, v), dim=1)


def masked_entropy(logp: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    p = logp.exp()
    return -(torch.where(valid, p * logp, 0.0)).sum(dim=1)
