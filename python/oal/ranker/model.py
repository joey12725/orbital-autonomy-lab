"""The Jev-style numerical candidate ranker.

Per candidate, a small MLP reads [self_job, peers, history, candidate] and
predicts three quantities:

- p_ontime: probability that the job in hand earns a qualifying on-time receipt,
- p_trouble: probability that the node the job lands on crosses its energy reserve,
- share: the episode's split delivery share if this candidate is chosen.

Three members are trained on bootstrap resamples of whole decisions. The policy
ranks eligible candidates (valid, and mean p_trouble at most `trouble_max`) by
the ensemble mean of `share`. It falls back when no candidate is eligible, when
the members disagree on the chosen candidate (std of share above `std_max`), or
when the best candidate leads the runner-up by less than `margin_min`. The
default fallback abstains, so the engine applies the manifest's rule and logs
the fallback. Every fallback is counted by reason.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from oal.env import (
    AbstainPolicy,
    DecisionBatch,
    Shapes,
    as_act_fn,
    candidate_dim,
    context_dim,
)
from oal.ranker.demonstrations import DemoDataset


def feature_dim(shapes: Shapes) -> int:
    """Width of one candidate's feature vector: the node's flattened context and the
    candidate's own features, from the environment's per-row shapes."""
    return context_dim(shapes) + candidate_dim(shapes)


def candidate_features(self_job, peers, history, candidates) -> np.ndarray:
    """[B, menu, feature] float32: the node's context repeated beside each candidate."""
    b = np.asarray(self_job).shape[0]
    menu = np.asarray(candidates).shape[1]
    ctx = np.concatenate(
        [
            np.asarray(self_job, np.float32),
            np.asarray(peers, np.float32).reshape(b, -1),
            np.asarray(history, np.float32).reshape(b, -1),
        ],
        axis=1,
    )
    ctx = np.broadcast_to(ctx[:, None, :], (b, menu, ctx.shape[1]))
    return np.ascontiguousarray(
        np.concatenate([ctx, np.asarray(candidates, np.float32)], axis=2), np.float32
    )


@dataclass
class RankerConfig:
    hidden: int = 64
    members: int = 3
    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    share_weight: float = 4.0
    threads: int = 2
    # Policy thresholds.
    std_max: float = 0.05
    margin_min: float = 0.0
    trouble_max: float = 1.0


class RankerMLP(nn.Module):
    def __init__(self, hidden: int, features: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(features, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
        )
        self.head = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns [..., 3]: ontime logit, trouble logit, share logit."""
        return self.head(self.body(x))


class RankerEnsemble(nn.Module):
    def __init__(self, features: int, hidden: int = 64, members: int = 3):
        super().__init__()
        self.features = int(features)
        self.members = nn.ModuleList(RankerMLP(hidden, self.features) for _ in range(members))

    @torch.no_grad()
    def predict(self, feats: np.ndarray) -> dict[str, np.ndarray]:
        """Member predictions, each [members, B, menu]."""
        x = torch.from_numpy(np.ascontiguousarray(feats, np.float32))
        out = torch.stack([torch.sigmoid(m(x)) for m in self.members]).numpy()
        return {"ontime": out[..., 0], "trouble": out[..., 1], "share": out[..., 2]}


def _member_loss(model: RankerMLP, x, mask, on, tr, sh, share_weight: float):
    out = model(x)
    m = mask.float()
    n = m.sum().clamp(min=1.0)
    bce = nn.functional.binary_cross_entropy_with_logits
    l_on = (bce(out[..., 0], on, reduction="none") * m).sum() / n
    l_tr = (bce(out[..., 1], tr, reduction="none") * m).sum() / n
    l_sh = (((torch.sigmoid(out[..., 2]) - sh) ** 2) * m).sum() / n
    return l_on + l_tr + share_weight * l_sh, (l_on, l_tr, l_sh)


def _tensors(ds: DemoDataset):
    feats = candidate_features(ds.self_job, ds.peers, ds.history, ds.candidates)
    mask = ds.forked
    clean = {
        k: np.nan_to_num(getattr(ds, k)).astype(np.float32) for k in ("ontime", "trouble", "share")
    }
    return feats, mask, clean


def train_ranker(
    dataset: DemoDataset, config: RankerConfig, seed: int, log=None
) -> tuple[RankerEnsemble, list[dict[str, Any]]]:
    """Fit the ensemble; each member sees its own bootstrap resample of decisions."""
    if len(dataset) == 0:
        raise ValueError("empty demonstration dataset")
    torch.set_num_threads(config.threads)
    feats, mask, tg = _tensors(dataset)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        ens = RankerEnsemble(feats.shape[-1], config.hidden, config.members)
    n = len(dataset)
    history: list[dict[str, Any]] = []
    for mi, model in enumerate(ens.members):
        rng = np.random.default_rng([seed, mi, 0x524B])
        boot = rng.integers(0, n, n)
        opt = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        x_all = torch.from_numpy(feats[boot])
        m_all = torch.from_numpy(mask[boot])
        t_all = {k: torch.from_numpy(v[boot]) for k, v in tg.items()}
        for epoch in range(config.epochs):
            perm = rng.permutation(n)
            parts = []
            for s in range(0, n, config.batch_size):
                mb = torch.from_numpy(perm[s : s + config.batch_size])
                loss, (l_on, l_tr, l_sh) = _member_loss(
                    model,
                    x_all[mb],
                    m_all[mb],
                    t_all["ontime"][mb],
                    t_all["trouble"][mb],
                    t_all["share"][mb],
                    config.share_weight,
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                parts.append(tuple(float(v.detach()) for v in (loss, l_on, l_tr, l_sh)))
            p = np.mean(parts, axis=0)
            rec = {
                "member": mi,
                "epoch": epoch,
                "loss": float(p[0]),
                "ontime_bce": float(p[1]),
                "trouble_bce": float(p[2]),
                "share_mse": float(p[3]),
            }
            history.append(rec)
            if log is not None:
                log(rec)
    return ens, history


def predict_dataset(ens: RankerEnsemble, ds: DemoDataset) -> dict[str, np.ndarray]:
    feats = candidate_features(ds.self_job, ds.peers, ds.history, ds.candidates)
    return ens.predict(feats)


def ranking_quality(ens: RankerEnsemble, ds: DemoDataset) -> dict[str, float]:
    """Top-1 agreement with the best forked candidate and mean regret in share,
    both measured against the dataset's own forked targets."""
    pred = predict_dataset(ens, ds)["share"].mean(0)
    target = np.where(ds.forked, ds.share, -np.inf)
    pred = np.where(ds.forked, pred, -np.inf)
    best_t = target.max(1)
    chosen = pred.argmax(1)
    got = target[np.arange(len(ds)), chosen]
    return {
        "n": len(ds),
        "top1_agreement": float(np.mean(got >= best_t)),
        "mean_regret": float(np.mean(best_t - got)),
    }


class RankerPolicy:
    """Ranks eligible candidates by expected share with an uncertainty fallback."""

    name = "ranker"

    def __init__(
        self,
        ensemble: RankerEnsemble,
        std_max: float = 0.05,
        margin_min: float = 0.0,
        trouble_max: float = 1.0,
        fallback: Any = None,
    ):
        self.ensemble = ensemble.eval()
        self.std_max = std_max
        self.margin_min = margin_min
        self.trouble_max = trouble_max
        fallback = fallback or AbstainPolicy()
        self.deterministic = bool(getattr(fallback, "deterministic", False))
        self.fallback = as_act_fn(fallback)
        self.counts = {
            "decisions": 0,
            "fallbacks": 0,
            "no_eligible": 0,
            "disagreement": 0,
            "small_margin": 0,
        }

    def act_with_info(self, batch: DecisionBatch):
        b = len(batch)
        if b == 0:
            return np.zeros(0, np.int16), {"policy_fallback": np.zeros(0, bool)}
        pred = self.ensemble.predict(
            candidate_features(batch.self_job, batch.peers, batch.history, batch.candidates)
        )
        mean = pred["share"].mean(0)
        std = pred["share"].std(0)
        trouble = pred["trouble"].mean(0)
        eligible = batch.valid & (trouble <= self.trouble_max)
        score = np.where(eligible, mean, -np.inf)
        order = np.argsort(-score, axis=1, kind="stable")
        best, second = order[:, 0], order[:, 1]
        rows = np.arange(b)
        n_elig = eligible.sum(1)
        reason = np.full(b, "", dtype=object)
        reason[n_elig == 0] = "no_eligible"
        dis = (n_elig > 0) & (std[rows, best] > self.std_max)
        reason[dis & (reason == "")] = "disagreement"
        two = n_elig > 1
        margin = np.full(b, np.inf)
        margin[two] = score[rows[two], best[two]] - score[rows[two], second[two]]
        small = two & (margin < self.margin_min)
        reason[small & (reason == "")] = "small_margin"
        fb = reason != ""
        choices = best.astype(np.int16)
        if fb.any():
            fb_choices, _ = self.fallback(batch)
            choices[fb] = np.asarray(fb_choices, np.int16)[fb]
        self.counts["decisions"] += b
        self.counts["fallbacks"] += int(fb.sum())
        for r in ("no_eligible", "disagreement", "small_margin"):
            self.counts[r] += int((reason == r).sum())
        info = {
            "policy_fallback": fb,
            "expected_share": mean[rows, best].astype(np.float32),
            "share_std": std[rows, best].astype(np.float32),
            # Per row: "" when the ranker chose, else the fallback cause.
            "fallback_reason": reason,
        }
        return choices, info

    def act(self, batch: DecisionBatch) -> np.ndarray:
        return self.act_with_info(batch)[0]


def save_ranker(path: str | Path, ens: RankerEnsemble, config: RankerConfig, meta=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": ens.state_dict(),
            "features": ens.features,
            "config": asdict(config),
            "meta": meta or {},
        },
        path,
    )


def load_ranker(path: str | Path, **policy_overrides) -> RankerPolicy:
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = RankerConfig(**state["config"])
    if "features" not in state:
        raise ValueError(f"{path} records no feature width; it predates env.shapes")
    ens = RankerEnsemble(state["features"], cfg.hidden, cfg.members)
    ens.load_state_dict(state["model"])
    kw = {"std_max": cfg.std_max, "margin_min": cfg.margin_min, "trouble_max": cfg.trouble_max}
    kw.update(policy_overrides)
    return RankerPolicy(ens, **kw)
