"""Shared arithmetic of the headroom map (exploratory, outside OAL-CPU-01).

A "table" here is ``values[parent, context, option]``: the endpoint of every option (a rule, a
response policy) in every context (a condition cell) of every parent. Three bounds over a
baseline option:

- :func:`oracle_gain`: the best option per (parent, context). An upper bound, and a maximum
  over noisy options, so it is biased upward.
- :func:`crossfit_gain`: choose the best option per context on one half of the parents and
  score it on the other half, both ways. No parent scores a choice it helped to make.
- :func:`tree_gain`: a depth-limited regression tree on visible features, fitted on one half
  and scored on the other, both ways.

Every gain is a per-parent vector, so :func:`interval` can resample whole parents.
"""

from __future__ import annotations

import numpy as np

from oal.stats import paired_difference

SPLIT_SEED = 20261214


def halves(n: int, seed: int = SPLIT_SEED) -> np.ndarray:
    """A keyed assignment of ``n`` parents to two halves (0 or 1), sizes differing by at most
    one."""
    order = np.random.default_rng(seed).permutation(n)
    half = np.zeros(n, dtype=np.int64)
    half[order[n // 2 :]] = 1
    return half


def oracle_gain(values: np.ndarray, baseline: int) -> np.ndarray:
    """Per parent: mean over contexts of (best option - baseline). ``values`` is
    [parent, context, option]; NaN options are ignored."""
    v = np.asarray(values, dtype=float)
    return (np.nanmax(v, axis=2) - v[:, :, baseline]).mean(axis=1)


def best_per_context(values: np.ndarray, baseline: int) -> np.ndarray:
    """The option with the highest mean in each context; an exact tie keeps the baseline, then
    the lowest index."""
    m = np.nanmean(np.asarray(values, dtype=float), axis=0)
    best = np.argmax(m, axis=1)
    keep = m[:, baseline] >= m.max(axis=1) - 1e-12
    best[keep] = baseline
    return best


def crossfit_gain(
    values: np.ndarray, baseline: int, half: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Per parent: mean over contexts of (option chosen on the other half - baseline).
    Returns the gains and the [2, context] choices (row h: chosen on half h, applied to the
    other)."""
    v = np.asarray(values, dtype=float)
    half = halves(v.shape[0]) if half is None else np.asarray(half)
    gain = np.zeros(v.shape[0])
    picks = np.zeros((2, v.shape[1]), dtype=np.int64)
    ctx = np.arange(v.shape[1])
    for h in (0, 1):
        pick = best_per_context(v[half == h], baseline)
        picks[h] = pick
        other = half != h
        gain[other] = (v[other][:, ctx, pick] - v[other][:, :, baseline]).mean(axis=1)
    return gain, picks


def insample_gain(values: np.ndarray, baseline: int) -> np.ndarray:
    """Per parent gain of the per-context choice made and scored on the same parents (shown
    only to expose the winner's curse next to :func:`crossfit_gain`)."""
    v = np.asarray(values, dtype=float)
    pick = best_per_context(v, baseline)
    ctx = np.arange(v.shape[1])
    return (v[:, ctx, pick] - v[:, :, baseline]).mean(axis=1)


def interval(gain: np.ndarray, scale: float = 100.0, seed: int = SPLIT_SEED) -> dict:
    """Mean per-parent gain with the paired-bootstrap 95% interval over parents."""
    g = np.asarray(gain, dtype=float)
    d = paired_difference(g, np.zeros_like(g), scale=scale, seed=seed)
    return {"estimate": d.estimate, "lower": d.lower, "upper": d.upper, "n": d.n}


def fmt(iv: dict) -> str:
    return f"{iv['estimate']:+.2f} [{iv['lower']:+.2f}, {iv['upper']:+.2f}] (n={iv['n']})"


# ----------------------------------------------------------------------------
# A small regression tree (scikit-learn is not installed in the project venv)
# ----------------------------------------------------------------------------


def fit_tree(
    x: np.ndarray, y: np.ndarray, depth: int = 3, min_leaf: int = 20, bins: int = 8
) -> dict:
    """Least-squares regression tree by exhaustive threshold search at feature quantiles."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    node = {"value": float(y.mean()) if len(y) else 0.0, "n": len(y)}
    if depth == 0 or len(y) < 2 * min_leaf:
        return node
    base = float(((y - y.mean()) ** 2).sum())
    best = (1e-12, None, None)
    qs = np.linspace(0, 1, bins + 2)[1:-1]
    for j in range(x.shape[1]):
        col = x[:, j]
        for t in np.unique(np.quantile(col, qs)):
            left = col <= t
            nl = int(left.sum())
            if nl < min_leaf or len(y) - nl < min_leaf:
                continue
            yl, yr = y[left], y[~left]
            sse = float(((yl - yl.mean()) ** 2).sum() + ((yr - yr.mean()) ** 2).sum())
            if base - sse > best[0]:
                best = (base - sse, j, float(t))
    if best[1] is None:
        return node
    _, j, t = best
    left = x[:, j] <= t
    node |= {
        "feature": j,
        "threshold": t,
        "left": fit_tree(x[left], y[left], depth - 1, min_leaf, bins),
        "right": fit_tree(x[~left], y[~left], depth - 1, min_leaf, bins),
    }
    return node


def predict_tree(tree: dict, x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=float))
    out = np.empty(len(x))
    for i, row in enumerate(x):
        n = tree
        while "feature" in n:
            n = n["left"] if row[n["feature"]] <= n["threshold"] else n["right"]
        out[i] = n["value"]
    return out


def describe_tree(tree: dict, names: list[str], indent: str = "") -> str:
    if "feature" not in tree:
        return f"{indent}gain {tree['value']:+.4f} (n={tree['n']})\n"
    name = names[tree["feature"]]
    return (
        f"{indent}{name} <= {tree['threshold']:.4g}:\n"
        + describe_tree(tree["left"], names, indent + "  ")
        + f"{indent}{name} > {tree['threshold']:.4g}:\n"
        + describe_tree(tree["right"], names, indent + "  ")
    )


def tree_gain(
    features: np.ndarray,
    values: np.ndarray,
    baseline: int,
    half: np.ndarray | None = None,
    depth: int = 2,
    min_leaf: int = 10,
) -> tuple[np.ndarray, list]:
    """Visible-cue bound for a table: per option one tree predicts (option - baseline) from the
    context's visible features ``features[parent, context, f]``; the selector takes the option
    with the highest predicted gain when it is positive, else the baseline. Fitted on one half
    of the parents, scored on the other, both ways. Returns per-parent gains and the trees."""
    v = np.asarray(values, dtype=float)
    f = np.asarray(features, dtype=float)
    half = halves(v.shape[0]) if half is None else np.asarray(half)
    p, c, k = v.shape
    gain = np.zeros(p)
    fitted = []
    for h in (0, 1):
        tr, te = half == h, half != h
        xtr = f[tr].reshape(-1, f.shape[2])
        xte = f[te].reshape(-1, f.shape[2])
        pred = np.zeros((len(xte), k))
        trees = {}
        for o in range(k):
            if o == baseline:
                continue
            y = (v[tr][:, :, o] - v[tr][:, :, baseline]).reshape(-1)
            trees[o] = fit_tree(xtr, y, depth, min_leaf)
            pred[:, o] = predict_tree(trees[o], xte)
        pick = np.where(pred.max(axis=1) > 0, pred.argmax(axis=1), baseline)
        vte = v[te].reshape(-1, k)
        g = vte[np.arange(len(vte)), pick] - vte[:, baseline]
        gain[te] = g.reshape(int(te.sum()), c).mean(axis=1)
        fitted.append(trees)
    return gain, fitted
