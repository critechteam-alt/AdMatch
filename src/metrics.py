"""Evaluation metrics, written by hand (no scikit-learn)."""
import numpy as np


def auc(y, score):
    """Probability that a random click is scored above a random non-click
    (ties count half). Computed from ranks: the Mann-Whitney U statistic."""
    y = np.asarray(y).astype(bool)
    score = np.asarray(score, dtype=np.float64)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    # average rank for tied scores
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    ends = np.r_[starts[1:], len(s)]
    avg = (starts + ends + 1) / 2.0            # 1-based average rank of each tie group
    ranks_sorted = np.repeat(avg, ends - starts)
    ranks[order] = ranks_sorted
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def log_loss(y, p, eps=1e-12):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def roc_curve(y, score):
    """False positive rate and true positive rate at every threshold."""
    y = np.asarray(y).astype(bool)
    order = np.argsort(-np.asarray(score), kind="mergesort")
    ys = y[order]
    tps = np.cumsum(ys)
    fps = np.cumsum(~ys)
    return np.r_[0, fps / max(fps[-1], 1)], np.r_[0, tps / max(tps[-1], 1)]


def precision_at_k(users, y, score, k, seed=0):
    """For each test user with at least k impressions and at least one click:
    sort that user's impressions by score, take the top k, and count the share
    that were clicked. Returns (mean precision, number of users, mean precision
    a random order would give the same users)."""
    users = np.asarray(users)
    # Ties are broken at random (fixed seed), so a model that gives many ads the
    # same score is not helped or hurt by the order the rows happen to be in.
    tie = np.random.default_rng(seed).random(len(users))
    order = np.lexsort((tie, -np.asarray(score), users))  # by user, then score high->low
    u, yy = users[order], np.asarray(y)[order]
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    ends = np.r_[starts[1:], len(u)]
    precs, rand = [], []
    for a, b in zip(starts, ends):
        if b - a >= k and yy[a:b].any():
            precs.append(yy[a:a + k].mean())
            rand.append(yy[a:b].mean())
    if not precs:
        return float("nan"), 0, float("nan")
    return float(np.mean(precs)), len(precs), float(np.mean(rand))


def bootstrap_auc_diff(y, s1, s2, groups, n=200, seed=0):
    """95% interval for AUC(s1) - AUC(s2), resampling whole users (a user's rows
    are not independent of each other)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    rows_of = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    diffs = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_of[starts[u]:starts[u] + counts[u]] for u in pick])
        diffs.append(auc(y[idx], s1[idx]) - auc(y[idx], s2[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(auc(y, s1) - auc(y, s2)), float(lo), float(hi)
