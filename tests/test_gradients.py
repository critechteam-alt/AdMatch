"""Numerical gradient check: compare our hand-derived gradients with
(L(theta+h) - L(theta-h)) / 2h for every single parameter.

    python tests/test_gradients.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fm import FactorizationMachine  # noqa: E402
from metrics import auc, log_loss, precision_at_k  # noqa: E402


def gradient_check(k=3, n=20, F=4, B=16, h=1e-6, seed=0):
    rng = np.random.default_rng(seed)
    m = FactorizationMachine(n, k=k, l2_w=0.01, l2_v=0.02, init_std=0.3, seed=seed, dtype=np.float64)
    m.w0[:] = 0.1
    m.w[:] = rng.normal(0, 0.3, n)
    # one feature per field, fields use separate index ranges like the real data
    X = np.stack([rng.integers(f * n // F, (f + 1) * n // F, B) for f in range(F)], axis=1)
    y = rng.integers(0, 2, B).astype(np.float64)
    _, dw0, dw, dV = m.gradients(X, y)
    worst = 0.0
    for name, param, grad in (("w0", m.w0, dw0), ("w", m.w, dw), ("V", m.V, dV)):
        if param.size == 0:
            continue
        num = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = param[i]
            param[i] = old + h; lp = m.loss(X, y)
            param[i] = old - h; lm = m.loss(X, y)
            param[i] = old
            num[i] = (lp - lm) / (2 * h)
        rel = np.abs(num - grad).max() / max(1e-12, np.abs(num).max() + np.abs(grad).max())
        print(f"  {name:2s}: max |analytic - numerical| = {np.abs(num - grad).max():.2e}  relative = {rel:.2e}")
        worst = max(worst, rel)
    return worst


def test_gradients():
    for k in (0, 3, 8):
        print(f"k = {k}")
        assert gradient_check(k=k) < 1e-6


def test_pair_identity():
    """The O(F*k) shortcut equals the plain double loop over pairs."""
    rng = np.random.default_rng(1)
    m = FactorizationMachine(30, k=5, init_std=0.5, seed=1, dtype=np.float64)
    m.w[:] = rng.normal(size=30)
    X = rng.integers(0, 30, (7, 6))
    for row, z in zip(X, m.logit(X)):
        assert abs(sum(t[2] for t in m.score_terms(row)) - z) < 1e-9


def test_metrics():
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.4, 0.35, 0.8])
    assert abs(auc(y, s) - 0.75) < 1e-12                 # textbook example
    assert abs(auc(y, np.ones(4)) - 0.5) < 1e-12         # all ties -> 0.5
    assert abs(log_loss(np.array([1, 0]), np.array([0.5, 0.5])) - np.log(2)) < 1e-12
    users = np.array([1, 1, 1, 2, 2, 2]); yy = np.array([1, 0, 0, 0, 0, 1])
    sc = np.array([.9, .1, .2, .8, .7, .1])
    p, n, _ = precision_at_k(users, yy, sc, 1)
    assert n == 2 and abs(p - 0.5) < 1e-12               # user 1 hit, user 2 miss


if __name__ == "__main__":
    test_gradients(); test_pair_identity(); test_metrics()
    print("all checks passed")
