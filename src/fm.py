"""Factorization Machine, written from scratch with NumPy only.

Input format: X is an integer array (rows x F). Row b lists the F active one-hot
columns (one per field), so every active feature has value 1. With that, the FM
score of a row is

    logit = w0 + sum_f w[x_f] + sum_{f<g} <V[x_f], V[x_g]>

and the pair sum is computed in O(F*k) with the identity

    sum_{f<g} <v_f, v_g> = 0.5 * sum_d [ (sum_f v_fd)^2 - sum_f v_fd^2 ]

Loss for one row (binary cross-entropy + L2 on the parameters the row uses):

    L_b = -[y log p + (1-y) log(1-p)] + 0.5*l2_w*sum_f w[x_f]^2 + 0.5*l2_v*sum_f |V[x_f]|^2
    p   = sigmoid(logit)

Hand-derived gradients (mean over the batch of B rows, g_b = (p_b - y_b)/B):

    dL/dw0     = sum_b g_b
    dL/dw[i]   = sum over occurrences (b,f) with x_bf=i of  g_b + l2_w*w[i]/B
    dL/dV[i,:] = sum over occurrences of  g_b*(s_b - V[i]) + l2_v*V[i]/B
                 where s_b = sum_f V[x_bf]  (the sum of the row's embeddings)

The last line comes from d/dv_f of 0.5*(|s|^2 - sum_g |v_g|^2) = s - v_f.
tests/test_gradients.py checks every one of these against a numerical gradient.
k = 0 turns the model into plain logistic regression (no pair terms).
"""
import numpy as np


def sigmoid(z):
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce(p, y, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class FactorizationMachine:
    def __init__(self, n_features, k=8, l2_w=1e-4, l2_v=1e-4, init_std=0.01, seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.n, self.k, self.l2_w, self.l2_v = n_features, k, l2_w, l2_v
        self.w0 = np.zeros(1, dtype=dtype)
        self.w = np.zeros(n_features, dtype=dtype)
        self.V = (rng.standard_normal((n_features, k)) * init_std).astype(dtype)

    # ---- forward ----------------------------------------------------------------
    def logit(self, X):
        z = self.w0[0] + self.w[X].sum(axis=1)
        if self.k:
            E = self.V[X]                                   # (B, F, k)
            s = E.sum(axis=1)                               # (B, k)
            z = z + 0.5 * ((s * s).sum(axis=1) - (E * E).sum(axis=(1, 2)))
        return z

    def predict_proba(self, X, batch=200_000):
        return np.concatenate([sigmoid(self.logit(X[i:i + batch]).astype(np.float64))
                               for i in range(0, len(X), batch)]) if len(X) else np.empty(0)

    def loss(self, X, y):
        """Full objective on a batch (BCE + L2), used by the gradient check."""
        p = sigmoid(self.logit(X).astype(np.float64))
        reg = 0.5 * self.l2_w * (self.w[X] ** 2).sum() + 0.5 * self.l2_v * (self.V[X] ** 2).sum()
        return bce(p, y) + reg / len(X)

    # ---- backward ---------------------------------------------------------------
    def gradients(self, X, y):
        B = len(X)
        z = self.logit(X)
        p = sigmoid(z.astype(np.float64))
        g = ((p - y) / B).astype(self.w.dtype)              # dL/dlogit per row
        dw0 = np.array([g.sum()], dtype=self.w.dtype)
        # "Sum over occurrences" = scatter-add each row's contribution into the
        # row of the feature it belongs to. np.bincount does that quickly.
        idx = X.ravel()
        contrib_w = (g[:, None] + self.l2_w * self.w[X] / B).ravel()
        dw = np.bincount(idx, weights=contrib_w, minlength=self.n).astype(self.w.dtype)
        dV = np.zeros_like(self.V)
        if self.k:
            E = self.V[X]
            s = E.sum(axis=1, keepdims=True)                # (B, 1, k)
            C = (g[:, None, None] * (s - E) + self.l2_v * E / B).reshape(-1, self.k)
            for d in range(self.k):
                dV[:, d] = np.bincount(idx, weights=C[:, d], minlength=self.n)
        return bce(p, y), dw0, dw, dV

    # ---- explanation ------------------------------------------------------------
    def score_terms(self, x):
        """Split the logit of one row into its parts: bias, one weight per
        feature, and one dot product per pair of features. They add up to logit."""
        x = list(x)
        terms = [("bias", (), float(self.w0[0]))]
        terms += [("weight", (i,), float(self.w[i])) for i in x]
        for a in range(len(x)):
            for b in range(a + 1, len(x)):
                terms.append(("pair", (x[a], x[b]), float(self.V[x[a]] @ self.V[x[b]])))
        return terms

    # ---- saving -----------------------------------------------------------------
    def save(self, path, **meta):
        np.savez(path, w0=self.w0, w=self.w, V=self.V, k=self.k, l2_w=self.l2_w, l2_v=self.l2_v)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(len(d["w"]), int(d["k"]), float(d["l2_w"]), float(d["l2_v"]))
        m.w0, m.w, m.V = d["w0"], d["w"], d["V"]
        return m


class SGD:
    """Plain mini-batch gradient descent: theta -= lr * grad."""
    def __init__(self, lr):
        self.lr = lr

    def step(self, model, dw0, dw, dV):
        model.w0 -= self.lr * dw0
        model.w -= self.lr * dw
        model.V -= self.lr * dV


class Adagrad:
    """Mini-batch gradient descent where each parameter gets its own step size
    lr / sqrt(sum of its past squared gradients). Rare features (a rarely shown
    brand) keep larger steps, common ones get smaller steps."""
    def __init__(self, lr, eps=1e-8):
        self.lr, self.eps, self.h = lr, eps, None

    def step(self, model, dw0, dw, dV):
        if self.h is None:
            self.h = [np.zeros_like(model.w0), np.zeros_like(model.w), np.zeros_like(model.V)]
        for param, grad, h in zip((model.w0, model.w, model.V), (dw0, dw, dV), self.h):
            h += grad * grad
            param -= self.lr * grad / (np.sqrt(h) + self.eps)
