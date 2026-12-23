"""Step 2: train the Factorization Machine.

Time split (no future data is used to predict the past):
    tuning : train on days 1-6, check settings on day 7 (validation)
    final  : retrain on days 1-7 with the chosen settings, test once on day 8

    python src/train.py --tune        # search settings, then train the final model
    python src/train.py --k 8 --lr 0.05 --l2 1e-4 --epochs 5   # one final run

Outputs: models/fm.npz, models/lr.npz (logistic regression = FM with k=0),
models/train_config.json, reports/tuning.json, reports/history_*.json,
reports/figures/loss_*.png
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import FIGURES, MODELS, PROCESSED, REPORTS
from fm import SGD, Adagrad, FactorizationMachine
from metrics import auc, log_loss


def load():
    d = np.load(PROCESSED / "encoded.npz")
    vocab = json.loads((PROCESSED / "vocab.json").read_text())
    return d["X"], d["y"].astype(np.float32), d["day"], d["user"], vocab


def split(day, final):
    last = day.max()
    if final:
        return day <= last - 1, day == last
    return day <= last - 2, day == last - 1


def fit(Xtr, ytr, Xev, yev, n_features, k, lr, l2, epochs, batch=1024, opt="adagrad",
        seed=0, patience=None, verbose=True):
    model = FactorizationMachine(n_features, k=k, l2_w=l2, l2_v=l2, seed=seed)
    optim = Adagrad(lr) if opt == "adagrad" else SGD(lr)
    rng = np.random.default_rng(seed)
    probe = rng.choice(len(Xtr), size=min(len(Xtr), 300_000), replace=False)  # for train loss
    hist = {"epoch": [], "train_loss": [], "eval_loss": [], "eval_auc": [], "seconds": []}
    best_auc, best_epoch, best_state = -1, 0, None
    for ep in range(1, epochs + 1):
        t0 = time.time()
        order = rng.permutation(len(Xtr))
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            _, dw0, dw, dV = model.gradients(Xtr[b], ytr[b])
            optim.step(model, dw0, dw, dV)
        p_ev = model.predict_proba(Xev)
        hist["epoch"].append(ep)
        hist["train_loss"].append(log_loss(ytr[probe], model.predict_proba(Xtr[probe])))
        hist["eval_loss"].append(log_loss(yev, p_ev))
        hist["eval_auc"].append(auc(yev, p_ev))
        hist["seconds"].append(round(time.time() - t0, 1))
        if verbose:
            print(f"  epoch {ep:2d}  train loss {hist['train_loss'][-1]:.4f}  "
                  f"eval loss {hist['eval_loss'][-1]:.4f}  eval AUC {hist['eval_auc'][-1]:.4f}  "
                  f"({hist['seconds'][-1]}s)")
        if hist["eval_auc"][-1] > best_auc:
            best_auc, best_epoch = hist["eval_auc"][-1], ep
            best_state = (model.w0.copy(), model.w.copy(), model.V.copy())
        elif patience and ep - best_epoch >= patience:
            break
    return model, hist, best_epoch, best_state


def plot_history(hist, title, path, eval_name):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(hist["epoch"], hist["train_loss"], "o-", label="train")
    ax[0].plot(hist["epoch"], hist["eval_loss"], "o-", label=eval_name)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("log loss"); ax[0].legend(); ax[0].set_title("Loss")
    ax[1].plot(hist["epoch"], hist["eval_auc"], "o-", color="C2")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("AUC"); ax[1].set_title(f"{eval_name} AUC")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def tune(X, y, day, n_features, epochs, batch):
    tr, va = split(day, final=False)
    runs = []

    def run(k, lr, l2, opt="adagrad"):
        print(f"[tune] k={k} lr={lr} l2={l2} opt={opt}")
        _, h, best_ep, _ = fit(X[tr], y[tr], X[va], y[va], n_features, k, lr, l2, epochs,
                               batch=batch, opt=opt, patience=2, verbose=False)
        r = {"k": k, "lr": lr, "l2": l2, "opt": opt, "best_epoch": best_ep,
             "val_auc": h["eval_auc"][best_ep - 1], "val_loss": h["eval_loss"][best_ep - 1],
             "epochs_run": len(h["epoch"]), "history": h}
        print(f"        -> val AUC {r['val_auc']:.4f}  val loss {r['val_loss']:.4f}  best epoch {best_ep}")
        runs.append(r)
        return r

    # Stage 1: learning rate and regularisation at k=8
    for lr in (0.02, 0.05, 0.1):
        for l2 in (1e-5, 1e-4, 1e-3):
            run(8, lr, l2)
    best = max(runs, key=lambda r: r["val_auc"])
    # Stage 2: embedding size (k=0 is logistic regression)
    for k in (0, 4, 16, 32):
        run(k, best["lr"], best["l2"])
    # Stage 3: plain gradient descent for comparison
    for lr in (0.5, 2.0):
        run(best["k"] if best["k"] else 8, lr, best["l2"], opt="sgd")
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--opt", default="adagrad", choices=["adagrad", "sgd"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-epochs", type=int, default=12, help="cap per tuning run")
    ap.add_argument("--batch", type=int, default=1024)
    args = ap.parse_args()
    X, y, day, _, vocab = load()
    n = len(vocab["vocab"])
    MODELS.mkdir(exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)

    cfg = {"k": args.k, "lr": args.lr, "l2": args.l2, "opt": args.opt, "epochs": args.epochs}
    lr_cfg = {**cfg, "k": 0}
    if args.tune:
        runs = tune(X, y, day, n, args.max_epochs, args.batch)
        slim = [{k: v for k, v in r.items() if k != "history"} for r in runs]
        (REPORTS / "tuning.json").write_text(json.dumps(slim, indent=1))
        fm_runs = [r for r in runs if r["k"] > 0]
        best = max(fm_runs, key=lambda r: r["val_auc"])
        best_lr = max([r for r in runs if r["k"] == 0], key=lambda r: r["val_auc"])
        cfg = {"k": best["k"], "lr": best["lr"], "l2": best["l2"], "opt": best["opt"], "epochs": best["best_epoch"]}
        lr_cfg = {"k": 0, "lr": best_lr["lr"], "l2": best_lr["l2"], "opt": best_lr["opt"], "epochs": best_lr["best_epoch"]}
        plot_history(best["history"], f"Tuning run chosen: k={best['k']}, lr={best['lr']}, L2={best['l2']}",
                     FIGURES / "loss_validation.png", "validation (day 7)")
        print("chosen FM settings:", cfg)

    tr, te = split(day, final=True)
    out = {"split": {"train_rows": int(tr.sum()), "test_rows": int(te.sum()),
                     "train_days": f"1-{int(day.max()) - 1}", "test_day": int(day.max())}}
    for name, c in (("fm", cfg), ("lr", lr_cfg)):
        print(f"[final {name}] {c}  (epochs fixed in advance; the test day is not used to choose anything)")
        model, h, _, _ = fit(X[tr], y[tr], X[te], y[te], n, c["k"], c["lr"], c["l2"], c["epochs"],
                             batch=args.batch, opt=c["opt"])
        model.save(MODELS / f"{name}.npz")
        (REPORTS / f"history_{name}.json").write_text(json.dumps(h, indent=1))
        if name == "fm":
            plot_history(h, f"Final FM (k={c['k']}): trained on days 1-7, test = day 8",
                         FIGURES / "loss_final.png", "test (day 8)")
        out[name] = c
    (MODELS / "train_config.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
