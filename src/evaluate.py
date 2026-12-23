"""Step 4: evaluate on the unseen test day (day 8).

Compares the Factorization Machine with three simpler ways of ranking ads:
    global rate     every ad gets the same click chance (the average)
    popularity      each ad's own click rate on the training days (same list for everyone)
    logistic reg.   our FM with k=0: one weight per value, no pair terms

    python src/evaluate.py
Outputs: reports/metrics.json, reports/examples.md, reports/figures/*.png
"""
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import FIELD_TITLES, FIGURES, LABELS, MODELS, REPORTS, USER_FIELDS
from fm import FactorizationMachine
from metrics import auc, bootstrap_auc_diff, log_loss, precision_at_k, roc_curve
from recommend import Recommender
from train import load, split


def popularity_scores(X, y, tr, te, ad_col=6, smooth=20):
    """Smoothed click rate of each ad on the training days."""
    prior = y[tr].mean()
    clicks = np.bincount(X[tr, ad_col], weights=y[tr], minlength=X.max() + 1)
    shows = np.bincount(X[tr, ad_col], minlength=X.max() + 1)
    rate = (clicks + smooth * prior) / (shows + smooth)
    return rate[X[te, ad_col]]


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def personalization(rec, n_profiles=600, seed=0):
    """Do different values give different top-5 lists? And which value moves the list most?"""
    opts = {f: rec.options(f) for f in USER_FIELDS}
    all_profiles = [dict(zip(USER_FIELDS, combo)) for combo in itertools.product(*opts.values())]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(all_profiles), size=min(n_profiles, len(all_profiles)), replace=False)
    sample = [all_profiles[i] for i in pick]
    pop_top = list(rec.catalog.iloc[np.argsort(-rec.ad_appeal)[:5]]["ad"])
    tops = {}
    for p in sample:
        tops[tuple(p.values())] = list(rec.rank(p).head(5)["ad"])
    lists = list(tops.values())
    pairs = rng.choice(len(lists), size=(min(3000, len(lists) ** 2), 2))
    effect = {}
    for f in USER_FIELDS:
        changed = []
        for p in sample[:150]:
            base = tops[tuple(p.values())]
            for v in opts[f]:
                if v == p[f]:
                    continue
                q = {**p, f: v}
                changed.append(5 - len(set(base) & set(rec.rank(q).head(5)["ad"])))
        effect[f] = float(np.mean(changed))
    return {
        "profiles_possible": len(all_profiles),
        "profiles_checked": len(sample),
        "distinct_top5_lists": len({tuple(sorted(t)) for t in lists}),
        "distinct_top1_ads": len({t[0] for t in lists}),
        "mean_overlap_between_two_profiles": float(np.mean([jaccard(lists[i], lists[j]) for i, j in pairs if i != j])),
        "mean_overlap_with_ad_appeal_list": float(np.mean([jaccard(t, pop_top) for t in lists])),
        "ads_changed_in_top5_when_one_value_changes": effect,
    }


def main():
    X, y, day, users, vocab = load()
    tr, te = split(day, final=True)
    yte = y[te]
    fm = FactorizationMachine.load(MODELS / "fm.npz")
    lr = FactorizationMachine.load(MODELS / "lr.npz")
    scores = {
        "Global click rate": np.full(te.sum(), y[tr].mean()),
        "Popularity (per-ad rate)": popularity_scores(X, y, tr, te),
        "Logistic regression (FM k=0)": lr.predict_proba(X[te]),
        f"Factorization Machine (k={fm.k})": fm.predict_proba(X[te]),
    }
    results = {}
    for name, s in scores.items():
        r = {"auc": auc(yte, s), "log_loss": log_loss(yte, s)}
        for k in (1, 3, 5):
            p, n_users, rand = precision_at_k(users[te], yte, s, k)
            r[f"precision@{k}"], r[f"users@{k}"], r[f"random_order@{k}"] = p, n_users, rand
        results[name] = r
        print(f"{name:32s} AUC {r['auc']:.4f}  log loss {r['log_loss']:.4f}  "
              f"P@5 {r['precision@5']:.4f} (random {r['random_order@5']:.4f}, {r['users@5']} users)")

    # Are the differences bigger than chance? Bootstrap over test users.
    fm_name = f"Factorization Machine (k={fm.k})"
    results["auc_difference_95ci"] = {}
    for other in ("Popularity (per-ad rate)", "Logistic regression (FM k=0)"):
        d, lo, hi = bootstrap_auc_diff(yte, scores[fm_name], scores[other], users[te])
        results["auc_difference_95ci"][f"FM minus {other}"] = {"diff": d, "low": lo, "high": hi}
        print(f"AUC FM - {other}: {d:+.4f}  95% interval [{lo:+.4f}, {hi:+.4f}]")
    results["test_click_rate"] = float(yte.mean())
    results["mean_predicted_fm"] = float(scores[fm_name].mean())

    # ROC curves
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, s in scores.items():
        fpr, tpr = roc_curve(yte, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC {results[name]['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("ROC on the test day"); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(FIGURES / "roc.png", dpi=130); plt.close(fig)

    # Calibration: are the predicted probabilities right on average?
    p = scores[f"Factorization Machine (k={fm.k})"]
    edges = np.quantile(p, np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
    pred = [float(p[bins == b].mean()) for b in range(10)]
    real = [float(yte[bins == b].mean()) for b in range(10)]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(pred, real, "o-", label="FM"); lim = max(max(pred), max(real)) * 1.1
    ax.plot([0, lim], [0, lim], "k:", lw=1, label="perfect")
    ax.set_xlabel("predicted click chance"); ax.set_ylabel("actual click rate")
    ax.set_title("Calibration (10 groups of test rows)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "calibration.png", dpi=130); plt.close(fig)
    results["calibration"] = {"predicted": pred, "actual": real}

    # Metrics bar chart
    names = list(scores)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].barh(names, [results[n]["auc"] for n in names], color="C0"); ax[0].set_xlim(0.45, max(results[n]["auc"] for n in names) + 0.03)
    ax[0].set_title("AUC (higher is better)")
    ax[1].barh(names, [results[n]["precision@5"] for n in names], color="C1")
    ax[1].axvline(results[names[0]]["random_order@5"], color="k", ls=":", label="random order")
    ax[1].set_title("Precision@5 (higher is better)"); ax[1].legend(fontsize=7)
    ax[1].set_yticklabels([])
    fig.tight_layout(); fig.savefig(FIGURES / "model_comparison.png", dpi=130); plt.close(fig)

    # Personalisation and example recommendations
    rec = Recommender()
    results["personalization"] = pers = personalization(rec)
    print(json.dumps(pers, indent=2))
    eff = pers["ads_changed_in_top5_when_one_value_changes"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar([FIELD_TITLES[f] for f in eff], list(eff.values()), color="C4")
    ax.set_ylabel("ads changed in top 5 (of 5)"); ax.set_title("Effect of changing one value")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout(); fig.savefig(FIGURES / "value_effect.png", dpi=130); plt.close(fig)

    o = {f: rec.options(f) for f in USER_FIELDS}
    def pick(f, *prefs):
        for v in prefs:
            if v in o[f]:
                return v
        return o[f][0]
    examples = {
        "A: female, high consumption, deep shopper, not a student": {
            "gender": pick("gender", "2"), "age": pick("age", "3"), "consumption": pick("consumption", "3"),
            "shopping": pick("shopping", "3"), "student": pick("student", "0"), "city": pick("city", "2")},
        "B: same as A but low consumption": {
            "gender": pick("gender", "2"), "age": pick("age", "3"), "consumption": pick("consumption", "1"),
            "shopping": pick("shopping", "3"), "student": pick("student", "0"), "city": pick("city", "2")},
        "C: male student, young, shallow shopper": {
            "gender": pick("gender", "1"), "age": pick("age", "1"), "consumption": pick("consumption", "1"),
            "shopping": pick("shopping", "1"), "student": pick("student", "1"), "city": pick("city", "3")},
    }
    lines = ["# Example recommendations (top 5 for three profiles)\n"]
    for title, prof in examples.items():
        lines.append(f"## {title}\n")
        lines.append("Values: " + ", ".join(f"{FIELD_TITLES[f]} = {LABELS[f].get(v, v)}" for f, v in prof.items()) + "\n")
        lines.append("| # | Ad | Category | Brand | Price | Click chance | Reason |\n|---|---|---|---|---|---|---|")
        for r in rec.top(prof).itertuples():
            lines.append(f"| {r.rank} | {r.ad} | {r.category} | {r.brand} | {r.price_range} | {100 * r.p_click:.2f}% | {r.reason} |")
        lines.append("")
    (REPORTS / "examples.md").write_text("\n".join(lines))
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    print("saved reports/metrics.json, reports/examples.md and figures")


if __name__ == "__main__":
    main()
