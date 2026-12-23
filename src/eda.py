"""Data analysis before training: click rate by each value, missing values,
impressions per day.

    python src/eda.py
Outputs: reports/eda.json, reports/figures/eda_*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import FIELD_TITLES, FIGURES, LABELS, PROCESSED, REPORTS, USER_FIELDS


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED / "impressions.csv.gz", dtype=str)
    df["clk"] = df["clk"].astype(int)
    overall = df["clk"].mean()
    out = {"rows": len(df), "overall_click_rate_pct": round(100 * overall, 2), "by_field": {}}

    fields = USER_FIELDS + ["price"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, f in zip(axes.ravel(), fields):
        g = df.groupby(f)["clk"].agg(["mean", "size"])
        if f == "price":
            g = g.loc[sorted(g.index, key=lambda s: float(s.split("-")[0].strip("¥").replace(",", "")))]
        names = [LABELS.get(f, {}).get(i, i) for i in g.index]
        out["by_field"][f] = {n: {"click_rate_pct": round(100 * m, 2), "rows": int(s)}
                             for n, m, s in zip(names, g["mean"], g["size"])}
        ax.bar(names, 100 * g["mean"], color="C0")
        ax.axhline(100 * overall, color="k", ls=":", lw=1)
        ax.set_title(f"{FIELD_TITLES[f]}"); ax.set_ylabel("click rate %")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    # impressions and click rate per day
    ax = axes.ravel()[-1]
    d = df.groupby("date")["clk"].agg(["mean", "size"])
    ax.bar(range(len(d)), d["size"], color="C7"); ax.set_title("Impressions per day (bars) and click rate")
    ax.set_xticks(range(len(d))); ax.set_xticklabels([s[5:] for s in d.index], rotation=30, fontsize=8)
    ax2 = ax.twinx(); ax2.plot(range(len(d)), 100 * d["mean"], "o-", color="C3"); ax2.set_ylabel("click rate %")
    out["by_day"] = {k: {"rows": int(s), "click_rate_pct": round(100 * m, 2)} for k, m, s in zip(d.index, d["mean"], d["size"])}
    fig.suptitle(f"Click rate by value (dotted line = overall {100 * overall:.2f}%)")
    fig.tight_layout(); fig.savefig(FIGURES / "eda_click_rates.png", dpi=120); plt.close(fig)

    # missing values (kept as their own 'unknown' value)
    stats = json.loads((PROCESSED / "prep_stats.json").read_text())
    miss = stats["missing_in_rows_pct"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar([FIELD_TITLES.get(k, k) for k in miss], list(miss.values()), color="C1")
    ax.set_ylabel("% of rows 'unknown'"); ax.set_title("Missing values (kept as 'unknown')")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout(); fig.savefig(FIGURES / "eda_missing.png", dpi=120); plt.close(fig)
    out["missing_pct"] = miss
    # how many ads each user saw (matters for Precision@K)
    per_user = df.groupby(["date", "user"]).size()
    out["impressions_per_user_per_day"] = {"mean": round(float(per_user.mean()), 2),
                                           "share_with_5_or_more_pct": round(100 * float((per_user >= 5).mean()), 2)}
    (REPORTS / "eda.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
