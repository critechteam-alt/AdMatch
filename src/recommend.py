"""Step 3: recommendations, before/after comparison and reasons.

    python src/recommend.py --gender 2 --age 3 --consumption 3 --shopping 3 --student 0 --city 2
"""
import argparse
import json

import numpy as np
import pandas as pd

from config import AD_FIELDS, FIELD_TITLES, LABELS, MODELS, PROCESSED, USER_FIELDS
from fm import FactorizationMachine


class Recommender:
    def __init__(self, model_path=MODELS / "fm.npz"):
        self.model = FactorizationMachine.load(model_path)
        v = json.loads((PROCESSED / "vocab.json").read_text())
        self.fields, self.vocab = v["fields"], v["vocab"]
        self.index = {t: i for i, t in enumerate(self.vocab)}
        self.catalog = pd.read_csv(PROCESSED / "catalog.csv", dtype={"ad": str, "category": str, "brand": str})
        # The ad half of every row never changes, so encode it once.
        self.ad_idx = np.stack([self.catalog["ad"].map(lambda a: self.index[f"ad={a}"]),
                                self.catalog["category"].map(lambda c: self.index[f"category={c}"]),
                                self.catalog["brand"].map(lambda b: self.index[f"brand={b}"]),
                                self.catalog["price_range"].map(lambda p: self.index[f"price={p}"])], axis=1)
        # How much each ad scores on its own (its weights + pairs among its own
        # features): the part that is the same for every user.
        m = self.model
        E = m.V[self.ad_idx]
        s = E.sum(1)
        self.ad_appeal = m.w[self.ad_idx].sum(1) + 0.5 * ((s * s).sum(1) - (E * E).sum((1, 2)))

    def options(self, field):
        """Values a user can choose for a field (those present in the data)."""
        vals = [t.split("=", 1)[1] for t in self.vocab if t.startswith(field + "=")]
        return sorted(vals, key=lambda v: (v == "unknown", v))

    def user_indices(self, profile):
        return np.array([self.index[f"{f}={profile[f]}"] for f in USER_FIELDS])

    def rank(self, profile):
        u = self.user_indices(profile)
        X = np.hstack([np.tile(u, (len(self.ad_idx), 1)), self.ad_idx])
        out = self.catalog.copy()
        out["p_click"] = self.model.predict_proba(X)
        return out.sort_values("p_click", ascending=False).reset_index(drop=True)

    def top(self, profile, k=5):
        r = self.rank(profile).head(k).copy()
        r["rank"] = np.arange(1, len(r) + 1)
        r["reason"] = [self.reason(profile, row) for row in r.itertuples()]
        return r

    # ---- reasons --------------------------------------------------------------
    def match_terms(self, profile, ad_row):
        """User-value x ad-feature pair terms for one ad: the part of the score
        that is personal. Terms that involve only user values are the same for
        every ad, so they cannot change the ranking and are left out."""
        u = self.user_indices(profile)
        a = [self.index[f"ad={ad_row.ad}"], self.index[f"category={ad_row.category}"],
             self.index[f"brand={ad_row.brand}"], self.index[f"price={ad_row.price_range}"]]
        terms = []
        for uf, ui in zip(USER_FIELDS, u):
            for af, ai in zip(AD_FIELDS, a):
                terms.append((uf, af, float(self.model.V[ui] @ self.model.V[ai])))
        return terms

    def describe(self, field, value):
        if field in LABELS:
            return f"{FIELD_TITLES[field].lower()} '{LABELS[field].get(value, value)}'"
        if field == "price":
            return f"price range {value}"
        return f"{FIELD_TITLES[field].lower()} {value}"

    def reason(self, profile, ad_row):
        ad_values = {"ad": ad_row.ad, "category": ad_row.category, "brand": ad_row.brand,
                     "price": ad_row.price_range}
        terms = sorted(self.match_terms(profile, ad_row), key=lambda t: -t[2])
        good = [t for t in terms if t[2] > 0.02][:2]
        parts = []
        what = {"ad": "this particular ad", "category": f"ads in category {ad_row.category}",
                "brand": f"ads of brand {ad_row.brand}", "price": f"ads priced {ad_row.price_range}"}
        for uf, af, _ in good:
            parts.append(f"people with your {self.describe(uf, profile[uf])} tend to click {what[af]}")
        pos = int(np.flatnonzero(self.catalog["ad"].to_numpy() == ad_row.ad)[0])
        pct = (self.ad_appeal < self.ad_appeal[pos]).mean()
        if pct >= 0.8:
            parts.append(f"this ad is popular with all kinds of users (top {max(1, 100 - int(pct * 100))}% of the catalog)")
        if not parts:
            parts.append("it scores well overall for your values, with no single strong match")
        text = "; ".join(parts)
        return text[0].upper() + text[1:] + "."


def compare(before: pd.DataFrame, after: pd.DataFrame):
    """Mark each ad in the new top list as new / up / down / same, and list the
    ads that dropped out."""
    old = {a: r for a, r in zip(before["ad"], before["rank"])}
    status = []
    for a, r in zip(after["ad"], after["rank"]):
        if a not in old:
            status.append("entered")
        elif old[a] > r:
            status.append(f"up {old[a] - r}")
        elif old[a] < r:
            status.append(f"down {r - old[a]}")
        else:
            status.append("same")
    left = [a for a in before["ad"] if a not in set(after["ad"])]
    return status, left


def main():
    ap = argparse.ArgumentParser()
    rec = Recommender()
    for f in USER_FIELDS:
        ap.add_argument(f"--{f}", default=rec.options(f)[0], choices=rec.options(f))
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    profile = {f: getattr(args, f) for f in USER_FIELDS}
    print("Profile:", {FIELD_TITLES[f]: LABELS[f].get(v, v) for f, v in profile.items()})
    for row in rec.top(profile, args.k).itertuples():
        print(f"{row.rank}. ad {row.ad} | category {row.category} | brand {row.brand} | "
              f"{row.price_range} | click chance {100 * row.p_click:.2f}%\n   {row.reason}")


if __name__ == "__main__":
    main()
