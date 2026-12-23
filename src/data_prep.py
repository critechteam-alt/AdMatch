"""Step 1: build the clean dataset.

Reads the three Taobao files from data/raw/, picks the fixed catalog of the most
frequently shown ads, keeps only the impressions of those ads, joins user and ad
details, keeps missing values as "unknown", groups price into ranges, and
one-hot encodes every field.

    python src/data_prep.py                # uses data/raw/
    python src/data_prep.py --raw tests/sample_raw   # the small fake test data

Output (data/processed/):
    impressions.csv.gz   readable clean subset (one row per ad shown to a user)
    encoded.npz          X (rows x 10 feature indices), y (click 0/1), day, user
    vocab.json           the list of features; index i = one-hot column i
    catalog.csv          the fixed ad catalog
    prep_stats.json      counts reported in the report
"""
import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd

from config import (AD_FIELDS, CATALOG_SIZE, CHUNK_ROWS, FIELDS, PRICE_BINS,
                    PROCESSED, PROFILE_COLUMNS, RAW, TZ_OFFSET_HOURS, USER_FIELDS)


def to_day(ts: pd.Series) -> pd.Series:
    """Unix seconds -> calendar date in Beijing time."""
    return (pd.to_datetime(ts, unit="s") + pd.Timedelta(hours=TZ_OFFSET_HOURS)).dt.date


def read_clicks(path, usecols, chunk_rows, keep_ads=None):
    """Read raw_sample.csv in chunks so the 1 GB file never sits in memory at once."""
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunk_rows):
        if keep_ads is not None:
            chunk = chunk[chunk["adgroup_id"].isin(keep_ads)]
        yield chunk


def price_ranges(prices: pd.Series, bins: int):
    """Group prices into equal-count ranges; returns labels like '¥49-120'."""
    cut, edges = pd.qcut(prices, q=bins, retbins=True, duplicates="drop")
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        labels.append(f"¥{lo:,.0f}-{hi:,.0f}")
    codes = cut.cat.codes
    return codes.map(lambda c: labels[c]), labels, edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(PROCESSED))
    ap.add_argument("--catalog-size", type=int, default=CATALOG_SIZE)
    ap.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    args = ap.parse_args()
    from pathlib import Path
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}

    # ---- Pass 1: count how often each ad was shown on each day ----------------
    per_day = Counter()
    rows = 0
    for chunk in read_clicks(raw / "raw_sample.csv", ["time_stamp", "adgroup_id"], args.chunk_rows):
        rows += len(chunk)
        chunk["day"] = to_day(chunk["time_stamp"])
        for (ad, day), n in chunk.groupby(["adgroup_id", "day"]).size().items():
            per_day[(ad, day)] += n
    days = sorted({d for _, d in per_day})
    test_day = days[-1]
    stats["raw_impressions"] = rows
    stats["days"] = [str(d) for d in days]
    print(f"pass 1: {rows:,} impressions over {len(days)} days ({days[0]} to {days[-1]})")

    # Catalog = most shown ads, counted on the training days only (the test day is
    # never looked at when choosing the catalog).
    train_counts = Counter()
    for (ad, day), n in per_day.items():
        if day != test_day:
            train_counts[ad] += n
    catalog_ids = [ad for ad, _ in train_counts.most_common(args.catalog_size)]
    stats["distinct_ads"] = len(train_counts)

    # ---- Pass 2: keep only impressions of catalog ads -------------------------
    parts = list(read_clicks(raw / "raw_sample.csv", ["user", "time_stamp", "adgroup_id", "clk"],
                             args.chunk_rows, keep_ads=set(catalog_ids)))
    imp = pd.concat(parts, ignore_index=True)
    stats["catalog_impressions"] = len(imp)
    print(f"pass 2: {len(imp):,} impressions of the {len(catalog_ids)} catalog ads")

    # ---- Ads -------------------------------------------------------------------
    ads = pd.read_csv(raw / "ad_feature.csv")
    ads = ads[ads["adgroup_id"].isin(catalog_ids)].copy()
    ads["brand"] = ads["brand"].fillna(-1).astype(int).astype(str).replace("-1", "unknown")
    ads["cate_id"] = ads["cate_id"].astype(str)
    ads["price_range"], labels, edges = price_ranges(ads["price"], PRICE_BINS)
    ads["train_impressions"] = ads["adgroup_id"].map(train_counts)
    catalog = ads.rename(columns={"adgroup_id": "ad", "cate_id": "category"})[
        ["ad", "category", "brand", "price", "price_range", "train_impressions"]]
    catalog = catalog.sort_values("train_impressions", ascending=False).reset_index(drop=True)
    catalog["ad"] = catalog["ad"].astype(str)
    catalog.to_csv(out / "catalog.csv", index=False)
    stats["price_ranges"] = labels

    # ---- Users ----------------------------------------------------------------
    prof = pd.read_csv(raw / "user_profile.csv")
    prof.columns = [c.strip() for c in prof.columns]   # the original file has "new_user_class_level "
    prof = prof.rename(columns={"userid": "user", **PROFILE_COLUMNS})[["user"] + USER_FIELDS]
    stats["profiles"] = len(prof)
    stats["profile_missing_pct"] = {f: round(100 * prof[f].isna().mean(), 1) for f in USER_FIELDS}
    for f in USER_FIELDS:
        prof[f] = prof[f].map(lambda v: "unknown" if pd.isna(v) else str(int(v)))

    # ---- Join ------------------------------------------------------------------
    before = len(imp)
    imp = imp.merge(prof, on="user", how="inner")
    stats["dropped_no_profile"] = before - len(imp)
    imp["adgroup_id"] = imp["adgroup_id"].astype(str)
    imp = imp.merge(catalog[["ad", "category", "brand", "price_range"]].rename(columns={"price_range": "price"}),
                    left_on="adgroup_id", right_on="ad", how="inner").drop(columns="adgroup_id")
    imp["date"] = to_day(imp["time_stamp"]).astype(str)
    imp = imp.sort_values("time_stamp").reset_index(drop=True)
    stats["rows"] = len(imp)
    stats["users"] = int(imp["user"].nunique())
    stats["click_rate_pct"] = round(100 * imp["clk"].mean(), 2)
    stats["test_day"] = str(test_day)
    stats["missing_in_rows_pct"] = {f: round(100 * (imp[f] == "unknown").mean(), 1) for f in USER_FIELDS + ["brand"]}

    # ---- One-hot encoding -----------------------------------------------------
    # Every (field, value) pair gets one column. A row has exactly one active
    # column per field, so we store the 10 active column numbers instead of a
    # huge mostly-zero matrix. The vocabulary is the list of possible values
    # (from the profile options and the catalog), not statistics from the labels,
    # so building it from all rows leaks nothing.
    vocab = []
    for f in FIELDS:
        values = sorted(set(catalog[{"ad": "ad", "category": "category", "brand": "brand",
                                     "price": "price_range"}[f]]) if f in AD_FIELDS else set(prof[f]))
        vocab += [f"{f}={v}" for v in values]
    index = {tok: i for i, tok in enumerate(vocab)}
    X = np.empty((len(imp), len(FIELDS)), dtype=np.int32)
    for j, f in enumerate(FIELDS):
        X[:, j] = imp[f].map(lambda v, f=f: index[f"{f}={v}"]).to_numpy()
    day_number = {str(d): i + 1 for i, d in enumerate(days)}
    np.savez_compressed(out / "encoded.npz", X=X, y=imp["clk"].to_numpy(np.int8),
                        day=imp["date"].map(day_number).to_numpy(np.int8),
                        user=imp["user"].to_numpy(np.int64))
    (out / "vocab.json").write_text(json.dumps({"fields": FIELDS, "vocab": vocab}, indent=1))
    imp[["user", "date"] + FIELDS + ["clk"]].to_csv(out / "impressions.csv.gz", index=False)
    stats["n_features"] = len(vocab)
    (out / "prep_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
