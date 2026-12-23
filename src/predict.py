"""Predict the click chance of one person for one ad, with the reason.

    python src/predict.py --ad 749687 --gender 2 --age 3 --consumption 3 --shopping 3 --student 0 --city 2
    python src/predict.py --top 5 --gender 1 --student 1      # top 5 ads instead of one ad
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import FIELD_TITLES, LABELS, USER_FIELDS  # noqa: E402
from recommend import Recommender  # noqa: E402


def main():
    rec = Recommender()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in USER_FIELDS:
        ap.add_argument(f"--{f}", default=rec.options(f)[0], choices=rec.options(f),
                        help=f"{FIELD_TITLES[f]}: " + ", ".join(f"{v}={LABELS[f].get(v, v)}" for v in rec.options(f)))
    ap.add_argument("--ad", help="ad ID from data/processed/catalog.csv")
    ap.add_argument("--top", type=int, default=0, help="show the top N ads instead of one ad")
    args = ap.parse_args()
    profile = {f: getattr(args, f) for f in USER_FIELDS}
    ranked = rec.rank(profile)
    ranked["rank"] = range(1, len(ranked) + 1)
    if args.top or not args.ad:
        rows = ranked.head(args.top or 5)
    else:
        rows = ranked[ranked["ad"] == args.ad]
        if rows.empty:
            sys.exit(f"ad {args.ad} is not in the catalog")
    for r in rows.itertuples():
        print(f"#{r.rank} of {len(ranked)}  ad {r.ad}  click chance {100 * r.p_click:.2f}%")
        print("   " + rec.reason(profile, r))


if __name__ == "__main__":
    main()
