"""Make a SMALL FAKE dataset in exactly the Taobao file format, for testing the
code before (or without) the real download. Results on it mean nothing about
real users. It hides two known patterns so we can check the FM finds them:
    high consumption users click expensive ads more, low consumption users cheap ads
    gender interacts with ad category

    python tests/make_sample_data.py      # writes tests/sample_raw/
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "sample_raw"


def main(n_users=20_000, n_ads=800, n_rows=400_000, seed=1):
    rng = np.random.default_rng(seed)
    OUT.mkdir(exist_ok=True)
    users = pd.DataFrame({
        "userid": np.arange(1, n_users + 1),
        "cms_segid": 0, "cms_group_id": rng.integers(0, 13, n_users),
        "final_gender_code": rng.integers(1, 3, n_users),
        "age_level": rng.integers(0, 7, n_users),
        "pvalue_level": rng.choice([1.0, 2.0, 3.0, np.nan], n_users, p=[.15, .25, .07, .53]),
        "shopping_level": rng.choice([1, 2, 3], n_users, p=[.05, .1, .85]),
        "occupation": rng.choice([0, 1], n_users, p=[.94, .06]),
        "new_user_class_level ": rng.choice([1.0, 2.0, 3.0, 4.0, np.nan], n_users, p=[.1, .35, .25, .1, .2]),
    })
    ads = pd.DataFrame({
        "adgroup_id": np.arange(1, n_ads + 1),
        "cate_id": rng.integers(1, 40, n_ads),
        "campaign_id": rng.integers(1, 500, n_ads),
        "customer": rng.integers(1, 500, n_ads),
        "brand": np.where(rng.random(n_ads) < 0.3, np.nan, rng.integers(1, 200, n_ads)),
        "price": np.round(np.exp(rng.normal(4.5, 1.2, n_ads)), 2),
    })
    pop = 1 / np.arange(1, n_ads + 1) ** 0.9            # a few ads are shown far more
    ad_i = rng.choice(n_ads, n_rows, p=pop / pop.sum())
    u_i = rng.integers(0, n_users, n_rows)
    base = rng.normal(0, 0.4, n_ads)
    log_price = np.log(ads["price"].to_numpy())
    cons = users["pvalue_level"].fillna(2).to_numpy()
    gender = users["final_gender_code"].to_numpy()
    logit = (-3.0 + base[ad_i]
             + 0.6 * (cons[u_i] - 2) * (log_price[ad_i] - 4.5)
             + 0.5 * np.where(gender[u_i] == 2, 1, -1) * np.where(ads["cate_id"].to_numpy()[ad_i] % 2 == 0, 1, -1))
    clk = (rng.random(n_rows) < 1 / (1 + np.exp(-logit))).astype(int)
    t0 = 1494000000                                       # 2017-05-05 16:00 UTC = 05-06 00:00 Beijing
    raw = pd.DataFrame({"user": users["userid"].to_numpy()[u_i],
                        "time_stamp": t0 + rng.integers(0, 8 * 86400, n_rows),
                        "adgroup_id": ads["adgroup_id"].to_numpy()[ad_i],
                        "pid": rng.choice(["430548_1007", "430539_1007"], n_rows),
                        "nonclk": 1 - clk, "clk": clk})
    raw.to_csv(OUT / "raw_sample.csv", index=False)
    ads.to_csv(OUT / "ad_feature.csv", index=False)
    users.iloc[: int(n_users * 0.93)].to_csv(OUT / "user_profile.csv", index=False)  # some users have no profile
    print(f"wrote fake data to {OUT}: {n_rows:,} impressions, click rate {clk.mean():.3f}")


if __name__ == "__main__":
    main()
