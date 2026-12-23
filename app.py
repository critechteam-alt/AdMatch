"""AdMatch interface.   Run:  .venv/bin/streamlit run app.py

Choose your values on the left. The page shows your top 5 ads from the fixed
catalog, the reason for each, and (after you change a value) the list before
and after the change, with ads marked as entered / moved / left.
Nothing you enter is saved anywhere.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from config import FIELD_TITLES, LABELS, REPORTS, USER_FIELDS  # noqa: E402
from recommend import Recommender, compare  # noqa: E402

st.set_page_config(page_title="AdMatch", page_icon="🎯", layout="wide")


@st.cache_resource
def get_recommender():
    return Recommender()


rec = get_recommender()
BADGE = {"entered": "🟢 new in list", "same": "⚪ same place"}

st.title("🎯 AdMatch: your personalised ads")
st.caption(f"Ranks a fixed catalog of {len(rec.catalog)} Taobao ads by how likely you are to click each one, "
           "using a Factorization Machine we wrote from scratch in NumPy. Ads in the dataset are anonymous, "
           "so they are shown by their category, brand and price range numbers.")

# ---- inputs -------------------------------------------------------------------
st.sidebar.header("Your values")
profile = {}
for f in USER_FIELDS:
    opts = rec.options(f)
    default = {"gender": "2", "consumption": "2", "shopping": "3", "student": "0", "age": "3", "city": "2"}.get(f)
    profile[f] = st.sidebar.selectbox(FIELD_TITLES[f], opts, index=opts.index(default) if default in opts else 0,
                                      format_func=lambda v, f=f: LABELS[f].get(v, v), key=f"in_{f}")
st.sidebar.caption("Change any value and see how the list changes. Nothing you enter is stored.")
if st.sidebar.button("Reset comparison"):
    st.session_state.pop("prev", None)
    st.session_state["cur"] = dict(profile)

# Remember the profile from before the most recent change.
if "cur" not in st.session_state:
    st.session_state["cur"] = dict(profile)
elif st.session_state["cur"] != profile:
    st.session_state["prev"] = st.session_state["cur"]
    st.session_state["cur"] = dict(profile)
prev = st.session_state.get("prev")

now = rec.top(profile)
before = rec.top(prev) if prev else None


def card(row, badge=None):
    with st.container(border=True):
        head = f"**#{row.rank} · Ad {row.ad}**"
        if badge:
            if badge in BADGE:
                label = BADGE[badge]
            elif badge.startswith("up"):
                label = f"🔼 moved {badge}"
            elif badge.startswith("down"):
                label = f"🔽 moved {badge}"
            else:
                label = badge
            head += f" &nbsp; {label}"
        st.markdown(head)
        st.markdown(f"Category **{row.category}** · Brand **{row.brand}** · Price **{row.price_range}**  \n"
                    f"Predicted click chance: **{100 * row.p_click:.2f}%**")
        st.caption("Why: " + row.reason)


# ---- results ------------------------------------------------------------------
if before is None:
    st.subheader("Your top 5 ads")
    for r in now.itertuples():
        card(r)
    st.info("Change any value on the left to compare the list before and after.")
else:
    changed = [f"{FIELD_TITLES[f]}: {LABELS[f].get(prev[f], prev[f])} → {LABELS[f].get(profile[f], profile[f])}"
               for f in USER_FIELDS if prev[f] != profile[f]]
    st.subheader("What changed: " + "; ".join(changed))
    status, left = compare(before, now)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Before")
        for r in before.itertuples():
            card(r, "⛔ left the list" if r.ad in left else None)
    with c2:
        st.markdown("#### Now")
        for r, s in zip(now.itertuples(), status):
            card(r, s)
    n_new = sum(s == "entered" for s in status)
    st.success(f"{n_new} ad(s) entered the top 5, {len(left)} left, "
               f"{sum(s.startswith(('up', 'down')) for s in status)} moved.")

# ---- how the score is built ---------------------------------------------------
with st.expander("How the score of your #1 ad is built"):
    top = now.iloc[0]
    row = next(now.head(1).itertuples())
    terms = rec.match_terms(profile, row)
    pos = int((rec.catalog["ad"] == top["ad"]).to_numpy().nonzero()[0][0])
    df = pd.DataFrame([{"Your value": f"{FIELD_TITLES[u]} = {LABELS[u].get(profile[u], profile[u])}",
                        "Ad feature": FIELD_TITLES[a], "Contribution": round(v, 4)} for u, a, v in terms])
    st.markdown(f"Ad's own appeal (same for every user): **{rec.ad_appeal[pos]:+.3f}**. "
                f"Personal match (sum of the pairs below): **{df['Contribution'].sum():+.3f}**. "
                "The click chance is the sigmoid of bias + ad appeal + personal match + terms that "
                "depend only on your values (those are the same for every ad, so they don't change the order).")
    st.dataframe(df.sort_values("Contribution", ascending=False), hide_index=True, use_container_width=True)

metrics_file = REPORTS / "metrics.json"
if metrics_file.exists():
    m = json.loads(metrics_file.read_text())
    fm_key = next((k for k in m if k.startswith("Factorization")), None)
    if fm_key:
        st.caption(f"Model quality on the unseen test day: AUC {m[fm_key]['auc']:.3f}, "
                   f"log loss {m[fm_key]['log_loss']:.4f}, Precision@5 {m[fm_key]['precision@5']:.3f}.")
