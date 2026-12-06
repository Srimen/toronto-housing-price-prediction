"""
Streamlit app: estimate a Toronto home price from its details.
Run locally:  streamlit run app.py
Needs app_data.json (created by build_app_data.py); no raw data required.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.ticker import FuncFormatter

st.set_page_config(page_title="Toronto Housing Price Estimator",
                   page_icon="🏠", layout="centered")


@st.cache_data
def load():
    return json.loads((Path(__file__).parent / "app_data.json").read_text())


def predict(d, bedrooms, bathrooms, sqft, parking, ptype):
    values = {"bedrooms": bedrooms, "bathrooms": bathrooms,
              "sqft_avg": sqft, "parking": parking}
    total = d["intercept"]
    for name, coef in zip(d["feature_names"], d["coef"]):
        if name.startswith("type_"):
            x = 1.0 if ptype == name[len("type_"):] else 0.0
        else:
            x = values[name]
        total += coef * x
    return float(np.exp(total)) if d["log_price"] else float(total)


def money(v):
    return f"${v:,.0f}"


d = load()

st.title("🏠 Toronto Housing Price Estimator")
st.caption("Linear regression trained on "
           f"{d['n_total']:,} Toronto listings. "
           "For analysis only, not a professional appraisal.")

with st.form("inputs"):
    st.subheader("Property details")
    c1, c2 = st.columns(2)
    bedrooms = c1.number_input("Bedrooms", 0, 8, 3)
    bathrooms = c2.number_input("Bathrooms", 1, 8, 2)
    sqft = c1.number_input("Size (sq ft)", 300, 6000, 1500, step=50)
    parking = c2.number_input("Parking spaces", 0, 6, 1)
    ptype = st.selectbox("Property type", d["types"], index=2)
    go = st.form_submit_button("Estimate price", type="primary",
                               use_container_width=True)

if go:
    price = max(predict(d, bedrooms, bathrooms, sqft, parking, ptype), 0)
    low = price * (1 - d["median_pct"])
    high = price * (1 + d["median_pct"])

    st.subheader("Estimate")
    m1, m2 = st.columns(2)
    m1.metric("Estimated price", money(price))
    m2.metric("Typical range", f"{money(low)} - {money(high)}",
              help=f"Based on the model's median test error of "
                   f"{d['median_pct'] * 100:.1f}%.")

    sim = d["similar"].get(f"{ptype}|{int(bedrooms)}")
    if sim and sim["n"] >= 10:
        st.caption(f"Median sale price of {sim['n']:,} {ptype} listings "
                   f"with {bedrooms} bedroom(s) in the data: "
                   f"**{money(sim['median'])}**")

    h = d["hist"][ptype]
    edges = np.array(h["edges"])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")
    ax.bar(edges[:-1], h["counts"], width=np.diff(edges), align="edge",
           color="#4F8BF9", alpha=0.85)
    ax.axvline(price, color="#FF6B6B", linewidth=2, label="Your estimate")
    ax.axvspan(low, high, color="#FF6B6B", alpha=0.15)
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"${v / 1e6:.1f}M" if v >= 1e6 else f"${v / 1e3:.0f}K"))
    ax.set_yticks([])
    ax.set_title(f"Where your estimate falls among {ptype} listings",
                 color="white", loc="left", fontsize=11)
    ax.tick_params(colors="white")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#555")
    ax.legend(frameon=False, labelcolor="white")
    st.pyplot(fig)

    if price > 3_000_000:
        st.warning("Homes over $3M are rare in the data, so estimates here "
                   "are less reliable.")

with st.expander("About this model"):
    st.markdown(
        f"""
- **Model:** Multiple Linear Regression (OLS) on bedrooms, bathrooms, size,
  parking and property type, trained on log(price).
- **Data:** {d['n_total']:,} Toronto listings across 4 property types.
- **Test results** (30% held out): median error
  **{d['median_pct'] * 100:.1f}%**, and
  **{d['within_20'] * 100:.1f}%** of homes predicted within 20% of the
  actual price.
- **Limits:** no neighbourhood or condition data, and weaker on homes over
  $3M.
- Source code: [GitHub](https://github.com/Srimen/toronto-housing-price-prediction)
"""
    )