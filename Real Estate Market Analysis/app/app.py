"""Dubai Real Estate Intelligence - Streamlit app.
Tab 1: executive KPIs & market charts | Tab 2: live price estimator | Tab 3: model & data notes
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import charts as C  # noqa: E402

P, M = ROOT / "data" / "processed", ROOT / "models"
st.set_page_config(page_title="Dubai Real Estate Intelligence", page_icon="🏙️", layout="wide")


@st.cache_data
def load():
    return dict(
        bed=pd.read_csv(P / "model_table.csv"), my=pd.read_csv(P / "market_yearly.csv"),
        mm=pd.read_csv(P / "market_monthly.csv"), areas=pd.read_csv(P / "areas_clean.csv"),
        yl=pd.read_csv(P / "yields_clean.csv"), mb=pd.read_csv(P / "market_bedrooms.csv"),
        mf=pd.read_csv(P / "monthly_features.csv", parse_dates=["month"]),
        lookup=pd.read_csv(M / "community_lookup.csv"), comp=pd.read_csv(M / "model_comparison.csv"),
        meta=json.loads((M / "model_meta.json").read_text()),
    )


@st.cache_resource
def load_model():
    return joblib.load(M / "price_model.joblib")


D, model = load(), load_model()
bed, my, mm, areas, yl, mb, mf = (D[k] for k in ["bed", "my", "mm", "areas", "yl", "mb", "mf"])
cs = C.community_summary(bed)

st.title("🏙️ Dubai Real Estate Intelligence")
st.caption("Market analytics and price estimation built on aggregated Dubai sales & rental data (2010-2026).")
tab1, tab2, tab3 = st.tabs(["📊 Market Overview", "💰 Price Estimator", "🧠 Model & Data"])

# ---------------- TAB 1 ----------------
with tab1:
    last_full = int(my[my.year < my.year.max()]["year"].max())
    cur, prev = my[my.year == last_full].iloc[0], my[my.year == last_full - 1].iloc[0]
    _, off = C.offplan_share(areas)
    mp = C.metro_premium_estimate(bed, n_boot=200)
    k = st.columns(5)
    k[0].metric(f"Transactions {last_full}", f"{cur.n:,.0f}", f"{(cur.n / prev.n - 1) * 100:+.1f}% YoY")
    k[1].metric(f"Median AED/sqft {last_full}", f"{cur.psf_median:,.0f}", f"{(cur.psf_median / prev.psf_median - 1) * 100:+.1f}% YoY")
    k[2].metric(f"Sales value {last_full}", f"AED {cur.value_total / 1e9:,.0f}B", f"{(cur.value_total / prev.value_total - 1) * 100:+.1f}% YoY")
    k[3].metric("Off-plan share", f"{off:.0f}%")
    k[4].metric("Median gross yield", f"{mb['yield_pct'].median():.1f}%")

    c1, c2 = st.columns(2)
    c1.plotly_chart(C.yearly_growth(my), width="stretch")
    c2.plotly_chart(C.monthly_market(mm), width="stretch")

    c3, c4 = st.columns([1, 2])
    fig, _ = C.offplan_share(areas)
    c3.plotly_chart(fig, width="stretch")
    c4.plotly_chart(C.offplan_by_area(areas), width="stretch")

    st.subheader("Top-performing communities")
    metric = st.radio("Rank by", ["Price per sqft", "Transaction volume", "Rental yield"], horizontal=True)
    if metric == "Price per sqft":
        st.plotly_chart(C.top_communities(cs), width="stretch")
    elif metric == "Transaction volume":
        st.plotly_chart(C.volume_leaders(cs), width="stretch")
    else:
        st.plotly_chart(C.yield_chart(yl), width="stretch")

    st.subheader("Metro-proximity premium")
    c5, c6 = st.columns([2, 1])
    c5.plotly_chart(C.metro_premium_box(bed), width="stretch")
    c6.metric("Raw median gap", f"{(mp['raw_median_metro'] / mp['raw_median_other'] - 1) * 100:+.1f}%",
              help="Median AED/sqft of metro-linked vs other communities, unadjusted")
    c6.metric("Premium after controlling for unit type", f"{mp['premium_pct']:+.1f}%",
              help=f"95% bootstrap CI: {mp['ci_low']:+.1f}% to {mp['ci_high']:+.1f}%")
    c6.caption("The raw gap largely reflects *which* communities have stations (central, premium, smaller units) "
               "rather than a pure metro effect. Metro flags are a curated list - see Model & Data.")
    st.plotly_chart(C.bedroom_mix(mb), width="stretch")

# ---------------- TAB 2 ----------------
with tab2:
    st.subheader("Dubai Property Price Estimator")
    st.caption("Estimates the typical (median) market price for a unit type in a community.")
    lookup = D["lookup"].sort_values("community")
    meta = D["meta"]
    a, b, c = st.columns(3)
    community = a.selectbox("Community", lookup["community"].tolist(),
                            index=int(lookup.reset_index(drop=True).query("community == 'Dubai Marina'").index[0]))
    beds = b.selectbox("Bedrooms", [0, 1, 2, 3, 4, 5], index=1, format_func=lambda x: "Studio" if x == 0 else f"{x} BR")
    bnd = meta["sqft_bounds_by_bedrooms"][str(beds)]
    area_unit = c.radio("Area unit", ["sqft", "sqm"], horizontal=True)
    conv = 1.0 if area_unit == "sqft" else 0.092903
    area_in = st.slider(f"Built-up area ({area_unit})", int(bnd["min"] * conv * 0.7), int(bnd["max"] * conv * 1.3),
                        int(bnd["median"] * conv))
    sqft = area_in / conv
    row = lookup[lookup.community == community].iloc[0]
    st.write(f"**Metro access:** {'🚇 Yes' if row.has_metro_access else 'No'}  |  "
             f"**12-month price momentum:** {'n/a' if pd.isna(row.momentum_12m) else f'{row.momentum_12m * 100:+.1f}%'}  |  "
             f"**Segments sold:** {int(row.n):,}")

    X = pd.DataFrame([{"community": community, "bedrooms": beds, "sqft_median": sqft,
                       "area_per_room": sqft / max(beds, 1), "has_metro_access": int(row.has_metro_access),
                       "momentum_12m": row.momentum_12m}])
    pred = float(np.exp(model.predict(X)[0]))
    lo, hi = pred * np.exp(meta["interval_log_q10"]), pred * np.exp(meta["interval_log_q90"])
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated price", f"AED {pred:,.0f}")
    m2.metric("Likely range (80%)", f"{lo / 1e6:,.2f}M - {hi / 1e6:,.2f}M")
    m3.metric("Implied AED / sqft", f"{pred / sqft:,.0f}")

    seg = bed[(bed.community == community) & (bed.bedrooms == beds)]
    if len(seg):
        r = seg.iloc[0]
        st.info(f"Observed market median for this segment: **AED {r.price_median:,.0f}** at **{r.sqft_median:,.0f} sqft** "
                f"({int(r.n):,} sales).")
    else:
        st.warning("No (or too few) recorded sales for this unit type here - the estimate is extrapolated from similar segments.")

    fig = go.Figure()
    sizes = np.linspace(max(bnd["min"] * 0.7, 150), bnd["max"] * 1.3, 40)
    Xs = pd.DataFrame({"community": community, "bedrooms": beds, "sqft_median": sizes, "area_per_room": sizes / max(beds, 1),
                       "has_metro_access": int(row.has_metro_access), "momentum_12m": row.momentum_12m})
    fig.add_scatter(x=sizes * conv, y=np.exp(model.predict(Xs)), name="Model estimate", line=dict(color=C.PALETTE["primary"], width=3))
    fig.add_scatter(x=[area_in], y=[pred], name="Your unit", mode="markers", marker=dict(size=14, color=C.PALETTE["accent"]))
    fig.update_layout(**C.LAYOUT, title="Estimated price vs unit size", xaxis_title=f"Area ({area_unit})", yaxis_title="AED")
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(C.community_trend(mf, community), width="stretch")
    st.caption("Indicative estimate from aggregated market medians - not a valuation or financial advice.")

# ---------------- TAB 3 ----------------
with tab3:
    meta = D["meta"]
    st.subheader("Model comparison")
    comp = D["comp"][["model", "cv_RMSE", "cv_MAE", "cv_R2", "test_RMSE", "test_MAE", "test_R2", "test_MedAPE_pct"]]
    st.dataframe(comp.style.format({c: "{:,.0f}" for c in ["cv_RMSE", "cv_MAE", "test_RMSE", "test_MAE"]}
                                   | {"cv_R2": "{:.3f}", "test_R2": "{:.3f}", "test_MedAPE_pct": "{:.1f}"}), width="stretch")
    st.write(f"Deployed model: **{meta['best_model']}**, trained on {meta['n_samples']} community x bedroom segments. "
             "RMSE/MAE are in AED; CV = 5-fold on the training split, test = 20% hold-out.")
    fi = M / "feature_importance.csv"
    if fi.exists():
        imp = pd.read_csv(fi, index_col=0)
        st.bar_chart(imp)
    st.subheader("Data notes")
    st.markdown("""
- **Source data** are *aggregated* medians (community x bedroom, monthly, yearly), not individual transactions, so the model predicts the **typical** price of a segment rather than a specific listing.
- **Cleaning:** segments flagged `insufficient` dropped, missing values handled, bottom/top 1% price and price-per-sqft trimmed, room labels standardised (Studio=0, `1 B/R`=1 ...), sqft converted to sqm.
- **Metro flag** comes from a curated community list (`data/reference/metro_communities.csv`), not from the source data - edit it to refine.
- Off-plan share comes from area-level data (DLD areas) and is not a model input.
""")
