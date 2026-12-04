"""Plotly chart builders shared by the EDA script and the Streamlit app."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

PALETTE = {"primary": "#0E7C86", "accent": "#E4572E", "muted": "#9AA5B1", "dark": "#1F2933", "gold": "#C9A227"}
LAYOUT = dict(template="plotly_white", margin=dict(l=10, r=10, t=60, b=60), font=dict(size=13))


def community_summary(bed: pd.DataFrame, min_n: int = 300) -> pd.DataFrame:
    """Community-level typical psf / price (transaction-count weighted across bedroom types)."""
    def agg(g):
        w = g["n"]
        return pd.Series({
            "n": w.sum(),
            "psf": np.average(g["psf_median"], weights=w),
            "price": np.average(g["price_median"], weights=w),
            "yield_pct": np.nanmean(g["yield_pct"]) if g["yield_pct"].notna().any() else np.nan,
            "has_metro_access": int(g["has_metro_access"].max()),
        })
    out = bed.groupby("community").apply(agg, include_groups=False).reset_index()
    return out[out["n"] >= min_n].sort_values("psf", ascending=False)


def yearly_growth(my: pd.DataFrame, start=2012) -> go.Figure:
    d = my[my["year"] >= start].copy()
    d["yoy"] = d["psf_median"].pct_change() * 100
    d = d[d["year"] >= start + 1]
    fig = go.Figure()
    fig.add_bar(x=d["year"], y=d["psf_median"], name="Median AED / sqft", marker_color=PALETTE["primary"], opacity=.85)
    fig.add_scatter(x=d["year"], y=d["yoy"], name="YoY growth (%)", yaxis="y2", mode="lines+markers",
                    line=dict(color=PALETTE["accent"], width=3))
    fig.update_layout(**LAYOUT, title="Dubai median price per sqft & YoY growth",
                      yaxis=dict(title="AED / sqft"), yaxis2=dict(title="YoY %", overlaying="y", side="right", showgrid=False),
                      legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5))
    return fig


def monthly_market(mm: pd.DataFrame) -> go.Figure:
    d = mm.copy()
    d["month"] = pd.to_datetime(d["month"] + "-01") if d["month"].dtype == object or str(d["month"].dtype).startswith("str") else d["month"]
    fig = go.Figure()
    fig.add_bar(x=d["month"], y=d["n"], name="Priced transactions", marker_color=PALETTE["muted"], opacity=.5, yaxis="y2")
    fig.add_scatter(x=d["month"], y=d["q3"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=d["month"], y=d["q1"], fill="tonexty", fillcolor="rgba(14,124,134,.18)", line=dict(width=0), name="Q1-Q3 range")
    fig.add_scatter(x=d["month"], y=d["median"], name="Median AED / sqft", line=dict(color=PALETTE["primary"], width=3))
    fig.update_layout(**LAYOUT, title="Monthly market: price per sqft & volume",
                      yaxis=dict(title="AED / sqft"), yaxis2=dict(title="Transactions", overlaying="y", side="right", showgrid=False),
                      legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5))
    return fig


def offplan_share(areas: pd.DataFrame) -> tuple[go.Figure, float]:
    overall = float(np.average(areas["offplan_share"], weights=areas["n"]))
    fig = go.Figure(go.Pie(labels=["Off-Plan", "Ready"], values=[overall, 100 - overall], hole=.6,
                           marker_colors=[PALETTE["accent"], PALETTE["primary"]], sort=False))
    fig.update_layout(**LAYOUT, title="Off-Plan vs Ready (sales-weighted)", showlegend=True,
                      annotations=[dict(text=f"{overall:.0f}%<br>off-plan", showarrow=False, font_size=18)])
    return fig, overall


def offplan_by_area(areas: pd.DataFrame, top=15) -> go.Figure:
    d = areas.sort_values("n", ascending=False).head(top).iloc[::-1]
    fig = go.Figure()
    fig.add_bar(y=d["name"], x=d["ready_share"], name="Ready", orientation="h", marker_color=PALETTE["primary"])
    fig.add_bar(y=d["name"], x=d["offplan_share"], name="Off-Plan", orientation="h", marker_color=PALETTE["accent"])
    fig.update_layout(**LAYOUT, barmode="stack", title=f"Off-Plan vs Ready in the {top} most-traded areas",
                      xaxis_title="% of sales", height=520, legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5))
    return fig


def top_communities(cs: pd.DataFrame, top=15, highlight=("DownTown Dubai", "Dubai Marina", "Palm Jumeirah", "Jumeirah Village Circle")) -> go.Figure:
    d = cs.head(top).iloc[::-1]
    colors = [PALETTE["accent"] if c in highlight else PALETTE["primary"] for c in d["community"]]
    fig = go.Figure(go.Bar(y=d["community"], x=d["psf"], orientation="h", marker_color=colors,
                           customdata=np.c_[d["n"], d["price"]],
                           hovertemplate="%{y}<br>%{x:,.0f} AED/sqft<br>%{customdata[0]:,.0f} sales<br>median %{customdata[1]:,.0f} AED<extra></extra>"))
    fig.update_layout(**LAYOUT, title=f"Top {top} communities by price per sqft", xaxis_title="AED / sqft (sales-weighted)", height=520)
    return fig


def volume_leaders(cs: pd.DataFrame, top=15) -> go.Figure:
    d = cs.sort_values("n", ascending=False).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(y=d["community"], x=d["n"], orientation="h", marker_color=PALETTE["gold"]))
    fig.update_layout(**LAYOUT, title=f"Most-traded communities (top {top})", xaxis_title="Transactions", height=520)
    return fig


def yield_chart(yl: pd.DataFrame, top=15, min_contracts=500) -> go.Figure:
    d = yl[yl["contracts_used"] >= min_contracts].sort_values("yield_pct", ascending=False).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(y=d["name"], x=d["yield_pct"], orientation="h", marker_color=PALETTE["primary"],
                           hovertemplate="%{y}<br>%{x:.2f}% gross yield<extra></extra>"))
    fig.update_layout(**LAYOUT, title=f"Highest gross rental yields (>= {min_contracts} contracts)", xaxis_title="Gross yield %", height=520)
    return fig


def metro_premium_box(bed: pd.DataFrame) -> go.Figure:
    d = bed.copy()
    d["Metro access"] = d["has_metro_access"].map({1: "Near metro", 0: "No metro"})
    d["Bedrooms"] = d["bedrooms"].map(lambda x: "Studio" if x == 0 else f"{x} BR")
    order = ["Studio", "1 BR", "2 BR", "3 BR", "4 BR", "5 BR"]
    fig = px.box(d, x="Bedrooms", y="psf_median", color="Metro access", category_orders={"Bedrooms": order},
                 color_discrete_map={"Near metro": PALETTE["accent"], "No metro": PALETTE["primary"]},
                 labels={"psf_median": "AED / sqft"})
    fig.update_layout(**LAYOUT, title="Price per sqft: metro vs non-metro communities")
    return fig


def metro_premium_estimate(bed: pd.DataFrame, n_boot=500, seed=42) -> dict:
    """Premium on log(psf) controlling for bedroom type (OLS, bootstrap CI)."""
    X = pd.get_dummies(bed["bedrooms"], prefix="br", dtype=float)
    X["metro"] = bed["has_metro_access"].astype(float).values
    X.insert(0, "const", 1.0)
    y = np.log(bed["psf_median"].values)
    A = X.values
    coef = np.linalg.lstsq(A, y, rcond=None)[0][list(X.columns).index("metro")]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots.append(np.linalg.lstsq(A[i], y[i], rcond=None)[0][list(X.columns).index("metro")])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    f = lambda c: (np.exp(c) - 1) * 100
    return {"premium_pct": f(coef), "ci_low": f(lo), "ci_high": f(hi),
            "raw_median_metro": bed.loc[bed.has_metro_access == 1, "psf_median"].median(),
            "raw_median_other": bed.loc[bed.has_metro_access == 0, "psf_median"].median()}


def bedroom_mix(mb: pd.DataFrame) -> go.Figure:
    d = mb.copy()
    d["Type"] = d["bedrooms"].map(lambda x: "Studio" if x == 0 else f"{int(x)} BR")
    fig = go.Figure()
    fig.add_bar(x=d["Type"], y=d["price_median"], name="Median price (AED)", marker_color=PALETTE["primary"])
    fig.add_scatter(x=d["Type"], y=d["yield_pct"], name="Gross yield %", yaxis="y2", mode="lines+markers",
                    line=dict(color=PALETTE["accent"], width=3))
    fig.update_layout(**LAYOUT, title="Price and rental yield by unit type", yaxis=dict(title="AED"),
                      yaxis2=dict(title="Yield %", overlaying="y", side="right", showgrid=False), legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5))
    return fig


def community_trend(mf: pd.DataFrame, community: str) -> go.Figure:
    d = mf[mf["community"] == community].sort_values("month")
    fig = go.Figure()
    fig.add_scatter(x=d["month"], y=d["psf_median"], mode="lines+markers", line=dict(color=PALETTE["primary"], width=3))
    fig.update_layout(**LAYOUT, title=f"{community}: median AED / sqft by month", yaxis_title="AED / sqft")
    return fig
