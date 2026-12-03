"""Phase 3 - Market analysis. Saves interactive HTML charts to reports/figures and prints key findings."""
import json
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import PROCESSED, FIGURES
import charts as C


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    bed = pd.read_csv(PROCESSED / "model_table.csv")
    my = pd.read_csv(PROCESSED / "market_yearly.csv")
    mm = pd.read_csv(PROCESSED / "market_monthly.csv")
    areas = pd.read_csv(PROCESSED / "areas_clean.csv")
    yl = pd.read_csv(PROCESSED / "yields_clean.csv")
    cs = C.community_summary(bed)

    offplan_fig, overall_off = C.offplan_share(areas)
    figs = {
        "yearly_growth": C.yearly_growth(my), "monthly_market": C.monthly_market(mm),
        "offplan_share": offplan_fig, "offplan_by_area": C.offplan_by_area(areas),
        "top_communities": C.top_communities(cs), "volume_leaders": C.volume_leaders(cs),
        "yields": C.yield_chart(yl), "metro_box": C.metro_premium_box(bed),
    }
    for k, f in figs.items():
        f.write_html(FIGURES / f"{k}.html", include_plotlyjs="cdn")

    # static seaborn heatmap: psf by community (top 12 by volume) x bedrooms
    top = cs.sort_values("n", ascending=False).head(12)["community"]
    pv = bed[bed["community"].isin(top)].pivot_table(index="community", columns="bedrooms", values="psf_median")
    plt.figure(figsize=(8, 5))
    sns.heatmap(pv, annot=True, fmt=".0f", cmap="YlGnBu")
    plt.title("Median AED/sqft - 12 most-traded communities x bedrooms")
    plt.tight_layout(); plt.savefig(FIGURES / "psf_heatmap.png", dpi=150); plt.close()

    # ---- findings ----
    d = my[my["year"] >= 2020].copy(); d["yoy"] = d["psf_median"].pct_change() * 100
    mp = C.metro_premium_estimate(bed)
    findings = {
        "psf_yoy_by_year": {int(r.year): round(r.yoy, 1) for r in d.itertuples() if r.year > 2020},
        "transactions_2025": int(my.loc[my.year == 2025, "n"].iloc[0]),
        "offplan_share_overall_pct": round(overall_off, 1),
        "top_communities_psf": cs.head(8)[["community", "psf", "n"]].round(0).to_dict("records"),
        "named": cs[cs.community.isin(["DownTown Dubai", "Dubai Marina", "Palm Jumeirah", "Jumeirah Village Circle"])][["community", "psf", "price", "n"]].round(0).to_dict("records"),
        "metro_premium": {k: round(float(v), 1) for k, v in mp.items()},
        "top_yields": yl[yl.contracts_used >= 500].nlargest(5, "yield_pct")[["name", "yield_pct"]].to_dict("records"),
    }
    (PROCESSED / "eda_findings.json").write_text(json.dumps(findings, indent=2))
    print(json.dumps(findings, indent=2))


if __name__ == "__main__":
    main()
