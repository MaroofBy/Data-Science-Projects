"""Phase 2 - Feature engineering.

Outputs: data/processed/model_table.csv (community x bedroom, one row per modelling sample)
         data/processed/monthly_features.csv (community x month with year/month/quarter)
"""
import numpy as np
import pandas as pd
from config import PROCESSED, REFERENCE


def add_time_features(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["month"] = pd.to_datetime(m["month"])
    m["year"] = m["month"].dt.year
    m["month_num"] = m["month"].dt.month
    m["quarter"] = m["month"].dt.quarter
    m["price_per_sqft"] = m["psf_median"]
    return m


def community_momentum(m: pd.DataFrame) -> pd.Series:
    """Recent 12-month median psf vs the 12 months before (per community)."""
    last = m["month"].max()
    recent = m[m["month"] > last - pd.DateOffset(months=12)]
    prior = m[(m["month"] <= last - pd.DateOffset(months=12)) & (m["month"] > last - pd.DateOffset(months=24))]
    r = recent.groupby("community_slug")["psf_median"].median()
    p = prior.groupby("community_slug")["psf_median"].median()
    return ((r / p) - 1).rename("momentum_12m")


def main():
    b = pd.read_csv(PROCESSED / "bedrooms_clean.csv")
    m = add_time_features(pd.read_csv(PROCESSED / "monthly_clean.csv", parse_dates=["month"]))

    metro = pd.read_csv(REFERENCE / "metro_communities.csv")[["community_slug", "has_metro_access"]]
    b = b.merge(metro, on="community_slug", how="left")
    b["has_metro_access"] = b["has_metro_access"].fillna(0).astype(int)

    b["price_per_sqft"] = b["price_median"] / b["sqft_median"]
    b["area_per_room"] = b["sqft_median"] / b["bedrooms"].clip(lower=1)   # studio counts as 1 room
    b = b.merge(community_momentum(m), on="community_slug", how="left")

    m = m.merge(metro, on="community_slug", how="left")
    m["has_metro_access"] = m["has_metro_access"].fillna(0).astype(int)

    b.to_csv(PROCESSED / "model_table.csv", index=False)
    m.to_csv(PROCESSED / "monthly_features.csv", index=False)
    print(f"model_table: {b.shape}, metro rows: {b.has_metro_access.sum()}, "
          f"momentum missing: {b.momentum_12m.isna().sum()}")
    print(f"monthly_features: {m.shape}")


if __name__ == "__main__":
    main()
