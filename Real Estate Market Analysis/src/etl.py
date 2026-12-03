"""Phase 1 - Data cleaning & ETL.

Inputs : data/raw/*.csv (aggregated Dubai datasets)
Outputs: data/processed/{bedrooms_clean,monthly_clean,areas_clean,yields_clean}.csv
"""
import re
import numpy as np
import pandas as pd
from config import RAW, PROCESSED, SQFT_TO_SQM, OUTLIER_Q, MIN_QUALITY


def room_label_to_int(code: str) -> float:
    """Standardize room labels: 'Studio' -> 0, '1 B/R' -> 1, ..., '5 B/R' -> 5."""
    code = str(code).strip().lower()
    if code == "studio":
        return 0
    m = re.match(r"(\d+)", code)
    return int(m.group(1)) if m else np.nan


def trim_outliers(df: pd.DataFrame, cols, q=OUTLIER_Q) -> pd.DataFrame:
    """Remove rows outside the 1st-99th percentile on any of `cols`."""
    mask = pd.Series(True, index=df.index)
    for c in cols:
        lo, hi = df[c].quantile(q[0]), df[c].quantile(q[1])
        mask &= df[c].between(lo, hi)
    return df[mask]


def clean_bedrooms(log: dict) -> pd.DataFrame:
    df = pd.read_csv(RAW / "community_bedrooms.csv")
    log["bedrooms_raw"] = len(df)

    df = df[df["quality"].isin(MIN_QUALITY)]
    log["after_quality_filter"] = len(df)

    df["bedrooms"] = df["code"].map(room_label_to_int)
    df = df.dropna(subset=["bedrooms", "price_median", "sqft_median"])
    # psf_median missing in a few rows -> recompute from price / area
    df["psf_median"] = df["psf_median"].fillna(df["price_median"] / df["sqft_median"])
    log["after_dropna"] = len(df)

    df = trim_outliers(df, ["price_median", "psf_median"])
    log["after_outlier_trim"] = len(df)

    df["bedrooms"] = df["bedrooms"].astype(int)
    df["sqm_median"] = (df["sqft_median"] * SQFT_TO_SQM).round(2)   # unit conversion
    df["psm_median"] = (df["psf_median"] / SQFT_TO_SQM).round(0)    # AED / sqm
    keep = ["community", "community_slug", "code", "bedrooms", "n", "quality", "price_median",
            "psf_median", "psm_median", "sqft_median", "sqm_median", "rent_median", "n_rents", "yield_pct"]
    return df[keep].reset_index(drop=True)


def clean_monthly(log: dict) -> pd.DataFrame:
    df = pd.read_csv(RAW / "community_monthly.csv")
    log["monthly_raw"] = len(df)
    df = df.rename(columns={"median": "psf_median", "price": "price_median"})
    df = df.dropna(subset=["psf_median", "price_median"])
    df["month"] = pd.to_datetime(df["month"] + "-01")
    df = trim_outliers(df, ["psf_median"])
    log["monthly_clean"] = len(df)
    return df.drop(columns=["label"]).reset_index(drop=True)


def clean_areas(log: dict) -> pd.DataFrame:
    df = pd.read_csv(RAW / "areas.csv")
    log["areas_raw"] = len(df)
    df["offplan_share"] = df["offplan_share"].clip(0, 100)
    # tiny samples give unreliable shares/prices -> keep areas with >= 100 sales
    df = df[df["n"] >= 100].copy()
    log["areas_n>=100"] = len(df)
    df["ready_share"] = 100 - df["offplan_share"]
    return df.drop(columns=["url", "quality"]).reset_index(drop=True)


def clean_yields(log: dict) -> pd.DataFrame:
    y = pd.read_csv(RAW / "yields_by_community.csv").drop(columns=["url"])
    r = pd.read_csv(RAW / "rents_by_community.csv").drop(columns=["url", "yield_pct"])
    df = y.merge(r, on="name", how="left")
    log["yields_rows"] = len(df)
    return df


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    log = {}
    outputs = {
        "bedrooms_clean": clean_bedrooms(log),
        "monthly_clean": clean_monthly(log),
        "areas_clean": clean_areas(log),
        "yields_clean": clean_yields(log),
    }
    for name, df in outputs.items():
        df.to_csv(PROCESSED / f"{name}.csv", index=False)
    # market-level tables are already clean; copy through for the app
    for f in ["market_yearly", "market_monthly", "market_bedrooms"]:
        df = pd.read_csv(RAW / f"{f}.csv")
        if f == "market_bedrooms":
            df["bedrooms"] = df["code"].map(room_label_to_int)
        df.to_csv(PROCESSED / f"{f}.csv", index=False)
    print("ETL summary:")
    for k, v in log.items():
        print(f"  {k:<22} {v}")


if __name__ == "__main__":
    main()
