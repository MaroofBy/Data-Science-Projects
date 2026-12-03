# 🏙️ Dubai Real Estate Intelligence

End-to-end data science project: cleaning → feature engineering → market EDA → price model → deployed Streamlit app.

> **Data note:** `Transactions-selected-columns.csv` was empty (0 bytes) when this project was built, so everything runs on the
> *aggregated* datasets (community × bedroom, monthly, yearly, rents, yields). The model therefore predicts the **typical (median)
> price of a unit type in a community**, not an individual listing. Row-level outlier trimming, per-transaction `price_per_sqft`
> and an exact Off-Plan/Ready split need the transaction file.

## Pipeline
| Phase | Script | What it does |
|---|---|---|
| 1. ETL | `src/etl.py` | Drops `insufficient`-quality segments, handles missing values, trims bottom/top 1% price & psf outliers, maps room labels (Studio→0, `1 B/R`→1…), converts sqft→sqm |
| 2. Features | `src/features.py` | year/month/quarter, `price_per_sqft`, `area_per_room`, `has_metro_access`, 12-month community momentum |
| 3. EDA | `src/eda.py`, `src/charts.py` | YoY growth, Off-Plan vs Ready, top communities, metro premium (Plotly + Seaborn) → `reports/figures/` |
| 4. Model | `src/train.py` | Linear Regression vs Random Forest vs XGBoost vs LightGBM; RMSE / MAE / R² |
| 5. App | `app/app.py` | Streamlit: KPIs & charts, live price estimator, model notes |

Run everything: `python run_pipeline.py` · Launch app: `streamlit run app/app.py`

## Key findings
- Median AED/sqft grew **+27.5% (2022)**, +5.9%, +9.0%, +8.1% (2025); 2026 (partial year) is +1.2% so far. 2025 saw **215k transactions**.
- ~**68%** of sales (area-weighted) are off-plan.
- Price per sqft (communities with ≥300 sales): Downtown ≈ 2,935 · Palm Jumeirah ≈ 2,569 · Dubai Marina ≈ 1,975 · JVC ≈ 1,506 — JVC leads on volume (~11k sales) and yield (6.3%).
- Highest gross yields (≥500 contracts): Down Town Jabal Ali 8.8%, IMPZ 8.7%, DIP Second 8.6%.
- **Metro:** metro-linked communities are ~11% pricier raw, but the premium is **≈0% (95% CI −8% to +11%)** once unit type is controlled for.

## Model results (XGBoost deployed)
| Model | CV R² (AED) | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| XGBoost | 0.726 | 935,906 | 641,848 | 0.726 |
| LightGBM | 0.712 | 979,154 | 658,752 | 0.701 |
| Random Forest | 0.703 | 1,042,081 | 705,123 | 0.661 |
| Linear Regression | 0.280 | 1,299,762 | 758,452 | 0.473 |

Only ~333 community×bedroom samples exist, so expect ~23% median error; luxury segments dominate RMSE. Area (sqft) is the strongest driver, then community.
The app shows an 80% range from out-of-fold residuals.

## Caveats
- `has_metro_access` is a **curated** list (`data/reference/metro_communities.csv`), not from the source data. Edit and re-run.
- Off-plan share is only available at area level, so it is analysed but not a model feature.

## Deploy
**Render:** push to GitHub → New → Blueprint (uses `render.yaml`). **Streamlit Cloud:** point to `app/app.py`.
Model + processed data are committed, so no training is needed at deploy time. Dependencies are pinned (the pickle needs the same scikit-learn).
