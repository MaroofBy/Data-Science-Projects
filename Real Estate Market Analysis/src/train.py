"""Phase 4 - Price prediction model.

Unit of prediction: median price of a (community, bedroom-type) segment.
Target is modelled in log space, metrics are reported in AED.
Compares Linear Regression (baseline) vs Random Forest vs XGBoost vs LightGBM.
"""
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from config import PROCESSED, MODELS, RANDOM_STATE

warnings.filterwarnings("ignore")
CAT = ["community"]
NUM = ["bedrooms", "sqft_median", "area_per_room", "has_metro_access", "momentum_12m"]
TARGET = "price_median"


def preprocessor(scale: bool) -> ColumnTransformer:
    num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("cat", TargetEncoder(target_type="continuous", smooth="auto", random_state=RANDOM_STATE), CAT),
        ("num", Pipeline(num), NUM),
    ])


def make_models():
    return {
        "Linear Regression": (Pipeline([("prep", preprocessor(True)), ("m", LinearRegression())]), None),
        "Random Forest": (Pipeline([("prep", preprocessor(False)), ("m", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))]),
                          {"m__n_estimators": [200, 400], "m__max_depth": [None, 8, 14], "m__min_samples_leaf": [1, 2, 4]}),
        "XGBoost": (Pipeline([("prep", preprocessor(False)), ("m", XGBRegressor(random_state=RANDOM_STATE, n_jobs=2, verbosity=0))]),
                    {"m__n_estimators": [200, 400], "m__max_depth": [2, 3, 4], "m__learning_rate": [0.03, 0.06, 0.1], "m__subsample": [0.8, 1.0]}),
        "LightGBM": (Pipeline([("prep", preprocessor(False)), ("m", LGBMRegressor(random_state=RANDOM_STATE, n_jobs=2, verbose=-1))]),
                     {"m__n_estimators": [200, 400], "m__num_leaves": [4, 8, 16], "m__learning_rate": [0.03, 0.06, 0.1], "m__min_child_samples": [5, 10]}),
    }


def metrics(y_true_log, y_pred_log) -> dict:
    yt, yp = np.exp(y_true_log), np.exp(y_pred_log)
    return {"RMSE": float(np.sqrt(mean_squared_error(yt, yp))), "MAE": float(mean_absolute_error(yt, yp)),
            "R2": float(r2_score(yt, yp)), "R2_log": float(r2_score(y_true_log, y_pred_log)),
            "MedAPE_pct": float(np.median(np.abs(yp - yt) / yt) * 100)}


def main():
    df = pd.read_csv(PROCESSED / "model_table.csv")
    X, y = df[CAT + NUM], np.log(df[TARGET])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    cv = KFold(5, shuffle=True, random_state=RANDOM_STATE)

    rows, fitted = [], {}
    for name, (pipe, grid) in make_models().items():
        if grid:
            s = RandomizedSearchCV(pipe, grid, n_iter=12, cv=cv, scoring="neg_root_mean_squared_error",
                                   random_state=RANDOM_STATE, n_jobs=1).fit(X_tr, y_tr)
            best = s.best_estimator_
        else:
            best = pipe.fit(X_tr, y_tr)
        oof = cross_val_predict(best, X_tr, y_tr, cv=cv)
        cvm, tem = metrics(y_tr, oof), metrics(y_te, best.predict(X_te))
        rows.append({"model": name, **{f"cv_{k}": v for k, v in cvm.items()}, **{f"test_{k}": v for k, v in tem.items()}})
        fitted[name] = best
        print(f"{name:<18} CV R2(log)={cvm['R2_log']:.3f}  test R2={tem['R2']:.3f}  test MAE={tem['MAE']:,.0f}  test MedAPE={tem['MedAPE_pct']:.1f}%")

    res = pd.DataFrame(rows).sort_values("cv_R2_log", ascending=False)
    best_name = res.iloc[0]["model"]
    print("\nBest model by CV R2(log):", best_name)

    # residual spread (out-of-fold, log space) for prediction intervals
    oof_all = cross_val_predict(fitted[best_name], X, y, cv=cv)
    resid = y.values - oof_all
    q10, q90 = np.percentile(resid, [10, 90])

    # refit best pipeline on all data for deployment
    from sklearn.base import clone
    final = clone(fitted[best_name]).fit(X, y)

    comm = df.groupby("community").agg(
        community_slug=("community_slug", "first"), has_metro_access=("has_metro_access", "max"),
        momentum_12m=("momentum_12m", "first"), n=("n", "sum"),
        psf=("psf_median", "median")).reset_index()
    bounds = df.groupby("bedrooms")["sqft_median"].agg(["min", "median", "max"]).round(0).to_dict("index")

    MODELS.mkdir(exist_ok=True)
    joblib.dump(final, MODELS / "price_model.joblib")
    res.to_csv(MODELS / "model_comparison.csv", index=False)
    comm.to_csv(MODELS / "community_lookup.csv", index=False)
    meta = {"best_model": best_name, "features": CAT + NUM, "n_samples": int(len(df)),
            "interval_log_q10": float(q10), "interval_log_q90": float(q90),
            "oof_metrics_all_data": metrics(y, oof_all),
            "sqft_bounds_by_bedrooms": {str(int(k)): v for k, v in bounds.items()}}
    (MODELS / "model_meta.json").write_text(json.dumps(meta, indent=2))

    # feature importance (tree models) for the report
    m = final.named_steps["m"]
    if hasattr(m, "feature_importances_"):
        imp = pd.Series(m.feature_importances_, index=["community (target-enc.)"] + NUM).sort_values(ascending=False)
        imp.to_csv(MODELS / "feature_importance.csv", header=["importance"])
        print("\nFeature importance:\n", imp.round(3).to_string())
    print("\n", res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
