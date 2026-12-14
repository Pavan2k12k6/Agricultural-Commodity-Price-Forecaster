"""
Train ARIMA/SARIMAX and XGBoost per commodity with automated hyperparameter fine-tuning.
Evaluates on chronological hold-out and time-series cross-validation.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from agr_forecast.artifacts import save_joblib, save_metadata
from agr_forecast.config import DEFAULT_TEST_RATIO, SEED
from agr_forecast.evaluation import rmse_mae, time_series_cv_xgb_scores
from agr_forecast.features import (
    build_supervised_features,
    rows_with_valid_supervised_targets,
    supervised_feature_columns,
)
from agr_forecast.load_data import load_commodities_csv, split_by_time
from agr_forecast.preprocess import clip_price_outliers_iqr, fill_missing_ffill_bfill, fit_scaler_on_train

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="Maximum Likelihood optimization failed")

# Exogenous columns for ARIMAX
ARIMA_EXOG_COLS = ["temp_c", "rainfall_mm", "humidity_pct", "month", "quarter", "dayofyear"]


def prepare_frame(csv_path: str | Path) -> pd.DataFrame:
    df = load_commodities_csv(Path(csv_path))
    df = fill_missing_ffill_bfill(df)
    df = clip_price_outliers_iqr(df)
    df = build_supervised_features(df)
    return df


def _fit_optimal_arima(endog: pd.Series, exog: pd.DataFrame):
    """Find order with lowest AIC across candidates."""
    orders = [(1, 1, 1), (2, 1, 1), (1, 1, 2), (1, 0, 1), (0, 1, 1)]
    best_aic = float("inf")
    best_model = None

    for od in orders:
        try:
            m = SARIMAX(
                endog.astype(float),
                exog=exog.astype(float),
                order=od,
                seasonal_order=(0, 0, 0, 0),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = m.fit(disp=False, maxiter=120)
            if res.aic < best_aic:
                best_aic = res.aic
                best_model = res
        except Exception:
            continue

    if best_model is not None:
        return best_model

    # Safe fallback
    m = SARIMAX(
        endog.astype(float),
        exog=exog.astype(float),
        order=(1, 1, 1),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return m.fit(disp=False, maxiter=100)


def _fine_tune_xgboost(X_train: np.ndarray, y_train: np.ndarray) -> tuple[XGBRegressor, dict]:
    """Perform Time-Series Cross-Validated hyperparameter search to minimize validation RMSE."""
    candidates = [
        {
            "max_depth": 4,
            "learning_rate": 0.03,
            "n_estimators": 450,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.05,
            "reg_lambda": 1.0,
        },
        {
            "max_depth": 5,
            "learning_rate": 0.04,
            "n_estimators": 500,
            "subsample": 0.90,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.1,
            "reg_lambda": 1.2,
        },
        {
            "max_depth": 3,
            "learning_rate": 0.05,
            "n_estimators": 400,
            "subsample": 0.85,
            "colsample_bytree": 0.90,
            "reg_alpha": 0.01,
            "reg_lambda": 0.8,
        },
        {
            "max_depth": 6,
            "learning_rate": 0.02,
            "n_estimators": 550,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "reg_alpha": 0.2,
            "reg_lambda": 1.5,
        },
    ]

    tscv = TimeSeriesSplit(n_splits=3)
    best_score = float("inf")
    best_params = candidates[0]

    for p in candidates:
        fold_scores = []
        for tr_idx, val_idx in tscv.split(X_train):
            X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
            X_val, y_val = X_train[val_idx], y_train[val_idx]

            model = XGBRegressor(**p, random_state=SEED, verbosity=0)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_val)
            rmse = float(np.sqrt(np.mean((y_val - preds) ** 2)))
            fold_scores.append(rmse)

        mean_rmse = float(np.mean(fold_scores))
        if mean_rmse < best_score:
            best_score = mean_rmse
            best_params = p

    final_model = XGBRegressor(**best_params, random_state=SEED, verbosity=0)
    final_model.fit(X_train, y_train)
    return final_model, best_params


def train_all(csv_path, test_ratio: float = DEFAULT_TEST_RATIO) -> dict:
    """
    Phase 1 — Fine-tune parameters and report validation metrics on time-split holdout.
    Phase 2 — Refit fine-tuned models on full historical data.
    """
    path = Path(csv_path)
    df_full = prepare_frame(path)
    train_df, test_df = split_by_time(df_full, test_ratio=test_ratio)
    supervised_cols = supervised_feature_columns()
    commodities = sorted(df_full["commodity"].unique())
    metrics: dict[str, dict] = {}
    best_hyperparams: dict[str, dict] = {}

    # --- Phase 1: Evaluation & Hyperparameter Search ---
    for comm in commodities:
        tr = train_df[train_df["commodity"] == comm].sort_values("date")
        te = test_df[test_df["commodity"] == comm].sort_values("date")

        # ARIMAX hold-out
        try:
            if len(tr) > 120 and len(te) > 5:
                fit_a = _fit_optimal_arima(tr["price"], tr[ARIMA_EXOG_COLS])
                exc = te[ARIMA_EXOG_COLS].astype(float).values
                yhat_a = np.asarray(fit_a.get_forecast(steps=len(te), exog=exc).predicted_mean)
                ar_hold = rmse_mae(te["price"].astype(float).values, yhat_a.astype(float))
            else:
                ar_hold = {"rmse": np.nan, "mae": np.nan, "note": "insufficient_series_length"}
        except Exception as e:
            ar_hold = {"rmse": np.nan, "mae": np.nan, "error": str(e)}

        # XGBoost fine-tuning & hold-out
        tr_s = rows_with_valid_supervised_targets(tr.copy())
        te_s = rows_with_valid_supervised_targets(te.copy())
        if len(tr_s) > 150 and len(te_s) >= 10:
            scaler_m = fit_scaler_on_train(tr_s, supervised_cols)
            Xm = scaler_m.transform(tr_s[supervised_cols].astype(float))
            ym = tr_s["price"].astype(float).values

            xgb_m, chosen_params = _fine_tune_xgboost(Xm, ym)
            best_hyperparams[comm] = chosen_params

            Xte_n = scaler_m.transform(te_s[supervised_cols].astype(float))
            pred_x = xgb_m.predict(Xte_n)
            x_hold = rmse_mae(te_s["price"].values, pred_x)
        else:
            x_hold = {"rmse": np.nan, "mae": np.nan, "note": "small_supervised_window"}

        # Full time series cross-validation
        hist_s = rows_with_valid_supervised_targets(df_full[df_full["commodity"] == comm].copy())
        if len(hist_s) >= 250:
            X_raw = hist_s[supervised_cols].astype(float).values
            y_raw = hist_s["price"].astype(float).values
            cv = time_series_cv_xgb_scores(X_raw, y_raw, n_splits=min(5, max(3, len(hist_s) // 140)))
        else:
            cv = {"cv_rmse_mean": np.nan, "cv_mae_mean": np.nan, "cv_folds": 0, "note": "short_series"}

        metrics[comm] = {
            "arima_holdout": ar_hold,
            "xgb_holdout": x_hold,
            "xgboost_time_series_cv": cv,
            "best_hyperparameters": best_hyperparams.get(comm, {}),
        }

    # --- Phase 2: Production Refit on Full Sequential History ---
    for comm in commodities:
        grp = df_full[df_full["commodity"] == comm].sort_values("date")

        bundle_a = {
            "model": _fit_optimal_arima(grp["price"], grp[ARIMA_EXOG_COLS]),
            "exog_cols": ARIMA_EXOG_COLS,
        }
        save_joblib(bundle_a, "arima", comm)

        sup = rows_with_valid_supervised_targets(grp.copy())
        scaler_fin = StandardScaler()
        scaler_fin.fit(sup[supervised_cols].astype(float))
        Xf = scaler_fin.transform(sup[supervised_cols].astype(float))
        yf = sup["price"].astype(float).values

        params = best_hyperparams.get(
            comm,
            {
                "max_depth": 5,
                "learning_rate": 0.04,
                "n_estimators": 500,
                "subsample": 0.90,
                "colsample_bytree": 0.85,
                "reg_alpha": 0.1,
                "reg_lambda": 1.2,
            },
        )
        xgb_fin = XGBRegressor(**params, random_state=SEED, verbosity=0)
        xgb_fin.fit(Xf, yf)

        save_joblib(scaler_fin, "scaler_xgb", comm)
        save_joblib(xgb_fin, "xgb", comm)

    meta = {
        "commodities": commodities,
        "supervised_cols": supervised_cols,
        "arima_exog_cols": ARIMA_EXOG_COLS,
        "evaluation_metrics_holdout_cv": metrics,
        "data_path_used": str(path.resolve()),
        "production_note": "Models fine-tuned via TimeSeriesSplit and persisted with StandardScaler.",
    }
    save_metadata(meta)
    return meta
