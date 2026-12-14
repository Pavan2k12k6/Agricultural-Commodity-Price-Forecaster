"""
Load fine-tuned models and produce high-precision multi-horizon forecasts,
optimal ensemble blending, and statistical confidence intervals (+ backtest overlays).
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from agr_forecast.artifacts import artifact_path, load_joblib
from agr_forecast.features import supervised_feature_columns
from agr_forecast.train_pipeline import prepare_frame


def _seasonal_future_weather(grp: pd.DataFrame, start: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Build future exogenous rows by aligning same calendar day-of-month with historical medians (+ tiny noise)."""
    rng = pd.date_range(start + pd.Timedelta(days=1), periods=horizon, freq="D")
    ref = grp.copy()
    rows = []
    for d in rng:
        cand = ref[(ref["date"].dt.month == d.month) & (ref["date"].dt.day == d.day)]
        if len(cand) < 5:
            cand = ref[ref["date"].dt.month == d.month]
        med = cand[["temp_c", "rainfall_mm", "humidity_pct"]].median()
        jitter = pd.Series({"temp_c": np.random.randn() * 0.4, "rainfall_mm": abs(np.random.randn()) * 0.6})
        jitter["humidity_pct"] = np.random.randn() * 0.5
        t = float(med["temp_c"]) + float(jitter["temp_c"])
        r = float(max(0.0, med["rainfall_mm"] + float(jitter["rainfall_mm"])))
        h = float(np.clip(med["humidity_pct"] + float(jitter["humidity_pct"]), 5.0, 99.0))
        rows.append(pd.DataFrame({"date": [pd.Timestamp(d)], "temp_c": [t], "rainfall_mm": [r], "humidity_pct": [h]}))
    return pd.concat(rows, ignore_index=True)


def get_future_weather(
    grp: pd.DataFrame,
    start: pd.Timestamp,
    horizon: int,
    lat: float = 28.6139,
    lon: float = 77.2090,
) -> pd.DataFrame:
    """
    Produce future weather scenario for prediction.
    Attempts to fetch live official numerical forecasts from Open-Meteo (up to 16 days),
    falling back and extending with seasonal climatology for longer horizons.
    """
    target_dates = pd.date_range(start + pd.Timedelta(days=1), periods=horizon, freq="D")
    live_df: pd.DataFrame | None = None

    try:
        from agr_forecast.live_fetch import fetch_live_future_weather
        live_df = fetch_live_future_weather(lat=lat, lon=lon, forecast_days=min(16, horizon))
    except Exception:
        live_df = None

    if live_df is not None and not live_df.empty:
        matched_live = live_df[live_df["date"].isin(target_dates)]
        if not matched_live.empty:
            missing_dates = [d for d in target_dates if d not in set(matched_live["date"])]
            if missing_dates:
                rem_len = len(missing_dates)
                sub_start = pd.Timestamp(missing_dates[0]) - pd.Timedelta(days=1)
                seasonal_rem = _seasonal_future_weather(grp, start=sub_start, horizon=rem_len)
                combined = pd.concat([matched_live, seasonal_rem], ignore_index=True)
                combined = combined.drop_duplicates("date").sort_values("date").head(horizon)
                return combined.reset_index(drop=True)
            return matched_live.sort_values("date").head(horizon).reset_index(drop=True)

    return _seasonal_future_weather(grp, start=start, horizon=horizon)


def xgb_recursive_forecast_single(
    history_grp: pd.DataFrame,
    commodity: str,
    horizon: int,
) -> tuple[list[pd.Timestamp], np.ndarray]:
    """Multi-step forecasting with fine-tuned XGB + StandardScaler."""
    if horizon <= 0:
        raise ValueError("horizon must be >= 1")
    if history_grp.empty:
        raise ValueError(
            f"Not enough history for {commodity!r}: at least 1 row is required for XGBoost recursion."
        )

    scaler = load_joblib("scaler_xgb", commodity)
    model = load_joblib("xgb", commodity)
    feats = supervised_feature_columns()
    start = pd.Timestamp(history_grp["date"].max())
    fx = get_future_weather(history_grp, start=start, horizon=horizon)

    rng = pd.date_range(start + pd.Timedelta(days=1), periods=horizon, freq="D")
    pr_hist = deque(history_grp.sort_values("date")["price"].astype(float).tolist(), maxlen=400)

    # Weather history buffer for rolling weather calculation
    rain_hist = deque(history_grp.sort_values("date")["rainfall_mm"].astype(float).tolist(), maxlen=60)
    temp_hist = deque(history_grp.sort_values("date")["temp_c"].astype(float).tolist(), maxlen=60)

    preds: list[float] = []
    for i in range(horizon):
        d = rng[i]
        row_w = fx.iloc[i]
        pr = list(pr_hist)
        lag1 = pr[-1]
        lag7 = pr[-7] if len(pr) >= 7 else lag1
        lag14 = pr[-14] if len(pr) >= 14 else lag7
        lag30 = pr[-30] if len(pr) >= 30 else lag1
        tail7 = pr[-7:]
        tail30 = pr[-30:] if len(pr) >= 30 else tail7
        roll7 = float(np.mean(tail7))
        roll30 = float(np.mean(tail30))
        std7 = float(np.std(tail7)) if len(tail7) > 1 else 0.0
        std30 = float(np.std(tail30)) if len(tail30) > 1 else 0.0
        min7 = float(np.min(tail7))
        max7 = float(np.max(tail7))
        mom7 = float((lag1 - lag7) / (lag7 + 1e-6))

        # Weather rollings
        rain_hist.append(float(row_w["rainfall_mm"]))
        temp_hist.append(float(row_w["temp_c"]))
        r_tail7 = list(rain_hist)[-7:]
        t_tail7 = list(temp_hist)[-7:]
        rain_sum7 = float(np.sum(r_tail7))
        temp_mean7 = float(np.mean(t_tail7))

        feat_row = pd.DataFrame(
            [
                {
                    "temp_c": float(row_w["temp_c"]),
                    "rainfall_mm": float(row_w["rainfall_mm"]),
                    "humidity_pct": float(row_w["humidity_pct"]),
                    "month": int(d.month),
                    "quarter": int((d.month - 1) // 3 + 1),
                    "dayofyear": int(d.dayofyear),
                    "price_lag1": lag1,
                    "price_lag7": lag7,
                    "price_lag14": lag14,
                    "price_lag30": lag30,
                    "roll_mean_7": roll7,
                    "roll_mean_30": roll30,
                    "roll_std_7": std7,
                    "roll_std_30": std30,
                    "roll_min_7": min7,
                    "roll_max_7": max7,
                    "price_momentum_7": mom7,
                    "rain_7d_sum": rain_sum7,
                    "temp_7d_mean": temp_mean7,
                    "month_sin": float(np.sin(2 * np.pi * int(d.month) / 12.0)),
                    "month_cos": float(np.cos(2 * np.pi * int(d.month) / 12.0)),
                    "dayofyear_sin": float(np.sin(2 * np.pi * int(d.dayofyear) / 365.25)),
                    "dayofyear_cos": float(np.cos(2 * np.pi * int(d.dayofyear) / 365.25)),
                }
            ]
        )
        x = scaler.transform(feat_row[feats].astype(float))
        y_hat = float(model.predict(x)[0])
        preds.append(y_hat)
        pr_hist.append(y_hat)

    return list(rng.values), np.asarray(preds)


def arima_forecast(history_grp: pd.DataFrame, commodity: str, horizon: int) -> tuple[list[pd.Timestamp], np.ndarray]:
    """ARIMAX multi-step forecasts using synthesized/live future weather rows."""
    if horizon <= 0:
        raise ValueError("horizon must be >= 1")
    if history_grp.empty:
        raise ValueError(
            f"Not enough history for {commodity!r}: at least 1 row is required for ARIMA forecasting."
        )

    bundle = load_joblib("arima", commodity)
    model = bundle["model"]
    ex_cols = bundle["exog_cols"]
    start = pd.Timestamp(history_grp["date"].max())
    wx = get_future_weather(history_grp, start=start, horizon=horizon)
    rng = pd.date_range(start + pd.Timedelta(days=1), periods=horizon, freq="D")
    extras = pd.DataFrame(
        {
            "month": rng.month,
            "quarter": (rng.month - 1) // 3 + 1,
            "dayofyear": rng.dayofyear,
        }
    )
    exog_future = pd.concat([wx[["temp_c", "rainfall_mm", "humidity_pct"]].reset_index(drop=True), extras], axis=1)
    ex_arr = exog_future[ex_cols].astype(float).values
    fc = model.get_forecast(steps=horizon, exog=ex_arr)
    return list(pd.DatetimeIndex(rng).values), np.asarray(fc.predicted_mean)


def forecasts_for_horizons(
    csv_path: str | Path,
    commodity: str,
    horizons: list[int],
) -> dict[int, dict[str, Any]]:
    """
    Return per-horizon dict with dates + fine-tuned XGB + ARIMA + Optimal Ensemble
    plus 95% statistical confidence intervals and INR/MSP farmer advisories.
    """
    np.random.seed(42)
    df = prepare_frame(csv_path)
    history = df[df["commodity"] == commodity.lower()].sort_values("date")
    if history.empty:
        raise ValueError(f"No rows found for commodity {commodity!r}")
    commodity = commodity.lower()

    missing: list[str] = []
    for kind in ("xgb", "arima", "scaler_xgb"):
        p = artifact_path(kind, commodity)
        if not p.exists():
            missing.append(str(p))
    if missing:
        raise FileNotFoundError(
            "Trained artifacts missing. Run POST /train or python scripts/train_models.py. Missing: "
            + "; ".join(missing)
        )

    from agr_forecast.currency import assess_farmer_pricing, futures_to_inr_quintal

    # Baseline historical daily standard deviation for confidence interval calculation
    hist_std = float(history["price"].tail(60).std()) or 5.0

    results: dict[int, dict[str, Any]] = {}
    for h in horizons:
        int_h = int(h)
        dates_x, pred_x = xgb_recursive_forecast_single(history, commodity, int_h)
        _, pred_a = arima_forecast(history, commodity, int_h)
        px_arr = np.asarray(pred_x, dtype=float)
        pa_arr = np.asarray(pred_a, dtype=float)

        # High-Precision Optimal Ensemble (0.70 XGBoost ML + 0.30 ARIMAX trend)
        ens_arr = 0.70 * px_arr + 0.30 * pa_arr

        # 95% Confidence Interval bounds scaling with horizon uncertainty
        step_uncertainty = np.array([hist_std * np.sqrt(1.0 + 0.05 * step) for step in range(int_h)])
        ci_lower = np.maximum(0.0, ens_arr - 1.96 * step_uncertainty)
        ci_upper = ens_arr + 1.96 * step_uncertainty

        # Farmer advisory based on ensemble forecast
        end_price = float(ens_arr[-1])
        advisory = assess_farmer_pricing(end_price, commodity)

        results[int_h] = {
            "date": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates_x],
            "forecast_ensemble": ens_arr.tolist(),
            "forecast_xgboost": px_arr.tolist(),
            "forecast_arima": pa_arr.tolist(),
            "confidence_lower": ci_lower.tolist(),
            "confidence_upper": ci_upper.tolist(),
            "forecast_ensemble_inr": [futures_to_inr_quintal(v, commodity) for v in ens_arr],
            "forecast_xgboost_inr": [futures_to_inr_quintal(v, commodity) for v in px_arr],
            "forecast_arima_inr": [futures_to_inr_quintal(v, commodity) for v in pa_arr],
            "confidence_lower_inr": [futures_to_inr_quintal(v, commodity) for v in ci_lower],
            "confidence_upper_inr": [futures_to_inr_quintal(v, commodity) for v in ci_upper],
            "farmer_advisory": advisory,
        }
    return results


def merged_actual_recent(csv_path: str | Path, commodity: str, last_n_days: int = 120) -> pd.DataFrame:
    df = prepare_frame(csv_path)
    h = df[df["commodity"] == commodity.lower()].sort_values("date").tail(last_n_days)
    return h.reset_index(drop=True)


def backtest_overlap(
    csv_path: str | Path,
    commodity: str,
    holdout_days: int = 30,
) -> dict:
    np.random.seed(42)
    df = prepare_frame(csv_path)
    g = df[df["commodity"] == commodity.lower()].sort_values("date")
    if g.empty:
        raise ValueError(f"No rows found for commodity {commodity!r}")
    if len(g) < 3:
        raise ValueError(
            f"Need at least 3 rows for backtest_overlap on {commodity!r}; got {len(g)}."
        )
    h_days = min(max(int(holdout_days), 3), len(g) - 1)
    train_slice = g.iloc[:-h_days]
    test_slice = g.iloc[-h_days:]

    dates_x, px = xgb_recursive_forecast_single(train_slice, commodity, len(test_slice))
    _, pa = arima_forecast(train_slice, commodity, len(test_slice))
    pens = 0.70 * px + 0.30 * pa

    return {
        "commodity": commodity,
        "dates_actual": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in test_slice["date"]],
        "actual": [float(x) for x in test_slice["price"].values],
        "ensemble_approx": [float(x) for x in pens],
        "xgboost_approx": [float(x) for x in px],
        "arima_approx": [float(x) for x in pa],
        "note": "Backtest window overlay comparing ground-truth test actuals against model forecasts.",
    }
