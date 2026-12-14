"""
Advanced feature engineering for agricultural commodity price forecasting.
Includes lags, momentum, rolling volatility, cumulative weather signals, and high-resolution annual cyclical encodings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month"] = out["date"].dt.month.astype(int)
    out["quarter"] = out["date"].dt.quarter.astype(int)
    out["dayofyear"] = out["date"].dt.dayofyear.astype(int)
    return out


def add_advanced_lags_and_rollings(df: pd.DataFrame, price_col: str = "price") -> pd.DataFrame:
    """Compute multi-horizon lags, momentum, and rolling volatility per commodity."""
    out = df.sort_values(["commodity", "date"]).reset_index(drop=True)
    feats = []

    def _grp(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        p = g[price_col]

        # Price lags
        g[f"{price_col}_lag1"] = p.shift(1)
        g[f"{price_col}_lag7"] = p.shift(7)
        g[f"{price_col}_lag14"] = p.shift(14)
        g[f"{price_col}_lag30"] = p.shift(30)

        # Rolling statistics
        p_prev = p.shift(1)
        g["roll_mean_7"] = p_prev.rolling(7, min_periods=1).mean()
        g["roll_mean_30"] = p_prev.rolling(30, min_periods=1).mean()
        g["roll_std_7"] = p_prev.rolling(7, min_periods=2).std().fillna(0.0)
        g["roll_std_30"] = p_prev.rolling(30, min_periods=2).std().fillna(0.0)
        g["roll_min_7"] = p_prev.rolling(7, min_periods=1).min()
        g["roll_max_7"] = p_prev.rolling(7, min_periods=1).max()

        # Momentum & percentage rate of change
        lag7 = g[f"{price_col}_lag7"]
        g["price_momentum_7"] = ((g[f"{price_col}_lag1"] - lag7) / (lag7.replace(0, np.nan) + 1e-6)).fillna(0.0)

        # Cumulative / rolling weather impacts (affecting harvest yields)
        if "rainfall_mm" in g.columns:
            g["rain_7d_sum"] = g["rainfall_mm"].shift(1).rolling(7, min_periods=1).sum().fillna(0.0)
        else:
            g["rain_7d_sum"] = 0.0

        if "temp_c" in g.columns:
            g["temp_7d_mean"] = g["temp_c"].shift(1).rolling(7, min_periods=1).mean().fillna(g["temp_c"].median() if not g["temp_c"].empty else 25.0)
        else:
            g["temp_7d_mean"] = 25.0

        return g

    for _, grp in out.groupby("commodity", sort=False):
        feats.append(_grp(grp))
    merged = pd.concat(feats, ignore_index=True)
    return merged.sort_values(["commodity", "date"]).reset_index(drop=True)


def cyclic_calendar_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Smooth annual and seasonal cyclic encodings to capture crop sowing and harvest cycles."""
    out = df.copy()
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    out["dayofyear_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 365.25)
    out["dayofyear_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 365.25)
    return out


def supervised_feature_columns() -> list[str]:
    """Complete feature matrix columns used by fine-tuned XGBoost model."""
    base = ["temp_c", "rainfall_mm", "humidity_pct", "month", "quarter", "dayofyear"]
    price_feats = [
        "price_lag1",
        "price_lag7",
        "price_lag14",
        "price_lag30",
        "roll_mean_7",
        "roll_mean_30",
        "roll_std_7",
        "roll_std_30",
        "roll_min_7",
        "roll_max_7",
        "price_momentum_7",
    ]
    weather_feats = ["rain_7d_sum", "temp_7d_mean"]
    cyclic = ["month_sin", "month_cos", "dayofyear_sin", "dayofyear_cos"]
    return base + price_feats + weather_feats + cyclic


def build_supervised_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_calendar_features(df.copy())
    out = add_advanced_lags_and_rollings(out)
    out = cyclic_calendar_encoding(out)
    return out


def rows_with_valid_supervised_targets(df: pd.DataFrame) -> pd.DataFrame:
    cols = supervised_feature_columns()
    return df.dropna(subset=["price"] + cols).reset_index(drop=True)
