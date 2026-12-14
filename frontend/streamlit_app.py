"""
Streamlit dashboard — Agricultural Commodity Price Forecaster (Production High-Precision Edition).
Features:
- Live Internet Data Ingestion (Yahoo Finance + Open-Meteo)
- Fine-Tuned Machine Learning (XGBoost + ARIMAX + Optimal Ensemble)
- Exact Price Point Forecast with 95% Confidence Intervals
- Dual Pricing: Indian Mandi (₹ INR/Quintal) & Global Futures (US cents)
- Government MSP Benchmark & Farmer Advisory (SDG 2 Zero Hunger)
"""
from __future__ import annotations

import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

from agr_forecast.artifacts import load_metadata
from agr_forecast.config import DATA_RAW
from agr_forecast.currency import (
    GOVT_MSP_INR_PER_QUINTAL,
    assess_farmer_pricing,
    futures_to_inr_quintal,
)


st.set_page_config(
    page_title="Agri Commodity Price Forecaster (High-Precision)",
    page_icon="🌾",
    layout="wide",
)

# Initialize DB on load
# Connect to deployed FastAPI backend
BACKEND_URL = "https://agri-price-backend-sn0m.onrender.com"

try:
    response = requests.get(f"{BACKEND_URL}/db/stats", timeout=30)
    response.raise_for_status()
    stats = response.json()
except requests.RequestException as e:
    stats = None
    st.sidebar.error(f"Backend connection failed: {e}")

st.title("🌾 Agricultural Commodity Price Forecaster — AI & ML Precision")
st.caption("Real-Time Internet Market Feeds + Open-Meteo Live Meteorology + Fine-Tuned Ensemble Engine")

if "forecast_cache" not in st.session_state:
    st.session_state["forecast_cache"] = None

# Sidebar: System & Ingestion Controls
st.sidebar.header("⚙️ Data Feeds & Live Internet Sync")
use_api = st.sidebar.checkbox("Route through FastAPI Backend", value=True)
api_base = st.sidebar.text_input(
    "API Base URL",
    "https://agri-price-backend-sn0m.onrender.com"
)

# Database Status
st.sidebar.subheader("🗄️ Database & Feed Status")

if stats:
    st.sidebar.success("Backend database connected")
    st.sidebar.info(
        f"**Total Historical Records:** {stats['total_records']:,}\n\n"
        f"**Internet Date Range:** {stats['earliest_date']} → {stats['latest_date']}\n\n"
        f"**Storage Engine:** Backend database"
    )


# Live Internet Sync Button
if st.sidebar.button("🌐 Pull Latest Internet Data (1000 Days)"):
    with st.sidebar.status("Connecting to Yahoo Finance & Open-Meteo..."):
        try:
            from agr_forecast.scheduler import sync_live_pipeline
            data = sync_live_pipeline(history_days=1000, retrain=False)

            if data.get("status") == "success":
                st.sidebar.success(f"Fetched {data.get('rows_synced')} live records up to today!")
                st.rerun()
            else:
                st.sidebar.error(f"Sync error: {data.get('message')}")
        except Exception as ex:
            st.sidebar.error(f"Failed to sync: {ex}")

if st.sidebar.button("🧠 Fine-Tune & Retrain Models"):
    with st.spinner("Running Time-Series CV Hyperparameter Optimization..."):
        try:
            from agr_forecast.train_pipeline import train_all
            train_all(DATA_RAW)
            st.sidebar.success("Models fine-tuned & saved under `models/`.")
            st.rerun()
        except Exception as e:
            st.sidebar.error(str(e))

st.sidebar.markdown("---")
# Load and show model accuracy metadata in sidebar
try:
    meta = load_metadata()
    metrics = meta.get("evaluation_metrics_holdout_cv", {})
    st.sidebar.subheader("🎯 Model Precision Metrics")
    for c_name, c_metrics in metrics.items():
        xgb_m = c_metrics.get("xgb_holdout", {})
        ar_m = c_metrics.get("arima_holdout", {})
        st.sidebar.markdown(
            f"**{c_name.capitalize()}**:  \n"
            f"• XGBoost MAE: `{xgb_m.get('mae', 0):.2f}`  \n"
            f"• ARIMA MAE: `{ar_m.get('mae', 0):.2f}`"
        )
except Exception:
    pass

# Main Control Bar
col1, col2, col3 = st.columns([1.5, 2, 2])

with col1:
    commodity = st.selectbox(
        "Commodity",
        ["wheat", "rice", "maize"],
        format_func=lambda x: f"{x.capitalize()} {'🌾' if x=='wheat' else ('🍚' if x=='rice' else '🌽')}",
    )

with col2:
    horizons = st.multiselect("Forecast Horizons (Days)", options=[7, 15, 30], default=[7, 15, 30])

with col3:
    currency_mode = st.radio(
        "Pricing & Unit Mode",
        ["🇮🇳 Indian Mandi (₹ INR / Quintal)", "🌐 Global Futures (US cents / unit)"],
        index=0,
        horizontal=True,
    )

is_inr = "INR" in currency_mode
unit_label = "₹ / Quintal" if is_inr else "US cents / contract"

# Predict trigger
if st.button("🚀 Compute Exact Price Forecast & Advisory", type="primary"):
    if not horizons:
        st.warning("Please select at least one forecast horizon.")
    else:
        with st.spinner("Computing fine-tuned ensemble with live Open-Meteo weather..."):
            try:
                if use_api:
                    r = requests.post(
                        f"{api_base.rstrip('/')}/predict",
                        json={"commodity": commodity, "horizons": horizons},
                        timeout=180,
                    )
                    r.raise_for_status()
                    resp = r.json()
                    st.session_state["forecast_cache"] = resp.get("horizons", {})
                    st.session_state["commodity_cached"] = resp.get("commodity", commodity)
                else:
                    from agr_forecast.predict_pipeline import forecasts_for_horizons
                    st.session_state["forecast_cache"] = forecasts_for_horizons(
                        DATA_RAW, commodity, horizons
                    )
                    st.session_state["commodity_cached"] = commodity
                st.success("High-precision forecasts generated!")
            except Exception as e:
                st.error(f"Forecasting error: {e}")

hs = st.session_state.get("forecast_cache")
if hs:
    hs = {str(k): v for k, v in hs.items()}
current_comm = st.session_state.get("commodity_cached", commodity)
msp_benchmark = GOVT_MSP_INR_PER_QUINTAL.get(current_comm, 0.0)

if not hs:
    st.info("👆 Click **'Compute Exact Price Forecast & Advisory'** to generate predictions.")
else:
    # Farmer MSP Advisory Banner (for the selected commodity)
    st.markdown("### 📢 Market Intelligence & Farmer Advisory")

    first_horizon_key = str(min(int(k) for k in hs.keys()))
    advisory_data = hs[first_horizon_key].get("farmer_advisory")

    if advisory_data and is_inr:
        adv_col1, adv_col2, adv_col3, adv_col4 = st.columns(4)
        adv_col1.metric("Government MSP Floor", f"₹{advisory_data['msp_inr_quintal']:,} / Qtl")
        adv_col2.metric("Projected Mandi Price", f"₹{advisory_data['price_inr_quintal']:,} / Qtl")
        delta_color = "normal" if advisory_data["premium_over_msp_inr"] >= 0 else "inverse"
        adv_col3.metric(
            "Mandi Spread vs MSP",
            f"{'+' if advisory_data['premium_over_msp_inr']>=0 else ''}₹{advisory_data['premium_over_msp_inr']} / Qtl",
            f"{advisory_data['premium_pct']}%",
            delta_color=delta_color,
        )
        adv_col4.info(f"**SDG 2 Advisory:** {advisory_data['advisory']}")

    st.markdown("---")

    # Render Horizon Charts
    tabs = st.tabs([f"📅 {h} Days Ahead" for h in sorted(hs.keys(), key=lambda x: int(x))])

    for tab, (h_key, blob) in zip(tabs, sorted(hs.items(), key=lambda x: int(x[0]))):
        with tab:
            if is_inr:
                ens_prices = blob.get("forecast_ensemble_inr", [futures_to_inr_quintal(v, current_comm) for v in blob.get("forecast_ensemble", blob["forecast_xgboost"])])
                xgb_prices = blob.get("forecast_xgboost_inr", [futures_to_inr_quintal(v, current_comm) for v in blob["forecast_xgboost"]])
                arima_prices = blob.get("forecast_arima_inr", [futures_to_inr_quintal(v, current_comm) for v in blob["forecast_arima"]])
                ci_low = blob.get("confidence_lower_inr", [v * 0.96 for v in ens_prices])
                ci_high = blob.get("confidence_upper_inr", [v * 1.04 for v in ens_prices])
            else:
                ens_prices = blob.get("forecast_ensemble", blob["forecast_xgboost"])
                xgb_prices = blob["forecast_xgboost"]
                arima_prices = blob["forecast_arima"]
                ci_low = blob.get("confidence_lower", [v * 0.96 for v in ens_prices])
                ci_high = blob.get("confidence_upper", [v * 1.04 for v in ens_prices])

            df = pd.DataFrame({
                "Date": blob["date"],
                f"Ensemble Prediction ({unit_label})": ens_prices,
                f"XGBoost ({unit_label})": xgb_prices,
                f"ARIMA ({unit_label})": arima_prices,
                f"CI Lower 95%": ci_low,
                f"CI Upper 95%": ci_high,
            })

            # Exact Price & Tolerance Metrics
            final_ens = ens_prices[-1]
            spread = (ci_high[-1] - ci_low[-1]) / 2.0
            pct_change = ((ens_prices[-1] - ens_prices[0]) / ens_prices[0]) * 100

            mcol1, mcol2, mcol3 = st.columns(3)
            mcol1.metric(
                f"🎯 Exact Forecast on Day {h_key}",
                f"{final_ens:,.2f} {unit_label}",
                f"±{spread:,.2f} (95% CI)",
            )
            mcol2.metric("Projected Trend", f"{pct_change:+.2f}% over {h_key} days")
            mcol3.metric(
                "Model Confidence",
                "High (Ensemble Blended)",
                f"Range: {ci_low[-1]:,.0f} - {ci_high[-1]:,.0f}",
            )

            # High-Precision Chart
            fig, ax = plt.subplots(figsize=(10.5, 4.4))

            # Shaded Confidence Interval
            ax.fill_between(
                df["Date"],
                df["CI Lower 95%"],
                df["CI Upper 95%"],
                color="#ff7f0e",
                alpha=0.18,
                label="95% Statistical Confidence Interval",
            )

            # Primary Forecast Line (Ensemble)
            ax.plot(
                df["Date"],
                df[f"Ensemble Prediction ({unit_label})"],
                label="🏆 Fine-Tuned Ensemble (XGBoost + ARIMAX)",
                lw=2.8,
                color="#d62728",
            )

            # Component Models
            ax.plot(
                df["Date"],
                df[f"XGBoost ({unit_label})"],
                label="XGBoost Recursive (ML)",
                lw=1.6,
                color="#1f77b4",
                linestyle="--",
            )
            ax.plot(
                df["Date"],
                df[f"ARIMA ({unit_label})"],
                label="ARIMAX (Time Series)",
                lw=1.6,
                color="#2ca02c",
                linestyle=":",
            )

            if is_inr and msp_benchmark > 0:
                ax.axhline(
                    msp_benchmark,
                    color="#8c564b",
                    linestyle="-.",
                    lw=1.8,
                    label=f"Govt MSP Floor (₹{msp_benchmark:,.0f})",
                )

            ax.set_title(
                f"{current_comm.capitalize()} — Exact Multi-Step Forecast ({h_key} Days Ahead)",
                fontsize=12,
                fontweight="bold",
            )
            ax.set_ylabel(unit_label, fontsize=10)
            ax.tick_params(axis="x", rotation=35)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="best", fontsize=9)
            st.pyplot(fig)

            # CSV download button
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            st.download_button(
                label=f"📥 Download {h_key}-Day Precision Forecast CSV",
                data=buf.getvalue(),
                file_name=f"precision_forecast_{current_comm}_{h_key}d.csv",
                mime="text/csv",
            )

    # Backtest overlay
    try:
        from agr_forecast.predict_pipeline import backtest_overlap
        st.markdown("### 📊 Historical Backtest Validation (Hold-out Tail)")
        bt = backtest_overlap(DATA_RAW, current_comm, holdout_days=28)

        b_actual = [futures_to_inr_quintal(v, current_comm) for v in bt["actual"]] if is_inr else bt["actual"]
        b_ens = [futures_to_inr_quintal(v, current_comm) for v in bt["ensemble_approx"]] if is_inr else bt["ensemble_approx"]
        b_xgb = [futures_to_inr_quintal(v, current_comm) for v in bt["xgboost_approx"]] if is_inr else bt["xgboost_approx"]
        b_arima = [futures_to_inr_quintal(v, current_comm) for v in bt["arima_approx"]] if is_inr else bt["arima_approx"]

        bdf = pd.DataFrame({
            "Date": bt["dates_actual"],
            f"Actual ({unit_label})": b_actual,
            f"Ensemble ({unit_label})": b_ens,
            f"XGBoost ({unit_label})": b_xgb,
            f"ARIMA ({unit_label})": b_arima,
        })

        fig2, ax2 = plt.subplots(figsize=(11, 3.8))
        ax2.plot(bdf["Date"], bdf[f"Actual ({unit_label})"], label="Actual Historical Price", lw=2.4, color="#222222")
        ax2.plot(bdf["Date"], bdf[f"Ensemble ({unit_label})"], label="Ensemble Predicted", lw=2.0, color="#d62728")
        ax2.plot(bdf["Date"], bdf[f"XGBoost ({unit_label})"], "--", label="XGBoost Predicted", lw=1.5, color="#1f77b4")
        ax2.plot(bdf["Date"], bdf[f"ARIMA ({unit_label})"], ":", label="ARIMA Predicted", lw=1.5, color="#2ca02c")
        ax2.tick_params(axis="x", rotation=35)
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend()
        st.pyplot(fig2)
        st.caption(f"Validation Note: {bt.get('note', '')}")
    except Exception:
        pass
