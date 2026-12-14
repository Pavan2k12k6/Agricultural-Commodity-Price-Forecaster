"""
Currency and Unit Conversion Module:
Translates global commodity futures (US cents / bushel or cwt) into
Indian Mandi prices (₹ INR per Quintal) and benchmarks against Government MSP.
"""
from __future__ import annotations

from typing import Any

# Default exchange rate (USD to INR) - can be overridden via config or API
DEFAULT_USD_INR = 86.5

# Kilograms per trading unit
# Wheat: 60 lbs / bushel = 27.2155 kg
# Maize: 56 lbs / bushel = 25.4012 kg
# Rice (Rough Rice): 100 lbs (cwt) = 45.3592 kg
KG_PER_UNIT = {
    "wheat": 27.2155,
    "maize": 25.4012,
    "rice": 45.3592,
}

# Government Minimum Support Price (MSP) in INR per Quintal (100 kg)
# Reference benchmarks for SDG 2 (Zero Hunger / Farmer Income Floor)
GOVT_MSP_INR_PER_QUINTAL = {
    "wheat": 2425.0,  # Rabi Marketing Season benchmark
    "rice": 2300.0,   # Common Paddy benchmark
    "maize": 2225.0,  # Kharif Maize benchmark
}


def futures_to_inr_quintal(
    price_cents: float,
    commodity: str,
    usd_inr_rate: float = DEFAULT_USD_INR,
) -> float:
    """
    Convert global futures price (US cents per contract unit) into INR per Quintal (100 kg).

    Formula:
        Price_USD_per_unit = price_cents / 100.0
        Units_per_Quintal = 100.0 / KG_PER_UNIT[commodity]
        Price_INR_per_Quintal = Price_USD_per_unit * Units_per_Quintal * usd_inr_rate
    """
    comm = commodity.lower().strip()
    kg_unit = KG_PER_UNIT.get(comm, 27.2155)
    units_per_quintal = 100.0 / kg_unit
    usd_per_quintal = (float(price_cents) / 100.0) * units_per_quintal
    return round(usd_per_quintal * usd_inr_rate, 2)


def inr_quintal_to_futures(
    price_inr: float,
    commodity: str,
    usd_inr_rate: float = DEFAULT_USD_INR,
) -> float:
    """Reverse conversion: INR per Quintal to US cents."""
    comm = commodity.lower().strip()
    kg_unit = KG_PER_UNIT.get(comm, 27.2155)
    units_per_quintal = 100.0 / kg_unit
    usd_per_quintal = float(price_inr) / usd_inr_rate
    price_cents = (usd_per_quintal / units_per_quintal) * 100.0
    return round(price_cents, 2)


def get_msp_benchmark(commodity: str) -> float | None:
    """Return the Government MSP (INR/Quintal) for the commodity."""
    return GOVT_MSP_INR_PER_QUINTAL.get(commodity.lower().strip())


def assess_farmer_pricing(
    price_cents: float,
    commodity: str,
    usd_inr_rate: float = DEFAULT_USD_INR,
) -> dict[str, Any]:
    """
    Provide actionable farmer advisory by assessing projected price
    against Government MSP in Indian Mandis.
    """
    comm = commodity.lower().strip()
    inr_price = futures_to_inr_quintal(price_cents, comm, usd_inr_rate)
    msp = get_msp_benchmark(comm)

    diff = inr_price - msp if msp is not None else 0.0
    pct_diff = (diff / msp) * 100.0 if msp else 0.0

    if diff >= 0:
        recommendation = "Favorable Market Window: Estimated market price exceeds Government MSP floor."
        sentiment = "positive"
    else:
        recommendation = "Below MSP Warning: Market price trades below Government MSP. Consider procurement centers or storage."
        sentiment = "warning"

    return {
        "price_usd_cents": round(price_cents, 2),
        "price_inr_quintal": inr_price,
        "msp_inr_quintal": msp,
        "premium_over_msp_inr": round(diff, 2),
        "premium_pct": round(pct_diff, 1),
        "advisory": recommendation,
        "sentiment": sentiment,
        "exchange_rate": usd_inr_rate,
    }
