from __future__ import annotations

from datetime import date, datetime, time
import math
from typing import Protocol
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


class OptionsChainAdapter(Protocol):
    """Interface for a separately authorized, normalized options-chain feed."""

    name: str
    is_authorized: bool

    def get_chain(self, underlying: str, expiry: date) -> pd.DataFrame: ...


def _normal_cdf(value: float) -> float:
    return 0.5 * (1 + math.erf(value / math.sqrt(2)))


def _normal_pdf(value: float) -> float:
    return math.exp(-0.5 * value * value) / math.sqrt(2 * math.pi)


def black_scholes(
    spot: float,
    strike: float,
    expiry_date: date,
    volatility: float,
    risk_free_rate: float,
    option_type: str,
    now: datetime | None = None,
    expiry_time: time = time(15, 30),
) -> dict[str, float]:
    if not all(math.isfinite(value) for value in (spot, strike, volatility, risk_free_rate)):
        raise ValueError("Calculator inputs must be finite numbers.")
    if spot <= 0 or strike <= 0:
        raise ValueError("Underlying and strike prices must be greater than zero.")
    if volatility <= 0 or volatility > 5:
        raise ValueError("Volatility must be greater than 0 and no more than 500%.")
    if not -1 <= risk_free_rate <= 1:
        raise ValueError("Risk-free rate must be between -100% and 100%.")
    side = option_type.upper()
    if side not in {"CE", "PE"}:
        raise ValueError("Option type must be CE or PE.")

    current = now or datetime.now(ZoneInfo("Asia/Kolkata"))
    if current.tzinfo is None:
        current = current.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
    else:
        current = current.astimezone(ZoneInfo("Asia/Kolkata"))
    expiry = datetime.combine(expiry_date, expiry_time, tzinfo=ZoneInfo("Asia/Kolkata"))
    years = (expiry - current).total_seconds() / (365.0 * 24 * 60 * 60)
    if years <= 0:
        raise ValueError("Expiry must be in the future.")
    root_time = math.sqrt(years)
    d1 = (math.log(spot / strike) + (risk_free_rate + 0.5 * volatility**2) * years) / (
        volatility * root_time
    )
    d2 = d1 - volatility * root_time
    discount = math.exp(-risk_free_rate * years)
    if side == "CE":
        price = spot * _normal_cdf(d1) - strike * discount * _normal_cdf(d2)
        delta = _normal_cdf(d1)
        theta_annual = (
            -spot * _normal_pdf(d1) * volatility / (2 * root_time)
            - risk_free_rate * strike * discount * _normal_cdf(d2)
        )
        rho_annual = strike * years * discount * _normal_cdf(d2)
    else:
        price = strike * discount * _normal_cdf(-d2) - spot * _normal_cdf(-d1)
        delta = _normal_cdf(d1) - 1
        theta_annual = (
            -spot * _normal_pdf(d1) * volatility / (2 * root_time)
            + risk_free_rate * strike * discount * _normal_cdf(-d2)
        )
        rho_annual = -strike * years * discount * _normal_cdf(-d2)

    gamma = _normal_pdf(d1) / (spot * volatility * root_time)
    vega_per_point = spot * _normal_pdf(d1) * root_time / 100
    rho_per_point = rho_annual / 100
    return {
        "theoretical_price": price,
        "delta": delta,
        "gamma": gamma,
        "theta_per_day": theta_annual / 365,
        "vega_per_1pct": vega_per_point,
        "rho_per_1pct": rho_per_point,
    }


def build_demo_chain(spot: float, strikes_each_side: int = 10) -> pd.DataFrame:
    """Create conspicuously synthetic educational values, never exchange quotes."""
    if not math.isfinite(spot) or spot <= 0:
        raise ValueError("A valid observed underlying price is required for demo calculations.")
    if not 1 <= strikes_each_side <= 30:
        raise ValueError("Strike range must be between 1 and 30.")
    step = 50
    atm = round(spot / step) * step
    rows = []
    expiry = datetime.now(ZoneInfo("Asia/Kolkata")).date() + pd.Timedelta(days=7)
    for offset in range(-strikes_each_side, strikes_each_side + 1):
        strike = atm + offset * step
        ce = black_scholes(spot, strike, expiry, 0.18, 0.06, "CE")
        pe = black_scholes(spot, strike, expiry, 0.18, 0.06, "PE")
        ce_oi = int(1000 + (strikes_each_side - abs(offset - 3)) ** 2 * 125)
        pe_oi = int(1000 + (strikes_each_side - abs(offset + 2)) ** 2 * 110)
        rows.append(
            {
                "Strike": strike,
                "Moneyness (synthetic spot)": (
                    "ATM" if strike == atm
                    else "CE ITM / PE OTM" if strike < spot
                    else "CE OTM / PE ITM"
                ),
                "CE LTP (synthetic)": round(ce["theoretical_price"], 2),
                "CE Change (synthetic)": round(math.sin(offset) * 2, 2),
                "CE Volume (unavailable)": "—",
                "CE OI (synthetic)": ce_oi,
                "CE Change OI (synthetic)": round(math.cos(offset) * 85),
                "CE IV (assumed)": 18.0,
                "CE Bid/Ask (synthetic)": "—",
                "PE Bid/Ask (synthetic)": "—",
                "PE IV (assumed)": 18.0,
                "PE Change OI (synthetic)": round(math.sin(offset + 1) * 90),
                "PE OI (synthetic)": pe_oi,
                "PE Volume (unavailable)": "—",
                "PE Change (synthetic)": round(math.cos(offset) * 2, 2),
                "PE LTP (synthetic)": round(pe["theoretical_price"], 2),
            }
        )
    return pd.DataFrame(rows)


def summarize_chain(chain: pd.DataFrame, spot: float) -> dict[str, float | int]:
    if chain.empty or spot <= 0:
        raise ValueError("A non-empty chain and positive spot price are required.")
    ce_oi_column, pe_oi_column = "CE OI (synthetic)", "PE OI (synthetic)"
    ce_total, pe_total = chain[ce_oi_column].sum(), chain[pe_oi_column].sum()
    pain = []
    for settlement in chain["Strike"]:
        calls = (chain[ce_oi_column] * (settlement - chain["Strike"]).clip(lower=0)).sum()
        puts = (chain[pe_oi_column] * (chain["Strike"] - settlement).clip(lower=0)).sum()
        pain.append((settlement, calls + puts))
    return {
        "pcr": float(pe_total / ce_total) if ce_total else float("nan"),
        "max_pain": int(min(pain, key=lambda item: item[1])[0]),
        "atm": int(chain.iloc[(chain["Strike"] - spot).abs().argmin()]["Strike"]),
        "highest_ce_oi": int(chain.loc[chain[ce_oi_column].idxmax(), "Strike"]),
        "highest_pe_oi": int(chain.loc[chain[pe_oi_column].idxmax(), "Strike"]),
    }
