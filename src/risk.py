"""
Risk-management math.

All figures derive from the model's predicted 5-day daily sigma
(Prediction.predicted_vol_daily) — NOT from a historical rolling
standard deviation. This matches the backtest in notebook §12 and
keeps the dashboard's risk picture consistent with what the model
has actually learned to forecast.

The stop-loss distance formula
    sl_dist = entry * (exp(2 * sigma_daily) - 1)
is a direct port of the backtest (cell 27): a 2-sigma move on a
daily log-return scale, converted to price units. R:R ratio is
configurable; default 1.5 matches the backtest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_RISK_REWARD_RATIO, RISK_BANDS_ANNUAL


@dataclass
class RiskPlan:
    """Fully computed risk plan for one signal, ready to render."""
    signal: str                   # "LONG" | "SHORT" | "WAIT"
    entry_price: float            # spot
    stop_loss_price: float | None
    take_profit_price: float | None
    sl_distance_pips: float       # positive number; direction baked into signal
    tp_distance_pips: float
    risk_reward: float            # same as input, echoed for display
    risk_level: str               # LOW / MODERATE / HIGH / EXTREME
    annualised_vol_pct: float     # for display + band lookup

    @property
    def tradeable(self) -> bool:
        return self.signal in ("LONG", "SHORT")


def classify_risk(annualised_vol: float) -> str:
    """Map annualised volatility (as a fraction, e.g. 0.12 = 12%) to a
    qualitative band. Used for the risk badge in the UI.
    """
    for label, (lo, hi) in RISK_BANDS_ANNUAL.items():
        if lo <= annualised_vol < hi:
            return label
    return "EXTREME"


def plan_trade(
    signal: str,
    spot: float,
    predicted_vol_daily: float,
    risk_reward: float = DEFAULT_RISK_REWARD_RATIO,
) -> RiskPlan:
    """Compute stop-loss and take-profit from a model signal + predicted sigma.

    Parameters
    ----------
    signal
        "LONG", "SHORT", or "WAIT". For WAIT the plan is still returned
        but with None price levels — the UI uses this to render a
        "no trade" card with the underlying vol numbers for context.
    spot
        Current price (entry assumption). For EUR/USD this is typically
        ~1.00-1.20.
    predicted_vol_daily
        Model-predicted daily sigma of log-returns. Comes from
        Prediction.predicted_vol_daily. Must be ≥ 0.
    risk_reward
        TP distance as a multiple of SL distance. 1.5 matches the
        notebook's BACKTEST_CONFIG["R_R_RATIO"].

    Notes
    -----
    The 2-sigma coefficient is the same one the backtest uses. Reducing
    it would tighten stops and increase stop-outs; increasing it would
    loosen stops and reduce frequency. It is deliberately not exposed
    as a dashboard slider to keep the risk picture comparable to the
    backtest results cited in the viva.
    """
    if predicted_vol_daily < 0:
        raise ValueError(f"predicted_vol_daily must be >= 0, got {predicted_vol_daily}")
    if spot <= 0:
        raise ValueError(f"spot must be > 0, got {spot}")

    ann_vol = predicted_vol_daily * math.sqrt(252)
    risk_level = classify_risk(ann_vol)

    # Backtest-identical: 2-sigma move in log-return space -> price distance.
    sl_distance = spot * (math.exp(2 * predicted_vol_daily) - 1.0)
    # Floor so we don't return absurd sub-pip stops on very low-vol days.
    sl_distance = max(sl_distance, spot * 0.0005)   # 5 pip minimum
    tp_distance = sl_distance * risk_reward

    sl_pips = sl_distance * 10_000
    tp_pips = tp_distance * 10_000

    if signal == "LONG":
        sl_price = spot - sl_distance
        tp_price = spot + tp_distance
    elif signal == "SHORT":
        sl_price = spot + sl_distance
        tp_price = spot - tp_distance
    else:  # WAIT
        sl_price = None
        tp_price = None

    return RiskPlan(
        signal=signal,
        entry_price=spot,
        stop_loss_price=sl_price,
        take_profit_price=tp_price,
        sl_distance_pips=sl_pips,
        tp_distance_pips=tp_pips,
        risk_reward=risk_reward,
        risk_level=risk_level,
        annualised_vol_pct=ann_vol * 100,
    )
