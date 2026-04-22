"""
Data loading and feature engineering.

Two responsibilities:
    1. load_ohlcv_from_csv() — read the MT5 tab-separated daily CSV.
    2. engineer_features()    — compute the 19 technical indicators that
       are the graph nodes. **Copy-pasted verbatim from v3 notebook §3.**

The CSV load is a near-verbatim port of notebook cell 6. Any drift in
engineer_features vs the training-time implementation silently corrupts
inference — the model will receive data drawn from a distribution it
wasn't trained on, and predictions will be wrong without any visible
error. Do not edit without also re-running the training script.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import ta

from .config import CSV_PATH, MIN_BARS_REQUIRED, MT5_REQUIRED_COLS


# =============================================================================
# CSV LOADING — MT5 tab-separated export
# =============================================================================

class DataFetchError(RuntimeError):
    """Raised when the CSV is missing, malformed, or has insufficient bars."""


def load_ohlcv_from_csv(csv_path: Path | str = CSV_PATH) -> pd.DataFrame:
    """Load the MT5-exported daily CSV.

    The MT5 format is tab-separated with angle-bracketed column headers:
        <DATE>\\t<TIME>\\t<OPEN>\\t<HIGH>\\t<LOW>\\t<CLOSE>\\t<TICKVOL>\\t<VOL>\\t<SPREAD>

    This function mirrors the v3 notebook's cell 6 loading logic
    verbatim so that training and inference see identical dataframes.

    Returns a DataFrame indexed by datetime with lowercase columns:
        open, high, low, close, volume

    Raises DataFetchError with a human-readable message on any failure.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise DataFetchError(
            f"CSV not found at {csv_path}. Drop your MT5-exported daily "
            f"EUR/USD CSV at this path (tab-separated, angle-bracketed "
            f"column headers as MT5 exports natively)."
        )
    if csv_path.stat().st_size == 0:
        raise DataFetchError(f"CSV at {csv_path} is empty.")

    try:
        df = pd.read_csv(csv_path, sep="\t")
    except Exception as exc:
        raise DataFetchError(f"Failed to parse CSV at {csv_path}: {exc}") from exc

    # Strip the MT5 angle brackets from column headers.
    df.columns = df.columns.str.replace("<", "", regex=False) \
                           .str.replace(">", "", regex=False)

    # Sanity-check required columns up front — better to fail fast with
    # a clear error than to let a rename silently drop columns.
    present = set(df.columns)
    missing = MT5_REQUIRED_COLS - present
    if missing:
        raise DataFetchError(
            f"CSV at {csv_path} is missing required columns: {sorted(missing)}. "
            f"Got: {sorted(present)}. Expected MT5 tab-separated format."
        )

    rename_map = {
        "DATE": "date", "TIME": "time", "OPEN": "open", "HIGH": "high",
        "LOW": "low", "CLOSE": "close", "TICKVOL": "volume",
        "VOL": "real_volume", "SPREAD": "spread",
    }
    df = df.rename(columns={c: rename_map[c] for c in df.columns if c in rename_map})

    # Build datetime index
    if "date" in df.columns and "time" in df.columns:
        df["datetime"] = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str)
        )
    elif "date" in df.columns:
        df["datetime"] = pd.to_datetime(df["date"])
    else:
        raise DataFetchError("CSV has no date column after renaming")

    df = df.sort_values("datetime").set_index("datetime")
    for col in ["real_volume", "spread", "date", "time"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    if "volume" not in df.columns:
        df["volume"] = 0.0

    df = df[["open", "high", "low", "close", "volume"]].copy()
    df = df.dropna(subset=["open", "high", "low", "close"])

    if len(df) < MIN_BARS_REQUIRED:
        raise DataFetchError(
            f"CSV contains only {len(df)} bars after cleaning; need "
            f"≥{MIN_BARS_REQUIRED} for feature + graph computation."
        )
    return df


# =============================================================================
# FEATURE ENGINEERING — verbatim from notebook cell 8
# =============================================================================
# ABLATION_CONFIG toggles the optional features. In the v3 training run ALL
# optional features were ON, giving the 19-node graph. If the metadata.json
# from your trained model has a different feature set, that metadata wins —
# this config is only used when instantiating a fresh feature pipeline without
# metadata (e.g., the very first run before artifacts exist).
ABLATION_CONFIG = {
    "stoch": True, "roc": True, "cci": True, "ema_slope": True, "gk_vol": True,
}

BASE_FEATURES = [
    "rsi_14", "macd", "macd_signal", "macd_hist", "ema_20",
    "bb_width", "atr_14", "log_return", "rolling_vol_14", "momentum_5",
    "rsi_momentum", "macd_momentum", "price_ema_dist",
]

OPTIONAL_FEATURES = {
    "stoch":     ["stoch_k", "stoch_d"],
    "roc":       ["roc_10"],
    "cci":       ["cci_20"],
    "ema_slope": ["ema_slope_20"],
    "gk_vol":    ["gk_vol"],
}


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Compute the 19 technical indicators used as GAT graph nodes.

    VERBATIM copy from v3 notebook cell 8. Must not be edited
    independently of the notebook.
    """
    d = data.copy()
    d["rsi_14"] = ta.momentum.rsi(d["close"], window=14)
    macd = ta.trend.MACD(d["close"])
    d["macd"], d["macd_signal"], d["macd_hist"] = macd.macd(), macd.macd_signal(), macd.macd_diff()
    d["ema_20"] = ta.trend.ema_indicator(d["close"], window=20)
    bb = ta.volatility.BollingerBands(d["close"], window=20)
    d["bb_width"] = (bb.bollinger_hband() - bb.bollinger_lband()) / d["close"]
    d["atr_14"] = ta.volatility.AverageTrueRange(
        d["high"], d["low"], d["close"], window=14
    ).average_true_range()
    d["log_return"] = np.log(d["close"] / d["close"].shift(1))
    d["rolling_vol_14"] = d["log_return"].rolling(14).std()
    d["momentum_5"] = d["close"] / d["close"].shift(5) - 1
    d["rsi_momentum"] = d["rsi_14"].diff()
    d["macd_momentum"] = d["macd"].diff()
    d["price_ema_dist"] = (d["close"] - d["ema_20"]) / d["ema_20"]
    if ABLATION_CONFIG["stoch"]:
        d["stoch_k"] = ta.momentum.stoch(d["high"], d["low"], d["close"], window=14, smooth_window=3)
        d["stoch_d"] = ta.momentum.stoch_signal(d["high"], d["low"], d["close"], window=14, smooth_window=3)
    if ABLATION_CONFIG["roc"]:
        d["roc_10"] = ta.momentum.roc(d["close"], window=10)
    if ABLATION_CONFIG["cci"]:
        d["cci_20"] = ta.trend.cci(d["high"], d["low"], d["close"], window=20)
    if ABLATION_CONFIG["ema_slope"]:
        d["ema_slope_20"] = d["ema_20"].diff() / d["ema_20"].shift(1)
    if ABLATION_CONFIG["gk_vol"]:
        d["gk_vol"] = np.sqrt(
            0.5 * np.log(d["high"] / d["low"]) ** 2
            - (2 * np.log(2) - 1) * np.log(d["close"] / d["open"]) ** 2
        ).rolling(14).mean()
    return d


def build_feature_list() -> list[str]:
    """Construct the feature-name list in the same order the notebook builds it.

    The single source of truth at inference is metadata.json["feature_nodes"].
    Use this helper only as a fallback / sanity check.
    """
    feats = BASE_FEATURES.copy()
    for key, cols in OPTIONAL_FEATURES.items():
        if ABLATION_CONFIG[key]:
            feats.extend(cols)
    return feats
