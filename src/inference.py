"""
One-shot inference pipeline.

Called by the Streamlit app. Orchestrates:
    fetch OHLCV -> engineer features -> build adjacency -> GNN + LSTM
    forward pass -> packaged Prediction dataclass.

No training, no persistence of artifacts, no mutation of state.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import (
    DEFAULT_LONG_THRESHOLD,
    DEFAULT_SHORT_THRESHOLD,
    ENSEMBLE_GNN_WEIGHT,
    ENSEMBLE_LSTM_WEIGHT,
    GNN_WEIGHTS_PATH,
    LSTM_WEIGHTS_PATH,
    METADATA_PATH,
    SCALER_PATH,
)
from .data import engineer_features, load_ohlcv_from_csv
from .graph import build_latest_adjacency
from .models import HybridGATLSTMDyn, SimpleLSTM


# =============================================================================
# Data container returned to the app layer
# =============================================================================

@dataclass
class Prediction:
    """Everything the dashboard needs to render one signal update.

    All percent / pip figures are pre-computed here so the UI never has
    to think about log-return conversions.
    """
    # ── Direction ───────────────────────────────────────────────────────
    gnn_prob_up: float
    lstm_prob_up: float
    ensemble_prob_up: float
    gnn_signal: str            # "LONG" | "SHORT" | "WAIT"
    lstm_signal: str
    ensemble_signal: str

    # ── Magnitudes (GNN only — LSTM doesn't output these) ───────────────
    predicted_return_5d_log: float    # raw: log(close_t+5 / close_t)
    predicted_return_5d_pct: float    # (exp(log) - 1) * 100
    predicted_return_5d_pips: float   # pct * spot * 10_000, signed
    predicted_vol_daily: float        # abs(p_v[0, 0]); notebook's eval convention
    predicted_vol_daily_pct: float    # * 100
    predicted_vol_5d_pct: float       # daily_vol * sqrt(5) * 100
    predicted_vol_annualised_pct: float  # daily_vol * sqrt(252) * 100

    # ── Context for display ────────────────────────────────────────────
    anchor_date: pd.Timestamp         # last bar used in input sequence
    spot_price: float                 # close on anchor_date
    bars_used: int                    # len(OHLCV after feature engineering)
    gat_gate_value: float             # sigmoid(alpha) — diagnostic

    # ── Thresholds applied (for the signal log) ────────────────────────
    long_threshold: float
    short_threshold: float

    # ── Raw artifacts for other tabs ────────────────────────────────────
    raw_ohlcv: pd.DataFrame = field(repr=False)        # full fetched OHLCV (after NaN drop)
    features_df: pd.DataFrame = field(repr=False)      # engineered features, unscaled
    features_scaled_last: np.ndarray = field(repr=False)  # (seq_len, n_nodes) last input
    adjacency: np.ndarray = field(repr=False)          # (n_nodes, n_nodes) today's graph
    feature_nodes: list[str] = field(repr=False)       # ordered feature list


# =============================================================================
# Artifact loading — module-level cache so repeated calls don't re-read disk
# =============================================================================

_artifact_cache: dict | None = None


def _load_artifacts() -> dict:
    """Load model weights, scaler, metadata. Cached after first call.

    Raises FileNotFoundError with a clear message if any artifact is
    missing — the app shows this to the user rather than crashing.
    """
    global _artifact_cache
    if _artifact_cache is not None:
        return _artifact_cache

    for p in [GNN_WEIGHTS_PATH, LSTM_WEIGHTS_PATH, SCALER_PATH, METADATA_PATH]:
        if not Path(p).exists():
            raise FileNotFoundError(
                f"Required artifact missing: {p}\n"
                f"Run the v3 notebook end-to-end and place gnn.pth, "
                f"lstm.pth, scaler.pkl, metadata.json into the "
                f"artifacts/ directory."
            )

    with open(METADATA_PATH) as fh:
        metadata = json.load(fh)
    with open(SCALER_PATH, "rb") as fh:
        scaler = pickle.load(fh)

    n_nodes = int(metadata.get("n_nodes", len(metadata["feature_nodes"])))
    dropout = float(metadata.get("dropout", 0.30))

    gnn = HybridGATLSTMDyn(n_nodes=n_nodes, dropout=dropout)
    lstm = SimpleLSTM(n_features=n_nodes, dropout=dropout)

    # weights_only=True rejects arbitrary pickled objects inside the
    # state_dict — defence against supply-chain-tampered .pth files.
    gnn_state = torch.load(GNN_WEIGHTS_PATH, map_location="cpu", weights_only=True)
    lstm_state = torch.load(LSTM_WEIGHTS_PATH, map_location="cpu", weights_only=True)

    gnn.load_state_dict(gnn_state)
    lstm.load_state_dict(lstm_state)
    gnn.eval()
    lstm.eval()

    _artifact_cache = {
        "metadata": metadata,
        "scaler": scaler,
        "gnn": gnn,
        "lstm": lstm,
    }
    return _artifact_cache


def reset_artifact_cache() -> None:
    """Invalidate the module-level cache. Useful for tests or if the
    user drops in new artifacts while the app is running."""
    global _artifact_cache
    _artifact_cache = None


# =============================================================================
# Signal policy
# =============================================================================

def _classify(prob_up: float, long_t: float, short_t: float) -> str:
    """Map a probability to LONG / SHORT / WAIT."""
    if prob_up > long_t:
        return "LONG"
    if prob_up < short_t:
        return "SHORT"
    return "WAIT"


# =============================================================================
# Main entry point
# =============================================================================

def predict_latest(
    long_threshold: float = DEFAULT_LONG_THRESHOLD,
    short_threshold: float = DEFAULT_SHORT_THRESHOLD,
    ohlcv: pd.DataFrame | None = None,
) -> Prediction:
    """End-to-end inference for the most recent bar.

    Parameters
    ----------
    long_threshold, short_threshold
        Probability bands for the signal policy. Defaults come from
        config; the app wires these to sidebar sliders.
    ohlcv
        Optional pre-loaded OHLCV DataFrame. If None (default) the
        function loads from the CSV path in config. Passing an explicit
        df lets the Streamlit layer use its own cache decorator and
        keeps this module free of Streamlit-specific code.

    Returns
    -------
    Prediction dataclass populated for every UI panel.
    """
    arts = _load_artifacts()
    metadata = arts["metadata"]
    scaler = arts["scaler"]
    gnn: HybridGATLSTMDyn = arts["gnn"]
    lstm: SimpleLSTM = arts["lstm"]

    feature_nodes: list[str] = list(metadata["feature_nodes"])
    seq_len: int = int(metadata.get("seq_len", 20))
    graph_window: int = int(metadata.get("graph_window", 60))
    top_k: int = int(metadata.get("graph_topk", 4))
    min_abs: float = float(metadata.get("graph_min_abs", 0.15))

    # ── 1. OHLCV ─────────────────────────────────────────────────────────
    if ohlcv is None:
        ohlcv = load_ohlcv_from_csv()
    if ohlcv.empty:
        raise ValueError("received empty OHLCV DataFrame")

    # ── 2. Features ──────────────────────────────────────────────────────
    features_full = engineer_features(ohlcv)

    # Drop rows where any required feature is NaN. Surface missing
    # columns as a hard error — a feature drift between metadata and
    # current pipeline means the model is being fed the wrong inputs.
    missing_cols = [c for c in feature_nodes if c not in features_full.columns]
    if missing_cols:
        raise ValueError(
            f"engineered features missing required columns: {missing_cols}. "
            f"Metadata expects {len(feature_nodes)} features but the current "
            f"pipeline produced {[c for c in feature_nodes if c in features_full.columns]}."
        )
    features_df = features_full.dropna(subset=feature_nodes).copy()

    if len(features_df) < seq_len + 10:
        raise ValueError(
            f"insufficient feature rows after NaN drop: have {len(features_df)}, "
            f"need ≥{seq_len + 10} (seq_len={seq_len} plus graph buffer)"
        )

    # ── 3. Scale the input sequence ─────────────────────────────────────
    # scaler.transform returns a new array; we do NOT mutate features_df
    # because other tabs (chart, diagnostics) display unscaled values.
    anchor_idx = len(features_df) - 1
    seq_unscaled = features_df[feature_nodes].iloc[
        anchor_idx - seq_len + 1 : anchor_idx + 1
    ].values                                         # (seq_len, n_nodes)
    seq_scaled = scaler.transform(seq_unscaled).astype(np.float32)

    # ── 4. Adjacency from last graph_window bars ────────────────────────
    adjacency = build_latest_adjacency(
        features_df=features_df,
        feature_nodes=feature_nodes,
        graph_window=graph_window,
        top_k=top_k,
        min_abs=min_abs,
    )

    # ── 5. Tensors ───────────────────────────────────────────────────────
    x_tensor = torch.from_numpy(seq_scaled).unsqueeze(0).unsqueeze(-1)     # [1, S, N, 1]
    adj_tensor = torch.from_numpy(adjacency).unsqueeze(0)                  # [1, N, N]

    # ── 6. Forward passes (eval mode, no grad) ──────────────────────────
    with torch.no_grad():
        p_d, p_r, p_v = gnn(x_tensor, adj_tensor)
        gnn_prob_up = float(torch.sigmoid(p_d).item())
        pred_log_ret = float(p_r.item())
        # Notebook eval convention: abs(p_v[:, 0]). The model's second
        # quantile head (p_v[:, 1]) is unused at inference.
        pred_vol_daily = float(abs(p_v[0, 0].item()))

        lstm_logit = lstm(x_tensor)
        lstm_prob_up = float(torch.sigmoid(lstm_logit).item())

        gat_gate = float(gnn.gat_gate().item())

    # ── 7. Ensemble ─────────────────────────────────────────────────────
    ensemble_prob = (
        ENSEMBLE_GNN_WEIGHT * gnn_prob_up + ENSEMBLE_LSTM_WEIGHT * lstm_prob_up
    )

    gnn_signal = _classify(gnn_prob_up, long_threshold, short_threshold)
    lstm_signal = _classify(lstm_prob_up, long_threshold, short_threshold)
    ensemble_signal = _classify(ensemble_prob, long_threshold, short_threshold)

    # ── 8. Magnitude conversions for display ─────────────────────────────
    spot = float(features_df["close"].iloc[-1]) if "close" in features_df.columns \
        else float(ohlcv["close"].iloc[-1])
    pct_ret = (np.exp(pred_log_ret) - 1.0) * 100.0
    pips_ret = pct_ret / 100.0 * spot * 10_000.0

    return Prediction(
        gnn_prob_up=gnn_prob_up,
        lstm_prob_up=lstm_prob_up,
        ensemble_prob_up=ensemble_prob,
        gnn_signal=gnn_signal,
        lstm_signal=lstm_signal,
        ensemble_signal=ensemble_signal,
        predicted_return_5d_log=pred_log_ret,
        predicted_return_5d_pct=pct_ret,
        predicted_return_5d_pips=pips_ret,
        predicted_vol_daily=pred_vol_daily,
        predicted_vol_daily_pct=pred_vol_daily * 100.0,
        predicted_vol_5d_pct=pred_vol_daily * np.sqrt(5) * 100.0,
        predicted_vol_annualised_pct=pred_vol_daily * np.sqrt(252) * 100.0,
        anchor_date=features_df.index[-1],
        spot_price=spot,
        bars_used=len(features_df),
        gat_gate_value=gat_gate,
        long_threshold=long_threshold,
        short_threshold=short_threshold,
        raw_ohlcv=ohlcv,
        features_df=features_df,
        features_scaled_last=seq_scaled,
        adjacency=adjacency,
        feature_nodes=feature_nodes,
    )
