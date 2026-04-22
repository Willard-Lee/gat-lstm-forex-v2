"""
Central configuration for the GAT-LSTM EUR/USD dashboard.

All paths, tickers, and default thresholds live here. Anything that
could legitimately change (thresholds, data source, refresh cadence)
goes in this module, not scattered across the codebase.
"""

from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================
ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"

GNN_WEIGHTS_PATH = ARTIFACTS_DIR / "gnn.pth"
LSTM_WEIGHTS_PATH = ARTIFACTS_DIR / "lstm.pth"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
SIGNAL_LOG_PATH = ARTIFACTS_DIR / "signal_log.csv"

# =============================================================================
# DATA SOURCE — MT5 tab-separated CSV
# =============================================================================
# The user drops an MT5-exported daily OHLCV file at this path. The same
# file is used for both training (via train.py) and inference (the
# dashboard reads the most recent bars from it). Keep the filename
# stable; the dashboard reloads whenever the file's mtime changes.
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "EURUSD_daily.csv"

# Columns expected in the MT5 export (wrapped in angle brackets in the
# raw file). If a future export format drops or renames columns, update
# src/data.py::load_ohlcv_from_csv alongside this list.
MT5_REQUIRED_COLS = {"DATE", "OPEN", "HIGH", "LOW", "CLOSE"}

# Minimum bars needed for inference:
#   cci_20 needs 20 bars for features
# + seq_len (20) for input window
# + graph_window (60) for correlation
# + small buffer
MIN_BARS_REQUIRED = 100

# Cache TTL for the CSV load (seconds). Short — the user is expected to
# append new bars to this file daily and the cache invalidates on mtime.
CSV_CACHE_TTL_SECS = 30

# =============================================================================
# TRAINING SPLITS (hardcoded so dissertation results stay reproducible)
# =============================================================================
# These dates match the v3 notebook. As the user appends new bars to the
# CSV, the TEST window naturally extends forward — giving the model more
# out-of-sample data to be evaluated against. Training data does NOT
# grow, so the model's weights remain reproducible run-to-run.
TRAIN_START = "2014-01-01"
TRAIN_END   = "2021-07-01"   # inclusive of bars BEFORE this date
VAL_END     = "2022-07-01"
# TEST_END is always "end of CSV" — no constant needed.

# =============================================================================
# SIGNAL POLICY (defaults — user can adjust via sidebar)
# =============================================================================
DEFAULT_LONG_THRESHOLD = 0.55
DEFAULT_SHORT_THRESHOLD = 0.45
DEFAULT_RISK_REWARD_RATIO = 1.5

# Ensemble blend (matches notebook §11 — 50/50 GNN and LSTM probabilities)
ENSEMBLE_GNN_WEIGHT = 0.5
ENSEMBLE_LSTM_WEIGHT = 0.5

# =============================================================================
# RISK CLASSIFICATION BANDS (annualised vol, from model-predicted daily sigma)
# =============================================================================
RISK_BANDS_ANNUAL = {
    "LOW":      (0.00, 0.08),
    "MODERATE": (0.08, 0.15),
    "HIGH":     (0.15, 0.25),
    "EXTREME":  (0.25, 10.0),
}

# =============================================================================
# UI
# =============================================================================
APP_TITLE = "EUR/USD Trading Assistant — GAT-LSTM"
APP_ICON = "💹"
DISCLAIMER = (
    "Academic research project. This is a decision-support tool only, "
    "not financial advice. Past performance does not guarantee future results."
)
