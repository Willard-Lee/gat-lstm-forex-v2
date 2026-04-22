"""
Signal log.

Each successful prediction appends one row to artifacts/signal_log.csv.
The table is displayed on the Live Signal tab as a small history strip
so the examiner can see the dashboard has been used and signals
have varied over time.

Dedup rule: if the most recent row in the log has the same
`anchor_date` as the current prediction, we skip the append. This
prevents a trader clicking Refresh 10 times on the same Friday bar
from spamming the log.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import SIGNAL_LOG_PATH
from .inference import Prediction


LOG_COLUMNS = [
    "timestamp_logged",
    "anchor_date",
    "spot_price",
    "gnn_prob",
    "lstm_prob",
    "ensemble_prob",
    "gnn_signal",
    "lstm_signal",
    "ensemble_signal",
    "pred_return_pct",
    "pred_return_pips",
    "pred_vol_daily_pct",
    "pred_vol_annual_pct",
    "gat_gate",
    "long_threshold",
    "short_threshold",
]


def _prediction_to_row(pred: Prediction) -> dict:
    """Flatten a Prediction into a single log row."""
    return {
        "timestamp_logged": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "anchor_date":      pd.Timestamp(pred.anchor_date).date().isoformat(),
        "spot_price":       round(pred.spot_price, 5),
        "gnn_prob":         round(pred.gnn_prob_up, 4),
        "lstm_prob":        round(pred.lstm_prob_up, 4),
        "ensemble_prob":    round(pred.ensemble_prob_up, 4),
        "gnn_signal":       pred.gnn_signal,
        "lstm_signal":      pred.lstm_signal,
        "ensemble_signal":  pred.ensemble_signal,
        "pred_return_pct":  round(pred.predicted_return_5d_pct, 4),
        "pred_return_pips": round(pred.predicted_return_5d_pips, 2),
        "pred_vol_daily_pct":  round(pred.predicted_vol_daily_pct, 4),
        "pred_vol_annual_pct": round(pred.predicted_vol_annualised_pct, 4),
        "gat_gate":         round(pred.gat_gate_value, 4),
        "long_threshold":   round(pred.long_threshold, 3),
        "short_threshold":  round(pred.short_threshold, 3),
    }


def append_prediction(pred: Prediction, log_path: Path | str = SIGNAL_LOG_PATH) -> bool:
    """Append a prediction row to the log CSV, creating the file if needed.

    Returns True if a row was written, False if skipped (same anchor_date
    as the latest entry).
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    row = _prediction_to_row(pred)

    # Dedup against the last row if the file exists and has content.
    if log_path.exists() and log_path.stat().st_size > 0:
        try:
            last = pd.read_csv(log_path).tail(1)
            if not last.empty and str(last.iloc[0]["anchor_date"]) == row["anchor_date"]:
                return False
        except Exception:
            # Corrupted log — don't block prediction, just overwrite forward.
            pass

    df_row = pd.DataFrame([row], columns=LOG_COLUMNS)
    write_header = not (log_path.exists() and log_path.stat().st_size > 0)
    df_row.to_csv(log_path, mode="a", header=write_header, index=False)
    return True


def read_signal_log(log_path: Path | str = SIGNAL_LOG_PATH, tail: int | None = None) -> pd.DataFrame:
    """Load the log, newest first. Returns an empty DataFrame if the
    log doesn't exist yet or can't be parsed.
    """
    log_path = Path(log_path)
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)
    try:
        df = pd.read_csv(log_path)
    except Exception:
        return pd.DataFrame(columns=LOG_COLUMNS)
    df = df.sort_values("timestamp_logged", ascending=False).reset_index(drop=True)
    if tail is not None:
        df = df.head(tail)
    return df
