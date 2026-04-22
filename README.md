# GAT-LSTM EUR/USD Trading Assistant

A decision-support dashboard for EUR/USD, powered by a v3 hybrid
**Dynamic-GAT-LSTM** model. The dashboard runs pure inference: the
model is trained once by `train.py`, and the Streamlit app loads those
frozen weights and runs a forward pass per refresh.

Both training and live inference read from the **same MT5-exported CSV**
at `data/EURUSD_daily.csv`. Append new bars to the file and retrain to
refresh the model; reload the CSV in the app to refresh the signal.

> **Academic research only.** This is a Final Year Project dashboard.
> It is not financial advice, not validated for live trading, and not
> a substitute for a licensed financial professional.

---

## What you see

| Tab               | Purpose                                                           |
|-------------------|-------------------------------------------------------------------|
| **Live Signal**   | Three cards (GNN / LSTM / Ensemble), 5-day forecast, SL/TP plan, log |
| **Chart Analysis**| Candlesticks, EMAs, Bollinger bands, RSI, MACD                    |
| **AI Insights**   | GAT gate value, today's dynamic adjacency, per-feature raw & scaled values |
| **User Guide**    | How to read outputs, risk math, limitations, viva-ready model explainer |

---

## Quick start

```bash
# 1. Set up a fresh venv
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Drop your MT5 CSV into data/EURUSD_daily.csv
#    (MT5 tab-separated export — <DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t...)
mkdir -p data
cp /path/to/your/EURUSD_daily.csv data/EURUSD_daily.csv

# 3. Train the model (one-time, ~5-15 min on CPU)
python train.py
# → writes artifacts/gnn.pth, lstm.pth, scaler.pkl, metadata.json

# 4. Launch the dashboard
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Data flow

```
                data/EURUSD_daily.csv   (MT5 tab-separated)
                   │
                   ├──► train.py ──► artifacts/*.pth + *.pkl + *.json   (run once, ~5-15 min CPU)
                   │
                   └──► app.py   ──► live inference per refresh         (<1 s)
```

Training uses the entire CSV chronologically split:

- **Train:** 2014-01-01 → 2021-07-01 (boundaries hardcoded in `src/config.py`)
- **Val:**   2021-07-01 → 2022-07-01
- **Test:**  2022-07-01 → end of CSV

As you append new bars to the CSV, only the **test window grows**.
Training data is fixed, so retrain-after-retrain produces comparable
weights; the test-set metrics reported in `metadata.json` extend to
more out-of-sample bars each time.

---

## Project layout

```
gat-lstm-forex/
├── app.py                    # Streamlit entrypoint
├── train.py                  # One-shot training CLI (ports v3 notebook)
├── requirements.txt
├── .streamlit/config.toml
├── README.md
│
├── data/
│   └── EURUSD_daily.csv      # [you provide — MT5 tab-separated]
│
├── src/
│   ├── config.py             # Paths, thresholds, split boundaries
│   ├── data.py               # CSV loader + engineer_features (verbatim from notebook)
│   ├── graph.py              # Spearman corr + top-K adjacency (verbatim)
│   ├── models.py             # GraphAttentionLayerDyn / HybridGATLSTMDyn / SimpleLSTM (verbatim)
│   ├── inference.py          # One-shot predict_latest() + Prediction dataclass
│   ├── risk.py               # SL/TP from model-predicted σ (backtest-equivalent formula)
│   └── signal_log.py         # Append/read the persistent CSV log
│
└── artifacts/
    ├── README.md             # Artifact schema docs
    ├── metadata.json.template
    ├── gnn.pth               # [produced by train.py]
    ├── lstm.pth              # [produced by train.py]
    ├── scaler.pkl            # [produced by train.py]
    ├── metadata.json         # [produced by train.py]
    └── signal_log.csv        # [auto-created at dashboard runtime]
```

---

## Design notes

**Why separate `train.py` from the dashboard.** Training is a one-time
offline activity: ~5-15 minutes on CPU, stochastic convergence, Adam
variance. Putting it behind a Streamlit button means WebSocket timeouts
on school wifi and the risk of a bad training run destroying a viva
demo. The CLI script is reproducible (same data, same seed, same
hyperparameters), and the dashboard only loads whatever artifacts are
currently committed in `artifacts/`.

**Why three signal cards.** The notebook's ensemble (used for the final
backtest) is a 50/50 blend of the Dynamic-GAT-LSTM and the
Simple-LSTM baseline. Showing all three signals — rather than only
the blend — lets the user see when the two models disagree. The
primary signal is always the Ensemble (starred).

**Why model-predicted σ for risk.** The backtest (notebook §12) sizes
stops from the same predicted σ the dashboard surfaces. Using
historical rolling σ here would create a mismatch between dashboard
and backtest claims. Formula:

```
SL_distance = entry × (exp(2σ_daily) − 1)      # 2-sigma stop
TP_distance = SL_distance × R:R                # default 1.5
```

**Why hardcoded split boundaries.** So dissertation results stay
reproducible across retrains. If you retrain on a CSV that's been
extended with fresh bars, the training and validation windows are
unchanged — only the test window grows. Your reported test-set
accuracy from the dissertation remains valid; the new bars simply
become additional out-of-sample data.

**Signal policy.** `LONG if p_up > 0.55`, `SHORT if p_up < 0.45`, else
`WAIT`. The notebook's backtest had no WAIT zone (every bar had to
be filled). A human trader benefits from the abstention option; the
thresholds are slider-configurable in the sidebar.

---

## Retraining workflow

1. Append new bars to `data/EURUSD_daily.csv` (MT5 format, tab-separated)
2. `python train.py` — overwrites the artifacts in `artifacts/`
3. If the app is running, click "↻ Reload CSV" in the sidebar. Restart the app only if you want it to pick up new **model weights** (`_artifact_cache` is session-scoped)

---

## Troubleshooting

| Problem                                   | Fix                                                              |
|-------------------------------------------|------------------------------------------------------------------|
| `CSV not found at …/data/EURUSD_daily.csv`| Drop your MT5 export at that exact path                          |
| `CSV is missing required columns`         | Check it's MT5 tab-separated with `<DATE><OPEN><HIGH><LOW><CLOSE>` headers |
| `train.py: split produced too few rows`   | Your CSV range doesn't cover 2014 → 2022+; extend your export    |
| `Required artifact missing`               | Run `python train.py` first                                      |
| `size mismatch` on state_dict load        | Artifacts are from an older architecture — rerun `train.py`      |
| Scaler pickle fails to load               | Pin `scikit-learn==1.3.2` in the venv (see requirements.txt)     |
| Signal is always WAIT                     | Your thresholds may be too tight — widen in the sidebar          |

---

## Attribution

Author: **Willard**
Institution: **UOW Malaysia KDU Penang**
Supervisor: **Prof J. Joshua Thomas**
Project: Hybrid GAT-LSTM Neural Networks for Forex Forecasting (FYP)
