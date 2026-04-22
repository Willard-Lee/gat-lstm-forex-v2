# artifacts/ — Model Artifacts

This directory is populated by `python train.py`. The dashboard
(`app.py`) reads these four files at runtime and will not start
without them:

```
artifacts/
├── gnn.pth          # HybridGATLSTMDyn state_dict
├── lstm.pth         # SimpleLSTM state_dict
├── scaler.pkl       # sklearn MinMaxScaler fit on TRAIN features only
└── metadata.json    # feature list + hyperparameters + test metrics
```

A fifth file, `signal_log.csv`, is created automatically at runtime
as the dashboard appends each prediction.

---

## Producing the artifacts

```bash
# 1. Ensure data/EURUSD_daily.csv exists (MT5 tab-separated export)
# 2. Run:
python train.py
```

On CPU this takes about 5-15 minutes depending on hardware. The
script logs:

- Data loaded / engineered / split sizes
- Dynamic adjacency build progress (tqdm bar)
- Per-epoch training loss / accuracy
- Early-stop decisions
- Learned GAT gate value
- Test-set metrics for both models
- File paths written

---

## metadata.json schema

The dashboard reads every field it needs from this file. **The feature
list is the single source of truth** — its order MUST match the order
used at training time. If you retrain with different features, the
metadata is rewritten in lockstep; no manual edits needed.

| Key                | Type      | Purpose                                        |
|--------------------|-----------|------------------------------------------------|
| `feature_nodes`    | list[str] | Ordered feature names — drives column selection|
| `seq_len`          | int       | Input sequence length (20)                     |
| `graph_window`     | int       | Rolling window for dynamic Spearman (60)       |
| `graph_topk`       | int       | Top-K neighbours per node (4)                  |
| `graph_min_abs`    | float     | Min \|ρ\| to keep an edge (0.15)               |
| `horizon_days`     | int       | Return/vol horizon (5)                         |
| `dropout`          | float     | Model dropout (0.30)                           |
| `n_nodes`          | int       | Length of feature_nodes — sanity check         |
| `train_start`      | str       | Training window start date                     |
| `train_end`        | str       | Training window end date (exclusive)           |
| `val_end`          | str       | Val window end date (exclusive)                |
| `test_end`         | str       | Last test bar (= last bar in CSV)              |
| `trained_on`       | str       | CSV filename used                              |
| `trained_at`       | str       | ISO8601 UTC timestamp of training run          |
| `gat_gate_learned` | float     | σ(α) after training — model's final graph trust|
| `test_metrics_gnn` | dict      | Accuracy, AUC, F1, return MSE, vol MSE         |
| `test_metrics_lstm`| dict      | Accuracy, AUC for the baseline                 |
| `training_seconds` | float     | Wall-clock time of the training run            |

---

## Retraining after extending the CSV

Append bars to `data/EURUSD_daily.csv`, then re-run `python train.py`.
The train/val windows are fixed in `src/config.py`, so only the test
window grows — your reported dissertation metrics remain valid and
simply cover more out-of-sample data each time.
