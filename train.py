"""
Training script for the GAT-LSTM EUR/USD dashboard.

Ports the v3 notebook's training pipeline into a single CLI entry
point. Run once after dropping your MT5 CSV into data/EURUSD_daily.csv:

    python train.py

Produces four artifacts in artifacts/:
    - gnn.pth         HybridGATLSTMDyn state_dict
    - lstm.pth        SimpleLSTM state_dict
    - scaler.pkl      MinMaxScaler fit on TRAIN features only
    - metadata.json   feature list + hyperparameters + training metrics

The dashboard (app.py) is pure inference — it does not depend on this
script at runtime, only on the artifacts the script produces.

Training details mirror v3 notebook §9-§11:
    - Dynamic per-sample Spearman adjacency (60-bar rolling, top-4)
    - Uncertainty-weighted multi-task loss (Kendall & Gal 2018)
    - Focal loss on the direction head (α=0.5, γ=2.0)
    - Volatility-head warmup (15 epochs unweighted)
    - Early stopping (patience=12)
    - 2x weight on direction task (DIR_LOSS_WEIGHT)

Split boundaries are hardcoded in src/config.py to match the
dissertation. The TEST window naturally extends forward as the user
appends bars to the CSV.
"""

from __future__ import annotations

import copy
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

# Add project root to path so `from src.X` imports work when run
# directly. The hack-y sys.path.insert is how standalone training
# scripts in research repos typically do this.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    ARTIFACTS_DIR, CSV_PATH, GNN_WEIGHTS_PATH, LSTM_WEIGHTS_PATH,
    METADATA_PATH, SCALER_PATH, TRAIN_END, TRAIN_START, VAL_END,
)
from src.data import build_feature_list, engineer_features, load_ohlcv_from_csv
from src.graph import build_topk_adj, spearman_corr
from src.models import HybridGATLSTMDyn, SimpleLSTM


# =============================================================================
# TRAINING HYPERPARAMETERS — identical to v3 notebook cell 4
# =============================================================================

SEED = 42
SEQ_LEN = 20
HORIZON_DAYS = 5
BATCH_SIZE = 32
EPOCHS = 80
PATIENCE = 12
LR = 1e-3
DROPOUT = 0.30
WEIGHT_DECAY = 1e-4
DIR_LOSS_WEIGHT = 2.0

GRAPH_WINDOW = 60
GRAPH_TOPK = 4
GRAPH_MIN_ABS = 0.15

# Vol-head warmup — notebook §9 constant, promoted here
VOL_WARMUP_EPOCHS = 15


# =============================================================================
# TARGET CREATION — verbatim from notebook cell 8
# =============================================================================

def create_targets(data: pd.DataFrame) -> pd.DataFrame:
    """Add direction / return / volatility targets. Verbatim from notebook."""
    d = data.copy()
    d["target_dir"] = (np.log(d["close"].shift(-HORIZON_DAYS) / d["close"]) > 0).astype(float)
    d["target_return"] = np.log(d["close"].shift(-HORIZON_DAYS) / d["close"])
    raw_lr = d["log_return"].copy()
    d["target_vol"] = raw_lr.shift(-1).rolling(HORIZON_DAYS).std().shift(-(HORIZON_DAYS - 1))
    d.dropna(inplace=True)
    return d


# =============================================================================
# DYNAMIC ADJACENCY BUILDER — verbatim from notebook cell 12
# =============================================================================

def build_dynamic_adjacencies(
    feature_values: np.ndarray,
    seq_len: int,
    horizon: int,
    graph_window: int,
    k: int,
    min_abs: float,
) -> np.ndarray:
    """For every valid sample, compute a (N, N) adjacency from the
    graph_window ending at the last day of the sample's input window.
    """
    T, N = feature_values.shape
    n_samples = T - seq_len - horizon
    adj_stack = np.zeros((n_samples, N, N), dtype=np.float32)
    for i in tqdm(range(n_samples), desc="  Computing per-sample adjacencies"):
        t = i + seq_len - 1
        start = max(0, t - graph_window + 1)
        window = feature_values[start : t + 1]
        if window.shape[0] < 10:
            adj_stack[i] = np.eye(N, dtype=np.float32)
            continue
        corr = np.abs(spearman_corr(window))
        adj_stack[i] = build_topk_adj(corr, k, min_abs)
    return adj_stack


# =============================================================================
# SEQUENCE DATASET — verbatim from notebook cell 17
# =============================================================================

def create_sequences_with_adj(
    data: pd.DataFrame,
    features: list[str],
    adj_stack: np.ndarray,
    seq_len: int,
    horizon: int,
) -> tuple[np.ndarray, ...]:
    xs, ys_d, ys_r, ys_v = [], [], [], []
    for i in range(len(data) - seq_len - horizon):
        x = data[features].iloc[i : i + seq_len].values
        t0 = data["close"].iloc[i + seq_len - 1]
        tf = data["close"].iloc[i + seq_len + horizon - 1]
        xs.append(x)
        ys_d.append(1.0 if tf > t0 else 0.0)
        ys_r.append(float(np.log(tf / t0)))
        fwd = data["log_return"].iloc[i + seq_len : i + seq_len + horizon]
        ys_v.append(float(fwd.std()) if not fwd.isnull().any() else 0.0)
    assert len(xs) == len(adj_stack), f"Mismatch: {len(xs)} samples vs {len(adj_stack)} adjacencies"
    return (
        np.array(xs, dtype=np.float32),
        np.array(ys_d, dtype=np.float32),
        np.array(ys_r, dtype=np.float32),
        np.array(ys_v, dtype=np.float32),
        adj_stack.astype(np.float32),
    )


def make_loader(
    X: np.ndarray, yd: np.ndarray, yr: np.ndarray, yv: np.ndarray,
    adjs: np.ndarray, batch_size: int, shuffle: bool = False,
) -> DataLoader:
    ds = TensorDataset(
        torch.FloatTensor(X),
        torch.FloatTensor(adjs),
        torch.FloatTensor(yd),
        torch.FloatTensor(yr),
        torch.FloatTensor(yv).unsqueeze(-1),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# =============================================================================
# LOSS — verbatim from notebook §9
# =============================================================================

class FocalLoss(nn.Module):
    """Binary focal loss. Lin et al. 2017."""

    def __init__(self, alpha: float = 0.5, gamma: float = 2.0, pos_weight: float | None = None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.register_buffer(
            "pos_weight",
            torch.tensor([pos_weight]) if pos_weight is not None else None,
        )

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(
            logits, target, reduction="none", pos_weight=self.pos_weight,
        )
        p = torch.sigmoid(logits)
        p_t = p * target + (1 - p) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        loss = alpha_t * (1 - p_t) ** self.gamma * bce
        return loss.mean()


class UncertaintyMultiTaskLoss(nn.Module):
    """Kendall & Gal 2018, with direction focal loss and vol-head warmup."""

    def __init__(
        self, vol_warmup_epochs: int = VOL_WARMUP_EPOCHS,
        focal_alpha: float = 0.5, focal_gamma: float = 2.0,
        pos_weight: float | None = None,
    ):
        super().__init__()
        self.vol_warmup_epochs = vol_warmup_epochs
        self.log_sigma_dir = nn.Parameter(torch.zeros(()))
        self.log_sigma_ret = nn.Parameter(torch.zeros(()))
        self.log_sigma_vol = nn.Parameter(torch.zeros(()))
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, pos_weight=pos_weight)
        self.mse = nn.MSELoss()
        self.current_epoch = 0

    def vol_is_frozen(self) -> bool:
        return self.current_epoch < self.vol_warmup_epochs

    def forward(self, p_d, p_r, p_v, y_d, y_r, y_v):
        L_d = self.focal(p_d.squeeze(), y_d)
        L_r = self.mse(p_r.squeeze(), y_r)
        L_v = self.mse(p_v[:, 0], y_v.squeeze())

        td = DIR_LOSS_WEIGHT * (torch.exp(-self.log_sigma_dir) * L_d + self.log_sigma_dir)
        tr = 0.5 * torch.exp(-2 * self.log_sigma_ret) * L_r + self.log_sigma_ret
        if self.vol_is_frozen():
            tv = L_v
        else:
            tv = 0.5 * torch.exp(-2 * self.log_sigma_vol) * L_v + self.log_sigma_vol
        return td + tr + tv, L_d.item(), L_r.item(), L_v.item()


# =============================================================================
# TRAINING LOOPS
# =============================================================================

def run_epoch_gnn(
    model, multitask_loss, optimizer, loader, device, train: bool,
) -> tuple[float, float]:
    """One epoch for the GNN. Returns (loss, acc)."""
    model.train(train); multitask_loss.train(train)
    total_loss = correct = total = 0
    n_batches = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, adj, y_d, y_r, y_v in loader:
            x = x.unsqueeze(-1).to(device)
            adj = adj.to(device)
            y_d = y_d.to(device); y_r = y_r.to(device); y_v = y_v.to(device)
            if train:
                optimizer.zero_grad()
            p_d, p_r, p_v = model(x, adj)
            loss, _, _, _ = multitask_loss(p_d, p_r, p_v, y_d, y_r, y_v)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += loss.item()
            n_batches += 1
            preds = (torch.sigmoid(p_d.squeeze()) > 0.5).float()
            correct += (preds == y_d).sum().item()
            total += y_d.size(0)
    return total_loss / n_batches, correct / total


def train_gnn(
    train_loader, val_loader, device, n_nodes: int, pos_weight: float, log,
) -> tuple[HybridGATLSTMDyn, dict]:
    """Train HybridGATLSTMDyn with early stopping. Returns (best model, history)."""
    model = HybridGATLSTMDyn(n_nodes=n_nodes, dropout=DROPOUT).to(device)
    multitask = UncertaintyMultiTaskLoss(pos_weight=pos_weight).to(device)
    optimizer = optim.Adam(
        list(model.parameters()) + list(multitask.parameters()),
        lr=LR, weight_decay=WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5,
    )

    best_val, best_w, patience_counter = float("inf"), None, 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    log(f"Training HybridGATLSTMDyn for up to {EPOCHS} epochs (patience={PATIENCE})")
    log(f"{'Ep':>3} | {'TrL':>7} | {'VlL':>7} | {'TrA':>6} | {'VlA':>6} | status")
    log("-" * 60)

    for epoch in range(1, EPOCHS + 1):
        multitask.current_epoch = epoch - 1
        multitask.log_sigma_vol.requires_grad_(not multitask.vol_is_frozen())

        tl, ta = run_epoch_gnn(model, multitask, optimizer, train_loader, device, train=True)
        vl, va = run_epoch_gnn(model, multitask, optimizer, val_loader, device, train=False)
        scheduler.step(vl)

        history["train_loss"].append(tl); history["val_loss"].append(vl)
        history["train_acc"].append(ta);  history["val_acc"].append(va)

        if vl < best_val:
            best_val = vl
            best_w = copy.deepcopy(model.state_dict())
            patience_counter = 0
            status = "saved"
        else:
            patience_counter += 1
            status = f"patience {patience_counter}/{PATIENCE}"
        if epoch % 2 == 0 or epoch == 1 or patience_counter >= PATIENCE:
            log(f"{epoch:>3} | {tl:>7.4f} | {vl:>7.4f} | {ta:>6.2%} | {va:>6.2%} | {status}")
        if patience_counter >= PATIENCE:
            log(f"Early stop at epoch {epoch}. Best val loss: {best_val:.4f}")
            break

    model.load_state_dict(best_w)
    log(f"\nGAT gate learned: sigmoid(α) = {model.gat_gate().item():.4f}")
    return model, history


def train_lstm(
    train_loader, val_loader, device, n_nodes: int, log,
) -> SimpleLSTM:
    """Train SimpleLSTM baseline with early stopping."""
    model = SimpleLSTM(n_features=n_nodes, dropout=DROPOUT).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    best_val, best_w, patience_counter = float("inf"), None, 0

    log(f"\nTraining SimpleLSTM baseline for up to {EPOCHS} epochs (patience={PATIENCE})")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, _adj, y_d, _, _ in train_loader:
            x = x.unsqueeze(-1).to(device); y_d = y_d.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x).squeeze(), y_d)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        total_val = 0.0; n_batches = 0
        with torch.no_grad():
            for x, _adj, y_d, _, _ in val_loader:
                x = x.unsqueeze(-1).to(device); y_d = y_d.to(device)
                total_val += criterion(model(x).squeeze(), y_d).item()
                n_batches += 1
        vloss = total_val / n_batches

        if vloss < best_val:
            best_val = vloss
            best_w = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                log(f"   LSTM early stop at epoch {epoch}")
                break
    model.load_state_dict(best_w)
    return model


# =============================================================================
# EVALUATION — test-set metrics reported in metadata.json
# =============================================================================

def evaluate_gnn(model, loader, device) -> dict:
    model.eval()
    probs, ret_preds, vol_preds = [], [], []
    ret_acts, vol_acts, dir_acts = [], [], []
    with torch.no_grad():
        for x, adj, y_d, y_r, y_v in loader:
            x = x.unsqueeze(-1).to(device); adj = adj.to(device)
            p_d, p_r, p_v = model(x, adj)
            probs.extend(torch.sigmoid(p_d).cpu().numpy().flatten())
            ret_preds.extend(p_r.cpu().numpy().flatten())
            vol_preds.extend(p_v[:, 0].abs().cpu().numpy().flatten())
            dir_acts.extend(y_d.numpy().flatten())
            ret_acts.extend(y_r.numpy().flatten())
            vol_acts.extend(y_v.numpy().flatten())
    dir_acts = np.array(dir_acts); probs = np.array(probs); ret_preds = np.array(ret_preds)
    return {
        "n": int(len(dir_acts)),
        "accuracy": float(accuracy_score(dir_acts, (probs > 0.5).astype(int))),
        "f1_weighted": float(f1_score(dir_acts, (probs > 0.5).astype(int), average="weighted")),
        "roc_auc": float(roc_auc_score(dir_acts, probs)),
        "return_mse": float(np.mean((np.array(ret_acts) - ret_preds) ** 2)),
        "vol_mse": float(np.mean((np.array(vol_acts) - np.array(vol_preds)) ** 2)),
    }


def evaluate_lstm(model, loader, device) -> dict:
    model.eval()
    probs, acts = [], []
    with torch.no_grad():
        for x, _adj, y_d, _, _ in loader:
            x = x.unsqueeze(-1).to(device)
            probs.extend(torch.sigmoid(model(x)).cpu().numpy().flatten())
            acts.extend(y_d.numpy().flatten())
    probs = np.array(probs); acts = np.array(acts)
    return {
        "n": int(len(acts)),
        "accuracy": float(accuracy_score(acts, (probs > 0.5).astype(int))),
        "roc_auc": float(roc_auc_score(acts, probs)),
    }


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:
    t_start = time.time()

    def log(msg: str) -> None:
        print(msg, flush=True)

    log("=" * 60)
    log("GAT-LSTM Training Pipeline (v3 dynamic graph)")
    log("=" * 60)

    torch.manual_seed(SEED); np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    # ── 1. Load + engineer ─────────────────────────────────────────────
    log(f"\n[1/6] Loading CSV from {CSV_PATH}")
    df = load_ohlcv_from_csv(CSV_PATH)
    log(f"      {len(df)} bars loaded ({df.index[0].date()} → {df.index[-1].date()})")

    log("[2/6] Engineering features")
    df_feat = engineer_features(df)
    df_final = create_targets(df_feat)
    feature_nodes = build_feature_list()
    log(f"      {len(df_final)} rows × {len(feature_nodes)} feature nodes")

    # ── 2. Split ───────────────────────────────────────────────────────
    log(f"[3/6] Splitting (train <{TRAIN_END}, val <{VAL_END}, test ≥{VAL_END})")
    train_df = df_final[(df_final.index >= TRAIN_START) & (df_final.index < TRAIN_END)].copy()
    val_df   = df_final[(df_final.index >= TRAIN_END)   & (df_final.index < VAL_END)].copy()
    test_df  = df_final[(df_final.index >= VAL_END)].copy()
    log(f"      train: {len(train_df):>5}  val: {len(val_df):>5}  test: {len(test_df):>5}")

    if len(train_df) < 500 or len(val_df) < 50 or len(test_df) < 50:
        log("ERROR: split produced too few rows — is your CSV covering the expected range?")
        return 2

    # ── 3. Scale (fit on train ONLY) ───────────────────────────────────
    scaler = MinMaxScaler((0, 1))
    train_df.loc[:, feature_nodes] = scaler.fit_transform(train_df[feature_nodes])
    val_df.loc[:, feature_nodes]   = scaler.transform(val_df[feature_nodes])
    test_df.loc[:, feature_nodes]  = scaler.transform(test_df[feature_nodes])

    # ── 4. Build dynamic adjacencies ───────────────────────────────────
    log("[4/6] Building dynamic adjacencies (this is the slow bit)")
    adj_train = build_dynamic_adjacencies(
        train_df[feature_nodes].values, SEQ_LEN, HORIZON_DAYS,
        GRAPH_WINDOW, GRAPH_TOPK, GRAPH_MIN_ABS,
    )
    adj_val = build_dynamic_adjacencies(
        val_df[feature_nodes].values, SEQ_LEN, HORIZON_DAYS,
        GRAPH_WINDOW, GRAPH_TOPK, GRAPH_MIN_ABS,
    )
    adj_test = build_dynamic_adjacencies(
        test_df[feature_nodes].values, SEQ_LEN, HORIZON_DAYS,
        GRAPH_WINDOW, GRAPH_TOPK, GRAPH_MIN_ABS,
    )
    log(f"      train adj: {adj_train.shape}  val: {adj_val.shape}  test: {adj_test.shape}")

    X_tr, yd_tr, yr_tr, yv_tr, adj_tr = create_sequences_with_adj(
        train_df, feature_nodes, adj_train, SEQ_LEN, HORIZON_DAYS,
    )
    X_v, yd_v, yr_v, yv_v, adj_v = create_sequences_with_adj(
        val_df, feature_nodes, adj_val, SEQ_LEN, HORIZON_DAYS,
    )
    X_t, yd_t, yr_t, yv_t, adj_t = create_sequences_with_adj(
        test_df, feature_nodes, adj_test, SEQ_LEN, HORIZON_DAYS,
    )

    train_loader = make_loader(X_tr, yd_tr, yr_tr, yv_tr, adj_tr, BATCH_SIZE)
    val_loader   = make_loader(X_v,  yd_v,  yr_v,  yv_v,  adj_v,  BATCH_SIZE)
    test_loader  = make_loader(X_t,  yd_t,  yr_t,  yv_t,  adj_t,  BATCH_SIZE)

    pos_frac = yd_tr.mean()
    pos_weight = (1 - pos_frac) / max(pos_frac, 1e-6)
    log(f"      direction UP fraction in train: {pos_frac:.3f} → pos_weight {pos_weight:.3f}")

    # ── 5. Train ───────────────────────────────────────────────────────
    log("\n[5/6] Training models")
    gnn, gnn_history = train_gnn(
        train_loader, val_loader, device,
        n_nodes=len(feature_nodes), pos_weight=pos_weight, log=log,
    )
    lstm = train_lstm(
        train_loader, val_loader, device,
        n_nodes=len(feature_nodes), log=log,
    )

    # ── 6. Evaluate + save artifacts ───────────────────────────────────
    log("\n[6/6] Evaluating on test set")
    gnn_metrics = evaluate_gnn(gnn, test_loader, device)
    lstm_metrics = evaluate_lstm(lstm, test_loader, device)
    log(f"      GNN  — acc {gnn_metrics['accuracy']:.4f}  AUC {gnn_metrics['roc_auc']:.4f}  "
        f"ret MSE {gnn_metrics['return_mse']:.2e}  vol MSE {gnn_metrics['vol_mse']:.2e}")
    log(f"      LSTM — acc {lstm_metrics['accuracy']:.4f}  AUC {lstm_metrics['roc_auc']:.4f}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(gnn.state_dict(), GNN_WEIGHTS_PATH)
    torch.save(lstm.state_dict(), LSTM_WEIGHTS_PATH)
    with open(SCALER_PATH, "wb") as fh:
        pickle.dump(scaler, fh)

    metadata = {
        "feature_nodes": feature_nodes,
        "seq_len": SEQ_LEN,
        "graph_window": GRAPH_WINDOW,
        "graph_topk": GRAPH_TOPK,
        "graph_min_abs": GRAPH_MIN_ABS,
        "horizon_days": HORIZON_DAYS,
        "dropout": DROPOUT,
        "n_nodes": len(feature_nodes),
        "model_version": "v3-dynamic",
        "train_start": TRAIN_START,
        "train_end": TRAIN_END,
        "val_end": VAL_END,
        "test_end": test_df.index[-1].date().isoformat(),
        "trained_on": str(CSV_PATH.name),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pytorch_version": torch.__version__,
        "gat_gate_learned": float(gnn.gat_gate().item()),
        "test_metrics_gnn": gnn_metrics,
        "test_metrics_lstm": lstm_metrics,
        "training_seconds": round(time.time() - t_start, 1),
    }
    with open(METADATA_PATH, "w") as fh:
        json.dump(metadata, fh, indent=2)

    log(f"\n✓ Artifacts saved to {ARTIFACTS_DIR}/")
    log(f"  - {GNN_WEIGHTS_PATH.name}")
    log(f"  - {LSTM_WEIGHTS_PATH.name}")
    log(f"  - {SCALER_PATH.name}")
    log(f"  - {METADATA_PATH.name}")
    log(f"\nTotal elapsed: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
