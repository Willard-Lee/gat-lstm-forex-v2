"""
Dynamic graph construction.

At training time the notebook builds one adjacency per sample (2600+).
At inference we need exactly one — the adjacency built from the most
recent `graph_window` bars.

spearman_corr and build_topk_adj are copy-pasted verbatim from v3
notebook cell 12. build_latest_adjacency is new — it wraps those
helpers for the single-sample case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


# =============================================================================
# Verbatim helpers from v3 notebook §5
# =============================================================================

def spearman_corr(x: np.ndarray) -> np.ndarray:
    """Fast Spearman correlation of columns of x.

    Shape: x is (T, N) -> returns (N, N). Computed as Pearson on ranks.
    """
    ranks = np.apply_along_axis(lambda col: rankdata(col, method="average"), 0, x)
    ranks = ranks - ranks.mean(axis=0, keepdims=True)
    std = ranks.std(axis=0, keepdims=True)
    std[std == 0] = 1
    ranks = ranks / std
    return (ranks.T @ ranks) / len(ranks)


def build_topk_adj(corr_abs: np.ndarray, k: int, min_abs: float) -> np.ndarray:
    """From a (N, N) absolute correlation matrix, build a symmetric top-K
    adjacency with minimum |rho| threshold, self-loops, float32.
    """
    n = corr_abs.shape[0]
    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        scores = corr_abs[i].copy()
        scores[i] = -1  # exclude self
        top_idx = np.argsort(scores)[-k:]
        for j in top_idx:
            if corr_abs[i, j] >= min_abs:
                adj[i, j] = 1.0
    adj = np.maximum(adj, adj.T)  # symmetrise
    np.fill_diagonal(adj, 1.0)
    return adj


# =============================================================================
# Inference-time wrapper
# =============================================================================

def build_latest_adjacency(
    features_df: pd.DataFrame,
    feature_nodes: list[str],
    graph_window: int,
    top_k: int,
    min_abs: float,
) -> np.ndarray:
    """Build the adjacency for the most recent anchor in features_df.

    Uses the last `graph_window` rows of the given feature columns for
    the Spearman correlation. Returns a (N, N) float32 array ready to
    be wrapped in a batch tensor.

    Raises ValueError if there are fewer than 10 rows available (the
    same degenerate threshold the notebook uses, promoted to an error
    here because a single-sample inference has no "fallback to identity"
    option that would be useful to a trader).
    """
    if not set(feature_nodes).issubset(features_df.columns):
        missing = sorted(set(feature_nodes) - set(features_df.columns))
        raise ValueError(f"features_df missing columns: {missing}")

    values = features_df[feature_nodes].values
    window = values[-graph_window:] if len(values) >= graph_window else values

    if window.shape[0] < 10:
        raise ValueError(
            f"graph window has only {window.shape[0]} rows; need ≥10 to "
            f"compute a usable correlation matrix"
        )

    corr = np.abs(spearman_corr(window))
    return build_topk_adj(corr, top_k, min_abs)
