"""
Model classes for inference.

These classes are copy-pasted VERBATIM from the v3 FYP notebook
(`GAT_LSTM_FYP_DynamicGraph_v3.ipynb`), cells 19 and 25. Any drift —
layer widths, dropout location, activation choice — will break
state-dict loading or, worse, silently produce wrong predictions.

If you retrain with a different architecture, update both the notebook
AND this file in lockstep.

Expected shapes at inference:
    x   : [B, SEQ_LEN, N_NODES, 1]   e.g. [1, 20, 19, 1]
    adj : [B, N_NODES, N_NODES]      e.g. [1, 19, 19]

HybridGATLSTMDyn.forward returns (p_d, p_r, p_v):
    p_d : [B, 1]  direction logit
    p_r : [B, 1]  5-day log-return prediction (raw, not scaled)
    p_v : [B, 2]  two vol quantile outputs; inference uses only p_v[:, 0].abs()
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayerDyn(nn.Module):
    """GAT layer that accepts per-sample adjacency.

    Input adj: [B, N, N] (or [B*S, N, N] after we expand over the seq dim).
    """

    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super().__init__()
        self.out_features = out_features
        self.concat = concat
        self.W = nn.Parameter(torch.empty(in_features, out_features))
        self.a = nn.Parameter(torch.empty(2 * out_features, 1))
        nn.init.xavier_uniform_(self.W, gain=1.414)
        nn.init.xavier_uniform_(self.a, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, adj):
        # h:   [B, N, F_in]
        # adj: [B, N, N]
        Wh = torch.matmul(h, self.W)  # [B, N, F_out]
        B, N, _ = Wh.size()

        Wh_i = Wh.unsqueeze(2).expand(B, N, N, self.out_features)  # [B, N, N, F]
        Wh_j = Wh.unsqueeze(1).expand(B, N, N, self.out_features)
        a_input = torch.cat([Wh_i, Wh_j], dim=3)                   # [B, N, N, 2F]
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(3))  # [B, N, N]

        neg = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, neg)
        attention = F.softmax(attention, dim=2)
        attention = self.dropout(attention)

        h_prime = torch.matmul(attention, Wh)  # [B, N, F_out]
        return (F.elu(h_prime) if self.concat else h_prime), attention


class HybridGATLSTMDyn(nn.Module):
    """v3 architecture:
      - GAT output width reduced 8 -> 4 (halves GAT concat dim from 152 -> 76)
      - Learnable scalar gate `alpha` on the GAT path:
            output = [LSTM ; sigmoid(alpha) * GAT]
        alpha initialised to -2.0 (sigmoid ~ 0.12) so the model starts
        LSTM-dominated and only admits GAT signal if it learns the GAT
        is useful. Critical for regime-shift scenarios where the graph
        structure may be actively misleading.
    """

    def __init__(self, n_nodes, dropout=0.3):
        super().__init__()
        self.embedding = nn.Linear(1, 16)
        self.gat1 = GraphAttentionLayerDyn(16, 16, dropout=dropout, alpha=0.2, concat=True)
        self.gat2 = GraphAttentionLayerDyn(16, 4, dropout=dropout, alpha=0.2, concat=False)
        self.lstm = nn.LSTM(n_nodes, 64, num_layers=2, batch_first=True, dropout=dropout)

        # v3: learnable gate on GAT path, starts near-zero so LSTM leads
        self.gat_gate_logit = nn.Parameter(torch.tensor(-2.0))

        combined_dim = 64 + 4 * n_nodes
        self.head_dir = nn.Sequential(
            nn.Linear(combined_dim, 32), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(32, 1),
        )
        self.head_ret = nn.Sequential(
            nn.Linear(combined_dim, 32), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(32, 1),
        )
        self.head_vol = nn.Sequential(
            nn.Linear(combined_dim, 32), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(32, 2),
        )

    def gat_gate(self):
        """Learned scalar gate in (0, 1). 0 = LSTM-only; 1 = GAT fully admitted."""
        return torch.sigmoid(self.gat_gate_logit)

    def forward(self, x, adj):
        # x:   [B, S, N, 1]
        # adj: [B, N, N]  (per-sample; broadcast across sequence dim)
        B, S, N, F = x.size()

        # ── GAT path with per-sample adjacency ────────────────────────────
        x_emb = self.embedding(x)                  # [B, S, N, 16]
        x_flat = x_emb.view(B * S, N, 16)
        # Expand adj across sequence dim: [B, N, N] -> [B, S, N, N] -> [B*S, N, N]
        adj_bs = adj.unsqueeze(1).expand(B, S, N, N).contiguous().view(B * S, N, N)

        x_gat, _ = self.gat1(x_flat, adj_bs)
        x_gat, _ = self.gat2(x_gat, adj_bs)        # [B*S, N, 4]
        x_gat_out = x_gat.view(B, S, -1)[:, -1, :]  # [B, N*4]

        # Apply learnable gate — model can suppress GAT if graph is misleading
        x_gat_out = self.gat_gate() * x_gat_out

        # ── LSTM path ─────────────────────────────────────────────────────
        x_lstm_in = x.view(B, S, N)
        lstm_out, _ = self.lstm(x_lstm_in)
        x_lstm_out = lstm_out[:, -1, :]             # [B, 64]

        combined = torch.cat([x_lstm_out, x_gat_out], dim=1)
        return self.head_dir(combined), self.head_ret(combined), self.head_vol(combined)


class SimpleLSTM(nn.Module):
    """Baseline LSTM. Identical to notebook §11 — accepts the same
    [B, S, N, 1] input as HybridGATLSTMDyn and squeezes internally,
    so the inference pipeline can reuse one tensor for both models.
    """

    def __init__(self, n_features, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(32, 1),
        )

    def forward(self, x):
        # x: [B, S, N, 1] -> squeeze(-1) -> [B, S, N]
        return self.head(self.lstm(x.squeeze(-1))[0][:, -1, :])
