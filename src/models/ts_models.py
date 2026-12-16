"""Multivariate time-series anomaly detectors for ICS sensor data.

All detectors consume a block ``(B, W+1, N)`` (see ``src/data/windows.py``) and
expose the same interface:

* ``loss(block)``        - scalar training loss (normal data only)
* ``node_errors(block)`` - ``(B, N)`` absolute per-sensor error at the target
  step t (the last row of the block), used for detection and localisation.

Models
------
ZScore / Persistence   parameter-free sanity baselines
MLPForecaster          flattened-window MLP forecaster (no structure)
GRUForecaster          temporal-only recurrent forecaster (LSTM-NDT family)
USAD                   Audibert et al., KDD 2020 (adversarial twin auto-encoder)
GDN                    Deng & Hooi, AAAI 2021 (learned top-k sensor graph +
                       graph attention forecasting)
STGNN                  proposed: GDN-style learned graph attention with a
                       multi-scale temporal convolution encoder and residual
                       (delta) forecasting. Its node embeddings (the learned
                       sensor graph) are the parameters that FedPG keeps
                       client-private (see src/fl/trainer.py).

Normalisation layers are LayerNorm (no running statistics), so every model
state consists of trainable parameters only and federated aggregation is
well defined without FedBN-style special cases.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Detector(nn.Module):
    kind = "forecast"            # or "reconstruct" / "static"
    trainable = True

    def configure_optimizers(self, lr: float, weight_decay: float):
        return [torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)]

    def training_step(self, block, optimizers, epoch: int, autocast, prox_fn=None) -> float:
        """One optimisation step; returns the data loss (without proximal term)."""
        opt = optimizers[0]
        opt.zero_grad(set_to_none=True)
        with autocast():
            loss = self.loss(block)
        total = loss + prox_fn() if prox_fn is not None else loss
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        opt.step()
        return float(loss.detach())

    # -- forecasting default ------------------------------------------------
    def forward(self, history: torch.Tensor) -> torch.Tensor:  # (B, W, N) -> (B, N)
        raise NotImplementedError

    def loss(self, block):
        pred = self(block[:, :-1]).float()
        return F.mse_loss(pred, block[:, -1].float())

    @torch.no_grad()
    def node_errors(self, block):
        pred = self(block[:, :-1]).float()
        return (pred - block[:, -1].float()).abs()


# ---------------------------------------------------------------------------
# Parameter-free baselines
# ---------------------------------------------------------------------------
class ZScore(Detector):
    """|x_t| in standardised units: 'how far from the training mean'."""
    kind, trainable = "static", False

    def node_errors(self, block):
        return block[:, -1].float().abs()


class Persistence(Detector):
    """|x_t - x_{t-1}|: naive last-value forecaster."""
    kind, trainable = "static", False

    def node_errors(self, block):
        return (block[:, -1] - block[:, -2]).float().abs()


# ---------------------------------------------------------------------------
# Learned baselines
# ---------------------------------------------------------------------------
class MLPForecaster(Detector):
    def __init__(self, n_nodes: int, window: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(window * n_nodes, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_nodes))

    def forward(self, history):
        return self.net(history)


class GRUForecaster(Detector):
    # residual=True forecasts the change from the last observed value, x_hat_t = x_{t-1} + head(h_t) (revision:
    # isolates the residual forecast as the cause of the calibration difference; default False = original model)
    def __init__(self, n_nodes: int, window: int, hidden: int = 128, layers: int = 2, dropout: float = 0.1,
                 residual: bool = False):
        super().__init__()
        self.residual = residual
        self.gru = nn.GRU(n_nodes, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, n_nodes)

    def forward(self, history):
        out, _ = self.gru(history)
        y = self.head(out[:, -1])
        return y + history[:, -1] if self.residual else y


class GRUFactorised(Detector):
    """GRU forecaster with the sensor-specific maps factored out.

    node_in:  sensor space -> latent (Linear N -> H)
    gru:      temporal dynamics in the latent space (sensor-agnostic)
    node_out: latent -> sensor space (Linear H -> N), plus residual x_{t-1}

    The input/output projections are the only parameters indexed by sensor;
    they encode which sensors co-vary (i.e. plant topology) and are the
    parameters FedPG keeps private for this model (prefix "node_"). With
    FedAvg the model is functionally a GRU forecaster with a linear input
    projection, i.e. comparable to GRUForecaster.
    """

    def __init__(self, n_nodes: int, window: int, hidden: int = 128, layers: int = 2, dropout: float = 0.1,
                 residual: bool = True):
        super().__init__()
        self.residual = residual
        self.node_in = nn.Linear(n_nodes, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.node_out = nn.Linear(hidden, n_nodes)

    def forward(self, history):
        out, _ = self.gru(self.node_in(history))
        y = self.node_out(out[:, -1])
        return y + history[:, -1] if self.residual else y


class USAD(Detector):
    """USAD (Audibert et al., KDD 2020) on the W-step window ending at t.

    Architecture and two-phase objective follow the paper/official code:
    encoder sizes in/2, in/4, latent; decoders mirrored; loss weights 1/n and
    1-1/n with n the (1-based) epoch. The sigmoid output layer of the original
    (which assumes min-max scaled inputs) is removed because inputs are
    z-scored. Per-sensor error at step t: alpha*|w-AE1(w)| + beta*|w-AE2(AE1(w))|
    with alpha = beta = 0.5 (paper default).
    """
    kind = "reconstruct"

    def __init__(self, n_nodes: int, window: int, latent: int = 40, alpha: float = 0.5, beta: float = 0.5):
        super().__init__()
        d = n_nodes * window
        self.n, self.w, self.alpha, self.beta = n_nodes, window, alpha, beta
        h1, h2 = d // 2, d // 4

        def dec():
            return nn.Sequential(nn.Linear(latent, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, d))
        self.enc = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, latent), nn.ReLU())
        self.dec1, self.dec2 = dec(), dec()

    def configure_optimizers(self, lr, weight_decay):
        p1 = list(self.enc.parameters()) + list(self.dec1.parameters())
        p2 = list(self.enc.parameters()) + list(self.dec2.parameters())
        return [torch.optim.AdamW(p1, lr=lr, weight_decay=weight_decay),
                torch.optim.AdamW(p2, lr=lr, weight_decay=weight_decay)]

    def _passes(self, w):
        z = self.enc(w)
        w1 = self.dec1(z)
        w2 = self.dec2(z)
        w3 = self.dec2(self.enc(w1))
        return w1, w2, w3

    def training_step(self, block, optimizers, epoch, autocast, prox_fn=None):
        n = max(int(epoch), 1)
        w = block[:, 1:].flatten(1)
        opt1, opt2 = optimizers
        # phase 1: AE1 learns to reconstruct and to fool AE2
        opt1.zero_grad(set_to_none=True)
        with autocast():
            w1, _, w3 = self._passes(w)
            l1 = (1 / n) * F.mse_loss(w1.float(), w.float()) + (1 - 1 / n) * F.mse_loss(w3.float(), w.float())
        (l1 + (prox_fn() if prox_fn else 0.0)).backward()
        opt1.step()
        # phase 2: AE2 learns to reconstruct and to distinguish real from AE1 output
        opt2.zero_grad(set_to_none=True)
        with autocast():
            w1, w2, w3 = self._passes(w)
            l2 = (1 / n) * F.mse_loss(w2.float(), w.float()) - (1 - 1 / n) * F.mse_loss(w3.float(), w.float())
        (l2 + (prox_fn() if prox_fn else 0.0)).backward()
        opt2.step()
        return float(l1.detach())

    def loss(self, block):
        w = block[:, 1:].flatten(1)
        w1, _, w3 = self._passes(w)
        return 0.5 * F.mse_loss(w1.float(), w.float()) + 0.5 * F.mse_loss(w3.float(), w.float())

    @torch.no_grad()
    def node_errors(self, block):
        w = block[:, 1:].flatten(1)
        w1, _, w3 = self._passes(w)
        shape = (-1, self.w, self.n)
        e1 = (w1.float() - w.float()).view(shape)[:, -1].abs()
        e3 = (w3.float() - w.float()).view(shape)[:, -1].abs()
        return self.alpha * e1 + self.beta * e3


# ---------------------------------------------------------------------------
# Graph models
# ---------------------------------------------------------------------------
class TopKGraphAttention(nn.Module):
    """GDN graph attention over a top-k neighbourhood built from node embeddings.

    A_ij = 1 iff j is among the k most cosine-similar embeddings to i (j != i);
    each node also attends to itself. Attention logits follow GDN:
    pi(i,j) = LeakyReLU(a^T [g_i || g_j]), g_i = [v_i || h_i].
    """

    def __init__(self, dim: int, emb_dim: int, topk: int):
        super().__init__()
        self.topk = topk
        self.a_src = nn.Parameter(torch.empty(dim + emb_dim))
        self.a_dst = nn.Parameter(torch.empty(dim + emb_dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        bound = 1 / math.sqrt(dim + emb_dim)
        nn.init.uniform_(self.a_src, -bound, bound)
        nn.init.uniform_(self.a_dst, -bound, bound)

    @staticmethod
    def neighbours(emb: torch.Tensor, k: int) -> torch.Tensor:
        """(N, k+1) neighbour indices, self first. Non-differentiable (as in GDN)."""
        with torch.no_grad():
            e = F.normalize(emb.float(), dim=-1)
            sim = e @ e.t()
            sim.fill_diagonal_(-float("inf"))
            k = min(k, emb.shape[0] - 1)
            nbr = sim.topk(k, dim=-1).indices
            self_idx = torch.arange(emb.shape[0], device=emb.device).unsqueeze(1)
            return torch.cat([self_idx, nbr], dim=1)

    def forward(self, h: torch.Tensor, emb: torch.Tensor, graph: str = "learned"):
        # h: (B, N, D), emb: (N, E)
        B, N, _ = h.shape
        if graph == "none":                       # ablation: no message passing
            return F.relu(h + self.bias), None
        nbr = self.neighbours(emb, self.topk)     # (N, K)
        g = torch.cat([h, emb.unsqueeze(0).expand(B, -1, -1).to(h.dtype)], dim=-1)
        s_src = (g * self.a_src.to(g.dtype)).sum(-1)                     # (B, N)
        s_dst = (g * self.a_dst.to(g.dtype)).sum(-1)                     # (B, N)
        logits = F.leaky_relu(s_src.unsqueeze(-1) + s_dst[:, nbr], 0.2)  # (B, N, K)
        att = torch.softmax(logits.float(), dim=-1).to(h.dtype)
        z = (att.unsqueeze(-1) * h[:, nbr]).sum(2)                       # (B, N, D)
        return F.relu(z + self.bias), nbr


class GDN(Detector):
    """Graph Deviation Network (Deng & Hooi, AAAI 2021).

    Node feature = linear embedding of the sensor's raw W-step window;
    output = MLP(LayerNorm(z_i) * v_i) predicting x_i(t). (Original uses
    BatchNorm; LayerNorm is used here so that the model has no running
    statistics, see module docstring.)
    """

    def __init__(self, n_nodes: int, window: int, dim: int = 64, topk: int = 15, out_hidden: int = 128,
                 graph: str = "learned"):
        super().__init__()
        self.graph = graph
        self.node_emb = nn.Parameter(torch.randn(n_nodes, dim) * (1 / math.sqrt(dim)))
        self.inp = nn.Linear(window, dim, bias=False)
        self.gat = TopKGraphAttention(dim, dim, topk)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, out_hidden), nn.ReLU(), nn.Linear(out_hidden, 1))

    def encode(self, history):                    # (B, W, N) -> (B, N, D)
        return self.inp(history.transpose(1, 2))

    def forward(self, history):
        h = self.encode(history)
        z, _ = self.gat(h, self.node_emb, self.graph)
        z = F.relu(self.norm(z)) * self.node_emb.to(z.dtype)
        return self.out(z).squeeze(-1)

    def learned_graph(self) -> torch.Tensor:
        return TopKGraphAttention.neighbours(self.node_emb, self.gat.topk)


class TemporalConvEncoder(nn.Module):
    """Per-sensor multi-scale temporal encoder (shared across sensors).

    A strided 1-D CNN (receptive field covers the whole window) captures local
    dynamics/rates of change that a single linear map of the window (GDN)
    cannot express non-linearly; a linear skip of the raw window keeps the
    GDN representation as a special case.
    """

    def __init__(self, window: int, dim: int, channels: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, channels // 2, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(channels // 2, channels, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(channels, channels, 3, stride=2, padding=1), nn.GELU(),
        )
        with torch.no_grad():
            L = self.conv(torch.zeros(1, 1, window)).shape[-1]
        self.proj = nn.Linear(channels * L, dim)
        self.skip = nn.Linear(window, dim, bias=False)

    def forward(self, history):                   # (B, W, N) -> (B, N, D)
        B, W, N = history.shape
        x = history.transpose(1, 2)               # (B, N, W)
        c = self.conv(x.reshape(B * N, 1, W)).flatten(1)
        return self.proj(c).view(B, N, -1) + self.skip(x)


class STGNN(Detector):
    """Proposed spatio-temporal graph forecaster used by FedPG.

    Options (for ablations):
      temporal = "conv" | "linear"   (linear == GDN feature extractor)
      graph    = "learned" | "none"  (none == no inter-sensor message passing)
      residual = True | False        (predict x_t - x_{t-1} instead of x_t)
    """

    def __init__(self, n_nodes: int, window: int, dim: int = 64, topk: int = 15, out_hidden: int = 128,
                 temporal: str = "conv", graph: str = "learned", residual: bool = True, channels: int = 32):
        super().__init__()
        self.graph, self.residual = graph, residual
        self.node_emb = nn.Parameter(torch.randn(n_nodes, dim) * (1 / math.sqrt(dim)))
        if temporal == "conv":
            self.encoder = TemporalConvEncoder(window, dim, channels)
        elif temporal == "linear":
            self.encoder = _LinearEncoder(window, dim)
        else:
            raise ValueError(temporal)
        self.gat = TopKGraphAttention(dim, dim, topk)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(2 * dim, out_hidden), nn.GELU(), nn.Linear(out_hidden, 1))

    def forward(self, history):
        h = self.encoder(history)
        z, _ = self.gat(h, self.node_emb, self.graph)
        z = F.gelu(self.norm(z)) * self.node_emb.to(z.dtype)
        y = self.out(torch.cat([z, h], dim=-1)).squeeze(-1)  # local (h) + relational (z) evidence
        if self.residual:
            y = y + history[:, -1]
        return y

    def learned_graph(self) -> torch.Tensor:
        return TopKGraphAttention.neighbours(self.node_emb, self.gat.topk)


class HybridSTGNN(Detector):
    """ST-GNN with a global recurrent context (GRU) - combines the relational
    inductive bias of the learned sensor graph with the joint multivariate
    temporal modelling that made the GRU forecaster the strongest detector.

    Per sensor i at forecast time t:
      h_i  = per-sensor temporal encoder (conv or linear, shared)
      z_i  = graph attention over the learned top-k neighbours (GDN-style)
      c    = GRU over the projected full sensor vector node_in(x_t'), t' < t
      y_i  = MLP([LN(z_i)*v_i , h_i , W_c c * v_i]) + x_{t-1,i}
    Sensor-indexed parameters: node_emb (v, the learned graph) and node_in
    (N -> H input map). Under FedPG both stay private (prefix "node_"); the
    temporal encoder, attention, GRU core and read-out are shared.
    """

    def __init__(self, n_nodes: int, window: int, dim: int = 64, topk: int = 15, out_hidden: int = 128,
                 temporal: str = "conv", hidden: int = 128, gru_layers: int = 2, dropout: float = 0.1,
                 channels: int = 32, residual: bool = True):
        super().__init__()
        self.residual = residual
        self.node_emb = nn.Parameter(torch.randn(n_nodes, dim) * (1 / math.sqrt(dim)))
        self.encoder = TemporalConvEncoder(window, dim, channels) if temporal == "conv" else _LinearEncoder(window, dim)
        self.gat = TopKGraphAttention(dim, dim, topk)
        self.norm = nn.LayerNorm(dim)
        self.node_in = nn.Linear(n_nodes, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=gru_layers, batch_first=True, dropout=dropout)
        self.ctx = nn.Linear(hidden, dim)
        self.out = nn.Sequential(nn.Linear(3 * dim, out_hidden), nn.GELU(), nn.Linear(out_hidden, 1))

    def forward(self, history):                   # (B, W, N) -> (B, N)
        v = self.node_emb
        h = self.encoder(history)                 # (B, N, D)
        z, _ = self.gat(h, v, "learned")
        z = F.gelu(self.norm(z)) * v.to(z.dtype)
        g, _ = self.gru(self.node_in(history))    # (B, W, H)
        c = self.ctx(g[:, -1]).unsqueeze(1) * v.to(h.dtype).unsqueeze(0)   # (B, N, D) node-specific read-out
        y = self.out(torch.cat([z, h, c], dim=-1)).squeeze(-1)
        return y + history[:, -1] if self.residual else y

    def learned_graph(self) -> torch.Tensor:
        return TopKGraphAttention.neighbours(self.node_emb, self.gat.topk)


class _LinearEncoder(nn.Module):
    def __init__(self, window, dim):
        super().__init__()
        self.lin = nn.Linear(window, dim, bias=False)

    def forward(self, history):
        return self.lin(history.transpose(1, 2))


def build_model(name: str, n_nodes: int, window: int, **kw) -> Detector:
    registry = {
        "zscore": ZScore, "persistence": Persistence, "mlp": MLPForecaster, "gru": GRUForecaster,
        "grufact": GRUFactorised, "hybrid": HybridSTGNN,
        "usad": USAD, "gdn": GDN, "stgnn": STGNN,
    }
    cls = registry[name]
    if cls in (ZScore, Persistence):
        return cls()
    return cls(n_nodes=n_nodes, window=window, **kw)
