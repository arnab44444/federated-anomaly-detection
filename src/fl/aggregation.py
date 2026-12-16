"""Server-side aggregation rules over client updates.

All rules operate on a stacked update matrix ``U`` of shape (K, D), where row
k is client k's flattened update of the *shared* parameters (w_k - w_global).

fedavg        sample-size weighted mean (McMahan et al., 2017)
median        coordinate-wise median (Yin et al., ICML 2018); for even K the
              mean of the two middle values
trimmed_mean  coordinate-wise beta-trimmed mean (Yin et al., ICML 2018)
krum          (multi-)Krum (Blanchard et al., NeurIPS 2017): score_i = sum of
              squared distances to its K-f-2 nearest neighbours; average the m
              lowest-scoring updates (m=1: classic Krum)
"""
from __future__ import annotations

import math

import torch


def fedavg(U: torch.Tensor, weights) -> torch.Tensor:
    w = torch.as_tensor(weights, dtype=U.dtype, device=U.device)
    w = w / w.sum()
    return (w.unsqueeze(1) * U).sum(0)


def median(U: torch.Tensor) -> torch.Tensor:
    K = U.shape[0]
    s, _ = torch.sort(U, dim=0)
    if K % 2:
        return s[K // 2]
    return 0.5 * (s[K // 2 - 1] + s[K // 2])


def trimmed_mean(U: torch.Tensor, beta: float = 0.2) -> torch.Tensor:
    K = U.shape[0]
    m = int(math.floor(beta * K))
    if K - 2 * m < 1:
        raise ValueError(f"trimmed mean with K={K}, beta={beta} trims everything")
    s, _ = torch.sort(U, dim=0)
    return s[m:K - m].mean(0)


def krum(U: torch.Tensor, f: int = 1, m: int = 1) -> tuple[torch.Tensor, list[int]]:
    K = U.shape[0]
    n_near = K - f - 2
    if n_near < 1:
        raise ValueError(f"Krum needs K > f + 2 (K={K}, f={f})")
    d = torch.cdist(U.float(), U.float()).pow(2)                  # (K, K)
    d.fill_diagonal_(float("inf"))
    scores = torch.sort(d, dim=1).values[:, :n_near].sum(1)
    sel = torch.argsort(scores)[:m].tolist()
    return U[sel].mean(0), sel


def aggregate(U: torch.Tensor, weights, method: str = "fedavg", **kw) -> tuple[torch.Tensor, dict]:
    info: dict = {}
    if method == "fedavg":
        return fedavg(U, weights), info
    if method == "median":
        return median(U), info
    if method == "trimmed_mean":
        return trimmed_mean(U, kw.get("beta", 0.2)), info
    if method in ("krum", "multikrum"):
        m = 1 if method == "krum" else kw.get("m", max(1, U.shape[0] - kw.get("f", 1)))
        agg, sel = krum(U, kw.get("f", 1), m)
        info["selected"] = sel
        return agg, info
    raise ValueError(method)
