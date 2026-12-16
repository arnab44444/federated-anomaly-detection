"""Figures for the paper (read from results/, nothing hand-typed).

fig_tradeoff.pdf: detection quality (AUC-PR) vs topology leakage (server loop-AUC) of every configuration
in results/leakage*/leakage.json, both datasets. Configurations that upload nothing sensor-indexed (FedPG with
all sensor-indexed parameters private) are drawn at the name-only level 0.5.

Usage: python experiments/paper_figures.py   -> paper/figures/fig_tradeoff.pdf|png
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR, ROOT  # noqa: E402
from src.utils import load_json  # noqa: E402

OUT = ROOT / "paper" / "figures"
SHORT = {"stgnn_fedavg": "ST-GNN FedAvg", "stgnn_fedpg": "ST-GNN FedPG", "grufact_fedavg": "GRU-PG FedAvg",
         "grufact_fedpg": "GRU-PG FedPG", "gru_fedavg": "GRU FedAvg", "gru_fedpg_head": "GRU FedPG (head)",
         "gru_fedpg_full": "GRU FedPG (full)", "mlp_fedavg": "MLP FedAvg"}
# label offsets (points) for crowded points: (dataset, config) -> (dx, dy, ha)
OFFSET = {("HAI 21.03", "gru_fedavg"): (-4, -9, "right"), ("HAI 23.05", "mlp_fedavg"): (-4, -9, "right"),
          ("HAI 23.05", "grufact_fedpg"): (4, 5, "left"), ("HAI 23.05", "stgnn_fedpg"): (4, -3, "left"),
          ("HAI 23.05", "gru_fedpg_full"): (4, -4, "left"), ("HAI 23.05", "gru_fedpg_head"): (4, -9, "left"),
          ("HAI 23.05", "stgnn_fedavg"): (4, 3, "left"),
          ("BATADAL", "gru_fedpg_head"): (-4, 4, "right"), ("BATADAL", "gru_fedavg"): (-4, -9, "right"),
          ("BATADAL", "gru_fedpg_full"): (4, -3, "left"), ("BATADAL", "mlp_fedavg"): (-4, 3, "right"),
          ("BATADAL", "grufact_fedavg"): (4, 2, "left"), ("BATADAL", "grufact_fedpg"): (4, -3, "left")}


def points(path: Path):
    by = defaultdict(list)
    for r in load_json(path):
        by[r["config"]].append(r)
    out = []
    for cfg, runs in by.items():
        leak = [r["server_auc"] for r in runs if r["server_auc"] is not None]
        x = float(np.mean(leak)) if leak else 0.5
        y = float(np.mean([r["detection_auc_pr"] for r in runs]))
        out.append((cfg, x, y, bool(leak), float(np.mean([r["data_corr_auc"] for r in runs])),
                    float(runs[0].get("name_only_attacker_auc", 0.5))))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panels = [(n, d) for n, d in (("HAI 21.03", "leakage"), ("HAI 23.05", "leakage2305"), ("BATADAL", "leakage_batadal"))
              if (RESULTS_DIR / d / "leakage.json").exists()]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.0), sharex=True)
    for ax, (name, sub) in zip(axes, panels):
        pts = points(RESULTS_DIR / sub / "leakage.json")
        raw, name_only = pts[0][4], pts[0][5]
        ax.axvline(0.5, color="0.6", lw=0.8, ls=":")
        if name_only != 0.5:      # BATADAL: tag numbering reveals part of the topology
            ax.axvline(name_only, color="0.35", lw=0.8, ls="-.")
            ax.text(name_only, 0.55, " name-\n number", color="0.3", fontsize=7, va="top",
                    transform=ax.get_xaxis_transform())
        ax.axvline(raw, color="#b5473a", lw=0.8, ls="--")
        ax.text(raw, 0.02, " raw data", color="#b5473a", fontsize=7, va="bottom", transform=ax.get_xaxis_transform())
        ax.text(0.5, 0.99, " name-only" if name_only == 0.5 else " chance", color="0.4", fontsize=7, va="top",
                transform=ax.get_xaxis_transform())
        for cfg, x, y, uploaded, _, _ in pts:
            ax.scatter(x, y, s=22, marker="o" if uploaded else "s",
                       color="#2b5582" if uploaded else "#3c8d4f", zorder=3)
            dx, dy, ha = OFFSET.get((name, cfg), (3, 2, "left"))
            ax.annotate(SHORT.get(cfg, cfg), (x, y), fontsize=6.2, xytext=(dx, dy), textcoords="offset points", ha=ha)
        ys = [p[2] for p in pts]
        pad = 0.08 * (max(ys) - min(ys))
        ax.set_ylim(min(ys) - 1.6 * pad, max(ys) + pad)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("server loop-AUC (topology leakage)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("detection AUC-PR", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_tradeoff.{ext}", dpi=200)
    print("wrote", OUT / "fig_tradeoff.pdf")


if __name__ == "__main__":
    main()
