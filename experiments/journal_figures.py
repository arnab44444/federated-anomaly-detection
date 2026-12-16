"""Figures for the journal manuscript (paper_journal/figures). Every number is read from results/.

fig1_workflow       colour-coded pipeline of the study (drawn, no data)
fig3_leak_blocks    loop-AUC per uploaded sensor-indexed block, three datasets (results/leakage*/components.json)
fig4_pr_roc         ROC and PR curves on HAI 21.03 (seed 0, client 1; *_scores.npz of the main suite)
fig5_confusion      row-normalised confusion matrices at the validation threshold, summed over seeds and
                    clients (per-client confusion counts in the result JSONs)
fig6_curves         validation MSE per communication round (HAI 21.03, mean over seeds)
fig7_sensitivity    component ablation, uplink compression and data-scarce sites (HAI 21.03)

Usage: python experiments/journal_figures.py
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "paper_journal" / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})


# Okabe-Ito colours (colour-blind safe), one colour per model family and per dataset in every figure;
# training regimes are told apart by line style (FedAvg solid, FedPG dashed, local dotted).
FAM = {"GRU": "#0072B2", "MLP": "#CC79A7", "ST-GNN": "#009E73", "GDN": "#D55E00", "USAD": "#E69F00",
       "GRU-PG": "#56B4E9", "Hybrid": "#7B4FA0", "base": "#7F7F7F"}
DSC = {"HAI 21.03": "#0072B2", "HAI 23.05": "#E69F00", "BATADAL": "#009E73"}
INK = "#333333"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def runs(d, name):
    return [load(p) for p in sorted(glob.glob(str(R / d / f"{name}__seed*.json")))]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")          # vector version (IJCIP artwork guidelines)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ Fig. 1 workflow (colour-coded stages)
def fig_workflow():
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 60)
    ax.axis("off")
    W, H = 30, 13
    X = [2, 35.5, 69]
    Y = [44, 24, 4]

    # stage groups (Okabe-Ito hues, colour-blind safe): edge colour, light fill
    G = {"data": ("#0072B2", "#E3F0FA"), "train": ("#009E73", "#E0F4EE"),
         "adv": ("#D55E00", "#FCE9DD"), "det": ("#7B4FA0", "#EFE7F6")}

    def box(c, r, title, lines, grp, dashed=False):
        x, y = X[c], Y[r]
        ec, fc = G[grp]
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc,
                                    ec=ec, lw=1.3, ls="--" if dashed else "-"))
        ax.add_patch(FancyBboxPatch((x, y + H - 4.6), W, 4.6, boxstyle="round,pad=0.3,rounding_size=1.0", fc=ec,
                                    ec=ec, lw=1.3, ls="-"))      # solid title band; the dashed outline marks the box
        ax.text(x + W / 2, y + H - 2.3, title, ha="center", va="center", fontsize=6.5, weight="bold", color="white")
        ax.text(x + W / 2, y + (H - 4.9) / 2, chr(10).join(lines), ha="center", va="center", fontsize=5.9,
                linespacing=1.35, color="#1A1A1A")

    def arrow(x0, y0, x1, y1, color="#404040"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0,
                                                                    shrinkA=0, shrinkB=0))

    box(0, 0, "1. Datasets", ["HAI 21.03, HAI 23.05 (ICS testbed)", "BATADAL (C-Town water network)"], "data")
    box(1, 0, "2. Audit and labelling", ["label alignment, attack timelines,", "constant channels removed"], "data")
    box(2, 0, "3. Federated clients", ["contiguous periods: 6 / 8 / 4 sites", "pooled mean/std from (n, Σx, Σx²)",
                                       "windows; last 10% = validation"], "data")
    box(2, 1, "4. Detectors", ["MLP, GRU, GRU-PG, USAD, GDN,", "ST-GNN, Hybrid ST-GNN-GRU"], "train")
    box(1, 1, "5. Training regimes (20 rounds)", ["FedAvg | FedPG (sensor-indexed", "parameters stay on site) | local-only"], "train")
    box(0, 1, "6. Server view (threat model)", ["per-client uploads $w_k = w + u_k$,", "or only the aggregate (secure agg.)"],
        "adv", dashed=True)
    box(0, 2, "7. Topology-leakage evaluation", ["similarity, inversion and model-query", "attackers → loop-AUC", "vs. documented control loops"], "adv")
    box(1, 2, "8. Per-site calibration", ["validation median and IQR,", "max over sensors, smoothing,", "τ = max validation score"], "det")
    box(2, 2, "9. Detection evaluation", ["AUC-ROC, AUC-PR, event recall,", "per-site FPR, AC@k"], "det")
    # arrows: row 0 left->right, down to row 1 (right), row 1 right->left, row 1 -> row 2
    arrow(X[0] + W + 0.4, Y[0] + H / 2, X[1] - 0.4, Y[0] + H / 2)
    arrow(X[1] + W + 0.4, Y[0] + H / 2, X[2] - 0.4, Y[0] + H / 2)
    arrow(X[2] + W / 2, Y[0] - 0.4, X[2] + W / 2, Y[1] + H + 0.4)
    arrow(X[2] - 0.4, Y[1] + H / 2, X[1] + W + 0.4, Y[1] + H / 2)
    arrow(X[1] - 0.4, Y[1] + H / 2, X[0] + W + 0.4, Y[1] + H / 2, color="#D55E00")
    arrow(X[0] + W / 2, Y[1] - 0.4, X[0] + W / 2, Y[2] + H + 0.4, color="#D55E00")
    arrow(X[1] + W / 2, Y[1] - 0.4, X[1] + W / 2, Y[2] + H + 0.4)
    arrow(X[1] + W + 0.4, Y[2] + H / 2, X[2] - 0.4, Y[2] + H / 2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=G[k][1], ec=G[k][0], lw=1.3, label=l) for k, l in
                       [("data", "Data preparation"), ("train", "Models and federated training"),
                        ("adv", "Adversary view and leakage evaluation"), ("det", "Calibration and detection evaluation")]],
              loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2, frameon=False, fontsize=6.2, handlelength=1.6,
              columnspacing=2.0)
    save(fig, "fig1_workflow")


# ------------------------------------------------------------------ Fig. 3 leakage per block
def fig_leak_blocks():
    sets = [("HAI 21.03", "leakage"), ("HAI 23.05", "leakage2305"), ("BATADAL", "leakage_batadal")]
    order = [("stgnn_fedavg", "node_emb", "ST-GNN\nnode emb."), ("grufact_fedavg", "node_in (input map)", "GRU-PG\ninput map"),
             ("grufact_fedavg", "node_out (output map)", "GRU-PG\noutput map"),
             ("gru_fedavg", "gru.weight_ih_l0 (input weights)", "GRU\ninput weights"),
             ("gru_fedavg", "head (output layer)", "GRU\noutput layer"),
             ("mlp_fedavg", "net.1 (input layer, all time steps)", "MLP\ninput layer"),
             ("mlp_fedavg", "net.6 (output layer)", "MLP\noutput layer")]
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    width = 0.26
    hatches = ["", "////", "...."]
    plt.rcParams["hatch.color"] = "white"
    x = np.arange(len(order))
    for j, (lab, d) in enumerate(sets):
        comp = {(r["config"], r["component"]): r for r in load(R / d / "components.json")}
        lk = load(R / d / "leakage.json")
        m = [comp[(c, b)]["mean"] for c, b, _ in order]
        s = [comp[(c, b)]["std"] for c, b, _ in order]
        ax.bar(x + (j - 1) * width, m, width, yerr=s, capsize=1.5, color=DSC[lab],
               edgecolor="white", lw=0.4, hatch=hatches[j], label=lab, error_kw=dict(lw=0.6))
        raw = float(np.mean([r["data_corr_auc"] for r in lk]))
        ax.hlines(raw, -0.5, len(order) - 0.5, colors=DSC[lab], linestyles=["--", "-.", ":"][j], lw=1.0,
                  label=f"raw data, {lab} ({raw:.3f})")
    nm = load(R / "leakage_batadal" / "leakage.json")[0]["name_only_attacker_auc"]
    ax.hlines(nm, -0.5, len(order) - 0.5, colors=INK, linestyles=(0, (1, 1)), lw=0.8,
              label=f"name-number attacker, BATADAL ({nm:.3f})")
    ax.axhline(0.5, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([o[2] for o in order])
    ax.set_ylabel("server loop-AUC (FedAvg)")
    ax.set_ylim(0.45, 0.82)
    ax.legend(ncol=3, loc="upper left", frameon=False)
    save(fig, "fig3_leak_blocks")


# ------------------------------------------------------------------ Fig. 4 ROC / PR (HAI 21.03)
def fig_pr_roc():
    models = [("gru_fedavg", "GRU FedAvg", "-", FAM["GRU"]), ("gru_local", "GRU local", ":", FAM["GRU"]),
              ("mlp_fedavg", "MLP FedAvg", "-", FAM["MLP"]), ("stgnn_fedavg", "ST-GNN FedAvg", "-", FAM["ST-GNN"]),
              ("stgnn_fedpg", "ST-GNN FedPG", "--", FAM["ST-GNN"]), ("gdn_fedavg", "GDN FedAvg", "-", FAM["GDN"]),
              ("gdn_fedpg", "GDN FedPG", "--", FAM["GDN"]), ("usad_fedavg", "USAD FedAvg", "-", FAM["USAD"]),
              ("persistence", "Persistence", "-.", FAM["base"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for n, lab, ls, c in models:
        z = np.load(R / "hai" / "main" / f"{n}__seed0_scores.npz")
        s, y = z["scores"], z["y"]
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        axes[0].plot(fpr, tpr, ls=ls, color=c, lw=1.2, label=lab)
        axes[1].plot(r, p, ls=ls, color=c, lw=1.2, label=lab)
    axes[0].plot([0, 1], [0, 1], color="0.75", lw=0.6, ls=":")
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[0].set_title("(a) ROC")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("(b) Precision-recall")
    for a in axes:
        a.grid(alpha=0.25, lw=0.5)
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig4_pr_roc")


# ------------------------------------------------------------------ Fig. 5 confusion matrices
def fig_confusion():
    rows = [("HAI 21.03", "hai/main"), ("HAI 23.05", "hai2305/main"), ("BATADAL", "batadal/main")]
    cols = [("gru_fedavg", "GRU FedAvg"), ("gru_fedpg_full", "GRU FedPG (full)"), ("stgnn_fedpg", "ST-GNN FedPG")]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(6.0, 5.6))
    for i, (dlab, d) in enumerate(rows):
        for j, (n, clab) in enumerate(cols):
            tn = fp = fn = tp = 0
            for r in runs(d, n):
                for c in r["eval"]["per_client"]:
                    cm = c["main"]["confusion"]
                    tn += cm["tn"]; fp += cm["fp"]; fn += cm["fn"]; tp += cm["tp"]
            M = np.array([[tn / (tn + fp), fp / (tn + fp)], [fn / (fn + tp), tp / (fn + tp)]])
            ax = axes[i, j]
            ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{M[a, b]:.3f}", ha="center", va="center", fontsize=8,
                            color="white" if M[a, b] > 0.5 else "black")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["pred. normal", "pred. attack"] if i == len(rows) - 1 else ["", ""])
            ax.set_yticklabels(["normal", "attack"] if j == 0 else ["", ""])
            if i == 0:
                ax.set_title(clab)
            if j == 0:
                ax.set_ylabel(dlab)
    fig.tight_layout()
    save(fig, "fig5_confusion")


# ------------------------------------------------------------------ Fig. 6 validation curves
def fig_curves():
    models = [("gru_fedavg", "GRU FedAvg", "-", FAM["GRU"]), ("gru_fedpg_full", "GRU FedPG (full)", "--", FAM["GRU"]),
              ("gru_local", "GRU local", ":", FAM["GRU"]), ("stgnn_fedavg", "ST-GNN FedAvg", "-", FAM["ST-GNN"]),
              ("stgnn_fedpg", "ST-GNN FedPG", "--", FAM["ST-GNN"]), ("stgnn_local", "ST-GNN local", ":", FAM["ST-GNN"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for n, lab, ls, c in models:
        rs = runs("hai/main", n)
        tr = np.array([[h["train_loss"] for h in r["history"]] for r in rs])
        va = np.array([[h["val_loss"] for h in r["history"]] for r in rs])
        x = np.arange(1, tr.shape[1] + 1)
        axes[0].plot(x, tr.mean(0), ls=ls, color=c, lw=1.2, label=lab)
        axes[1].plot(x, va.mean(0), ls=ls, color=c, lw=1.2, label=lab)
        axes[1].fill_between(x, va.mean(0) - va.std(0), va.mean(0) + va.std(0), color=c, alpha=0.12, lw=0)
    for a, t in zip(axes, ("(a) training loss (MSE)", "(b) validation loss (MSE)")):
        a.set_xlabel("communication round")
        a.set_title(t)
        a.set_yscale("log")
        a.grid(alpha=0.25, lw=0.5)
    axes[1].legend(frameon=False, ncol=2)
    save(fig, "fig6_curves")


# ------------------------------------------------------------------ Fig. 7 sensitivity (HAI 21.03)
def mean_metric(d, n, key):
    v = [r["eval"]["summary"][key]["mean"] for r in runs(d, n)]
    return float(np.mean(v)), float(np.std(v)), len(v)


def fig_sensitivity():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    # (a) ablation
    variants = [("Full model", "main", "stgnn_fedpg", "main.auc_pr"),
                ("− smoothing", "main", "stgnn_fedpg", "nosmooth.auc_pr"),
                ("− robust norm.", "main", "stgnn_fedpg", "rawerr.auc_pr"),
                ("− graph", "ablation", "fedpg_no_graph", "main.auc_pr"),
                ("− residual", "ablation", "fedpg_no_residual", "main.auc_pr"),
                ("linear encoder", "ablation", "fedpg_linear_temporal", "main.auc_pr")]
    vals = [mean_metric(f"hai/{d}", n, k) for _, d, n, k in variants]
    y = np.arange(len(variants))[::-1]
    axes[0].barh(y, [v[0] for v in vals], xerr=[v[1] for v in vals],
                 color=[FAM["ST-GNN"]] + ["#8FD3BC"] * (len(vals) - 1), edgecolor="white", lw=0.4,
                 capsize=1.5, error_kw=dict(lw=0.6))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([v[0] for v in variants])
    axes[0].set_xlabel("AUC-PR")
    axes[0].set_title("(a) ST-GNN FedPG components")
    # (b) compression
    comm = [("fp32", "main", "stgnn_fedpg"), ("int8", "comm", "fedpg_int8"), ("top-10%", "comm", "fedpg_top10"),
            ("top-1%", "comm", "fedpg_top1"), ("top-1%, no EF", "comm", "fedpg_top1_noef")]
    for lab, d, n in comm:
        rs = runs(f"hai/{d}", n)
        mb = float(np.mean([r["total_uplink_MB"] for r in rs]))
        m, s, _ = mean_metric(f"hai/{d}", n, "main.auc_pr")
        axes[1].errorbar(mb, m, yerr=s, fmt="o" if "no EF" not in lab else "x", color=FAM["ST-GNN"], ms=4, capsize=1.5,
                         lw=0.6)
        off = {"int8": (4, 6), "top-10%": (-4, -12), "fp32": (4, 4), "top-1%": (4, 4), "top-1%, no EF": (4, 4)}[lab]
        axes[1].annotate(lab, (mb, m), xytext=off, textcoords="offset points", fontsize=6.5,
                         ha="right" if off[0] < 0 else "left")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("total uplink (MB, log)")
    axes[1].set_ylabel("AUC-PR")
    axes[1].set_title("(b) uplink compression")
    # (c) data-scarce sites
    lines = [("gru_local", "GRU local", ":", FAM["GRU"]), ("gru_fedavg", "GRU FedAvg", "-", FAM["GRU"]),
             ("stgnn_local", "ST-GNN local", ":", FAM["ST-GNN"]), ("stgnn_fedavg", "ST-GNN FedAvg", "-", FAM["ST-GNN"]),
             ("stgnn_fedpg", "ST-GNN FedPG", "--", FAM["ST-GNN"])]
    for n, lab, ls, c in lines:
        xs = [1, 4]
        ms = [mean_metric("hai/scarce", f"{h}h__{n}", "main.auc_pr")[0] for h in xs]
        axes[2].plot(xs, ms, ls=ls, color=c, marker="o", ms=3.5, lw=1.2, label=lab)
    axes[2].set_xticks([1, 4])
    axes[2].set_xticklabels(["1 h", "4 h"])
    axes[2].set_xlabel("normal history per site")
    axes[2].set_ylabel("AUC-PR")
    axes[2].set_title("(c) data-scarce sites")
    for a in axes:
        a.grid(alpha=0.25, lw=0.5)
    h, lab = axes[2].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig7_sensitivity")


def fig_site_fpr():
    """Point-wise FPR of every site (seed x client) at its validation threshold, validation-tuned configurations."""
    sets = [("HAI 21.03", "hai/tuned", "hai/main"), ("HAI 23.05", "hai2305/tuned", "hai2305/main"),
            ("BATADAL", "batadal/tuned", "batadal/main")]
    nl = chr(10)
    models = [("gru_fedavg", f"GRU{nl}FedAvg"), ("gru_fedpg_full", f"GRU{nl}FedPG"), ("gru_local", f"GRU{nl}local"),
              ("stgnn_fedpg", f"ST-GNN{nl}FedPG"), ("hybrid_fedpg", f"Hyb.{nl}FedPG"), ("hybrid_local", f"Hyb.{nl}local"),
              ("gdn_fedpg", f"GDN{nl}FedPG")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (lab, dt, dm) in zip(axes, sets):
        fam = {"gru": FAM["GRU"], "stgnn": FAM["ST-GNN"], "hybrid": FAM["Hybrid"], "gdn": FAM["GDN"]}
        for i, (n, ml) in enumerate(models):
            rs = runs(dt, n) or runs(dm, n)
            f = [c["main"]["confusion"]["fp"] / (c["main"]["confusion"]["fp"] + c["main"]["confusion"]["tn"])
                 for r in rs for c in r["eval"]["per_client"]]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(f)), np.maximum(f, 1e-4), s=9, color=fam[n.split("_")[0]], alpha=0.75, lw=0)
            ax.hlines(np.median(f), i - 0.3, i + 0.3, color=INK, lw=1.4)
        ax.axhline(0.2, color="#D55E00", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m[1] for m in models], fontsize=5.0)
        ax.set_title(lab)
        ax.grid(alpha=0.25, lw=0.5, axis="y")
    axes[0].set_ylabel("false-positive rate per site (log)")
    fig.tight_layout()
    save(fig, "fig8_site_fpr")




def family(cfg):
    return {"gru": "GRU", "grufact": "GRU-PG", "mlp": "MLP", "stgnn": "ST-GNN", "gdn": "GDN", "hybrid": "Hybrid",
            "usad": "USAD"}.get(cfg.split("_")[0], "base")


def fig_tradeoff_journal():
    """Journal-sized version of paper/figures/fig_tradeoff (same data and labels, readable at 6.5 in width).
    Colour = model family; circle = sensor-indexed parameters uploaded, square = nothing sensor-indexed uploaded."""
    import paper_figures as P
    global NAMES
    NAMES = {**P.SHORT, "gdn_fedavg": "GDN FedAvg", "hybrid_fedavg": "Hybrid FedAvg"}
    panels = [("HAI 21.03", "leakage"), ("HAI 23.05", "leakage2305"), ("BATADAL", "leakage_batadal")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.7))
    for ax, (name, sub) in zip(axes, panels):
        pts = P.points(R / sub / "leakage.json")
        raw, name_only = pts[0][4], pts[0][5]
        ax.axvline(0.5, color="0.6", lw=0.7, ls=":")
        if name_only != 0.5:
            ax.axvline(name_only, color="0.35", lw=0.7, ls="-.")
        ax.axvline(raw, color=INK, lw=0.9, ls="--")
        for cfg, x, y, uploaded, _, _ in pts:
            ax.scatter(x, y, s=16 if uploaded else 18, marker="o" if uploaded else "s", color=FAM[family(cfg)],
                       edgecolor="white", lw=0.5, zorder=3)
            J_OFF = {("HAI 23.05", "grufact_fedpg"): (4, 3, "left"), ("HAI 23.05", "stgnn_fedpg"): (4, -3.5, "left"),
                     ("HAI 23.05", "gru_fedpg_full"): (4, -3.5, "left"), ("HAI 23.05", "grufact_fedavg"): (8, 3, "left"),
                     ("HAI 23.05", "hybrid_fedavg"): (4, -4.5, "left"), ("HAI 23.05", "stgnn_fedavg"): (4, -3.5, "left"),
                     ("HAI 23.05", "gru_fedpg_head"): (0, -8.5, "center"), ("HAI 23.05", "gdn_fedavg"): (4, 3, "left"),
                     ("HAI 21.03", "gdn_fedavg"): (-4, 3, "right"), ("HAI 21.03", "stgnn_fedavg"): (4, 0, "left"),
                     ("HAI 21.03", "stgnn_fedpg"): (4, -4, "left"),
                     ("BATADAL", "gru_fedavg"): (4, -8, "left"), ("BATADAL", "gru_fedpg_head"): (0, 6, "center")}
            dx, dy, ha = J_OFF.get((name, cfg)) or tuple(v * 0.7 if i < 2 else v for i, v in enumerate(P.OFFSET.get((name, cfg), (3, 2, "left"))))
            ax.annotate(NAMES.get(cfg, cfg), (x, y), fontsize=5.0, xytext=(dx, dy), textcoords="offset points", ha=ha)
        ys = [q[2] for q in pts]
        pad = 0.08 * (max(ys) - min(ys))
        ax.set_ylim(min(ys) - 1.6 * pad, max(ys) + 2.2 * pad)
        ax.set_xlim(0.48, 0.78)
        ax.set_title(name)
        ax.set_xlabel("server loop-AUC")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("detection AUC-PR")
    from matplotlib.lines import Line2D
    fams = ["GRU", "GRU-PG", "MLP", "ST-GNN", "GDN", "Hybrid"]
    h = [Line2D([], [], color="0.6", ls=":", lw=0.8), Line2D([], [], color=INK, ls="--", lw=0.9),
         Line2D([], [], color="0.35", ls="-.", lw=0.8),
         Line2D([], [], marker="o", ls="", color="0.45", ms=4), Line2D([], [], marker="s", ls="", color="0.45", ms=4)]
    h += [Line2D([], [], marker="o", ls="", color=FAM[f], ms=4.5) for f in fams]
    fig.legend(h, ["chance (names ignored)", "raw site data", "name-number attacker (BATADAL)",
                   "sensor-indexed parameters uploaded", "nothing sensor-indexed uploaded (FedPG)"] + fams,
               loc="lower center", ncol=4, frameon=False, fontsize=6.0, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, "fig2_tradeoff")


if __name__ == "__main__":
    fig_site_fpr()
    fig_workflow()
    fig_leak_blocks()
    fig_pr_roc()
    fig_confusion()
    fig_curves()
    fig_sensitivity()
    fig_tradeoff_journal()
