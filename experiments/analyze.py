"""Build every table, statistic and figure from the result JSON files.

Nothing here is hand-typed: all numbers are read from results/. Missing
result files are reported and skipped.

Usage: python experiments/analyze.py   -> results/tables/*.md|csv, results/figures/*.png
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR  # noqa: E402
from src.utils import load_json, save_json  # noqa: E402

HAI = RESULTS_DIR / "hai"
TAB = RESULTS_DIR / "tables"
FIG = RESULTS_DIR / "figures"
PROPOSED = "stgnn_fedpg"   # reference configuration of the paired tests (privacy-preserving ST-GNN); NOT the best detector
LABELS = {
    "zscore": "Z-score (no model)", "persistence": "Persistence (no model)", "iforest_central": "Isolation Forest (central)",
    "mlp_fedavg": "MLP-forecaster + FedAvg", "gru_fedavg": "GRU-forecaster + FedAvg",
    "gru_local": "GRU local-only", "gru_fedpg_head": "GRU + FedPG (private output layer)", "gru_fedpg_full": "GRU + FedPG (private input & output weights)", "usad_fedavg": "USAD + FedAvg",
    "gdn_fedavg": "GDN + FedAvg", "gdn_fedpg": "GDN + FedPG (private graph)", "stgnn_fedavg": "ST-GNN + FedAvg",
    "stgnn_fedprox": "ST-GNN + FedProx", "stgnn_fedpg": "ST-GNN + FedPG (private graph)", "stgnn_local": "ST-GNN local-only",
    "grufact_fedavg": "GRU-PG model + FedAvg", "grufact_fedpg": "GRU-PG + FedPG (private sensor maps)",
    "grufact_local": "GRU-PG model local-only", "grufact_central": "GRU-PG model centralised (ref.)",
    "gdn_central": "GDN centralised (ref.)", "usad_central": "USAD centralised (ref.)", "gru_central": "GRU centralised (ref.)", "stgnn_central": "ST-GNN centralised (ref.)",
}
COLS = [("main.auc_roc", "AUC-ROC"), ("main.auc_pr", "AUC-PR"), ("main.f1", "F1@τ"), ("main.precision", "Prec@τ"),
        ("main.recall", "Rec@τ"), ("main.event_recall", "Event recall"),
        ("main.false_alarm_episodes_per_hour", "FA episodes/h"), ("main.mean_delay_s", "Delay (s)"),
        ("localisation.ac@1", "AC@1"), ("localisation.ac@2", "AC@2")]


def load_suite(suite: str) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for p in sorted((HAI / suite).glob("*__seed*.json")):
        name = p.stem.split("__seed")[0]
        out[name].append(load_json(p))
    return out


def seed_values(runs, key):
    return np.array([r["eval"]["summary"][key]["mean"] for r in runs if key in r["eval"]["summary"]])


def fmt(v):
    return "–" if len(v) == 0 or np.all(np.isnan(v)) else f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}"


def table(runs_by_name, names, cols=COLS, extra=True) -> pd.DataFrame:
    rows = []
    for n in names:
        runs = runs_by_name.get(n)
        if not runs:
            continue
        row = {"Method": LABELS.get(n, n), "seeds": len(runs)}
        for key, lab in cols:
            row[lab] = fmt(seed_values(runs, key))
        if extra:
            row["Uplink MB (total)"] = f"{np.mean([r.get('total_uplink_MB', 0) for r in runs]):.1f}"
            row["Train s"] = f"{np.mean([r.get('train_time_s', 0) for r in runs]):.0f}"
        rows.append(row)
    return pd.DataFrame(rows)


def write(df: pd.DataFrame, name: str, note: str = ""):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    with open(TAB / f"{name}.md", "w", encoding="utf-8") as f:
        if note:
            f.write(note + "\n\n")
        f.write(df.to_markdown(index=False))
    print(f"\n## {name}\n{note}\n{df.to_markdown(index=False)}")


# ---------------------------------------------------------------- statistics
def paired_tests(main: dict, metric="main.auc_pr") -> pd.DataFrame:
    """Proposed vs each method: paired over seeds (t-test, n=seeds) and over
    (seed, client) pairs (Wilcoxon; clients share the test set, so these
    pairs are not independent -> indicative only)."""
    rows = []
    prop = {r["seed"]: r for r in main.get(PROPOSED, [])}
    for n, runs in main.items():
        if n == PROPOSED:
            continue
        pairs, cpairs = [], []
        for r in runs:
            if r["seed"] not in prop:
                continue
            a = prop[r["seed"]]["eval"]["summary"].get(metric, {}).get("mean")
            b = r["eval"]["summary"].get(metric, {}).get("mean")
            if a is None or b is None:
                continue
            pairs.append((a, b))
            pa = [_get(c, metric) for c in prop[r["seed"]]["eval"]["per_client"]]
            pb = [_get(c, metric) for c in r["eval"]["per_client"]]
            if len(pb) == len(pa):
                cpairs += list(zip(pa, pb))
        if len(pairs) < 2:
            continue
        a, b = np.array(pairs).T
        t_p = stats.ttest_rel(a, b).pvalue if np.std(a - b) > 0 else np.nan
        w_p = np.nan
        if len(cpairs) >= 6:
            ca, cb = np.array(cpairs).T
            if np.any(ca != cb):
                w_p = stats.wilcoxon(ca, cb).pvalue
        rows.append({"vs": LABELS.get(n, n), "Δ (ST-GNN FedPG − other)": f"{np.mean(a - b):+.4f}",
                     "paired t-test p (seeds)": f"{t_p:.3g}", "Wilcoxon p (seed×client, indicative)": f"{w_p:.3g}",
                     "n seeds": len(pairs)})
    return pd.DataFrame(rows)


def _get(d, dotted):
    for k in dotted.split("."):
        d = d[k]
    return d


def event_hits(runs) -> np.ndarray | None:
    """Per-event localisation hit@1 averaged over seeds and clients (50 events)."""
    acc = defaultdict(list)
    for r in runs:
        for c in r["eval"]["per_client"]:
            for ev in c.get("localisation_events", []):
                acc[(ev["segment"], ev["start"])].append(float(ev["pred"][0] in ev["gt"]))
    if not acc:
        return None
    keys = sorted(acc)
    return np.array([np.mean(acc[k]) for k in keys])


def localisation_tests(main: dict) -> pd.DataFrame:
    rows = []
    hp = event_hits(main.get(PROPOSED, []))
    if hp is None:
        return pd.DataFrame()
    for n, runs in main.items():
        if n == PROPOSED:
            continue
        h = event_hits(runs)
        if h is None or len(h) != len(hp):
            continue
        p = stats.wilcoxon(hp, h).pvalue if np.any(hp != h) else np.nan
        rows.append({"vs": LABELS.get(n, n), "AC@1 ST-GNN FedPG": f"{hp.mean():.3f}", "AC@1 other": f"{h.mean():.3f}",
                     "Wilcoxon p (50 events)": f"{p:.3g}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def fig_convergence(main):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    for n in ["stgnn_fedavg", "stgnn_fedprox", "stgnn_fedpg", "gdn_fedavg", "stgnn_central", "stgnn_local"]:
        runs = main.get(n)
        if not runs:
            continue
        v = np.array([[h["val_loss"] for h in r["history"]] for r in runs])
        x = np.arange(1, v.shape[1] + 1)
        plt.plot(x, v.mean(0), label=LABELS[n])
        plt.fill_between(x, v.mean(0) - v.std(0), v.mean(0) + v.std(0), alpha=0.15)
    plt.xlabel("communication round (epoch for centralised)")
    plt.ylabel("validation MSE (normal data)")
    plt.yscale("log")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG / "convergence.png", dpi=160)
    plt.close()


def fig_train_val(main):
    runs = main.get(PROPOSED)
    if not runs:
        return
    plt.figure(figsize=(5, 3.5))
    for key, lab in (("train_loss", "train"), ("val_loss", "validation")):
        v = np.array([[h[key] for h in r["history"]] for r in runs])
        plt.plot(np.arange(1, v.shape[1] + 1), v.mean(0), label=lab)
    plt.yscale("log")
    plt.xlabel("round")
    plt.ylabel("MSE")
    plt.title("FedPG: training vs validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "train_val_curve.png", dpi=160)
    plt.close()


def fig_roc_pr_timeline():
    files = sorted((HAI / "main").glob("*__seed0_scores.npz"))
    if not files:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for f in files:
        n = f.stem.split("__seed")[0]
        d = np.load(f)
        fpr, tpr, _ = roc_curve(d["y"], d["scores"])
        p, r, _ = precision_recall_curve(d["y"], d["scores"])
        lw = 2.2 if n == PROPOSED else 1.0
        ax[0].plot(fpr, tpr, lw=lw, label=LABELS.get(n, n))
        ax[1].plot(r, p, lw=lw, label=LABELS.get(n, n))
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.6)
    ax[0].set(xlabel="FPR", ylabel="TPR", title="ROC (seed 0, client 1)")
    ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (seed 0, client 1)")
    ax[1].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(FIG / "roc_pr.png", dpi=160)
    plt.close()

    f = HAI / "main" / f"{PROPOSED}__seed0_scores.npz"
    if f.exists():
        d = np.load(f)
        seg = d["seg"]
        m = seg == 1                                  # test2 (20 attack events)
        s, y = d["scores"][m], d["y"][m]
        plt.figure(figsize=(12, 3))
        plt.plot(s, lw=0.4, label="anomaly score")
        plt.axhline(float(d["threshold"]), color="r", lw=0.8, label="threshold (max validation score)")
        top = np.nanpercentile(s, 99.9)
        plt.fill_between(np.arange(len(y)), 0, top, where=y == 1, color="orange", alpha=0.3, label="attack")
        plt.ylim(min(0, s.min()), top)
        plt.xlabel("time step (s), test2")
        plt.legend(fontsize=7, loc="upper right")
        plt.tight_layout()
        plt.savefig(FIG / "score_timeline_test2.png", dpi=160)
        plt.close()


def fig_confusion(main):
    runs = main.get(PROPOSED)
    if not runs:
        return
    cm = np.zeros((2, 2))
    for r in runs:
        for c in r["eval"]["per_client"]:
            cf = c["main"]["confusion"]
            cm += np.array([[cf["tn"], cf["fp"]], [cf["fn"], cf["tp"]]])
    cm_n = cm / cm.sum(1, keepdims=True)
    plt.figure(figsize=(3.6, 3.2))
    plt.imshow(cm_n, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{cm_n[i, j]:.3f}", ha="center", va="center")
    plt.xticks([0, 1], ["pred normal", "pred attack"])
    plt.yticks([0, 1], ["normal", "attack"])
    plt.title("FedPG confusion (row-normalised,\nall seeds & clients)", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "confusion_proposed.png", dpi=160)
    plt.close()


def fig_graph_similarity(main):
    for n in ("stgnn_fedpg", "stgnn_fedavg"):
        runs = [r for r in main.get(n, []) if r.get("learned_graphs")]
        if not runs:
            continue
        G = runs[0]["learned_graphs"]
        K = len(G)
        J = np.zeros((K, K))
        for a in range(K):
            for b in range(K):
                ja = [len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(G[a], G[b])]
                J[a, b] = np.mean(ja)
        plt.figure(figsize=(3.8, 3.3))
        plt.imshow(J, vmin=0, vmax=1, cmap="viridis")
        plt.colorbar(label="mean Jaccard of top-k neighbours")
        names = [c["client"].replace("_part", "/") for c in runs[0]["eval"]["per_client"]]
        plt.xticks(range(K), names, rotation=60, fontsize=6)
        plt.yticks(range(K), names, fontsize=6)
        plt.title(f"Learned sensor graphs across clients\n{LABELS[n]}", fontsize=8)
        plt.tight_layout()
        plt.savefig(FIG / f"graph_similarity_{n}.png", dpi=160)
        plt.close()


def robust_tables(rob, tag="", atks=("none", "signflip", "gaussian", "alie"), note_mal="1 of 6 clients Byzantine (client 6), evaluated on the 5 benign clients"):
    if not rob:
        return
    aggs = ["fedavg", "median", "trimmed_mean", "multikrum"]
    atks = list(atks)
    for key, lab in (("main.auc_pr", "AUC-PR"), ("main.auc_roc", "AUC-ROC"), ("localisation.ac@1", "AC@1")):
        rows = []
        mat = np.full((len(atks), 4), np.nan)
        for i, a in enumerate(atks):
            row = {"attack": a}
            for j, g in enumerate(aggs):
                runs = rob.get(f"{a}__{g}", [])
                v = seed_values(runs, key)
                row[g] = fmt(v) if len(v) else "–"
                if len(v):
                    mat[i, j] = v.mean()
            rows.append(row)
        write(pd.DataFrame(rows), f"hai_robust{tag}_{lab.replace('@', 'at')}", f"{lab} of FedPG with {note_mal}.")
        if key == "main.auc_pr":
            plt.figure(figsize=(5, 3.6))
            plt.imshow(mat, cmap="RdYlGn")
            for i in range(len(atks)):
                for j in range(4):
                    plt.text(j, i, "–" if np.isnan(mat[i, j]) else f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8)
            plt.xticks(range(4), aggs)
            plt.yticks(range(len(atks)), atks)
            plt.colorbar(label="AUC-PR")
            plt.title("Robustness: attack × aggregation")
            plt.tight_layout()
            plt.savefig(FIG / f"robustness{tag}_heatmap.png", dpi=160)
            plt.close()


def comm_table(comm, main):
    rows = []
    base = main.get(PROPOSED, [])
    items = [("fp32 (no compression)", base)] + [(n, comm.get(n, [])) for n in
                                                 ("fedpg_int8", "fedpg_top10", "fedpg_top1", "fedpg_top1_noef")]
    xs, ys, labs = [], [], []
    for lab, runs in items:
        if not runs:
            continue
        mb = np.mean([r["total_uplink_MB"] for r in runs])
        row = {"Uplink scheme": lab, "seeds": len(runs), "Total uplink MB (6 clients, 20 rounds)": f"{mb:.2f}"}
        for key, l in (("main.auc_roc", "AUC-ROC"), ("main.auc_pr", "AUC-PR"), ("localisation.ac@1", "AC@1")):
            row[l] = fmt(seed_values(runs, key))
        rows.append(row)
        xs.append(mb)
        ys.append(seed_values(runs, "main.auc_pr").mean())
        labs.append(lab)
    if rows:
        write(pd.DataFrame(rows), "hai_communication", "Uplink compression of FedPG shared-parameter updates.")
        plt.figure(figsize=(5, 3.5))
        plt.scatter(xs, ys)
        for x, y, l in zip(xs, ys, labs):
            plt.annotate(l, (x, y), fontsize=7)
        plt.xscale("log")
        plt.xlabel("total uplink MB")
        plt.ylabel("AUC-PR")
        plt.tight_layout()
        plt.savefig(FIG / "communication_tradeoff.png", dpi=160)
        plt.close()


def ablation_table(abl, main):
    prop = main.get(PROPOSED, [])
    rows = []
    cols = [("main.auc_roc", "AUC-ROC"), ("main.auc_pr", "AUC-PR"), ("main.event_recall", "Event recall"),
            ("localisation.ac@1", "AC@1")]

    def row(lab, runs, prefix="main."):
        # detection metrics are read under `prefix`; localisation does not depend on smoothing
        r = {"Variant": lab, "seeds": len(runs)}
        for key, l in cols:
            k = prefix + key.split(".", 1)[1] if key.startswith("main.") else key
            r[l] = fmt(seed_values(runs, k))
        return r
    if prop:
        rows.append(row("FedPG ST-GNN (full)", prop))
        rows.append(row("  − score smoothing (k=1)", prop, "nosmooth."))
        rows.append({"Variant": "  − robust error normalisation (raw |e|)", "seeds": len(prop),
                     "AUC-ROC": fmt(seed_values(prop, "rawerr.auc_roc")), "AUC-PR": fmt(seed_values(prop, "rawerr.auc_pr")),
                     "Event recall": fmt(seed_values(prop, "rawerr.event_recall")),
                     "AC@1": fmt(seed_values(prop, "rawerr.localisation.ac@1"))})
    for n, lab in (("fedpg_linear_temporal", "  − conv temporal encoder (linear, GDN-style)"),
                   ("fedpg_no_graph", "  − graph message passing"), ("fedpg_no_residual", "  − residual (delta) forecasting")):
        if abl.get(n):
            rows.append(row(lab, abl[n]))
    for n, lab in (("stgnn_fedavg", "  − private graph (all parameters shared = FedAvg)"),):
        if main.get(n):
            rows.append(row(lab, main[n]))
    if rows:
        write(pd.DataFrame(rows), "hai_ablation", "Ablations of ST-GNN + FedPG (mean ± std over seeds).")


def localisation_baselines(main):
    rows = []
    for n, runs in main.items():
        if not runs or "localisation.ac@1" not in runs[0]["eval"]["summary"]:
            continue
        rows.append({"Method": LABELS.get(n, n), "AC@1": fmt(seed_values(runs, "localisation.ac@1")),
                     "AC@2": fmt(seed_values(runs, "localisation.ac@2")),
                     "AC@1 raw-error scoring": fmt(seed_values(runs, "rawerr.localisation.ac@1"))})
    r0 = next(iter(main.values()))[0]["eval"]["summary"]
    if "localisation.random_ac@1" in r0:
        rows.append({"Method": "Random ranking (expected)", "AC@1": f"{r0['localisation.random_ac@1']['mean']:.3f}",
                     "AC@2": "–", "AC@1 raw-error scoring": "–"})
        rows.append({"Method": "Always most-attacked process (P1)", "AC@1": f"{r0['localisation.majority_ac@1']['mean']:.3f}",
                     "AC@2": "–", "AC@1 raw-error scoring": "–"})
    write(pd.DataFrame(rows), "hai_localisation", "Process-level root-cause localisation on the 50 HAI 21.03 test attacks.")


def edge_tables():
    a = RESULTS_DIR / "edge" / "audit.json"
    if a.exists():
        d = load_json(a)
        aud = pd.DataFrame(d["audit"])
        aud = aud[aud.flagged][["column", "normal_dominant_format", "normal_share", "attack_dominant_format",
                                "attack_share", "format_only_accuracy"]]
        write(aud, "edge_serialisation_audit", "Columns whose string format depends on the label (ML-EdgeIIoT-dataset.csv).")
        runs = pd.DataFrame([{"fix": r["fix_artifact"], "seed": r["seed"], "single_auc": r["best_single_feature"]["auc"],
                              "single_feat": r["best_single_feature"]["feature"], "sup_f1": r["supervised_mlp"]["f1"],
                              "sup_auc": r["supervised_mlp"]["auc_roc"], "ae_auc": r["central_ae"]["auc_roc"],
                              "ae_pr": r["central_ae"]["auc_pr"], "ae_f1": r["central_ae"]["f1"]} for r in d["runs"]])
        rows = []
        for fix, g in runs.groupby("fix"):
            rows.append({"Preprocessing": "artifact fixed" if fix else "legacy (artifact present)",
                         "Best single feature": g.single_feat.mode()[0],
                         "Best single-feature AUC": fmt(g.single_auc.values),
                         "Supervised MLP F1": fmt(g.sup_f1.values), "Supervised MLP AUC": fmt(g.sup_auc.values),
                         "AE AUC-ROC": fmt(g.ae_auc.values), "AE AUC-PR": fmt(g.ae_pr.values), "AE F1": fmt(g.ae_f1.values)})
        write(pd.DataFrame(rows), "edge_leakage_effect", "Effect of the serialisation artifact (3 seeds).")
    f = RESULTS_DIR / "edge" / "federated.json"
    if f.exists():
        d = load_json(f)
        df = pd.DataFrame([{"scheme": r["scheme"], "method": r["method"], "seed": r["seed"],
                            **{k: r["mean"][k] for k in ("auc_roc", "auc_pr", "f1", "precision", "recall")}} for r in d])
        rows = []
        for (sch, m), g in df.groupby(["scheme", "method"], sort=False):
            rows.append({"Partition": sch, "Method": m, **{k: fmt(g[k].values) for k in ("auc_roc", "auc_pr", "f1",
                                                                                        "precision", "recall")}})
        write(pd.DataFrame(rows), "edge_federated", "Federated AE on artifact-fixed Edge-IIoTset (5 clients, 3 seeds; "
                                                     "threshold = 99th pct of each client's normal validation scores).")


def leakage_table():
    f = RESULTS_DIR / "leakage" / "leakage.json"
    if not f.exists():
        return
    d = load_json(f)
    by = defaultdict(list)
    for r in d:
        by[r["config"]].append(r)
    rows = []
    for cfg, runs in by.items():
        def m(key):
            v = [r[key] for r in runs if r[key] is not None]
            return fmt(np.array(v)) if v else "n/a (not uploaded)"
        rows.append({"Model / protocol": LABELS.get(cfg, cfg), "seeds": len(runs),
                     "Sensor-indexed params uploaded": ", ".join(dict.fromkeys(
                         re.sub(r"\.(weight|bias)$", "", p) for p in runs[0]["uploaded_sensor_indexed_params"])) or "none",
                     "Server loop-AUC (leaked)": m("server_auc"),
                     "Kept-private loop-AUC (protected)": m("kept_private_auc"),
                     "Name-only attacker": "0.500",
                     "Site data |corr| loop-AUC (ref.)": m("data_corr_auc"),
                     "Detection AUC-PR": m("detection_auc_pr")})
    write(pd.DataFrame(rows), "topology_leakage",
          "Honest-but-curious server: within-process ranking AUC of the 45 cross-device control-loop pairs "
          f"(HAI P1-PC/LC/FC/TC, P2-SC, P3-LC) among {d[0]['n_candidate_pairs']} same-process pairs, from cosine "
          "similarity of per-sensor parameter vectors. 0.5 = no information beyond public tag names.")
    fc = RESULTS_DIR / "leakage" / "components.json"
    if fc.exists():
        rows = [{"Model / protocol": LABELS.get(r["config"], r["config"]), "Uploaded block used by the server": r["component"],
                 "loop-AUC": f"{r['mean']:.3f} ± {r['std']:.3f}", "n (seed × client)": r["n"]} for r in load_json(fc)]
        write(pd.DataFrame(rows), "topology_leakage_components",
              "Leakage per uploaded sensor-indexed block (FedAvg; std over seed × client). "
              "A server can pick the most informative block, so the maximum per model is the relevant leakage.")


def tuned_table():
    tuned = load_suite("tuned")
    if not tuned:
        return
    sel_path = RESULTS_DIR / "tuning" / "selected.json"
    sel = load_json(sel_path) if sel_path.exists() else {}
    labels = {"gru_fedavg": "GRU + FedAvg", "gdn_fedavg": "GDN + FedAvg", "stgnn_fedpg": "ST-GNN + FedPG",
              "stgnn_fedavg": "ST-GNN + FedAvg", "hybrid_fedpg": "Hybrid ST-GNN-GRU + FedPG (private node_emb, node_in)",
              "hybrid_fedavg": "Hybrid ST-GNN-GRU + FedAvg", "hybrid_local": "Hybrid ST-GNN-GRU local-only",
              "gru_fedpg_full": "GRU + FedPG (private input & output weights)",
              "gru_fedpg_head": "GRU + FedPG (private output layer)", "gru_local": "GRU local-only"}
    rows = []
    for n in ["gru_fedavg", "gru_fedpg_full", "gru_fedpg_head", "gru_local", "gdn_fedavg", "stgnn_fedavg", "stgnn_fedpg",
              "hybrid_fedavg", "hybrid_fedpg", "hybrid_local"]:
        runs = tuned.get(n)
        if not runs:
            continue
        r = {"Method (validation-tuned)": labels[n], "config": str(runs[0].get("selected_config")), "seeds": len(runs)}
        for key, lab in COLS:
            r[lab] = fmt(seed_values(runs, key))
        rows.append(r)
    write(pd.DataFrame(rows), "hai_tuned",
          "Validation-tuned configurations (selection by best validation MSE on seed 0; test never used for selection).")
    sp = RESULTS_DIR / "tuning" / "search.json"
    if sp.exists():
        df = pd.DataFrame(load_json(sp))[["family", "tag", "best_val_loss", "best_round"]].sort_values(["family", "best_val_loss"])
        write(df, "tuning_search", "Hyper-parameter search (seed 0, validation MSE only).")
    rows = []
    hyb = {r["seed"]: r for r in tuned.get("hybrid_fedpg", [])}
    for n in ["gru_fedavg", "stgnn_fedpg", "hybrid_fedavg", "hybrid_local", "gdn_fedavg", "gru_fedpg_full", "gru_local"]:
        other = {r["seed"]: r for r in tuned.get(n, [])}
        common = sorted(set(hyb) & set(other))
        if len(common) < 2:
            continue
        for metric in ("main.auc_pr", "main.auc_roc"):
            a = np.array([hyb[s_]["eval"]["summary"][metric]["mean"] for s_ in common])
            b = np.array([other[s_]["eval"]["summary"][metric]["mean"] for s_ in common])
            p_ = stats.ttest_rel(a, b).pvalue if np.std(a - b) > 0 else np.nan
            rows.append({"Hybrid FedPG vs": labels[n], "metric": metric, "Δ": f"{np.mean(a - b):+.4f}",
                         "paired t-test p (seeds)": f"{p_:.3g}", "n": len(common)})
    if rows:
        write(pd.DataFrame(rows), "hai_tuned_significance", "Paired comparison of the tuned hybrid FedPG model.")


def efficiency_table():
    f = RESULTS_DIR / "efficiency.json"
    if not f.exists():
        return
    d = load_json(f)
    rows = []
    for n, r in d["models"].items():
        rows.append({"Model": n, "Params": f"{r['params']:,}", "Uplink MB/round (FedAvg)": f"{r['uplink_MB_per_round_fedavg']:.3f}",
                     "Uplink MB/round (FedPG)": "–" if r.get('uplink_MB_per_round_fedpg') is None
                     else f"{r['uplink_MB_per_round_fedpg']:.3f}", "Window": r.get("window", d["window"]),
                     "Train step ms BF16": f"{r['train_step_ms_bf16']:.1f}", "Train step ms FP32": f"{r['train_step_ms_fp32']:.1f}",
                     "Peak VRAM MB BF16": f"{r['peak_vram_MB_bf16']:.0f}",
                     "GPU latency ms (1 window)": f"{r['latency_gpu_ms_p50']:.2f}",
                     "CPU latency ms (1 window, 4 thr)": f"{r['latency_cpu4t_ms_p50']:.2f}",
                     "GPU windows/s": f"{r['gpu_throughput_windows_per_s']:,.0f}"})
    write(pd.DataFrame(rows), "efficiency",
          f"Measured on {d['gpu']}, batch {d['batch_size']}, window as used in the experiments. FedPG uplink: "
          "gdn/stgnn private node embeddings, grufact private sensor maps, hybrid private node_* parameters, "
          "gru private input weights + output layer; '–' = no FedPG variant.")


def scarce_table():
    sc = load_suite("scarce")
    if not sc:
        return
    rows = []
    for hours in (1, 4):
        for model in ("gru", "grufact", "stgnn"):
            for mode in ("local", "fedavg", "fedpg"):
                runs = sc.get(f"{hours}h__{model}_{mode}")
                if not runs:
                    continue
                rows.append({"Normal history per site": f"{hours} h", "Model": {"gru": "GRU", "grufact": "GRU-PG model", "stgnn": "ST-GNN"}[model],
                             "Training": mode, "seeds": len(runs),
                             "AUC-ROC": fmt(seed_values(runs, "main.auc_roc")), "AUC-PR": fmt(seed_values(runs, "main.auc_pr")),
                             "Event recall": fmt(seed_values(runs, "main.event_recall")),
                             "AC@1": fmt(seed_values(runs, "localisation.ac@1"))})
    write(pd.DataFrame(rows), "hai_data_scarce", "Data-scarce sites: each of the 6 clients holds only the first 1 h / 4 h of its normal history.")


def main():
    scarce_table()
    main_s = load_suite("main")
    abl = load_suite("ablation")
    rob = load_suite("robust")
    comm = load_suite("comm")
    order = ["zscore", "persistence", "iforest_central", "mlp_fedavg", "gru_fedavg", "gru_fedpg_head", "gru_fedpg_full", "gru_local",
             "usad_fedavg", "gdn_fedavg", "gdn_fedpg", "stgnn_fedavg", "stgnn_fedprox", "stgnn_fedpg", "stgnn_local", "grufact_fedavg", "grufact_fedpg", "grufact_local", "grufact_central", "usad_central", "gru_central", "gdn_central", "stgnn_central"]
    if main_s:
        write(table(main_s, order), "hai_main",
              "HAI 21.03, 6 clients, test1-5 (50 attacks). Mean ± std over seeds of the per-client mean. "
              "τ = max validation score (fixed before testing).")
        write(table(main_s, order, [("main.ref_best_f1_oracle", "best-F1 (oracle)"), ("main.ref_point_adjusted_f1", "PA-F1")],
                    extra=False).rename(columns=lambda c: c),
              "hai_reference_metrics", "Reference-only metrics (oracle threshold / point adjustment inflate scores; not used for claims).")
        write(paired_tests(main_s, "main.auc_pr"), "hai_significance_aucpr", "Paired tests on AUC-PR.")
        write(paired_tests(main_s, "main.auc_roc"), "hai_significance_aucroc", "Paired tests on AUC-ROC.")
        write(localisation_tests(main_s), "hai_significance_localisation", "Per-event localisation comparison.")
        localisation_baselines(main_s)
        fig_convergence(main_s)
        fig_train_val(main_s)
        fig_roc_pr_timeline()
        fig_confusion(main_s)
        fig_graph_similarity(main_s)
    ablation_table(abl, main_s)
    robust_tables(rob)
    robust_tables(load_suite("robust2"), "_2attackers", ("none", "signflip", "alie"),
                  "2 of 6 clients Byzantine (clients 5-6), evaluated on the 4 benign clients")
    leakage_table()
    tuned_table()
    comm_table(comm, main_s)
    edge_tables()
    efficiency_table()


if __name__ == "__main__":
    main()
