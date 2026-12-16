"""Tables for the second ICS dataset (HAI 23.05) and the cross-dataset replication check.

Reads results/hai2305/main/*.json and results/leakage2305/*.json (written by
run_leakage.py --dataset 23.05 and run_hai.py --dataset 23.05) and the HAI
21.03 results for the side-by-side comparison. Nothing is hand-typed.

Usage: python experiments/analyze_hai2305.py
Writes results/tables/hai2305_*.md|csv and topology_leakage_2305*.md|csv.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import COLS, LABELS, fmt, table, write  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402
from src.utils import load_json  # noqa: E402

LABELS.update({"hybrid_fedavg": "Hybrid ST-GNN-GRU + FedAvg", "hybrid_fedpg": "Hybrid ST-GNN-GRU + FedPG (private graph)",
          "hybrid_local": "Hybrid ST-GNN-GRU local-only"})   # in place: table() reads analyze.LABELS
COLS_NOLOC = [c for c in COLS if not c[0].startswith("localisation")]
ORDER = ["zscore", "persistence", "iforest_central", "mlp_fedavg", "gru_fedavg", "gru_fedpg_head", "gru_fedpg_full",
         "gru_local", "usad_fedavg", "gdn_fedavg", "gdn_fedpg", "stgnn_fedavg", "stgnn_fedpg", "stgnn_local",
         "grufact_fedavg", "grufact_fedpg", "grufact_local", "hybrid_fedavg", "hybrid_fedpg", "hybrid_local"]
# (a, b, question) - every comparison behind a claim of the paper, AUC-PR, paired over seeds
CLAIMS = [
    ("gru_fedavg", "gru_local", "GRU: gain from federation (FedAvg − local)"),
    ("gru_fedavg", "gru_fedpg_head", "GRU: cost of a private output layer"),
    ("gru_fedavg", "gru_fedpg_full", "GRU: cost of private input + output weights"),
    ("gru_fedpg_head", "gru_local", "GRU FedPG (private head) vs GRU local"),
    ("gru_fedpg_full", "gru_local", "GRU FedPG (private in+out) vs GRU local"),
    ("stgnn_fedavg", "stgnn_fedpg", "ST-GNN: cost of a private graph"),
    ("stgnn_fedpg", "stgnn_local", "ST-GNN FedPG vs ST-GNN local"),
    ("gdn_fedavg", "gdn_fedpg", "GDN: cost of a private graph"),
    ("hybrid_fedavg", "hybrid_fedpg", "Hybrid: cost of a private graph"),
    ("hybrid_fedpg", "hybrid_local", "Hybrid FedPG vs Hybrid local"),
    ("grufact_fedavg", "grufact_fedpg", "GRU-PG: cost of private sensor maps"),
    ("stgnn_fedpg", "gru_local", "Topology private: ST-GNN FedPG vs GRU local"),
    ("stgnn_fedpg", "gru_fedpg_full", "Topology private: ST-GNN FedPG vs GRU FedPG (in+out)"),
    ("hybrid_fedpg", "gru_fedpg_full", "Topology private: Hybrid FedPG vs GRU FedPG (in+out)"),
    ("hybrid_fedpg", "gru_local", "Topology private: Hybrid FedPG vs GRU local"),
    ("stgnn_local", "gru_local", "Local only: ST-GNN vs GRU"),
    ("hybrid_local", "gru_local", "Local only: Hybrid vs GRU"),
    ("gru_fedavg", "stgnn_fedpg", "Best detector vs private ST-GNN"),
    ("gru_fedavg", "hybrid_fedpg", "Best detector vs private Hybrid"),
]


def load_dir(d: Path) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for p in sorted(d.glob("*__seed*.json")):
        out[p.stem.split("__seed")[0]].append(load_json(p))
    return out


def paired(runs, a, b, metric="main.auc_pr"):
    A = {r["seed"]: r["eval"]["summary"][metric]["mean"] for r in runs.get(a, [])}
    B = {r["seed"]: r["eval"]["summary"][metric]["mean"] for r in runs.get(b, [])}
    s = sorted(set(A) & set(B))
    if len(s) < 2:
        return None
    x, y = np.array([A[k] for k in s]), np.array([B[k] for k in s])
    p = stats.ttest_rel(x, y).pvalue if np.std(x - y) > 0 else np.nan
    return {"a": x.mean(), "b": y.mean(), "d": (x - y).mean(), "p": p, "n": len(s)}


def cell(r):
    if r is None:
        return "–"
    sig = "" if np.isnan(r["p"]) else (" *" if r["p"] < 0.05 else "")
    return f"{r['a']:.3f} vs {r['b']:.3f} (Δ {r['d']:+.3f}, p={r['p']:.3g}){sig}"


def leakage(prefix: str, d: Path, note: str):
    f = d / "leakage.json"
    if not f.exists():
        return {}
    res = load_json(f)
    by = defaultdict(list)
    for r in res:
        by[r["config"]].append(r)
    rows, summ = [], {}
    for cfg, runs in by.items():
        def m(key):
            v = [r[key] for r in runs if r[key] is not None]
            return (fmt(np.array(v)) if v else "n/a (not uploaded)"), (np.mean(v) if v else None)
        summ[cfg] = {k: m(k)[1] for k in ("server_auc", "kept_private_auc", "data_corr_auc", "detection_auc_pr")}
        rows.append({"Model / protocol": LABELS.get(cfg, cfg), "seeds": len(runs),
                     "Sensor-indexed params uploaded": ", ".join(dict.fromkeys(
                         re.sub(r"\.(weight|bias)$", "", p) for p in runs[0]["uploaded_sensor_indexed_params"])) or "none",
                     "Server loop-AUC (leaked)": m("server_auc")[0],
                     "Kept-private loop-AUC (protected)": m("kept_private_auc")[0],
                     "Name-only attacker": f"{runs[0].get('name_only_attacker_auc', 0.5):.3f}",
                     "Site data |corr| loop-AUC (ref.)": m("data_corr_auc")[0],
                     "Detection AUC-PR": m("detection_auc_pr")[0]})
    write(pd.DataFrame(rows), prefix,
          note.format(n_loop=res[0]["n_loop_pairs"], n_cand=res[0]["n_candidate_pairs"]))
    fc = d / "components.json"
    if fc.exists():
        rows = [{"Model / protocol": LABELS.get(r["config"], r["config"]), "Uploaded block used by the server": r["component"],
                 "loop-AUC": f"{r['mean']:.3f} ± {r['std']:.3f}", "n (seed × client)": r["n"]} for r in load_json(fc)]
        write(pd.DataFrame(rows), prefix + "_components",
              "Leakage per uploaded sensor-indexed block (std over seed × client).")
        for r in load_json(fc):
            summ.setdefault(r["config"], {})[f"comp:{r['component']}"] = r["mean"]
    return summ


def main():
    r05 = load_dir(RESULTS_DIR / "hai2305" / "main")
    if r05:
        write(table(r05, ORDER, COLS_NOLOC), "hai2305_main",
              "HAI 23.05, 8 clients (hai-train1..4, 2 contiguous periods each), test1-2 (52 attacks; no per-process "
              "labels, so no localisation). Mean ± std over seeds of the per-client mean. τ = max validation score. "
              "Same protocol and hyper-parameters as HAI 21.03; the hybrid uses the configuration selected on HAI "
              "21.03 validation data.")
    # HAI 21.03: main suite + validation-tuned hybrids (same configuration as used on 23.05)
    r03 = load_dir(RESULTS_DIR / "hai" / "main")
    for k, v in load_dir(RESULTS_DIR / "hai" / "tuned").items():
        if k.startswith("hybrid_"):
            r03[k] = v
    rows = []
    for a, b, q in CLAIMS:
        x03, x05 = paired(r03, a, b), paired(r05, a, b)
        same = "–"
        if x03 and x05:
            agree_sign = np.sign(x03["d"]) == np.sign(x05["d"])
            both_sig = x03["p"] < 0.05 and x05["p"] < 0.05
            same = "yes (both p<0.05)" if agree_sign and both_sig else ("same sign" if agree_sign else "NO (sign flips)")
        rows.append({"Comparison (A vs B, AUC-PR)": q, "HAI 21.03": cell(x03), "HAI 23.05": cell(x05), "Replicates?": same})
    write(pd.DataFrame(rows), "hai2305_replication",
          "Every comparison behind a claim, on both datasets. Paired t-test over 3 seeds (* p < 0.05). "
          "HAI 21.03 hybrid rows use the validation-tuned runs (results/hai/tuned), whose configuration is the one "
          "run on HAI 23.05.")
    # validation-tuned models (selection on HAI 21.03 validation data only; the same configurations are re-run on
    # HAI 23.05). The 23.05 hybrids of the main suite already use the selected configuration.
    t03 = load_dir(RESULTS_DIR / "hai" / "tuned")
    t05 = load_dir(RESULTS_DIR / "hai2305" / "tuned")
    for k in ("hybrid_fedavg", "hybrid_fedpg", "hybrid_local"):
        if k in r05:
            t05[k] = r05[k]
    if t03:
        names = ["gru_fedavg", "gru_fedpg_full", "gru_fedpg_head", "gru_local", "gdn_fedavg", "stgnn_fedavg",
                 "stgnn_fedpg", "hybrid_fedavg", "hybrid_fedpg", "hybrid_local"]
        cols = [("main.auc_pr", "AUC-PR"), ("main.auc_roc", "AUC-ROC"), ("main.event_recall", "Event recall"),
                ("main.false_alarm_episodes_per_hour", "FA episodes/h")]
        rows = []
        for n in names:
            r = {"Method (validation-tuned)": LABELS.get(n, n)}
            for tag, runs in (("21.03", t03), ("23.05", t05)):
                for key, lab in cols:
                    r[f"{lab} {tag}"] = fmt(np.array([x["eval"]["summary"][key]["mean"] for x in runs.get(n, [])]))
            rows.append(r)
        write(pd.DataFrame(rows), "tuned_both_datasets",
              "Validation-tuned configurations (selected on HAI 21.03 validation MSE; re-run unchanged on HAI 23.05). "
              "Mean ± std over 3 seeds.")
        tc = [("gru_fedavg", "gru_fedpg_full", "GRU: cost of private input + output weights"),
              ("gru_fedavg", "gru_local", "GRU: gain from federation"),
              ("gru_fedpg_full", "gru_local", "GRU FedPG (private in+out) vs GRU local"),
              ("stgnn_fedavg", "stgnn_fedpg", "ST-GNN: cost of a private graph"),
              ("hybrid_fedavg", "hybrid_fedpg", "Hybrid: cost of a private graph"),
              ("stgnn_fedpg", "gru_fedpg_full", "Topology private: ST-GNN FedPG vs GRU FedPG (in+out)"),
              ("hybrid_fedpg", "gru_fedpg_full", "Topology private: Hybrid FedPG vs GRU FedPG (in+out)"),
              ("hybrid_local", "gru_fedpg_full", "Topology private: Hybrid local vs GRU FedPG (in+out)"),
              ("stgnn_fedpg", "gru_local", "Topology private: ST-GNN FedPG vs GRU local"),
              ("hybrid_fedpg", "gru_local", "Topology private: Hybrid FedPG vs GRU local"),
              ("hybrid_local", "gru_local", "Local only: Hybrid vs GRU"),
              ("gru_fedavg", "stgnn_fedpg", "Best shared detector vs private ST-GNN"),
              ("gru_fedavg", "hybrid_fedpg", "Best shared detector vs private Hybrid")]
        rows = []
        for a_, b_, q in tc:
            x03, x05 = paired(t03, a_, b_), paired(t05, a_, b_)
            same = "–"
            if x03 and x05:
                agree = np.sign(x03["d"]) == np.sign(x05["d"])
                same = "yes (both p<0.05)" if agree and x03["p"] < 0.05 and x05["p"] < 0.05 else (
                    "same sign" if agree else "NO (sign flips)")
            rows.append({"Comparison (tuned, AUC-PR)": q, "HAI 21.03": cell(x03), "HAI 23.05": cell(x05), "Replicates?": same})
        write(pd.DataFrame(rows), "tuned_replication",
              "Comparisons between validation-tuned models on both datasets. Paired t-test over 3 seeds (* p < 0.05).")
        # the same topology-private comparisons on the operational metrics
        rows = []
        for metric, lab in (("main.false_alarm_episodes_per_hour", "false-alarm episodes/h"),
                            ("main.event_recall", "event recall"), ("main.auc_roc", "AUC-ROC")):
            for a_, b_, q in [c for c in tc if c[2].startswith("Topology private")]:
                x03, x05 = paired(t03, a_, b_, metric), paired(t05, a_, b_, metric)
                rows.append({"Metric": lab, "Comparison (tuned)": q.replace("Topology private: ", ""),
                             "HAI 21.03": cell(x03), "HAI 23.05": cell(x05)})
        write(pd.DataFrame(rows), "tuned_replication_operational",
              "Topology-private comparisons on false alarms, event recall and AUC-ROC (paired t-test over 3 seeds, "
              "* p < 0.05). For false alarms a negative Δ favours the first model.")
    l05 = leakage("topology_leakage_2305", RESULTS_DIR / "leakage2305",
                  "HAI 23.05. Honest-but-curious server: within-process ranking AUC of the {n_loop} documented cross-device "
                  "control-loop pairs (P1-PC/LC/FC/TC/CC, P2-SC, P3-LC) among {n_cand} same-process pairs. Six DCS "
                  "setpoints with undocumented identity and name-guessable pairs are excluded. 0.5 = name-only attacker.")
    l03 = {}
    f03 = RESULTS_DIR / "leakage" / "leakage.json"
    if f03.exists():
        by = defaultdict(list)
        for r in load_json(f03):
            by[r["config"]].append(r)
        for cfg, runs in by.items():
            l03[cfg] = {k: (np.mean([r[k] for r in runs if r[k] is not None])
                            if any(r[k] is not None for r in runs) else None)
                        for k in ("server_auc", "data_corr_auc", "detection_auc_pr")}
    if l05:
        rows = []
        for cfg in l05:
            def g(dct, k):
                v = dct.get(cfg, {}).get(k)
                return "n/a" if v is None else f"{v:.3f}"
            rows.append({"Model / protocol": LABELS.get(cfg, cfg),
                         "Server loop-AUC 21.03": g(l03, "server_auc"), "Server loop-AUC 23.05": g(l05, "server_auc"),
                         "Raw-data loop-AUC 21.03": g(l03, "data_corr_auc"), "Raw-data loop-AUC 23.05": g(l05, "data_corr_auc")})
        write(pd.DataFrame(rows), "topology_leakage_replication",
              "Server-side topology leakage on both datasets (mean over seeds of the per-client loop-AUC).")
    batadal(r03, t03 if t03 else {}, l03, l05)


def batadal(r03, t03, l03, l05):
    """Third dataset (a different plant): BATADAL / C-Town. Same claims side by side on all three datasets."""
    rb = load_dir(RESULTS_DIR / "batadal" / "main")
    if not rb:
        return
    write(table(rb, ORDER, COLS_NOLOC), "batadal_main",
          "BATADAL (C-Town water network), 4 clients (quarters of the normal year), tests = dataset04 + test set "
          "(7 + 7 attacks, labels from the published timelines). Window 24 h, 5 local epochs, all windows per round "
          "(fixed a priori); other hyper-parameters as on HAI 21.03. Mean ± std over seeds.")
    lb = leakage("topology_leakage_batadal", RESULTS_DIR / "leakage_batadal",
                 "BATADAL. Ranking AUC of the {n_loop} cross-device control pairs of CTOWN.INP (tank level -> pumps/valve, "
                 "with the pressure sensors at the pump/valve end nodes) among {n_cand} cross-device pairs. Names carry "
                 "information here (tank and pump numbers run in parallel): the name-number attacker column is the "
                 "baseline, not 0.5.")
    r05 = load_dir(RESULTS_DIR / "hai2305" / "main")
    tb = load_dir(RESULTS_DIR / "batadal" / "tuned")
    for k in ("gru_fedavg", "hybrid_fedavg", "hybrid_fedpg", "hybrid_local"):
        if k in rb and k not in tb:          # identical configuration (GRU default = tuned; hybrid = selected)
            tb[k] = rb[k]
    t05 = load_dir(RESULTS_DIR / "hai2305" / "tuned")
    for k in ("hybrid_fedavg", "hybrid_fedpg", "hybrid_local"):
        if k in r05:
            t05[k] = r05[k]
    rows = []
    for a_, b_, q in CLAIMS:
        rows.append({"Comparison (default configs, AUC-PR)": q, "HAI 21.03": cell(paired(r03, a_, b_)),
                     "HAI 23.05": cell(paired(r05, a_, b_)), "BATADAL": cell(paired(rb, a_, b_))})
    write(pd.DataFrame(rows), "replication_three_datasets",
          "Every comparison behind a claim on all three datasets (default configurations; paired t-test over 3 seeds, "
          "* p < 0.05). HAI 21.03 hybrid rows: validation-tuned runs (same configuration as on the other datasets).")
    tc = [("gru_fedavg", "gru_fedpg_full", "GRU: cost of private input + output weights"),
          ("gru_fedavg", "gru_local", "GRU: gain from federation"),
          ("stgnn_fedavg", "stgnn_fedpg", "ST-GNN: cost of a private graph"),
          ("stgnn_fedpg", "gru_fedpg_full", "Topology private: ST-GNN FedPG vs GRU FedPG (in+out)"),
          ("hybrid_fedpg", "gru_fedpg_full", "Topology private: Hybrid FedPG vs GRU FedPG (in+out)"),
          ("hybrid_local", "gru_fedpg_full", "Topology private: Hybrid local vs GRU FedPG (in+out)"),
          ("gru_fedavg", "stgnn_fedpg", "Best shared detector vs private ST-GNN")]
    rows = []
    for metric, lab in (("main.auc_pr", "AUC-PR"), ("main.event_recall", "event recall"),
                        ("main.false_alarm_episodes_per_hour", "false alarms/h")):
        for a_, b_, q in tc:
            rows.append({"Metric": lab, "Comparison (validation-tuned)": q, "HAI 21.03": cell(paired(t03, a_, b_, metric)),
                         "HAI 23.05": cell(paired(t05, a_, b_, metric)), "BATADAL": cell(paired(tb, a_, b_, metric))})
    # does the validation loss (what a site can measure without attack labels) predict the detection cost of FedPG?
    vrows = []
    for tag, runs in (("HAI 21.03", r03), ("HAI 23.05", r05), ("BATADAL", rb)):
        for fa, fp, lab in (("gru_fedavg", "gru_fedpg_full", "GRU"), ("stgnn_fedavg", "stgnn_fedpg", "ST-GNN")):
            def best_val(n):
                return float(np.mean([min(h["val_loss"] for h in r["history"]) for r in runs.get(n, [])]))
            def aucpr(n):
                return float(np.mean([r["eval"]["summary"]["main.auc_pr"]["mean"] for r in runs.get(n, [])]))
            if fa in runs and fp in runs:
                v0, v1 = best_val(fa), best_val(fp)
                vrows.append({"Dataset": tag, "Model": lab, "Val. MSE FedAvg": f"{v0:.4f}", "Val. MSE FedPG": f"{v1:.4f}",
                             "Val. MSE change": f"{100 * (v1 / v0 - 1):+.1f}%",
                             "AUC-PR FedAvg": f"{aucpr(fa):.3f}", "AUC-PR FedPG": f"{aucpr(fp):.3f}",
                             "AUC-PR change": f"{aucpr(fp) - aucpr(fa):+.3f}"})
    write(pd.DataFrame(vrows), "privacy_cost_vs_validation",
          "Validation MSE (best round, mean over seeds; default configurations) vs detection AUC-PR under FedAvg and "
          "FedPG (all sensor-indexed parameters private). The validation loss, which a site can measure without attack "
          "labels, does not predict the detection cost of privacy.")
    write(pd.DataFrame(rows), "tuned_three_datasets",
          "Validation-tuned comparisons on all three datasets (selection on HAI 21.03 only; BATADAL keeps its a-priori "
          "window/epochs). Paired t-test over 3 seeds, * p < 0.05.")
    if lb:
        rows = []
        for cfg in lb:
            def g(dct, k):
                v = dct.get(cfg, {}).get(k)
                return "n/a" if v is None else f"{v:.3f}"
            rows.append({"Model / protocol": LABELS.get(cfg, cfg), "21.03": g(l03, "server_auc"),
                         "23.05": g(l05, "server_auc"), "BATADAL": g(lb, "server_auc")})
        nm = load_json(RESULTS_DIR / "leakage_batadal" / "leakage.json")[0].get("name_only_attacker_auc")
        rows.append({"Model / protocol": "Raw site data |corr| (reference)",
                     "21.03": f"{next(iter(l03.values()))['data_corr_auc']:.3f}",
                     "23.05": f"{next(iter(l05.values()))['data_corr_auc']:.3f}",
                     "BATADAL": f"{next(iter(lb.values()))['data_corr_auc']:.3f}"})
        rows.append({"Model / protocol": "Name-only attacker", "21.03": "0.500", "23.05": "0.500",
                     "BATADAL": f"{nm:.3f}"})
        write(pd.DataFrame(rows), "topology_leakage_three_datasets",
              "Server loop-AUC (per-client uploads, mean over seeds) on all three datasets.")




def calibration_table():
    """Per-site point-wise false-positive rate at the validation threshold (from the per-client confusion counts).
    Added after the per-client inspection showed sites whose threshold is far too low: such a site alarms almost
    continuously, which the 'false-alarm episodes per hour' metric hides (one long episode). FPR > 0.2 is a
    descriptive cut-off chosen after that inspection; the median and maximum FPR are reported as well."""
    sets = [("HAI 21.03", "hai/main", "hai/tuned"), ("HAI 23.05", "hai2305/main", "hai2305/tuned"),
            ("BATADAL", "batadal/main", "batadal/tuned")]
    names = ["gru_fedavg", "gru_fedpg_full", "gru_fedpg_head", "gru_local", "mlp_fedavg", "gdn_fedavg", "gdn_fedpg",
             "stgnn_fedavg", "stgnn_fedpg", "stgnn_local", "grufact_fedpg", "hybrid_fedavg", "hybrid_fedpg",
             "hybrid_local"]
    rows = []
    for tag, dmain, dtuned in sets:
        for kind, d in (("default", dmain), ("tuned", dtuned)):
            runs = load_dir(RESULTS_DIR / d)
            for n in names:
                if n not in runs:
                    continue
                fpr, rec, rec_ok = [], [], []
                for r in runs[n]:
                    for c in r["eval"]["per_client"]:
                        cm = c["main"]["confusion"]
                        f = cm["fp"] / (cm["fp"] + cm["tn"])
                        fpr.append(f)
                        rec.append(c["main"]["event_recall"])
                        if f <= 0.2:
                            rec_ok.append(c["main"]["event_recall"])
                rows.append({"Dataset": tag, "Config": kind, "Method": LABELS.get(n, n), "sites (seed x client)": len(fpr),
                             "median FPR": f"{np.median(fpr):.3f}", "mean FPR": f"{np.mean(fpr):.3f}",
                             "max FPR": f"{np.max(fpr):.3f}", "sites with FPR > 0.2": f"{sum(x > 0.2 for x in fpr)}/{len(fpr)}",
                             "event recall (all sites)": f"{np.mean(rec):.3f}",
                             "event recall (sites with FPR <= 0.2)": f"{np.mean(rec_ok):.3f}" if rec_ok else "–"})
    write(pd.DataFrame(rows), "calibration_sites",
          "Point-wise false-positive rate (FPR) of every site at its validation threshold. A site with a very high FPR "
          "alarms almost continuously; 'false-alarm episodes per hour' hides this (one long episode). FPR > 0.2 is a "
          "descriptive cut-off chosen after inspecting the per-site results.")


if __name__ == "__main__" and "calibration" in sys.argv:
    calibration_table()


if __name__ == "__main__" and "calibration" not in sys.argv:
    main()
    calibration_table()
