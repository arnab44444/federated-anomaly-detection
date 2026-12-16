"""Collect every number used in the journal manuscript tables into paper_journal/data.json (read from results/).

Usage: FEDAD_FORCE_CPU=1 python experiments/journal_data.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("FEDAD_FORCE_CPU", "1")
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
R = ROOT / "results"
OUT = ROOT / "paper_journal" / "data.json"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def runs(d, n):
    return [load(p) for p in sorted(glob.glob(str(R / d / f"{n}__seed*.json")))]


def ms(d, n, key):
    v = [r["eval"]["summary"][key]["mean"] for r in runs(d, n) if key in r["eval"]["summary"]]
    return [float(np.mean(v)), float(np.std(v)), len(v)] if v else None


def paired(d1, a, d2, b, key="main.auc_pr"):
    A = {r["seed"]: r["eval"]["summary"][key]["mean"] for r in runs(d1, a)}
    B = {r["seed"]: r["eval"]["summary"][key]["mean"] for r in runs(d2, b)}
    s = sorted(set(A) & set(B))
    x, y = np.array([A[k] for k in s]), np.array([B[k] for k in s])
    p = float(stats.ttest_rel(x, y).pvalue) if np.std(x - y) > 0 else None
    return {"a": float(x.mean()), "b": float(y.mean()), "d": float((x - y).mean()), "p": p, "n": len(s)}


def site_fpr(d, n):
    f, rec = [], []
    for r in runs(d, n):
        for c in r["eval"]["per_client"]:
            cm = c["main"]["confusion"]
            f.append(cm["fp"] / (cm["fp"] + cm["tn"]))
            rec.append(c["main"]["event_recall"])
    return {"median": float(np.median(f)), "max": float(np.max(f)), "n_bad": int(sum(x > 0.2 for x in f)), "n": len(f)}


def main():
    from src.data.hai import attack_events
    from src.hai_pipeline import get_data
    import run_leakage as RL
    out = {}
    # ---------------- dataset summary
    ds = {}
    for tag, v in (("HAI 21.03", "21.03"), ("HAI 23.05", "23.05"), ("BATADAL", "batadal")):
        d = get_data(version=v)
        dd = RL.DS[v]
        lp, cand = RL.pair_sets(d.sensors, dd["loops"], dd["exclude"], dd["device"], dd.get("process", RL.hai_process))
        test_rows = int(sum(len(t.x) for t in d.tests))
        att = int(sum(int(t.attack.sum()) for t in d.tests))
        ds[tag] = {"sensors_raw": len(d.sensors) + len(d.dropped), "sensors_kept": len(d.sensors),
                   "clients": len(d.clients), "train_rows": int(sum(len(c.train) for c in d.clients)),
                   "val_rows": int(sum(len(c.val) for c in d.clients)), "test_files": [t.name for t in d.tests],
                   "test_rows": test_rows, "attack_rows": att, "attack_share": att / test_rows,
                   "events": int(sum(len(attack_events(t.attack)) for t in d.tests)),
                   "loop_pairs": len(lp), "candidates": len(cand)}
    out["datasets"] = ds
    # ---------------- detection (default configurations; HAI 21.03 hybrid = validation-tuned runs)
    methods = ["zscore", "persistence", "iforest_central", "mlp_fedavg", "gru_fedavg", "gru_fedpg_full", "gru_local",
               "usad_fedavg", "gdn_fedavg", "gdn_fedpg", "stgnn_fedavg", "stgnn_fedpg", "stgnn_local", "grufact_fedavg",
               "grufact_fedpg", "hybrid_fedavg", "hybrid_fedpg", "hybrid_local"]
    det = {}
    for tag, d in (("HAI 21.03", "hai/main"), ("HAI 23.05", "hai2305/main"), ("BATADAL", "batadal/main")):
        det[tag] = {}
        for n in methods:
            dd = "hai/tuned" if (tag == "HAI 21.03" and n.startswith("hybrid")) else d
            if not runs(dd, n):
                continue
            det[tag][n] = {k: ms(dd, n, f"main.{k}") for k in ("auc_roc", "auc_pr", "event_recall", "precision", "f1")}
            det[tag][n]["fpr_sites"] = site_fpr(dd, n)
            loc = ms(dd, n, "localisation.ac@1")
            if loc:
                det[tag][n]["ac1"] = loc
    out["detection"] = det
    # ---------------- leakage
    lk = {}
    for tag, d in (("HAI 21.03", "leakage"), ("HAI 23.05", "leakage2305"), ("BATADAL", "leakage_batadal")):
        recs = load(R / d / "leakage.json")
        by = {}
        for r in recs:
            by.setdefault(r["config"], []).append(r)
        lk[tag] = {"configs": {c: {"server": ([float(np.mean([x["server_auc"] for x in v])), float(np.std([x["server_auc"] for x in v]))]
                                              if v[0]["server_auc"] is not None else None),
                                   "private": ([float(np.mean([x["kept_private_auc"] for x in v])), float(np.std([x["kept_private_auc"] for x in v]))]
                                               if v[0]["kept_private_auc"] is not None else None),
                                   "uploaded": v[0]["uploaded_sensor_indexed_params"]}
                               for c, v in by.items()},
                   "raw": float(np.mean([r["data_corr_auc"] for r in recs])),
                   "name_only": float(recs[0].get("name_only_attacker_auc", 0.5)),
                   "components": load(R / d / "components.json")}
    out["leakage"] = lk
    # ---------------- stronger attackers
    out["attacks"] = load(R / "leakage_attacks" / "attacks.json")
    # ---------------- tuned comparisons
    tun = {"HAI 21.03": ("hai/tuned", "hai/tuned"), "HAI 23.05": ("hai2305/tuned", "hai2305/main"),
           "BATADAL": ("batadal/tuned", "batadal/main")}
    tuned = {}
    for tag, (dt, dm) in tun.items():
        def dir_of(n):
            return dt if runs(dt, n) else dm
        t = {}
        for n in ("gru_fedavg", "gru_fedpg_full", "gru_local", "stgnn_fedavg", "stgnn_fedpg", "hybrid_fedavg",
                  "hybrid_fedpg", "hybrid_local"):
            dn = dir_of(n)
            t[n] = {"auc_pr": ms(dn, n, "main.auc_pr"), "auc_roc": ms(dn, n, "main.auc_roc"),
                    "event_recall": ms(dn, n, "main.event_recall"), "fpr_sites": site_fpr(dn, n), "dir": dn}
            loc = ms(dn, n, "localisation.ac@1")
            if loc:
                t[n]["ac1"] = loc
        comps = {}
        for a, b, key in (("gru_fedavg", "gru_fedpg_full", "cost_gru"), ("gru_fedavg", "gru_local", "gain_gru"),
                          ("gru_fedpg_full", "gru_local", "gru_private_vs_local"),
                          ("stgnn_fedavg", "stgnn_fedpg", "cost_stgnn"), ("hybrid_fedavg", "hybrid_fedpg", "cost_hybrid"),
                          ("stgnn_fedpg", "gru_fedpg_full", "stgnn_vs_grupriv"), ("hybrid_fedpg", "gru_fedpg_full", "hybrid_vs_grupriv"),
                          ("hybrid_local", "gru_fedpg_full", "hybridlocal_vs_grupriv"), ("gru_fedavg", "stgnn_fedpg", "best_vs_stgnnpriv")):
            comps[key] = paired(dir_of(a), a, dir_of(b), b)
        comps["recall_stgnn_vs_grupriv"] = paired(dir_of("stgnn_fedpg"), "stgnn_fedpg", dir_of("gru_fedpg_full"), "gru_fedpg_full",
                                                  "main.event_recall")
        comps["rocauc_stgnn_vs_grupriv"] = paired(dir_of("stgnn_fedpg"), "stgnn_fedpg", dir_of("gru_fedpg_full"), "gru_fedpg_full",
                                                  "main.auc_roc")
        tuned[tag] = {"models": t, "comparisons": comps}
    out["tuned"] = tuned
    # ---------------- default-config comparisons used in the text
    dflt = {}
    for tag, d in (("HAI 21.03", "hai/main"), ("HAI 23.05", "hai2305/main"), ("BATADAL", "batadal/main")):
        dflt[tag] = {k: paired(d, a, d, b) for k, (a, b) in {
            "cost_gru": ("gru_fedavg", "gru_fedpg_full"), "gain_gru": ("gru_fedavg", "gru_local"),
            "grupriv_vs_local": ("gru_fedpg_full", "gru_local"), "cost_stgnn": ("stgnn_fedavg", "stgnn_fedpg"),
            "cost_gdn": ("gdn_fedavg", "gdn_fedpg"), "stgnnpg_vs_grulocal": ("stgnn_fedpg", "gru_local"),
            "best_vs_stgnnpriv": ("gru_fedavg", "stgnn_fedpg")}.items()}
    out["default_comparisons"] = dflt
    # ---------------- validation loss vs cost
    val = []
    for tag, d in (("HAI 21.03", "hai/main"), ("HAI 23.05", "hai2305/main"), ("BATADAL", "batadal/main")):
        for fa, fp, lab in (("gru_fedavg", "gru_fedpg_full", "GRU"), ("stgnn_fedavg", "stgnn_fedpg", "ST-GNN")):
            v0 = float(np.mean([min(h["val_loss"] for h in r["history"]) for r in runs(d, fa)]))
            v1 = float(np.mean([min(h["val_loss"] for h in r["history"]) for r in runs(d, fp)]))
            val.append({"dataset": tag, "model": lab, "val_fedavg": v0, "val_fedpg": v1, "val_change": v1 / v0 - 1,
                        "aucpr_fedavg": ms(d, fa, "main.auc_pr")[0], "aucpr_fedpg": ms(d, fp, "main.auc_pr")[0]})
    out["validation_vs_cost"] = val
    # ---------------- sensitivity (HAI 21.03)
    sens = {"full": ms("hai/main", "stgnn_fedpg", "main.auc_pr"), "nosmooth": ms("hai/main", "stgnn_fedpg", "nosmooth.auc_pr"),
            "rawerr": ms("hai/main", "stgnn_fedpg", "rawerr.auc_pr"),
            "no_graph": ms("hai/ablation", "fedpg_no_graph", "main.auc_pr"),
            "no_residual": ms("hai/ablation", "fedpg_no_residual", "main.auc_pr"),
            "linear": ms("hai/ablation", "fedpg_linear_temporal", "main.auc_pr")}
    for k, (d, n, key) in {"full_ac1": ("hai/main", "stgnn_fedpg", "localisation.ac@1"),
                           "rawerr_ac1": ("hai/main", "stgnn_fedpg", "rawerr.localisation.ac@1"),
                           "no_graph_ac1": ("hai/ablation", "fedpg_no_graph", "localisation.ac@1"),
                           "no_residual_ac1": ("hai/ablation", "fedpg_no_residual", "localisation.ac@1"),
                           "linear_ac1": ("hai/ablation", "fedpg_linear_temporal", "localisation.ac@1")}.items():
        sens[k] = ms(d, n, key)
    comm = {}
    for lab, d, n in (("fp32", "hai/main", "stgnn_fedpg"), ("int8", "hai/comm", "fedpg_int8"), ("top10", "hai/comm", "fedpg_top10"),
                      ("top1", "hai/comm", "fedpg_top1"), ("top1_noef", "hai/comm", "fedpg_top1_noef")):
        comm[lab] = {"mb": float(np.mean([r["total_uplink_MB"] for r in runs(d, n)])), "auc_pr": ms(d, n, "main.auc_pr")}
    sens["comm"] = comm
    sc = {}
    for h in (1, 4):
        for n in ("gru_local", "gru_fedavg", "stgnn_local", "stgnn_fedavg", "stgnn_fedpg"):
            sc[f"{h}h_{n}"] = ms("hai/scarce", f"{h}h__{n}", "main.auc_pr")
    sens["scarce"] = sc
    rob = {}
    for atk in ("none", "signflip", "gaussian", "alie"):
        for agg in ("fedavg", "median", "trimmed_mean", "multikrum"):
            rob[f"{atk}__{agg}"] = ms("hai/robust", f"{atk}__{agg}", "main.auc_pr")
    sens["robust"] = rob
    sel = load(R / "tuning" / "selected.json")
    search = load(R / "tuning" / "search.json")
    sens["tuning"] = {"selected": {k: v["config"] for k, v in sel.items()},
                      "search": [{"family": s["family"], "tag": s["tag"], "val": s["best_val_loss"]} for s in search]}
    out["sensitivity"] = sens
    out["efficiency"] = load(R / "efficiency.json")
    # ---------------- revision: optimisation-based / model-query attacks, DP, event bootstrap, Holm, confirmatory
    import pandas as pd
    T = R / "tables"
    out["inversion"] = pd.read_csv(T / "inversion_attacks.csv", encoding="utf-8").fillna("–").to_dict("records")
    out["dp"] = pd.read_csv(T / "dp_tradeoff.csv", encoding="utf-8").fillna("–").astype(str).to_dict("records")
    out["bootstrap"] = load(R / "bootstrap" / "bootstrap_events.json")
    out["holm"] = load(R / "bootstrap" / "holm.json")
    out["confirm"] = load(R / "bootstrap" / "confirmatory.json")
    # stronger FedPG attacker (experiments/attack_fedpg_joint.py): joint inversion over data and private parameters
    out["fedpg_joint"] = pd.read_csv(T / "fedpg_joint_attack.csv", encoding="utf-8").fillna("–").astype(str).to_dict("records")
    out["paired_leakage"] = pd.read_csv(T / "paired_leakage.csv", encoding="utf-8").astype(str).to_dict("records")
    out["calibration"] = pd.read_csv(T / "calibration_diagnosis.csv", encoding="utf-8").astype(str).to_dict("records")
    out["name_conditional"] = pd.read_csv(T / "name_conditional_leakage.csv", encoding="utf-8").astype(str).to_dict("records")
    out["revision_residual"] = pd.read_csv(T / "revision_residual.csv", encoding="utf-8").astype(str).to_dict("records")
    out["revision_fairness"] = pd.read_csv(T / "revision_fairness.csv", encoding="utf-8").astype(str).to_dict("records")
    out["fedpg_multi"] = pd.read_csv(T / "fedpg_multiround_attack.csv", encoding="utf-8").astype(str).to_dict("records")
    out["fedpg_joint_sanity"] = [load(f) for f in sorted((R / "leakage_attacks" / "fedpg_joint").glob("*__sanity.json"))]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
