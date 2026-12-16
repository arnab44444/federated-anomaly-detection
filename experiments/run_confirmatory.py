"""Confirmatory replication on NEW seeds (revision).

Why: with 3 seeds, paired t-tests have 2 degrees of freedom; after Holm correction over the 55 tests the manuscript
uses, only 6 remain significant (results/tables/holm.md). The original 3-seed results are therefore treated as
exploratory, and the central comparisons are re-tested on five new seeds (3-7) that were never run before.

PRE-SPECIFIED (written on 24 Nov 2026, before any run with seeds 3-7 existed):
* Configurations: exactly the stored validation-tuned (or, where no tuned run exists, default) configurations
  behind Table VII - gru_fedavg, gru_fedpg_full, gru_local, stgnn_fedpg, hybrid_fedpg - on all three datasets.
  The method dict is copied from the seed-0 result file; only the seed changes.
* Family of 15 two-sided tests on AUC-PR (5 comparisons x 3 datasets), Holm-corrected at alpha = 0.05:
    C1 GRU cost of privacy        gru_fedavg - gru_fedpg_full     (same architecture: paired t-test over seeds)
    C2 GRU gain from federation   gru_fedavg - gru_local          (paired t-test)
    C3 private ST-GNN vs GRU      stgnn_fedpg - gru_fedpg_full    (different architectures: Welch t-test)
    C4 private hybrid vs GRU      hybrid_fedpg - gru_fedpg_full   (Welch t-test)
    C5 shared GRU vs private ST-GNN  gru_fedavg - stgnn_fedpg     (Welch t-test)
* Descriptive (no test): sites with point-wise FPR > 0.2 per configuration and dataset, per client.
* Scores of every site are saved (results/scores_confirm/) for the event-level bootstrap.

Output: results/<ds dir>/confirm/<cfg>__seed<s>.json, results/scores_confirm/<ds>/<cfg>__seed<s>.npz,
results/tables/confirmatory.md|csv (with --table).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from rerun_scores import source  # noqa: E402
from src.config import RESULTS_DIR, adapt_gpu_memory_cap  # noqa: E402
from src.utils import save_json  # noqa: E402

SEEDS = [3, 4, 5, 6, 7]
CONFIGS = ["gru_fedavg", "gru_fedpg_full", "gru_local", "stgnn_fedpg", "hybrid_fedpg"]
DSDIR = {"21.03": "hai", "23.05": "hai2305", "batadal": "batadal"}
DS_NAME = {"21.03": "HAI 21.03", "23.05": "HAI 23.05", "batadal": "BATADAL"}
TESTS = [("C1", "GRU: cost of privacy (FedAvg − FedPG)", "gru_fedavg", "gru_fedpg_full", "paired"),
         ("C2", "GRU: gain from federation (FedAvg − local)", "gru_fedavg", "gru_local", "paired"),
         ("C3", "Private ST-GNN FedPG − private GRU FedPG", "stgnn_fedpg", "gru_fedpg_full", "welch"),
         ("C4", "Private Hybrid FedPG − private GRU FedPG", "hybrid_fedpg", "gru_fedpg_full", "welch"),
         ("C5", "Shared GRU − private ST-GNN FedPG", "gru_fedavg", "stgnn_fedpg", "welch")]


def run_all(version, seeds, configs):
    from src.hai_pipeline import run
    out = RESULTS_DIR / DSDIR[version] / "confirm"
    sc = RESULTS_DIR / "scores_confirm" / version
    out.mkdir(parents=True, exist_ok=True)
    sc.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for cfg in configs:
            dst = out / f"{cfg}__seed{seed}.json"
            if dst.exists():
                print("[skip]", dst.name, flush=True)
                continue
            method = dict(json.loads(source(version, cfg, 0).read_text())["method"])
            assert method.get("dataset", "21.03") == version
            method["save_scores"] = True
            adapt_gpu_memory_cap()
            res = run(method, seed, verbose=False)
            pc = res["eval"]["per_client"]
            np.savez_compressed(sc / f"{cfg}__seed{seed}.npz", scores=np.stack([c.pop("_all_scores") for c in pc]),
                                thresholds=np.array([c.pop("_all_threshold") for c in pc]),
                                y=pc[0].pop("_all_y"), seg=pc[0].pop("_all_seg"),
                                auc_pr_clients=np.array([c["main"]["auc_pr"] for c in pc]),
                                source=np.array(str(dst.relative_to(RESULTS_DIR))))
            res.pop("_server_view", None)
            res["method"].pop("save_scores", None)
            save_json(res, dst)
            print(f"[ok] {version} {cfg} seed {seed}: AUC-PR {res['eval']['summary']['main.auc_pr']['mean']:.4f}", flush=True)
            del res
            gc.collect()
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def table():
    vals, fpr = {}, []
    for v, d in DSDIR.items():
        for cfg in CONFIGS:
            for f in sorted((RESULTS_DIR / d / "confirm").glob(f"{cfg}__seed*.json")):
                r = json.loads(f.read_text())
                vals.setdefault((v, cfg), {})[r["seed"]] = r["eval"]["summary"]["main.auc_pr"]["mean"]
                for c in r["eval"]["per_client"]:
                    cm = c["main"]["confusion"]
                    fpr.append({"dataset": v, "config": cfg, "seed": r["seed"], "client": c["client"],
                                "fpr": cm["fp"] / (cm["fp"] + cm["tn"])})
    rows = []
    for v in DSDIR:
        for tid, lab, a, b, kind in TESTS:
            A, Bv = vals.get((v, a), {}), vals.get((v, b), {})
            if len(A) < 2 or len(Bv) < 2:
                continue
            if kind == "paired":
                s = sorted(set(A) & set(Bv))
                xa, xb = np.array([A[i] for i in s]), np.array([Bv[i] for i in s])
                p = float(stats.ttest_rel(xa, xb).pvalue)
                d = xa - xb
                ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d)))
            else:
                xa, xb = np.array(list(A.values())), np.array(list(Bv.values()))
                res = stats.ttest_ind(xa, xb, equal_var=False)
                p = float(res.pvalue)
                ci = tuple(res.confidence_interval(0.95))
            rows.append({"dataset": v, "id": tid, "label": lab, "test": kind, "n_a": len(xa), "n_b": len(xb),
                         "mean_a": float(xa.mean()), "mean_b": float(xb.mean()), "delta": float(xa.mean() - xb.mean()),
                         "ci_lo": float(ci[0]), "ci_hi": float(ci[1]), "p": p})
    for r, a in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(a)
    F = pd.DataFrame(fpr)
    calib = []
    if len(F):
        for (v, cfg), g in F.groupby(["dataset", "config"]):
            bad = g[g.fpr > 0.2]
            calib.append({"dataset": v, "config": cfg, "sites": len(g), "sites_fpr_gt_0.2": len(bad),
                          "clients_failing": sorted(bad.client.unique().tolist()),
                          "failing_clients_by_seed_count": bad.groupby("client").size().to_dict()})
    (RESULTS_DIR / "bootstrap").mkdir(exist_ok=True)
    (RESULTS_DIR / "bootstrap" / "confirmatory.json").write_text(json.dumps({"tests": rows, "calibration": calib}, indent=1),
                                                                 encoding="utf-8")
    t = pd.DataFrame([{"Dataset": DS_NAME[r["dataset"]], "Test": f"{r['id']} {r['label']}", "Type": r["test"],
                       "seeds": f"{r['n_a']}/{r['n_b']}", "AUC-PR a / b": f"{r['mean_a']:.3f} / {r['mean_b']:.3f}",
                       "Δ": f"{r['delta']:+.3f}", "95% CI": f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]",
                       "p": f"{r['p']:.2g}", "p (Holm, 15 tests)": f"{r['p_holm']:.2g}",
                       "significant (Holm)": "yes" if r["p_holm"] < 0.05 else "no"} for r in rows])
    c = pd.DataFrame([{"Dataset": DS_NAME[x["dataset"]], "Configuration": x["config"],
                       "sites FPR > 0.2": f"{x['sites_fpr_gt_0.2']}/{x['sites']}",
                       "failing clients (seeds failing)": ", ".join(f"{k} ({n})" for k, n in x["failing_clients_by_seed_count"].items()) or "–"}
                      for x in calib])
    tab = RESULTS_DIR / "tables"
    t.to_csv(tab / "confirmatory.csv", index=False)
    note = ("Confirmatory replication on new seeds 3-7 (pre-specified in experiments/run_confirmatory.py): 15 two-sided "
            "tests on AUC-PR, Holm-corrected. Same architecture: paired t-test; different architectures: Welch t-test.\n\n")
    (tab / "confirmatory.md").write_text(note + t.to_markdown(index=False) + "\n\nCalibration on the new seeds:\n\n"
                                         + c.to_markdown(index=False), encoding="utf-8")
    print(note + t.to_string() + "\n\n" + c.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DSDIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    table() if a.table else run_all(a.dataset, a.seeds, a.configs)
