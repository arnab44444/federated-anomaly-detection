"""Why do the validation thresholds of private / local GRUs fail at some HAI sites? (revision; diagnosis)

Uses only stored artefacts (no training): the per-site test scores and thresholds (results/scores*/, written by
rerun_scores.py and run_confirmatory.py) and the raw data.

Per client k (a contiguous operating period of the training captures) we measure how far the normal part of the
test files lies outside what client k saw in training:
  * extrapolation rate: mean over sensors of the fraction of normal test rows outside [min, max] of client k's
    training + validation data for that sensor (pooled-standardised units, tolerance 1e-6);
  * mean shift: mean over sensors of |mean(normal test) - mean(client k validation)| (pooled-sd units).
Per site (seed x client) we compute the point-wise FPR on normal test rows at the site's threshold, and the ratio
median(normal test score) / threshold, which is > 1 when the whole normal test period lies above the threshold
(a level shift rather than isolated false alarms).

Hypothesis tested (stated before the analysis, 26 Nov 2026): failures occur where the forecaster must extrapolate
(high extrapolation rate) AND its sensor-indexed output layer was fitted on one site only (private / local) AND it
forecasts absolute values (no residual x_{t-1}); a shared output layer (FedAvg) or a residual forecast (ST-GNN,
hybrid, GRU-PG) would prevent it. Spearman correlation between client extrapolation rate and site FPR is reported
per configuration (clients pooled over the two HAI versions; descriptive, n = 14 clients).

Writes results/tables/calibration_diagnosis.md|csv and results/leakage_attacks/../bootstrap/calibration_diagnosis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import RESULTS_DIR  # noqa: E402
from src.hai_pipeline import get_data  # noqa: E402

DSN = {"21.03": "HAI 21.03", "23.05": "HAI 23.05", "batadal": "BATADAL"}
CFGS = {  # config -> (output layer: shared / private / local, residual forecast?)
    "gru_fedavg": ("shared", False), "mlp_fedavg": ("shared", False), "gdn_fedavg": ("shared", False),
    "gru_fedpg_full": ("private", False), "gru_local": ("local", False), "gdn_fedpg": ("private", False),
    "stgnn_fedavg": ("shared", True), "stgnn_fedpg": ("private", True),
    "hybrid_fedavg": ("shared", True), "hybrid_fedpg": ("private", True), "hybrid_local": ("local", True)}
FAIL = 0.2


def client_shift(data):
    test_n = np.concatenate([data.scale(t.x)[t.attack == 0] for t in data.tests])
    out = []
    for c in data.clients:
        tv = np.concatenate([data.scale(c.train), data.scale(c.val)])
        lo, hi = tv.min(0) - 1e-6, tv.max(0) + 1e-6
        extr = float(np.mean(((test_n < lo) | (test_n > hi)).mean(0)))
        shift = float(np.mean(np.abs(test_n.mean(0) - data.scale(c.val).mean(0))))
        out.append({"client_name": c.name, "extrapolation": extr, "mean_shift": shift})
    return out


def site_rows(version):
    rows = []
    for d in ("scores", "scores_confirm"):
        for cfg in CFGS:
            for f in sorted((RESULTS_DIR / d / version).glob(f"{cfg}__seed*.npz")):
                z = np.load(f)
                s, t, y = z["scores"], z["thresholds"], z["y"]
                seed = int(f.stem.split("__seed")[1])
                for k in range(len(t)):
                    sk = s[k][(y == 0) & np.isfinite(s[k])]
                    rows.append({"dataset": DSN[version], "config": cfg, "seed": seed, "client": k,
                                 "replication": d == "scores_confirm",
                                 "fpr": float(np.mean(sk > t[k])), "median_ratio": float(np.median(sk) / t[k])})
    return rows


def main():
    sites, clients = [], []
    for v in ("21.03", "23.05", "batadal"):
        data = get_data(version=v)
        for k, r in enumerate(client_shift(data)):
            clients.append({"dataset": DSN[v], "client": k, **r})
        sites += site_rows(v)
        print(v, "done", flush=True)
    S, C = pd.DataFrame(sites), pd.DataFrame(clients)
    S = S.merge(C, on=["dataset", "client"])
    S["fail"] = S["fpr"] > FAIL
    # per configuration: failures, level-shift signature, correlation with extrapolation (HAI only)
    summ = []
    hai = S[S["dataset"] != "BATADAL"]
    for cfg, (outl, resid) in CFGS.items():
        g = hai[hai["config"] == cfg]
        if not len(g):
            continue
        per_client = g.groupby(["dataset", "client"]).agg(fpr=("fpr", "mean"), extr=("extrapolation", "first")).reset_index()
        rho, p = spearmanr(per_client["extr"], per_client["fpr"]) if per_client["fpr"].nunique() > 1 else (np.nan, np.nan)
        f = g[g["fail"]]
        summ.append({"config": cfg, "output layer": outl, "residual": resid,
                     "HAI sites failing (seeds 0-2)": f"{int(g[~g['replication']]['fail'].sum())}/{int((~g['replication']).sum())}",
                     "HAI sites failing (seeds 3-7)": (f"{int(g[g['replication']]['fail'].sum())}/{int(g['replication'].sum())}"
                                                      if g["replication"].any() else "–"),
                     "median score/threshold at failing sites": (f"{f['median_ratio'].median():.2f}" if len(f) else "–"),
                     "Spearman rho (client extrapolation vs FPR)": rho, "p": p})
    T = pd.DataFrame(summ)
    # client view for the private GRU
    pg = (hai[hai["config"] == "gru_fedpg_full"].groupby(["dataset", "client"])
          .agg(extrapolation=("extrapolation", "first"), mean_shift=("mean_shift", "first"),
               fails=("fail", "sum"), sites=("fail", "size"), mean_fpr=("fpr", "mean")).reset_index())
    pg["rank of extrapolation within dataset"] = pg.groupby("dataset")["extrapolation"].rank(ascending=False).astype(int)
    out = RESULTS_DIR / "tables"
    T.to_csv(out / "calibration_diagnosis.csv", index=False)
    pg.to_csv(out / "calibration_diagnosis_clients.csv", index=False)
    note = ("Diagnosis of the calibration failures (site = seed x client; failing = point-wise FPR > 0.2 on normal test "
            "rows at the site's validation threshold). Extrapolation = mean over sensors of the fraction of normal test "
            "rows outside the client's training/validation range. Median score/threshold > 1: the whole normal test "
            "period lies above the threshold (level shift). Spearman over the 14 HAI clients (client-mean FPR). "
            "Hypothesis stated before the analysis.\n\n")
    (out / "calibration_diagnosis.md").write_text(
        note + T.to_markdown(index=False, floatfmt=".3f") + "\n\nPrivate GRU (gru_fedpg_full), per client, all seeds:\n\n"
        + pg.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
    (RESULTS_DIR / "bootstrap" / "calibration_diagnosis.json").write_text(
        json.dumps({"summary": summ, "clients": pg.to_dict("records")}, indent=1, default=float), encoding="utf-8")
    print(T.to_string())
    print(pg.to_string())


if __name__ == "__main__":
    main()
