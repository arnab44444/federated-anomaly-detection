"""Paired loop-level bootstrap of leakage DIFFERENCES: model attacker vs. raw-data and name references (revision).

The manuscript states that forecasters sharing sensor-indexed weights reveal the control loops "about as well as
raw-data correlation". That is an equivalence statement; the per-reference bootstrap intervals of name_baseline.py
do not test it. Here every signal is scored on the SAME bootstrap replicate of candidate pairs, so the difference
Delta = loop-AUC(signal) - loop-AUC(reference) gets a paired interval.

Resampling (as name_baseline.cluster_boot): positive pairs resampled by loop (cluster), negative pairs i.i.d.;
B = 2000, seed 0. A signal's loop-AUC is the mean of the AUCs of its similarity matrices (seed x client for uploads,
seed for aggregate models, client for raw data), recomputed in every replicate.

Signals: cosine attacker on the GRU / MLP uploads (FedAvg, views saved by run_leakage.py), and the model-query
(Jacobian) attack on the GRU / MLP aggregate model (recomputed here on the CPU with 64 N(0,1) query windows, generator
seed = seed; may differ slightly from Table VI, which used the GPU).
References: raw site data |corr| and the name heuristic (HAI: same number + letter; BATADAL: tag-number distance).

Decision rules, fixed before this script was run (26 Nov 2026):
  * equivalence margin 0.05 loop-AUC; "equivalent" if the 90% CI of Delta lies inside [-0.05, +0.05] (TOST, alpha 0.05)
  * "higher" / "lower" if the 95% CI of Delta excludes 0
Writes results/tables/paired_leakage.md|csv and results/leakage_attacks/paired_leakage.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("FEDAD_FORCE_CPU", "1")
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import attack_inversion as AI  # noqa: E402
import run_leakage as RL  # noqa: E402
from attack_topology import folds  # noqa: E402
from name_baseline import name_sim  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402
from src.hai_pipeline import get_data  # noqa: E402

B, SEED, MARGIN = 2000, 0, 0.05
SEEDS = (0, 1, 2)
torch.set_num_threads(int(os.environ.get("FEDAD_THREADS", "4")))


def cos_sim(V):
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    return np.abs(Vn @ Vn.T)


def auc_idx(s, pos_mask):
    """AUC with ties counted 1/2 (same as roc_auc_score) for score vector s and boolean positive mask."""
    r = rankdata(s)
    n_p = pos_mask.sum()
    n_n = len(s) - n_p
    return (r[pos_mask].sum() - n_p * (n_p + 1) / 2) / (n_p * n_n)


def upload_mats(ds, cfg, model):
    mats = []
    for seed in SEEDS:
        z = np.load(ds["out"] / f"{cfg}__seed{seed}_views.npz")
        K = len({k.split("_")[1] for k in z.files if k.startswith("server_c")})
        for k in range(K):
            p = {k2[len(f"server_c{k}_"):]: z[k2] for k2 in z.files if k2.startswith(f"server_c{k}_")}
            mats.append(cos_sim(RL.sensor_vectors(p, model)))
    return mats


def jacobian_agg_mats(ds, cfg, data):
    from src.data.windows import WindowSet
    mats = []
    for seed in SEEDS:
        method, slices, g_prev, ups, priv_init = AI.load_full(ds["out"] / "full" / f"{cfg}__seed{seed}.npz")
        W = method.get("window", 60)
        n_k = np.array([len(WindowSet(torch.zeros(len(c.train), 1), W)) for c in data.clients], float)
        agg = g_prev + np.tensordot(n_k / n_k.sum(), ups - g_prev, axes=1)
        m, _ = AI.make_model(method, data.n_sensors, agg, slices, priv_init)
        gen = torch.Generator(device=AI.DEVICE).manual_seed(seed)
        mats.append(AI.jacobian_sim(m, W, data.n_sensors, gen))
    return mats


def run(version):
    ds = RL.DS[version]
    data = get_data(version=version)
    sensors = data.sensors
    loop_pairs, cand = RL.pair_sets(sensors, ds["loops"], ds["exclude"], ds["device"], ds.get("process", RL.hai_process))
    y = np.array([frozenset(p) in loop_pairs for p in cand])
    fold = folds(cand, y, ds["loops"], sensors)
    ia, ib = np.array([a for a, _ in cand]), np.array([b for _, b in cand])
    vec = lambda S: S[ia, ib]
    sig = {"GRU cosine, uploads": [vec(S) for S in upload_mats(ds, "gru_fedavg", "gru")],
           "MLP cosine, uploads": [vec(S) for S in upload_mats(ds, "mlp_fedavg", "mlp")],
           "GRU Jacobian, aggregate": [vec(S) for S in jacobian_agg_mats(ds, "gru_fedavg", data)],
           "MLP Jacobian, aggregate": [vec(S) for S in jacobian_agg_mats(ds, "mlp_fedavg", data)]}
    ref = {"raw data |corr|": [vec(np.nan_to_num(np.abs(np.corrcoef(data.scale(c.train).T)))) for c in data.clients]}
    if ds.get("name_attacker"):
        ref["name heuristic (tag-number distance)"] = [vec(ds["name_attacker"](sensors))]
    else:
        ref["name heuristic (number + letter)"] = [vec(name_sim(sensors, ds["device"], True))]
    allsig = {**sig, **ref}
    point = {n: float(np.mean([auc_idx(s, y) for s in L])) for n, L in allsig.items()}

    rng = np.random.default_rng(SEED)
    pos_f = sorted(set(fold[y]))
    pos_by = {f: np.where(y & (fold == f))[0] for f in pos_f}
    neg = np.where(~y)[0]
    boot = {n: np.empty(B) for n in allsig}
    for b in range(B):
        fs = rng.choice(pos_f, len(pos_f), replace=True)
        pi = np.concatenate([pos_by[f] for f in fs])
        ni = rng.choice(neg, len(neg), replace=True)
        idx = np.r_[pi, ni]
        pm = np.r_[np.ones(len(pi), bool), np.zeros(len(ni), bool)]
        for n, L in allsig.items():
            boot[n][b] = np.mean([auc_idx(s[idx], pm) for s in L])
    rows = []
    for sn in sig:
        for rn in ref:
            d = boot[sn] - boot[rn]
            lo95, hi95 = np.percentile(d, [2.5, 97.5])
            lo90, hi90 = np.percentile(d, [5, 95])
            verdict = ("equivalent (±0.05)" if (lo90 > -MARGIN and hi90 < MARGIN) else
                       "higher" if lo95 > 0 else "lower" if hi95 < 0 else "inconclusive")
            if verdict == "equivalent (±0.05)" and (lo95 > 0 or hi95 < 0):
                verdict += ", " + ("higher" if lo95 > 0 else "lower")
            rows.append({"dataset": AI.DS_NAME[version], "signal": sn, "reference": rn,
                         "signal loop-AUC": point[sn], "reference loop-AUC": point[rn],
                         "delta": point[sn] - point[rn], "ci95_lo": lo95, "ci95_hi": hi95,
                         "ci90_lo": lo90, "ci90_hi": hi90, "verdict": verdict})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    return rows


def main():
    rows = []
    for v in ("21.03", "23.05", "batadal"):
        rows += run(v)
    (RESULTS_DIR / "leakage_attacks" / "paired_leakage.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    df = pd.DataFrame(rows)
    t = pd.DataFrame({"Dataset": df["dataset"], "Signal": df["signal"], "Reference": df["reference"],
                      "loop-AUC signal / reference": [f"{a:.3f} / {b:.3f}" for a, b in zip(df["signal loop-AUC"], df["reference loop-AUC"])],
                      "Δ": [f"{d:+.3f}" for d in df["delta"]],
                      "95% CI": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(df["ci95_lo"], df["ci95_hi"])],
                      "90% CI": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(df["ci90_lo"], df["ci90_hi"])],
                      "Verdict": df["verdict"]})
    t.to_csv(RESULTS_DIR / "tables" / "paired_leakage.csv", index=False)
    note = ("Paired loop-level bootstrap of loop-AUC differences (positive pairs resampled by loop, negatives i.i.d., "
            f"B = {B}, seed {SEED}; all signals scored on the same replicate). Equivalence margin ±{MARGIN} (TOST: 90% CI "
            "inside the margin); higher/lower: 95% CI excludes 0. Decision rules fixed before running. Jacobian matrices "
            "recomputed on the CPU.\n\n")
    (RESULTS_DIR / "tables" / "paired_leakage.md").write_text(note + t.to_markdown(index=False), encoding="utf-8")
    print(t.to_string())


if __name__ == "__main__":
    main()
