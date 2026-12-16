"""Client-level differential privacy for the GRU forecaster under FedAvg (revision; reviewer request).

Mechanism (src/fl/trainer.py, FLConfig.dp_clip / dp_noise): before sending, every client clips its update to
L2 norm C and adds N(0, (z C)^2 I) - a Gaussian mechanism applied by the client, so it protects against the
honest-but-curious server of our threat model without trusting secure aggregation.

Privacy accounting: neighbouring = one client's entire training set replaced, so the L2 sensitivity of the clipped
update is 2C. Each client is used in every one of the R = 20 rounds (no subsampling). Renyi DP of the Gaussian
mechanism: eps_RDP(alpha) = R * alpha * (2C)^2 / (2 (zC)^2) = 2 R alpha / z^2, converted with
eps = min_alpha eps_RDP(alpha) + log(1/delta) / (alpha - 1), delta = 1e-5 (Mironov 2017). The clipping norm C is set
per dataset to the median last-round update norm of the non-private GRU (seed 0); this choice uses non-private
information and is not accounted for (as is common when C is tuned).

Measured per run: detection (AUC-PR, event recall, sites with FPR > 0.2) and topology leakage of what the server
receives (cosine attacker on the sensor-indexed weights of each noised upload, and on the aggregate; plus the
GRU output layer alone). Fixed a priori: the grid of z below, 3 seeds, all other settings = gru_fedavg.

Usage: python experiments/run_dp.py --dataset 21.03      (BATADAL: FEDAD_FORCE_CPU=1, as all BATADAL runs)
       python experiments/run_dp.py --table
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import run_leakage as RL  # noqa: E402
from run_hai import adapt_batadal  # noqa: E402
from src.config import RESULTS_DIR, adapt_gpu_memory_cap  # noqa: E402
from src.hai_pipeline import get_data, run  # noqa: E402
from src.utils import save_json  # noqa: E402

Z_GRID = [-1.0, 0.0, 0.003, 0.01, 0.03, 0.1, 1.0, 3.0, 10.0]   # -1 = no DP at all (reference)
ROUNDS, DELTA = 20, 1e-5
OUT = RESULTS_DIR / "dp"
DS_NAME = {"21.03": "HAI 21.03", "23.05": "HAI 23.05", "batadal": "BATADAL"}


def epsilon(z: float, rounds: int = ROUNDS, delta: float = DELTA) -> float:
    if z <= 0:                                    # no noise (clipping only, or no DP at all)
        return float("inf")
    alphas = np.concatenate([np.linspace(1.01, 10, 900), np.linspace(10, 1e4, 10000)])
    return float(np.min(2 * rounds * alphas / z ** 2 + np.log(1 / delta) / (alphas - 1)))


def clip_norm(version: str) -> float:
    f = RL.DS[version]["out"] / "full" / "gru_fedavg__seed0.npz"
    z = np.load(f)
    return float(np.median(np.linalg.norm(z["uploads"] - z["global_prev"], axis=1)))


def cos_auc(vectors, y, cand):
    out = []
    for V in vectors:
        Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
        S = np.abs(Vn @ Vn.T)
        from sklearn.metrics import roc_auc_score
        out.append(float(roc_auc_score(y, [S[a, b] for a, b in cand])))
    return out


def leakage(sv, data, ds, n_k):
    sensors = data.sensors
    loop_pairs, cand = RL.pair_sets(sensors, ds["loops"], ds["exclude"], ds["device"], ds.get("process", RL.hai_process))
    y = np.array([frozenset(p) in loop_pairs for p in cand])
    P = sv["sensor_params"]
    w = np.asarray(n_k, float) / np.sum(n_k)
    agg = {n: sum(w[k] * P[k][n].astype(np.float64) for k in range(len(P))) for n in P[0]}
    head = lambda p: np.c_[p["head.weight"], p["head.bias"]]
    return {"leak_upload": float(np.mean(cos_auc([RL.sensor_vectors(p, "gru") for p in P], y, cand))),
            "leak_aggregate": cos_auc([RL.sensor_vectors(agg, "gru")], y, cand)[0],
            "leak_upload_head": float(np.mean(cos_auc([head(p) for p in P], y, cand))),
            "leak_aggregate_head": cos_auc([head(agg)], y, cand)[0]}


def main_run(version, seeds):
    import os
    from src.config import DEVICE
    # all DP runs in FP32: with BF16 autocast the heavily noised GRU overflows to non-finite values (z >= 1), which is
    # a numerical artefact (in FP32 the same run stays finite); BATADAL runs on the CPU in FP32 anyway
    if DEVICE.type == "cuda" and os.environ.get("FEDAD_NO_AMP") != "1":
        raise SystemExit("run the DP sweep with FEDAD_NO_AMP=1 (FP32)")
    ds = RL.DS[version]
    data = get_data(version=version)
    C = clip_norm(version)
    print(f"[dp] {version}: clip norm C = {C:.4f}", flush=True)
    (OUT / version).mkdir(parents=True, exist_ok=True)
    from src.data.windows import WindowSet
    import torch
    for seed in seeds:
        for z in Z_GRID:
            f = OUT / version / f"gru_dp_z{z}__seed{seed}.json"
            if f.exists():
                print("[skip]", f.name)
                continue
            adapt_gpu_memory_cap(verbose=True)
            method = copy.deepcopy(RL.CONFIGS["gru_fedavg"])
            if z >= 0:
                method["fl"].update({"dp_clip": C, "dp_noise": z})
            method["record_full"] = True
            if version != "21.03":
                method["dataset"] = version
            if version == "batadal":
                method = adapt_batadal(method)
            try:
                res = run(method, seed, verbose=False)
            except FloatingPointError as e:
                # the noise drove the global model to non-finite values: training diverged (recorded, not dropped)
                rec = {"dataset": version, "seed": seed, "z": z, "clip": C, "epsilon": epsilon(z), "delta": DELTA,
                       "diverged": str(e)}
                save_json({"method": method, "seed": seed, "dp_record": rec}, f)
                print(rec, flush=True)
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
                continue
            sv = res.pop("_server_view")
            res["method"].pop("record_full", None)
            fv = sv.pop("full")
            (OUT / version / "full").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / version / "full" / f"gru_dp_z{z}__seed{seed}.npz",
                                global_prev=fv["global_prev"], uploads=np.stack(fv["uploads"]),
                                slice_names=np.array(list(fv["slices"])),
                                slice_info=np.array([[o, L] for o, L, _ in fv["slices"].values()]),
                                slice_shapes=np.array([str(list(sh)) for _, _, sh in fv["slices"].values()]),
                                private_names=np.array(fv["private_names"] or [""]),
                                method=np.array(json.dumps(res["method"])),
                                auc_pr=np.array(res["eval"]["summary"]["main.auc_pr"]["mean"]))
            W = method.get("window", 60)
            n_k = [len(WindowSet(torch.zeros(len(c.train), 1), W)) for c in data.clients]
            pc = res["eval"]["per_client"]
            fpr = [c["main"]["confusion"]["fp"] / (c["main"]["confusion"]["fp"] + c["main"]["confusion"]["tn"]) for c in pc]
            rec = {"dataset": version, "seed": seed, "z": z, "clip": C, "epsilon": epsilon(z), "delta": DELTA,
                   "auc_pr": res["eval"]["summary"]["main.auc_pr"]["mean"],
                   "auc_roc": res["eval"]["summary"]["main.auc_roc"]["mean"],
                   "event_recall": res["eval"]["summary"]["main.event_recall"]["mean"],
                   "sites_fpr_gt_0.2": int(sum(x > 0.2 for x in fpr)), "n_sites": len(fpr),
                   "best_round": res["best_round"],
                   "clipped_frac_last_round": res["history"][-1].get("agg_dp_clipped_frac", res["history"][-1].get("dp_clipped_frac")),
                   **leakage(sv, data, ds, n_k)}
            res["dp_record"] = rec
            save_json(res, f)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
            del res, sv
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()


def table():
    rows = []
    for f in sorted(OUT.glob("*/gru_dp_z*__seed*.json")):
        rows.append(json.loads(f.read_text())["dp_record"])
    df = pd.DataFrame(rows)
    if "diverged" not in df:
        df["diverged"] = None
    # model-query (Jacobian) attack on the same noised server views (experiments/attack_inversion.py --dp)
    J = {}
    for v in DS_NAME:
        f = RESULTS_DIR / "leakage_attacks" / f"dp_jacobian_{v}.json"
        if f.exists():
            J[v] = pd.DataFrame(json.loads(f.read_text()))

    def jac(v, z, k):
        if v not in J:
            return "–"
        x = J[v].loc[np.isclose(J[v]["z"], z), k]
        return f"{x.mean():.3f} ± {x.std(ddof=0):.3f}" if len(x) else "–"

    out = []
    for (v, z), g_all in df.groupby(["dataset", "z"]):
        g = g_all[g_all["diverged"].isna()]
        n_div = int(g_all["diverged"].notna().sum())
        ms = lambda k: (f"{g[k].mean():.3f} ± {g[k].std(ddof=0):.3f}" if len(g) else "–")
        eps = g_all["epsilon"].iloc[0]
        out.append({"Dataset": DS_NAME[v], "noise multiplier z": "no DP" if z < 0 else z,
                     "epsilon (delta = 1e-5)": ("∞ (no DP)" if z < 0 else "∞ (clipping only)") if not np.isfinite(eps) else (f"{eps:.3g}"),
                     "seeds": f"{len(g_all)} ({n_div} diverged)" if n_div else len(g_all), "AUC-PR": ms("auc_pr"), "AUC-ROC": ms("auc_roc"), "event recall": ms("event_recall"),
                     "sites FPR > 0.2": f"{int(g['sites_fpr_gt_0.2'].sum())}/{int(g['n_sites'].sum())}" if len(g) else "–",
                     "loop-AUC, uploads": ms("leak_upload"), "loop-AUC, aggregate": ms("leak_aggregate"),
                     "loop-AUC, output layer of uploads": ms("leak_upload_head"),
                     "loop-AUC, output layer of aggregate": ms("leak_aggregate_head"),
                     "Jacobian attack, client models": jac(v, z, "jac_auc"),
                     "Jacobian attack, aggregate model": jac(v, z, "jac_global_auc")})
    t = pd.DataFrame(out)
    t.to_csv(RESULTS_DIR / "tables" / "dp_tradeoff.csv", index=False)
    note = ("Client-level DP (clip to C, Gaussian noise z*C, applied by each client before upload) for GRU + FedAvg; "
            "epsilon from the RDP accountant for 20 rounds, replace-one-client adjacency (sensitivity 2C), delta = 1e-5. "
            "C = median last-round update norm of the non-private run (seed 0), not accounted for. All runs FP32. Loop-AUC with the "
            "cosine attacker on what the server receives; Jacobian = model-query attack on the noised client models and "
            "on their aggregate (experiments/attack_inversion.py --dp); 0.5 = chance.\n\n")
    (RESULTS_DIR / "tables" / "dp_tradeoff.md").write_text(note + t.to_markdown(index=False), encoding="utf-8")
    print(t.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DS_NAME))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    table() if a.table else main_run(a.dataset, a.seeds)
