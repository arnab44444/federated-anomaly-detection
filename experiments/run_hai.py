"""Run the HAI 21.03 federated experiments.

Usage
  python experiments/run_hai.py --suite main --seeds 0 1 2
  python experiments/run_hai.py --suite ablation --seeds 0 1 2
  python experiments/run_hai.py --suite robust --seeds 0
  python experiments/run_hai.py --suite comm --seeds 0 1
  python experiments/run_hai.py --suite main --only stgnn_fedpg --seeds 0 --rounds 2   # quick check
  python experiments/run_hai.py --dataset 23.05 --suite main --seeds 0 1 2   # second ICS dataset

Every run writes results/hai/<suite>/<name>__seed<k>.json and is skipped if
that file already exists (safe to resume). With --dataset 23.05 the results go
to results/hai2305/<suite>/. All hyper-parameters are fixed
a priori and shared by all learned methods; nothing is tuned on test data.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR  # noqa: E402
from src.utils import save_json, seed_everything  # noqa: E402

COMMON_FL = dict(rounds=20, local_epochs=1, batch_size=512, lr=1e-3, weight_decay=1e-5, train_frac=0.2)


def M(model, fl=None, model_kw=None, **extra):
    d = {"model": model, "fl": {**COMMON_FL, **(fl or {})}, "model_kw": model_kw or {}, "window": 60}
    d.update(extra)
    return d


PG = {"personalized": True, "private_prefixes": ["node_emb"]}
PG_GRU = {"personalized": True, "private_prefixes": ["node_in", "node_out"]}   # sensor-indexed maps of GRU-PG

SUITES = {
    "main": {
        "zscore": M("zscore"),
        "persistence": M("persistence"),
        "iforest_central": {"model": "iforest"},
        "mlp_fedavg": M("mlp"),
        "gru_fedavg": M("gru"),
        "gru_local": M("gru", {"mode": "local"}),         # reference for the GRU FedPG variants (run_leakage.py)
        "usad_fedavg": M("usad"),
        "gdn_fedavg": M("gdn"),
        "gdn_fedpg": M("gdn", PG),
        "stgnn_fedavg": M("stgnn"),
        "stgnn_fedprox": M("stgnn", {"mu": 0.01}),
        "stgnn_fedpg": M("stgnn", PG),                    # privacy-preserving configuration under study
        "stgnn_local": M("stgnn", {"mode": "local"}),
        "grufact_fedavg": M("grufact"),
        "grufact_fedpg": M("grufact", PG_GRU),
        "grufact_local": M("grufact", {"mode": "local"}),
        "grufact_central": M("grufact", central=True),
        "gdn_central": M("gdn", central=True),
        "usad_central": M("usad", central=True),
        "gru_central": M("gru", central=True),
        "stgnn_central": M("stgnn", central=True),
    },
    "ablation": {
        "fedpg_linear_temporal": M("stgnn", PG, {"temporal": "linear"}),
        "fedpg_no_graph": M("stgnn", PG, {"graph": "none"}),
        "fedpg_no_residual": M("stgnn", PG, {"residual": False}),
    },
    "comm": {
        "fedpg_int8": M("stgnn", {**PG, "compression": "int8"}),
        "fedpg_top10": M("stgnn", {**PG, "compression": "topk", "comp_kwargs": {"ratio": 0.10}}),
        "fedpg_top1": M("stgnn", {**PG, "compression": "topk", "comp_kwargs": {"ratio": 0.01}}),
        "fedpg_top1_noef": M("stgnn", {**PG, "compression": "topk",
                                        "comp_kwargs": {"ratio": 0.01, "error_feedback": False}}),
    },
}

# Byzantine robustness: 1 of 6 clients malicious (client 5 = train3_part2), evaluated on the 5 benign clients
_rob = {}
for atk in ("none", "signflip", "gaussian", "alie"):
    for agg, kw in (("fedavg", {}), ("median", {}), ("trimmed_mean", {"beta": 0.2}), ("multikrum", {"f": 1})):
        fl = {**PG, "aggregator": agg, "agg_kwargs": kw}
        if atk != "none":
            fl.update(attack=atk, malicious=[5])
        _rob[f"{atk}__{agg}"] = M("stgnn", fl, eval_exclude=[5])
SUITES["robust"] = _rob

# Two of six clients Byzantine (clients 4 and 5); trimmed mean trims 2 per side (beta=1/3), Krum f=2
_rob2 = {}
for atk in ("signflip", "alie"):
    for agg, kw in (("fedavg", {}), ("median", {}), ("trimmed_mean", {"beta": 1 / 3}), ("multikrum", {"f": 2})):
        _rob2[f"{atk}__{agg}"] = M("stgnn", {**PG, "aggregator": agg, "agg_kwargs": kw, "attack": atk,
                                             "malicious": [4, 5]}, eval_exclude=[4, 5])
# attack-free reference evaluated on the same 4 clients (fair comparison for the 2-attacker table)
for agg, kw in (("fedavg", {}), ("median", {}), ("multikrum", {"f": 2})):
    _rob2[f"none__{agg}"] = M("stgnn", {**PG, "aggregator": agg, "agg_kwargs": kw}, eval_exclude=[4, 5])
SUITES["robust2"] = _rob2

# Data-scarce sites: each client holds only the first 1 h / 4 h of normal history
_sc = {}
for hours in (1, 4):
    rows = hours * 3600
    full = {"train_frac": 1.0}
    _sc[f"{hours}h__stgnn_local"] = M("stgnn", {**full, "mode": "local"}, train_rows=rows)
    _sc[f"{hours}h__stgnn_fedavg"] = M("stgnn", full, train_rows=rows)
    _sc[f"{hours}h__stgnn_fedpg"] = M("stgnn", {**full, **PG}, train_rows=rows)
    _sc[f"{hours}h__gru_local"] = M("gru", {**full, "mode": "local"}, train_rows=rows)
    _sc[f"{hours}h__gru_fedavg"] = M("gru", full, train_rows=rows)
    _sc[f"{hours}h__grufact_local"] = M("grufact", {**full, "mode": "local"}, train_rows=rows)
    _sc[f"{hours}h__grufact_fedavg"] = M("grufact", full, train_rows=rows)
    _sc[f"{hours}h__grufact_fedpg"] = M("grufact", {**full, **PG_GRU}, train_rows=rows)
SUITES["scarce"] = _sc

# HAI 23.05 (second ICS dataset): the main suite without the centralised upper bounds and FedProx (not part of
# any claim), plus the hybrid ST-GNN-GRU with the configuration selected on HAI 21.03 validation data
# (results/tuning/selected.json) - fixed a priori, nothing is tuned on HAI 23.05.
SKIP_2305 = {"stgnn_fedprox", "grufact_central", "gdn_central", "usad_central", "gru_central", "stgnn_central"}
_HYB = dict(model_kw={"temporal": "conv", "residual": True}, window=30)
PG_HYB = {"personalized": True, "private_prefixes": ["node_"]}
EXTRA_2305 = {
    "hybrid_fedavg": {**M("hybrid", {"lr": 3e-3}, _HYB["model_kw"]), "window": 30},
    "hybrid_fedpg": {**M("hybrid", {**PG_HYB, "lr": 3e-3}, _HYB["model_kw"]), "window": 30},
    "hybrid_local": {**M("hybrid", {**PG_HYB, "lr": 3e-3, "mode": "local"}, _HYB["model_kw"]), "window": 30},
}

# BATADAL (third dataset, a different plant: C-Town water network, hourly data, ~100x fewer rows per client).
# Fixed a priori before any BATADAL result: window = 24 h (one day; replaces the HAI windows of 30/60 s),
# every training window is used each round (train_frac = 1) with 5 local epochs, so that the number of
# gradient steps per round is of the same order as on HAI. All other settings stay as on HAI 21.03.
BATADAL_WINDOW = 24


def adapt_batadal(method: dict) -> dict:
    m = copy.deepcopy(method)
    m["window"] = BATADAL_WINDOW
    if "fl" in m:
        m["fl"] = {**m["fl"], "train_frac": 1.0, "local_epochs": 5}
    m["dataset"] = "batadal"
    return m


def run_iforest(seed: int, version: str = "21.03") -> dict:
    """Centralised Isolation Forest on the current sensor vector x_t (classical baseline)."""
    from sklearn.ensemble import IsolationForest
    from src.eval.metrics import detection_metrics
    from src.hai_pipeline import get_data, summarise
    seed_everything(seed)
    data = get_data(version=version)
    W = BATADAL_WINDOW if version == "batadal" else 60      # score the same test steps as the window models
    rng = np.random.default_rng(seed)
    Xtr = np.concatenate([data.scale(c.train) for c in data.clients])
    Xtr = Xtr[rng.choice(len(Xtr), min(200_000, len(Xtr)), replace=False)]
    t0 = time.perf_counter()
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xtr)
    train_s = time.perf_counter() - t0
    tests = [data.scale(t.x)[W:] for t in data.tests]       # same scored steps as window models
    y = np.concatenate([t.attack[W:] for t in data.tests])
    seg = np.concatenate([np.full(len(x), j) for j, x in enumerate(tests)])
    s_test = -iso.score_samples(np.concatenate(tests))
    per = []
    for c in data.clients:
        thr = float((-iso.score_samples(data.scale(c.val)[W:])).max())
        per.append({"client": c.name, "main": detection_metrics(s_test, y, thr, seg)})
    return {"method": {"model": "iforest", "dataset": version}, "seed": seed, "train_time_s": train_s,
            "eval": {"per_client": per, "summary": summarise(per)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=list(SUITES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--rounds", type=int, default=None, help="override (quick checks only)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dataset", default="21.03", choices=["21.03", "23.05", "batadal"])
    args = ap.parse_args()

    from src.hai_pipeline import run
    sub = {"21.03": "hai", "23.05": "hai2305", "batadal": "batadal"}[args.dataset]
    out_dir = Path(args.out) if args.out else RESULTS_DIR / sub / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = dict(SUITES[args.suite])
    if args.dataset in ("23.05", "batadal"):
        if args.suite != "main":
            raise SystemExit(f"{args.dataset}: only the main suite is defined")
        suite = {k: v for k, v in suite.items() if k not in SKIP_2305}
        suite.update(EXTRA_2305)
    for name, method in suite.items():
        if args.only and name not in args.only:
            continue
        for seed in args.seeds:
            path = out_dir / f"{name}__seed{seed}.json"
            if path.exists():
                print(f"[skip] {path.name}")
                continue
            method = copy.deepcopy(method)
            if args.dataset != "21.03":
                method["dataset"] = args.dataset
            if args.dataset == "batadal" and method["model"] != "iforest":
                method = adapt_batadal(method)
            if args.rounds is not None and "fl" in method:
                method["fl"]["rounds"] = args.rounds
            from src.config import adapt_gpu_memory_cap
            adapt_gpu_memory_cap(verbose=True)
            print(f"=== {args.suite}/{name} seed={seed} ===", flush=True)
            t0 = time.perf_counter()
            if method["model"] == "iforest":
                res = run_iforest(seed, args.dataset)
            else:
                keep = args.suite == "main" and seed == 0
                res = run(method, seed, keep_scores=keep)
                if keep:
                    pc = res["eval"]["per_client"][0]
                    np.savez_compressed(out_dir / f"{name}__seed{seed}_scores.npz",
                                        scores=pc.pop("_scores"), threshold=pc.pop("_threshold"),
                                        y=pc.pop("_y"), seg=pc.pop("_seg"))
            res.pop("_server_view", None)
            res["wall_time_s"] = time.perf_counter() - t0
            s = res["eval"]["summary"]
            print(f"--> AUC-ROC {s['main.auc_roc']['mean']:.4f} | AUC-PR {s['main.auc_pr']['mean']:.4f} | "
                  f"F1 {s['main.f1']['mean']:.3f} | event recall {s['main.event_recall']['mean']:.2f} "
                  f"| {res['wall_time_s']:.0f}s", flush=True)
            save_json(res, path)
            # release cached blocks between runs so that a long suite does not
            # creep towards the 12 GB limit (Windows then spills to shared memory)
            import gc
            import torch
            del res
            gc.collect()
            if torch.cuda.is_initialized():      # never create a CUDA context in CPU-only runs
                torch.cuda.empty_cache()


if __name__ == "__main__":
    out = RESULTS_DIR / "hai"
    out.mkdir(parents=True, exist_ok=True)
    main()
