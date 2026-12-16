"""Fair, validation-only hyper-parameter selection, then 3-seed final runs.

Stage 1 (search, seed 0): every candidate configuration is trained with the
same federated budget (20 rounds) and scored ONLY by its best mean
validation MSE on attack-free validation data (``tune_only``: the test set is
never evaluated, so the choice cannot be influenced by test labels).
Every model family gets a comparable grid (learning rate x window x one
architecture choice).

Stage 2 (final): the selected configuration of each family is re-trained with
seeds 0, 1, 2 and evaluated with the standard protocol; results are written
to results/hai/tuned/.

Limitation (reported): next-step forecasting MSE is a proxy for detection
quality; it is the only selection signal available without attack labels.

HAI 23.05 (--dataset 23.05, final stage only): the configurations selected on
HAI 21.03 validation data are re-run unchanged on HAI 23.05 (nothing is tuned
on 23.05); results go to results/hai2305/tuned/.

Usage: python experiments/run_tuning.py --stage search
       python experiments/run_tuning.py --stage final --seeds 0 1 2
       python experiments/run_tuning.py --stage final --dataset 23.05 --only gru_fedpg_full gru_local ...
"""
from __future__ import annotations

import argparse
import copy
import gc
import itertools
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import RESULTS_DIR  # noqa: E402
from src.utils import load_json, save_json  # noqa: E402
from run_hai import M, PG  # noqa: E402

OUT = RESULTS_DIR / "tuning"
PG_HYB = {"personalized": True, "private_prefixes": ["node_"]}

# family -> (model, fl overrides, grid over model_kw / fl / window)
FAMILIES = {
    "gru_fedavg": ("gru", {}, {"lr": [1e-3, 3e-3], "window": [30, 60], "model_kw.hidden": [128, 256]}),
    "gdn_fedavg": ("gdn", {}, {"lr": [1e-3, 3e-3], "window": [30, 60], "model_kw.topk": [10, 15]}),
    "stgnn_fedpg": ("stgnn", PG, {"lr": [1e-3, 3e-3], "window": [30, 60], "model_kw.temporal": ["conv", "linear"]}),
    # residual forecasting helped ST-GNN but the residual GRU-PG model was far below the plain GRU,
    # so for the hybrid it is a searched choice rather than fixed
    "hybrid_fedpg": ("hybrid", PG_HYB, {"lr": [1e-3, 3e-3], "window": [30, 60], "model_kw.temporal": ["conv", "linear"],
                                        "model_kw.residual": [True, False]}),
}
# Privacy-preserving GRU variants (added later): the private GRU and the local-only GRU get the same search as
# the shared GRU, so the comparison "graph models vs GRU when the topology must stay private" is between tuned models
PG_GRU_FULL = {"personalized": True, "private_prefixes": ["gru.weight_ih_l0", "head."]}
FAMILIES["gru_fedpg_full"] = ("gru", PG_GRU_FULL, FAMILIES["gru_fedavg"][2])
FAMILIES["gru_local"] = ("gru", {"mode": "local"}, FAMILIES["gru_fedavg"][2])
# Added in the revision (13 Dec 2026, reviewer: untuned baselines): the MLP forecaster and GRU-PG get the same
# validation-only search (learning rate x window x one architecture choice); nothing else changes.
PG_GRUPG = {"personalized": True, "private_prefixes": ["node_in", "node_out"]}
FAMILIES["mlp_fedavg"] = ("mlp", {}, {"lr": [1e-3, 3e-3], "window": [30, 60], "model_kw.hidden": [256, 512]})
FAMILIES["grufact_fedpg"] = ("grufact", PG_GRUPG, {"lr": [1e-3, 3e-3], "window": [30, 60], "model_kw.hidden": [128, 256]})
# extra final-stage variants that reuse a family's selected configuration
FINAL_EXTRA = {"stgnn_fedavg": ("stgnn_fedpg", {}), "hybrid_fedavg": ("hybrid_fedpg", {}),
               "hybrid_local": ("hybrid_fedpg", {"mode": "local"}),
               "gru_fedpg_head": ("gru_fedpg_full", {"private_prefixes": ["head."]}),
               "grufact_fedavg": ("grufact_fedpg", {}), "grufact_local": ("grufact_fedpg", {"mode": "local"})}


def build(model, fl_extra, cfg: dict, tune_only: bool):
    model_kw = {k.split(".", 1)[1]: v for k, v in cfg.items() if k.startswith("model_kw.")}
    fl = {**fl_extra, "lr": cfg["lr"]}
    m = M(model, fl, model_kw)
    m["window"] = cfg["window"]
    if tune_only:
        m["tune_only"] = True
    return m


def grid(g: dict):
    keys = list(g)
    for vals in itertools.product(*[g[k] for k in keys]):
        yield dict(zip(keys, vals))


def tag(cfg):
    return "_".join(f"{k.split('.')[-1]}{v}" for k, v in cfg.items())


def search():
    from src.hai_pipeline import run
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "search.json"
    res = load_json(path) if path.exists() else []
    done = {(r["family"], r["tag"]) for r in res}
    for fam, (model, fl_extra, g) in FAMILIES.items():
        for cfg in grid(g):
            t = tag(cfg)
            if (fam, t) in done:
                continue
            from src.config import adapt_gpu_memory_cap
            adapt_gpu_memory_cap(verbose=True)
            print(f"=== search {fam} {t} ===", flush=True)
            t0 = time.perf_counter()
            r = run(build(model, fl_extra, cfg, True), seed=0, verbose=False)
            res.append({"family": fam, "tag": t, "config": cfg, "best_val_loss": r["best_val_loss"],
                        "best_round": r["best_round"], "wall_s": time.perf_counter() - t0})
            save_json(res, path)
            print(f"--> val MSE {r['best_val_loss']:.5f}", flush=True)
            gc.collect()
            if torch.cuda.is_initialized():      # never create a CUDA context in CPU-only runs
                torch.cuda.empty_cache()


def selected() -> dict:
    res = load_json(OUT / "search.json")
    best = {}
    for r in res:
        if r["family"] not in best or r["best_val_loss"] < best[r["family"]]["best_val_loss"]:
            best[r["family"]] = r
    return best


def final(seeds, dataset="21.03", only=None):
    from src.hai_pipeline import run
    best = selected()
    if dataset == "21.03":
        save_json(best, OUT / "selected.json")
    jobs = {fam: (FAMILIES[fam][0], FAMILIES[fam][1], best[fam]["config"]) for fam in FAMILIES if fam in best}
    for name, (src_fam, override) in FINAL_EXTRA.items():
        if src_fam in best:
            model, fl_extra, _ = FAMILIES[src_fam]
            fl = {k: v for k, v in fl_extra.items() if k not in ("personalized", "private_prefixes")} \
                if name.endswith("fedavg") or override.get("mode") == "local" else dict(fl_extra)
            jobs[name] = (model, {**fl, **override}, best[src_fam]["config"])
    out_dir = RESULTS_DIR / {"21.03": "hai", "23.05": "hai2305", "batadal": "batadal"}[dataset] / "tuned"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (model, fl_extra, cfg) in jobs.items():
        if only and name not in only:
            continue
        for seed in seeds:
            p = out_dir / f"{name}__seed{seed}.json"
            if p.exists():
                continue
            from src.config import adapt_gpu_memory_cap
            adapt_gpu_memory_cap(verbose=True)
            print(f"=== final {name} {tag(cfg)} seed={seed} ===", flush=True)
            t0 = time.perf_counter()
            method = build(model, fl_extra, cfg, False)
            if dataset != "21.03":
                method["dataset"] = dataset
            if dataset == "batadal":
                # BATADAL: same selected hyper-parameters, but the a-priori BATADAL window/epochs (run_hai.adapt_batadal)
                from run_hai import adapt_batadal
                method = adapt_batadal(method)
            r = run(method, seed, verbose=False)
            r.pop("_server_view", None)
            r["selected_config"] = cfg
            r["wall_time_s"] = time.perf_counter() - t0
            s = r["eval"]["summary"]
            print(f"--> AUC-ROC {s['main.auc_roc']['mean']:.4f} | AUC-PR {s['main.auc_pr']['mean']:.4f} | "
                  f"AC@1 {s.get('localisation.ac@1', {}).get('mean', float('nan')):.3f}", flush=True)
            save_json(r, p)
            del r
            gc.collect()
            if torch.cuda.is_initialized():      # never create a CUDA context in CPU-only runs
                torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["search", "final"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dataset", default="21.03", choices=["21.03", "23.05", "batadal"])
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.stage == "search":
        if a.dataset != "21.03":
            raise SystemExit("the search runs on HAI 21.03 only")
        search()
    else:
        final(a.seeds, a.dataset, a.only)
