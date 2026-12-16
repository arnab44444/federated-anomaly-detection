"""GPU experiments of the second revision (run on Kaggle, not on the local GPU).

Group "residual" - does the residual forecast cause the calibration difference? (pre-specified, 13 Dec 2026)
  Hypothesis: the per-site threshold failures of the private/local GRU disappear when the GRU forecasts the change
  from the last value (residual=True), and appear in GRU-PG when its residual is removed.
  (i)  GRU with the validation-selected configurations (results/tuning/selected.json) with and without residual:
       gru_{fedavg,fedpg_full,local}_res and the same-hardware references gru_{fedavg,fedpg_full,local}_ref.
  (ii) GRU-PG (default configuration) with and without its residual: grufact_{fedpg,local}_{nores,ref}  (HAI only;
       no detector fails on BATADAL).
Group "fairness" - same-hardware references for the baseline re-tuning (run_tuning.py MLP / GRU-PG families) and
  USAD with the original protocol (last round instead of validation-selected round):
  mlp_fedavg_ref, grufact_fedavg_ref, usad_fedavg_ref (validation-selected), usad_fedavg_last.

Everything else follows the main protocol (20 rounds, per-site validation thresholds, 3 seeds; BATADAL with the
a-priori BATADAL window/epochs, on the CPU). Results: results/<dataset dir>/revision/<name>__seed<s>.json.
Usage: python experiments/run_revision_gpu.py --group residual --dataset 21.03 [--seeds 0 1 2] [--deadline EPOCH]
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from run_hai import M, PG_GRU, adapt_batadal  # noqa: E402
from src.config import RESULTS_DIR, adapt_gpu_memory_cap  # noqa: E402
from src.hai_pipeline import run  # noqa: E402
from src.utils import save_json  # noqa: E402

DIR = {"21.03": "hai", "23.05": "hai2305", "batadal": "batadal"}
PG_GRU_FULL = {"personalized": True, "private_prefixes": ["gru.weight_ih_l0", "head."]}


def tuned(family):
    sel = json.loads((RESULTS_DIR / "tuning" / "selected.json").read_text())[family]["config"]
    return {"lr": sel["lr"], "window": sel["window"], "hidden": sel["model_kw.hidden"]}


def gru_cfg(family, fl_extra, residual):
    c = tuned(family)
    m = M("gru", {**fl_extra, "lr": c["lr"]}, {"hidden": c["hidden"], "residual": residual})
    m["window"] = c["window"]
    return m


def configs(group, dataset):
    out = {}
    if group == "residual":
        for fam, fl in (("gru_fedavg", {}), ("gru_fedpg_full", PG_GRU_FULL), ("gru_local", {"mode": "local"})):
            out[f"{fam}_res"] = gru_cfg(fam, fl, True)
            out[f"{fam}_ref"] = gru_cfg(fam, fl, False)
        if dataset != "batadal":
            for name, fl in (("grufact_fedpg", PG_GRU), ("grufact_local", {"mode": "local"})):
                out[f"{name}_nores"] = M("grufact", fl, {"residual": False})
                out[f"{name}_ref"] = M("grufact", fl, {"residual": True})
    elif group == "fairness":
        out["mlp_fedavg_ref"] = M("mlp")
        out["grufact_fedavg_ref"] = M("grufact")
        out["usad_fedavg_ref"] = M("usad")
        out["usad_fedavg_last"] = M("usad", {"select_last_round": True})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["residual", "fairness"], required=True)
    ap.add_argument("--dataset", choices=list(DIR), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--deadline", type=float, default=None, help="unix time after which no new run is started")
    a = ap.parse_args()
    out = RESULTS_DIR / DIR[a.dataset] / "revision"
    out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for name, method in configs(a.group, a.dataset).items():
            f = out / f"{name}__seed{seed}.json"
            if f.exists():
                print("[skip]", f.name, flush=True)
                continue
            if a.deadline and time.time() > a.deadline:
                print("[deadline] stopping before", f.name, flush=True)
                return
            adapt_gpu_memory_cap(verbose=True)
            m = copy.deepcopy(method)
            if a.dataset != "21.03":
                m["dataset"] = a.dataset
            if a.dataset == "batadal":
                m = adapt_batadal(m)
            t0 = time.time()
            r = run(m, seed, verbose=False)
            r.pop("_server_view", None)
            r.pop("_round_log", None)
            r["revision_name"] = name
            r["wall_time_s"] = time.time() - t0
            r["device"] = str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() and a.dataset != "batadal" else "cpu"
            save_json(r, f)
            pc = r["eval"]["per_client"]
            fpr = [c["main"]["confusion"]["fp"] / max(1, c["main"]["confusion"]["fp"] + c["main"]["confusion"]["tn"]) for c in pc]
            print(f"--> {a.dataset} {name} seed {seed}: AUC-PR {r['eval']['summary']['main.auc_pr']['mean']:.4f} | "
                  f"sites FPR>0.2 {sum(x > 0.2 for x in fpr)}/{len(fpr)} | best round {r.get('best_round')} | {r['wall_time_s']:.0f}s",
                  flush=True)
            del r
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
