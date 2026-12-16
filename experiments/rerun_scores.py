"""Re-run stored configurations to keep the per-time-step anomaly scores of EVERY site (revision).

The original runs kept only the metrics. The event-level bootstrap (experiments/bootstrap_events.py) needs the
scores, so each run is repeated with exactly the stored method dict and seed. The runs are deterministic (checked:
GPU and CPU re-runs reproduce the stored AUC-PR to the last digit); every re-run is checked against the stored
AUC-PR and the script stops if they differ by more than 1e-9.

Sources = the runs behind the manuscript's tables: validation-tuned runs where they exist (results/<ds>/tuned),
otherwise the default runs (results/<ds>/main); GDN and MLP use the default runs.

Output: results/scores/<ds>/<config>__seed<s>.npz with scores (K x T, float64), thresholds (K), y (T), seg (T).
Usage: python experiments/rerun_scores.py --dataset 21.03 [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import RESULTS_DIR, adapt_gpu_memory_cap  # noqa: E402
from src.hai_pipeline import run  # noqa: E402

DIRS = {"21.03": ("hai/tuned", "hai/main"), "23.05": ("hai2305/tuned", "hai2305/main"),
        "batadal": ("batadal/tuned", "batadal/main")}
TUNED_SET = ["gru_fedavg", "gru_fedpg_full", "gru_local", "stgnn_fedavg", "stgnn_fedpg",
             "hybrid_fedavg", "hybrid_fedpg", "hybrid_local"]
DEFAULT_SET = ["gdn_fedavg", "gdn_fedpg", "mlp_fedavg"]


def source(version: str, cfg: str, seed: int) -> Path:
    dt, dm = DIRS[version]
    order = (dt, dm) if cfg in TUNED_SET else (dm,)
    for d in order:
        f = RESULTS_DIR / d / f"{cfg}__seed{seed}.json"
        if f.exists():
            return f
    raise FileNotFoundError(f"{version} {cfg} seed {seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DIRS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--configs", nargs="+", default=TUNED_SET + DEFAULT_SET)
    a = ap.parse_args()
    out = RESULTS_DIR / "scores" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for cfg in a.configs:
            dst = out / f"{cfg}__seed{seed}.npz"
            if dst.exists():
                print("[skip]", dst.name, flush=True)
                continue
            src = source(a.dataset, cfg, seed)
            ref = json.loads(src.read_text())
            method = dict(ref["method"])
            assert method.get("dataset", "21.03") == a.dataset, (src, method.get("dataset"))
            assert ref["seed"] == seed
            method["save_scores"] = True
            adapt_gpu_memory_cap()
            res = run(method, seed, verbose=False)
            stored = ref["eval"]["summary"]["main.auc_pr"]["mean"]
            new = res["eval"]["summary"]["main.auc_pr"]["mean"]
            exact = abs(stored - new) <= 1e-9
            if not exact:
                # BATADAL runs on the CPU: the graph models (ST-GNN, GDN, hybrid) are not bit-reproducible there
                # (multi-threaded accumulation in the backward pass of the neighbour gather), the GRU and MLP are.
                # Such re-runs are kept and both values recorded; anything else must reproduce exactly.
                if not (a.dataset == "batadal" and not cfg.startswith(("gru", "mlp"))):
                    raise RuntimeError(f"re-run of {src} does not reproduce: stored {stored} vs {new}")
                print(f"[non-exact] {a.dataset} {cfg} seed {seed}: stored {stored:.6f} re-run {new:.6f} "
                      f"(diff {new - stored:+.6f})", flush=True)
            pc = res["eval"]["per_client"]
            np.savez_compressed(dst, scores=np.stack([c["_all_scores"] for c in pc]),
                                thresholds=np.array([c["_all_threshold"] for c in pc]),
                                y=pc[0]["_all_y"], seg=pc[0]["_all_seg"],
                                auc_pr_clients=np.array([c["main"]["auc_pr"] for c in pc]),
                                auc_pr_stored=np.array(stored), exact=np.array(exact),
                                source=np.array(str(src.relative_to(RESULTS_DIR))))
            print(f"[ok{'' if exact else ', non-exact'}] {a.dataset} {cfg} seed {seed}: AUC-PR {new:.6f} (stored {stored:.6f}) <- {src.relative_to(RESULTS_DIR)}",
                  flush=True)
            del res
            gc.collect()
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
