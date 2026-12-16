"""Computational cost of every HAI detector (run on an otherwise idle GPU).

Reports per model: parameters (total / shared under FedPG / private),
uplink bytes per client per round (fp32), training step time and peak VRAM
with BF16 autocast vs FP32 at the experiment batch size, single-window
inference latency on GPU and CPU (p50/p95), and batched GPU throughput.

Usage: python experiments/benchmark_efficiency.py
"""
from __future__ import annotations

import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, amp_dtype  # noqa: E402
from src.models.ts_models import build_model  # noqa: E402
from src.utils import save_json, seed_everything  # noqa: E402

N, W, B = 57, 60, 512
# name -> (model kwargs, window, parameters kept private under FedPG; None = no FedPG variant run).
# Window / kwargs are those of the experiments (the hybrid uses its validation-selected configuration);
# for the plain GRU, FedPG = private input weights + output layer (gru_fedpg_full).
MODELS = {
    "mlp": ({}, W, None),
    "gru": ({}, W, ["gru.weight_ih_l0", "head."]),
    "usad": ({}, W, None),
    "gdn": ({}, W, ["node_emb"]),
    "stgnn": ({}, W, ["node_emb"]),
    "grufact": ({}, W, ["node_in", "node_out"]),
    "hybrid": ({"temporal": "conv", "residual": True}, 30, ["node_"]),
}


def _time(fn, n, sync):
    for _ in range(5):
        fn()
    sync()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1000)
    return np.array(ts)


def main():
    seed_everything(0)
    dev = torch.device("cuda")
    sync = torch.cuda.synchronize
    out = {"gpu": torch.cuda.get_device_name(0), "batch_size": B, "window": "per model", "n_sensors": N, "models": {}}
    for name, (kw, win, priv) in MODELS.items():
        W = win                                  # noqa: N806 - per-model window (local, shadows the default)
        rec = {"window": W}
        m = build_model(name, N, W, **kw).to(dev)
        total = sum(p.numel() for p in m.parameters())
        private = sum(p.numel() for n, p in m.named_parameters() if priv and n.startswith(tuple(priv)))
        if priv:
            assert private > 0, f"no parameter of {name} matches {priv}"
        rec.update(params=total, private_params_fedpg=private if priv else None,
                   shared_params_fedpg=total - private if priv else None,
                   uplink_MB_per_round_fedavg=4 * total / 2**20,
                   uplink_MB_per_round_fedpg=4 * (total - private) / 2**20 if priv else None)
        blk = torch.randn(B, W + 1, N, device=dev)
        for tag, dt in (("bf16", amp_dtype(dev)), ("fp32", None)):
            ac = (lambda: torch.autocast("cuda", dtype=dt)) if dt else nullcontext
            mm = build_model(name, N, W, **kw).to(dev)
            opts = mm.configure_optimizers(1e-3, 1e-5)
            torch.cuda.reset_peak_memory_stats()
            ts = _time(lambda: mm.training_step(blk, opts, 2, ac), 30, sync)
            rec[f"train_step_ms_{tag}"] = float(np.median(ts))
            rec[f"peak_vram_MB_{tag}"] = torch.cuda.max_memory_allocated() / 2**20
        m.eval()
        one = torch.randn(1, W + 1, N, device=dev)
        rec["latency_gpu_ms_p50"], rec["latency_gpu_ms_p95"] = [
            float(np.percentile(_time(lambda: m.node_errors(one), 200, sync), q)) for q in (50, 95)]
        big = torch.randn(4096, W + 1, N, device=dev)
        def batched():
            with torch.autocast("cuda", dtype=amp_dtype(dev)):
                m.node_errors(big)
        ts = _time(batched, 20, sync)
        rec["gpu_throughput_windows_per_s"] = float(4096 / (np.median(ts) / 1000))
        mc = build_model(name, N, W, **kw).eval()
        onec = one.cpu()
        torch.set_num_threads(4)
        ts = _time(lambda: mc.node_errors(onec), 100, lambda: None)
        rec["latency_cpu4t_ms_p50"], rec["latency_cpu4t_ms_p95"] = float(np.percentile(ts, 50)), float(np.percentile(ts, 95))
        out["models"][name] = rec
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    save_json(out, RESULTS_DIR / "efficiency.json")


if __name__ == "__main__":
    # Timing is only meaningful on an otherwise idle GPU; the GPU is shared with
    # other work, so this runs only when explicitly requested.
    import os
    if os.environ.get("FEDAD_RUN_BENCH") == "1" or "--force" in sys.argv:
        main()
    else:
        print("skipped: run with --force when the GPU is idle")
