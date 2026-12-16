"""Central paths, device and numerical settings.

Experiment hyper-parameters live in the experiment scripts (``experiments/``) so
that each script records exactly what it ran in its result JSON.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"

HAI_DIR = DATA_DIR / "hai" / "hai-master" / "hai-21.03"
HAI2305_DIR = DATA_DIR / "hai" / "hai-23.05"
BATADAL_DIR = DATA_DIR / "batadal"           # www.batadal.net (dataset03/04, test zip, CTOWN.INP)   # Git-LFS files fetched from github.com/icsdataset/hai (sha256-verified)
EDGE_CSV = DATA_DIR / "edge_iiotset" / "Selected dataset for ML and DL" / "ML-EdgeIIoT-dataset.csv"


def get_device() -> torch.device:
    if os.environ.get("FEDAD_FORCE_CPU") == "1" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda:0")


DEVICE = get_device()

def adapt_gpu_memory_cap(verbose: bool = False) -> float | None:
    """Adaptive VRAM cap for a GPU shared with other jobs.

    If other processes currently hold > 1.5 GB of VRAM, this process is capped
    at 20 % of the card (2.4 GB on a 12 GB RTX 3060 - still well above what
    these models need); if the GPU is otherwise idle, the cap is lifted to
    90 %. Called at import and again before every experiment run, so a long
    suite follows the GPU's state. FEDAD_GPU_MEM_FRACTION overrides it.
    Batch sizes are NOT changed (that would change the experiments); the cap
    only protects other jobs from out-of-memory errors.
    """
    if DEVICE.type != "cuda":
        return None
    if "FEDAD_GPU_MEM_FRACTION" in os.environ:
        frac = float(os.environ["FEDAD_GPU_MEM_FRACTION"])
    else:
        free, total = torch.cuda.mem_get_info(0)
        others = total - free - torch.cuda.memory_reserved(0)
        frac = 0.20 if others > 1.5 * 2**30 else 0.90
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    if verbose:
        print(f"[gpu] memory cap = {frac:.0%} of the card", flush=True)
    return frac


adapt_gpu_memory_cap()


def amp_dtype(device: torch.device | None = None) -> torch.dtype | None:
    """Autocast dtype for mixed precision.

    BF16 is preferred on Ampere (RTX 30xx): it has the FP32 exponent range, so
    large standardised inputs (some HAI sensors reach |z| > 100 under
    distribution shift) cannot overflow the way FP16 can, and no GradScaler is
    needed. Returns ``None`` (= full FP32) on CPU or unsupported GPUs, or when
    the environment variable ``FEDAD_NO_AMP=1`` is set.
    """
    device = device or DEVICE
    if device.type != "cuda" or os.environ.get("FEDAD_NO_AMP") == "1":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


for _d in (CACHE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
