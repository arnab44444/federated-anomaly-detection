"""Quantitative process-level root-cause localisation on HAI 21.03.

Ground truth: HAI 20.07/21.03 label every attacked time step with the
attacked process(es) (attack_P1/P2/P3). For each of the 50 attack events we
take the set G of processes labelled during the event.

Prediction: per-sensor normalised errors (from the detector's own Calibrator)
are averaged over the event span; a process is scored by the maximum over its
sensors; processes are ranked (P1..P4; P4 is the HIL simulator and is never a
ground-truth target, so ranking it first counts as a miss).

Metrics: AC@k (Hit@k) = 1 if any process in G is among the top-k, averaged
over events. Expected AC@1 of a uniformly random ranking is mean(|G|/4).

The event span is given by the ground truth (localise-given-detection
setting, as in RCA benchmarks), which isolates localisation quality from
detection quality; detection is evaluated separately.
"""
from __future__ import annotations

import numpy as np

from src.data.hai import attack_events


def process_scores(norm_err: np.ndarray, proc_of_sensor: np.ndarray, n_proc: int = 4) -> np.ndarray:
    """norm_err: (T, N) -> (n_proc,) score per process over the given span."""
    per_sensor = norm_err.mean(axis=0)
    out = np.full(n_proc, -np.inf)
    for p in range(n_proc):
        m = proc_of_sensor == p
        if m.any():
            out[p] = per_sensor[m].max()
    return out


def localisation_eval(norm_errs: list[np.ndarray], target_idx: list[np.ndarray], tests, proc_of_sensor,
                      ks=(1, 2)) -> dict:
    """norm_errs[i]: (T'_i, N) normalised errors for test segment i scored at target_idx[i]."""
    hits = {k: [] for k in ks}
    rand1 = []
    per_event = []
    for ne, ti, seg in zip(norm_errs, target_idx, tests):
        pos = np.full(len(seg.x), -1)
        pos[ti] = np.arange(len(ti))
        for s, e in attack_events(seg.attack):
            rows = pos[s:e]
            rows = rows[rows >= 0]
            if len(rows) == 0:
                continue
            gt = set(np.where(seg.proc[s:e].any(axis=0))[0].tolist())
            if not gt:
                continue
            sc = process_scores(ne[rows], proc_of_sensor)
            rank = np.argsort(-sc)
            for k in ks:
                hits[k].append(float(bool(gt & set(rank[:k].tolist()))))
            rand1.append(len(gt) / 4.0)
            per_event.append({"segment": seg.name, "start": int(s), "gt": sorted(gt), "pred": rank.tolist()})
    res = {f"ac@{k}": float(np.mean(v)) for k, v in hits.items()}
    res["random_ac@1"] = float(np.mean(rand1))
    # trivial prior baseline: always answer the most frequently attacked process
    gts = [set(ev["gt"]) for ev in per_event]
    if gts:
        counts = np.bincount([p for g in gts for p in g], minlength=4)
        top = int(np.argmax(counts))
        res["majority_ac@1"] = float(np.mean([top in g for g in gts]))
        res["majority_process"] = f"P{top + 1}"
    res["n_events"] = len(rand1)
    res["events"] = per_event
    return res
