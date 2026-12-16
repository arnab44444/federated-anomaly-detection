"""Turning per-sensor errors into anomaly scores and alarms.

Pipeline (identical for every detector, so comparisons are fair):

1. ``compute_node_errors``: |prediction - observation| for every sensor at
   every scorable time step of a segment (batched, on GPU).
2. ``Calibrator.fit`` on the client's own *validation* (attack-free) errors:
   per-sensor median and IQR. GDN's robust normalisation
   a_i(t) = (e_i(t) - median_i) / (IQR_i + eps) is used, BUT the statistics come
   from validation data. (The public GDN implementation computes them on the
   test errors themselves, which leaks test-set statistics.)
3. Time-step score = max_i a_i(t) (GDN), followed by a causal moving average
   of length ``smooth`` (uses only past/current scores, so it is deployable
   on-line).
4. Alarm threshold = the maximum validation score (GDN's rule), fixed before
   looking at any test data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.data.windows import WindowSet


@torch.no_grad()
def compute_node_errors(model, series: np.ndarray | torch.Tensor, window: int, device,
                        batch_size: int = 2048, autocast=None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (target_index (T',), errors (T', N) float32) for one contiguous segment."""
    model.eval()
    if not isinstance(series, torch.Tensor):
        series = torch.as_tensor(series, dtype=torch.float32)
    series = series.to(device)
    ws = WindowSet(series, window, stride=1)
    out = []
    for block in ws.iterate(batch_size):
        if autocast is not None:
            with autocast():
                e = model.node_errors(block)
        else:
            e = model.node_errors(block)
        out.append(e.float().cpu())
    return ws.target_index, torch.cat(out).numpy()


def causal_moving_average(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    c = np.cumsum(np.concatenate([[0.0], x.astype(np.float64)]))
    out = np.empty_like(x, dtype=np.float64)
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - k, 0)
    out[:] = (c[idx] - c[lo]) / (idx - lo)
    return out.astype(np.float32)


@dataclass
class Calibrator:
    eps: float = 1e-2
    smooth: int = 5
    median: np.ndarray | None = None
    iqr: np.ndarray | None = None
    threshold: float | None = None

    def fit(self, val_errors: list[np.ndarray]) -> "Calibrator":
        allv = np.concatenate(val_errors, axis=0)
        self.median = np.median(allv, axis=0)
        q75, q25 = np.percentile(allv, [75, 25], axis=0)
        self.iqr = q75 - q25
        self.threshold = float(max(self.score(e).max() for e in val_errors))
        return self

    def normalise(self, errors: np.ndarray) -> np.ndarray:
        return (errors - self.median) / (self.iqr + self.eps)

    def score(self, errors: np.ndarray) -> np.ndarray:
        return causal_moving_average(self.normalise(errors).max(axis=1), self.smooth)
