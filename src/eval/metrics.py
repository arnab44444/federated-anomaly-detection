"""Detection metrics for time-series anomaly detection.

Primary (threshold-free, comparable across methods):
  AUC-ROC, AUC-PR (average precision)
Operational (at the threshold fixed on validation data, no test tuning):
  precision, recall, F1, false-positive rate, confusion matrix,
  event recall (share of attack events with >=1 alarm), mean detection delay,
  false-alarm episodes per hour of normal operation.
Reference only (clearly labelled, NOT used for claims):
  best-F1 over all thresholds (oracle, needs test labels) and point-adjusted
  F1 (known to inflate scores; Kim et al., AAAI 2022).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score


def _events(y: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], y.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def point_adjust(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    adj = pred.copy()
    for s, e in _events(y):
        if adj[s:e].any():
            adj[s:e] = 1
    return adj


def _prf(pred, y):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def detection_metrics(scores: np.ndarray, y: np.ndarray, threshold: float,
                      segment_ids: np.ndarray | None = None, seconds_per_step: float = 1.0) -> dict:
    """``segment_ids`` marks which test file each point comes from so that
    events/alarm episodes never span two files."""
    y = y.astype(np.int8)
    if segment_ids is None:
        segment_ids = np.zeros(len(y), dtype=np.int16)
    pred = (scores > threshold).astype(np.int8)
    p, r, f = _prf(pred, y)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    n_events = detected = 0
    delays, fa_episodes = [], 0
    pa_pred = np.zeros_like(pred)
    for sid in np.unique(segment_ids):
        m = segment_ids == sid
        ys, ps = y[m], pred[m]
        pa_pred[m] = point_adjust(ps, ys)
        for s, e in _events(ys):
            n_events += 1
            hits = np.where(ps[s:e] == 1)[0]
            if len(hits):
                detected += 1
                delays.append(hits[0] * seconds_per_step)
        # alarm episodes that do not overlap any attack event
        for s, e in _events(ps):
            if not ys[s:e].any():
                fa_episodes += 1
    normal_hours = (y == 0).sum() * seconds_per_step / 3600.0

    prec_c, rec_c, _ = precision_recall_curve(y, scores)
    f1_c = 2 * prec_c * rec_c / np.maximum(prec_c + rec_c, 1e-12)
    pa_p, pa_r, pa_f = _prf(pa_pred, y)
    return {
        "auc_roc": float(roc_auc_score(y, scores)),
        "auc_pr": float(average_precision_score(y, scores)),
        "precision": p, "recall": r, "f1": f,
        "fpr": float(fp / max(fp + tn, 1)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "event_recall": detected / max(n_events, 1),
        "n_events": n_events,
        "mean_delay_s": float(np.mean(delays)) if delays else float("nan"),
        "false_alarm_episodes_per_hour": fa_episodes / max(normal_hours, 1e-9),
        "ref_best_f1_oracle": float(f1_c.max()),
        "ref_point_adjusted_f1": pa_f,
    }
