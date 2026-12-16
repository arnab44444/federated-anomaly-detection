import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from bootstrap_events import blocks, weighted_ap_sorted  # noqa: E402


def _ap(s, y, w):
    o = np.argsort(-s, kind="mergesort")
    ss = s[o]
    last = np.r_[ss[1:] != ss[:-1], True]
    return weighted_ap_sorted(y[o].astype(float), last, w[o])


def test_weighted_ap_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 500
        y = (rng.random(n) < 0.1).astype(int)
        s = np.round(rng.normal(size=n) + y, 1)            # many ties
        w = rng.integers(0, 4, n).astype(float)            # bootstrap counts, including zeros
        if (w * y).sum() == 0:
            continue
        assert abs(_ap(s, y, w) - average_precision_score(y, s, sample_weight=w)) < 1e-10
        assert abs(_ap(s, y, np.ones(n)) - average_precision_score(y, s)) < 1e-10


def test_blocks_events_and_chunks():
    y = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0])
    seg = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    bid, n_ev, n_nc = blocks(y, seg, 2)
    assert n_ev == 2
    assert bid[3] == bid[4] == 0 and bid[10] == 1            # events
    # normal runs: [0,3) -> 2 chunks, [5,7) -> 1, [7,10) (new file) -> 2, [11,12) -> 1
    assert n_nc == 6
    assert len(set(bid[[0, 1]])) == 1 and bid[2] != bid[1]
    assert bid[6] != bid[7]                                  # chunks never cross a file boundary
