"""HAI 23.05 loader and topology ground truth (skipped if the data are not present)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("FEDAD_FORCE_CPU", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from src.config import HAI2305_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (HAI2305_DIR / "hai-test2.csv").exists(), reason="HAI 23.05 not downloaded")


@pytest.fixture(scope="module")
def data():
    from src.hai_pipeline import get_data
    return get_data(version="23.05")


def test_structure(data):
    from src.data.hai import attack_events
    assert len(data.clients) == 8                                   # 4 training files x 2 periods
    assert [t.name for t in data.tests] == ["test1", "test2"]
    assert [len(attack_events(t.attack)) for t in data.tests] == [14, 38]   # official counts (README: 52)
    assert all(t.proc is None for t in data.tests)                  # no per-process labels in 23.05
    assert not any(s.startswith("x100") for s in data.sensors)      # DCS points renamed to P1_x100...
    assert set(data.process_index().tolist()) <= {0, 1, 2, 3}


def test_labels_match_official_summary(data):
    """Attack spans from the row-aligned label files equal the official summary to the second."""
    import re
    import pandas as pd
    for k, seg in ((1, data.tests[0]), (2, data.tests[1])):
        ts = pd.to_datetime(pd.read_csv(HAI2305_DIR / f"hai-test{k}.csv", usecols=["timestamp"])["timestamp"])
        from src.data.hai import attack_events
        spans = [(str(ts[s]), str(ts[e - 1])) for s, e in attack_events(seg.attack)]
        txt = (HAI2305_DIR / f"summary_label{k}.txt").read_text(encoding="latin1")
        ref = re.findall(r"\[\s*\d+\]\s+(\S+ \S+)\s+(\S+ \S+)", txt)
        assert spans == ref


def test_ground_truth_2305(data):
    import run_leakage as R
    ds = R.DS["23.05"]
    loop_pairs, cand = R.pair_sets(data.sensors, ds["loops"], ds["exclude"], ds["device"])
    assert all(m in data.sensors for L in ds["loops"].values() for m in L)
    assert loop_pairs <= {frozenset(p) for p in cand}
    names = {data.sensors[i] for p in cand for i in p}
    assert not names & ds["exclude"]                                 # undocumented setpoints never scored
    # name-guessable pairs are not candidates (a name-only attacker must stay at AUC 0.5)
    for a, b in cand:
        assert R.device_2305(data.sensors[a]) != R.device_2305(data.sensors[b])
    assert R.device_2305("P1_PP04SP") == R.device_2305("P1_PP04") == "PP04"
    assert R.device_2305("P1_PP01AR") == "PP01" and R.device_2305("P1_PCV01D") == "PCV01"


def test_2103_ground_truth_unchanged():
    """Adding 23.05 must not change the HAI 21.03 candidate set behind the reported numbers."""
    import run_leakage as R
    from src.hai_pipeline import get_data
    d = get_data()
    loop_pairs, cand = R.pair_sets(d.sensors, R.DS["21.03"]["loops"], set(), R.DS["21.03"]["device"])
    assert (len(loop_pairs), len(cand)) == (45, 482)
    assert R.pair_sets(d.sensors) == (loop_pairs, cand)
