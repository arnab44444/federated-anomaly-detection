"""BATADAL loader, attack labels and C-Town ground truth (skipped if the data are not present)."""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("FEDAD_FORCE_CPU", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from src.config import BATADAL_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (BATADAL_DIR / "CTOWN.INP").exists(), reason="BATADAL not downloaded")


@pytest.fixture(scope="module")
def data():
    from src.hai_pipeline import get_data
    return get_data(version="batadal")


def _inp_section(name):
    t = (BATADAL_DIR / "CTOWN.INP").read_text(encoding="latin1")
    i = t.index(f"[{name}]")
    j = t.index("\n[", i + 1)
    return [ln.split(";")[0].split() for ln in t[i:j].splitlines()[1:] if ln.split(";")[0].strip()]


def test_structure(data):
    from src.data.hai import attack_events
    assert len(data.clients) == 4
    assert [t.name for t in data.tests] == ["train2", "test"]
    assert [len(attack_events(t.attack)) for t in data.tests] == [7, 7]
    assert all(t.proc is None for t in data.tests)
    assert data.n_sensors == 36 and not any(s == "ATT_FLAG" for s in data.sensors)


def test_timeline_covers_att_flag():
    """Every row that dataset04 itself labels as attack lies inside the published timeline."""
    from src.data.batadal import TRAIN2_ATTACKS, _read, timeline_labels
    df = _read("BATADAL_dataset04.csv")
    lab = timeline_labels(df["time"], TRAIN2_ATTACKS)
    flagged = (df["ATT_FLAG"] == 1).to_numpy()
    assert flagged.sum() > 0 and not (flagged & (lab == 0)).any()


def test_ground_truth_from_inp():
    """BATADAL_CONTROL and the junction -> link map are re-derived from the published network file."""
    import run_leakage as R
    ctrl = {}
    for tok in _inp_section("CONTROLS"):
        # LINK <id> OPEN|CLOSED IF NODE <tank> BELOW|ABOVE <level>
        link, node = tok[1], tok[tok.index("NODE") + 1]
        ctrl.setdefault(node, set()).add(link)
    assert {k: set(v) for k, v in R.BATADAL_CONTROL.items()} == ctrl
    ends = {}
    for tok in _inp_section("PUMPS") + _inp_section("VALVES"):
        ends[tok[1]] = tok[0]
        ends[tok[2]] = tok[0]
    for sensor, link in R.BATADAL_LINK_OF_JUNCTION.items():
        assert ends[sensor[2:]] == link


def test_pairs(data):
    import run_leakage as R
    ds = R.DS["batadal"]
    loop_pairs, cand = R.pair_sets(data.sensors, ds["loops"], ds["exclude"], ds["device"], ds["process"])
    assert loop_pairs and loop_pairs <= {frozenset(p) for p in cand}
    for a, b in cand:
        assert R.device_batadal(data.sensors[a]) != R.device_batadal(data.sensors[b])
    # tank level of T1 and flow of PU2 (controlled by T1) is a loop pair; T1 and PU8 (controlled by T5) is not
    idx = {s: i for i, s in enumerate(data.sensors)}
    assert frozenset((idx["L_T1"], idx["F_PU2"])) in loop_pairs
    assert frozenset((idx["L_T1"], idx["F_PU8"])) not in loop_pairs
    sim = ds["name_attacker"](data.sensors)
    assert np.isfinite(sim).all()


def test_adapt_batadal():
    import run_hai as H
    m = H.adapt_batadal(H.M("gru"))
    assert m["window"] == 24 and m["fl"]["train_frac"] == 1.0 and m["fl"]["local_epochs"] == 5
    assert m["dataset"] == "batadal"
