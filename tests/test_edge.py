import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.edge_iiot import LABEL, TYPE, _fmt, audit_serialisation, partition_normal  # noqa: E402


def test_format_signature():
    assert _fmt("0") == "int" and _fmt("0.0") == "float" and _fmt("1e-3") == "float"
    assert _fmt("MQTT") == "text" and _fmt(" 12 ") == "int"


def test_audit_flags_label_dependent_format():
    df = pd.DataFrame({
        "leaky": ["0", "0", "0.0", "0.0"],
        "clean": ["1", "2", "3", "4"],
        LABEL: ["0", "0", "1", "1"],
        TYPE: ["Normal", "Normal", "DDoS", "DDoS"],
    })
    a = audit_serialisation(df).set_index("column")
    assert bool(a.loc["leaky", "flagged"]) and a.loc["leaky", "format_only_accuracy"] == 1.0
    assert not bool(a.loc["clean", "flagged"])


def test_dirichlet_partition_is_a_partition():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(i * 5, 1, size=(300, 3)) for i in range(4)]).astype(np.float32)
    parts = partition_normal(X, 5, seed=0, scheme="dirichlet", n_clusters=4)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(X) and len(np.unique(allidx)) == len(X)
    iid = partition_normal(X, 5, seed=0, scheme="iid")
    assert sorted(np.concatenate(iid).tolist()) == list(range(len(X)))
