"""Name-only baselines for the topology-leakage metric, plus loop-level bootstrap CIs.

Why: the HAI candidate sets exclude pairs of the *same device*, but tags of one control loop still share the loop
number (LIT01-LCV01, FT03-FCV03). An attacker that reads the names can therefore beat 0.5. This script fixes two
simple, a-priori name heuristics and scores them with the same loop-AUC as every other attacker:

  * number         : 1 if the two device names end in the same number, else 0
  * number+letter  : number + 0.5 * (same first letter of the device name)
  * BATADAL also keeps its existing tank/pump number-distance attacker (run_leakage.name_number_sim)

A loop-level (cluster) bootstrap CI is reported for each baseline and for raw-data correlation: positive pairs are
resampled by loop, negative pairs i.i.d. (2000 replicates, seed 0). It shows how much loop-AUC moves just because the
ground truth consists of a handful of loops.

Writes results/tables/name_baseline.md|csv and results/leakage_attacks/name_baseline.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import run_leakage as RL  # noqa: E402
from attack_topology import folds  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402
from src.hai_pipeline import get_data  # noqa: E402


def name_sim(sensors, device, letter: bool) -> np.ndarray:
    def parts(t):
        d = device(t)
        m = re.search(r"(\d+)$", d)
        return (int(m.group(1)) if m else None), d[:1]
    p = [parts(t) for t in sensors]
    N = len(sensors)
    S = np.zeros((N, N))
    for a in range(N):
        for b in range(N):
            na, la = p[a]
            nb, lb = p[b]
            S[a, b] = float(na is not None and na == nb) + (0.5 * (la == lb) if letter else 0.0)
    return S


def cluster_boot(s, y, fold, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos_f = sorted(set(fold[y]))
    pos_by = {f: np.where(y & (fold == f))[0] for f in pos_f}
    neg = np.where(~y)[0]
    out = []
    for _ in range(B):
        fs = rng.choice(pos_f, len(pos_f), replace=True)
        pi = np.concatenate([pos_by[f] for f in fs])
        ni = rng.choice(neg, len(neg), replace=True)
        idx = np.r_[pi, ni]
        out.append(roc_auc_score(np.r_[np.ones(len(pi)), np.zeros(len(ni))], s[idx]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    rows = []
    for version in ("21.03", "23.05", "batadal"):
        ds = RL.DS[version]
        data = get_data(version=version)
        sensors = data.sensors
        loop_pairs, cand = RL.pair_sets(sensors, ds["loops"], ds["exclude"], ds["device"], ds.get("process", RL.hai_process))
        y = np.array([frozenset(p) in loop_pairs for p in cand])
        fold = folds(cand, y, ds["loops"], sensors)
        sims = {"name: same number": name_sim(sensors, ds["device"], False),
                "name: same number + letter": name_sim(sensors, ds["device"], True)}
        if ds.get("name_attacker"):
            sims["name: number distance (BATADAL)"] = ds["name_attacker"](sensors)
        corr = [np.nan_to_num(np.abs(np.corrcoef(data.scale(c.train).T))) for c in data.clients]
        sims["raw data: |corr|, client mean of AUCs"] = None
        for name, S in sims.items():
            if S is None:
                aucs = [roc_auc_score(y, np.array([m[a, b] for a, b in cand])) for m in corr]
                lo_hi = [cluster_boot(np.array([m[a, b] for a, b in cand]), y, fold) for m in corr]
                a, lo, hi = float(np.mean(aucs)), float(np.mean([l for l, _ in lo_hi])), float(np.mean([h for _, h in lo_hi]))
            else:
                s = np.array([S[a, b] for a, b in cand])
                a = float(roc_auc_score(y, s))
                lo, hi = cluster_boot(s, y, fold)
            rows.append({"dataset": {"21.03": "HAI 21.03", "23.05": "HAI 23.05", "batadal": "BATADAL"}[version],
                         "attacker": name, "loop pairs": int(y.sum()), "candidates": len(cand),
                         "loop-AUC": round(a, 3), "95% loop-bootstrap CI": f"[{lo:.3f}, {hi:.3f}]",
                         "ci_lo": lo, "ci_hi": hi})
            print(rows[-1])
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "tables"
    df.drop(columns=["ci_lo", "ci_hi"]).to_csv(out / "name_baseline.csv", index=False)
    note = ("Name-only baselines and loop-level bootstrap CIs (positives resampled by loop, negatives i.i.d., 2000 "
            "replicates). For raw data the CI is the mean of the per-client CI bounds. Heuristics fixed before scoring: "
            "'same number' = the device names end in the same number; '+ letter' adds 0.5 for the same first letter.\n\n")
    (out / "name_baseline.md").write_text(note + df.drop(columns=["ci_lo", "ci_hi"]).to_markdown(index=False), encoding="utf-8")
    (RESULTS_DIR / "leakage_attacks").mkdir(exist_ok=True)
    (RESULTS_DIR / "leakage_attacks" / "name_baseline.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
