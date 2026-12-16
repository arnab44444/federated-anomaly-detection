"""Leakage BEYOND tag names: loop-AUC conditional on the name heuristic (revision; reviewer-style audit).

The paired bootstrap (paired_leakage_bootstrap.py) could not separate model leakage from what the tag names reveal.
This script asks directly whether the model attackers rank loop pairs above non-loop pairs AMONG PAIRS THAT THE NAME
HEURISTIC CANNOT DISTINGUISH. Candidate pairs are stratified by their name score (HAI: same number + letter, values
0 / 0.5 / 1 / 1.5; BATADAL: the tag-number distance); within each stratum that contains both loop and non-loop pairs,
the AUC of a signal is computed, and the strata are combined weighted by (#loop pairs x #non-loop pairs). By
construction the name heuristic scores exactly 0.5 on this name-matched AUC, so any value above 0.5 is information
that the names do not carry.

Signals: as in paired_leakage_bootstrap.py (GRU / MLP cosine on uploads, GRU / MLP Jacobian on the aggregate,
recomputed on the CPU) and raw data |corr| as a reference.
Uncertainty: positive pairs resampled by loop, negatives i.i.d. within the bootstrap (B = 2000, seed 0).
Decision rule fixed before running (26 Nov 2026): "information beyond names" if the 95% CI lies above 0.5.
Writes results/tables/name_conditional_leakage.md|csv and results/leakage_attacks/name_conditional_leakage.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("FEDAD_FORCE_CPU", "1")
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import paired_leakage_bootstrap as PB  # noqa: E402
import run_leakage as RL  # noqa: E402
from attack_inversion import DS_NAME  # noqa: E402
from attack_topology import folds  # noqa: E402
from name_baseline import name_sim  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402
from src.hai_pipeline import get_data  # noqa: E402

B, SEED = 2000, 0


def strat_auc(s, pos, strata):
    """Name-matched AUC: within-stratum AUCs weighted by n_pos * n_neg (ties count 1/2)."""
    num, den = 0.0, 0.0
    for v in np.unique(strata):
        m = strata == v
        p, n = int((pos & m).sum()), int((~pos & m).sum())
        if p == 0 or n == 0:
            continue
        r = rankdata(s[m])
        auc = (r[pos[m]].sum() - p * (p + 1) / 2) / (p * n)
        num += auc * p * n
        den += p * n
    return num / den if den else np.nan


def run(version):
    ds = RL.DS[version]
    data = get_data(version=version)
    sensors = data.sensors
    loop_pairs, cand = RL.pair_sets(sensors, ds["loops"], ds["exclude"], ds["device"], ds.get("process", RL.hai_process))
    y = np.array([frozenset(p) in loop_pairs for p in cand])
    fold = folds(cand, y, ds["loops"], sensors)
    ia, ib = np.array([a for a, _ in cand]), np.array([b for _, b in cand])
    vec = lambda S: S[ia, ib]
    name = (ds["name_attacker"](sensors) if ds.get("name_attacker") else name_sim(sensors, ds["device"], True))
    strata = np.round(vec(name), 6)
    sig = {"GRU cosine, uploads": [vec(S) for S in PB.upload_mats(ds, "gru_fedavg", "gru")],
           "MLP cosine, uploads": [vec(S) for S in PB.upload_mats(ds, "mlp_fedavg", "mlp")],
           "GRU Jacobian, aggregate": [vec(S) for S in PB.jacobian_agg_mats(ds, "gru_fedavg", data)],
           "MLP Jacobian, aggregate": [vec(S) for S in PB.jacobian_agg_mats(ds, "mlp_fedavg", data)],
           "raw data |corr| (reference)": [vec(np.nan_to_num(np.abs(np.corrcoef(data.scale(c.train).T)))) for c in data.clients],
           "name heuristic (check: 0.5)": [vec(name)]}
    # coverage: loop pairs that sit in a stratum together with non-loop pairs
    usable = np.zeros(len(y), bool)
    for v in np.unique(strata):
        m = strata == v
        if (y & m).any() and (~y & m).any():
            usable |= m
    cover = float((y & usable).sum() / y.sum())
    point = {n: float(np.mean([strat_auc(s, y, strata) for s in L])) for n, L in sig.items()}
    rng = np.random.default_rng(SEED)
    pos_f = sorted(set(fold[y]))
    pos_by = {f: np.where(y & (fold == f))[0] for f in pos_f}
    neg = np.where(~y)[0]
    boot = {n: np.empty(B) for n in sig}
    for b in range(B):
        fs = rng.choice(pos_f, len(pos_f), replace=True)
        pi = np.concatenate([pos_by[f] for f in fs])
        ni = rng.choice(neg, len(neg), replace=True)
        idx = np.r_[pi, ni]
        pm = np.r_[np.ones(len(pi), bool), np.zeros(len(ni), bool)]
        for n, L in sig.items():
            boot[n][b] = np.nanmean([strat_auc(s[idx], pm, strata[idx]) for s in L])
    rows = []
    for n in sig:
        lo, hi = np.nanpercentile(boot[n], [2.5, 97.5])
        rows.append({"dataset": DS_NAME[version], "signal": n, "name-matched loop-AUC": point[n], "ci95_lo": float(lo),
                     "ci95_hi": float(hi), "beyond names": bool(lo > 0.5) if "check" not in n else None,
                     "loop pairs usable": f"{int((y & usable).sum())}/{int(y.sum())}", "coverage": cover,
                     "strata": int(len(np.unique(strata)))})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    return rows


def main():
    rows = []
    for v in ("21.03", "23.05", "batadal"):
        rows += run(v)
    (RESULTS_DIR / "leakage_attacks" / "name_conditional_leakage.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    df = pd.DataFrame(rows)
    t = pd.DataFrame({"Dataset": df["dataset"], "Signal": df["signal"],
                      "Name-matched loop-AUC": [f"{a:.3f}" for a in df["name-matched loop-AUC"]],
                      "95% CI": [f"[{a:.3f}, {b:.3f}]" for a, b in zip(df["ci95_lo"], df["ci95_hi"])],
                      "Beyond names": ["–" if b is None else ("yes" if b else "no") for b in df["beyond names"]],
                      "Loop pairs used": df["loop pairs usable"]})
    t.to_csv(RESULTS_DIR / "tables" / "name_conditional_leakage.csv", index=False)
    note = ("Loop-AUC conditional on the name heuristic: candidate pairs stratified by name score (HAI: same number + "
            "letter; BATADAL: tag-number distance), within-stratum AUCs combined with weights n_loop x n_non-loop; the "
            f"name heuristic scores 0.5 by construction. Loop-level bootstrap, B = {B}. 'Beyond names' = 95% CI above "
            "0.5 (rule fixed before running). Jacobian recomputed on the CPU.\n\n")
    (RESULTS_DIR / "tables" / "name_conditional_leakage.md").write_text(note + t.to_markdown(index=False), encoding="utf-8")
    print(t.to_string())


if __name__ == "__main__":
    main()
