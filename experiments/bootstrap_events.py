"""Event-level bootstrap of AUC-PR (revision; reviewer request: the test sets are fixed, so seed-level t-tests ignore
the uncertainty from which attacks happen to be in the test data - 50 / 52 / 14 events).

Design (fixed before any bootstrap result was seen):
* Blocks: every attack event (maximal run of attack labels within a test file) is one block; the normal time steps
  are cut into contiguous chunks of 3600 steps (1 h) on HAI and 24 steps (1 day) on BATADAL, never crossing an
  event or a file boundary. A replicate draws the events with replacement (as many as there are) and, separately,
  the normal chunks with replacement; a time step's weight is the number of times its block was drawn.
* Seeds: resampled with replacement, independently for each configuration (seeds are not shared across
  architectures), so training randomness is included.
* Statistic: mean over drawn seeds of the mean over sites of the weighted average precision (= AUC-PR as
  sklearn.metrics.average_precision_score with sample weights). Comparisons use the SAME data replicate for both
  configurations (paired over the test data).
* Common time grid: configurations with different windows score slightly different time steps (the first W steps
  of each test file are not scored); all configurations are evaluated on the steps that every configuration scores.
  The table reports the full-grid and the common-grid point estimates.
* B = 2000 replicates, 95% percentile intervals, two-sided bootstrap p = 2 min(P(D* <= 0), P(D* >= 0)) (>= 1/B).

Input: results/scores/<ds>/*.npz (experiments/rerun_scores.py). Output: results/tables/bootstrap_events.md|csv and
results/bootstrap/bootstrap_events.json.
Usage: python experiments/bootstrap_events.py [--dataset 21.03 | --merge]  (per-dataset parts give exactly the same numbers
 as one sequential run: every dataset uses its own generator, default_rng(0)).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import RESULTS_DIR  # noqa: E402
from src.hai_pipeline import get_data  # noqa: E402

B = 2000
NORMAL_CHUNK = {"21.03": 3600, "23.05": 3600, "batadal": 24}
DS_NAME = {"21.03": "HAI 21.03", "23.05": "HAI 23.05", "batadal": "BATADAL"}
COMPARISONS = [  # (a, b, label): Delta = AUC-PR(a) - AUC-PR(b)
    ("gru_fedavg", "gru_fedpg_full", "GRU: cost of privacy (FedAvg − FedPG)"),
    ("gru_fedavg", "gru_local", "GRU: gain from federation (FedAvg − local)"),
    ("gru_fedpg_full", "gru_local", "GRU: FedPG − local"),
    ("stgnn_fedavg", "stgnn_fedpg", "ST-GNN: cost of privacy"),
    ("hybrid_fedavg", "hybrid_fedpg", "Hybrid: cost of privacy"),
    ("hybrid_fedavg", "hybrid_local", "Hybrid: gain from federation"),
    ("hybrid_fedpg", "hybrid_local", "Hybrid: FedPG − local"),
    ("gdn_fedavg", "gdn_fedpg", "GDN (default): cost of privacy"),
    ("stgnn_fedpg", "gru_fedpg_full", "Private: ST-GNN FedPG − GRU FedPG"),
    ("hybrid_fedpg", "gru_fedpg_full", "Private: Hybrid FedPG − GRU FedPG"),
    ("hybrid_local", "gru_fedpg_full", "Private: Hybrid local − GRU FedPG"),
    ("gru_fedavg", "stgnn_fedpg", "Shared GRU − private ST-GNN"),
    ("gru_fedavg", "hybrid_fedpg", "Shared GRU − private Hybrid"),
    ("mlp_fedavg", "stgnn_fedpg", "Shared MLP − private ST-GNN"),
]


def weighted_ap_sorted(y_s, last, w_s):
    """AP with sample weights for scores already sorted in decreasing order. ``last`` marks the last element of each
    group of tied scores (thresholds are the distinct score values, as in sklearn)."""
    tp = np.cumsum(w_s * y_s)[last]
    fp = np.cumsum(w_s * (1 - y_s))[last]
    P = tp[-1]
    if P <= 0:
        return np.nan
    prec = tp / np.maximum(tp + fp, 1e-300)
    rec = tp / P
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def blocks(y, seg, chunk):
    """Block id per time step: events first (ids 0..E-1), then normal chunks."""
    bid = np.empty(len(y), np.int64)
    ev = []
    nb = []
    i, n = 0, len(y)
    while i < n:
        j = i
        while j + 1 < n and seg[j + 1] == seg[i] and y[j + 1] == y[i]:
            j += 1
        if y[i]:
            ev.append((i, j + 1))
        else:
            for s in range(i, j + 1, chunk):
                nb.append((s, min(s + chunk, j + 1)))
        i = j + 1
    for b, (s, e) in enumerate(ev):
        bid[s:e] = b
    for b, (s, e) in enumerate(nb):
        bid[s:e] = len(ev) + b
    return bid, len(ev), len(nb)


def load(version):
    d = RESULTS_DIR / "scores" / version
    data = get_data(version=version)
    seg_len = [len(t.x) for t in data.tests]
    runs = {}
    for f in sorted(d.glob("*__seed*.npz")):
        cfg, seed = f.stem.split("__seed")
        z = np.load(f)
        src = json.loads((RESULTS_DIR / str(z["source"])).read_text())
        W = src["method"].get("window", 60)
        runs.setdefault(cfg, {})[int(seed)] = {"W": W, "scores": z["scores"], "y": z["y"], "seg": z["seg"],
                                               "ap_full": z["auc_pr_clients"],
                                               "ap_stored": (float(z["auc_pr_stored"]) if "auc_pr_stored" in z.files
                                                             else float(np.mean(z["auc_pr_clients"])))}
    return runs, seg_len


def to_common(run, seg_len, Wmax):
    """Indices of the run's scored steps that lie on the common grid (time >= Wmax in every test file)."""
    keep, off = [], 0
    for s, L in enumerate(seg_len):
        n = L - run["W"]                                  # scored steps W..L-1 of file s
        t = np.arange(run["W"], L)
        keep.append(off + np.where(t >= Wmax)[0])
        off += n
    assert off == len(run["y"]), (off, len(run["y"]))
    return np.concatenate(keep)


def _prep_config(version, cfg, seg_len, Wmax):
    """Load one configuration's runs and sort every site's scores once. The weights of a replicate are block-constant,
    so per site only the block id of each time step in score order (bid_o) is kept: w[o] == cnt[bid][o] == cnt[bid_o]."""
    d = RESULTS_DIR / "scores" / version
    out = {}
    for f in sorted(d.glob(f"{cfg}__seed*.npz")):
        seed = int(f.stem.split("__seed")[1])
        z = np.load(f)
        src = json.loads((RESULTS_DIR / str(z["source"])).read_text())
        r = {"W": src["method"].get("window", 60), "y": z["y"], "seg": z["seg"]}
        idx = to_common(r, seg_len, Wmax)
        y, seg = r["y"][idx].astype(np.int8), r["seg"][idx]
        bid, _, _ = blocks(y, seg, NORMAL_CHUNK[version])
        sites = []
        scores = z["scores"]
        for k in range(scores.shape[0]):
            s = scores[k][idx]
            o = np.argsort(-s, kind="mergesort")
            ss = s[o]
            last = np.r_[ss[1:] != ss[:-1], True]
            ys = y[o].astype(np.float64)
            a1 = weighted_ap_sorted(ys, last, np.ones(len(y)))          # sanity: equals sklearn with unit weights
            assert abs(a1 - average_precision_score(y, s)) < 1e-10, (cfg, seed, k)
            sites.append((bid[o].astype(np.int32), last, ys))
        out[seed] = {"sites": sites, "y": y, "seg": seg, "ap_full": float(np.mean(z["auc_pr_clients"])),
                     "ap_stored": (float(z["auc_pr_stored"]) if "auc_pr_stored" in z.files
                                   else float(np.mean(z["auc_pr_clients"])))}
    return out


def _boot_config(args):
    """Bootstrap of one configuration given the pre-drawn replicates (block counts and seed draws)."""
    version, cfg, seg_len, Wmax, cnts, draws, y_ref, seg_ref = args
    runs = _prep_config(version, cfg, seg_len, Wmax)
    for r in runs.values():
        assert np.array_equal(r["y"], y_ref) and np.array_equal(r["seg"], seg_ref), "labels differ on the common grid"
    seeds = sorted(runs)

    def val(s, cnt):
        return float(np.mean([weighted_ap_sorted(ys, last, cnt[bo]) for bo, last, ys in runs[s]["sites"]]))

    ones = np.ones(cnts.shape[1])
    per_seed = {s: val(s, ones) for s in seeds}
    boot = np.empty(len(cnts))
    for b in range(len(cnts)):
        sv = {s: val(s, cnts[b]) for s in set(draws[b].tolist())}    # only the seeds actually drawn
        boot[b] = float(np.mean([sv[s] for s in draws[b]]))
    return cfg, per_seed, boot, {s: runs[s]["ap_full"] for s in seeds}, {s: runs[s]["ap_stored"] for s in seeds}


def analyse(version, workers=4):
    """Same design and same random numbers as the original single loop: the generator stream (per replicate: event
    draws, chunk draws, then one seed draw per configuration in file order) is replayed first, then the
    configurations are evaluated in parallel processes. Verified to reproduce the sequential result exactly."""
    from concurrent.futures import ProcessPoolExecutor
    d = RESULTS_DIR / "scores" / version
    files = sorted(d.glob("*__seed*.npz"))
    if not files:
        return []
    order, seeds_of, Ws = [], {}, []
    for f in files:
        cfg, seed = f.stem.split("__seed")
        if cfg not in seeds_of:
            order.append(cfg)
        seeds_of.setdefault(cfg, []).append(int(seed))
        Ws.append(json.loads((RESULTS_DIR / str(np.load(f)["source"])).read_text())["method"].get("window", 60))
    data = get_data(version=version)
    seg_len = [len(t.x) for t in data.tests]
    del data
    Wmax = max(Ws)
    z0 = np.load(files[0])
    r0 = {"W": Ws[0], "y": z0["y"], "seg": z0["seg"]}
    idx = to_common(r0, seg_len, Wmax)
    y, seg = r0["y"][idx].astype(np.int8), r0["seg"][idx]
    bid, n_ev, n_nc = blocks(y, seg, NORMAL_CHUNK[version])
    print(f"{version}: {len(y)} common steps, {n_ev} events, {n_nc} normal chunks, configs {sorted(order)}", flush=True)
    rng = np.random.default_rng(0)
    cnts = np.zeros((B, n_ev + n_nc))
    draws = {c: np.empty((B, len(seeds_of[c])), np.int64) for c in order}
    for b in range(B):
        np.add.at(cnts[b], rng.integers(0, n_ev, n_ev), 1)
        np.add.at(cnts[b], n_ev + rng.integers(0, n_nc, n_nc), 1)
        for c in order:
            seeds = sorted(seeds_of[c])
            draws[c][b] = rng.choice(seeds, len(seeds), replace=True)
    jobs = [(version, c, seg_len, Wmax, cnts, draws[c], y, seg) for c in order]
    per_seed, boot, full, stored = {}, {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for c, ps, bt, af, ast in ex.map(_boot_config, jobs):
            per_seed[c], boot[c] = ps, bt
            full[c], stored[c] = float(np.mean(list(af.values()))), float(np.mean(list(ast.values())))
            print(f"  {version} {c} done", flush=True)
    point = {c: float(np.mean(list(per_seed[c].values()))) for c in per_seed}
    prep = per_seed
    rows = []
    for c in sorted(prep):
        lo, hi = np.percentile(boot[c], [2.5, 97.5])
        rows.append({"dataset": version, "kind": "config", "a": c, "b": None, "label": c,
                     "stored": stored[c], "full_grid": full[c], "common_grid": point[c], "ci_lo": lo, "ci_hi": hi})
    for a, b_, lab in COMPARISONS:
        if a not in prep or b_ not in prep:
            continue
        D = boot[a] - boot[b_]
        lo, hi = np.percentile(D, [2.5, 97.5])
        p_boot = max(2 * min(np.mean(D <= 0), np.mean(D >= 0)), 1 / B)
        common = sorted(set(per_seed[a]) & set(per_seed[b_]))
        p_t = float(stats.ttest_rel([per_seed[a][s] for s in common], [per_seed[b_][s] for s in common]).pvalue)
        rows.append({"dataset": version, "kind": "comparison", "a": a, "b": b_, "label": lab,
                     "stored": stored[a] - stored[b_], "full_grid": full[a] - full[b_],
                     "common_grid": point[a] - point[b_],
                     "ci_lo": lo, "ci_hi": hi, "p_boot": float(p_boot), "p_ttest_seeds": p_t})
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DS_NAME), help="run one dataset and save results/bootstrap/part_<ds>.json")
    ap.add_argument("--merge", action="store_true", help="build the tables from the three part files")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--suffix", default="", help="part file suffix (used to check equivalence with the old loop)")
    a = ap.parse_args()
    out = RESULTS_DIR / "bootstrap"
    out.mkdir(exist_ok=True)
    if a.dataset:
        rows = analyse(a.dataset, a.workers)
        (out / f"part_{a.dataset}{a.suffix}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        return
    if a.merge:
        rows = []
        for v in ("21.03", "23.05", "batadal"):
            rows += json.loads((out / f"part_{v}.json").read_text(encoding="utf-8"))
    else:
        rows = []
        for v in ("21.03", "23.05", "batadal"):
            rows += analyse(v, a.workers)
    (out / "bootstrap_events.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    t = []
    for r in rows:
        if r["kind"] != "comparison":
            continue
        t.append({"Dataset": DS_NAME[r["dataset"]], "Comparison (AUC-PR)": r["label"],
                  "Δ (tables)": f"{r['stored']:+.3f}", "Δ (re-run)": f"{r['full_grid']:+.3f}",
                  "Δ (re-run, common grid)": f"{r['common_grid']:+.3f}",
                  "95% bootstrap CI": f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]",
                  "bootstrap p": f"{r['p_boot']:.4f}", "t-test p (seeds)": f"{r['p_ttest_seeds']:.4f}"})
    t = pd.DataFrame(t)
    tab = RESULTS_DIR / "tables"
    t.to_csv(tab / "bootstrap_events.csv", index=False)
    cfgs = pd.DataFrame([{"Dataset": DS_NAME[r["dataset"]], "Configuration": r["a"], "AUC-PR (tables)": f"{r['stored']:.3f}", "AUC-PR (re-run)": f"{r['full_grid']:.3f}",
                          "AUC-PR (common grid)": f"{r['common_grid']:.3f}", "95% bootstrap CI": f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"}
                         for r in rows if r["kind"] == "config"])
    note = ("Event-level bootstrap (attack events and 1-h / 1-day normal chunks resampled with replacement, seeds resampled "
            f"per configuration, B = {B}). Same data replicate for both sides of a comparison. Common grid = time steps "
            "scored by every configuration (differences to the table values come only from the first W steps of each "
            "test file). Re-runs reproduce the stored runs exactly, except the BATADAL graph models, which run on the "
            "CPU and are not bit-reproducible there (both values are shown).\n\n")
    (tab / "bootstrap_events.md").write_text(note + t.to_markdown(index=False) + "\n\nPer configuration:\n\n"
                                             + cfgs.to_markdown(index=False), encoding="utf-8")
    print(t.to_string())


if __name__ == "__main__":
    main()
