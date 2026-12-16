"""Stronger topology attackers on the saved server views (CPU only, no training).

The leakage numbers of run_leakage.py use the simplest attacker (cosine
similarity of one client's per-sensor parameter vectors) and are therefore
lower bounds. This script re-attacks the SAME saved uploads
(results/leakage*/<config>__seed<k>_views.npz) with stronger attackers.
The attackers were fixed before any of them was run:

  cos   per-client |cosine| of the per-sensor vectors (= run_leakage.py;
        reproduces leakage.json as a sanity check)
  ccos  per-client |cosine| after centring the per-sensor vectors (removes the
        component shared by all sensors, e.g. a common bias direction)
  ens   the server pools all clients: mean over clients of the ccos matrices
        (under FedAvg all clients start every round from the same global
        model, so their parameter coordinates are aligned)
  sup   partial-knowledge learned attacker: the server knows every control
        loop EXCEPT the one it is attacking (e.g. from a public P&ID of a
        standard sub-system). Logistic regression on per-pair features
        [cos_k, ccos_k for every client k], leave-one-loop-out: the positive
        pairs of each loop form one fold, negative pairs are split at random
        over the same folds. Each fold model scores only its own fold, and the
        AUC is computed WITHIN each fold (positives of the held-out loop vs the
        negatives of that fold) and averaged with weights = number of positive
        pairs (pooling scores of different fold models would mix their scales).
        For comparison, the untrained ensemble attacker is scored with the same
        fold-wise metric ("ens (fold-wise)").
  sup_blk  (added after the first run, motivated by the per-block analysis of
        run_leakage.py, where the GRU output head alone leaked more than both
        blocks together) the same learned attacker on block-wise features:
        client-averaged cos and ccos of every uploaded sensor-indexed block
        and of their concatenation, so the attacker can learn from the known
        loops which block to trust instead of using the target ground truth.

  global  (added for the secure-aggregation question) the server attacks only
        the AGGREGATED model of the last round, Σ_k n_k w_k / Σ_k n_k with the
        FedAvg weights n_k = number of training windows of client k. This is
        all a server sees under secure aggregation, and it is also the global
        model broadcast to every client (so any curious client sees it too).
        Scored with cos and centred cos; reference = |corr| of the pooled data.

Reference: the same ens / sup attackers applied to the clients' raw training
data (|correlation| per client), i.e. what the data themselves reveal.
Only uploaded (server_c*) blocks are attacked; under FedPG nothing
sensor-indexed is uploaded, and the shared sensor-agnostic parameters cannot
be mapped to sensors, so the attack is not applicable.

Usage: python experiments/attack_topology.py   (both datasets if their views exist)
Writes results/leakage_attacks/attacks.json and results/tables/topology_attacks.md.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("FEDAD_FORCE_CPU", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_leakage as RL  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402
from src.hai_pipeline import get_data  # noqa: E402
from src.utils import save_json  # noqa: E402

OUT = RESULTS_DIR / "leakage_attacks"
TAB = RESULTS_DIR / "tables"
MODEL_OF = {"stgnn": "stgnn", "grufact": "grufact", "gru": "gru"}
LABEL = {"stgnn_fedavg": "ST-GNN + FedAvg", "grufact_fedavg": "GRU-PG model + FedAvg", "gru_fedavg": "GRU + FedAvg",
         "gru_fedpg_head": "GRU + FedPG (private output layer)", "mlp_fedavg": "MLP + FedAvg", "gdn_fedavg": "GDN + FedAvg", "hybrid_fedavg": "Hybrid ST-GNN-GRU + FedAvg", "raw_data": "Raw site data |corr| (reference)",
         "name_only": "Name-number attacker (BATADAL baseline)"}


def model_of(cfg: str) -> str:
    for m in ("grufact", "stgnn", "mlp", "gdn", "hybrid"):
        if cfg.startswith(m):
            return m
    return "gru"


def abs_cos(V: np.ndarray, centre: bool) -> np.ndarray:
    if centre:
        V = V - V.mean(0, keepdims=True)
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    return np.abs(Vn @ Vn.T)


def auc(sim: np.ndarray, y: np.ndarray, cand) -> float:
    return float(roc_auc_score(y, [sim[a, b] for a, b in cand]))


def folds(cand, y, loops, sensors, seed=0):
    """Fold id per candidate pair: positives -> index of (first) loop that contains both sensors; negatives
    -> random fold (same number of folds)."""
    idx = {s: i for i, s in enumerate(sensors)}
    loop_sets = [set(idx[s] for s in m if s in idx) for m in loops.values()]
    f = np.empty(len(cand), int)
    rng = np.random.default_rng(seed)
    used = set()
    for j, (a, b) in enumerate(cand):
        if y[j]:
            f[j] = next(i for i, L in enumerate(loop_sets) if a in L and b in L)
            used.add(f[j])
    used = sorted(used)
    f[~y] = rng.choice(used, size=int((~y).sum()))
    return f


def foldwise_auc(score_fn, y, fold) -> float:
    """Positive-weighted mean of the within-fold AUCs; score_fn(train_mask, test_mask) -> scores of test pairs."""
    aucs, w = [], []
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        if y[te].sum() == 0 or (~y[te]).sum() == 0:
            continue
        aucs.append(roc_auc_score(y[te], score_fn(tr, te)))
        w.append(y[te].sum())
    return float(np.average(aucs, weights=w))


def sup_auc(mats: list[np.ndarray], y, cand, fold) -> float:
    X = np.array([[m[a, b] for m in mats] for a, b in cand])

    def fn(tr, te):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        return clf.decision_function(sc.transform(X[te]))
    return foldwise_auc(fn, y, fold)


def plain_foldwise(sim: np.ndarray, y, cand, fold) -> float:
    s = np.array([sim[a, b] for a, b in cand])
    return foldwise_auc(lambda tr, te: s[te], y, fold)


def blocks(p: dict) -> list[np.ndarray]:
    """Every uploaded sensor-indexed block as an (N, d) matrix."""
    out = []
    for name, fn in (("node_emb", lambda: p["node_emb"]),
                     ("node_in.weight", lambda: p["node_in.weight"].T),
                     ("node_out.weight", lambda: np.c_[p["node_out.weight"], p["node_out.bias"]]),
                     ("gru.weight_ih_l0", lambda: p["gru.weight_ih_l0"].T),
                     ("head.weight", lambda: np.c_[p["head.weight"], p["head.bias"]])):
        if name in p:
            out.append(fn())
    if "net.6.weight" in p:                       # MLP forecaster
        out += RL.mlp_blocks(p)
    return out


def attack_views(z, model, n_clients, y, cand, fold):
    vecs, blks = [], []
    for k in range(n_clients):
        p = {key[len(f"server_c{k}_"):]: z[key] for key in z.files if key.startswith(f"server_c{k}_")}
        vecs.append(RL.sensor_vectors(p, model) if p else None)
        blks.append(blocks(p))
    if any(v is None for v in vecs):
        return None
    cos = [abs_cos(v, False) for v in vecs]
    ccos = [abs_cos(v, True) for v in vecs]
    feats = [np.mean(cos, 0), np.mean(ccos, 0)]
    if len(blks[0]) > 1:
        for b in range(len(blks[0])):
            feats += [np.mean([abs_cos(bk[b], c) for bk in blks], 0) for c in (False, True)]
    return {"cos": float(np.mean([auc(m, y, cand) for m in cos])),
            "ccos": float(np.mean([auc(m, y, cand) for m in ccos])),
            "ens": auc(np.mean(ccos, 0), y, cand),
            "ens_fold": plain_foldwise(np.mean(ccos, 0), y, cand, fold),
            "sup": sup_auc(cos + ccos, y, cand, fold),
            "sup_blk": sup_auc(feats, y, cand, fold)}


def global_attack(z, model, weights, y, cand):
    """Attack the FedAvg aggregate of the last round's uploads (what secure aggregation reveals)."""
    K = len(weights)
    names = sorted({key[len("server_c0_"):] for key in z.files if key.startswith("server_c0_")})
    if not names:
        return None
    w = np.asarray(weights, float) / np.sum(weights)
    agg = {n: sum(w[k] * z[f"server_c{k}_{n}"].astype(np.float64) for k in range(K)) for n in names}
    v = RL.sensor_vectors(agg, model)
    if v is None:
        return None
    return {"glob_cos": auc(abs_cos(v, False), y, cand), "glob_ccos": auc(abs_cos(v, True), y, cand)}


def run_dataset(version: str):
    ds = RL.DS[version]
    vdir = ds["out"]
    if not vdir.exists():
        return []
    data = get_data(version=version)
    sensors = data.sensors
    loop_pairs, cand = RL.pair_sets(sensors, ds["loops"], ds["exclude"], ds["device"], ds.get("process", RL.hai_process))
    y = np.array([frozenset(p) in loop_pairs for p in cand])
    fold = folds(cand, y, ds["loops"], sensors)
    K = len(data.clients)
    # FedAvg weights = number of training windows per client (trainer.n_train); the leakage configs use window 60
    # on HAI and the a-priori window 24 on BATADAL
    import torch
    from src.data.windows import WindowSet
    def n_train_of(cfg):
        # FedAvg weights use the config's own window (hybrid: 30 on HAI; every config: 24 on BATADAL)
        win = ds.get("window") or RL.CONFIGS.get(cfg, {}).get("window", 60)
        return [len(WindowSet(torch.zeros(len(c.train), 1), win)) for c in data.clients]
    rows = []
    if ds.get("name_attacker"):          # BATADAL: names carry information (tank/pump numbering)
        nm = ds["name_attacker"](sensors)
        rows.append({"dataset": version, "config": "name_only", "seed": None, "cos": auc(nm, y, cand), "ccos": None,
                     "ens": None, "ens_fold": plain_foldwise(nm, y, cand, fold), "sup": None, "sup_blk": None,
                     "glob_cos": None, "glob_ccos": None})
    # reference: the clients' raw training data
    corr = [np.nan_to_num(np.abs(np.corrcoef(data.scale(c.train).T))) for c in data.clients]
    rows.append({"dataset": version, "config": "raw_data", "seed": None,
                 "cos": float(np.mean([auc(m, y, cand) for m in corr])), "ccos": None,
                 "ens": auc(np.mean(corr, 0), y, cand), "ens_fold": plain_foldwise(np.mean(corr, 0), y, cand, fold),
                 "sup": sup_auc(corr, y, cand, fold), "sup_blk": None,
                 "glob_cos": auc(np.nan_to_num(np.abs(np.corrcoef(
                     np.concatenate([data.scale(c.train) for c in data.clients]).T))), y, cand), "glob_ccos": None})
    for f in sorted(vdir.glob("*__seed*_views.npz")):
        cfg, seed = f.stem.replace("_views", "").split("__seed")
        z = np.load(f)
        r = attack_views(z, model_of(cfg), K, y, cand, fold)
        if r is None:
            continue
        r.update(global_attack(z, model_of(cfg), n_train_of(cfg), y, cand) or {})
        rows.append({"dataset": version, "config": cfg, "seed": int(seed), **r})
        print(version, cfg, seed, {k: round(v, 3) for k, v in r.items()}, flush=True)
    return rows


def main():
    rows = []
    for v in ("21.03", "23.05", "batadal"):
        rows += run_dataset(v)
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(rows, OUT / "attacks.json")
    df = pd.DataFrame(rows)
    out = []
    for (v, cfg), g in df.groupby(["dataset", "config"], sort=False):
        def m(k):
            x = g[k].dropna().to_numpy(float)
            if len(x) == 0:
                return "–"
            return f"{x.mean():.3f}" if len(x) == 1 else f"{x.mean():.3f} ± {x.std():.3f}"
        out.append({"Dataset": "BATADAL" if v == "batadal" else f"HAI {v}", "Uploads attacked": LABEL.get(cfg, cfg), "seeds": int(g["seed"].notna().sum()) or "–",
                    "cos (baseline)": m("cos"), "centred cos": m("ccos"), "all-client ensemble": m("ens"),
                    "ensemble (fold-wise)": m("ens_fold"),
                    "learned, partial knowledge (fold-wise)": m("sup"), "learned, block-wise (fold-wise)": m("sup_blk"),
                    "global model only (secure aggregation), cos": m("glob_cos"),
                    "global model only, centred cos": m("glob_ccos")})
    t = pd.DataFrame(out)
    TAB.mkdir(parents=True, exist_ok=True)
    t.to_csv(TAB / "topology_attacks.csv", index=False)
    note = ("Stronger topology attackers on the same saved server views (loop-AUC; 0.5 = chance, i.e. an attacker that ignores the names). "
            "cos = run_leakage.py baseline; centred cos removes the sensor-common component; ensemble pools the "
            "uploads of all clients; the three fold-wise columns use the leave-one-loop-out AUC (weighted by "
            "positives) and are comparable with each other only; learned = logistic regression on per-client "
            "similarities, leave-one-loop-out (the attacker knows every loop except the one attacked); block-wise = the "
            "same on per-block similarities (added after the first run). FedPG configurations upload nothing "
            "sensor-indexed and are not attackable. The last two columns attack only the FedAvg aggregate of the last "
            "round (what a server sees under secure aggregation; it is also broadcast to every client); their raw-data "
            "reference is the pooled data of all clients. Raw-data rows: the same attackers on the clients' training data.")
    (TAB / "topology_attacks.md").write_text(note + "\n\n" + t.to_markdown(index=False) + "\n", encoding="utf-8")
    print(t.to_markdown(index=False))


if __name__ == "__main__":
    main()
