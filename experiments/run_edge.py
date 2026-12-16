"""Edge-IIoTset experiments.

Part A - leakage audit (with vs without the "0"/"0.0" serialisation fix):
  * serialisation audit table
  * best single-feature AUC on the test split
  * supervised MLP classifier (what most published FL-IDS papers train)
  * unsupervised auto-encoder trained on normal traffic (the legacy pipeline)
Part B - federated anomaly detection on the corrected data:
  IID vs Dirichlet(0.5) non-IID partitions over 5 clients;
  FedAvg, FedProx, local-only, centralised AE, centralised Isolation Forest.

Usage: python experiments/run_edge.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEVICE, RESULTS_DIR, amp_dtype  # noqa: E402
from src.data.edge_iiot import audit_serialisation, load_edge, partition_normal, read_raw, split  # noqa: E402
from src.data.providers import TensorData, merge  # noqa: E402
from src.eval.metrics import detection_metrics  # noqa: E402
from src.fl.trainer import ClientSpec, FederatedTrainer, FLConfig  # noqa: E402
from src.models.tabular import MLPClassifier, TabularAE  # noqa: E402
from src.utils import save_json, seed_everything  # noqa: E402

OUT = RESULTS_DIR / "edge"
N_CLIENTS = 5
FL = dict(rounds=20, local_epochs=1, batch_size=512, lr=1e-3, weight_decay=1e-5, train_frac=1.0, val_frac=1.0)


def _scale_stats(X):
    m, s = X.mean(0), X.std(0)
    return m, np.where(s < 1e-6, 1.0, s)


def _metrics(scores, y, thr):
    m = detection_metrics(scores, y, thr)
    return {k: m[k] for k in ("auc_roc", "auc_pr", "precision", "recall", "f1", "fpr", "confusion")}


def best_single_feature(X, y, names):
    best = (0.5, "")
    for j in range(X.shape[1]):
        if X[:, j].std() == 0:
            continue
        a = roc_auc_score(y, X[:, j])
        best = max(best, (max(a, 1 - a), names[j]))
    return {"auc": best[0], "feature": best[1]}


def supervised_mlp(Xtr, ytr, Xte, yte, seed, epochs=5):
    seed_everything(seed)
    m = MLPClassifier(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    Xt, yt = torch.tensor(Xtr, device=DEVICE), torch.tensor(ytr, dtype=torch.float32, device=DEVICE)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for i in torch.randperm(len(Xt), generator=g).split(512):
            i = i.to(DEVICE)
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(m(Xt[i]), yt[i]).backward()
            opt.step()
    with torch.no_grad():
        p = torch.sigmoid(m(torch.tensor(Xte, device=DEVICE))).cpu().numpy()
    return {"f1": float(f1_score(yte, p > 0.5)), "auc_roc": float(roc_auc_score(yte, p)),
            "accuracy": float(((p > 0.5) == yte).mean())}


def train_eval_fl(Xtr_n_parts, Xval_n_parts, Xte, yte, seed, mode, mu=0.0, central=False):
    seed_everything(seed)
    d = Xte.shape[1]
    to = lambda a: torch.tensor(a, device=DEVICE)
    specs = [ClientSpec(f"c{k}", TensorData(to(a)), TensorData(to(b))) for k, (a, b) in
             enumerate(zip(Xtr_n_parts, Xval_n_parts))]
    train_specs = [ClientSpec("central", merge([s.train for s in specs]), merge([s.val for s in specs]))] \
        if central else specs
    cfg = FLConfig(**FL, mode=mode, mu=mu)
    t0 = time.perf_counter()
    tr = FederatedTrainer(lambda: TabularAE(d), train_specs, cfg, DEVICE, seed)
    hist = tr.run(verbose=False)
    train_s = time.perf_counter() - t0
    dt = amp_dtype(DEVICE)
    ac = (lambda: torch.autocast("cuda", dtype=dt)) if dt else nullcontext
    per = []
    Xte_t = to(Xte)
    for k in range(len(specs)):
        model = tr.client_model(0 if central else k)
        with torch.no_grad(), ac():
            sv = model.score(specs[k].val.X).float().cpu().numpy()
            st = torch.cat([model.score(b).float() for b in Xte_t.split(8192)]).cpu().numpy()
        thr = float(np.percentile(sv, 99))      # a-priori: 1% false-alarm budget on local normal validation
        per.append(_metrics(st, yte, thr))
    keys = ("auc_roc", "auc_pr", "precision", "recall", "f1", "fpr")
    return {"per_client": per, "mean": {k: float(np.mean([p[k] for p in per])) for k in keys},
            "std": {k: float(np.std([p[k] for p in per])) for k in keys},
            "train_time_s": train_s, "uplink_MB": sum(h["uplink_bytes"] for h in hist) / 2**20,
            "history": [{k: h[k] for k in ("round", "train_loss", "val_loss")} for h in hist]}


def part_a(seeds):
    raw = read_raw()
    audit = audit_serialisation(raw)
    res = {"audit": audit.to_dict(orient="records"), "runs": []}
    for fix in (False, True):
        d = load_edge(fix_artifact=fix)
        for seed in seeds:
            tr, va, te = split(d, seed)
            m, s = _scale_stats(d.X[tr])
            sc = lambda a: ((a - m) / s).astype(np.float32)
            Xtr, Xva, Xte = sc(d.X[tr]), sc(d.X[va]), sc(d.X[te])
            ytr, yva, yte = d.y[tr], d.y[va], d.y[te]
            r = {"fix_artifact": fix, "seed": seed, "n_features": d.X.shape[1],
                 "duplicates_removed": d.n_duplicates_removed, "test_attack_share": float(yte.mean()),
                 "best_single_feature": best_single_feature(Xte, yte, d.features),
                 "supervised_mlp": supervised_mlp(Xtr, ytr, Xte, yte, seed)}
            r["central_ae"] = train_eval_fl([Xtr[ytr == 0]], [Xva[yva == 0]], Xte, yte, seed, "federated")["mean"]
            print(f"[A] fix={fix} seed={seed} single-feat AUC={r['best_single_feature']['auc']:.4f} "
                  f"({r['best_single_feature']['feature']}) | sup-MLP F1={r['supervised_mlp']['f1']:.4f} "
                  f"| AE AUC={r['central_ae']['auc_roc']:.4f}", flush=True)
            res["runs"].append(r)
    save_json(res, OUT / "audit.json")


def part_b(seeds):
    d = load_edge(fix_artifact=True)
    res = []
    for seed in seeds:
        tr, va, te = split(d, seed)
        m, s = _scale_stats(d.X[tr])
        sc = lambda a: ((a - m) / s).astype(np.float32)
        Xtr_n = sc(d.X[tr][d.y[tr] == 0])
        Xva_n = sc(d.X[va][d.y[va] == 0])
        Xte, yte = sc(d.X[te]), d.y[te]
        # isolation forest (centralised, classical)
        rng = np.random.default_rng(seed)
        iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xtr_n)
        st = -iso.score_samples(Xte)
        thr = float(np.percentile(-iso.score_samples(Xva_n), 99))
        res.append({"seed": seed, "scheme": "-", "method": "iforest_central", "mean": _metrics(st, yte, thr)})
        for scheme in ("iid", "dirichlet"):
            parts = partition_normal(Xtr_n, N_CLIENTS, seed, scheme)
            vparts = np.array_split(rng.permutation(len(Xva_n)), N_CLIENTS)
            Xp = [Xtr_n[p] for p in parts]
            Vp = [Xva_n[p] for p in vparts]
            sizes = [len(p) for p in parts]
            for name, kw in (("fedavg", dict(mode="federated")), ("fedprox", dict(mode="federated", mu=0.01)),
                             ("local", dict(mode="local")), ("central", dict(mode="federated", central=True))):
                if name == "central" and scheme == "dirichlet":
                    continue                     # identical pooled data; run once
                r = train_eval_fl(Xp, Vp, Xte, yte, seed, **kw)
                r.update(seed=seed, scheme=scheme, method=name, client_sizes=sizes)
                res.append(r)
                print(f"[B] seed={seed} {scheme:9s} {name:8s} AUC={r['mean']['auc_roc']:.4f}"
                      f"±{r['std']['auc_roc']:.4f} PR={r['mean']['auc_pr']:.4f} F1={r['mean']['f1']:.4f}", flush=True)
    save_json(res, OUT / "federated.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--part", choices=["A", "B", "AB"], default="AB")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if "A" in a.part:
        part_a(a.seeds)
    if "B" in a.part:
        part_b(a.seeds)
