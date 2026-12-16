"""Optimisation-based and model-query topology attacks (revision; reviewer request).

The similarity attackers of attack_topology.py read the sensor-indexed weights directly. This script adds two
attacks that use the *whole* model the server holds in the last round (results/<leakage dir>/full/*.npz, recorded by
run_leakage.py --record-full):

1. Gradient inversion (Geiping et al., NeurIPS 2020, cosine-similarity matching). The server knows the broadcast
   global model w and client k's upload w_k = w + u_k. Local training descends the loss, so -u_k points along the
   (accumulated) training gradient. The attacker optimises a dummy batch X (B windows of W+1 steps) such that the
   gradient of the training loss at w, restricted to the parameters the server sees, has maximal cosine similarity
   with -u_k, with a total-variation prior along time. The control topology is then read from |corr| of the
   reconstructed sensor series (same loop-AUC as everywhere else). Multi-step local training with AdamW makes -u_k
   only approximately a gradient, which is the standard single-step approximation for FedAvg.

2. Jacobian (model-query) attack. With the client model w_k the server can query the forecaster: S_ij = mean over
   inputs of sum_t |d yhat_i / d x_{t,j}| measures how strongly sensor j's history drives the forecast of sensor i.
   Inputs: N(0, 1) windows (data-free; the data are standardised). The pair score is (S_ij + S_ji) / 2. The same
   attack on the aggregated model w + sum_k (n_k / n) u_k is the secure-aggregation view.

Under FedPG the server does not see the private (sensor-indexed) parameters. The attacker then uses their common
initial values, which the server chose (identical initialisation at every client), and matches only the shared
parameters. This is the strongest attacker the threat model allows; it cannot know the trained private values.

Sanity check (validates the inversion implementation): for one client per dataset the attacker inverts the EXACT
gradient of a known batch of real training windows at w. We report the achieved cosine and the Pearson
correlation between the |corr| matrices (upper triangle) of the reconstruction and of the true batch, and the
loop-AUC of both. All attack hyper-parameters are fixed below before any result was inspected.

Writes results/leakage_attacks/inversion.json and results/tables/inversion_attacks.md|csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import run_leakage as RL  # noqa: E402
from src.config import DEVICE, RESULTS_DIR  # noqa: E402
from src.hai_pipeline import get_data  # noqa: E402
from src.models.ts_models import build_model  # noqa: E402
from src.utils import save_json  # noqa: E402

# ---- fixed a priori ---------------------------------------------------------------------------------------------
INV_BATCH = 32          # dummy windows per client
INV_ITERS = 400         # Adam steps
INV_LR = 0.1
INV_TV = 1e-2           # weight of the total-variation prior along time
JAC_BATCH = 64          # random query windows for the Jacobian attack
INV_CLIENTS = "even"    # gradient inversion on clients 0, 2, 4, ... (compute budget; Jacobian uses every client).
                        # Fixed on 24 Nov 2026 before any GRU / ST-GNN / GDN / hybrid inversion result existed.
SEED = 0
# -------------------------------------------------------------------------------------------------------------------
torch.backends.cudnn.enabled = False          # cuDNN RNNs do not support the double backward of gradient matching
OUT = RESULTS_DIR / "leakage_attacks"
TAB = RESULTS_DIR / "tables"
DS_NAME = {"21.03": "HAI 21.03", "23.05": "HAI 23.05", "batadal": "BATADAL"}


def load_full(path: Path):
    z = np.load(path, allow_pickle=False)
    method = json.loads(str(z["method"]))
    slices = {n: (int(o), int(L), tuple(json.loads(sh))) for n, (o, L), sh in
              zip(z["slice_names"], z["slice_info"], z["slice_shapes"])}
    priv_names = [n for n in z["private_names"] if n]
    priv_init = {n: z[f"private_init_{i}"] for i, n in enumerate(priv_names)}
    return method, slices, z["global_prev"], z["uploads"], priv_init


def make_model(method, n_sensors, shared_vec, slices, priv_init):
    torch.manual_seed(SEED)
    m = build_model(method["model"], n_sensors, method.get("window", 60), **method.get("model_kw", {})).to(DEVICE)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n in slices:
                o, L, sh = slices[n]
                p.copy_(torch.as_tensor(shared_vec[o:o + L]).view(sh))
            elif n in priv_init:
                p.copy_(torch.as_tensor(priv_init[n]))
            else:
                raise KeyError(f"parameter {n} neither shared nor private")
    m.eval()
    shared = [p for n, p in m.named_parameters() if n in slices]
    for n, p in m.named_parameters():
        p.requires_grad_(n in slices)
    return m, shared


def grad_vec(model, shared, X, create_graph):
    loss = model.loss(X)
    g = torch.autograd.grad(loss, shared, create_graph=create_graph)
    return torch.cat([t.reshape(-1) for t in g])


def invert(model, shared, target, W, N, gen):
    """Cosine gradient matching; returns the reconstructed batch (B, W+1, N) and the final cosine."""
    target = target / (target.norm() + 1e-12)
    X = torch.randn(INV_BATCH, W + 1, N, device=DEVICE, generator=gen).requires_grad_(True)
    opt = torch.optim.Adam([X], lr=INV_LR)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [INV_ITERS // 2, 3 * INV_ITERS // 4], 0.1)
    cos = torch.tensor(0.0)
    for _ in range(INV_ITERS):
        opt.zero_grad()
        g = grad_vec(model, shared, X, True)
        cos = (g @ target) / (g.norm() + 1e-12)
        tv = (X[:, 1:] - X[:, :-1]).abs().mean()
        (1 - cos + INV_TV * tv).backward()
        opt.step()
        sched.step()
    return X.detach(), float(cos)


def abs_corr(X):
    s = X.reshape(-1, X.shape[-1]).double().cpu().numpy()
    return np.nan_to_num(np.abs(np.corrcoef(s.T)))


def jacobian_sim(model, W, N, gen):
    X = torch.randn(JAC_BATCH, W, N, device=DEVICE, generator=gen).requires_grad_(True)
    y = model(X).float()                              # (B, N)
    S = np.zeros((N, N))
    for i in range(N):
        g, = torch.autograd.grad(y[:, i].sum(), X, retain_graph=i < N - 1)
        S[i] = g.abs().sum(1).mean(0).double().cpu().numpy()      # sum over time, mean over batch -> (N,)
    return (S + S.T) / 2


def loop_auc(sim, y, cand):
    return float(roc_auc_score(y, [sim[a, b] for a, b in cand]))


def sanity(version, data, method, slices, g_prev, priv_init, y, cand, gen):
    """Invert the exact gradient of a known batch of real windows (client 0) at the broadcast model."""
    W, N = method.get("window", 60), data.n_sensors
    model, shared = make_model(method, N, g_prev, slices, priv_init)
    series = torch.as_tensor(data.scale(data.clients[0].train), device=DEVICE, dtype=torch.float32)
    rng = np.random.default_rng(SEED)
    starts = rng.choice(len(series) - W - 1, INV_BATCH, replace=False)
    Xt = torch.stack([series[s:s + W + 1] for s in starts])
    target = grad_vec(model, shared, Xt, False).detach()
    Xr, cos = invert(model, shared, target, W, N, gen)
    ct, cr = abs_corr(Xt), abs_corr(Xr)
    iu = np.triu_indices(N, 1)
    ok = np.isfinite(ct[iu]) & np.isfinite(cr[iu])
    return {"dataset": version, "config": "sanity:" + method["model"], "cos": cos,
            "corr_of_corr": float(np.corrcoef(ct[iu][ok], cr[iu][ok])[0, 1]),
            "loop_auc_true_batch": loop_auc(ct, y, cand), "loop_auc_reconstruction": loop_auc(cr, y, cand)}


def run(version, configs, seeds, do_sanity):
    ds = RL.DS[version]
    data = get_data(version=version)
    sensors, N = data.sensors, data.n_sensors
    loop_pairs, cand = RL.pair_sets(sensors, ds["loops"], ds["exclude"], ds["device"], ds.get("process", RL.hai_process))
    y = np.array([frozenset(p) in loop_pairs for p in cand])
    rows = []
    store = OUT / "inversion"
    store.mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        for seed in seeds:
            f = ds["out"] / "full" / f"{cfg}__seed{seed}.npz"
            done = store / f"{version}__{cfg}__seed{seed}.json"
            if not f.exists():
                print("[missing]", f)
                continue
            if done.exists():
                print("[skip]", done.name, flush=True)
                continue
            t0 = time.time()
            method, slices, g_prev, ups, priv_init = load_full(f)
            W = method.get("window", 60)
            gen = torch.Generator(device=DEVICE).manual_seed(SEED + seed)
            sfile = store / f"{version}__sanity_{method['model']}.json"
            if do_sanity and seed == seeds[0] and cfg == configs[0] and not sfile.exists():
                rows.append(sanity(version, data, method, slices, g_prev, priv_init, y, cand, gen))
                save_json(rows[-1], sfile)
                print(rows[-1], flush=True)
            K = ups.shape[0]
            from src.data.windows import WindowSet
            n_k = np.array([len(WindowSet(torch.zeros(len(c.train), 1), W)) for c in data.clients], float)
            inv_auc, inv_cos, jac_auc = [], [], []
            for k in range(K):
                if INV_CLIENTS == "all" or k % 2 == 0:
                    model, shared = make_model(method, N, g_prev, slices, priv_init)
                    target = -torch.as_tensor(ups[k] - g_prev, device=DEVICE, dtype=torch.float32)
                    Xr, cos = invert(model, shared, target, W, N, gen)
                    inv_auc.append(loop_auc(abs_corr(Xr), y, cand))
                    inv_cos.append(cos)
                else:
                    inv_auc.append(None)
                    inv_cos.append(None)
                model_k, _ = make_model(method, N, ups[k], slices, priv_init)
                jac_auc.append(loop_auc(jacobian_sim(model_k, W, N, gen), y, cand))
            agg = g_prev + np.tensordot(n_k / n_k.sum(), ups - g_prev, axes=1)
            model_g, _ = make_model(method, N, agg, slices, priv_init)
            rows.append({"dataset": version, "config": cfg, "seed": seed, "private": sorted(priv_init),
                         "inv_auc": float(np.mean([a for a in inv_auc if a is not None])),
                         "inv_cos": float(np.mean([c for c in inv_cos if c is not None])),
                         "inv_clients": INV_CLIENTS,
                         "jac_auc": float(np.mean(jac_auc)),
                         "jac_global_auc": loop_auc(jacobian_sim(model_g, W, N, gen), y, cand),
                         "inv_auc_clients": inv_auc, "jac_auc_clients": jac_auc})
            save_json(rows[-1], done)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()
                   if not k.endswith("clients")}, f"{time.time() - t0:.0f}s", flush=True)
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
    return rows


def run_dp(version):
    """Jacobian (model-query) attack on the DP sweep (results/dp/<ds>/full): does noise on the uploads also hide the
    topology from an attacker who queries the client model or the aggregate (global) model?"""
    ds = RL.DS[version]
    data = get_data(version=version)
    sensors, N = data.sensors, data.n_sensors
    loop_pairs, cand = RL.pair_sets(sensors, ds["loops"], ds["exclude"], ds["device"], ds.get("process", RL.hai_process))
    y = np.array([frozenset(p) in loop_pairs for p in cand])
    from src.data.windows import WindowSet
    rows = []
    for f in sorted((RESULTS_DIR / "dp" / version / "full").glob("gru_dp_z*__seed*.npz")):
        z_str, seed = f.stem[len("gru_dp_z"):].split("__seed")
        method, slices, g_prev, ups, priv_init = load_full(f)
        W = method.get("window", 60)
        gen = torch.Generator(device=DEVICE).manual_seed(SEED + int(seed))
        n_k = np.array([len(WindowSet(torch.zeros(len(c.train), 1), W)) for c in data.clients], float)
        jac = []
        for k in range(ups.shape[0]):
            m_k, _ = make_model(method, N, ups[k], slices, priv_init)
            jac.append(loop_auc(jacobian_sim(m_k, W, N, gen), y, cand))
        agg = g_prev + np.tensordot(n_k / n_k.sum(), ups - g_prev, axes=1)
        m_g, _ = make_model(method, N, agg, slices, priv_init)
        rows.append({"dataset": version, "z": float(z_str), "seed": int(seed), "jac_auc": float(np.mean(jac)),
                     "jac_global_auc": loop_auc(jacobian_sim(m_g, W, N, gen), y, cand)})
        print(rows[-1], flush=True)
    save_json(rows, OUT / f"dp_jacobian_{version}.json")
    return rows


LABEL = {"gru_fedavg": "GRU + FedAvg", "mlp_fedavg": "MLP + FedAvg", "stgnn_fedavg": "ST-GNN + FedAvg",
         "gdn_fedavg": "GDN + FedAvg", "hybrid_fedavg": "Hybrid + FedAvg",
         "gru_fedpg_full": "GRU + FedPG (input and output weights private)",
         "stgnn_fedpg": "ST-GNN + FedPG (graph private)"}


def table():
    rows = [json.loads(f.read_text()) for f in sorted((OUT / "inversion").glob("*.json"))]
    save_json(rows, OUT / "inversion.json")
    out = []
    for r in [r for r in rows if str(r["config"]).startswith("sanity")]:
        out.append({"Dataset": DS_NAME[r["dataset"]], "Uploads attacked": f"Sanity check ({r['config'][7:]}, exact gradient of a known real batch)",
                    "seeds": 1, "gradient inversion": f"{r['loop_auc_reconstruction']:.3f} (true batch {r['loop_auc_true_batch']:.3f})",
                    "inversion cosine": f"{r['cos']:.3f}", "Jacobian, client model": "–", "Jacobian, aggregate model": "–",
                    "note": f"corr(|corr| reconstruction, |corr| true) = {r['corr_of_corr']:.3f}"})
    df = pd.DataFrame([r for r in rows if not str(r["config"]).startswith("sanity")])
    if len(df):
        for (v, cfg), g in df.groupby(["dataset", "config"], sort=False):
            ms = lambda k: f"{g[k].mean():.3f} ± {g[k].std(ddof=0):.3f}"
            out.append({"Dataset": DS_NAME[v], "Uploads attacked": LABEL.get(cfg, cfg), "seeds": len(g),
                        "gradient inversion": ms("inv_auc"), "inversion cosine": ms("inv_cos"),
                        "Jacobian, client model": ms("jac_auc"), "Jacobian, aggregate model": ms("jac_global_auc"),
                        "note": "private parameters replaced by their initial values" if g["private"].iloc[0] else ""})
    t = pd.DataFrame(out)
    t.to_csv(TAB / "inversion_attacks.csv", index=False)
    note = ("Optimisation-based (gradient inversion, cosine matching) and model-query (Jacobian) topology attacks on "
            "the last-round server view (loop-AUC, mean ± std over seeds of the client mean; 0.5 = chance). "
            f"Inversion: {INV_BATCH} dummy windows, {INV_ITERS} Adam steps (lr {INV_LR}), TV prior {INV_TV}; Jacobian: "
            f"{JAC_BATCH} N(0,1) query windows. Under FedPG the attacker uses the common initial values of the private "
            "parameters. Fixed before any result was inspected.\n\n")
    (TAB / "inversion_attacks.md").write_text(note + t.to_markdown(index=False), encoding="utf-8")
    print(t.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(RL.DS))
    ap.add_argument("--configs", nargs="+", default=list(LABEL))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--dp", action="store_true", help="Jacobian attack on the DP sweep of --dataset")
    ap.add_argument("--no-sanity", action="store_true")
    a = ap.parse_args()
    if a.table:
        return table()
    if a.dp:
        return run_dp(a.dataset)
    rows = run(a.dataset, a.configs, a.seeds, not a.no_sanity)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{a.dataset}_{'_'.join(a.configs) if len(a.configs) < len(LABEL) else 'all'}_s{''.join(map(str, a.seeds))}"
    save_json(rows, OUT / f"inversion_{tag}.json")


if __name__ == "__main__":
    main()
