"""A stronger attacker for FedPG that models the private parameters (revision; GRU + FedPG only).

attack_inversion.py attacks a FedPG upload with the private (sensor-indexed) parameters replaced by their common
initial values. That attacker cannot represent the client's trained private parameters, so a low loop-AUC may only
mean the attacker is weak. This script gives the server a strictly stronger attacker that treats the unknown private
parameters as additional unknowns:

Joint inversion. The server knows the broadcast shared parameters w and client k's upload w_k = w + u_k. It optimises
a dummy batch X (B windows of W+1 steps) AND the private parameters theta (initialised at their common initial
values) such that the gradient of the training loss at (w, theta), restricted to the shared parameters, has maximal
cosine similarity with -u_k (same objective, TV prior, batch size, steps and schedule as attack_inversion.py). The
estimate theta_k is then used in three read-outs:
  (a) |corr| of the reconstructed batch X                       ("joint inversion, reconstructed data")
  (b) the cosine attacker on the sensor-indexed rows of theta_k ("joint inversion, estimated private parameters")
  (c) the Jacobian (model-query) attack on the client model (w_k, theta_k), and on the aggregate shared model with
      the mean of the estimates, mean_k theta_k (the secure-aggregation view).
Reference points computed in the same run and on the same device:
  - Jacobian attack with the initial private values (the attacker of attack_inversion.py);
  - ORACLE (outside the threat model, an upper bound): Jacobian attack and cosine attacker with the client's TRUE
    trained private parameters (saved by run_leakage.py in <out>/gru_fedpg_full__seed<s>_views.npz). This bounds
    what any attacker that recovers the private parameters could reach.
Recovery of the private parameters is measured as cos(theta_k - theta_0, theta_true - theta_0) per parameter
(theta_0 = initial values; theta_true = the client's values at the end of the last round, so the target moves
slightly during the last local training).

Sanity check: client 0, exact gradient of a known batch of real windows at (w, theta_true of client 0); the attacker
starts from theta_0 and must recover both X and theta.

Fixed a priori (25 Nov 2026, before any joint-inversion result existed): all hyper-parameters of attack_inversion.py,
PRIV_LR below, every client inverted, 3 seeds, GRU + FedPG (input and output weights private) on the three datasets.

Usage: python experiments/attack_fedpg_joint.py --dataset 21.03 [--seeds 0 1 2]
       python experiments/attack_fedpg_joint.py --table
Device: FEDAD_FORCE_CPU=1 runs on the CPU (FEDAD_THREADS sets the thread count; default 4).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import attack_inversion as AI  # noqa: E402
import run_leakage as RL  # noqa: E402
from src.config import DEVICE, RESULTS_DIR  # noqa: E402
from src.hai_pipeline import get_data  # noqa: E402
from src.utils import save_json  # noqa: E402

CFG = "gru_fedpg_full"
PRIV_LR = 1e-2           # Adam step size for the private parameters (initial values are U(-1/sqrt(128), 1/sqrt(128)))
OUT = RESULTS_DIR / "leakage_attacks" / "fedpg_joint"
TAB = RESULTS_DIR / "tables"
if DEVICE.type == "cpu":
    torch.set_num_threads(int(os.environ.get("FEDAD_THREADS", "4")))


def build(method, N, shared_vec, slices, priv_vals):
    """Model with the given shared vector and private values; the private parameters require grad."""
    model, shared = AI.make_model(method, N, shared_vec, slices, priv_vals)
    priv = [p for n, p in model.named_parameters() if n in priv_vals]
    for p in priv:
        p.requires_grad_(True)
    return model, shared, priv


def priv_dict(model, names):
    return {n: p.detach().cpu().double().numpy() for n, p in model.named_parameters() if n in names}


def invert_joint(model, shared, priv, target, W, N, gen):
    """Cosine gradient matching over (X, private parameters); returns X and the final cosine."""
    target = target / (target.norm() + 1e-12)
    X = torch.randn(AI.INV_BATCH, W + 1, N, device=DEVICE, generator=gen).requires_grad_(True)
    opt = torch.optim.Adam([{"params": [X], "lr": AI.INV_LR}, {"params": priv, "lr": PRIV_LR}])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [AI.INV_ITERS // 2, 3 * AI.INV_ITERS // 4], 0.1)
    cos = 0.0
    for _ in range(AI.INV_ITERS):
        opt.zero_grad()
        g = AI.grad_vec(model, shared, X, True)
        c = (g @ target) / (g.norm() + 1e-12)
        tv = (X[:, 1:] - X[:, :-1]).abs().mean()
        (1 - c + AI.INV_TV * tv).backward(inputs=[X, *priv])
        opt.step()
        sched.step()
        cos = float(c.detach())
    if not (np.isfinite(cos) and torch.isfinite(X).all() and all(torch.isfinite(p).all() for p in priv)):
        raise FloatingPointError("joint inversion diverged")
    return X.detach(), cos


def recovery(est, true, init):
    """Per private parameter: cos(est - init, true - init) and relative error before / after."""
    out = {}
    for n in true:
        d_e, d_t = (est[n] - init[n]).ravel(), (true[n] - init[n]).ravel()
        out[n] = {"cos_update": float(d_e @ d_t / (np.linalg.norm(d_e) * np.linalg.norm(d_t) + 1e-12)),
                  "rel_err_init": float(np.linalg.norm(init[n] - true[n]) / (np.linalg.norm(true[n]) + 1e-12)),
                  "rel_err_est": float(np.linalg.norm(est[n] - true[n]) / (np.linalg.norm(true[n]) + 1e-12))}
    return out


def setup(version):
    ds = RL.DS[version]
    data = get_data(version=version)
    loop_pairs, cand = RL.pair_sets(data.sensors, ds["loops"], ds["exclude"], ds["device"],
                                    ds.get("process", RL.hai_process))
    y = np.array([frozenset(p) in loop_pairs for p in cand])
    return ds, data, loop_pairs, cand, y


def load_true_private(ds, seed, K, names):
    z = np.load(ds["out"] / f"{CFG}__seed{seed}_views.npz")
    return [{n: z[f"private_c{k}_{n}"].astype(np.float64) for n in names} for k in range(K)]


def sanity(version, data, method, slices, g_prev, priv_init, priv_true0, y, cand, loop_pairs, gen):
    W, N = method.get("window", 60), data.n_sensors
    names = list(priv_init)
    m_true, shared_t, _ = build(method, N, g_prev, slices, {n: priv_true0[n].astype(np.float32) for n in names})
    series = torch.as_tensor(data.scale(data.clients[0].train), device=DEVICE, dtype=torch.float32)
    rng = np.random.default_rng(AI.SEED)
    starts = rng.choice(len(series) - W - 1, AI.INV_BATCH, replace=False)
    Xt = torch.stack([series[s:s + W + 1] for s in starts])
    target = AI.grad_vec(m_true, shared_t, Xt, False).detach()
    model, shared, priv = build(method, N, g_prev, slices, priv_init)
    Xr, cos = invert_joint(model, shared, priv, target, W, N, gen)
    est = priv_dict(model, names)
    ct, cr = AI.abs_corr(Xt), AI.abs_corr(Xr)
    iu = np.triu_indices(N, 1)
    ok = np.isfinite(ct[iu]) & np.isfinite(cr[iu])
    return {"dataset": version, "config": "sanity:joint", "cos": cos,
            "corr_of_corr": float(np.corrcoef(ct[iu][ok], cr[iu][ok])[0, 1]),
            "loop_auc_true_batch": AI.loop_auc(ct, y, cand), "loop_auc_reconstruction": AI.loop_auc(cr, y, cand),
            "priv_auc_est": RL.pair_auc(RL.sensor_vectors(est, "gru"), loop_pairs, cand),
            "priv_auc_true": RL.pair_auc(RL.sensor_vectors(priv_true0, "gru"), loop_pairs, cand),
            "recovery": recovery(est, priv_true0, {n: v.astype(np.float64) for n, v in priv_init.items()})}


def run(version, seeds, do_sanity=True):
    ds, data, loop_pairs, cand, y = setup(version)
    N = data.n_sensors
    OUT.mkdir(parents=True, exist_ok=True)
    from src.data.windows import WindowSet
    for seed in seeds:
        done = OUT / f"{version}__seed{seed}.json"
        if done.exists():
            print("[skip]", done.name, flush=True)
            continue
        t0 = time.time()
        method, slices, g_prev, ups, priv_init = AI.load_full(ds["out"] / "full" / f"{CFG}__seed{seed}.npz")
        names = list(priv_init)
        W, K = method.get("window", 60), ups.shape[0]
        init64 = {n: v.astype(np.float64) for n, v in priv_init.items()}
        true = load_true_private(ds, seed, K, names)
        gen = torch.Generator(device=DEVICE).manual_seed(AI.SEED + seed)
        sfile = OUT / f"{version}__sanity.json"
        if do_sanity and seed == seeds[0] and not sfile.exists():
            s = sanity(version, data, method, slices, g_prev, priv_init, true[0], y, cand, loop_pairs, gen)
            save_json(s, sfile)
            print({k: v for k, v in s.items() if k != "recovery"}, s["recovery"], flush=True)
        n_k = np.array([len(WindowSet(torch.zeros(len(c.train), 1), W)) for c in data.clients], float)
        per = []
        ests = []
        for k in range(K):
            model, shared, priv = build(method, N, g_prev, slices, priv_init)
            target = -torch.as_tensor(ups[k] - g_prev, device=DEVICE, dtype=torch.float32)
            Xr, cos = invert_joint(model, shared, priv, target, W, N, gen)
            est = priv_dict(model, names)
            ests.append(est)
            f32 = lambda d: {n: v.astype(np.float32) for n, v in d.items()}
            m_est, _, _ = build(method, N, ups[k], slices, f32(est))
            m_init, _, _ = build(method, N, ups[k], slices, priv_init)
            m_true, _, _ = build(method, N, ups[k], slices, f32(true[k]))
            per.append({"inv_cos": cos,
                        "jinv_auc": AI.loop_auc(AI.abs_corr(Xr), y, cand),
                        "priv_est_auc": RL.pair_auc(RL.sensor_vectors(est, "gru"), loop_pairs, cand),
                        "jac_est_auc": AI.loop_auc(AI.jacobian_sim(m_est, W, N, gen), y, cand),
                        "jac_init_auc": AI.loop_auc(AI.jacobian_sim(m_init, W, N, gen), y, cand),
                        "oracle_jac_auc": AI.loop_auc(AI.jacobian_sim(m_true, W, N, gen), y, cand),
                        "oracle_priv_auc": RL.pair_auc(RL.sensor_vectors(true[k], "gru"), loop_pairs, cand),
                        "recovery": recovery(est, true[k], init64)})
            print(f"  client {k}: " + ", ".join(f"{a}={b:.3f}" for a, b in per[-1].items() if a != "recovery"),
                  f"| rec cos {[round(r['cos_update'], 3) for r in per[-1]['recovery'].values()]}",
                  f"{time.time() - t0:.0f}s", flush=True)
        agg = g_prev + np.tensordot(n_k / n_k.sum(), ups - g_prev, axes=1)
        mean_est = {n: np.mean([e[n] for e in ests], 0).astype(np.float32) for n in names}
        m_g, _, _ = build(method, N, agg, slices, mean_est)
        m_g0, _, _ = build(method, N, agg, slices, priv_init)
        mean = lambda key: float(np.mean([p[key] for p in per]))
        rec = {"dataset": version, "config": CFG, "seed": seed, "device": DEVICE.type, "private": names,
               "priv_lr": PRIV_LR, **{key: mean(key) for key in per[0] if key != "recovery"},
               "jac_est_global_auc": AI.loop_auc(AI.jacobian_sim(m_g, W, N, gen), y, cand),
               "jac_init_global_auc": AI.loop_auc(AI.jacobian_sim(m_g0, W, N, gen), y, cand),
               "recovery_cos_update": {n: float(np.mean([p["recovery"][n]["cos_update"] for p in per])) for n in names},
               "per_client": per, "seconds": time.time() - t0}
        save_json(rec, done)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if k != "per_client"}, flush=True)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


def table():
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("*__seed*.json"))]
    sanity = [json.loads(f.read_text()) for f in sorted(OUT.glob("*__sanity.json"))]
    out = []
    df = pd.DataFrame(rows)
    for v, g in df.groupby("dataset", sort=False):
        ms = lambda k: f"{g[k].mean():.3f} ± {g[k].std(ddof=0):.3f}"
        rc = pd.DataFrame(list(g["recovery_cos_update"])).mean()
        out.append({"Dataset": AI.DS_NAME[v], "seeds": len(g),
                    "Jacobian, initial private values": ms("jac_init_auc"),
                    "joint inversion, data": ms("jinv_auc"),
                    "joint inversion, est. private params": ms("priv_est_auc"),
                    "Jacobian, est. private params": ms("jac_est_auc"),
                    "Jacobian aggregate, est. private params": ms("jac_est_global_auc"),
                    "ORACLE Jacobian, true private params": ms("oracle_jac_auc"),
                    "ORACLE cosine, true private params": ms("oracle_priv_auc"),
                    "recovery cos (input w. / head w. / head b.)": " / ".join(
                        f"{rc[n]:.2f}" for n in ("gru.weight_ih_l0", "head.weight", "head.bias")),
                    "device": ",".join(sorted(set(g["device"])))})
    t = pd.DataFrame(out)
    t.to_csv(TAB / "fedpg_joint_attack.csv", index=False)
    s = pd.DataFrame([{"Dataset": AI.DS_NAME[r["dataset"]], "cosine": r["cos"], "loop-AUC reconstruction": r["loop_auc_reconstruction"],
                       "loop-AUC true batch": r["loop_auc_true_batch"], "corr of |corr|": r["corr_of_corr"],
                       "est. private params loop-AUC": r["priv_auc_est"], "true private params loop-AUC": r["priv_auc_true"],
                       "recovery cos (input w. / head w. / head b.)": " / ".join(
                           f"{r['recovery'][n]['cos_update']:.2f}" for n in ("gru.weight_ih_l0", "head.weight", "head.bias"))}
                      for r in sanity])
    note = ("Stronger FedPG attacker (GRU, input and output weights private): joint gradient inversion over the dummy "
            "batch and the private parameters (initialised at their common initial values; Adam lr "
            f"{PRIV_LR} for the private parameters, otherwise as in inversion_attacks.md), all clients, last round. "
            "Loop-AUC, mean ± std over seeds of the client mean; 0.5 = chance. ORACLE rows use the client's true "
            "trained private parameters and are outside the threat model (upper bound). Recovery cos = cosine between "
            "the estimated and the true change of each private parameter from its initial value.\n\n")
    (TAB / "fedpg_joint_attack.md").write_text(note + t.to_markdown(index=False) + "\n\nSanity check (client 0, exact "
                                                "gradient of a known real batch at the true private values):\n\n"
                                                + (s.to_markdown(index=False, floatfmt=".3f") if len(s) else "–"),
                                                encoding="utf-8")
    print(t.to_string())
    print(s.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(AI.DS_NAME))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--no-sanity", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    table() if a.table else run(a.dataset, a.seeds, not a.no_sanity)
