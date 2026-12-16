"""Multi-round joint attacker against GRU + FedPG (revision; extends attack_fedpg_joint.py).

The single-round joint attacker (attack_fedpg_joint.py) estimates the private parameters from the last-round update
only. The server, however, sees every round. This script

1. --train: re-runs the GRU + FedPG (input and output weights private) leakage runs with exactly the method dict and
   seed of run_leakage.py, additionally recording the last RECORD rounds (FLConfig.record_rounds; recording does not
   change training). The re-run is checked against the stored run: last-round uploads and detection AUC-PR must
   match results/<leakage dir>/full/gru_fedpg_full__seed<s>.npz (the script stops otherwise). The true start-of-round
   and end-of-round private values are recorded for evaluation only (the attacker never uses them).

2. --attack: for every client, a joint inversion over the last M rounds (M in M_LIST): one set of private parameters
   theta (initialised at the common initial values) shared across the M rounds and one dummy batch per round; the
   objective is the mean over rounds of 1 - cos(grad_shared(X_r, theta; w_r), -u_{k,r}) plus the TV prior. Same
   batch size, steps, learning rates and schedule as attack_fedpg_joint.py. Read-outs as there (reconstructed data
   [all rounds' batches pooled], cosine attacker on theta, Jacobian attack on the last-round client model and on the
   aggregate with the mean estimate), plus the same-run initial-value Jacobian reference and the ORACLE with the
   client's TRUE private values of the last round (end of local training, i.e. the client model of round 20).
   Recovery = cos(theta_hat - theta_0, theta_true - theta_0) with theta_true = start-of-round private values of the
   last round (the point at which the last gradient is taken).
   Sanity check (client 0): exact gradients of known real batches (one per round) at (w_r, true start-of-round
   private values); the attacker starts from theta_0.

Fixed a priori (26 Nov 2026, before any multi-round result): RECORD = 10, M_LIST = (1, 5), all clients, seeds 0-2,
all other settings of attack_fedpg_joint.py. M = 1 repeats the single-round attacker with the correct last-round
truth (the earlier oracle used the validation-selected round's private values, see the audit).

Usage: python experiments/attack_fedpg_multiround.py --train --dataset 21.03   (BATADAL: FEDAD_FORCE_CPU=1)
       python experiments/attack_fedpg_multiround.py --attack --dataset 21.03
       python experiments/attack_fedpg_multiround.py --table
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.func import functional_call

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import attack_inversion as AI  # noqa: E402
import run_leakage as RL  # noqa: E402
from attack_fedpg_joint import PRIV_LR, recovery  # noqa: E402
from src.config import DEVICE, RESULTS_DIR, adapt_gpu_memory_cap  # noqa: E402
from src.hai_pipeline import get_data, run  # noqa: E402
from src.utils import save_json  # noqa: E402

CFG = "gru_fedpg_full"
RECORD = 10
M_LIST = (1, 5)
OUT = RESULTS_DIR / "leakage_attacks" / "fedpg_multiround"
TAB = RESULTS_DIR / "tables"


# ------------------------------------------------------------------------------------------------- 1. re-run + record
def train(version, seeds, allow_mismatch=False):
    # attack_inversion disables cuDNN on import (double backward of the RNN); the stored runs were trained WITH cuDNN,
    # so it must be re-enabled for an exact re-run (use separate --train and --attack invocations)
    torch.backends.cudnn.enabled = True
    ds = RL.DS[version]
    (OUT / "rounds").mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        f = OUT / "rounds" / f"{version}__seed{seed}.npz"
        if f.exists():
            print("[skip]", f.name)
            continue
        adapt_gpu_memory_cap(verbose=True)
        method = copy.deepcopy(RL.CONFIGS[CFG])
        method["record_full"] = True
        if version != "21.03":
            method["dataset"] = version
        if version == "batadal":
            from run_hai import adapt_batadal
            method = adapt_batadal(method)
        method["fl"]["record_rounds"] = RECORD
        t0 = time.time()
        res = run(method, seed, verbose=False)
        log = res["_round_log"]
        full = res["_server_view"]["full"]
        ref = np.load(ds["out"] / "full" / f"{CFG}__seed{seed}.npz")
        d_up = float(np.max(np.abs(np.stack(full["uploads"]) - ref["uploads"])))
        d_auc = abs(res["eval"]["summary"]["main.auc_pr"]["mean"] - float(ref["auc_pr"]))
        print(f"[check] {version} seed {seed}: max |upload - stored| = {d_up:.3g}, |AUC-PR - stored| = {d_auc:.3g}",
              flush=True)
        reproduced = d_up <= 1e-6 and d_auc <= 1e-9
        if not reproduced and not allow_mismatch:
            raise SystemExit("re-run does not reproduce the stored run; stopping")
        names = list(full["private_names"])
        np.savez_compressed(
            f, rounds=np.array([r["round"] for r in log]),
            glob=np.stack([r["global"].numpy() for r in log]),
            updates=np.stack([r["updates"].numpy() for r in log]),
            **{f"priv_start__{n}": np.stack([np.stack([s[i].numpy() for s in r["priv_start"]]) for r in log])
               for i, n in enumerate(names)},
            **{f"priv_end__{n}": np.stack([np.stack([s[i].numpy() for s in r["priv_end"]]) for r in log])
               for i, n in enumerate(names)},
            private_names=np.array(names), reproduced=np.array(reproduced),
            max_upload_diff=np.array(d_up), auc_pr_diff=np.array(d_auc),
            auc_pr=np.array(res["eval"]["summary"]["main.auc_pr"]["mean"]))
        print(f"[saved] {f.name} ({time.time() - t0:.0f}s)", flush=True)
        del res, log, full
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------- 2. attack
def loss_fn(model, params, X):
    pred = functional_call(model, params, (X[:, :-1],)).float()
    return F.mse_loss(pred, X[:, -1].float())


def shared_grad(model, shared_t, theta, X, create_graph):
    params = {**shared_t, **theta}
    g = torch.autograd.grad(loss_fn(model, params, X), list(shared_t.values()), create_graph=create_graph)
    return torch.cat([t.reshape(-1) for t in g])


def unflat(vec, slices):
    return {n: torch.as_tensor(vec[o:o + L], device=DEVICE, dtype=torch.float32).view(sh).requires_grad_(True)
            for n, (o, L, sh) in slices.items()}


def invert_multi(model, slices, ws, targets, priv_init, W, N, gen):
    """Joint inversion over len(ws) rounds; one theta, one dummy batch per round."""
    sh = [unflat(w, slices) for w in ws]
    tg = [t / (t.norm() + 1e-12) for t in targets]
    theta = {n: torch.as_tensor(v, device=DEVICE, dtype=torch.float32).clone().requires_grad_(True)
             for n, v in priv_init.items()}
    Xs = [torch.randn(AI.INV_BATCH, W + 1, N, device=DEVICE, generator=gen).requires_grad_(True) for _ in ws]
    opt = torch.optim.Adam([{"params": Xs, "lr": AI.INV_LR}, {"params": list(theta.values()), "lr": PRIV_LR}])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [AI.INV_ITERS // 2, 3 * AI.INV_ITERS // 4], 0.1)
    cos = 0.0
    for _ in range(AI.INV_ITERS):
        opt.zero_grad()
        total, cs = 0.0, []
        for s_t, X, t in zip(sh, Xs, tg):
            g = shared_grad(model, s_t, theta, X, True)
            c = (g @ t) / (g.norm() + 1e-12)
            cs.append(c)
            total = total + (1 - c) + AI.INV_TV * (X[:, 1:] - X[:, :-1]).abs().mean()
        (total / len(ws)).backward(inputs=[*Xs, *theta.values()])
        opt.step()
        sched.step()
        cos = float(torch.stack(cs).mean().detach())
    est = {n: v.detach().cpu().double().numpy() for n, v in theta.items()}
    if not (np.isfinite(cos) and all(np.isfinite(v).all() for v in est.values())):
        raise FloatingPointError("multi-round inversion diverged")
    return [X.detach() for X in Xs], est, cos


def run_attack(version, seeds):
    ds = RL.DS[version]
    data = get_data(version=version)
    N = data.n_sensors
    loop_pairs, cand = RL.pair_sets(data.sensors, ds["loops"], ds["exclude"], ds["device"],
                                    ds.get("process", RL.hai_process))
    y = np.array([frozenset(p) in loop_pairs for p in cand])
    from src.data.windows import WindowSet
    for seed in seeds:
        done = OUT / f"{version}__seed{seed}.json"
        if done.exists():
            print("[skip]", done.name)
            continue
        t0 = time.time()
        method, slices, g_prev, ups, priv_init = AI.load_full(ds["out"] / "full" / f"{CFG}__seed{seed}.npz")
        z = np.load(OUT / "rounds" / f"{version}__seed{seed}.npz")
        names = [str(n) for n in z["private_names"]]
        assert names == list(priv_init), (names, list(priv_init))
        G, U = z["glob"].astype(np.float64), z["updates"].astype(np.float64)        # (R, P), (R, K, P)
        reproduced = bool(z["reproduced"]) if "reproduced" in z.files else True
        if reproduced:
            assert np.allclose(G[-1], g_prev) and np.allclose(G[-1] + U[-1], ups, atol=1e-6)
        else:
            # the re-run did not reproduce the stored run bit-exactly (documented); attack the re-run itself
            g_prev, ups = G[-1], G[-1] + U[-1]
        W, K, R = method.get("window", 60), ups.shape[0], G.shape[0]
        p_start = {n: z[f"priv_start__{n}"].astype(np.float64) for n in names}       # (R, K, ...)
        p_end = {n: z[f"priv_end__{n}"].astype(np.float64) for n in names}
        init64 = {n: v.astype(np.float64) for n, v in priv_init.items()}
        f32 = lambda d: {n: np.asarray(v, np.float32) for n, v in d.items()}
        model, _ = AI.make_model(method, N, g_prev, slices, priv_init)
        for p in model.parameters():
            p.requires_grad_(False)
        n_k = np.array([len(WindowSet(torch.zeros(len(c.train), 1), W)) for c in data.clients], float)
        agg = g_prev + np.tensordot(n_k / n_k.sum(), ups - g_prev, axes=1)
        rec = {"dataset": version, "config": CFG, "seed": seed, "device": DEVICE.type, "rounds_recorded": z["rounds"].tolist(),
               "reproduced_stored_run": reproduced,
               **({} if reproduced else {"rerun_auc_pr": float(z["auc_pr"]), "auc_pr_diff_vs_stored": float(z["auc_pr_diff"])})}
        # true private drift over the last 5 rounds (justifies one theta across rounds; reported)
        drift = {n: float(np.mean([np.dot((p_start[n][-1, k] - init64[n]).ravel(), (p_start[n][-5, k] - init64[n]).ravel())
                                   / (np.linalg.norm(p_start[n][-1, k] - init64[n]) * np.linalg.norm(p_start[n][-5, k] - init64[n]) + 1e-12)
                                   for k in range(K)])) for n in names}
        rec["true_private_cos_round16_vs_20"] = drift
        # sanity (client 0, first seed only): exact gradients of known real batches at the true private values
        series = torch.as_tensor(data.scale(data.clients[0].train), device=DEVICE, dtype=torch.float32)
        for M in M_LIST:
            gen = torch.Generator(device=DEVICE).manual_seed(AI.SEED + seed + 100 * M)
            if seed == seeds[0]:
                rng = np.random.default_rng(AI.SEED)
                Xt, tgt = [], []
                for r in range(R - M, R):
                    starts = rng.choice(len(series) - W - 1, AI.INV_BATCH, replace=False)
                    Xb = torch.stack([series[s:s + W + 1] for s in starts])
                    th_true = {n: torch.as_tensor(p_start[n][r, 0], device=DEVICE, dtype=torch.float32) for n in names}
                    sh = unflat(G[r], slices)
                    tgt.append(shared_grad(model, sh, th_true, Xb, False).detach())
                    Xt.append(Xb)
                Xr, est, cos = invert_multi(model, slices, [G[r] for r in range(R - M, R)], tgt, priv_init, W, N, gen)
                ct, cr = AI.abs_corr(torch.cat(Xt)), AI.abs_corr(torch.cat(Xr))
                iu = np.triu_indices(N, 1)
                ok = np.isfinite(ct[iu]) & np.isfinite(cr[iu])
                true0 = {n: p_start[n][-1, 0] for n in names}
                rec[f"sanity_M{M}"] = {"cos": cos, "corr_of_corr": float(np.corrcoef(ct[iu][ok], cr[iu][ok])[0, 1]),
                                       "loop_auc_true_batch": AI.loop_auc(ct, y, cand),
                                       "loop_auc_reconstruction": AI.loop_auc(cr, y, cand),
                                       "recovery": recovery(est, true0, init64)}
                print(f"[sanity M={M}]", {k: (round(v, 3) if isinstance(v, float) else v)
                                          for k, v in rec[f"sanity_M{M}"].items() if k != "recovery"},
                      {n: round(v["cos_update"], 3) for n, v in rec[f"sanity_M{M}"]["recovery"].items()}, flush=True)
            per, ests = [], []
            for k in range(K):
                targets = [-torch.as_tensor(U[r, k], device=DEVICE, dtype=torch.float32) for r in range(R - M, R)]
                Xr, est, cos = invert_multi(model, slices, [G[r] for r in range(R - M, R)], targets, priv_init, W, N, gen)
                ests.append(est)
                true_end = {n: p_end[n][-1, k] for n in names}
                true_start = {n: p_start[n][-1, k] for n in names}
                m_est, _ = AI.make_model(method, N, ups[k], slices, f32(est))
                m_init, _ = AI.make_model(method, N, ups[k], slices, priv_init)
                m_true, _ = AI.make_model(method, N, ups[k], slices, f32(true_end))
                per.append({"inv_cos": cos,
                            "jinv_auc": AI.loop_auc(AI.abs_corr(torch.cat(Xr)), y, cand),
                            "priv_est_auc": RL.pair_auc(RL.sensor_vectors(est, "gru"), loop_pairs, cand),
                            "jac_est_auc": AI.loop_auc(AI.jacobian_sim(m_est, W, N, gen), y, cand),
                            "jac_init_auc": AI.loop_auc(AI.jacobian_sim(m_init, W, N, gen), y, cand),
                            "oracle_jac_auc": AI.loop_auc(AI.jacobian_sim(m_true, W, N, gen), y, cand),
                            "oracle_priv_auc": RL.pair_auc(RL.sensor_vectors(true_end, "gru"), loop_pairs, cand),
                            "recovery": recovery(est, true_start, init64)})
                print(f"  M={M} client {k}: " + ", ".join(f"{a}={b:.3f}" for a, b in per[-1].items() if a != "recovery"),
                      f"| rec {[round(r['cos_update'], 3) for r in per[-1]['recovery'].values()]} {time.time() - t0:.0f}s",
                      flush=True)
            mean_est = {n: np.mean([e[n] for e in ests], 0) for n in names}
            m_g, _ = AI.make_model(method, N, agg, slices, f32(mean_est))
            m_g0, _ = AI.make_model(method, N, agg, slices, priv_init)
            mean = lambda key: float(np.mean([p[key] for p in per]))
            rec[f"M{M}"] = {**{key: mean(key) for key in per[0] if key != "recovery"},
                            "jac_est_global_auc": AI.loop_auc(AI.jacobian_sim(m_g, W, N, gen), y, cand),
                            "jac_init_global_auc": AI.loop_auc(AI.jacobian_sim(m_g0, W, N, gen), y, cand),
                            "recovery_cos_update": {n: float(np.mean([p["recovery"][n]["cos_update"] for p in per])) for n in names},
                            "per_client": per}
            print(f"[M={M}] {version} seed {seed}:", {k: round(v, 3) for k, v in rec[f'M{M}'].items() if isinstance(v, float)}, flush=True)
        rec["seconds"] = time.time() - t0
        save_json(rec, done)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------- 3. table
def table():
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("*__seed*.json"))]
    out = []
    for v in ("21.03", "23.05", "batadal"):
        g = [r for r in rows if r["dataset"] == v]
        if not g:
            continue
        for M in M_LIST:
            col = lambda k: np.array([r[f"M{M}"][k] for r in g])
            ms = lambda k: f"{col(k).mean():.3f} ± {col(k).std():.3f}"
            rc = {n: np.mean([r[f"M{M}"]["recovery_cos_update"][n] for r in g]) for n in g[0][f"M{M}"]["recovery_cos_update"]}
            out.append({"Dataset": AI.DS_NAME[v], "rounds used": M, "seeds": len(g),
                        "Jacobian, initial private values": ms("jac_init_auc"),
                        "joint inversion, data": ms("jinv_auc"),
                        "joint inversion, est. private params": ms("priv_est_auc"),
                        "Jacobian aggregate, initial private values": ms("jac_init_global_auc"),
                        "Jacobian, est. private params": ms("jac_est_auc"),
                        "Jacobian aggregate, est. private params": ms("jac_est_global_auc"),
                        "ORACLE Jacobian, true private params": ms("oracle_jac_auc"),
                        "ORACLE cosine, true private params": ms("oracle_priv_auc"),
                        "recovery cos (input w. / head w. / head b.)": " / ".join(
                            f"{rc[n]:.2f}" for n in ("gru.weight_ih_l0", "head.weight", "head.bias")),
                        "device (per seed)": "/".join(r["device"] for r in sorted(g, key=lambda r: r["seed"]))})
    t = pd.DataFrame(out)
    t.to_csv(TAB / "fedpg_multiround_attack.csv", index=False)
    san = []
    for r in rows:
        if r["seed"] != 0:            # the sanity check is reported once per dataset (seed 0); later invocations repeat it
            continue
        for M in M_LIST:
            s = r.get(f"sanity_M{M}")
            if s:
                san.append({"Dataset": AI.DS_NAME[r["dataset"]], "rounds used": M, "cosine": s["cos"],
                            "loop-AUC reconstruction": s["loop_auc_reconstruction"], "loop-AUC true batches": s["loop_auc_true_batch"],
                            "corr of |corr|": s["corr_of_corr"],
                            "recovery cos (input w. / head w. / head b.)": " / ".join(
                                f"{s['recovery'][n]['cos_update']:.2f}" for n in ("gru.weight_ih_l0", "head.weight", "head.bias"))})
    drift = pd.DataFrame([{"Dataset": AI.DS_NAME[r["dataset"]], "seed": r["seed"],
                           **{f"cos true change r16 vs r20, {n}": v for n, v in r["true_private_cos_round16_vs_20"].items()}} for r in rows])
    note = ("Multi-round joint attacker against GRU + FedPG (input and output weights private): one set of private "
            "parameters shared across the last M rounds, one dummy batch per round; settings as fedpg_joint_attack.md; "
            "all clients; device per seed as listed (reference and attack always on the same device). ORACLE = the client's true private values of the last round (outside the threat model). "
            "Recovery cos vs. the true start-of-round private values of the last round. Loop-AUC mean ± std over seeds "
            "of the client mean; 0.5 = chance. Settings fixed before any result.\n\n")
    (TAB / "fedpg_multiround_attack.md").write_text(
        note + t.to_markdown(index=False) + "\n\nSanity check (client 0, exact gradients of known real batches at the "
        "true private values):\n\n" + pd.DataFrame(san).to_markdown(index=False, floatfmt=".3f")
        + "\n\nDrift of the true private parameters between rounds 16 and 20 (cosine of their changes from the initial "
        "values):\n\n" + drift.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
    print(t.to_string())
    print(pd.DataFrame(san).to_string())
    print(drift.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(AI.DS_NAME))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--attack", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--allow-mismatch", action="store_true", help="keep a re-run that does not reproduce the stored run")
    a = ap.parse_args()
    if a.table:
        table()
    else:
        if a.train:
            train(a.dataset, a.seeds, a.allow_mismatch)
        if a.attack:
            run_attack(a.dataset, a.seeds)
