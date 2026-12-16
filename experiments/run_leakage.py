"""Topology-leakage analysis: how much of a site's control topology can an
honest-but-curious server reconstruct from the site's uploads?

Threat model
  The server follows the protocol but inspects every upload. It knows
  w_global and receives u_k, so it knows client k's full shared parameter
  vector after local training (FLConfig.record_uploads). It also knows the
  public tag names (e.g. P1_PCV01D), so any structure readable from names is
  NOT counted as leaked.

Ground truth = documented feedback control loops of HAI (technical details
document, 'Boiler/Turbine/Water-treatment process control'):
  P1-PC  B2016 (SP) - PIT01 (PV) - PCV01D/PCV01Z, PCV02Z (valves)
  P1-LC  B3004 - LIT01 - LCV01D/LCV01Z (+ FCV03D feed-forward)
  P1-FC  B3005 - FT03/FT03Z - FCV03D/FCV03Z
  P1-TC  B4022 - TIT01 - FCV01D/FCV01Z, FCV02D/FCV02Z
  P2-SC  SIT01/SIT02 - CO_rpm
  P3-LC  LIT01 - LCV01D, LCP01D
Only *cross-device* loop pairs are scored (different device code, e.g.
PIT01 vs PCV01D): pairs such as PCV01D/PCV01Z are trivially guessable from
names and are excluded.

Metric: within-process pair-ranking AUC. Among all sensor pairs of the same
process (P1, P2 or P3), how well does the cosine similarity of the
reconstructed per-sensor vectors rank cross-device loop pairs above other
same-process pairs? A name-only attacker cannot separate these pairs
(AUC = 0.5 by construction, since all candidates share the process prefix
and differ in device code). We report the same AUC for the parameters each
site keeps private (what FedPG protects) and, for reference, for the raw
data correlation |rho| of the site.

Also stores the detection results of the GRU-PG runs in results/hai/main
(same protocol as run_hai.py) so those runs are not repeated.

HAI 23.05 (--dataset 23.05): ground truth from the same technical-details
document (pp. 7-10), restricted to tags that exist in 23.05:
  P1-PC  x1001_15_ASSIGN_OUT (= B2016, the only setpoint whose identity is
         documented: HAIEnd table, '1001.15-OUT (P1_B2016)') - PIT01 -
         PCV01D/PCV01Z, PCV02D/PCV02Z
  P1-LC  LIT01 - LCV01D/LCV01Z (+ FCV03D feed-forward)
  P1-FC  FT03/FT03Z - FCV03D/FCV03Z
  P1-TC  TIT01 - FCV01D/FCV01Z, FCV02D/FCV02Z
  P1-CC  TIT03 - PP04, PP04SP           (cooling loop, new in 23.05)
  P2-SC  SIT01 - SCO, AutoSD            (23.05 description of the speed loop)
  P3-LC  LIT01 - LCV01D, LCP01D
The other six x100x DCS points are almost certainly the remaining setpoints
(B2004, B3004, B3005, B400B, B4002, B4022), but their mapping is not
documented, so they are removed from the candidate pairs altogether (neither
positive nor negative). Results go to results/leakage2305/ and the detection
results of every config to results/hai2305/main/.

BATADAL (--dataset batadal, C-Town water network): ground truth = the control rules of the published network
file CTOWN.INP ([CONTROLS]: tank level -> pumps/valve) and the pump/valve end nodes ([PUMPS]/[VALVES]) that
tie each junction-pressure sensor to its link (tests/test_batadal.py re-derives both from the file):
  T1 -> PU1, PU2 (P_J280/P_J269 at PU2);  T2 -> V2 (P_J14/P_J422);  T3 -> PU4, PU5 (P_J300/P_J256 at PU5);
  T4 -> PU6 (P_J289/P_J415), PU7;  T5 -> PU8;  T7 -> PU10 (P_J307/P_J317), PU11.
Sensors of one tank/pump/valve form one device (F_PU1/S_PU1 are not scored). There are no process prefixes,
so the candidates are all cross-device pairs. Tank and pump numbers in C-Town happen to run in parallel
(T1-PU1/2, ..., T7-PU10/11), so a name-only attacker is NOT at 0.5 here; a name-number attacker
(score = -|number_a - number_b|) is reported as the baseline to beat.

Usage: python experiments/run_leakage.py --seeds 0 1 2
       python experiments/run_leakage.py --dataset 23.05 --seeds 0 1 2
       python experiments/run_leakage.py --dataset batadal --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import copy
import json
import gc
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import RESULTS_DIR  # noqa: E402
from src.hai_pipeline import get_data, run  # noqa: E402
from src.utils import load_json, save_json  # noqa: E402
from run_hai import EXTRA_2305, M, PG, PG_GRU  # noqa: E402

OUT = RESULTS_DIR / "leakage"
CONFIGS = {
    "stgnn_fedavg": M("stgnn", {"record_uploads": True}),
    "stgnn_fedpg": M("stgnn", {**PG, "record_uploads": True}),
    "grufact_fedavg": M("grufact", {"record_uploads": True}),
    "grufact_fedpg": M("grufact", {**PG_GRU, "record_uploads": True}),
    # plain GRU forecaster (best detector): its sensor-indexed parameters are the columns of the first-layer
    # input weights (3H x N) and the rows of the output head (N x H, bias N); all are uploaded under FedAvg.
    # Same configuration and seeds as results/hai/main/gru_fedavg, so detection must reproduce those runs.
    "gru_fedavg": M("gru", {"record_uploads": True}, sensor_indexed=["gru.weight_ih_l0", "head."]),
    # FedPG for the plain GRU: (a) only the output layer stays private (input weights still uploaded),
    # (b) all sensor-indexed parameters stay private (nothing sensor-indexed is uploaded)
    "gru_fedpg_head": M("gru", {"personalized": True, "private_prefixes": ["head."], "record_uploads": True},
                        sensor_indexed=["gru.weight_ih_l0", "head."]),
    "gru_fedpg_full": M("gru", {"personalized": True, "private_prefixes": ["gru.weight_ih_l0", "head."],
                                "record_uploads": True}, sensor_indexed=["gru.weight_ih_l0", "head."]),
    # MLP forecaster (added after it was the best detector on HAI 23.05): the first layer acts on the flattened
    # (window x sensor) history, so sensor j owns the columns t*N + j of net.1.weight; the output layer net.6 has one
    # row per sensor. Same configuration as results/hai*/main/mlp_fedavg.
    "mlp_fedavg": M("mlp", {"record_uploads": True}, sensor_indexed=["net.1.weight", "net.6."]),
    # added in the revision (reviewer request: the canonical learned-graph detector and the hybrid were never
    # attacked). GDN: sensor-indexed = node embeddings. Hybrid: node embeddings and the N -> H input map node_in
    # (same configuration as results/hai*/main|tuned/hybrid_fedavg: lr 3e-3, window 30 on HAI).
    "gdn_fedavg": M("gdn", {"record_uploads": True}, sensor_indexed=["node_emb"]),
    "hybrid_fedavg": {**EXTRA_2305["hybrid_fedavg"],
                      "fl": {**EXTRA_2305["hybrid_fedavg"]["fl"], "record_uploads": True},
                      "sensor_indexed": ["node_emb", "node_in.weight"]},
}
# configs whose detection results are also stored in results/hai/main (not run by run_hai.py)
STORE_IN_MAIN = {"grufact_fedavg", "grufact_fedpg", "gru_fedpg_head", "gru_fedpg_full"}
LOOPS_2103 = {
    "P1-PC": ["P1_B2016", "P1_PIT01", "P1_PCV01D", "P1_PCV01Z", "P1_PCV02Z"],
    "P1-LC": ["P1_B3004", "P1_LIT01", "P1_LCV01D", "P1_LCV01Z", "P1_FCV03D"],
    "P1-FC": ["P1_B3005", "P1_FT03", "P1_FT03Z", "P1_FCV03D", "P1_FCV03Z"],
    "P1-TC": ["P1_B4022", "P1_TIT01", "P1_FCV01D", "P1_FCV01Z", "P1_FCV02D", "P1_FCV02Z"],
    "P2-SC": ["P2_SIT01", "P2_SIT02", "P2_CO_rpm"],
    "P3-LC": ["P3_LIT01", "P3_LCV01D", "P3_LCP01D"],
}
LOOPS_2305 = {
    "P1-PC": ["P1_x1001_15_ASSIGN_OUT", "P1_PIT01", "P1_PCV01D", "P1_PCV01Z", "P1_PCV02D", "P1_PCV02Z"],
    "P1-LC": ["P1_LIT01", "P1_LCV01D", "P1_LCV01Z", "P1_FCV03D"],
    "P1-FC": ["P1_FT03", "P1_FT03Z", "P1_FCV03D", "P1_FCV03Z"],
    "P1-TC": ["P1_TIT01", "P1_FCV01D", "P1_FCV01Z", "P1_FCV02D", "P1_FCV02Z"],
    "P1-CC": ["P1_TIT03", "P1_PP04", "P1_PP04SP"],
    "P2-SC": ["P2_SIT01", "P2_SCO", "P2_AutoSD"],
    "P3-LC": ["P3_LIT01", "P3_LCV01D", "P3_LCP01D"],
}
# undocumented DCS setpoints: excluded from all candidate pairs (HAI 23.05)
EXCLUDE_2305 = {"P1_x1001_05_SETPOINT_OUT", "P1_x1002_07_SETPOINT_OUT", "P1_x1002_08_SETPOINT_OUT",
                "P1_x1003_10_SETPOINT_OUT", "P1_x1003_18_SETPOINT_OUT", "P1_x1003_24_SUM_OUT"}


def device(tag: str) -> str:
    """'P1_PCV01D' -> 'PCV01', 'P1_FT03Z' -> 'FT03', 'P2_CO_rpm' -> 'CO_rpm'."""
    body = tag.split("_", 1)[1]
    return re.sub(r"(?<=\d)[DZ]$", "", body)


def device_2305(tag: str) -> str:
    """HAI 23.05 adds tags whose relation is readable from the name alone (PP04/PP04SP, PIT01/PIT01_HH,
    PP01AD/PP01AR, PP02D/PP02R); they are mapped to one device so such pairs are not scored.
    'P1_PP04SP' -> 'PP04', 'P1_PIT01_HH' -> 'PIT01', 'P1_PP01AR' -> 'PP01'."""
    body = re.sub(r"_HH$", "", tag.split("_", 1)[1])
    return re.sub(r"(?<=\d)[A-Z]?(SP|D|Z|R)$", "", body)


def hai_process(tag: str):
    return tag[:2] if tag[:2] in ("P1", "P2", "P3") else None


# ---------------------------------------------------------------- BATADAL (C-Town)
BATADAL_LINK_OF_JUNCTION = {"P_J280": "PU2", "P_J269": "PU2", "P_J300": "PU5", "P_J256": "PU5",
                            "P_J289": "PU6", "P_J415": "PU6", "P_J302": "PU9", "P_J306": "PU9",
                            "P_J307": "PU10", "P_J317": "PU10", "P_J14": "V2", "P_J422": "V2"}
BATADAL_CONTROL = {"T1": ["PU1", "PU2"], "T2": ["V2"], "T3": ["PU4", "PU5"], "T4": ["PU6", "PU7"],
                   "T5": ["PU8"], "T7": ["PU10", "PU11"]}


def device_batadal(tag: str) -> str:
    """'L_T1' -> 'T1', 'F_PU2'/'S_PU2' -> 'PU2', 'P_J280' -> 'PU2' (pump end node), 'F_V2' -> 'V2'."""
    if tag in BATADAL_LINK_OF_JUNCTION:
        return BATADAL_LINK_OF_JUNCTION[tag]
    return tag.split("_", 1)[1]


def _batadal_loops() -> dict:
    sensors_of: dict = {}
    for s in ([f"L_T{i}" for i in range(1, 8)] + [f"{k}_PU{i}" for i in range(1, 12) for k in "FS"]
              + ["F_V2", "S_V2"] + list(BATADAL_LINK_OF_JUNCTION)):
        sensors_of.setdefault(device_batadal(s), []).append(s)
    return {f"{t}-control": sensors_of[t] + [x for d in acts for x in sensors_of[d]]
            for t, acts in BATADAL_CONTROL.items()}


LOOPS_BATADAL = _batadal_loops()


def name_number_sim(sensors) -> np.ndarray:
    """Name-only attacker for BATADAL: tags with close numbers (T1 ~ PU1/PU2) score high; junctions get no number."""
    def num(t):
        m = re.fullmatch(r"[LFS]_(?:T|PU|V)(\d+)", t)
        return int(m.group(1)) if m else None
    n = [num(t) for t in sensors]
    N = len(sensors)
    sim = np.full((N, N), np.nan)
    for a in range(N):
        for b in range(N):
            if n[a] is not None and n[b] is not None:
                sim[a, b] = -abs(n[a] - n[b])
    return np.nan_to_num(sim, nan=float(np.nanmedian(sim)))


DS = {"21.03": dict(loops=LOOPS_2103, exclude=set(), device=device, out=RESULTS_DIR / "leakage", main=RESULTS_DIR / "hai" / "main",
                    store=STORE_IN_MAIN),
      "23.05": dict(loops=LOOPS_2305, exclude=EXCLUDE_2305, device=device_2305, out=RESULTS_DIR / "leakage2305",
                    main=RESULTS_DIR / "hai2305" / "main", store=set(CONFIGS)),
      "batadal": dict(loops=LOOPS_BATADAL, exclude=set(), device=device_batadal, process=lambda t: "net",
                      out=RESULTS_DIR / "leakage_batadal", main=RESULTS_DIR / "batadal" / "main", store=set(CONFIGS),
                      window=24, name_attacker=name_number_sim)}
LOOPS = LOOPS_2103            # default (kept for backwards compatibility of imports)


def pair_sets(sensors, loops=None, exclude=frozenset(), device=device, process=hai_process):
    loops = LOOPS if loops is None else loops
    idx = {s: i for i, s in enumerate(sensors)}
    loop_pairs = set()
    for members in loops.values():
        m = [s for s in members if s in idx]
        for a, b in itertools.combinations(m, 2):
            if device(a) != device(b):
                loop_pairs.add(frozenset((idx[a], idx[b])))
    cand = []
    for a, b in itertools.combinations(range(len(sensors)), 2):
        if sensors[a] in exclude or sensors[b] in exclude:
            continue
        pa, pb = process(sensors[a]), process(sensors[b])
        if pa is not None and pa == pb and device(sensors[a]) != device(sensors[b]):
            cand.append((a, b))
    return loop_pairs, cand


def pair_auc(V: np.ndarray | None, loop_pairs, cand, sim=None) -> float | None:
    if V is None and sim is None:
        return None
    if sim is None:
        Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
        sim = np.abs(Vn @ Vn.T)
    y = [frozenset(p) in loop_pairs for p in cand]
    s = [sim[a, b] for a, b in cand]
    return float(roc_auc_score(y, s))


def mlp_blocks(params: dict) -> list[np.ndarray]:
    """Per-sensor blocks of the MLP forecaster: input columns (H*W per sensor) and output rows (+ bias)."""
    out = []
    n = params["net.6.weight"].shape[0] if "net.6.weight" in params else None
    if "net.1.weight" in params:
        if n is None:
            raise ValueError("MLP input block without the output layer: number of sensors unknown")
        W1 = params["net.1.weight"]                                  # (H, window * N), column = t * N + j
        H = W1.shape[0]
        out.append(W1.reshape(H, -1, n).transpose(2, 0, 1).reshape(n, -1))
    if "net.6.weight" in params:
        out.append(np.c_[params["net.6.weight"], params["net.6.bias"]])
    return out


def sensor_vectors(params: dict, model: str) -> np.ndarray | None:
    if model in ("stgnn", "gdn"):
        return params.get("node_emb")
    if model == "hybrid":
        b = [params[n] if n == "node_emb" else params[n].T for n in ("node_emb", "node_in.weight") if n in params]
        return np.concatenate(b, axis=1) if b else None
    if model == "mlp":
        b = mlp_blocks(params)
        return np.concatenate(b, axis=1) if b else None
    if "node_in.weight" in params:
        return np.concatenate([params["node_in.weight"].T, params["node_out.weight"]], axis=1)
    # plain GRU: per sensor j, its input-weight column (3H) and/or its output-head row (H) + bias -
    # whichever of the two blocks is present in this view (uploaded or kept private)
    blocks = []
    if "gru.weight_ih_l0" in params:
        blocks.append(params["gru.weight_ih_l0"].T)
    if "head.weight" in params:
        blocks.append(np.c_[params["head.weight"], params["head.bias"]])
    return np.concatenate(blocks, axis=1) if blocks else None


def analyse(name, model, sv, data, ds):
    sensors = data.sensors
    loop_pairs, cand = pair_sets(sensors, ds["loops"], ds["exclude"], ds["device"], ds.get("process", hai_process))
    rows = []
    for k, c in enumerate(data.clients):
        X = data.scale(c.train)
        corr = np.nan_to_num(np.abs(np.corrcoef(X.T)))
        rows.append({
            "client": c.name,
            "server_auc": pair_auc(sensor_vectors(sv["sensor_params"][k], model), loop_pairs, cand),
            "kept_private_auc": pair_auc(sensor_vectors(sv["client_private"][k], model), loop_pairs, cand),
            "data_corr_auc": pair_auc(None, loop_pairs, cand, sim=corr),
        })
    rec = {"config": name, "model": model, "n_loop_pairs": len(loop_pairs), "n_candidate_pairs": len(cand),
           "uploaded_sensor_indexed_params": sorted({p for v in sv["sensor_params"] for p in v}),
           "private_params": sv["private_names"], "per_client": rows,
           "name_only_attacker_auc": (pair_auc(None, loop_pairs, cand, sim=ds["name_attacker"](sensors))
                                      if ds.get("name_attacker") else 0.5)}
    for key in ("server_auc", "kept_private_auc", "data_corr_auc"):
        v = [r[key] for r in rows if r[key] is not None]
        rec[key] = float(np.mean(v)) if v else None
    return rec


# per-component attacker: which uploaded sensor-indexed block leaks most (from the saved server views)
COMPONENTS = {
    "stgnn_fedavg": {"node_emb": lambda z, k: z[f"server_c{k}_node_emb"]},
    "gdn_fedavg": {"node_emb": lambda z, k: z[f"server_c{k}_node_emb"]},
    "hybrid_fedavg": {"node_emb (graph)": lambda z, k: z[f"server_c{k}_node_emb"],
                      "node_in (input map)": lambda z, k: z[f"server_c{k}_node_in.weight"].T},
    "grufact_fedavg": {
        "node_in (input map)": lambda z, k: z[f"server_c{k}_node_in.weight"].T,
        "node_out (output map)": lambda z, k: np.c_[z[f"server_c{k}_node_out.weight"], z[f"server_c{k}_node_out.bias"]],
    },
    "gru_fedavg": {
        "gru.weight_ih_l0 (input weights)": lambda z, k: z[f"server_c{k}_gru.weight_ih_l0"].T,
        "head (output layer)": lambda z, k: np.c_[z[f"server_c{k}_head.weight"], z[f"server_c{k}_head.bias"]],
    },
    "gru_fedpg_head": {"gru.weight_ih_l0 (input weights; head private)": lambda z, k: z[f"server_c{k}_gru.weight_ih_l0"].T},
    "mlp_fedavg": {
        "net.1 (input layer, all time steps)": lambda z, k: mlp_blocks(
            {n: z[f"server_c{k}_{n}"] for n in ("net.1.weight", "net.6.weight", "net.6.bias")})[0],
        "net.6 (output layer)": lambda z, k: np.c_[z[f"server_c{k}_net.6.weight"], z[f"server_c{k}_net.6.bias"]],
    },
}


def components(seeds, version="21.03"):
    ds = DS[version]
    OUT = ds["out"]
    sensors = get_data(version=version).sensors
    loop_pairs, cand = pair_sets(sensors, ds["loops"], ds["exclude"], ds["device"], ds.get("process", hai_process))
    rows = []
    for cfg, comps in COMPONENTS.items():
        for comp, fn in comps.items():
            vals = []
            for seed in seeds:
                f = OUT / f"{cfg}__seed{seed}_views.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                n_clients = len({key.split("_")[1] for key in z.files if key.startswith("server_c")})
                vals += [pair_auc(fn(z, k), loop_pairs, cand) for k in range(n_clients)]
            if vals:
                rows.append({"config": cfg, "component": comp, "n": len(vals),
                             "mean": float(np.mean(vals)), "std": float(np.std(vals))})
    save_json(rows, OUT / "components.json")
    for r in rows:
        print(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--components", action="store_true", help="only the per-component analysis of saved views")
    ap.add_argument("--dataset", default="21.03", choices=list(DS))
    ap.add_argument("--configs", nargs="+", default=None, help="subset of CONFIGS")
    ap.add_argument("--record-full", action="store_true",
                    help="also save the full last-round server view (broadcast global model, every client's full "
                         "shared vector, initial private values) to <out>/full/ for the gradient-inversion attacks; "
                         "configs already in leakage.json are re-run (deterministic) only to record this view")
    args = ap.parse_args()
    if args.components:
        return components(args.seeds, args.dataset)
    ds = DS[args.dataset]
    OUT = ds["out"]
    data = get_data(version=args.dataset)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "leakage.json"
    results = load_json(out_path) if out_path.exists() else []
    done = {(r["config"], r["seed"]) for r in results}
    for seed in args.seeds:
        for name, method in CONFIGS.items():
            if args.configs and name not in args.configs:
                continue
            full_path = OUT / "full" / f"{name}__seed{seed}.npz"
            if (name, seed) in done and (not args.record_full or full_path.exists()):
                print(f"[skip] {name} seed {seed}")
                continue
            print(f"=== leakage {name} seed={seed} ===", flush=True)
            from src.config import adapt_gpu_memory_cap
            adapt_gpu_memory_cap(verbose=True)
            method = copy.deepcopy(method)
            if args.record_full:
                method["record_full"] = True
            if args.dataset != "21.03":
                method["dataset"] = args.dataset
            if args.dataset == "batadal":
                from run_hai import adapt_batadal
                method = adapt_batadal(method)
            res = run(method, seed, verbose=False)
            sv = res.pop("_server_view")
            res["method"].pop("record_full", None)
            if "full" in sv:
                fv = sv.pop("full")
                full_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(full_path, global_prev=fv["global_prev"], uploads=np.stack(fv["uploads"]),
                                    slice_names=np.array(list(fv["slices"])),
                                    slice_info=np.array([[o, L] for o, L, _ in fv["slices"].values()]),
                                    slice_shapes=np.array([str(list(sh)) for _, _, sh in fv["slices"].values()]),
                                    private_names=np.array(fv["private_names"] or [""]),
                                    **{f"private_init_{i}": a for i, a in enumerate(fv["private_init"])},
                                    method=np.array(json.dumps(res["method"])),
                                    auc_pr=np.array(res["eval"]["summary"]["main.auc_pr"]["mean"]))
                print(f"[full view] {full_path.name}  detection AUC-PR {res['eval']['summary']['main.auc_pr']['mean']:.6f}")
            if (name, seed) in done:          # re-run only to record the full view; keep the original records
                del res, sv
                gc.collect()
                continue
            np.savez_compressed(OUT / f"{name}__seed{seed}_views.npz",
                                **{f"server_c{k}_{p}": a for k, v in enumerate(sv["sensor_params"]) for p, a in v.items()},
                                **{f"private_c{k}_{p}": a for k, v in enumerate(sv["client_private"]) for p, a in v.items()})
            rec = analyse(name, method["model"], sv, data, ds)
            rec["seed"] = seed
            rec["detection_auc_pr"] = res["eval"]["summary"]["main.auc_pr"]["mean"]
            results.append(rec)
            save_json(results, out_path)
            print({k: rec[k] for k in ("uploaded_sensor_indexed_params", "server_auc", "kept_private_auc",
                                       "data_corr_auc", "n_loop_pairs", "n_candidate_pairs")}, flush=True)
            if name in ds["store"]:
                dst = ds["main"] / f"{name}__seed{seed}.json"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    res["method"]["fl"].pop("record_uploads", None)
                    save_json(res, dst)
            del res, sv
            gc.collect()
            if torch.cuda.is_initialized():      # never create a CUDA context in CPU-only runs
                torch.cuda.empty_cache()
    # always summarise every seed that has saved views (never only the seeds of this invocation)
    components(sorted({int(f.stem.split("__seed")[1].split("_")[0]) for f in OUT.glob("*__seed*_views.npz")}),
               args.dataset)


if __name__ == "__main__":
    main()
