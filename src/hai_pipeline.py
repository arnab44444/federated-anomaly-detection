"""End-to-end HAI experiment: build clients -> train -> calibrate per client -> test.

Evaluation protocol (per client k, the deployment view of one site):
  1. client k's model (global shared params + its private params)
  2. per-sensor error statistics + threshold from client k's own validation
     data (Calibrator)
  3. metrics on the official test files (HAI 21.03: test1..test5, 50 attack events;
     HAI 23.05: test1..test2, 52 attack events, no per-process labels -> no localisation)
Reported numbers are the mean (and std) over the evaluated clients; across
seeds we report mean +/- std of those client means.
"""
from __future__ import annotations

import time
from dataclasses import asdict

import numpy as np
import torch

from src.config import DEVICE
from src.data.hai import HAIFederated, load_hai_federated
from src.data.providers import WindowData, merge
from src.data.windows import WindowSet
from src.eval.localization import localisation_eval
from src.eval.metrics import detection_metrics
from src.eval.scoring import Calibrator, compute_node_errors
from src.fl.trainer import ClientSpec, FederatedTrainer, FLConfig
from src.models.ts_models import build_model
from src.utils import count_parameters, seed_everything

_DATA_CACHE: dict = {}


def get_data(splits_per_file: int = 2, val_frac: float = 0.1, train_rows: int | None = None,
             version: str = "21.03") -> HAIFederated:
    key = (splits_per_file, val_frac, train_rows, version)
    if key not in _DATA_CACHE:
        if version == "batadal":
            from src.data.batadal import load_batadal_federated
            _DATA_CACHE[key] = load_batadal_federated(4, val_frac, train_rows)
        else:
            _DATA_CACHE[key] = load_hai_federated(splits_per_file, val_frac, train_rows, version)
    return _DATA_CACHE[key]


def build_clients(data: HAIFederated, window: int, device=DEVICE) -> list[ClientSpec]:
    specs = []
    for c in data.clients:
        tr = torch.as_tensor(data.scale(c.train), device=device)
        va = torch.as_tensor(data.scale(c.val), device=device)
        specs.append(ClientSpec(c.name, WindowData([WindowSet(tr, window)]), WindowData([WindowSet(va, window)])))
    return specs


def scaled_tests(data: HAIFederated, device=DEVICE) -> list[torch.Tensor]:
    return [torch.as_tensor(data.scale(t.x), device=device) for t in data.tests]


def _val_errors(model, spec: ClientSpec, window: int, autocast) -> list[np.ndarray]:
    return [compute_node_errors(model, s.series, window, DEVICE, autocast=autocast)[1] for s in spec.val.sets]


def evaluate(trainer: FederatedTrainer, data: HAIFederated, specs: list[ClientSpec], window: int,
             eval_clients: list[int] | None = None, smooth: int = 5, keep_scores: bool = False,
             keep_all_scores: bool = False) -> dict:
    tests = scaled_tests(data)
    proc = data.process_index()
    has_proc = all(t.proc is not None for t in data.tests)   # HAI 23.05 has no per-process labels
    eval_clients = list(range(len(specs))) if eval_clients is None else eval_clients
    personal = trainer.is_personal()
    cached_test = None
    per_client = []
    t_inf = 0.0
    for k in eval_clients:
        model = trainer.client_model(k)
        val_err = _val_errors(model, specs[k], window, trainer.autocast)
        if personal or cached_test is None:
            t0 = time.perf_counter()
            outs = [compute_node_errors(model, s, window, DEVICE, autocast=trainer.autocast) for s in tests]
            torch.cuda.synchronize() if DEVICE.type == "cuda" else None
            t_inf = time.perf_counter() - t0
            cached_test = outs
        outs = cached_test
        idx = [o[0] for o in outs]
        errs = [o[1] for o in outs]
        y = np.concatenate([seg.attack[i] for seg, i in zip(data.tests, idx)])
        seg_id = np.concatenate([np.full(len(i), j) for j, i in enumerate(idx)])
        res = {"client": specs[k].name}
        for tag, cal in (("main", Calibrator(smooth=smooth)), ("nosmooth", Calibrator(smooth=1))):
            cal.fit(val_err)
            scores = np.concatenate([cal.score(e) for e in errs])
            res[tag] = detection_metrics(scores, y, cal.threshold, seg_id)
            if tag == "main" and has_proc:
                loc = localisation_eval([cal.normalise(e) for e in errs], idx, data.tests, proc)
                res["localisation"] = {k2: v for k2, v in loc.items() if k2 != "events"}
                res["localisation_events"] = loc["events"]
            if tag == "main":
                if keep_all_scores:          # every evaluated client (for the event-level bootstrap)
                    res["_all_scores"] = np.asarray(scores, dtype=np.float64)
                    res["_all_threshold"] = cal.threshold
                    if k == eval_clients[0]:
                        res["_all_y"] = y.astype(np.int8)
                        res["_all_seg"] = seg_id.astype(np.int16)
                if keep_scores and k == eval_clients[0]:
                    res["_scores"] = scores
                    res["_threshold"] = cal.threshold
                    res["_y"] = y
                    res["_seg"] = seg_id
        # ablation of the robust normalisation: raw (un-normalised) errors
        raw = Calibrator(smooth=smooth)
        raw.fit(val_err)
        raw.median = np.zeros_like(raw.median)
        raw.iqr = np.ones_like(raw.iqr)
        raw.eps = 0.0
        raw.threshold = float(max(raw.score(e).max() for e in val_err))
        res["rawerr"] = detection_metrics(np.concatenate([raw.score(e) for e in errs]), y, raw.threshold, seg_id)
        if has_proc:
            loc_raw = localisation_eval([np.asarray(e) for e in errs], idx, data.tests, proc)
            res["rawerr"]["localisation"] = {k2: v for k2, v in loc_raw.items() if k2 != "events"}
        per_client.append(res)
    n_test = sum(len(i) for i in idx)
    summary = summarise(per_client)
    summary["inference_s_per_1k_steps"] = 1000 * t_inf / n_test
    return {"per_client": per_client, "summary": summary}


def _flat(d: dict, prefix="") -> dict:
    out = {}
    for k, v in d.items():
        if k.startswith("_") or k in ("client", "localisation_events", "confusion"):
            continue
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = float(v)
    return out


def summarise(per_client: list[dict]) -> dict:
    flats = [_flat(r) for r in per_client]
    keys = flats[0].keys()
    return {k: {"mean": float(np.nanmean([f[k] for f in flats])), "std": float(np.nanstd([f[k] for f in flats]))}
            for k in keys}


def run(method: dict, seed: int, verbose: bool = True, keep_scores: bool = False) -> dict:
    """``method`` keys: model, model_kw, fl (FLConfig kwargs), central (bool), window, eval_exclude."""
    seed_everything(seed)
    window = method.get("window", 60)
    data = get_data(train_rows=method.get("train_rows"), version=method.get("dataset", "21.03"))
    specs = build_clients(data, window)
    n = data.n_sensors
    model_fn = lambda: build_model(method["model"], n, window, **method.get("model_kw", {}))
    fl_cfg = FLConfig(**method.get("fl", {}))
    if method.get("central"):
        train_specs = [ClientSpec("central", merge([s.train for s in specs]), merge([s.val for s in specs]))]
    else:
        train_specs = specs
    t0 = time.perf_counter()
    trainer = FederatedTrainer(model_fn, train_specs, fl_cfg, DEVICE, seed)
    hist = trainer.run(verbose=verbose)
    train_s = time.perf_counter() - t0
    if method.get("tune_only"):
        # hyper-parameter search: report validation loss only; the test set is never scored
        if fl_cfg.mode == "local":
            # every client keeps its own best round -> mean over clients of the per-client minimum
            best = float(np.mean(np.min([h["val_loss_per_client"] for h in hist], axis=0)))
        else:
            best = float(min(h["val_loss"] for h in hist))
        return {"method": method, "seed": seed, "train_time_s": train_s, "history": hist,
                "best_val_loss": best, "best_round": trainer.best_round}
    if method.get("central"):
        # one model; calibrate/evaluate it at every site with that site's validation data
        trainer.private_state = trainer.private_state * len(specs)
        trainer.clients = specs
    excl = set(method.get("eval_exclude", []))
    ev = evaluate(trainer, data, specs, window, [k for k in range(len(specs)) if k not in excl],
                  keep_scores=keep_scores, keep_all_scores=bool(method.get("save_scores")))
    model = trainer.client_model(0)
    up = sum(h["uplink_bytes"] for h in hist)
    server_view = None
    if fl_cfg.record_uploads and getattr(trainer, "server_view", None) is not None:
        sl = trainer.shared_slices()
        # names of the parameters that are indexed by sensor (default: the node_* parameters of the graph /
        # GRU-PG models; the plain GRU passes its input-weight matrix and output head explicitly)
        sens = tuple(method.get("sensor_indexed", ["node_"]))
        server_view = {"shared_shapes": {n: v[2] for n, v in sl.items()},
                       "private_names": trainer.private_names,
                       "sensor_params": [{n: vec[o:o + L].view(shape).numpy() for n, (o, L, shape) in sl.items()
                                          if n.startswith(sens)} for vec in trainer.server_view],
                       # what each site keeps locally (never sent) - used to quantify what privacy protects
                       "client_private": [{n: t.detach().cpu().numpy() for n, t in zip(trainer.private_names, st)
                                           if n.startswith(sens)} for st in trainer.private_state]}
        if method.get("record_full"):
            # everything the server holds in the last round: the global model it broadcast (shared part), every
            # client's full shared vector, and the common initial values of the private parameters
            server_view["full"] = {"slices": {n: (o, L, shape) for n, (o, L, shape) in sl.items()},
                                   "global_prev": trainer.server_prev_global.numpy(),
                                   "uploads": [v.numpy() for v in trainer.server_view],
                                   "private_names": list(trainer.private_names),
                                   "private_init": [t.numpy() for t in trainer.init_private]}
    return {
        "method": method, "seed": seed, "fl_config": asdict(fl_cfg),
        "n_params": count_parameters(model) if model.trainable else 0,
        "n_shared_params": int(trainer.global_vec.numel()),
        "n_private_params": int(sum(p.numel() for p in trainer.private_params)),
        "best_round": getattr(trainer, "best_round", None),
        "train_time_s": train_s, "total_uplink_MB": up / 2**20,
        "history": hist, "eval": ev,
        "sensors": data.sensors, "dropped_sensors": data.dropped,
        "learned_graphs": _graphs(trainer, len(specs)) if hasattr(model, "learned_graph") else None,
        "_server_view": server_view,
        **({"_round_log": trainer.round_log} if getattr(trainer, "round_log", None) else {}),
    }


def _graphs(trainer, K):
    out = []
    for k in range(K):
        m = trainer.client_model(k)
        out.append(m.learned_graph().cpu().numpy()[:, 1:].tolist())
    return out
