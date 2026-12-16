"""Federated training engine (simulation on one GPU).

Supports, through ``FLConfig``:
* FedAvg / FedProx (``mu`` > 0: proximal term mu/2 ||w - w_global||^2 on the
  shared parameters, Li et al., MLSys 2020)
* FedPG partial personalisation: parameters whose name starts with one of
  ``private_prefixes`` (default: the node embeddings = the learned sensor
  graph) never leave the client; only the remaining parameters are
  aggregated. This keeps each site's learned plant topology private and
  lets it adapt to its own operating regime.
* robust aggregation (median / trimmed mean / (multi-)Krum), Byzantine
  attacks and uplink compression with exact byte accounting
* ``mode='local'``: every client trains alone (no communication)
* centralised training = one client holding the pooled data (built by the
  caller with ``providers.merge``); it is a privacy-violating upper reference.

A single model object is re-loaded for each client (memory-efficient); the
per-client private parameters are stored separately. Model selection uses the
mean validation loss (attack-free data) after every round; test data is
never touched here.
"""
from __future__ import annotations

import copy
import time
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from src.config import amp_dtype
from src.fl.aggregation import aggregate
from src.fl.attacks import apply_attack
from src.fl.compression import Compressor


@dataclass
class ClientSpec:
    name: str
    train: object          # provider with .batches() and len()
    val: object


@dataclass
class FLConfig:
    mode: str = "federated"            # federated | local
    rounds: int = 20
    local_epochs: int = 1
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-5
    train_frac: float = 0.2            # share of a client's windows sampled per local epoch
    val_frac: float = 0.25             # fixed random share of validation windows for model selection
    mu: float = 0.0                    # FedProx
    personalized: bool = False
    private_prefixes: tuple = ("node_emb",)
    aggregator: str = "fedavg"
    agg_kwargs: dict = field(default_factory=dict)
    compression: str = "none"
    comp_kwargs: dict = field(default_factory=dict)
    attack: str = "none"
    malicious: tuple = ()
    attack_kwargs: dict = field(default_factory=dict)
    server_lr: float = 1.0
    record_uploads: bool = False       # keep what the server sees from each client in the last round
    record_rounds: int = 0             # keep the server view (and, for evaluation only, the true private values) of the
                                       # last n rounds; recording only, it does not change training
    # client-level differential privacy on every upload (Gaussian mechanism, applied by the client before
    # sending): u_k <- u_k * min(1, C / ||u_k||) + N(0, (z C)^2 I). C = dp_clip, z = dp_noise. 0 disables.
    dp_clip: float = 0.0
    dp_noise: float = 0.0
    # model selection: False = round with the lowest mean validation loss (default); True = last round (the protocol of
    # the original USAD code, whose adversarial validation loss rises by design, so validation selection picks round 1)
    select_last_round: bool = False


class FederatedTrainer:
    def __init__(self, model_fn, clients: list[ClientSpec], cfg: FLConfig, device, seed: int = 0):
        self.cfg, self.clients, self.device, self.seed = cfg, clients, device, seed
        torch.manual_seed(seed)
        self.model = model_fn().to(device)
        names = [n for n, _ in self.model.named_parameters()]
        if cfg.mode == "local":
            private = set(names)
        elif cfg.personalized:
            private = {n for n in names if n.startswith(tuple(cfg.private_prefixes))}
            if not private:
                raise ValueError(f"personalised mode but no parameter matches {cfg.private_prefixes}")
        else:
            private = set()
        self.shared_names = [n for n in names if n not in private]
        self.private_names = [n for n in names if n in private]
        params = dict(self.model.named_parameters())
        self.shared_params = [params[n] for n in self.shared_names]
        self.private_params = [params[n] for n in self.private_names]
        init_private = [p.detach().clone() for p in self.private_params]
        # the common initialisation is chosen by the server, so it is part of the server's knowledge
        self.init_private = [t.detach().cpu().clone() for t in init_private]
        # identical initialisation on every client (keeps private embedding spaces aligned at start)
        self.private_state = [[t.clone() for t in init_private] for _ in clients]
        if cfg.dp_noise > 0 and cfg.dp_clip <= 0:
            raise ValueError("dp_noise > 0 requires dp_clip > 0")
        self.dp_gen = torch.Generator(device=device).manual_seed(seed + 7_919)
        self.global_vec = self._shared_vec().detach().clone()
        self.compressor = Compressor(cfg.compression, seed=seed, **cfg.comp_kwargs)
        dt = amp_dtype(device)
        self.autocast = (lambda: torch.autocast("cuda", dtype=dt)) if dt is not None else nullcontext
        self.gen = torch.Generator().manual_seed(seed)
        self.history: list[dict] = []
        self.n_train = [len(c.train) for c in clients]

    # -- state helpers -----------------------------------------------------
    def _shared_vec(self) -> torch.Tensor:
        if not self.shared_params:
            return torch.zeros(0, device=self.device)
        return parameters_to_vector(self.shared_params)

    def load_client(self, k: int, global_vec: torch.Tensor | None = None, private=None) -> torch.nn.Module:
        """Load global shared + client k private parameters into the model and return it."""
        gv = self.global_vec if global_vec is None else global_vec
        with torch.no_grad():
            # NOTE: torch's vector_to_parameters re-points param.data at slices of
            # the vector (aliasing), which would let local training mutate the
            # global model in place. Copy values instead.
            off = 0
            for p in self.shared_params:
                n = p.numel()
                p.copy_(gv[off:off + n].view_as(p))
                off += n
            for p, t in zip(self.private_params, (self.private_state[k] if private is None else private[k])):
                p.copy_(t)
        return self.model

    @torch.no_grad()
    def _val_loss(self, k: int) -> float:
        self.model.eval()
        g = torch.Generator().manual_seed(10_000 + k)          # same subset every round
        losses, n = 0.0, 0
        for b in self.clients[k].val.batches(4 * self.cfg.batch_size, self.cfg.val_frac, True, g):
            with self.autocast():
                l = self.model.loss(b)
            losses += float(l) * len(b)
            n += len(b)
        return losses / max(n, 1)

    # -- training ------------------------------------------------------------
    def _local_train(self, k: int, rnd: int) -> tuple[torch.Tensor, float, float]:
        cfg = self.cfg
        model = self.load_client(k)
        model.train()
        opts = model.configure_optimizers(cfg.lr, cfg.weight_decay)
        ref = self.global_vec
        prox = None
        if cfg.mu > 0 and self.shared_params:
            prox = lambda: 0.5 * cfg.mu * (parameters_to_vector(self.shared_params) - ref).pow(2).sum()
        losses = []
        t0 = time.perf_counter()
        for e in range(cfg.local_epochs):
            epoch = rnd * cfg.local_epochs + e + 1
            for b in self.clients[k].train.batches(cfg.batch_size, cfg.train_frac, True, self.gen):
                losses.append(model.training_step(b, opts, epoch, self.autocast, prox))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        with torch.no_grad():
            self.private_state[k] = [p.detach().clone() for p in self.private_params]
            update = self._shared_vec().detach() - self.global_vec
        return update, float(np.mean(losses)) if losses else float("nan"), dt

    def run(self, verbose: bool = True) -> list[dict]:
        cfg = self.cfg
        K = len(self.clients)
        best = {"score": float("inf")}
        best_per_client = [float("inf")] * K
        self.best_private = [[t.clone() for t in s] for s in self.private_state]
        for rnd in range(cfg.rounds):
            if not self.model.trainable:
                break
            updates, losses, times = [], [], []
            up_bytes = 0
            if cfg.record_rounds > 0:
                rec_global = self.global_vec.detach().cpu().clone()
                rec_priv_start = [[t.detach().cpu().clone() for t in s] for s in self.private_state]
            for k in range(K):
                u, l, dt = self._local_train(k, rnd)
                updates.append(u)
                losses.append(l)
                times.append(dt)
            info = {}
            if cfg.dp_clip > 0 and cfg.mode == "federated" and self.shared_params:
                # client-side Gaussian mechanism: what leaves the site is the clipped, noised update
                norms = [float(u.norm()) for u in updates]
                updates = [u * min(1.0, cfg.dp_clip / (nm + 1e-12)) for u, nm in zip(updates, norms)]
                if cfg.dp_noise > 0:
                    updates = [u + cfg.dp_noise * cfg.dp_clip * torch.randn(u.shape, generator=self.dp_gen,
                                                                           device=u.device, dtype=u.dtype)
                               for u in updates]
                info.update({"dp_update_norm_mean": float(np.mean(norms)),
                             "dp_clipped_frac": float(np.mean([nm > cfg.dp_clip for nm in norms]))})
            if cfg.record_rounds > 0 and cfg.mode == "federated":
                if not hasattr(self, "round_log"):
                    self.round_log = []
                self.round_log.append({"round": rnd + 1, "global": rec_global,
                                       "updates": torch.stack([u.detach().cpu() for u in updates]),
                                       "priv_start": rec_priv_start,
                                       "priv_end": [[t.detach().cpu().clone() for t in s] for s in self.private_state]})
                self.round_log = self.round_log[-cfg.record_rounds:]
            if cfg.record_uploads and cfg.mode == "federated":
                # the server knows w_global and receives u_k, hence it knows w_k = w_global + u_k
                self.server_view = [(self.global_vec + u).detach().cpu() for u in updates]
                self.server_prev_global = self.global_vec.detach().cpu().clone()
            if cfg.mode == "federated" and self.shared_params:
                U = torch.stack(updates)
                U = apply_attack(U, list(cfg.malicious), cfg.attack, generator=self.gen, **cfg.attack_kwargs)
                rows = []
                for k in range(K):
                    r, nb = self.compressor(k, U[k])
                    rows.append(r)
                    up_bytes += nb
                agg, agg_info = aggregate(torch.stack(rows), self.n_train, cfg.aggregator, **cfg.agg_kwargs)
                info.update(agg_info)
                self.global_vec = self.global_vec + cfg.server_lr * agg
                if not torch.isfinite(self.global_vec).all():
                    raise FloatingPointError(f"non-finite global model at round {rnd + 1}")
            down_bytes = 4 * self.global_vec.numel() * K if cfg.mode == "federated" else 0
            val = []
            for k in range(K):
                self.load_client(k)
                val.append(self._val_loss(k))
            rec = {"round": rnd + 1, "train_loss": float(np.mean(losses)), "val_loss": float(np.mean(val)),
                   "val_loss_per_client": val, "uplink_bytes": up_bytes, "downlink_bytes": down_bytes,
                   "client_train_s": times, **{f"agg_{k}": v for k, v in info.items()}}
            self.history.append(rec)
            if cfg.mode == "local":
                for k in range(K):
                    if val[k] < best_per_client[k]:
                        best_per_client[k] = val[k]
                        self.best_private[k] = [t.clone() for t in self.private_state[k]]
            elif rec["val_loss"] < best["score"] or cfg.select_last_round:
                best = {"score": rec["val_loss"], "round": rnd + 1, "global": self.global_vec.clone(),
                        "private": [[t.clone() for t in s] for s in self.private_state]}
            if verbose:
                print(f"  round {rnd + 1:3d} | train {rec['train_loss']:.4f} | val {rec['val_loss']:.4f}"
                      f" | up {up_bytes / 2**20:.2f} MB | {sum(times):.1f}s", flush=True)
        # restore best (validation-selected) state
        if cfg.mode != "local" and "global" in best:
            self.global_vec = best["global"]
            self.private_state = best["private"]
            self.best_round = best["round"]
        elif cfg.mode == "local":
            self.private_state = self.best_private
            self.best_round = None
        else:
            self.best_round = 0
        return self.history

    def shared_slices(self) -> dict[str, tuple[int, int, tuple]]:
        """name -> (offset, length, shape) of each shared parameter in the flat vector."""
        out, off = {}, 0
        for n, p in zip(self.shared_names, self.shared_params):
            out[n] = (off, p.numel(), tuple(p.shape))
            off += p.numel()
        return out

    def client_model(self, k: int) -> torch.nn.Module:
        m = self.load_client(k)
        m.eval()
        return m

    def is_personal(self) -> bool:
        """True if client models differ (personalised / local) -> evaluate each separately."""
        return len(self.private_names) > 0

    def model_copy(self, k: int) -> torch.nn.Module:
        return copy.deepcopy(self.client_model(k))
