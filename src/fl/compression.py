"""Uplink compression of client updates with exact byte accounting.

Compression is applied to the *update* (w_k - w_global), never to raw
weights (sparsifying raw weights destroys the model; that was the cause of
the AUC 0.68 failure in the legacy code).

none     float32: 4 bytes / coordinate
topk     magnitude top-k with error feedback (Stich et al., NeurIPS 2018):
         the residual that was not sent is added to the next update.
         Payload: k values (fp32) + k indices (int32) = 8k bytes.
int8     unbiased stochastic 8-bit quantisation with one fp32 scale per
         block of 1024 coordinates (+ optional error feedback).
         Payload: D bytes + 4*ceil(D/1024).
The returned tensor is what the server actually receives (de-compressed).
"""
from __future__ import annotations

import math

import torch


class Compressor:
    def __init__(self, kind: str = "none", ratio: float = 0.01, error_feedback: bool = True, block: int = 1024,
                 seed: int = 0):
        self.kind, self.ratio, self.ef, self.block = kind, ratio, error_feedback, block
        self.residual: dict[int, torch.Tensor] = {}
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def __call__(self, cid: int, u: torch.Tensor) -> tuple[torch.Tensor, int]:
        D = u.numel()
        if self.kind == "none":
            return u, 4 * D
        v = u + self.residual[cid] if (self.ef and cid in self.residual) else u
        if self.kind == "topk":
            k = max(1, int(math.ceil(self.ratio * D)))
            idx = torch.topk(v.abs(), k, sorted=False).indices
            out = torch.zeros_like(v)
            out[idx] = v[idx]
            nbytes = 8 * k
        elif self.kind == "int8":
            pad = (-D) % self.block
            vb = torch.cat([v, v.new_zeros(pad)]).view(-1, self.block)
            scale = vb.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            x = vb / scale
            noise = torch.rand(x.shape, generator=self.gen).to(x.device)
            q = torch.floor(x + noise).clamp_(-127, 127)          # unbiased stochastic rounding
            out = (q * scale).view(-1)[:D]
            nbytes = D + 4 * vb.shape[0]
        else:
            raise ValueError(self.kind)
        if self.ef:
            self.residual[cid] = (v - out).detach()
        return out, nbytes
