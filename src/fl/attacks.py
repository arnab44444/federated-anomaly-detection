"""Model-poisoning attacks by Byzantine clients (applied to shared-parameter updates).

signflip  u_m = -s * u_m                                  (reversed, boosted update)
gaussian  u_m ~ N(0, sigma^2 I) with ||u_m|| = s * mean benign norm
alie      "A Little Is Enough" (Baruch et al., NeurIPS 2019): u_m = mu - z*sigma
          with mu/sigma the coordinate-wise mean/std of the benign updates.
          Designed to stay inside the spread of benign updates, so it evades
          median / trimmed-mean / Krum (an adaptive attack in the sense of
          Fang et al., USENIX Security 2020).
The attacker is omniscient about benign updates in ALIE (worst case).
"""
from __future__ import annotations

import torch


def apply_attack(U: torch.Tensor, malicious: list[int], kind: str, scale: float = 5.0, z: float = 1.5,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    if kind == "none" or not malicious:
        return U
    U = U.clone()
    mask = torch.zeros(U.shape[0], dtype=torch.bool)
    mask[malicious] = True
    benign = U[~mask]
    for m in malicious:
        if kind == "signflip":
            U[m] = -scale * U[m]
        elif kind == "gaussian":
            noise = torch.randn(U.shape[1], generator=generator).to(U.device)
            U[m] = noise / noise.norm() * scale * benign.norm(dim=1).mean()
        elif kind == "alie":
            U[m] = benign.mean(0) - z * benign.std(0, unbiased=True)
        else:
            raise ValueError(kind)
    return U
