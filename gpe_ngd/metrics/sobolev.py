"""Sobolev (a_ψ) metric MVP — Eq. (4.18) of the paper.

G_sob v = G1 v + G2 v + G3 v   where
  G1 = (1/N) δO^T diag(W) δO v          (energy-weighted Fisher)
  G2 = (1/2N) K^T K v                    (pure Sobolev, K = ∂O/∂x)
  G3 = (1/2N)(K^T diag(F·)δO + δO^T diag(F·)K) v  (drift-gradient coupling)

Here K_i = Grad_x_O[i] ∈ R^{P×D} and F_i = drift[i] ∈ R^D.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch

from .base import MetricMVP


def _sobolev_mvp_impl(
    v: torch.Tensor,
    delta_O: torch.Tensor,
    K: torch.Tensor,
    F: torch.Tensor,
    W: torch.Tensor,
) -> torch.Tensor:
    """Matrix-free Sobolev (a_ψ) Gram MVP, paper eq. (4.18).

    Supports v of shape (P,) (vector) and (P, R) (batched columns for Nyström).
    Pure function with no class state or side effects.
    """
    N = delta_O.shape[0]
    batch = (v.ndim == 2)

    # --- G1: energy-weighted Fisher ---
    v_O = delta_O @ v                              # (N,) or (N, R)
    if batch:
        g1 = (delta_O.T @ (W.unsqueeze(1) * v_O)) / N
    else:
        g1 = (delta_O.T @ (W * v_O)) / N

    # --- G2: Sobolev Δ term ---
    if batch:
        v_grad = torch.einsum("npd,pr->nrd", K, v)    # (N, R, D)
        g2 = 0.5 * torch.einsum("npd,nrd->pr", K, v_grad) / N
    else:
        v_grad = torch.einsum("npd,p->nd", K, v)      # (N, D)
        g2 = 0.5 * torch.einsum("npd,nd->p", K, v_grad) / N

    # --- G3: drift-gradient coupling ---
    if batch:
        F_scaled = F.unsqueeze(1) * v_O.unsqueeze(2)  # (N, R, D)
        partA = torch.einsum("npd,nrd->pr", K, F_scaled) / N
        F_dot = (F.unsqueeze(1) * v_grad).sum(dim=2)  # (N, R)
        partB = delta_O.T @ F_dot / N
    else:
        F_scaled = F * v_O.unsqueeze(1)               # (N, D)
        partA = torch.einsum("npd,nd->p", K, F_scaled) / N
        F_dot = (F * v_grad).sum(dim=1)               # (N,)
        partB = delta_O.T @ F_dot / N

    return g1 + g2 + 0.5 * (partA + partB)


class SobolevMVP(MetricMVP):
    """Implements the energy-adaptive a_ψ Gram matrix (Eq. 4.18)."""

    mode = "explicit"

    @property
    def requires_J(self) -> bool:
        return True

    @property
    def requires_K(self) -> bool:
        return True

    @property
    def requires_F(self) -> bool:
        return True

    @property
    def requires_W(self) -> bool:
        return True

    def build(
        self,
        delta_O: Optional[torch.Tensor],
        grad_x_O: Optional[torch.Tensor],
        F: Optional[torch.Tensor],
        W: Optional[torch.Tensor],
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        assert delta_O is not None and grad_x_O is not None and F is not None and W is not None
        def mvp(v: torch.Tensor) -> torch.Tensor:
            return _sobolev_mvp_impl(v, delta_O, grad_x_O, F, W)

        return mvp
