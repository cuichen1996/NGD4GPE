"""Randomised Nyström preconditioner (Algorithm 2, arxiv:2505.12149).

Approximates G ≈ B B^T (rank-r), then applies Woodbury identity:
  (G + λI)^{-1} ≈ λ^{-1}(I - B(B^T B + λI)^{-1} B^T).
"""
from __future__ import annotations

import math
from typing import Callable, Optional
import torch

from .base import Preconditioner


class NystromPreconditioner(Preconditioner):
    """GPU-efficient randomised Nyström preconditioner."""

    def __init__(self, rank: int = 128) -> None:
        self.rank = rank
        self._B: Optional[torch.Tensor] = None
        self._L_chol: Optional[torch.Tensor] = None
        self._ridge: float = 1e-3

    def update(
        self,
        mvp_fn: Callable[[torch.Tensor], torch.Tensor],
        dim: int,
        damping: float,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        self._ridge = damping
        Omega = torch.randn(dim, self.rank, device=device, dtype=dtype) / math.sqrt(self.rank)
        Y = mvp_fn(Omega)                    # (P, rank)
        Y_norm = torch.norm(Y, p="fro")
        nu = float(torch.finfo(Y.dtype).eps) * (Y_norm.item() + 1e-8)
        Y_nu = Y + nu * Omega

        core = Omega.T @ Y_nu                # (rank, rank)
        core.diagonal().add_(1e-6)
        try:
            C = torch.linalg.cholesky(core)
            X = torch.linalg.solve_triangular(C, Y_nu.T, upper=False)
            self._B = X.T                    # (P, rank)
            MtM = self._B.T @ self._B        # (rank, rank)
            R = MtM.clone()
            R.diagonal().add_(damping)
            self._L_chol = torch.linalg.cholesky(R)
        except RuntimeError:
            self._B = None

    def apply(self, v: torch.Tensor) -> torch.Tensor:
        # Floor λ so the Woodbury path never divides by zero (e.g. damping="none").
        lam = max(self._ridge, 1e-8)
        if self._B is None:
            return v / (lam + 1e-4)
        term1 = v / lam
        val1 = self._B.T @ v
        val2 = torch.cholesky_solve(val1.unsqueeze(1), self._L_chol).squeeze(1)
        val3 = self._B @ val2
        return term1 - val3 / lam
