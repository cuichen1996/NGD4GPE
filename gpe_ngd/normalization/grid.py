"""Riemann sum on a uniform Cartesian grid (feasible for 2-D / 3-D only)."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .base import NormalizationEstimator


class GridNormalization(NormalizationEstimator):
    """Z ≈ Σ_i |ψ(x_i)|² · ΔV  (uniform grid quadrature)."""

    def __init__(
        self,
        dim: int,
        domain_half: float,
        resolution: int = 100,
        chunk: int = 8192,
    ) -> None:
        self._dim = dim
        self._L = domain_half
        self._res = resolution
        self._chunk = chunk
        self._grid: Optional[torch.Tensor] = None
        self._d_vol: float = 0.0

    def _build_grid(self, device: torch.device) -> None:
        L, res = self._L, self._res
        lin = torch.linspace(-L, L, res, device=device)
        grids = torch.meshgrid(*([lin] * self._dim), indexing="ij")
        pts = torch.stack([g.flatten() for g in grids], dim=1)
        pts = pts.clamp(-L + 1e-5, L - 1e-5)
        self._grid = pts
        self._d_vol = ((2.0 * L) / (res - 1)) ** self._dim

    @torch.no_grad()
    def estimate(
        self,
        model: nn.Module,
        walkers: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = next(model.parameters()).device
        if self._grid is None or self._grid.device != device:
            self._build_grid(device)
        assert self._grid is not None
        model.eval()
        u_sq_sum = torch.zeros(1, device=device)
        for i in range(0, self._grid.shape[0], self._chunk):
            batch = self._grid[i : i + self._chunk]
            u_sq_sum += torch.exp(2.0 * model(batch)).sum()
        model.train()
        return (u_sq_sum * self._d_vol).squeeze().detach()
