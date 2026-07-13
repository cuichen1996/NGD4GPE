"""Anderson localisation potential: random 2-D checkerboard grid."""
from __future__ import annotations

from typing import Union

import torch

from .base import Potential


class AndersonPotential(Potential):
    """Model Problem 3 — binary random disorder on a fine grid.

    Values are 1.0 or 1/ε² with equal probability (§6.3 of the referenced thesis).
    """

    def __init__(
        self,
        dim: int,
        grid_res: int = 400,
        epsilon: float = 0.03,
        device: Union[torch.device, str] = "cpu",
        domain_half: float = 8.0,
    ) -> None:
        assert dim == 2, "AndersonPotential is only defined for dim=2"
        self._dim = dim
        self._res = grid_res
        self._L = domain_half
        gen = torch.Generator(device=device)
        gen.manual_seed(42)
        val_high = 1.0 / (epsilon ** 2)
        mask = torch.rand((grid_res, grid_res), device=device, generator=gen) > 0.5
        grid = torch.ones((grid_res, grid_res), device=device, dtype=torch.float64)
        grid[mask] = val_high
        self._grid = grid

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        res = self._grid.shape[0]
        nx = (x[:, 0] + self._L) / (2 * self._L)
        ny = (x[:, 1] + self._L) / (2 * self._L)
        ix = (nx * res).long().clamp(0, res - 1)
        iy = (ny * res).long().clamp(0, res - 1)
        return self._grid[ix, iy]
