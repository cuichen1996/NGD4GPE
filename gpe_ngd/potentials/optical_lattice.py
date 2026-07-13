"""Optical-lattice potential: V = ½Σω_d²x_d² + λ Σsin²(πx_d)."""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch

from .base import Potential


class OpticalLatticePotential(Potential):
    """Model Problem 2 — harmonic trap + optical lattice.

    Matches notebook §2: V = (V_harm + V_lattice) / 2 for 2-D,
    V = V_harm + V_lattice for 3-D (notebook uses different normalisation).
    The normalisation factor is exposed as *scale* (default 0.5 for 2-D, 1.0 for 3-D).
    """

    def __init__(
        self,
        dim: int,
        omegas: Optional[Sequence[float]] = None,
        lattice_strength: float = 10.0,
        lattice_k: float = math.pi,
        scale: float = 0.5,
    ) -> None:
        self._dim = dim
        if omegas is None:
            omegas = [1.0] * dim
        self._omegas = list(omegas[:dim])
        self._lam = lattice_strength
        self._k = lattice_k
        self._scale = scale

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        om = x.new_tensor(self._omegas)
        v_harm = 0.5 * ((om * x) ** 2).sum(dim=1)
        v_lat = self._lam * torch.sin(self._k * x).pow(2).sum(dim=1)
        return self._scale * (v_harm + v_lat)
