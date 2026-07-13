"""Harmonic trap: V(x) = ½ Σ_d ω_d² x_d²."""
from __future__ import annotations

from typing import Optional, Sequence
import torch

from .base import Potential


class HarmonicPotential(Potential):
    """Model Problem 1 from the paper — isotropic or anisotropic harmonic trap."""

    def __init__(
        self, dim: int, omegas: Optional[Sequence[float]] = None
    ) -> None:
        self._dim = dim
        if omegas is None:
            omegas = [1.0] * dim
        self._omegas = list(omegas[:dim])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, D)
        om = x.new_tensor(self._omegas)          # (D,)
        return 0.5 * ((om * x) ** 2).sum(dim=1)  # (N,)
