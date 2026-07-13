"""Abstract base class for external potentials V(x)."""
from __future__ import annotations

from abc import ABC, abstractmethod
import torch


class Potential(ABC):
    """V(x) for the GPE Hamiltonian H = -½Δ + V + β|ψ|²/Z."""

    @abstractmethod
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate V at batch of points x: (N, D) -> (N,)."""
        ...

    @property
    def dim(self) -> int:
        return self._dim
