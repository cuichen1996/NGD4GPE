"""Abstract interface for Z = ∫|ψ|² dx estimators."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional
import torch
import torch.nn as nn


class NormalizationEstimator(ABC):
    """Estimate the normalisation constant Z = ∫_Ω |ψ(x)|² dx."""

    @abstractmethod
    def estimate(
        self,
        model: nn.Module,
        walkers: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return scalar Z (detached)."""
        ...
