"""Abstract preconditioner interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional

import torch


class Preconditioner(ABC):
    """Approximate inverse of (G + λI) used inside PCG."""

    @abstractmethod
    def update(
        self,
        mvp_fn: Callable[[torch.Tensor], torch.Tensor],
        dim: int,
        damping: float,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Rebuild the preconditioner from the current MVP and damping."""
        ...

    @abstractmethod
    def apply(self, v: torch.Tensor) -> torch.Tensor:
        """Apply approximate inverse: ≈ (G + λI)^{-1} v."""
        ...
