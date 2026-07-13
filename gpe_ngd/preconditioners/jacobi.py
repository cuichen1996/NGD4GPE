"""Diagonal (Jacobi) preconditioner."""
from __future__ import annotations

from typing import Callable, Optional
import torch

from .base import Preconditioner


class JacobiPreconditioner(Preconditioner):
    """Diagonal of G (exact for L², approximate for Sobolev).

    The diagonal is estimated from the pre-built delta_O, Grad_x_O, F tensors
    that are injected at update time via a helper closure.
    """

    def __init__(self) -> None:
        self._diag: Optional[torch.Tensor] = None

    def set_diag(self, diag: torch.Tensor) -> None:
        self._diag = diag.detach().clone()

    def update(
        self,
        mvp_fn: Callable[[torch.Tensor], torch.Tensor],
        dim: int,
        damping: float,
        device=None,
        dtype=None,
    ) -> None:
        pass

    def apply(self, v: torch.Tensor) -> torch.Tensor:
        if self._diag is None:
            return v
        return v / self._diag
