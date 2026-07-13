"""Abstract Gram matrix MVP interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional
import torch


class MetricMVP(ABC):
    """Matrix-free Gram matrix-vector product for a given Riemannian metric.

    Subclasses implement the metric G used in the NGD normal equation
        (G + λI) Δθ = −∇E.
    """

    @abstractmethod
    def build(
        self,
        delta_O: Optional[torch.Tensor],    # (N, P) centred scores or None
        grad_x_O: Optional[torch.Tensor],   # (N, P, D) or None
        F: Optional[torch.Tensor],          # (N, D) drift force or None
        W: Optional[torch.Tensor],          # (N,) energy density or None
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return mvp(v) -> Gv.  v may be (P,) or (P, R) (batch columns)."""
        ...

    @property
    @abstractmethod
    def requires_K(self) -> bool:
        """Whether the caller must materialise K in R^{N x P x D}."""
        ...

    @property
    @abstractmethod
    def requires_J(self) -> bool:
        """Whether the caller must materialise the score matrix J."""
        ...

    @property
    @abstractmethod
    def requires_F(self) -> bool: ...

    @property
    @abstractmethod
    def requires_W(self) -> bool: ...
