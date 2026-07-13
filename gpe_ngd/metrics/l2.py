"""L² (Fisher / Stochastic Reconfiguration) metric MVP.

G^{L²} v = (1/N) δO^T δO v.

This is the standard SR matrix used in quantum chemistry VMC.
It requires only the score O_k, not the mixed derivative K.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch

from .base import MetricMVP


def _l2_mvp_impl(v: torch.Tensor, delta_O: torch.Tensor) -> torch.Tensor:
    """Standard Fisher / SR Gram MVP: (1/N) δO^T δO v."""
    N = delta_O.shape[0]
    return (delta_O.T @ (delta_O @ v)) / N


class L2MVP(MetricMVP):
    """Standard Fisher information / SR Gram matrix."""

    @property
    def requires_J(self) -> bool:
        return True

    @property
    def requires_K(self) -> bool:
        return False

    @property
    def requires_F(self) -> bool:
        return False

    @property
    def requires_W(self) -> bool:
        return False

    def build(
        self,
        delta_O: Optional[torch.Tensor],
        grad_x_O: Optional[torch.Tensor] = None,
        F: Optional[torch.Tensor] = None,
        W: Optional[torch.Tensor] = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        assert delta_O is not None

        def mvp(v: torch.Tensor) -> torch.Tensor:
            return _l2_mvp_impl(v, delta_O)

        return mvp
