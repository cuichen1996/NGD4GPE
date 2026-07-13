"""H¹ metric: G^{H¹} = G^{L²} weighted by (1 + ½|F|²).

W_i = 1 + 0.5 * ||F_i||²,  then G^{H¹} = (1/N) δO^T diag(W) δO.
This is a lightweight alternative between L² and the full Sobolev a_ψ metric.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch

from .base import MetricMVP


class H1MVP(MetricMVP):
    """H¹ Gram matrix — Fisher weighted by local kinetic energy proxy."""

    @property
    def requires_J(self) -> bool:
        return True

    @property
    def requires_K(self) -> bool:
        return False  # only needs F for the weight

    @property
    def requires_F(self) -> bool:
        return True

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
        assert delta_O is not None and F is not None
        dO = delta_O
        weight = 1.0 + 0.5 * (F ** 2).sum(dim=1)   # (N,)
        N = dO.shape[0]

        def mvp(v: torch.Tensor) -> torch.Tensor:
            v_O = dO @ v
            if v.ndim == 2:
                return (dO.T @ (weight.unsqueeze(1) * v_O)) / N
            return (dO.T @ (weight * v_O)) / N

        return mvp
