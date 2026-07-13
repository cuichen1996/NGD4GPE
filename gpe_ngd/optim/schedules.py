"""Adaptive step and residual-based damping schedules."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..config import DampingScheduleConfig


class AdaptiveTauSchedule:
    """τ(Res) schedule from paper Eq. (5.5).

    τ = factor * max(Res, ε)
    lr = 0.5 + 0.5 * τ / (1 + τ)
    """

    def __init__(self, factor: float = 0.1, min_res: float = 1e-5) -> None:
        self.factor = factor
        self.min_res = min_res
        self._avg_res: Optional[float] = None

    def update(self, res: float, ema_alpha: float = 0.1) -> None:
        if self._avg_res is None:
            self._avg_res = res
        else:
            self._avg_res = (1 - ema_alpha) * self._avg_res + ema_alpha * res

    @property
    def avg_res(self) -> float:
        return self._avg_res if self._avg_res is not None else 1.0

    def lr(self) -> float:
        tau = self.factor * max(self.avg_res, self.min_res)
        eff = tau / (1.0 + tau)
        return 0.5 * eff + 0.5


class ResidualClipDamping:
    """λ_k = clip(c * Res(ψ̂), λ_min, λ_max) — residual-proportional damping."""

    def __init__(self, c: float = 1e-3, min_damping: float = 1e-4, max_damping: float = 1e-3) -> None:
        self.c = c
        self.min_damping = min_damping
        self.max_damping = max_damping

    def damping(self, avg_res: float) -> float:
        lam = self.c * avg_res
        return float(max(self.min_damping, min(self.max_damping, lam)))


def build_damping_schedule(
    cfg: "DampingScheduleConfig",
    preconditioner=None,
):
    """Build the residual-proportional damping used by released runs."""
    del preconditioner
    if cfg.type != "residual_clip":
        raise ValueError(
            "The release supports optimizer.schedule.damping.type='residual_clip' only."
        )
    return ResidualClipDamping(
        c=cfg.c,
        min_damping=cfg.min_val,
        max_damping=cfg.max,
    )
