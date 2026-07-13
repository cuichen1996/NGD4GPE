"""EpochMetrics dataclass — every field logged to metrics.jsonl."""
from __future__ import annotations

import dataclasses
from typing import Optional


@dataclasses.dataclass
class EpochMetrics:
    # Core
    epoch: int
    energy: float
    eigenvalue: float         # chemical potential μ
    local_variance: float     # Var[μ_L]

    # Timing
    wall_clock: float
    step_time: float

    # Reference comparison
    eps_E: Optional[float] = None
    eps_mu: Optional[float] = None
    eps_rho: Optional[float] = None

    # Optimiser internals
    step_norm: float = 0.0
    grad_norm: float = 0.0
    pcg_iters: int = 0
    damping: float = 0.0
    learning_rate: float = 0.0

    cos_update: Optional[float] = None

    # High-dimensional
    virial_ratio: Optional[float] = None

    # MCMC
    accept_rate: Optional[float] = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
