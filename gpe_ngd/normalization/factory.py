from __future__ import annotations

from .grid import GridNormalization
from .adis import ADISNormalization
from .base import NormalizationEstimator


def build_normalizer(cfg, dim: int, domain_half: float) -> NormalizationEstimator:
    t = cfg.type.lower()
    if t == "grid":
        return GridNormalization(dim, domain_half, cfg.grid_resolution)
    if t == "adis":
        return ADISNormalization(dim, domain_half, cfg.n_samples, cfg.alpha)
    raise ValueError(f"Unknown normalizer type: {cfg.type!r}")
