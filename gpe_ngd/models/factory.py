"""Build a model from a ModelConfig."""
from __future__ import annotations

from .log_wavefunction import LogWaveFunction


def build_model(cfg, dim: int) -> LogWaveFunction:
    ff = cfg.fourier_features
    # No fourier_features block ⇒ disable Fourier features (embed_dim=0 yields an
    # empty projection, so the MLP sees only the raw coordinates).
    embed_dim = ff.embed_dim if ff is not None else 0
    fourier_scale = ff.scale if ff is not None else 1.0
    fourier_trainable = ff.trainable if ff is not None else False
    return LogWaveFunction(
        dim=dim,
        hidden_dim=cfg.hidden_dim,
        depth=cfg.depth,
        activation=cfg.activation,
        embed_dim=embed_dim,
        fourier_scale=fourier_scale,
        fourier_trainable=fourier_trainable,
    )
