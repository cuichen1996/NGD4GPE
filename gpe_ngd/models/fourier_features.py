"""Gaussian Fourier Feature Mapping for high-frequency representation."""
from __future__ import annotations

import torch
import torch.nn as nn


class GaussianFourierProjection(nn.Module):
    """x -> [sin(2π Bx), cos(2π Bx)]  (B fixed by default, see paper §4.1)."""

    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 32,
        scale: float = 1.5,
        trainable: bool = False,
    ) -> None:
        super().__init__()
        B = torch.randn(input_dim, embed_dim // 2) * scale
        if trainable:
            self.B = nn.Parameter(B)
        else:
            self.register_buffer("B", B)
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, D) -> (N, embed_dim)
        x_proj = 2.0 * torch.pi * x @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
