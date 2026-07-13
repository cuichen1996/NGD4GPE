"""LogWaveFunction MLP with Gaussian base ansatz and Fourier feature skip."""
from __future__ import annotations

import torch
import torch.nn as nn

from .fourier_features import GaussianFourierProjection

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "relu": nn.ReLU,
}


class LogWaveFunction(nn.Module):
    """log|ψ(x)| = log_gaussian(x; A) + MLP(x, fourier(x)).

    The Gaussian base ansatz log_gaussian = -½ ||Ax||² is physically motivated
    (exact ground state for harmonic trap). The MLP learns the correction.

    The trainable lower-triangular matrix A_tril lets the network capture
    the rotational geometry of coupled traps (important for high-d).
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 50,
        depth: int = 5,
        activation: str = "tanh",
        embed_dim: int = 32,
        fourier_scale: float = 1.5,
        fourier_trainable: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        act_cls = _ACTIVATIONS.get(activation.lower(), nn.Tanh)

        self.fourier_embed = GaussianFourierProjection(
            dim, embed_dim, fourier_scale, fourier_trainable
        )

        in_dim = dim + embed_dim
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), act_cls()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), act_cls()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

        # Zero-init last layer so initial output is purely Gaussian
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

        self.A_tril = nn.Parameter(torch.eye(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.fourier_embed(x)
        net_in = torch.cat([x, features], dim=-1)
        nn_out = self.net(net_in).squeeze(-1)

        A = torch.tril(self.A_tril)
        Ax = x @ A
        log_gaussian = -0.5 * (Ax ** 2).sum(dim=1)

        return log_gaussian + nn_out
