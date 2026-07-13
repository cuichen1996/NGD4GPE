"""Anisotropic quadratic potential for high-dimensional experiments.

V(x) = 0.5 * x^T A x  where A is a symmetric positive definite matrix.

Two generation modes controlled by `coupling_kappa`:

  coupling_kappa < 0  (default, -1)
      A = M M^T / ||M M^T||_F * d * scale,  M ~ N(0,1).
      Matches the notebook's  torch.manual_seed(seed); torch.randn(d,d,device=device).
      Condition number is random and can be very large for random Gaussian matrices.

  coupling_kappa > 0
      A = Q diag(λ) Q^T / ||...||_F * d * scale
      where Q is a random orthogonal matrix (from QR of M ~ N(0,1)) and
      λ_i are log-spaced from 1 to coupling_kappa.
      This gives κ(A) = coupling_kappa exactly, regardless of dimension.
"""
from __future__ import annotations

import math
from typing import Union

import torch

from .base import Potential


class AnisotropicQuadraticPotential(Potential):
    """High-d coupled harmonic trap with random coupling matrix A.

    The exact ground-state energy for β=0 is E_0 = ½ Σ_i ω_i
    where ω_i = sqrt(eigval_i(A)).
    """

    def __init__(
        self,
        dim: int,
        coupling_seed: int = 1234,
        coupling_scale: float = 1.0,
        coupling_kappa: float = -1.0,
        device: Union[torch.device, str] = "cpu",
    ) -> None:
        self._dim = dim

        # Save/restore global RNG state so the caller's seeding is not disturbed.
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        torch.manual_seed(coupling_seed)

        if coupling_kappa > 0:
            # Controlled-conditioning mode: Q diag(λ) Q^T with λ log-spaced in [1, κ].
            M = torch.randn(dim, dim, device=device)
            Q, _ = torch.linalg.qr(M)            # random orthogonal matrix
            log_eigs = torch.linspace(0.0, math.log(coupling_kappa), dim, device=device)
            eigs = log_eigs.exp()                 # 1 … coupling_kappa
            A = Q @ torch.diag(eigs) @ Q.T
        else:
            # Random M M^T mode (matches notebook's global-seed approach on the same device).
            M = torch.randn(dim, dim, device=device)
            A = M @ M.T

        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state)

        A = A / torch.norm(A) * dim * coupling_scale
        self.register_A(A)

    def register_A(self, A: torch.Tensor) -> None:
        self._A = A

    def coupling_matrix(self) -> torch.Tensor:
        return self._A

    def exact_energy(self) -> float:
        eigvals = torch.linalg.eigvalsh(self._A).clamp(min=0)
        return 0.5 * eigvals.sqrt().sum().item()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        A = self._A.to(x)
        return 0.5 * (x @ A * x).sum(dim=1)
