"""Adaptive Defensive Importance Sampling (ADIS) normalisation estimator.

Used in the 3-D and high-d experiments where a uniform grid is intractable.
The proposal is q = α · N(μ,Σ) + (1-α) · U([-L,L]^D).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.distributions as dist
import torch.nn as nn

from .base import NormalizationEstimator


class ADISNormalization(NormalizationEstimator):
    """Z ≈ (1/M) Σ_i |ψ(x_i)|² / q(x_i)  with defensive mixture proposal."""

    def __init__(
        self,
        dim: int,
        domain_half: float,
        n_samples: int = 20000,
        alpha: float = 0.8,
        cov_inflate: float = 1.3,
    ) -> None:
        self._dim = dim
        self._L = domain_half
        self._M = n_samples
        self._alpha = alpha
        self._inflate = cov_inflate
        self._last_samples: Optional[torch.Tensor] = None

    @property
    def last_samples(self) -> Optional[torch.Tensor]:
        """Most recent importance-sampling points.

        The tensor remains on the sampling device while training so retaining
        it does not force a device synchronisation every epoch.  Callers that
        persist it should detach, clone, and move it to CPU.
        """
        return self._last_samples

    @torch.no_grad()
    def estimate(
        self,
        model: nn.Module,
        walkers: Optional[torch.Tensor] = None,
        return_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        device = next(model.parameters()).device
        D, L, M = self._dim, self._L, self._M
        alpha = self._alpha

        # --- Fit Gaussian from walkers ---
        has_gauss = False
        if walkers is not None and walkers.shape[0] > D + 1:
            mu = walkers.mean(dim=0)
            c = walkers - mu
            cov = (c.T @ c) / (walkers.shape[0] - 1)
            cov = cov * (self._inflate ** 2) + 1e-3 * torch.eye(D, device=device)
            try:
                q_gauss = dist.MultivariateNormal(mu, covariance_matrix=cov)
                has_gauss = True
            except ValueError:
                has_gauss = False
        if not has_gauss:
            alpha = 0.0

        # --- Draw samples from mixture ---
        n_g = int(M * alpha)
        n_u = M - n_g
        parts: list[torch.Tensor] = []
        if n_g > 0 and has_gauss:
            parts.append(q_gauss.sample((n_g,)))
        if n_u > 0:
            parts.append(torch.rand(n_u, D, device=device) * 2 * L - L)
        x_is = torch.cat(parts, dim=0)
        self._last_samples = x_is.detach()

        # --- Mixture log-probability ---
        vol_log = D * math.log(2.0 * L)
        log_prob_u = -vol_log
        if has_gauss and alpha > 0:
            log_pg = q_gauss.log_prob(x_is)
            log_q = torch.logaddexp(
                log_pg + math.log(alpha + 1e-16),
                torch.full_like(log_pg, log_prob_u + math.log(1.0 - alpha + 1e-16)),
            )
        else:
            log_q = torch.full((M,), log_prob_u, device=device)

        # --- Evaluate |ψ|² ---
        was_training = model.training
        model.eval()
        log_u = model(x_is)
        model.train(was_training)
        in_domain = torch.all((x_is > -L) & (x_is < L), dim=1)
        log_u[~in_domain] = -float("inf")

        log_w = 2.0 * log_u - log_q
        log_Z = torch.logsumexp(log_w, dim=0) - math.log(M)
        Z = torch.exp(log_Z).detach()
        if return_weights:
            # Raw IS weights w_i = |ψ(r_i)|²/q(r_i); Z = mean(w)
            return Z, torch.exp(log_w).detach()
        return Z
