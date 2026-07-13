"""MCMC samplers: Metropolis-Hastings, MALA, HMC."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class Sampler(ABC):
    """Abstract MCMC sampler that updates walker positions x ~ |ψ|²."""

    def __init__(self, domain_half: float) -> None:
        self._L = domain_half

    @abstractmethod
    def step(
        self,
        model: nn.Module,
        x: torch.Tensor,
        n_steps: int,
    ) -> tuple[torch.Tensor, float]:
        """Return updated positions and acceptance rate."""
        ...

    def burn_in(self, model: nn.Module, x: torch.Tensor, n_steps: int) -> torch.Tensor:
        x, _ = self.step(model, x, n_steps)
        return x


class MetropolisHastings(Sampler):
    """Standard Metropolis-Hastings with isotropic Gaussian proposal."""

    def __init__(self, domain_half: float, step_size: float = 0.5) -> None:
        super().__init__(domain_half)
        self.step_size = step_size

    def step(
        self,
        model: nn.Module,
        x: torch.Tensor,
        n_steps: int = 10,
    ) -> tuple[torch.Tensor, float]:
        L = self._L
        model.eval()
        accept_total = 0
        with torch.no_grad():
            log_p = 2.0 * model(x)
            for _ in range(n_steps):
                x_new = x + torch.randn_like(x) * self.step_size
                in_domain = torch.all((x_new > -L) & (x_new < L), dim=1)
                log_p_new = torch.full_like(log_p, -float("inf"))
                if in_domain.any():
                    log_p_new[in_domain] = 2.0 * model(x_new[in_domain])
                alpha = torch.exp((log_p_new - log_p).clamp(max=0.0))
                mask = torch.rand_like(alpha) < alpha
                x = torch.where(mask.unsqueeze(1), x_new, x)
                log_p = torch.where(mask, log_p_new, log_p)
                accept_total += mask.float().mean().item()
        model.train()
        return x.detach(), accept_total / n_steps


class MALA(Sampler):
    """Metropolis-Adjusted Langevin Algorithm."""

    def __init__(
        self,
        domain_half: float,
        step_size: float = 0.1,
        target_accept: float = 0.55,
        adapt_rate: float = 0.1,
    ) -> None:
        super().__init__(domain_half)
        self.step_size = step_size
        self.target_accept = target_accept
        self.adapt_rate = adapt_rate

    def _score(self, model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.detach().requires_grad_(True)
        log_psi = model(x)
        grads = torch.autograd.grad(log_psi.sum(), x)[0]
        return log_psi.detach(), grads.detach()

    def step(
        self,
        model: nn.Module,
        x: torch.Tensor,
        n_steps: int = 10,
    ) -> tuple[torch.Tensor, float]:
        L, tau = self._L, self.step_size
        sigma = (2.0 * tau) ** 0.5
        model.eval()
        accept_total = 0.0
        log_psi, drift = self._score(model, x)
        for _ in range(n_steps):
            noise = torch.randn_like(x)
            x_new = x + tau * 2.0 * drift + sigma * noise
            in_domain = torch.all((x_new > -L) & (x_new < L), dim=1)
            log_psi_new, drift_new = self._score(model, x_new)
            # MALA log-ratio
            def log_q(src, dst, d):
                diff = dst - src - tau * 2.0 * d
                return -0.5 * (diff ** 2).sum(dim=1) / (2.0 * tau)

            log_alpha = (2.0 * log_psi_new + log_q(x_new, x, drift_new)
                         - 2.0 * log_psi - log_q(x, x_new, drift))
            log_alpha[~in_domain] = -float("inf")
            mask = torch.rand(x.shape[0], device=x.device) < torch.exp(log_alpha.clamp(max=0.0))
            x = torch.where(mask.unsqueeze(1), x_new, x)
            log_psi = torch.where(mask, log_psi_new, log_psi)
            drift = torch.where(mask.unsqueeze(1), drift_new, drift)
            ar = mask.float().mean().item()
            accept_total += ar
            # Adaptive step
            if ar < self.target_accept - 0.1:
                self.step_size *= 1.0 - self.adapt_rate
            elif ar > self.target_accept + 0.1:
                self.step_size *= 1.0 + self.adapt_rate
            self.step_size = float(max(1e-4, min(self.step_size, 1.0)))
            tau = self.step_size
            sigma = (2.0 * tau) ** 0.5
        model.train()
        return x.detach(), accept_total / n_steps


class HMC(Sampler):
    """Hamiltonian Monte Carlo with leapfrog integration."""

    def __init__(
        self,
        domain_half: float,
        step_size: float = 0.1,
        leapfrog_steps: int = 10,
        target_accept: float = 0.65,
        adapt_rate: float = 0.1,
    ) -> None:
        super().__init__(domain_half)
        self.step_size = step_size
        self.leapfrog_steps = leapfrog_steps
        self.target_accept = target_accept
        self.adapt_rate = adapt_rate

    def _U_and_grad(
        self, model: nn.Module, q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = q.detach().requires_grad_(True)
        log_psi = model(q)
        U = -2.0 * log_psi
        grads = torch.autograd.grad(U.sum(), q)[0]
        return U.detach(), grads.detach()

    def _leapfrog(
        self, model: nn.Module, q: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = self.step_size
        in_domain = torch.ones(q.shape[0], dtype=torch.bool, device=q.device)
        _, grad_U = self._U_and_grad(model, q)
        p = p - 0.5 * eps * grad_U
        for _ in range(self.leapfrog_steps - 1):
            q = q + eps * p
            in_domain &= torch.all((q > -self._L) & (q < self._L), dim=1)
            _, grad_U = self._U_and_grad(model, q)
            p = p - eps * grad_U
        q = q + eps * p
        in_domain &= torch.all((q > -self._L) & (q < self._L), dim=1)
        _, grad_U = self._U_and_grad(model, q)
        p = p - 0.5 * eps * grad_U
        return q, p, in_domain

    def step(
        self,
        model: nn.Module,
        x: torch.Tensor,
        n_steps: int = 10,
    ) -> tuple[torch.Tensor, float]:
        model.eval()
        accept_total = 0.0
        for _ in range(n_steps):
            p = torch.randn_like(x)
            U_cur, _ = self._U_and_grad(model, x)
            H_cur = U_cur + 0.5 * (p ** 2).sum(dim=1)
            x_new, p_new, in_domain = self._leapfrog(model, x, p)
            U_new, _ = self._U_and_grad(model, x_new)
            H_new = U_new + 0.5 * (p_new ** 2).sum(dim=1)
            alpha = torch.exp((H_cur - H_new).clamp(max=0.0))
            alpha = torch.where(in_domain, alpha, torch.zeros_like(alpha))
            mask = torch.rand(x.shape[0], device=x.device) < alpha
            x = torch.where(mask.unsqueeze(1), x_new, x)
            ar = mask.float().mean().item()
            accept_total += ar
            if ar < self.target_accept - 0.1:
                self.step_size *= 1.0 - self.adapt_rate
            elif ar > self.target_accept + 0.1:
                self.step_size *= 1.0 + self.adapt_rate
            self.step_size = float(max(1e-4, min(self.step_size, 0.5)))
        model.train()
        return x.detach(), accept_total / n_steps


def build_sampler(cfg, domain_half: float) -> Sampler:
    t = cfg.type.lower()
    if t == "metropolis_hastings":
        return MetropolisHastings(domain_half, cfg.step_size)
    if t == "mala":
        return MALA(domain_half, cfg.step_size, cfg.target_accept, cfg.step_adapt_rate)
    if t == "hmc":
        return HMC(domain_half, cfg.step_size, cfg.leapfrog_steps,
                   cfg.target_accept, cfg.step_adapt_rate)
    raise ValueError(f"Unknown sampler type: {cfg.type!r}")
