"""Main VMC training loop."""
from __future__ import annotations

import copy
import math
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from ..evaluation.metrics import EpochMetrics
from ..evaluation.reference import ReferenceEvaluator
from ..evaluation.virial import virial_ratio as _virial
from ..normalization.base import NormalizationEstimator
from ..optim.ngd import NGDOptimizer
from ..optim.schedules import AdaptiveTauSchedule
from ..potentials.base import Potential
from ..sampling.mcmc import Sampler
from ..utils.timing import RunTimer


class Trainer:
    """Orchestrate sampling, pre-update evaluation, and parameter updates."""

    def __init__(
        self,
        model: nn.Module,
        potential: Potential,
        sampler: Sampler,
        normalizer: NormalizationEstimator,
        optimizer: Union[NGDOptimizer, torch.optim.Optimizer],
        tau_schedule: Optional[AdaptiveTauSchedule],
        damping_schedule,
        optimizer_method: str = "ngd",
        grad_clip: float = 0.5,
        reference: Optional[ReferenceEvaluator] = None,
        callbacks: Sequence = (),
        dim: int = 2,
        domain_half: float = 8.0,
        beta: float = 0.0,
        n_walkers: int = 4000,
        burn_in: int = 100,
        steps_per_epoch: int = 10,
        selection_start_epoch: int = 11,
        use_hutchinson: bool = False,
        ref_eval_freq: int = 10,
    ) -> None:
        self.model = model
        self.potential = potential
        self.sampler = sampler
        self.normalizer = normalizer
        self.optimizer = optimizer
        self.tau_sched = tau_schedule
        self.damp_sched = damping_schedule
        self.optimizer_method = optimizer_method.lower()
        if self.optimizer_method not in {"ngd", "adam"}:
            raise ValueError(
                f"Unsupported optimizer method {optimizer_method!r}; "
                "expected 'ngd' or 'adam'."
            )
        self._grad_clip = grad_clip
        self.reference = reference
        self.callbacks = list(callbacks)
        self.dim = dim
        self.L = domain_half
        self.beta = beta
        self.use_hutchinson = use_hutchinson
        self.steps_per_epoch = steps_per_epoch
        self._selection_start_epoch = selection_start_epoch
        self._burn_in = burn_in
        self._ref_eval_freq = ref_eval_freq

        device = next(model.parameters()).device
        self._x = torch.randn(n_walkers, dim, device=device)

        self._best_res = float("inf")
        self._best_state: Optional[dict] = None
        self._best_epoch: int = -1
        self._best_virial: Optional[float] = None
        self._best_metrics: Optional[EpochMetrics] = None
        self._best_walkers: Optional[torch.Tensor] = None
        self._best_adis_samples: Optional[torch.Tensor] = None

        self._timer = RunTimer()
        self._epoch: int = 0
        self._acc_rate: float = 0.0
        self._prev_adam_delta: Optional[torch.Tensor] = None

    def fit(self, n_epochs: int):
        """Yield one :class:`EpochMetrics` record after each epoch."""
        self._x = self.sampler.burn_in(self.model, self._x, self._burn_in)

        for ep in range(n_epochs):
            with self._timer:
                metrics = self._step_epoch(ep)

            metrics.wall_clock = self._timer.total_time
            metrics.step_time = self._timer.step_time

            # _step_epoch freezes the matching pre-update state.  Timing is
            # only known here, so complete its metric snapshot now.
            if self._best_epoch == ep:
                self._best_metrics = copy.deepcopy(metrics)

            for callback in self.callbacks:
                callback.on_epoch_end(ep, metrics, self)

            self._epoch += 1
            yield metrics

    def restore_best(self) -> None:
        if self._best_state is not None:
            self.model.load_state_dict(self._best_state)

    @property
    def best_metrics(self) -> Optional[EpochMetrics]:
        return copy.deepcopy(self._best_metrics)

    @property
    def final_walkers(self) -> torch.Tensor:
        """Return walkers matching the selected best pre-update state."""
        source = self._best_walkers if self._best_walkers is not None else self._x
        return source.detach().cpu().clone()

    @property
    def final_adis_samples(self) -> Optional[torch.Tensor]:
        if self._best_adis_samples is None:
            return None
        return self._best_adis_samples.detach().cpu().clone()

    def _step_epoch(self, ep: int) -> EpochMetrics:
        # All physical metrics describe the model before this epoch's update.
        Z = self.normalizer.estimate(self.model, walkers=self._x)
        self._x, self._acc_rate = self.sampler.step(
            self.model, self._x, self.steps_per_epoch
        )
        E_L, mu_L, F, W, log_u = self._compute_local(Z)

        interaction = 0.5 * (self.beta / Z) * torch.exp(
            2.0 * log_u.detach()
        ).mean()
        energy = float(E_L.mean()) + float(interaction)
        eig_val = float(mu_L.mean())
        res_val = float(torch.var(mu_L))

        eps_E = eps_mu = eps_rho = None
        if self.reference is not None and self.reference.available:
            eps_E = self.reference.eps_E(energy)
            eps_mu = self.reference.eps_mu(eig_val)
            if ep % self._ref_eval_freq == 0:
                eps_rho = self.reference.eps_rho(self.model, Z)

        virial = None
        if self.dim >= 4:
            potential_mean = float(self.potential(self._x).mean())
            kinetic_mean = float(E_L.mean()) - potential_mean
            virial = _virial(
                kinetic_mean,
                potential_mean,
                float(interaction),
                self.dim,
            )

        # Freeze the exact model and samples to which the metrics belong.
        # Production runs select checkpoints after the configured warm-up
        # epochs; shorter diagnostic runs retain their best available state.
        is_best = math.isfinite(res_val) and (
            ep == self._selection_start_epoch or res_val < self._best_res
        )
        if is_best:
            self._best_res = res_val
            self._best_state = copy.deepcopy(self.model.state_dict())
            self._best_epoch = ep
            self._best_virial = virial
            self._best_walkers = self._x.detach().clone()
            adis_samples = getattr(self.normalizer, "last_samples", None)
            self._best_adis_samples = (
                adis_samples.detach().clone() if adis_samples is not None else None
            )

        grad_E = self._compute_grad(mu_L, log_u)
        if self.optimizer_method == "adam":
            diagnostics = self._apply_adam_step(grad_E)
            learning_rate = diagnostics.pop("learning_rate")
            damping = 0.0
        else:
            diagnostics = self._apply_ngd_step(grad_E, F, W, res_val)
            learning_rate = diagnostics.pop("learning_rate")
            damping = diagnostics.pop("damping")

        return EpochMetrics(
            epoch=ep,
            energy=energy,
            eigenvalue=eig_val,
            local_variance=res_val,
            wall_clock=0.0,
            step_time=0.0,
            eps_E=eps_E,
            eps_mu=eps_mu,
            eps_rho=eps_rho,
            step_norm=diagnostics["step_norm"],
            grad_norm=diagnostics["grad_norm"],
            pcg_iters=diagnostics["pcg_iters"],
            damping=damping,
            learning_rate=learning_rate,
            cos_update=diagnostics["cos_update"],
            virial_ratio=virial,
            accept_rate=self._acc_rate,
        )

    def _apply_adam_step(self, grad_E: torch.Tensor) -> dict:
        if not isinstance(self.optimizer, torch.optim.Optimizer):
            raise TypeError("Adam training requires torch.optim.Optimizer.")

        parameters = [p for p in self.model.parameters() if p.requires_grad]
        if self._grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(parameters, self._grad_clip)
        before = torch.cat([p.detach().reshape(-1) for p in parameters])
        self.optimizer.step()
        after = torch.cat([p.detach().reshape(-1) for p in parameters])
        delta = after - before

        cosine = None
        if self._prev_adam_delta is not None:
            cosine = float(
                torch.dot(delta, self._prev_adam_delta)
                / (
                    torch.norm(delta) * torch.norm(self._prev_adam_delta)
                    + 1e-30
                )
            )
        self._prev_adam_delta = delta.detach().clone()
        return {
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "pcg_iters": 0,
            "cos_update": cosine,
            "grad_norm": float(torch.norm(grad_E)),
            "step_norm": float(torch.norm(delta)),
        }

    def _apply_ngd_step(
        self,
        grad_E: torch.Tensor,
        F: torch.Tensor,
        W: torch.Tensor,
        residual: float,
    ) -> dict:
        if not isinstance(self.optimizer, NGDOptimizer):
            raise TypeError("NGD training requires NGDOptimizer.")
        if self.tau_sched is None or self.damp_sched is None:
            raise RuntimeError("NGD training requires tau and damping schedules.")

        self.tau_sched.update(residual)
        learning_rate = self.tau_sched.lr()
        damping = self.damp_sched.damping(self.tau_sched.avg_res)
        result = self.optimizer.compute_step(
            self._x, F, W, grad_E, damping
        )
        self.optimizer.apply_delta(result["delta"], learning_rate)
        result["learning_rate"] = learning_rate
        result["damping"] = damping
        return result

    def _compute_local(self, Z: torch.Tensor):
        x = self._x.detach().requires_grad_(True)
        log_u = self.model(x)

        grads = torch.autograd.grad(log_u.sum(), x, create_graph=True)[0]
        F = grads
        F_sq = (F ** 2).sum(dim=1)

        if self.use_hutchinson:
            eps = torch.randint_like(x, high=2) * 2 - 1
            grad_proj = (grads * eps).sum(dim=1)
            hvp = torch.autograd.grad(
                grad_proj.sum(),
                x,
                create_graph=False,
                retain_graph=True,
            )[0]
            laplacian = (hvp * eps).sum(dim=1)
        else:
            laplacian = torch.zeros_like(log_u)
            for i in range(self.dim):
                gi = grads[:, i]
                laplacian += torch.autograd.grad(
                    gi.sum(),
                    x,
                    create_graph=False,
                    retain_graph=True,
                )[0][:, i]

        kinetic = -0.5 * (laplacian + F_sq)
        potential = self.potential(x)
        E_L = kinetic + potential

        u_sq = torch.exp(2.0 * log_u)
        rho = (self.beta / Z) * u_sq
        mu_L = E_L + rho
        W = (potential + rho + 0.5 * F_sq).detach()
        return E_L.detach(), mu_L.detach(), F.detach(), W, log_u

    def _compute_grad(
        self, mu_L: torch.Tensor, log_u: torch.Tensor
    ) -> torch.Tensor:
        loss = (2.0 * (mu_L - mu_L.mean()).detach() * log_u).mean()
        self.model.zero_grad()
        loss.backward()
        gradients = []
        for parameter in self.model.parameters():
            gradient = (
                parameter.grad
                if parameter.grad is not None
                else torch.zeros_like(parameter)
            )
            gradients.append(gradient.reshape(-1))
        return torch.cat(gradients).detach()
