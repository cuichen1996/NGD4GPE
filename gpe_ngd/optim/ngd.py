"""NGD optimiser: builds Gram MVP, updates preconditioner, calls PCG."""
from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn

from ..autodiff import get_score_batched, get_K_batched
from ..metrics.base import MetricMVP
from ..preconditioners.base import Preconditioner
from ..preconditioners.jacobi import JacobiPreconditioner
from ..preconditioners.block_jacobi import BlockJacobiPreconditioner
from ..preconditioners.nystrom import NystromPreconditioner
from ..solvers.pcg import pcg_solve


class NGDOptimizer:
    """Natural Gradient Descent step with a lazily refreshed preconditioner.

    Implements the update:
        (G + λI) Δθ = −∇E  (+SPRING momentum term)
    solved via PCG with Nyström / Jacobi / Block-Jacobi preconditioner.

    Explicit mode materialises J and K, hybrid implicit materialises J only,
    and fully implicit materialises neither. The metric advertises these
    requirements through ``requires_J`` and ``requires_K``.
    """

    def __init__(
        self,
        model: nn.Module,
        metric: MetricMVP,
        preconditioner: Preconditioner,
        update_freq: int = 10,
        spring_momentum: float = 0.0,
        grad_clip: float = 0.5,
        max_iter: int = 10,
        tol: float = 1e-6,
        jacobian_batch_size: int = 200,
    ) -> None:
        self._model = model
        self._metric = metric
        self._precond = preconditioner
        self._update_freq = update_freq
        self._momentum = spring_momentum
        self._grad_clip = grad_clip
        self._max_iter = max_iter
        self._tol = tol
        self._jac_bs = jacobian_batch_size

        self._step: int = 0
        self._velocity: Optional[torch.Tensor] = None
        self._prev_delta: Optional[torch.Tensor] = None   # for cos_update logging

    @torch.no_grad()
    def compute_step(
        self,
        x: torch.Tensor,          # (N, D) MCMC samples
        F: torch.Tensor,          # (N, D) drift force (detached)
        W: torch.Tensor,          # (N,) energy density (detached)
        grad_E: torch.Tensor,     # (P,) standard gradient
        damping: float,
    ) -> dict:
        """Return the NGD direction and solver diagnostics."""
        model = self._model
        params = dict(model.named_parameters())

        # --- Score matrix J (explicit and hybrid implicit only) ---
        if self._metric.requires_J:
            O_k = get_score_batched(model, params, x, self._jac_bs)
            delta_O = O_k - O_k.mean(dim=0, keepdim=True)
            P = delta_O.shape[1]
        else:
            # Fully implicit mode must not call get_score_batched.
            O_k = None
            delta_O = None
            P = sum(parameter.numel() for parameter in params.values())

        # --- Mixed derivative tensor (Method A only) ---
        K = (
            get_K_batched(model, params, x, self._jac_bs)
            if self._metric.requires_K
            else None
        )

        # --- Implicit-metric context (SobolevImplicitMVP needs positions) ---
        if hasattr(self._metric, "prepare"):
            self._metric.prepare(x, params)

        # --- MVP ---
        mvp_base = self._metric.build(
            delta_O,
            K if self._metric.requires_K else None,
            F if self._metric.requires_F else None,
            W if self._metric.requires_W else None,
        )

        def mvp_damped(v: torch.Tensor) -> torch.Tensor:
            return mvp_base(v) + damping * v

        # --- Preconditioner update ---
        should_update = (self._step % self._update_freq == 0)
        if should_update:
            if isinstance(self._precond, JacobiPreconditioner):
                if delta_O is None:
                    raise ValueError(
                        "fully_implicit currently requires the Nyström preconditioner; "
                        "Jacobi construction needs an explicit score matrix J."
                    )
                diag = self._build_jacobi_diag(delta_O, K, F, W, damping)
                self._precond.set_diag(diag)
            elif isinstance(self._precond, BlockJacobiPreconditioner):
                if delta_O is None:
                    raise ValueError(
                        "fully_implicit currently requires the Nyström preconditioner; "
                        "block-Jacobi construction needs an explicit score matrix J."
                    )
                solvers, indices = self._build_block_jacobi(delta_O, K, F, W, damping, model)
                self._precond.set_blocks(solvers, indices)
            else:
                self._precond.update(
                    mvp_base, P, damping, device=x.device, dtype=x.dtype
                )

        # --- PCG RHS with SPRING ---
        g_flat = grad_E.detach().view(-1)
        rhs = -g_flat
        if self._velocity is not None and self._momentum > 0:
            rhs = rhs + damping * self._momentum * self._velocity

        # --- Solve ---
        delta, n_iters = pcg_solve(
            mvp_damped, rhs, self._precond.apply,
            max_iter=self._max_iter, tol=self._tol,
        )

        # --- Gradient clip ---
        norm_delta = torch.norm(delta)
        if self._grad_clip > 0 and norm_delta > self._grad_clip:
            delta = self._grad_clip * delta / norm_delta

        # --- Update angle ---
        cos_upd = None
        if self._prev_delta is not None:
            cos_upd = float(
                torch.dot(delta, self._prev_delta) /
                (torch.norm(delta) * torch.norm(self._prev_delta) + 1e-30)
            )
        self._prev_delta = delta.detach().clone()
        self._velocity = delta.detach().clone()

        # --- Cleanup ---
        del O_k, delta_O

        self._step += 1
        return {
            "delta": delta,
            "pcg_iters": n_iters,
            "cos_update": cos_upd,
            "grad_norm": float(torch.norm(g_flat)),
            "step_norm": float(torch.norm(delta)),
        }

    def apply_delta(self, delta: torch.Tensor, lr: float) -> None:
        update = lr * delta
        idx = 0
        with torch.no_grad():
            for p in self._model.parameters():
                n = p.numel()
                p.data.add_(update[idx : idx + n].view(p.shape))
                idx += n

    # ------------------------------------------------------------------
    # Helpers for Jacobi / Block-Jacobi diagonal construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_jacobi_diag(
        delta_O, K, F, W, damping
    ) -> torch.Tensor:
        N = delta_O.shape[0]
        if W is not None:
            diag = (delta_O ** 2 * W.unsqueeze(1)).mean(dim=0)
        else:
            diag = (delta_O ** 2).mean(dim=0)
        if K is not None:
            diag = diag + 0.5 * (K ** 2).sum(dim=2).mean(dim=0)
        if K is not None and F is not None:
            F_dot_K = torch.einsum("nd,npd->np", F, K)
            diag = diag + (F_dot_K * delta_O).mean(dim=0)
        diag = diag + damping + 1e-4
        return diag

    @staticmethod
    def _build_block_jacobi(delta_O, K, F, W, damping, model):
        N = delta_O.shape[0]
        indices: list[tuple[int, int]] = []
        idx = 0
        for p in model.parameters():
            indices.append((idx, idx + p.numel()))
            idx += p.numel()

        solvers = []
        W_v = W.unsqueeze(1) if W is not None else None
        for s, e in indices:
            dO_s = delta_O[:, s:e]
            G = (dO_s.T @ (W_v * dO_s if W_v is not None else dO_s)) / N
            if K is not None:
                K_s = K[:, s:e, :]
                G = G + 0.5 * torch.einsum("nbd,ncd->bc", K_s, K_s) / N
                if F is not None:
                    H = torch.einsum("nd,nbd->nb", F, K_s)
                    t3 = (H.T @ dO_s) / N
                    G = G + 0.5 * (t3 + t3.T)
            G.diagonal().add_(damping + 1e-4)
            try:
                L = torch.linalg.cholesky(G)
                L_frozen = L.detach().clone()
                solvers.append(
                    lambda v, L_ref=L_frozen:
                    torch.cholesky_solve(v.unsqueeze(1), L_ref).squeeze(1)
                )
            except RuntimeError:
                D = G.diagonal().detach().clone()
                solvers.append(lambda v, D_ref=D: v / D_ref)
        return solvers, indices
