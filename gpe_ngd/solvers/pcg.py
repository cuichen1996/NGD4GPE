"""Preconditioned Conjugate Gradient solver for (G + λI) x = b.

Returns (x, n_iters) so the trainer can log how many PCG iterations were used.
With return_lanczos=True, also returns the Lanczos scalars (alphas, betas) so
callers can estimate the condition number of the preconditioned operator.
"""
from __future__ import annotations

from typing import Callable, Optional, Union
import torch


def pcg_solve(
    mvp_fn: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    precond_fn: Callable[[torch.Tensor], torch.Tensor],
    max_iter: int = 20,
    tol: float = 1e-3,
    x0: Optional[torch.Tensor] = None,
    return_lanczos: bool = False,
) -> Union[tuple[torch.Tensor, int], tuple[torch.Tensor, int, list[float], list[float]]]:
    """Solve mvp_fn(x) = b with preconditioned CG.

    Returns:
        x:        approximate solution
        n_iters:  number of CG iterations taken
        alphas:   (only if return_lanczos=True) CG step-size scalars α_k
        betas:    (only if return_lanczos=True) CG update scalars β_k
    The Lanczos scalars are returned without modifying the algorithm; they are
    a free by-product of CG and can be used to estimate κ(M^{-1}G).
    """
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - mvp_fn(x)
    z = precond_fn(r)
    p = z.clone()
    rs_old = torch.dot(r, z)

    n_iters = 0
    b_norm = torch.norm(b).clamp(min=1e-30)
    _alphas: list[float] = []
    _betas: list[float] = []
    for i in range(max_iter):
        Ap = mvp_fn(p)
        denom = torch.dot(p, Ap)
        if abs(denom.item()) < 1e-30:
            break
        alpha = rs_old / (denom + 1e-12)
        if return_lanczos:
            _alphas.append(float(alpha.item()))
        x = x + alpha * p
        r = r - alpha * Ap
        n_iters = i + 1
        if torch.norm(r) < tol * b_norm:
            break
        z = precond_fn(r)
        rs_new = torch.dot(r, z)
        beta = rs_new / (rs_old + 1e-12)
        if return_lanczos:
            _betas.append(float(beta.item()))
        p = z + beta * p
        rs_old = rs_new

    if return_lanczos:
        return x, n_iters, _alphas, _betas
    return x, n_iters
