"""Batched Jacobian and mixed-derivative computation via vmap + jacrev/jacfwd."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.func import functional_call, jacfwd, jacrev, vmap


def get_score_batched(
    model: nn.Module,
    params_dict: dict,
    x: torch.Tensor,
    batch_size: int = 200,
) -> torch.Tensor:
    """Compute O_k = ∂ log|ψ|/∂θ  (N, P).  Skips the expensive mixed derivative."""
    N = x.shape[0]
    p_vals = list(params_dict.values())
    keys = list(params_dict.keys())

    def func(p, xi):
        pd = {k: v for k, v in zip(keys, p)}
        return functional_call(model, pd, xi.unsqueeze(0)).squeeze(0)

    jac_fn = jacrev(func, argnums=0)
    vmap_fn = vmap(jac_fn, in_dims=(None, 0))

    rows: list[torch.Tensor] = []
    for i in range(0, N, batch_size):
        xb = x[i : i + batch_size]
        tup = vmap_fn(p_vals, xb)
        row = torch.cat([t.reshape(xb.shape[0], -1) for t in tup], dim=1)
        rows.append(row.detach())
        del tup, row
    return torch.cat(rows, dim=0)


def get_K_batched(
    model: nn.Module,
    params_dict: dict,
    x: torch.Tensor,
    batch_size: int = 200,
) -> torch.Tensor:
    """K = ∂O/∂x  (N, P, D). Uses jacfwd(jacrev) (2nd-order); no score computation."""
    p_vals = list(params_dict.values())
    keys = list(params_dict.keys())
    N = x.shape[0]

    def func(p, xi):
        pd = {k: v for k, v in zip(keys, p)}
        return functional_call(model, pd, xi.unsqueeze(0)).squeeze(0)

    vmap_mixed = vmap(jacfwd(jacrev(func, argnums=0), argnums=1), in_dims=(None, 0))

    K_list: list[torch.Tensor] = []
    for i in range(0, N, batch_size):
        xb = x[i : i + batch_size]
        B = xb.shape[0]
        tup_K = vmap_mixed(p_vals, xb)
        K_b = torch.cat([g.flatten(start_dim=1, end_dim=-2) for g in tup_K], dim=1).detach()
        K_list.append(K_b)
        del tup_K, K_b
    return torch.cat(K_list, dim=0)


def get_jacobian_batched(
    model: nn.Module,
    params_dict: dict,
    x: torch.Tensor,
    batch_size: int = 200,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute O_k (N,P) and K = ∂O/∂x (N,P,D) in memory-efficient batches.

    Used by SobolevMVP.  Returns (O_k, Grad_x_O).
    """
    N, D = x.shape[0], x.shape[1]
    p_vals = list(params_dict.values())
    keys = list(params_dict.keys())

    def func(p, xi):
        pd = {k: v for k, v in zip(keys, p)}
        return functional_call(model, pd, xi.unsqueeze(0)).squeeze(0)

    jac_fn = jacrev(func, argnums=0)
    mixed_fn = jacfwd(jac_fn, argnums=1)
    vmap_score = vmap(jac_fn, in_dims=(None, 0))
    vmap_mixed = vmap(mixed_fn, in_dims=(None, 0))

    O_list: list[torch.Tensor] = []
    K_list: list[torch.Tensor] = []
    for i in range(0, N, batch_size):
        xb = x[i : i + batch_size]
        B = xb.shape[0]

        tup_O = vmap_score(p_vals, xb)
        O_b = torch.cat([t.reshape(B, -1) for t in tup_O], dim=1).detach()
        O_list.append(O_b)

        tup_K = vmap_mixed(p_vals, xb)
        K_parts = [g.flatten(start_dim=1, end_dim=-2) for g in tup_K]
        K_b = torch.cat(K_parts, dim=1).detach()   # (B, P, D)
        K_list.append(K_b)

        del tup_O, O_b, tup_K, K_parts, K_b

    return torch.cat(O_list, dim=0), torch.cat(K_list, dim=0)
