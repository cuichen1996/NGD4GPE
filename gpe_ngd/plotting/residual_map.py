"""Spatial residual map |Hψ̂ - μψ̂|(x) for 2-D experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

from .style import set_plot_style


def plot_residual_map(
    model: nn.Module,
    Z: torch.Tensor,
    potential_fn,
    mu: float,
    beta: float,
    domain_half: float,
    output_path: Optional[Path] = None,
    resolution: int = 100,
) -> Path:
    """Draw |Hψ̂ - μψ̂| heatmap with density contours (2-D only)."""
    set_plot_style()
    device = next(model.parameters()).device
    L = domain_half
    lin = torch.linspace(-L, L, resolution, device=device)
    X, Y = torch.meshgrid(lin, lin, indexing="ij")
    pts = torch.stack([X.flatten(), Y.flatten()], dim=1).requires_grad_(True)

    log_u = model(pts)
    grads = torch.autograd.grad(log_u.sum(), pts, create_graph=True)[0]
    F_sq = (grads ** 2).sum(dim=1)
    laplacian = torch.zeros_like(log_u)
    for i in range(2):
        laplacian += torch.autograd.grad(grads[:, i].sum(), pts, create_graph=True)[0][:, i]
    kinetic = -0.5 * (laplacian + F_sq)
    V = potential_fn(pts)
    u_sq = torch.exp(2.0 * log_u)
    rho = (beta / Z) * u_sq
    mu_L = kinetic + V + rho

    # |Hψ̂ - μψ̂| = |μ_L - μ| * |ψ̂|  (in L² sense)
    residual = torch.abs(mu_L - mu).detach().cpu().numpy().reshape(resolution, resolution)
    density = (u_sq / Z).detach().cpu().numpy().reshape(resolution, resolution)

    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    extent = [-L, L, -L, L]
    im = ax.imshow(residual.T, extent=extent, origin="lower", cmap="hot")
    ax.contour(
        X.cpu().numpy(), Y.cpu().numpy(), density.T,
        levels=6, colors="cyan", linewidths=0.6, alpha=0.7
    )
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(im, cax=cax)
    ax.set_title(r"$|H\hat\psi - \mu\hat\psi|$", fontsize=11)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")

    out = output_path or Path("residual_map.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
