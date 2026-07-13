"""Load DFTK reference solutions and compute density errors."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn


class ReferenceEvaluator:
    """Compare a neural-network density to a DFTK reference solution."""

    def __init__(
        self,
        npz_path: Union[str, Path],
        dim: int,
        domain_half: float,
        chunk: int = 8192,
    ) -> None:
        if dim > 3:
            self._available = False
            return
        data = np.load(str(npz_path))
        self._dim = dim
        self._L = domain_half
        self._chunk = chunk

        key_E = "E_ground" if "E_ground" in data else "energy"
        key_mu = "mu_ground" if "mu_ground" in data else "mu"
        self.ref_E: Optional[float] = float(data[key_E]) if key_E in data else None
        self.ref_mu: Optional[float] = float(data[key_mu]) if key_mu in data else None

        self._ref_density: Optional[np.ndarray] = (
            data["density"] if "density" in data else None
        )
        if self._ref_density is not None:
            self._ref_norm = float(np.sqrt(np.sum(self._ref_density ** 2)))
        else:
            self._ref_norm = 1.0
        self._available = True

        self._grid_pts_cpu: Optional[torch.Tensor] = None
        if self._ref_density is not None:
            res = self._ref_density.shape[0]
            lin = torch.linspace(-domain_half, domain_half, res)
            grids = torch.meshgrid(*([lin] * dim), indexing="ij")
            self._grid_pts_cpu = torch.stack(
                [grid.flatten() for grid in grids], dim=1
            )

        self._grid_device_cache: dict = {}

    @property
    def available(self) -> bool:
        return self._available

    @property
    def grid_resolution(self) -> Optional[int]:
        if not self._available or self._ref_density is None:
            return None
        return int(self._ref_density.shape[0])

    def _get_grid(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        if key not in self._grid_device_cache:
            assert self._grid_pts_cpu is not None
            self._grid_device_cache[key] = self._grid_pts_cpu.to(device)
        return self._grid_device_cache[key]

    @torch.no_grad()
    def _evaluate_log_u(self, model: nn.Module) -> Optional[torch.Tensor]:
        if not self._available or self._grid_pts_cpu is None:
            return None
        pts = self._get_grid(next(model.parameters()).device)
        was_training = model.training
        model.eval()
        try:
            parts = []
            for i in range(0, pts.shape[0], self._chunk):
                parts.append(model(pts[i : i + self._chunk]))
            return torch.cat(parts)
        finally:
            model.train(was_training)

    @torch.no_grad()
    def eps_rho(self, model: nn.Module, Z: torch.Tensor) -> Optional[float]:
        """Relative L2 density error using a supplied normalisation estimate."""
        if not self._available or self._ref_density is None:
            return None
        log_u = self._evaluate_log_u(model)
        if log_u is None:
            return None
        rho_nn = (
            torch.exp(2.0 * log_u) / Z
        ).reshape(self._ref_density.shape).cpu().numpy()
        diff = rho_nn - self._ref_density
        return float(np.sqrt(np.sum(diff ** 2))) / (self._ref_norm + 1e-30)

    @torch.no_grad()
    def deterministic_post_eval(self, model: nn.Module) -> dict:
        """Recompute ``Z`` and density error on the deterministic reference grid."""
        result = {
            "eps_rho": None,
            "normalization_Z": None,
            "grid_resolution": self.grid_resolution,
        }
        if not self._available or self._ref_density is None:
            return result

        log_u = self._evaluate_log_u(model)
        if log_u is None:
            return result
        shape = self._ref_density.shape
        if len(shape) != self._dim or any(n < 2 for n in shape):
            return result

        log_d_vol = sum(math.log((2.0 * self._L) / (n - 1)) for n in shape)
        log_Z = torch.logsumexp(2.0 * log_u, dim=0) + log_d_vol
        rho_nn = torch.exp(2.0 * log_u - log_Z)
        rho_np = rho_nn.reshape(shape).cpu().numpy()
        diff = rho_np - self._ref_density
        result["eps_rho"] = (
            float(np.sqrt(np.sum(diff ** 2))) / (self._ref_norm + 1e-30)
        )
        result["normalization_Z"] = float(torch.exp(log_Z).cpu())
        return result

    def eps_E(self, energy: float) -> Optional[float]:
        if self.ref_E is None or abs(self.ref_E) < 1e-30:
            return None
        return abs(energy - self.ref_E) / abs(self.ref_E)

    def eps_mu(self, mu: float) -> Optional[float]:
        if self.ref_mu is None or abs(self.ref_mu) < 1e-30:
            return None
        return abs(mu - self.ref_mu) / abs(self.ref_mu)
