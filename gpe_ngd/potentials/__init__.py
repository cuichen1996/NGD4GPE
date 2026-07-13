from __future__ import annotations

from .base import Potential
from .harmonic import HarmonicPotential
from .optical_lattice import OpticalLatticePotential
from .anisotropic_quadratic import AnisotropicQuadraticPotential
from .anderson import AndersonPotential


def build_potential(cfg, dim: int, device) -> Potential:
    """Factory: instantiate a Potential from a PotentialConfig."""
    t = cfg.type.lower()
    if t == "harmonic":
        return HarmonicPotential(dim, [getattr(cfg, f"omega_{c}", 1.0)
                                       for c in "xyz"[:dim]])
    if t == "optical_lattice":
        omegas = [getattr(cfg, f"omega_{c}", 1.0) for c in "xyz"[:dim]]
        return OpticalLatticePotential(dim, omegas, cfg.lattice_strength,
                                       lattice_k=cfg.lattice_k, scale=cfg.scale)
    if t in ("anisotropic_quadratic", "highd_coupled"):
        return AnisotropicQuadraticPotential(
            dim, cfg.coupling_seed, cfg.coupling_scale,
            getattr(cfg, "coupling_kappa", -1.0), device,
        )
    if t == "anderson":
        return AndersonPotential(dim, cfg.grid_res, cfg.epsilon, device)
    raise ValueError(f"Unknown potential type: {cfg.type!r}")


__all__ = [
    "Potential", "HarmonicPotential", "OpticalLatticePotential",
    "AnisotropicQuadraticPotential", "AndersonPotential", "build_potential",
]
