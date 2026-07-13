"""Implicit Sobolev Gram matrix-vector products.

Two operator-chain variants are provided:

``SobolevImplicitMVP`` (``hybrid_implicit``)
    Caches the centred score matrix J in R^{N x P}, but never materialises
    K in R^{N x P x D}. The Fisher part uses J while Sobolev K-vector
    actions use a JVP -> input-gradient -> VJP chain.

``SobolevFullyImplicitMVP`` (``fully_implicit``)
    Materialises neither J nor K. Both Jv and Kv are computed from the same
    AD operator chain for every requested direction v.

For an uncentred directional score O_v and q_v = grad_r O_v, both variants
differentiate the scalar tangent energy

    E(v) = mean(0.5 W delta_v^2
                + 0.5 (F dot q_v) delta_v
                + 0.25 ||q_v||^2),

where delta_v = O_v - mean(O_v). Thus grad_v E(v) = Gv and
2 E(v) = v^T Gv. Spatial differentiation is applied to O_v before
centering, so the sample mean is treated as spatially constant.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.func import functional_call, jvp

from .base import MetricMVP


def _flat_to_dict(
    flat: torch.Tensor,
    ref_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Differentiably unflatten ``flat`` to the shapes in ``ref_dict``."""
    result: dict[str, torch.Tensor] = {}
    offset = 0
    for name, ref in ref_dict.items():
        size = ref.numel()
        result[name] = flat[offset : offset + size].view(ref.shape)
        offset += size
    if offset != flat.numel():
        raise ValueError(
            f"Direction has {flat.numel()} entries, but the model has {offset}."
        )
    return result


def _directional_score(
    v_leaf: torch.Tensor,
    model: nn.Module,
    params_dict: dict[str, torch.Tensor],
    r: torch.Tensor,
) -> torch.Tensor:
    """Return the uncentred directional score O_v(r), without forming J."""
    v_dict = _flat_to_dict(v_leaf, params_dict)

    def _log_amp(pd: dict[str, torch.Tensor]) -> torch.Tensor:
        return functional_call(model, pd, (r,))

    _, score_direction = jvp(_log_amp, (params_dict,), (v_dict,))
    return score_direction


def _directional_fields(
    v_leaf: torch.Tensor,
    model: nn.Module,
    params_dict: dict[str, torch.Tensor],
    r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return O_v and grad_r O_v for one sample block, without J or K."""
    r_req = r.detach().requires_grad_(True)
    score_direction = _directional_score(v_leaf, model, params_dict, r_req)
    input_gradient = torch.autograd.grad(
        score_direction.sum(), r_req, create_graph=True
    )[0]
    return score_direction, input_gradient


def _implicit_sobolev_energy_single(
    v_leaf: torch.Tensor,
    model: nn.Module,
    params_dict: dict[str, torch.Tensor],
    r: torch.Tensor,
    F: torch.Tensor,
    W: torch.Tensor,
    delta_O: Optional[torch.Tensor],
) -> torch.Tensor:
    """Construct E(v); ``delta_O=None`` selects the fully implicit Fisher term."""
    score_direction, input_gradient = _directional_fields(
        v_leaf, model, params_dict, r
    )

    # Centre only after spatial differentiation. This prevents the sample
    # mean from introducing cross-sample spatial derivatives.
    centred_direction = score_direction - score_direction.mean()
    fisher_direction = (
        delta_O @ v_leaf if delta_O is not None else centred_direction
    )

    fisher_energy = 0.5 * (W * fisher_direction.square()).mean()
    coupling_energy = 0.5 * (
        (F * input_gradient).sum(dim=1) * centred_direction
    ).mean()
    sobolev_energy = 0.25 * input_gradient.square().sum(dim=1).mean()
    return fisher_energy + coupling_energy + sobolev_energy


def _implicit_sobolev_mvp_single(
    v_leaf: torch.Tensor,
    model: nn.Module,
    params_dict: dict[str, torch.Tensor],
    r: torch.Tensor,
    F: torch.Tensor,
    W: torch.Tensor,
    delta_O: Optional[torch.Tensor],
) -> torch.Tensor:
    """Differentiate the tangent energy to obtain one Gram-vector product."""
    energy = _implicit_sobolev_energy_single(
        v_leaf, model, params_dict, r, F, W, delta_O
    )
    (gram_direction,) = torch.autograd.grad(energy, v_leaf)
    return gram_direction


def _block_slices(n_samples: int, batch_size: int):
    for start in range(0, n_samples, batch_size):
        yield slice(start, min(start + batch_size, n_samples))


def _fully_implicit_mvp_chunked(
    v_leaf: torch.Tensor,
    model: nn.Module,
    params_dict: dict[str, torch.Tensor],
    r: torch.Tensor,
    F: torch.Tensor,
    W: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Fully implicit Gv with bounded per-block AD graphs.

    A first pass obtains the global directional-score mean and its derivative
    with respect to v, one block at a time. A second pass differentiates each
    block's energy while holding that mean fixed. The missing chain-rule term
    ``dE/dmean * dmean/dv`` is then added explicitly. This is algebraically
    identical to differentiating one full-batch energy and avoids incorrect
    per-block centering.
    """
    n_samples = r.shape[0]
    mean_value = torch.zeros((), dtype=v_leaf.dtype, device=v_leaf.device)
    mean_gradient = torch.zeros_like(v_leaf)

    # Pass 1: global mean O_v and d mean(O_v) / dv. Each block graph is freed
    # immediately, so no N x P score matrix or full-batch graph is retained.
    for block in _block_slices(n_samples, batch_size):
        block_score = _directional_score(
            v_leaf, model, params_dict, r[block].detach()
        )
        block_mean_contribution = block_score.sum() / n_samples
        (block_mean_gradient,) = torch.autograd.grad(
            block_mean_contribution, v_leaf
        )
        mean_value = mean_value + block_mean_contribution.detach()
        mean_gradient = mean_gradient + block_mean_gradient.detach()

    gram_direction = torch.zeros_like(v_leaf)
    d_energy_d_mean = torch.zeros((), dtype=v_leaf.dtype, device=v_leaf.device)

    # Pass 2: block energy gradient at a fixed global mean.
    for block in _block_slices(n_samples, batch_size):
        block_score, block_input_gradient = _directional_fields(
            v_leaf, model, params_dict, r[block]
        )
        centred = block_score - mean_value
        F_block = F[block]
        W_block = W[block]
        drift_direction = (F_block * block_input_gradient).sum(dim=1)

        block_energy = (
            0.5 * W_block * centred.square()
            + 0.5 * drift_direction * centred
            + 0.25 * block_input_gradient.square().sum(dim=1)
        ).sum() / n_samples

        (block_gradient,) = torch.autograd.grad(block_energy, v_leaf)
        gram_direction = gram_direction + block_gradient.detach()
        d_energy_d_mean = d_energy_d_mean + (
            -W_block * centred - 0.5 * drift_direction
        ).sum().detach() / n_samples

    return gram_direction + d_energy_d_mean * mean_gradient


def _fully_implicit_energy_chunked(
    v_leaf: torch.Tensor,
    model: nn.Module,
    params_dict: dict[str, torch.Tensor],
    r: torch.Tensor,
    F: torch.Tensor,
    W: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Evaluate E(v) blockwise for quadratic-form consistency tests."""
    n_samples = r.shape[0]
    mean_value = torch.zeros((), dtype=v_leaf.dtype, device=v_leaf.device)
    for block in _block_slices(n_samples, batch_size):
        mean_value = mean_value + _directional_score(
            v_leaf, model, params_dict, r[block].detach()
        ).sum().detach() / n_samples

    energy = torch.zeros((), dtype=v_leaf.dtype, device=v_leaf.device)
    for block in _block_slices(n_samples, batch_size):
        block_score, block_input_gradient = _directional_fields(
            v_leaf, model, params_dict, r[block]
        )
        centred = block_score - mean_value
        drift_direction = (F[block] * block_input_gradient).sum(dim=1)
        energy = energy + (
            0.5 * W[block] * centred.square()
            + 0.5 * drift_direction * centred
            + 0.25 * block_input_gradient.square().sum(dim=1)
        ).sum().detach() / n_samples
    return energy


class SobolevImplicitMVP(MetricMVP):
    """Hybrid implicit Sobolev MVP: cache J, never materialise K."""

    mode = "hybrid_implicit"
    _cache_fisher = True

    def __init__(self, model: nn.Module, sample_batch_size: int = 0) -> None:
        self.model = model
        self.sample_batch_size = max(0, int(sample_batch_size))
        self._r: Optional[torch.Tensor] = None
        self._params_dict: Optional[dict[str, torch.Tensor]] = None
        self._last_delta_O: Optional[torch.Tensor] = None
        self._last_F: Optional[torch.Tensor] = None
        self._last_W: Optional[torch.Tensor] = None

    @property
    def requires_J(self) -> bool:
        return self._cache_fisher

    @property
    def requires_K(self) -> bool:
        return False

    @property
    def requires_F(self) -> bool:
        return True

    @property
    def requires_W(self) -> bool:
        return True

    def prepare(
        self,
        x: torch.Tensor,
        params_dict: dict[str, torch.Tensor],
    ) -> None:
        """Store detached samples and parameter primals for operator calls."""
        self._r = x.detach()
        self._params_dict = {
            name: parameter.detach() for name, parameter in params_dict.items()
        }

    def build(
        self,
        delta_O: Optional[torch.Tensor],
        grad_x_O: Optional[torch.Tensor],
        F: Optional[torch.Tensor],
        W: Optional[torch.Tensor],
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return an MVP callable accepting a vector or Nyström column batch."""
        del grad_x_O
        if self._r is None or self._params_dict is None:
            raise RuntimeError(
                "prepare(x, params) must be called before build()."
            )
        if F is None or W is None:
            raise ValueError("Sobolev implicit MVP requires F and W.")
        if self._cache_fisher and delta_O is None:
            raise ValueError("hybrid_implicit requires a cached score matrix J.")

        self._last_delta_O = delta_O.detach() if delta_O is not None else None
        self._last_F = F.detach()
        self._last_W = W.detach()

        def _single(v_in: torch.Tensor) -> torch.Tensor:
            v_leaf = v_in.detach().requires_grad_(True)
            with torch.enable_grad():
                if (
                    not self._cache_fisher
                    and self.sample_batch_size > 0
                    and self.sample_batch_size < self._r.shape[0]
                ):
                    return _fully_implicit_mvp_chunked(
                        v_leaf,
                        self.model,
                        self._params_dict,
                        self._r,
                        self._last_F,
                        self._last_W,
                        self.sample_batch_size,
                    )
                return _implicit_sobolev_mvp_single(
                    v_leaf,
                    self.model,
                    self._params_dict,
                    self._r,
                    self._last_F,
                    self._last_W,
                    self._last_delta_O,
                )

        def mvp(v: torch.Tensor) -> torch.Tensor:
            if v.ndim == 1:
                return _single(v)
            if v.ndim != 2:
                raise ValueError(f"Expected v with shape (P,) or (P,R), got {v.shape}.")
            # Nyström supplies a (P, r) matrix. Serial columns avoid a
            # parameter-by-rank tangent pytree and keep peak memory bounded.
            return torch.stack([_single(v[:, column]) for column in range(v.shape[1])], dim=1)

        return mvp

    def tangent_energy(self, v: torch.Tensor) -> torch.Tensor:
        """Re-evaluate E(v) for tests; call ``prepare`` and ``build`` first."""
        if self._r is None or self._params_dict is None:
            raise RuntimeError("prepare(x, params) must be called first.")
        if self._last_F is None or self._last_W is None:
            raise RuntimeError("build(delta_O, ..., F, W) must be called first.")
        v_leaf = v.detach().requires_grad_(True)
        with torch.enable_grad():
            if (
                not self._cache_fisher
                and self.sample_batch_size > 0
                and self.sample_batch_size < self._r.shape[0]
            ):
                return _fully_implicit_energy_chunked(
                    v_leaf,
                    self.model,
                    self._params_dict,
                    self._r,
                    self._last_F,
                    self._last_W,
                    self.sample_batch_size,
                )
            return _implicit_sobolev_energy_single(
                v_leaf,
                self.model,
                self._params_dict,
                self._r,
                self._last_F,
                self._last_W,
                self._last_delta_O,
            ).detach()


class SobolevFullyImplicitMVP(SobolevImplicitMVP):
    """Fully implicit Sobolev MVP: materialise neither J nor K."""

    mode = "fully_implicit"
    _cache_fisher = False

