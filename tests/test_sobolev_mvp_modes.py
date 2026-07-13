"""Numerical regression tests for all Sobolev MVP modes."""
from __future__ import annotations

from dataclasses import dataclass
import unittest

import torch
import torch.nn as nn

from gpe_ngd.autodiff.jacobians import get_jacobian_batched
from gpe_ngd.config import MetricConfig
from gpe_ngd.metrics.factory import build_metric_with_model
from gpe_ngd.metrics.sobolev import SobolevMVP
from gpe_ngd.metrics.sobolev_implicit import (
    SobolevFullyImplicitMVP,
    SobolevImplicitMVP,
)
from gpe_ngd.optim.ngd import NGDOptimizer
from gpe_ngd.preconditioners.nystrom import NystromPreconditioner


class TinyMLP(nn.Module):
    def __init__(self, dim: int = 2, width: int = 8) -> None:
        super().__init__()
        self.hidden = nn.Linear(dim, width)
        self.output = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(torch.tanh(self.hidden(x))).squeeze(-1)


@dataclass
class Error:
    absolute: float
    relative: float


def error(reference: torch.Tensor, candidate: torch.Tensor) -> Error:
    difference = torch.linalg.vector_norm(reference - candidate)
    denominator = torch.linalg.vector_norm(reference).clamp_min(1e-30)
    return Error(float(difference), float(difference / denominator))


def run_dtype(dtype: torch.dtype, device: torch.device, chunk_size: int) -> dict:
    torch.manual_seed(20260710)
    model = TinyMLP().to(device=device, dtype=dtype)
    samples = torch.randn(32, 2, device=device, dtype=dtype)
    drift = torch.randn_like(samples)
    weights = torch.rand(32, device=device, dtype=dtype) + 0.5
    params = dict(model.named_parameters())

    factory_types = {
        mode: type(build_metric_with_model(
            MetricConfig(sobolev_mvp_mode=mode, implicit_batch_size=chunk_size),
            model,
        )).__name__
        for mode in ("explicit", "hybrid_implicit", "fully_implicit")
    }
    assert factory_types == {
        "explicit": "SobolevMVP",
        "hybrid_implicit": "SobolevImplicitMVP",
        "fully_implicit": "SobolevFullyImplicitMVP",
    }

    score, mixed = get_jacobian_batched(model, params, samples, batch_size=16)
    centred_score = score - score.mean(dim=0, keepdim=True)
    n_params = centred_score.shape[1]
    direction = torch.randn(n_params, device=device, dtype=dtype)
    sketch = torch.randn(n_params, 3, device=device, dtype=dtype)

    explicit = SobolevMVP().build(centred_score, mixed, drift, weights)

    hybrid_metric = SobolevImplicitMVP(model)
    hybrid_metric.prepare(samples, params)
    hybrid = hybrid_metric.build(centred_score, None, drift, weights)

    fully_metric = SobolevFullyImplicitMVP(model)
    assert not fully_metric.requires_J and not fully_metric.requires_K
    fully_metric.prepare(samples, params)
    fully = fully_metric.build(None, None, drift, weights)

    chunked_metric = SobolevFullyImplicitMVP(
        model, sample_batch_size=chunk_size
    )
    chunked_metric.prepare(samples, params)
    fully_chunked = chunked_metric.build(None, None, drift, weights)

    products = {
        "explicit": explicit(direction),
        "hybrid_implicit": hybrid(direction),
        "fully_implicit": fully(direction),
        "fully_implicit_chunked": fully_chunked(direction),
    }
    comparisons = {
        "explicit_vs_hybrid": error(products["explicit"], products["hybrid_implicit"]),
        "explicit_vs_fully": error(products["explicit"], products["fully_implicit"]),
        "hybrid_vs_fully": error(products["hybrid_implicit"], products["fully_implicit"]),
        "full_vs_chunked": error(
            products["fully_implicit"], products["fully_implicit_chunked"]
        ),
        "explicit_vs_fully_batched": error(explicit(sketch), fully(sketch)),
    }

    quadratic = {}
    for name, metric in (
        ("hybrid_implicit", hybrid_metric),
        ("fully_implicit", fully_metric),
        ("fully_implicit_chunked", chunked_metric),
    ):
        energy = metric.tangent_energy(direction)
        lhs = torch.dot(direction, products[name])
        quadratic[name] = float(
            torch.abs(lhs - 2.0 * energy) / torch.abs(lhs).clamp_min(1e-30)
        )

    # Exercise the real optimizer -> Nyström -> PCG call chain while making
    # any accidental full-J construction fail immediately.
    import gpe_ngd.optim.ngd as ngd_module

    original_score_builder = ngd_module.get_score_batched

    def _forbidden_score_builder(*args, **kwargs):
        raise AssertionError("fully_implicit attempted to materialise J")

    ngd_module.get_score_batched = _forbidden_score_builder
    try:
        optimizer_metric = SobolevFullyImplicitMVP(
            model, sample_batch_size=chunk_size
        )
        optimizer = NGDOptimizer(
            model=model,
            metric=optimizer_metric,
            preconditioner=NystromPreconditioner(rank=2),
            update_freq=1,
            max_iter=2,
            tol=1e-8,
            jacobian_batch_size=16,
        )
        optimizer_result = optimizer.compute_step(
            samples,
            drift,
            weights,
            torch.randn(n_params, device=device, dtype=dtype),
            damping=1e-3,
        )
    finally:
        ngd_module.get_score_batched = original_score_builder

    return {
        "comparisons": comparisons,
        "quadratic": quadratic,
        "pcg_iters": optimizer_result["pcg_iters"],
    }


class SobolevMVPModeTests(unittest.TestCase):
    def test_modes_match_explicit_reference(self) -> None:
        for dtype, tolerance in ((torch.float64, 1e-6), (torch.float32, 1e-3)):
            with self.subTest(dtype=dtype):
                result = run_dtype(dtype, torch.device("cpu"), chunk_size=8)
                for comparison in result["comparisons"].values():
                    self.assertLessEqual(comparison.relative, tolerance)
                for relative_error in result["quadratic"].values():
                    self.assertLessEqual(relative_error, tolerance)
                self.assertGreater(result["pcg_iters"], 0)
