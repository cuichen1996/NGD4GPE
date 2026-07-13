"""Virial theorem ratio for high-dimensional experiments (§5.5 verification).

For GPE: 2<T> + D<Int> = 2<V>  =>  ratio = (2<T> + D<Int>) / 2<V> ≈ 1.
"""
from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn


def virial_ratio(
    kinetic_mean: float,
    potential_mean: float,
    interaction_mean: float,
    dim: int,
) -> float:
    """Compute (2<T> + D<g|ψ|²>) / (2<V>)."""
    lhs = 2.0 * kinetic_mean + dim * interaction_mean
    rhs = 2.0 * potential_mean
    return lhs / (rhs + 1e-30)
