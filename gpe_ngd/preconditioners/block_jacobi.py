"""Block-Jacobi preconditioner — exact Cholesky solve per parameter block."""
from __future__ import annotations

from typing import Callable
import torch

from .base import Preconditioner


class BlockJacobiPreconditioner(Preconditioner):
    """Per-layer block exact inverse (Cholesky).  Expensive at update but fast apply."""

    def __init__(self) -> None:
        self._block_solvers: list[Callable[[torch.Tensor], torch.Tensor]] = []
        self._indices: list[tuple[int, int]] = []

    def set_blocks(
        self,
        block_solvers: list[Callable[[torch.Tensor], torch.Tensor]],
        indices: list[tuple[int, int]],
    ) -> None:
        self._block_solvers = block_solvers
        self._indices = indices

    def update(
        self,
        mvp_fn: Callable[[torch.Tensor], torch.Tensor],
        dim: int,
        damping: float,
        device=None,
        dtype=None,
    ) -> None:
        pass

    def apply(self, v: torch.Tensor) -> torch.Tensor:
        chunks = []
        for solver, (s, e) in zip(self._block_solvers, self._indices):
            chunks.append(solver(v[s:e]))
        return torch.cat(chunks)
