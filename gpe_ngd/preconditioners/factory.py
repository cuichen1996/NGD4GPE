from __future__ import annotations

from .nystrom import NystromPreconditioner
from .jacobi import JacobiPreconditioner
from .block_jacobi import BlockJacobiPreconditioner
from .base import Preconditioner


def build_preconditioner(cfg) -> Preconditioner:
    t = cfg.type.lower()
    if t == "nystrom":
        return NystromPreconditioner(rank=cfg.rank)
    if t == "jacobi":
        return JacobiPreconditioner()
    if t in ("block_jacobi", "block"):
        return BlockJacobiPreconditioner()
    raise ValueError(f"Unknown preconditioner type: {cfg.type!r}")
