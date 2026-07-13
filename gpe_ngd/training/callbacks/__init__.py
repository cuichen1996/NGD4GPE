"""Training callbacks for logging, checkpoints, and console progress."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from ...evaluation.metrics import EpochMetrics
from ...utils.logging import JSONMetricLogger

if TYPE_CHECKING:
    from ..trainer import Trainer


class MetricLoggerCallback:
    """Append each epoch's metrics to <run_dir>/metrics.jsonl."""

    def __init__(self, run_dir: Path) -> None:
        self._logger = JSONMetricLogger(run_dir)

    def on_epoch_end(self, epoch: int, metrics: EpochMetrics, trainer: "Trainer") -> None:
        self._logger.log(metrics.to_dict())

    def close(self) -> None:
        self._logger.close()


class CheckpointerCallback:
    """Save the post-update model state every *freq* completed epochs."""

    def __init__(self, run_dir: Path, freq: int = 50) -> None:
        self._dir = Path(run_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._freq = freq

    def on_epoch_end(self, epoch: int, metrics: EpochMetrics, trainer: "Trainer") -> None:
        if (epoch + 1) % self._freq == 0:
            path = self._dir / f"ckpt_epoch{epoch:05d}.pt"
            torch.save(
                {
                    "completed_epoch": epoch,
                    "model_state": trainer.model.state_dict(),
                },
                path,
            )


class ConsoleCallback:
    """Print a one-liner to stdout every *freq* epochs."""

    def __init__(self, freq: int = 10) -> None:
        self._freq = freq

    def on_epoch_end(self, epoch: int, metrics: EpochMetrics, trainer: "Trainer") -> None:
        if epoch % self._freq == 0:
            ref_str = ""
            if metrics.eps_rho is not None:
                ref_str = f"  ε_ρ={metrics.eps_rho:.3e}"
            from loguru import logger
            logger.info(
                f"Ep {epoch:4d} | E={metrics.energy:.5f} | μ={metrics.eigenvalue:.5f} | "
                f"Res={metrics.local_variance:.2e} | λ={metrics.damping:.1e} | "
                f"lr={metrics.learning_rate:.4f} | PCG={metrics.pcg_iters} | "
                f"t={metrics.step_time:.1f}s{ref_str}"
            )


__all__ = [
    "MetricLoggerCallback",
    "CheckpointerCallback",
    "ConsoleCallback",
]
