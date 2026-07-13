"""Projected Sobolev NGD for the Gross--Pitaevskii equation."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from .experiment import History, run_experiment

__version__ = "0.1.0"


def train(
    config: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    seed: Optional[int] = None,
    n_epochs: Optional[int] = None,
    n_walkers: Optional[int] = None,
    metric: Optional[str] = None,
    verbose: bool = True,
) -> History:
    """Run a configured experiment and return its training history.

    Parameters
    ----------
    config:
        YAML experiment configuration.
    output_dir:
        Directory for the effective config, metrics, checkpoints, model, and
        final summary.  It must be absent or empty.
    seed, n_epochs, n_walkers, metric:
        Optional overrides applied before the experiment starts.
    verbose:
        Enable console progress and summary messages.
    """
    return run_experiment(
        config,
        output_dir=output_dir,
        seed=seed,
        n_epochs=n_epochs,
        n_walkers=n_walkers,
        metric=metric,
        verbose=verbose,
    )


__all__ = ["History", "run_experiment", "train", "__version__"]
