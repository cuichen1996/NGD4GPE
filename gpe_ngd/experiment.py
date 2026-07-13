"""Shared experiment runner for the command line and Python APIs."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Optional, Union


class History:
    """Results returned by :func:`run_experiment`.

    The model is restored to the checkpoint selected by the trainer.  The
    ``best_*`` properties therefore describe that same checkpoint rather than
    independently minimizing individual columns of the epoch history.
    """

    def __init__(self, model, trainer, records: list[dict], run_dir: Path) -> None:
        self.model = model
        self._trainer = trainer
        self.records = records
        self.run_dir = Path(run_dir)
        self.energy = [record["energy"] for record in records]
        self.eigenvalue = [record["eigenvalue"] for record in records]
        self.residual = [record["local_variance"] for record in records]
        self._best_metrics = trainer.best_metrics

    @property
    def best_energy(self) -> float:
        """Energy of the restored best checkpoint."""
        if self._best_metrics is None:
            return float("nan")
        return float(self._best_metrics.energy)

    @property
    def best_residual(self) -> float:
        """Residual used to select the restored best checkpoint."""
        if self._best_metrics is None:
            return float("nan")
        return float(self._best_metrics.local_variance)

    @property
    def best_epoch(self) -> int:
        """Epoch of the restored best checkpoint."""
        if self._best_metrics is None:
            return -1
        return int(self._best_metrics.epoch)

    def plot(self, **kwargs):
        """Generate and return the convergence figure for this run."""
        from .plotting.convergence import plot_convergence

        return plot_convergence(self.run_dir, **kwargs)

    def __repr__(self) -> str:
        return (
            f"History(epochs={len(self.records)}, "
            f"best_E={self.best_energy:.5f}, "
            f"best_res={self.best_residual:.2e})"
        )


def run_experiment(
    config: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    *,
    seed: Optional[int] = None,
    n_epochs: Optional[int] = None,
    n_walkers: Optional[int] = None,
    metric: Optional[str] = None,
    verbose: bool = True,
) -> History:
    """Run one configured experiment and write its reproducibility artifacts.

    ``seed``, ``n_epochs``, ``n_walkers``, and ``metric`` override their YAML
    values before the effective configuration is saved.  An existing output
    directory may be reused only when it is empty, preventing records from
    separate experiments from being mixed accidentally.
    """
    import yaml

    from .config import config_to_dict, load_config, resolve_config_path

    config_path = Path(config).expanduser()
    cfg = load_config(config_path)
    _apply_overrides(cfg, seed, n_epochs, n_walkers, metric)

    reference_path = None
    if cfg.problem.reference is not None and cfg.problem.reference.path:
        reference_path = resolve_config_path(
            config_path, cfg.problem.reference.path
        )
        if not reference_path.is_file():
            raise FileNotFoundError(
                f"Configured reference file was not found: {reference_path}"
            )

    run_dir = (
        Path(output_dir).expanduser()
        if output_dir is not None
        else Path(cfg.experiment.output_dir).expanduser() / cfg.experiment.name
    )
    _prepare_output_dir(run_dir)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config_to_dict(cfg), default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )

    import torch
    from loguru import logger

    from .evaluation.reference import ReferenceEvaluator
    from .metrics.factory import build_metric_with_model
    from .models import build_model
    from .normalization import build_normalizer
    from .optim.ngd import NGDOptimizer
    from .optim.schedules import AdaptiveTauSchedule, build_damping_schedule
    from .potentials import build_potential
    from .preconditioners.factory import build_preconditioner
    from .sampling import build_sampler
    from .training.callbacks import (
        CheckpointerCallback,
        ConsoleCallback,
        MetricLoggerCallback,
    )
    from .training.trainer import Trainer
    from .utils.device import pick_device
    from .utils.logging import setup_console_logger
    from .utils.seeding import seed_everything

    if verbose:
        setup_console_logger()

    seed_everything(cfg.experiment.seed)
    torch.set_default_dtype(torch.float64)
    device = pick_device()
    dim = cfg.problem.dim
    domain_half = cfg.problem.domain_half_size

    model = build_model(cfg.model, dim).to(device)
    potential = build_potential(cfg.problem.potential, dim, device)
    _log_potential_summary(potential, dim, verbose)
    sampler = build_sampler(cfg.sampling, domain_half)
    normalizer = build_normalizer(cfg.normalization, dim, domain_half)

    optimizer_method = cfg.optimizer.method.strip().lower()
    tau_schedule = None
    damping_schedule = None
    if optimizer_method == "ngd":
        metric_object = build_metric_with_model(cfg.metric, model)
        preconditioner = build_preconditioner(cfg.preconditioner)
        optimizer = NGDOptimizer(
            model=model,
            metric=metric_object,
            preconditioner=preconditioner,
            update_freq=cfg.preconditioner.update_freq,
            spring_momentum=cfg.optimizer.spring_momentum,
            grad_clip=cfg.optimizer.grad_clip,
            max_iter=cfg.solver.max_iter,
            tol=cfg.solver.tol,
            jacobian_batch_size=cfg.training.jacobian_batch_size,
        )
        tau_schedule = AdaptiveTauSchedule(
            factor=cfg.optimizer.schedule.tau.factor,
            min_res=cfg.optimizer.schedule.tau.min_val,
        )
        damping_schedule = build_damping_schedule(
            cfg.optimizer.schedule.damping, preconditioner
        )
    elif optimizer_method == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg.optimizer.learning_rate,
            foreach=False,
        )
    else:
        raise ValueError(
            f"Unsupported optimizer method {cfg.optimizer.method!r}; "
            "expected 'ngd' or 'adam'."
        )

    reference = None
    if reference_path is not None:
        reference = ReferenceEvaluator(reference_path, dim, domain_half)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if verbose:
        logger.info(f"Starting training: {cfg.experiment.name} -> {run_dir}")
        logger.info(f"Model parameters: {parameter_count:,}")
        logger.info(f"Optimizer method: {optimizer_method}")
        if optimizer_method == "adam":
            logger.info(f"Adam learning rate: {cfg.optimizer.learning_rate:.6g}")
            logger.info(f"Device: {device} | metric: none")
        else:
            logger.info(f"Device: {device} | metric: {cfg.metric.type}")
            if cfg.metric.type.lower() == "sobolev":
                logger.info(f"Sobolev MVP mode: {cfg.metric.sobolev_mvp_mode}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    metric_callback = MetricLoggerCallback(run_dir)
    try:
        callbacks = [
            metric_callback,
            CheckpointerCallback(run_dir, freq=cfg.training.checkpoint_every),
        ]
        if verbose:
            callbacks.append(ConsoleCallback(freq=cfg.logging.console_every))

        trainer = Trainer(
            model=model,
            potential=potential,
            sampler=sampler,
            normalizer=normalizer,
            optimizer=optimizer,
            tau_schedule=tau_schedule,
            damping_schedule=damping_schedule,
            optimizer_method=optimizer_method,
            grad_clip=cfg.optimizer.grad_clip,
            reference=reference,
            callbacks=callbacks,
            dim=dim,
            domain_half=domain_half,
            beta=cfg.problem.potential.beta,
            n_walkers=cfg.sampling.n_walkers,
            burn_in=cfg.sampling.burn_in,
            steps_per_epoch=cfg.sampling.steps_per_epoch,
            selection_start_epoch=cfg.training.selection_start_epoch,
            use_hutchinson=dim >= cfg.training.hutchinson_threshold,
            ref_eval_freq=cfg.training.ref_eval_freq,
        )
    except BaseException:
        metric_callback.close()
        raise

    records: list[dict] = []
    started_at = time.perf_counter()
    try:
        for epoch_metrics in trainer.fit(cfg.training.n_epochs):
            records.append(epoch_metrics.to_dict())
    finally:
        metric_callback.close()
    elapsed = time.perf_counter() - started_at
    if trainer.best_metrics is None:
        raise RuntimeError("Training did not produce a finite checkpoint")

    peak_vram = None
    if device.type == "cuda":
        peak_vram = torch.cuda.max_memory_allocated(device) / 2**30
        if verbose:
            logger.info(f"Peak VRAM usage: {peak_vram:.3f} GB")

    trainer.restore_best()
    torch.save(model.state_dict(), run_dir / "best_model.pt")
    torch.save(trainer.final_walkers, run_dir / "final_walkers.pt")
    final_adis_samples = trainer.final_adis_samples
    if final_adis_samples is not None:
        torch.save(final_adis_samples, run_dir / "final_adis_samples.pt")

    deterministic_post_eval = {
        "eps_rho": None,
        "normalization_Z": None,
        "grid_resolution": None,
    }
    if reference is not None and reference.available:
        deterministic_post_eval = reference.deterministic_post_eval(model)

    best_metrics_object = trainer.best_metrics
    best_metrics = (
        best_metrics_object.to_dict() if best_metrics_object is not None else {}
    )
    if best_metrics:
        best_metrics["eps_rho"] = deterministic_post_eval["eps_rho"]

    final_summary = {
        "experiment": cfg.experiment.name,
        "optimizer": optimizer_method,
        "epochs": cfg.training.n_epochs,
        "elapsed_seconds": elapsed,
        "peak_vram_allocated_gb": peak_vram,
        "parameter_count": parameter_count,
        "best_epoch": trainer._best_epoch,
        "best_metrics": best_metrics,
        "deterministic_post_eval": deterministic_post_eval,
    }
    (run_dir / "final_summary.json").write_text(
        json.dumps(_json_safe(final_summary), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    if verbose:
        logger.info(
            f"Done. Best residual: {trainer._best_res:.3e} "
            f"(epoch {trainer._best_epoch})"
        )
        if dim >= 4 and reference is None:
            virial = (
                f"{trainer._best_virial:.5f}"
                if trainer._best_virial is not None
                else "N/A"
            )
            logger.info(
                f"[High-dimensional summary] dim={dim} | "
                f"Local variance = {trainer._best_res:.3e} | "
                f"Virial ratio = {virial}"
            )
        logger.info(f"Training time: {_format_duration(elapsed)} ({elapsed:.1f}s total)")
        logger.info(f"Outputs saved to {run_dir}")

    return History(model, trainer, records, run_dir)


def _apply_overrides(
    cfg,
    seed: Optional[int],
    n_epochs: Optional[int],
    n_walkers: Optional[int],
    metric: Optional[str],
) -> None:
    if seed is not None:
        cfg.experiment.seed = seed
    if n_epochs is not None:
        if n_epochs <= 0:
            raise ValueError("n_epochs must be positive")
        cfg.training.n_epochs = n_epochs
    if n_walkers is not None:
        if n_walkers <= 0:
            raise ValueError("n_walkers must be positive")
        cfg.sampling.n_walkers = n_walkers
    if metric is not None:
        normalized_metric = metric.strip().lower()
        if normalized_metric not in {"sobolev", "l2", "h1"}:
            raise ValueError("metric must be one of: sobolev, l2, h1")
        cfg.metric.type = normalized_metric


def _prepare_output_dir(run_dir: Path) -> None:
    if run_dir.exists():
        if not run_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {run_dir}")
        if next(run_dir.iterdir(), None) is not None:
            raise FileExistsError(f"Output directory is not empty: {run_dir}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)


def _log_potential_summary(potential, dim: int, verbose: bool) -> None:
    if not verbose:
        return

    from loguru import logger

    from .potentials.anisotropic_quadratic import AnisotropicQuadraticPotential

    if isinstance(potential, AnisotropicQuadraticPotential):
        import torch

        eigenvalues = torch.linalg.eigvalsh(potential.coupling_matrix()).clamp(min=0)
        condition_number = (eigenvalues.max() / eigenvalues.min()).item()
        ground_energy = 0.5 * eigenvalues.sqrt().sum().item()
        logger.info(
            f"Coupling matrix A ({dim}x{dim}): "
            f"condition number = {condition_number:.4f} | "
            f"E0 (beta=0) = {ground_energy:.6f} | "
            f"lambda_min = {eigenvalues.min().item():.4f} | "
            f"lambda_max = {eigenvalues.max().item():.4f}"
        )


def _format_duration(elapsed: float) -> str:
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def _json_safe(value: Any):
    """Convert tensors and non-finite floats to strict JSON values."""
    import torch

    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, torch.Tensor):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


__all__ = ["History", "run_experiment"]
