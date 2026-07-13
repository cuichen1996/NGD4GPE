"""Dataclass-based config system; load from YAML with build_from_config()."""
from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union
import yaml


# ---------------------------------------------------------------------------
# Leaf configs
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    name: str = "experiment"
    seed: int = 42
    output_dir: str = "runs/"


@dataclass
class FourierFeaturesConfig:
    embed_dim: int = 32
    scale: float = 1.5
    trainable: bool = False


@dataclass
class ModelConfig:
    type: str = "log_wavefunction"
    hidden_dim: int = 50
    depth: int = 5
    activation: str = "tanh"
    # Optional: omit the `fourier_features` block to disable Fourier features
    # entirely (the right choice for smooth problems — harmonic / anisotropic
    # quadratic traps — where the Gaussian base ansatz already suffices).
    # Only add it for optical lattices with known periodic structure.
    # None means raw coordinates (build_model uses embed_dim=0).
    fourier_features: Optional[FourierFeaturesConfig] = None


@dataclass
class PotentialConfig:
    type: str = "harmonic"
    beta: float = 0.0
    # harmonic / lattice
    omega_x: float = 1.0
    omega_y: float = 1.0
    omega_z: float = 1.0
    lattice_strength: float = 10.0
    lattice_k: float = 3.141592653589793   # wave-vector for sin²(k·x); π/4 for 3-D BCZ notebook
    scale: float = 0.5                     # overall prefactor; 0.5 for 2-D, 1.0 for 3-D
    # anisotropic_quadratic  (high-dim)
    coupling_seed: int = 1234
    coupling_scale: float = 1.0   # overall scale; does NOT affect condition number
    coupling_kappa: float = -1.0  # target condition number; -1 = use random M M^T
    # anderson
    grid_res: int = 400
    epsilon: float = 0.03


@dataclass
class ReferenceConfig:
    type: str = "dftk"
    path: str = ""


@dataclass
class ProblemConfig:
    dim: int = 2
    domain_half_size: float = 8.0
    potential: PotentialConfig = field(default_factory=PotentialConfig)
    reference: Optional[ReferenceConfig] = None


@dataclass
class SamplingConfig:
    type: str = "metropolis_hastings"   # metropolis_hastings | mala | hmc
    n_walkers: int = 4000
    step_size: float = 0.5
    burn_in: int = 100
    steps_per_epoch: int = 10
    # hmc
    leapfrog_steps: int = 10
    # adaptive step (mala / hmc)
    target_accept: float = 0.55
    step_adapt_rate: float = 0.1


@dataclass
class NormalizationConfig:
    type: str = "grid"           # grid | adis
    grid_resolution: int = 100
    # adis
    n_samples: int = 20000
    alpha: float = 0.8


@dataclass
class MetricConfig:
    type: str = "sobolev"        # sobolev | l2 | h1
    sobolev_mvp_mode: str = "fully_implicit"
    implicit_batch_size: int = 0  # fully implicit sample block; 0 = full batch


@dataclass
class PreconditionerConfig:
    type: str = "nystrom"        # nystrom | jacobi | block_jacobi
    rank: int = 128
    update_freq: int = 10


@dataclass
class SolverConfig:
    type: str = "pcg"
    max_iter: int = 10
    tol: float = 1e-6


@dataclass
class TauScheduleConfig:
    type: str = "adaptive_paper_5_5"
    factor: float = 0.1
    min_val: float = 1e-5


@dataclass
class DampingScheduleConfig:
    type: str = "residual_clip"
    max: float = 1e-3
    min_val: float = 1e-4
    c: float = 1e-3


@dataclass
class ScheduleConfig:
    tau: TauScheduleConfig = field(default_factory=TauScheduleConfig)
    damping: DampingScheduleConfig = field(default_factory=DampingScheduleConfig)


@dataclass
class OptimizerConfig:
    # ``learning_rate`` is used by the plain Adam baseline.
    method: str = "ngd"
    learning_rate: float = 1e-3
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    spring_momentum: float = 0.0
    grad_clip: float = 0.5


@dataclass
class TrainingConfig:
    n_epochs: int = 100
    checkpoint_every: int = 50
    selection_start_epoch: int = 11
    # hutchinson for kinetic in high-d
    hutchinson_threshold: int = 4   # use Hutchinson when dim >= this
    jacobian_batch_size: int = 4000
    ref_eval_freq: int = 10         # evaluate eps_rho every N epochs


@dataclass
class LoggingConfig:
    format: str = "jsonl"
    console_every: int = 10


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------

@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    problem: ProblemConfig = field(default_factory=ProblemConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    metric: MetricConfig = field(default_factory=MetricConfig)
    preconditioner: PreconditionerConfig = field(default_factory=PreconditionerConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# ---------------------------------------------------------------------------
# YAML loading helpers
# ---------------------------------------------------------------------------

def load_config(path: Union[str, Path]) -> Config:
    """Load and validate a YAML experiment configuration.

    Unknown fields are rejected so misspelled or obsolete options cannot be
    silently ignored in a published experiment.
    """
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: configuration root must be a mapping")

    def build(cls, data, location: str):
        if not isinstance(data, dict):
            raise ValueError(f"{path}: {location} must be a mapping")

        fields = {item.name: item for item in dataclasses.fields(cls)}
        unknown = sorted(set(data) - set(fields))
        if unknown:
            names = ", ".join(repr(name) for name in unknown)
            raise ValueError(f"{path}: unknown field(s) in {location}: {names}")

        hints = typing.get_type_hints(cls)
        kwargs = {}
        for name, value in data.items():
            field_type = hints[name]
            optional_types = typing.get_args(field_type)
            allows_none = type(None) in optional_types
            if value is None:
                if not allows_none:
                    raise ValueError(f"{path}: {location}.{name} may not be null")
                kwargs[name] = None
                continue

            nested_type = field_type
            if allows_none:
                nested_type = next(
                    item for item in optional_types if item is not type(None)
                )
            if isinstance(nested_type, type) and dataclasses.is_dataclass(nested_type):
                kwargs[name] = build(nested_type, value, f"{location}.{name}")
            else:
                kwargs[name] = value
        return cls(**kwargs)

    config = build(Config, raw, "config")
    _validate_config(config, path)
    return config


def config_to_dict(config: Config) -> dict:
    """Return a plain mapping suitable for YAML serialization."""
    return dataclasses.asdict(config)


def resolve_config_path(
    config_path: Union[str, Path], value: Union[str, Path]
) -> Path:
    """Resolve a data path from either the working tree or config location."""
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate

    config_path = Path(config_path).resolve()
    roots = [Path.cwd().resolve(), config_path.parent, *config_path.parents]
    seen: set[Path] = set()
    choices: list[Path] = []
    for root in roots:
        resolved = (root / candidate).resolve()
        if resolved not in seen:
            seen.add(resolved)
            choices.append(resolved)
        if resolved.exists():
            return resolved
    return choices[0]


def _validate_config(config: Config, source: Path) -> None:
    def choice(label: str, value: str, allowed: set[str]) -> None:
        if value.lower() not in allowed:
            expected = ", ".join(sorted(allowed))
            raise ValueError(
                f"{source}: {label}={value!r}; expected one of: {expected}"
            )

    def positive(label: str, value: float) -> None:
        if value <= 0:
            raise ValueError(f"{source}: {label} must be positive, got {value!r}")

    problem = config.problem
    positive("problem.dim", problem.dim)
    positive("problem.domain_half_size", problem.domain_half_size)
    choice(
        "problem.potential.type",
        problem.potential.type,
        {"harmonic", "optical_lattice", "anisotropic_quadratic", "highd_coupled", "anderson"},
    )
    if problem.dim > 3 and problem.potential.type.lower() in {"harmonic", "optical_lattice"}:
        raise ValueError(
            f"{source}: {problem.potential.type} supports at most three dimensions"
        )
    if problem.reference is not None:
        choice("problem.reference.type", problem.reference.type, {"dftk"})

    choice("model.type", config.model.type, {"log_wavefunction"})
    positive("model.hidden_dim", config.model.hidden_dim)
    positive("model.depth", config.model.depth)
    choice("model.activation", config.model.activation, {"tanh", "gelu", "silu", "relu"})
    if config.model.fourier_features is not None:
        embed_dim = config.model.fourier_features.embed_dim
        if embed_dim < 0 or embed_dim % 2:
            raise ValueError(
                f"{source}: model.fourier_features.embed_dim must be a nonnegative even integer"
            )
        positive(
            "model.fourier_features.scale",
            config.model.fourier_features.scale,
        )

    sampling = config.sampling
    choice("sampling.type", sampling.type, {"metropolis_hastings", "mala", "hmc"})
    positive("sampling.n_walkers", sampling.n_walkers)
    positive("sampling.step_size", sampling.step_size)
    if sampling.burn_in < 0:
        raise ValueError(f"{source}: sampling.burn_in must be nonnegative")
    positive("sampling.steps_per_epoch", sampling.steps_per_epoch)
    positive("sampling.leapfrog_steps", sampling.leapfrog_steps)
    if not 0.0 < sampling.target_accept < 1.0:
        raise ValueError(f"{source}: sampling.target_accept must lie in (0, 1)")
    if not 0.0 <= sampling.step_adapt_rate < 1.0:
        raise ValueError(f"{source}: sampling.step_adapt_rate must lie in [0, 1)")

    normalization = config.normalization
    choice("normalization.type", normalization.type, {"grid", "adis"})
    if normalization.grid_resolution < 2:
        raise ValueError(f"{source}: normalization.grid_resolution must be at least 2")
    positive("normalization.n_samples", normalization.n_samples)
    if not 0.0 <= normalization.alpha <= 1.0:
        raise ValueError(f"{source}: normalization.alpha must lie in [0, 1]")

    metric = config.metric
    choice("metric.type", metric.type, {"sobolev", "l2", "h1"})
    choice(
        "metric.sobolev_mvp_mode",
        metric.sobolev_mvp_mode,
        {"explicit", "hybrid_implicit", "fully_implicit"},
    )
    if metric.implicit_batch_size < 0:
        raise ValueError(f"{source}: metric.implicit_batch_size must be nonnegative")

    preconditioner = config.preconditioner
    choice(
        "preconditioner.type",
        preconditioner.type,
        {"nystrom", "jacobi", "block_jacobi", "block"},
    )
    positive("preconditioner.rank", preconditioner.rank)
    positive("preconditioner.update_freq", preconditioner.update_freq)
    if (
        config.optimizer.method.lower() == "ngd"
        and metric.type.lower() == "sobolev"
        and metric.sobolev_mvp_mode.lower() == "fully_implicit"
        and preconditioner.type.lower() != "nystrom"
    ):
        raise ValueError(
            f"{source}: fully_implicit Sobolev runs require the nystrom preconditioner"
        )

    choice("solver.type", config.solver.type, {"pcg"})
    positive("solver.max_iter", config.solver.max_iter)
    positive("solver.tol", config.solver.tol)
    choice("optimizer.method", config.optimizer.method, {"ngd", "adam"})
    positive("optimizer.learning_rate", config.optimizer.learning_rate)
    if config.optimizer.grad_clip < 0:
        raise ValueError(f"{source}: optimizer.grad_clip must be nonnegative")
    if not 0.0 <= config.optimizer.spring_momentum < 1.0:
        raise ValueError(f"{source}: optimizer.spring_momentum must lie in [0, 1)")
    choice(
        "optimizer.schedule.tau.type",
        config.optimizer.schedule.tau.type,
        {"adaptive_paper_5_5"},
    )
    choice(
        "optimizer.schedule.damping.type",
        config.optimizer.schedule.damping.type,
        {"residual_clip"},
    )
    damping = config.optimizer.schedule.damping
    tau = config.optimizer.schedule.tau
    positive("optimizer.schedule.tau.factor", tau.factor)
    if tau.min_val < 0:
        raise ValueError(f"{source}: optimizer.schedule.tau.min_val must be nonnegative")
    if damping.c < 0 or damping.min_val < 0 or damping.max < damping.min_val:
        raise ValueError(
            f"{source}: damping requires c >= 0 and 0 <= min_val <= max"
        )

    training = config.training
    positive("training.n_epochs", training.n_epochs)
    positive("training.checkpoint_every", training.checkpoint_every)
    if training.selection_start_epoch < 0:
        raise ValueError(f"{source}: training.selection_start_epoch must be nonnegative")
    positive("training.hutchinson_threshold", training.hutchinson_threshold)
    positive("training.jacobian_batch_size", training.jacobian_batch_size)
    positive("training.ref_eval_freq", training.ref_eval_freq)
    choice("logging.format", config.logging.format, {"jsonl"})
    positive("logging.console_every", config.logging.console_every)
