#!/usr/bin/env python3
"""Validate and summarize the 12 package-native main experiment runs.

The script deliberately does not infer results from console logs or select a
new best epoch from ``metrics.jsonl``.  Scalar results come from the run's
``final_summary.json``: optimization-time quantities from ``best_metrics`` and
stable, best-checkpoint quantities from ``deterministic_post_eval``.  The epoch
history is read only to prove that the requested run completed without gaps.

External norm-DNN baselines, the Julia EARCG warm start, dense resource-table
ablations, and supplementary studies are outside this run set.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import yaml


@dataclass(frozen=True)
class RunSpec:
    name: str
    dim: int
    metric: str
    normalization: str
    epochs: int
    optimizer: str = "ngd"


# Flat directory names below --runs-root.  Keep this list explicit: silently
# globbing additional directories could accidentally publish an ablation.
RUN_SPECS: tuple[RunSpec, ...] = (
    RunSpec("2d_lattice_sobolev", 2, "sobolev", "grid", 100),
    RunSpec("2d_lattice_adam", 2, "sobolev", "grid", 2000, "adam"),
    RunSpec("2d_harmonic_beta_sobolev", 2, "sobolev", "grid", 100),
    RunSpec("2d_harmonic_beta_l2", 2, "l2", "grid", 300),
    RunSpec("2d_lattice_l2", 2, "l2", "grid", 300),
    RunSpec("3d_lattice_sobolev", 3, "sobolev", "adis", 100),
    RunSpec("3d_lattice_grid_sobolev", 3, "sobolev", "grid", 100),
    RunSpec("d4_sobolev_nofff", 4, "sobolev", "adis", 200),
    RunSpec("d5_sobolev_nofff", 5, "sobolev", "adis", 200),
    RunSpec("d6_sobolev_nofff", 6, "sobolev", "adis", 200),
    RunSpec("d7_sobolev_nofff", 7, "sobolev", "adis", 200),
    RunSpec("d8_sobolev_nofff", 8, "sobolev", "adis", 200),
)

EXPECTED_WALKERS = {
    **{spec.name: 4000 for spec in RUN_SPECS if spec.dim == 2},
    "3d_lattice_sobolev": 8000,
    "3d_lattice_grid_sobolev": 8000,
    **{f"d{dim}_sobolev_nofff": 15000 for dim in range(4, 9)},
}
EXPECTED_NORMALIZATION_SIZE = {
    **{spec.name: 100 for spec in RUN_SPECS if spec.dim == 2},
    "3d_lattice_sobolev": 8000,
    "3d_lattice_grid_sobolev": 100,
    **{f"d{dim}_sobolev_nofff": 12000 for dim in range(4, 9)},
}
EXPECTED_BETA = {
    "2d_lattice_sobolev": 250.0,
    "2d_lattice_adam": 250.0,
    "2d_harmonic_beta_sobolev": 250.0,
    "2d_harmonic_beta_l2": 250.0,
    "2d_lattice_l2": 250.0,
    "3d_lattice_sobolev": 200.0,
    "3d_lattice_grid_sobolev": 200.0,
    **{f"d{dim}_sobolev_nofff": 2000.0 for dim in range(4, 9)},
}
EXPECTED_L2_GRAD_CLIP = {
    "2d_harmonic_beta_l2": 0.05,
    "2d_lattice_l2": 0.05,
}


class SummaryError(RuntimeError):
    """Raised when a run is incomplete or its provenance is ambiguous."""


def _mapping(value: Any, label: str, source: Path) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SummaryError(f"{source}: {label} must be a JSON/YAML object")
    return value


def _required(mapping: Mapping[str, Any], key: str, source: Path) -> Any:
    if key not in mapping:
        raise SummaryError(f"{source}: missing required key {key!r}")
    return mapping[key]


def _finite_number(
    mapping: Mapping[str, Any], key: str, source: Path, *, nullable: bool = False
) -> Optional[float]:
    value = _required(mapping, key, source)
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SummaryError(f"{source}: {key!r} must be numeric, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise SummaryError(f"{source}: {key!r} is not finite: {value!r}")
    return result


def _integer(mapping: Mapping[str, Any], key: str, source: Path) -> int:
    value = _required(mapping, key, source)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SummaryError(f"{source}: {key!r} must be an integer, got {value!r}")
    return int(value)


def _nullable_integer(
    mapping: Mapping[str, Any], key: str, source: Path
) -> Optional[int]:
    value = _required(mapping, key, source)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SummaryError(f"{source}: {key!r} must be an integer or null, got {value!r}")
    return int(value)


def _read_epoch_rows(path: Path, expected_epochs: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SummaryError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise SummaryError(f"{path}:{line_number}: JSON record must be an object")
        if "epoch" in row and row.get("record_type") in (None, "epoch"):
            rows.append(row)

    if len(rows) != expected_epochs:
        raise SummaryError(
            f"{path}: expected exactly {expected_epochs} epoch records, found {len(rows)}"
        )
    epochs = [row.get("epoch") for row in rows]
    expected_zero = list(range(expected_epochs))
    expected_one = list(range(1, expected_epochs + 1))
    if epochs not in (expected_zero, expected_one):
        raise SummaryError(
            f"{path}: epochs must be contiguous 0..{expected_epochs - 1} "
            f"or 1..{expected_epochs}"
        )
    for index, row in enumerate(rows):
        for key in ("energy", "local_variance", "wall_clock"):
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SummaryError(f"{path}: epoch record {index} lacks numeric {key!r}")
            if not math.isfinite(float(value)):
                raise SummaryError(f"{path}: epoch record {index} has non-finite {key!r}")
    return rows


def _optimizer_name(value: Any, source: Path) -> str:
    if isinstance(value, str):
        return value.lower()
    if isinstance(value, Mapping):
        for key in ("method", "name", "type"):
            if key in value and isinstance(value[key], str):
                return value[key].lower()
    raise SummaryError(f"{source}: optimizer must identify its method, got {value!r}")


def _validate_config(config: Mapping[str, Any], spec: RunSpec, source: Path) -> None:
    problem = _mapping(_required(config, "problem", source), "problem", source)
    metric = _mapping(_required(config, "metric", source), "metric", source)
    norm = _mapping(_required(config, "normalization", source), "normalization", source)
    training = _mapping(_required(config, "training", source), "training", source)
    optimizer = _mapping(_required(config, "optimizer", source), "optimizer", source)
    experiment = _mapping(_required(config, "experiment", source), "experiment", source)
    sampling = _mapping(_required(config, "sampling", source), "sampling", source)
    potential = _mapping(_required(problem, "potential", source), "problem.potential", source)
    model = _mapping(_required(config, "model", source), "model", source)
    preconditioner = _mapping(
        _required(config, "preconditioner", source), "preconditioner", source
    )
    solver = _mapping(_required(config, "solver", source), "solver", source)

    checks = {
        "problem.dim": (_required(problem, "dim", source), spec.dim),
        "metric.type": (str(_required(metric, "type", source)).lower(), spec.metric),
        "normalization.type": (
            str(_required(norm, "type", source)).lower(),
            spec.normalization,
        ),
        "training.n_epochs": (_required(training, "n_epochs", source), spec.epochs),
        "training.selection_start_epoch": (
            _required(training, "selection_start_epoch", source),
            11,
        ),
        "experiment.seed": (_required(experiment, "seed", source), 42),
        "sampling.n_walkers": (
            _required(sampling, "n_walkers", source),
            EXPECTED_WALKERS[spec.name],
        ),
        "model.hidden_dim": (_required(model, "hidden_dim", source), 50),
        "model.depth": (_required(model, "depth", source), 5),
        "model.activation": (str(_required(model, "activation", source)).lower(), "tanh"),
        "preconditioner.rank": (_required(preconditioner, "rank", source), 128),
        "preconditioner.update_freq": (
            _required(preconditioner, "update_freq", source),
            10,
        ),
        "solver.max_iter": (_required(solver, "max_iter", source), 10),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            raise SummaryError(
                f"{source}: canonical run {spec.name!r} has {label}={actual!r}; "
                f"expected {expected!r}"
            )
    beta = float(_required(potential, "beta", source))
    if not math.isclose(beta, EXPECTED_BETA[spec.name], rel_tol=0.0, abs_tol=1e-12):
        raise SummaryError(
            f"{source}: canonical run {spec.name!r} has beta={beta}; "
            f"expected {EXPECTED_BETA[spec.name]}"
        )
    normalization_size_key = (
        "grid_resolution" if spec.normalization == "grid" else "n_samples"
    )
    normalization_size = _required(norm, normalization_size_key, source)
    if normalization_size != EXPECTED_NORMALIZATION_SIZE[spec.name]:
        raise SummaryError(
            f"{source}: {normalization_size_key}={normalization_size!r}; expected "
            f"{EXPECTED_NORMALIZATION_SIZE[spec.name]!r}"
        )
    if spec.normalization == "adis":
        alpha = float(_required(norm, "alpha", source))
        if not math.isclose(alpha, 0.8, rel_tol=0.0, abs_tol=1e-12):
            raise SummaryError(f"{source}: canonical ADIS alpha must be 0.8, got {alpha}")
    if spec.metric == "sobolev" and spec.optimizer == "ngd":
        mode = str(_required(metric, "sobolev_mvp_mode", source)).lower()
        expected_mode = "fully_implicit" if spec.dim >= 4 else "explicit"
        if mode != expected_mode:
            raise SummaryError(
                f"{source}: canonical run {spec.name!r} requires "
                f"sobolev_mvp_mode={expected_mode!r}, got {mode!r}"
            )
    configured_optimizer = str(optimizer.get("method", "ngd")).lower()
    if configured_optimizer != spec.optimizer:
        raise SummaryError(
            f"{source}: optimizer method {configured_optimizer!r}; expected {spec.optimizer!r}"
        )
    if spec.metric == "l2":
        grad_clip = float(_required(optimizer, "grad_clip", source))
        expected_clip = EXPECTED_L2_GRAD_CLIP[spec.name]
        if not math.isclose(
            grad_clip, expected_clip, rel_tol=0.0, abs_tol=1.0e-12
        ):
            raise SummaryError(
                f"{source}: controlled L2/SR run requires "
                f"grad_clip={expected_clip}, got {grad_clip}"
            )


def summarize_run(runs_root: Path, spec: RunSpec) -> dict[str, Any]:
    run_dir = runs_root / spec.name
    required_paths = {
        "config": run_dir / "config.yaml",
        "metrics": run_dir / "metrics.jsonl",
        "summary": run_dir / "final_summary.json",
        "exit": run_dir / "exit_code.txt",
        "model": run_dir / "best_model.pt",
        "log": run_dir / "train.log",
    }
    missing = [
        str(path)
        for path in required_paths.values()
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        raise SummaryError(f"Incomplete canonical run {run_dir}; missing: {missing}")

    try:
        exit_code = int(required_paths["exit"].read_text(encoding="utf-8").strip())
    except ValueError as exc:
        raise SummaryError(f"{required_paths['exit']}: invalid exit code") from exc
    if exit_code != 0:
        raise SummaryError(f"{run_dir}: process exited with code {exit_code}")

    config = _mapping(
        yaml.safe_load(required_paths["config"].read_text(encoding="utf-8")),
        "configuration",
        required_paths["config"],
    )
    _validate_config(config, spec, required_paths["config"])
    _read_epoch_rows(required_paths["metrics"], spec.epochs)
    log_text = required_paths["log"].read_text(encoding="utf-8", errors="replace")
    # Optimizer and MVP provenance are validated from the serialized output
    # config above.  Console wording is not a stable data interface; the log
    # remains useful only for rejecting an actual fallback event.
    for rejected in ("NGD step failed", "Falling back to gradient step"):
        if rejected in log_text:
            raise SummaryError(f"{required_paths['log']}: rejected fallback: {rejected}")

    try:
        summary = _mapping(
            json.loads(required_paths["summary"].read_text(encoding="utf-8")),
            "final summary",
            required_paths["summary"],
        )
    except json.JSONDecodeError as exc:
        raise SummaryError(f"{required_paths['summary']}: invalid JSON: {exc}") from exc

    best = _mapping(
        _required(summary, "best_metrics", required_paths["summary"]),
        "best_metrics",
        required_paths["summary"],
    )
    post = _mapping(
        _required(summary, "deterministic_post_eval", required_paths["summary"]),
        "deterministic_post_eval",
        required_paths["summary"],
    )
    best_epoch = _integer(summary, "best_epoch", required_paths["summary"])
    if best_epoch < 0 or best_epoch >= spec.epochs:
        raise SummaryError(
            f"{required_paths['summary']}: best_epoch={best_epoch} is outside the run"
        )
    if "epoch" in best and int(best["epoch"]) != best_epoch:
        raise SummaryError(
            f"{required_paths['summary']}: best_metrics.epoch disagrees with best_epoch"
        )
    if _integer(summary, "epochs", required_paths["summary"]) != spec.epochs:
        raise SummaryError(
            f"{required_paths['summary']}: summary epoch count disagrees with config"
        )
    experiment = _mapping(config["experiment"], "experiment", required_paths["config"])
    summary_experiment = _required(summary, "experiment", required_paths["summary"])
    if summary_experiment != experiment.get("name"):
        raise SummaryError(
            f"{required_paths['summary']}: experiment={summary_experiment!r} does not "
            f"match config name {experiment.get('name')!r}"
        )

    summary_optimizer = _optimizer_name(
        _required(summary, "optimizer", required_paths["summary"]),
        required_paths["summary"],
    )
    if summary_optimizer != spec.optimizer:
        raise SummaryError(
            f"{required_paths['summary']}: optimizer={summary_optimizer!r}; "
            f"expected {spec.optimizer!r}"
        )
    # final_summary schema: all scalar physics metrics live under best_metrics;
    # deterministic_post_eval replaces eps_rho after evaluating the restored
    # best checkpoint on a fixed uniform grid and records the corresponding Z.
    best_energy = _finite_number(best, "energy", required_paths["summary"])
    best_residual = _finite_number(best, "local_variance", required_paths["summary"])
    best_eigenvalue = _finite_number(best, "eigenvalue", required_paths["summary"])

    problem = _mapping(config["problem"], "problem", required_paths["config"])
    potential = _mapping(problem["potential"], "problem.potential", required_paths["config"])
    normalization = _mapping(
        config["normalization"], "normalization", required_paths["config"]
    )
    sampling = _mapping(config["sampling"], "sampling", required_paths["config"])
    metric = _mapping(config["metric"], "metric", required_paths["config"])

    eps_E = _finite_number(best, "eps_E", required_paths["summary"], nullable=True)
    eps_mu = _finite_number(best, "eps_mu", required_paths["summary"], nullable=True)
    best_eps_rho = _finite_number(
        best, "eps_rho", required_paths["summary"], nullable=True
    )
    eps_rho = _finite_number(post, "eps_rho", required_paths["summary"], nullable=True)
    virial = _finite_number(
        best, "virial_ratio", required_paths["summary"], nullable=True
    )
    normalization_Z = _finite_number(
        post, "normalization_Z", required_paths["summary"], nullable=True
    )
    post_grid_resolution = _nullable_integer(
        post, "grid_resolution", required_paths["summary"]
    )
    has_reference = isinstance(problem.get("reference"), Mapping) and bool(
        problem["reference"].get("path")
    )
    if has_reference and any(
        value is None for value in (eps_E, eps_mu, best_eps_rho, eps_rho)
    ):
        raise SummaryError(
            f"{required_paths['summary']}: referenced run requires deterministic "
            "eps_E, eps_mu, and eps_rho"
        )
    if has_reference and not math.isclose(
        float(best_eps_rho), float(eps_rho), rel_tol=1e-12, abs_tol=1e-15
    ):
        raise SummaryError(
            f"{required_paths['summary']}: best_metrics.eps_rho was not synchronized "
            "with deterministic_post_eval.eps_rho"
        )
    if has_reference and (
        normalization_Z is None
        or normalization_Z <= 0.0
        or post_grid_resolution is None
        or post_grid_resolution < 2
    ):
        raise SummaryError(
            f"{required_paths['summary']}: referenced run requires a valid "
            "deterministic post-evaluation grid and normalization_Z"
        )
    if not has_reference and any(
        value is not None
        for value in (best_eps_rho, eps_rho, normalization_Z, post_grid_resolution)
    ):
        raise SummaryError(
            f"{required_paths['summary']}: reference-free run must record null "
            "deterministic_post_eval values"
        )
    if spec.dim >= 4 and virial is None:
        raise SummaryError(
            f"{required_paths['summary']}: high-dimensional run requires virial_ratio"
        )

    grid_resolution = normalization.get("grid_resolution")
    adis_samples = normalization.get("n_samples")
    sample_points = (
        int(grid_resolution) ** spec.dim
        if spec.normalization == "grid"
        else int(adis_samples)
    )
    return {
        "run_name": spec.name,
        "run_dir": run_dir.as_posix(),
        "dim": spec.dim,
        "potential": str(potential.get("type")),
        "beta": float(potential.get("beta", 0.0)),
        "metric": spec.metric,
        "sobolev_mvp_mode": (
            str(metric.get("sobolev_mvp_mode")).lower()
            if spec.metric == "sobolev"
            else None
        ),
        "optimizer": spec.optimizer,
        "normalization": spec.normalization,
        "sample_points": sample_points,
        "n_walkers": int(_required(sampling, "n_walkers", required_paths["config"])),
        "n_epochs": spec.epochs,
        "best_epoch": best_epoch,
        "parameter_count": _integer(summary, "parameter_count", required_paths["summary"]),
        "elapsed_seconds": _finite_number(
            summary, "elapsed_seconds", required_paths["summary"]
        ),
        "peak_vram_allocated_gb": _finite_number(
            summary, "peak_vram_allocated_gb", required_paths["summary"]
        ),
        "best_energy": best_energy,
        "best_local_variance": best_residual,
        "best_eigenvalue": best_eigenvalue,
        "best_eps_E": eps_E,
        "best_eps_mu": eps_mu,
        "best_eps_rho": best_eps_rho,
        "post_eps_rho": eps_rho,
        "best_virial_ratio": virial,
        "post_normalization_Z": normalization_Z,
        "post_grid_resolution": post_grid_resolution,
    }


def _sci_tex(value: float) -> str:
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


def _latex_2d(rows: Mapping[str, Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for name, label, bold in (
        ("2d_lattice_adam", "Adam", False),
        ("2d_lattice_sobolev", "NGD", True),
    ):
        row = rows[name]
        values = (
            _sci_tex(row["best_eps_E"]),
            _sci_tex(row["best_eps_mu"]),
            _sci_tex(row["post_eps_rho"]),
        )
        epoch = str(row["best_epoch"])
        if bold:
            epoch = rf"\textbf{{{epoch}}}"
        lines.append(
            f"{label} & {values[0]} & {values[1]} & {values[2]} & {epoch}" + r" \\"
        )
    return "\n".join(lines) + "\n\\bottomrule\n"


def _latex_3d(rows: Mapping[str, Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for name, label, points in (
        ("3d_lattice_grid_sobolev", "Riemann sum", r"$100^3$"),
        ("3d_lattice_sobolev", r"\textbf{ADIS}", "8000"),
    ):
        row = rows[name]
        lines.append(
            f"{label} & {points} & {row['elapsed_seconds']:.1f} & "
            f"{_sci_tex(row['post_eps_rho'])} & {row['peak_vram_allocated_gb']:.3f}"
            + r" \\"
        )
    return "\n".join(lines) + "\n\\bottomrule\n"


def _latex_highd(rows: Mapping[str, Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for dim in range(4, 9):
        row = rows[f"d{dim}_sobolev_nofff"]
        lines.append(
            f"{dim} & {row['parameter_count']:,} & {row['elapsed_seconds']:.1f} & "
            f"{row['peak_vram_allocated_gb']:.3f} & "
            f"{_sci_tex(row['best_local_variance'])} & "
            f"{row['best_virial_ratio']:.5f}"
            + r" \\"
        )
    return "\n".join(lines) + "\n\\bottomrule\n"


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise SummaryError("Internal error: no rows to write")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("tables"))
    args = parser.parse_args()

    if not args.runs_root.is_dir():
        raise SummaryError(f"Runs root does not exist: {args.runs_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ordered = [summarize_run(args.runs_root, spec) for spec in RUN_SPECS]
    by_name = {row["run_name"]: row for row in ordered}
    if len(by_name) != len(RUN_SPECS):
        raise SummaryError("Internal error: duplicate canonical run names")

    tex_2d = _latex_2d(by_name)
    tex_3d = _latex_3d(by_name)
    tex_highd = _latex_highd(by_name)
    (args.output_dir / "main_2d_lattice_results.tex").write_text(tex_2d, encoding="utf-8")
    (args.output_dir / "main_3d_adis_results.tex").write_text(tex_3d, encoding="utf-8")
    (args.output_dir / "main_highd_scaling.tex").write_text(tex_highd, encoding="utf-8")
    _write_csv(args.output_dir / "main_experiments_summary.csv", ordered)
    payload = {
        "schema_version": 1,
        "canonical_run_count": len(ordered),
        "excluded": [
            "external norm-DNN baselines",
            "Julia EARCG warm start",
            "dense resource-table ablations",
            "supplementary studies",
        ],
        "runs": ordered,
    }
    (args.output_dir / "main_experiments_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
