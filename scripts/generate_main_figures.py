#!/usr/bin/env python3
"""Generate the 13 run-derived figures used by the main manuscript.

Inputs are the 12 flat experiment directories accepted by
``summarize_main_experiments.py``.  The norm-DNN comparison, EARCG warm-start
figure, and every supplementary ablation are intentionally outside this
script's asset manifest.

All runs are validated before plotting.  Figures are first written into a
temporary staging directory and replace the requested output files only after
all 13 have been created successfully, preventing a partial result set.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gpe_ngd.models import build_model  # noqa: E402
from gpe_ngd.config import load_config, resolve_config_path  # noqa: E402
from gpe_ngd.plotting.style import NATURE_COLORS, set_plot_style  # noqa: E402
from summarize_main_experiments import RUN_SPECS, SummaryError, summarize_run  # noqa: E402


ASSET_NAMES: tuple[str, ...] = (
    "energy_Lattice_ngd.png",
    "NGD_vs_Adam_Lattice_Tanh_10.0.png",
    "lambda_epoch.png",
    "Compare_Lattice_250.png",
    "harmonic_beta_2d_ground_density.png",
    "harmonic_beta_2d_energy_vs_wallclock.png",
    "harmonic_beta_2d_local_variance_vs_wallclock.png",
    "lattice_2d_ground_density.png",
    "lattice_2d_energy_vs_wallclock.png",
    "lattice_2d_local_variance_vs_wallclock.png",
    "1_Ground_State_Density_Slices.png",
    "2_MCMC_Walkers.png",
    "3_Z_Integration_Coverage.png",
)

def _load_records(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    path = run_dir / "metrics.jsonl"
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SummaryError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if "epoch" in row and row.get("record_type") in (None, "epoch"):
            rows.append(row)
    if not rows:
        raise SummaryError(f"{path}: no epoch records")
    return rows


def _load_model(run_dir: Path, device: torch.device):
    cfg = load_config(run_dir / "config.yaml")
    torch.set_default_dtype(torch.float64)
    model = build_model(cfg.model, cfg.problem.dim).to(device)
    raw = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
    if isinstance(raw, Mapping) and "model_state" in raw:
        raw = raw["model_state"]
    if not isinstance(raw, Mapping):
        raise SummaryError(f"{run_dir / 'best_model.pt'}: expected a state dictionary")
    model.load_state_dict(raw, strict=True)
    model.eval()
    return model, cfg


def _batched_log_values(
    model: torch.nn.Module, points: torch.Tensor, chunk: int = 16384
) -> torch.Tensor:
    values: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, points.shape[0], chunk):
            values.append(model(points[start : start + chunk]))
    return torch.cat(values)


def _density_2d(
    model: torch.nn.Module,
    normalization_Z: float,
    half_size: float,
    resolution: int,
) -> np.ndarray:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    line = torch.linspace(-half_size, half_size, resolution, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(line, line, indexing="ij")
    points = torch.stack((xx.flatten(), yy.flatten()), dim=1)
    rho = torch.exp(2.0 * _batched_log_values(model, points)) / normalization_Z
    result = rho.reshape(resolution, resolution).detach().cpu().numpy()
    if not np.isfinite(result).all() or float(result.max()) <= 0.0:
        raise SummaryError("Non-finite or empty 2-D density generated from best checkpoint")
    return result


def _normalization_Z_2d(
    model: torch.nn.Module,
    cfg: Any,
    summary: Mapping[str, Any],
) -> float:
    """Use deterministic post-eval Z, or recompute it for reference-free 2-D."""
    recorded = summary.get("post_normalization_Z")
    if recorded is not None:
        value = float(recorded)
        if math.isfinite(value) and value > 0.0:
            return value
        raise SummaryError("Invalid deterministic post-evaluation normalization_Z")

    # The analytic beta=0 harmonic case has no DFTK reference, so the training
    # summary intentionally records null post-evaluation fields.  Reproduce the
    # configured deterministic grid rule for its visualization only.
    if int(cfg.problem.dim) != 2 or str(cfg.normalization.type).lower() != "grid":
        raise SummaryError("A 2-D grid run is required to recompute normalization_Z")
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    half = float(cfg.problem.domain_half_size)
    resolution = int(cfg.normalization.grid_resolution)
    line = torch.linspace(-half, half, resolution, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(line, line, indexing="ij")
    points = torch.stack((xx.flatten(), yy.flatten()), dim=1)
    values = torch.exp(2.0 * _batched_log_values(model, points))
    result = float(values.sum().item() * ((2.0 * half) / (resolution - 1)) ** 2)
    if not math.isfinite(result) or result <= 0.0:
        raise SummaryError("Failed to recompute a finite positive 2-D normalization_Z")
    return result


def _density_3d_slice(
    model: torch.nn.Module,
    normalization_Z: float,
    half_size: float,
    resolution: int,
    axis: int,
) -> np.ndarray:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    line = torch.linspace(-half_size, half_size, resolution, device=device, dtype=dtype)
    aa, bb = torch.meshgrid(line, line, indexing="ij")
    zero = torch.zeros_like(aa)
    if axis == 2:  # z = 0, coordinates x/y
        points = torch.stack((aa.flatten(), bb.flatten(), zero.flatten()), dim=1)
    elif axis == 1:  # y = 0, coordinates x/z
        points = torch.stack((aa.flatten(), zero.flatten(), bb.flatten()), dim=1)
    elif axis == 0:  # x = 0, coordinates y/z
        points = torch.stack((zero.flatten(), aa.flatten(), bb.flatten()), dim=1)
    else:
        raise ValueError(f"Invalid slice axis {axis}")
    rho = torch.exp(2.0 * _batched_log_values(model, points)) / normalization_Z
    result = rho.reshape(resolution, resolution).detach().cpu().numpy()
    if not np.isfinite(result).all() or float(result.max()) <= 0.0:
        raise SummaryError("Non-finite or empty 3-D slice generated from best checkpoint")
    return result


def _raw_config(run_dir: Path) -> Mapping[str, Any]:
    value = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise SummaryError(f"{run_dir / 'config.yaml'}: expected a mapping")
    return value


def _reference_path(run_dir: Path) -> Optional[Path]:
    config = _raw_config(run_dir)
    problem = config.get("problem", {})
    reference = problem.get("reference") if isinstance(problem, Mapping) else None
    candidate = reference.get("path") if isinstance(reference, Mapping) else None
    if not candidate:
        return None
    path = resolve_config_path(run_dir / "config.yaml", str(candidate))
    if path.is_file():
        return path
    raise SummaryError(f"{run_dir}: configured reference file was not found: {candidate}")


def _reference_energy(run_dir: Path) -> Optional[float]:
    path = _reference_path(run_dir)
    if path is not None:
        with np.load(path) as data:
            for key in ("E_ground", "energy"):
                if key in data:
                    value = float(data[key])
                    if not math.isfinite(value):
                        raise SummaryError(f"{path}: non-finite reference energy")
                    return value
    config = _raw_config(run_dir)
    potential = config["problem"]["potential"]
    if potential.get("type") == "harmonic" and float(potential.get("beta", 0.0)) == 0.0:
        dim = int(config["problem"]["dim"])
        omegas = [float(potential.get(f"omega_{axis}", 1.0)) for axis in "xyz"[:dim]]
        return 0.5 * sum(omegas)
    return None


def _save(fig: plt.Figure, path: Path, *, dpi: int = 300) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if not path.is_file() or path.stat().st_size < 1024:
        raise SummaryError(f"Figure export failed or produced an empty file: {path}")


def _plot_curve(
    series: Sequence[tuple[list[dict[str, Any]], str]],
    x_key: str,
    y_key: str,
    path: Path,
    *,
    xlabel: str,
    ylabel: str,
    log_y: bool = False,
    reference: Optional[float] = None,
    title: Optional[str] = None,
) -> None:
    set_plot_style()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for index, (records, label) in enumerate(series):
        xs = [float(row[x_key]) for row in records]
        ys = [float(row[y_key]) for row in records]
        ax.plot(xs, ys, lw=1.8, color=NATURE_COLORS[index % len(NATURE_COLORS)], label=label)
    if reference is not None:
        ax.axhline(reference, color="0.4", lw=1.1, ls="--", label="Reference")
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if len(series) > 1 or reference is not None:
        ax.legend(frameon=False, fontsize=8)
    ax.grid(True, ls=":", alpha=0.35)
    fig.tight_layout()
    _save(fig, path)


def _plot_ground_density(
    run_dir: Path,
    summary: Mapping[str, Any],
    path: Path,
    *,
    title: Optional[str],
    view_half: float,
    device: torch.device,
) -> None:
    model, cfg = _load_model(run_dir, device)
    normalization_Z = _normalization_Z_2d(model, cfg, summary)
    rho = _density_2d(model, normalization_Z, view_half, 240)
    set_plot_style()
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    image = ax.imshow(
        rho.T,
        origin="lower",
        extent=(-view_half, view_half, -view_half, view_half),
        cmap="inferno",
        aspect="equal",
    )
    if title:
        ax.set_title(title)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save(fig, path)


def _plot_2d_reference_comparison(
    run_dir: Path,
    summary: Mapping[str, Any],
    path: Path,
    device: torch.device,
) -> None:
    ref_path = _reference_path(run_dir)
    if ref_path is None:
        raise SummaryError(f"{run_dir}: 2-D article comparison requires a reference density")
    with np.load(ref_path) as data:
        if "density" not in data:
            raise SummaryError(f"{ref_path}: missing density array")
        reference = np.asarray(data["density"], dtype=np.float64)
    if reference.ndim != 2 or reference.shape[0] != reference.shape[1]:
        raise SummaryError(f"{ref_path}: expected a square 2-D density array")
    model, cfg = _load_model(run_dir, device)
    rho = _density_2d(
        model,
        float(summary["post_normalization_Z"]),
        float(cfg.problem.domain_half_size),
        int(reference.shape[0]),
    )
    difference = rho - reference
    vmax = max(float(reference.max()), float(rho.max()))
    limit = max(abs(float(difference.min())), abs(float(difference.max()))) or 1.0

    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2), constrained_layout=True)
    extent = (-cfg.problem.domain_half_size, cfg.problem.domain_half_size) * 2
    panels = (
        (reference, "Reference (DFTK)", "inferno", 0.0, vmax),
        (rho, "NGD", "inferno", 0.0, vmax),
        (difference, "Difference", "RdBu_r", -limit, limit),
    )
    for index, (ax, (array, title, cmap, vmin, vmax_panel)) in enumerate(zip(axes, panels)):
        image = ax.imshow(
            array.T,
            origin="lower",
            extent=extent,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax_panel,
            aspect="equal",
        )
        ax.set_title(title)
        ax.set_xlabel("$x$")
        if index == 0:
            ax.set_ylabel("$y$")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, path)


def _plot_3d_slices(
    run_dir: Path,
    summary: Mapping[str, Any],
    path: Path,
    device: torch.device,
) -> None:
    model, cfg = _load_model(run_dir, device)
    half = float(cfg.problem.domain_half_size)
    resolution = 150
    xy = _density_3d_slice(model, float(summary["post_normalization_Z"]), half, resolution, 2)
    xz = _density_3d_slice(model, float(summary["post_normalization_Z"]), half, resolution, 1)
    yz = _density_3d_slice(model, float(summary["post_normalization_Z"]), half, resolution, 0)
    line = np.linspace(-half, half, resolution)
    aa, bb = np.meshgrid(line, line, indexing="ij")
    zero = np.zeros_like(aa)
    vmax = max(float(xy.max()), float(xz.max()), float(yz.max()))
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap("inferno")

    set_plot_style()
    fig = plt.figure(figsize=(6.2, 5.0))
    ax = fig.add_subplot(111, projection="3d")
    surface_args = {"rstride": 3, "cstride": 3, "shade": False, "alpha": 0.88}
    ax.plot_surface(aa, bb, zero, facecolors=cmap(norm(xy)), **surface_args)
    ax.plot_surface(aa, zero, bb, facecolors=cmap(norm(xz)), **surface_args)
    ax.plot_surface(zero, aa, bb, facecolors=cmap(norm(yz)), **surface_args)
    ax.set(xlim=(-half, half), ylim=(-half, half), zlim=(-half, half))
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_zlabel("$z$")
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.035, pad=0.08)
    fig.tight_layout()
    _save(fig, path)


def _load_sample_tensor(path: Path, dim: int) -> np.ndarray:
    if not path.is_file():
        raise SummaryError(f"Missing best-checkpoint sample artifact: {path}")
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, torch.Tensor):
        raise SummaryError(f"{path}: expected a directly serialized torch.Tensor")
    if value.ndim != 2 or value.shape[1] != dim or value.shape[0] == 0:
        raise SummaryError(f"{path}: expected shape [N,{dim}], got {tuple(value.shape)}")
    array = value.detach().cpu().to(torch.float64).numpy()
    if not np.isfinite(array).all():
        raise SummaryError(f"{path}: sample tensor contains non-finite values")
    return array


def _load_3d_samples(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load samples frozen alongside the selected best checkpoint."""
    return (
        _load_sample_tensor(run_dir / "final_walkers.pt", 3),
        _load_sample_tensor(run_dir / "final_adis_samples.pt", 3),
    )


def _scatter_3d(
    datasets: Sequence[tuple[np.ndarray, str, str, float]],
    path: Path,
    *,
    half_size: float,
) -> None:
    set_plot_style()
    fig = plt.figure(figsize=(5.3, 4.8))
    ax = fig.add_subplot(111, projection="3d")
    for points, label, color, alpha in datasets:
        # A deterministic cap keeps PDF inclusion and rendering tractable.
        stride = max(1, math.ceil(points.shape[0] / 8000))
        shown = points[::stride]
        ax.scatter(shown[:, 0], shown[:, 1], shown[:, 2], s=5, alpha=alpha, c=color, label=label)
    ax.set(xlim=(-half_size, half_size), ylim=(-half_size, half_size), zlim=(-half_size, half_size))
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_zlabel("$z$")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def _generate_assets(
    runs_root: Path,
    summaries: Mapping[str, Mapping[str, Any]],
    staging: Path,
    device: torch.device,
) -> None:
    run = lambda name: runs_root / name

    # Main 2-D lattice convergence/density block (four figures).
    lattice_ngd = _load_records(run("2d_lattice_sobolev"))
    lattice_adam = _load_records(run("2d_lattice_adam"))
    _plot_curve(
        [(lattice_ngd, "NGD")],
        "epoch",
        "energy",
        staging / "energy_Lattice_ngd.png",
        xlabel="Epoch",
        ylabel="Energy",
        reference=_reference_energy(run("2d_lattice_sobolev")),
        title="2D optical lattice",
    )
    _plot_curve(
        [(lattice_ngd, "NGD"), (lattice_adam, "Adam")],
        "epoch",
        "local_variance",
        staging / "NGD_vs_Adam_Lattice_Tanh_10.0.png",
        xlabel="Epoch",
        ylabel="Local variance",
        log_y=True,
    )
    _plot_curve(
        [(lattice_ngd, r"$\lambda_k$")],
        "epoch",
        "damping",
        staging / "lambda_epoch.png",
        xlabel="Epoch",
        ylabel=r"Damping $\lambda_k$",
        log_y=True,
    )
    _plot_2d_reference_comparison(
        run("2d_lattice_sobolev"),
        summaries["2d_lattice_sobolev"],
        staging / "Compare_Lattice_250.png",
        device,
    )

    # Controlled Sobolev-vs-L2 comparison: two nonlinear problems x three
    # figures.
    comparisons = (
        (
            "2d_harmonic_beta_sobolev",
            "2d_harmonic_beta_l2",
            "harmonic_beta_2d",
            None,
        ),
        (
            "2d_lattice_sobolev",
            "2d_lattice_l2",
            "lattice_2d",
            None,
        ),
    )
    for sobolev_name, l2_name, prefix, title in comparisons:
        sobolev_records = _load_records(run(sobolev_name))
        l2_records = _load_records(run(l2_name))
        view_half = float(
            load_config(run(sobolev_name) / "config.yaml").problem.domain_half_size
        )
        series = [(sobolev_records, r"$a_\psi$-NGD"), (l2_records, r"$L^2$-NGD/SR")]
        _plot_ground_density(
            run(sobolev_name),
            summaries[sobolev_name],
            staging / f"{prefix}_ground_density.png",
            title=title,
            view_half=view_half,
            device=device,
        )
        _plot_curve(
            series,
            "wall_clock",
            "energy",
            staging / f"{prefix}_energy_vs_wallclock.png",
            xlabel="Wall-clock time (s)",
            ylabel="Energy",
            reference=_reference_energy(run(sobolev_name)),
        )
        _plot_curve(
            series,
            "wall_clock",
            "local_variance",
            staging / f"{prefix}_local_variance_vs_wallclock.png",
            xlabel="Wall-clock time (s)",
            ylabel="Local variance",
            log_y=True,
        )

    # 3-D ADIS visualization block (three figures) using samples frozen with
    # the selected best checkpoint.
    lattice_3d_dir = run("3d_lattice_sobolev")
    lattice_3d_summary = summaries["3d_lattice_sobolev"]
    _plot_3d_slices(
        lattice_3d_dir,
        lattice_3d_summary,
        staging / "1_Ground_State_Density_Slices.png",
        device,
    )
    walkers, adis = _load_3d_samples(lattice_3d_dir)
    half_size = float(load_config(lattice_3d_dir / "config.yaml").problem.domain_half_size)
    _scatter_3d(
        [(walkers, "MCMC walkers", "#4DBBD5", 0.30)],
        staging / "2_MCMC_Walkers.png",
        half_size=half_size,
    )
    _scatter_3d(
        [
            (walkers, "Wavefunction proxy", "#3C5488", 0.18),
            (adis, "ADIS samples", "#E64B35", 0.18),
        ],
        staging / "3_Z_Integration_Coverage.png",
        half_size=half_size,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "figures" / "main_article"
    )
    args = parser.parse_args()
    if not args.runs_root.is_dir():
        raise SummaryError(f"Runs root does not exist: {args.runs_root}")

    # Validate the complete canonical set before spending time on model loads.
    summaries = {
        spec.name: summarize_run(args.runs_root, spec)
        for spec in RUN_SPECS
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory(
        prefix=".generate-main-figures-", dir=args.output_dir.parent
    ) as temporary:
        staging = Path(temporary)
        _generate_assets(args.runs_root, summaries, staging, device)
        generated = {path.name for path in staging.iterdir() if path.is_file()}
        expected = set(ASSET_NAMES)
        if generated != expected:
            raise SummaryError(
                f"Internal asset manifest mismatch; missing={sorted(expected - generated)}, "
                f"unexpected={sorted(generated - expected)}"
            )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name in ASSET_NAMES:
            (staging / name).replace(args.output_dir / name)

    print(
        json.dumps(
            {
                "output_dir": args.output_dir.as_posix(),
                "asset_count": len(ASSET_NAMES),
                "assets": list(ASSET_NAMES),
                "excluded": [
                    "external norm-DNN baselines",
                    "Julia EARCG warm start",
                    "supplementary studies",
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
