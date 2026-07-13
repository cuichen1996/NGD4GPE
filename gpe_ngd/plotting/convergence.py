"""Energy / residual convergence plot (vs epoch and vs wall-clock)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

from ..utils.logging import JSONMetricLogger
from .style import set_plot_style, NATURE_COLORS


def plot_convergence(
    run_dir: Path,
    output_path: Optional[Path] = None,
    x_axis: str = "epoch",  # "epoch" | "wall_clock"
) -> Path:
    """Generate energy + residual twin-axis plot for a single run."""
    set_plot_style()
    records = [r for r in JSONMetricLogger.load(run_dir) if "record_type" not in r]
    if not records:
        raise FileNotFoundError(f"No metrics.jsonl found in {run_dir}")

    x_key = "epoch" if x_axis == "epoch" else "wall_clock"
    xs = [r[x_key] for r in records]
    energies = [r["energy"] for r in records]
    residuals = [r["local_variance"] for r in records]

    fig, ax1 = plt.subplots(figsize=(8, 6))
    c_e, c_r = NATURE_COLORS[3], NATURE_COLORS[1]

    ax1.plot(xs, energies, color=c_e, linewidth=2, label="Energy")
    ax1.set_ylabel("Energy", color=c_e, fontweight="bold")
    ax1.set_xlabel("Epoch" if x_axis == "epoch" else "Wall-clock (s)", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=c_e)

    ax2 = ax1.twinx()
    ax2.plot(xs, residuals, color=c_r, linestyle="--", linewidth=2,
             label=r"Residual $\mathrm{Var}[\mu_L]$")
    ax2.set_ylabel("Local variance (log)", color=c_r, fontweight="bold")
    ax2.set_yscale("log")
    ax2.tick_params(axis="y", labelcolor=c_r)

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False)
    ax1.set_title(f"Convergence — {run_dir.name}", fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.5)

    out = output_path or run_dir / f"convergence_{x_axis}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_lambda(
    run_dir: Path,
    output_path: Optional[Path] = None,
    x_axis: str = "epoch",  # "epoch" | "wall_clock"
) -> Path:
    """Plot damping λ vs epoch (or wall-clock) for a single run."""
    set_plot_style()
    records = [r for r in JSONMetricLogger.load(run_dir) if "record_type" not in r]
    if not records:
        raise FileNotFoundError(f"No metrics.jsonl found in {run_dir}")

    x_key = "epoch" if x_axis == "epoch" else "wall_clock"
    xs = [r[x_key] for r in records]
    lambdas = [r["damping"] for r in records]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(xs, lambdas, color=NATURE_COLORS[3], linewidth=2, label=r"Damping $\lambda_k$")
    ax.set_xlabel(
        "Epochs" if x_axis == "epoch" else "Wall-clock time (s)",
        fontsize=24,
    )
    ax.set_ylabel(r"Damping $\lambda_k$", fontsize=24)
    ax.set_yscale("log")
    ax.tick_params(direction="in", top=True, right=True, labelsize=22)
    ax.legend(frameon=False, loc="upper right", fontsize=22)

    out = output_path or run_dir / f"lambda_{x_axis}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
