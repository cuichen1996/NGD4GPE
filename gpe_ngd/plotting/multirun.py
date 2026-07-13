"""Multi-run comparisons versus epoch and wall-clock time."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Optional

import matplotlib.pyplot as plt

from ..utils.logging import JSONMetricLogger
from .style import set_plot_style, NATURE_COLORS


def compare_runs(
    run_dirs: Sequence[Path],
    labels: Sequence[str],
    output_dir: Path,
    ref_energy: Optional[float] = None,
) -> list[Path]:
    """Generate overlay comparison plots for multiple runs.

    Produces four comparison panels:
      1. energy_vs_epoch.png
      2. energy_vs_wallclock.png
      3. local_variance_vs_epoch.png
      4. local_variance_vs_wallclock.png

    If ``ref_energy`` is given (the analytic ground-state energy of the harmonic
    trap, E_0 = Σ_d ω_d/2 at β=0, or a DFTK reference for the optical lattice),
    a horizontal dashed line is drawn on the two energy panels so both methods
    can be seen converging to the same ground-truth value.
    """
    set_plot_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records = [
        [r for r in JSONMetricLogger.load(Path(d)) if "record_type" not in r]
        for d in run_dirs
    ]
    colors = NATURE_COLORS

    def _make_plot(
        metric_key: str,
        x_key: str,
        ylabel: str,
        xlabel: str,
        filename: str,
        logy: bool = False,
        ref_line: Optional[float] = None,
    ) -> Optional[Path]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, (records, label) in enumerate(zip(all_records, labels)):
            xs = [r[x_key] for r in records
                  if r.get(metric_key) is not None and r.get(x_key) is not None]
            ys = [r[metric_key] for r in records
                  if r.get(metric_key) is not None and r.get(x_key) is not None]
            if not xs:
                continue
            ax.plot(xs, ys, color=colors[i % len(colors)], label=label, linewidth=1.8)
        if ref_line is not None:
            ax.axhline(ref_line, color="0.4", linestyle="--", linewidth=1.2,
                       label=r"Reference $E_0$")
        ax.set_xlabel(xlabel, fontweight="bold")
        ax.set_ylabel(ylabel, fontweight="bold")
        if logy:
            ax.set_yscale("log")
        ax.legend(frameon=False)
        ax.grid(True, linestyle=":", alpha=0.4)
        out = output_dir / filename
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out

    produced: list[Path] = [
        _make_plot("energy", "epoch", "Energy", "Epoch",
                   "energy_vs_epoch.png", ref_line=ref_energy),
        _make_plot("energy", "wall_clock", "Energy", "Wall-clock (s)",
                   "energy_vs_wallclock.png", ref_line=ref_energy),
        _make_plot("local_variance", "epoch", "Local variance", "Epoch",
                   "local_variance_vs_epoch.png", logy=True),
        _make_plot("local_variance", "wall_clock", "Local variance", "Wall-clock (s)",
                   "local_variance_vs_wallclock.png", logy=True),
    ]
    return [p for p in produced if p is not None]
