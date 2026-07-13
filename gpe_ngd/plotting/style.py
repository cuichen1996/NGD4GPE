"""Shared matplotlib / seaborn style (Nature-journal look)."""
from __future__ import annotations

import matplotlib as mpl
import seaborn as sns

NATURE_COLORS = ["#4DBBD5", "#E64B35", "#00A087", "#3C5488", "#F39B7F"]


def set_plot_style() -> None:
    sns.set_context("paper", font_scale=1.4)
    sns.set_style("ticks")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.titlesize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "lines.linewidth": 1.5,
            "lines.markersize": 5,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "image.cmap": "inferno",
            "figure.figsize": (8, 6),
            "figure.autolayout": False,
        }
    )
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=NATURE_COLORS)
