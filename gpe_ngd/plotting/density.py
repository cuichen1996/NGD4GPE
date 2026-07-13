"""Density comparison plots for 2-D and 3-D problems.

Public entry points
-------------------
plot_density_comparison()        live model + Z tensor  (used during training)
load_and_plot_density()          single run dir, dispatches to 2-D or 3-D
plot_density_comparison_pair()   two run dirs (sobolev vs L²) in one figure
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable

from .style import set_plot_style


# ---------------------------------------------------------------------------
# Private helpers — shared
# ---------------------------------------------------------------------------

def _resolve_ref_path(
    candidate: Union[str, Path], run_dir: Path
) -> Optional[Path]:
    """Resolve a reference path from the run config and its ancestors."""
    from ..config import resolve_config_path

    c = Path(candidate)
    resolved = resolve_config_path(run_dir / "config.yaml", c)
    return resolved if resolved.is_file() else None


def _load_model(run_dir: Path, device: torch.device) -> nn.Module:
    """Rebuild model from config.yaml and load best_model.pt (or latest ckpt)."""
    from ..config import load_config
    from ..models import build_model

    cfg = load_config(run_dir / "config.yaml")
    model = build_model(cfg.model, cfg.problem.dim).to(device)

    model_path = run_dir / "best_model.pt"
    if not model_path.exists():
        ckpts = sorted(run_dir.glob("ckpt_epoch*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No best_model.pt or checkpoints in {run_dir}")
        model_path = ckpts[-1]

    raw = torch.load(model_path, map_location=device, weights_only=True)
    state = raw.get("model_state", raw)
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def _add_panel(ax, data, title, cmap, extent, vmin=None, vmax=None,
               label=None, xlabel="$x$", ylabel="$y$"):
    """Imshow panel with colorbar; return the AxesImage."""
    im = ax.imshow(data.T, extent=extent, origin="lower",
                   cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_title(title, fontsize=8, pad=4)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.tick_params(labelsize=6)
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="5%", pad=0.04)
    cbar = plt.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=6)
    if label:
        ax.text(-0.18, 1.07, label, transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top", ha="right")
    return im


# ---------------------------------------------------------------------------
# Private helpers — 2-D
# ---------------------------------------------------------------------------

def _compute_Z(
    model: nn.Module,
    L: float,
    res: int,
    device: torch.device,
    chunk: int = 8192,
) -> torch.Tensor:
    """Riemann-sum normalization on a uniform res×res grid."""
    lin = torch.linspace(-L, L, res, device=device, dtype=torch.get_default_dtype())
    Xg, Yg = torch.meshgrid(lin, lin, indexing="ij")
    pts = torch.stack([Xg.flatten(), Yg.flatten()], dim=1)
    d_area = ((2.0 * L) / (res - 1)) ** 2
    with torch.no_grad():
        u_sq = sum(
            torch.exp(2.0 * model(pts[i : i + chunk])).sum()
            for i in range(0, pts.shape[0], chunk)
        )
    return (u_sq * d_area).detach()


def _eval_density(
    model: nn.Module,
    Z: torch.Tensor,
    L: float,
    res: int,
    device: torch.device,
    chunk: int = 8192,
) -> np.ndarray:
    """Evaluate |ψ|²/Z on a uniform res×res grid, return (res, res) array."""
    lin = torch.linspace(-L, L, res, device=device, dtype=torch.get_default_dtype())
    X, Y = torch.meshgrid(lin, lin, indexing="ij")
    pts = torch.stack([X.flatten(), Y.flatten()], dim=1)
    with torch.no_grad():
        log_u = torch.cat([model(pts[i : i + chunk]) for i in range(0, pts.shape[0], chunk)])
    return (torch.exp(2.0 * log_u) / Z).reshape(res, res).cpu().numpy()


# ---------------------------------------------------------------------------
# Private helpers — 3-D
# ---------------------------------------------------------------------------

def _compute_Z_3d(
    model: nn.Module,
    L: float,
    res_1d: int,
    device: torch.device,
    chunk: int = 8192,
) -> torch.Tensor:
    """Riemann-sum normalization on a uniform res_1d³ grid (3-D)."""
    lin = torch.linspace(-L, L, res_1d, device=device, dtype=torch.get_default_dtype())
    Xg, Yg, Zg = torch.meshgrid(lin, lin, lin, indexing="ij")
    pts = torch.stack([Xg.flatten(), Yg.flatten(), Zg.flatten()], dim=1)
    d_vol = ((2.0 * L) / (res_1d - 1)) ** 3
    with torch.no_grad():
        u_sq = sum(
            torch.exp(2.0 * model(pts[i : i + chunk])).sum()
            for i in range(0, pts.shape[0], chunk)
        )
    return (u_sq * d_vol).detach()


def _eval_density_3d_slice(
    model: nn.Module,
    Z: torch.Tensor,
    L: float,
    res: int,
    device: torch.device,
    axis: int = 2,
    chunk: int = 8192,
) -> np.ndarray:
    """Evaluate |ψ|²/Z on the mid-plane perpendicular to *axis*, return (res, res) array.

    axis=2 (z=0): rows=x, cols=y
    axis=1 (y=0): rows=x, cols=z
    axis=0 (x=0): rows=y, cols=z
    """
    lin = torch.linspace(-L, L, res, device=device, dtype=torch.get_default_dtype())
    A, B = torch.meshgrid(lin, lin, indexing="ij")
    C = torch.zeros_like(A)

    if axis == 2:   # z=0
        pts = torch.stack([A.flatten(), B.flatten(), C.flatten()], dim=1)
    elif axis == 1:  # y=0
        pts = torch.stack([A.flatten(), C.flatten(), B.flatten()], dim=1)
    else:            # x=0
        pts = torch.stack([C.flatten(), A.flatten(), B.flatten()], dim=1)

    with torch.no_grad():
        log_u = torch.cat([model(pts[i : i + chunk]) for i in range(0, pts.shape[0], chunk)])
    return (torch.exp(2.0 * log_u) / Z).reshape(res, res).cpu().numpy()


def _load_run(run_dir: Path, chunk: int = 8192):
    """Load model, Z, reference density from a run directory.

    Returns dict with keys: model, Z, cfg, ref_density, ref_path, res, L, dim, device
    For dim=3, ref_density is a (N,N,N) array (or None) and Z is computed on a 50³ grid.
    """
    from ..utils.device import pick_device
    device = pick_device()
    torch.set_default_dtype(torch.float64)

    model, cfg = _load_model(run_dir, device)
    L = cfg.problem.domain_half_size
    dim = cfg.problem.dim

    # Resolve reference
    ref_density = None
    ref_path = None
    if cfg.problem.reference is not None and cfg.problem.reference.path:
        ref_path = _resolve_ref_path(cfg.problem.reference.path, run_dir)
        if ref_path is not None:
            data = np.load(str(ref_path))
            ref_density = data.get("density")

    if dim == 3:
        res = ref_density.shape[0] if ref_density is not None else 60
        # Use a coarser grid (50³) for Z to keep it fast
        z_res = min(50, res)
        Z = _compute_Z_3d(model, L, z_res, device, chunk)
        return {
            "model": model, "Z": Z, "cfg": cfg,
            "ref_density": ref_density,
            "ref_path": ref_path,
            "res": res, "L": L, "dim": dim, "device": device,
        }

    # --- dim == 2 path ---
    res = ref_density.shape[0] if ref_density is not None else cfg.normalization.grid_resolution
    Z = _compute_Z(model, L, res, device, chunk)

    return {
        "model": model, "Z": Z, "cfg": cfg,
        "ref_density": ref_density,
        "ref_path": ref_path,
        "res": res, "L": L, "dim": dim, "device": device,
    }


# ---------------------------------------------------------------------------
# Public: core plot for 2-D (used during training)
# ---------------------------------------------------------------------------

def plot_density_comparison(
    model: nn.Module,
    Z: torch.Tensor,
    reference_path: Optional[Path],
    domain_half: float,
    dim: int,
    output_path: Optional[Path] = None,
    resolution: Optional[int] = None,
    chunk: int = 8192,
) -> Optional[Path]:
    """Single-model 3-panel comparison (a) ref, (b) NN, (c) diff.  2-D only."""
    if dim != 2:
        return None

    set_plot_style()
    device = next(model.parameters()).device
    L = domain_half

    ref_density: Optional[np.ndarray] = None
    if reference_path is not None and Path(reference_path).exists():
        data = np.load(str(reference_path))
        ref_density = data.get("density")

    res = resolution or (ref_density.shape[0] if ref_density is not None else 150)
    rho_nn = _eval_density(model, Z, L, res, device, chunk)
    model.train()

    n_panels = 3 if ref_density is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(2.6 * n_panels, 2.8),
                             constrained_layout=True)
    if n_panels == 1:
        axes = [axes]
    extent = [-L, L, -L, L]

    if ref_density is not None:
        if ref_density.shape[0] != res:
            from scipy.ndimage import zoom
            ref_density = zoom(ref_density, res / ref_density.shape[0], order=1)

        vmax_d = float(max(ref_density.max(), rho_nn.max()))
        _add_panel(axes[0], ref_density, "Reference (DFTK)", "inferno", extent,
                   vmin=0, vmax=vmax_d, label="(a)")
        _add_panel(axes[1], rho_nn, "NGD", "inferno", extent,
                   vmin=0, vmax=vmax_d, label="(b)")

        diff = rho_nn - ref_density
        lim = max(abs(diff.min()), abs(diff.max())) or 1.0
        _add_panel(axes[2], diff, "Difference", "RdBu_r", extent,
                   vmin=-lim, vmax=lim, label="(c)")

        ref_norm = float(np.sqrt(np.sum(ref_density ** 2)))
        l2_err = float(np.sqrt(np.sum(diff ** 2))) / (ref_norm + 1e-30)
        fig.suptitle(f"Density L² relative error: {l2_err:.4e}", fontsize=9, y=1.02)
    else:
        _add_panel(axes[0], rho_nn, "NN Density", "inferno", extent, label="(a)")

    out = output_path or Path("density_comparison.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Public: 3-D slice comparison (ref | NN | diff) × 3 orthogonal slices
# ---------------------------------------------------------------------------

def plot_density_comparison_3d(
    model: nn.Module,
    Z: torch.Tensor,
    ref_density_3d: Optional[np.ndarray],
    domain_half: float,
    output_path: Optional[Path] = None,
    resolution: Optional[int] = None,
    chunk: int = 8192,
) -> Path:
    """3-D density figure: three orthogonal mid-plane slices vs DFTK reference.

    Layout (3 rows × 3 cols when reference available, 3 rows × 1 col otherwise):

        axis  | (a) Reference  (b) NGD     (c) Difference
        z = 0 |   [x–y plane]
        y = 0 |   [x–z plane]
        x = 0 |   [y–z plane]

    Axes labels and slice titles are set per row.
    """
    set_plot_style()
    device = next(model.parameters()).device
    L = domain_half

    has_ref = ref_density_3d is not None
    res = resolution or (ref_density_3d.shape[0] if has_ref else 80)

    # Evaluate NN slices
    slices_nn = [
        _eval_density_3d_slice(model, Z, L, res, device, axis=2, chunk=chunk),  # z=0
        _eval_density_3d_slice(model, Z, L, res, device, axis=1, chunk=chunk),  # y=0
        _eval_density_3d_slice(model, Z, L, res, device, axis=0, chunk=chunk),  # x=0
    ]
    model.train()

    # Extract reference slices at the mid-plane index
    if has_ref:
        ref = ref_density_3d
        mid = ref.shape[0] // 2
        slices_ref = [
            ref[:, :, mid],   # z=0: x–y
            ref[:, mid, :],   # y=0: x–z
            ref[mid, :, :],   # x=0: y–z
        ]
        # Rescale reference to match NN resolution if needed
        if ref.shape[0] != res:
            from scipy.ndimage import zoom
            scale = res / ref.shape[0]
            slices_ref = [zoom(s, scale, order=1) for s in slices_ref]
    else:
        slices_ref = [None, None, None]

    # Slice metadata
    slice_info = [
        {"title": "$z = 0$",  "xlabel": "$x$", "ylabel": "$y$"},
        {"title": "$y = 0$",  "xlabel": "$x$", "ylabel": "$z$"},
        {"title": "$x = 0$",  "xlabel": "$y$", "ylabel": "$z$"},
    ]
    n_cols = 3 if has_ref else 1
    n_rows = 3
    extent = [-L, L, -L, L]

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(2.8 * n_cols, 2.8 * n_rows),
                             constrained_layout=True)
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    # Panel labels (a)–(i)
    label_idx = 0

    l2_errors = []
    for row, (rho_nn, rho_ref, info) in enumerate(zip(slices_nn, slices_ref, slice_info)):
        panel_label = lambda: f"({'abcdefghi'[label_idx]})"

        if has_ref:
            vmax_d = float(max(rho_ref.max(), rho_nn.max()))
            diff = rho_nn - rho_ref
            lim = max(abs(diff.min()), abs(diff.max())) or 1.0

            ref_norm = float(np.sqrt(np.sum(rho_ref ** 2)))
            l2_err = float(np.sqrt(np.sum(diff ** 2))) / (ref_norm + 1e-30)
            l2_errors.append(l2_err)

            _add_panel(axes[row, 0], rho_ref,
                       f"Reference (DFTK) — {info['title']}", "inferno", extent,
                       vmin=0, vmax=vmax_d,
                       label=f"({'abcdefghi'[label_idx]})",
                       xlabel=info["xlabel"], ylabel=info["ylabel"])
            label_idx += 1

            _add_panel(axes[row, 1], rho_nn,
                       f"NGD — {info['title']}", "inferno", extent,
                       vmin=0, vmax=vmax_d,
                       label=f"({'abcdefghi'[label_idx]})",
                       xlabel=info["xlabel"], ylabel=info["ylabel"])
            label_idx += 1

            _add_panel(axes[row, 2], diff,
                       f"Difference  ε={l2_err:.2e}", "RdBu_r", extent,
                       vmin=-lim, vmax=lim,
                       label=f"({'abcdefghi'[label_idx]})",
                       xlabel=info["xlabel"], ylabel=info["ylabel"])
            label_idx += 1
        else:
            _add_panel(axes[row, 0], rho_nn,
                       f"NGD — {info['title']}", "inferno", extent,
                       label=f"({'abcdefghi'[label_idx]})",
                       xlabel=info["xlabel"], ylabel=info["ylabel"])
            label_idx += 1

    if has_ref and l2_errors:
        mean_err = float(np.mean(l2_errors))
        fig.suptitle(
            f"3-D density slices — L² relative error (mean over slices): {mean_err:.4e}",
            fontsize=9,
        )

    out = output_path or Path("density_comparison_3d.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Public: single run dir
# ---------------------------------------------------------------------------

def load_and_plot_density(
    run_dir: Path,
    output_path: Optional[Path] = None,
    chunk: int = 8192,
) -> Optional[Path]:
    """Load best model from *run_dir*, plot density comparison (2-D or 3-D)."""
    run_dir = Path(run_dir)
    if not (run_dir / "config.yaml").exists():
        raise FileNotFoundError(f"config.yaml not found in {run_dir}")

    d = _load_run(run_dir, chunk)

    if d["dim"] == 2:
        out = output_path or run_dir / "density_comparison.png"
        return plot_density_comparison(
            d["model"], d["Z"], d["ref_path"],
            domain_half=d["L"],
            dim=d["dim"],
            output_path=out,
            resolution=d["res"],
            chunk=chunk,
        )

    if d["dim"] == 3:
        out = output_path or run_dir / "density_comparison_3d.png"
        return plot_density_comparison_3d(
            d["model"], d["Z"], d["ref_density"],
            domain_half=d["L"],
            output_path=out,
            resolution=d["res"],
            chunk=chunk,
        )

    return None


# ---------------------------------------------------------------------------
# Public: two-run comparison (sobolev vs L²)
# ---------------------------------------------------------------------------

def plot_density_comparison_pair(
    run_dir_1: Path,
    run_dir_2: Path,
    output_path: Optional[Path] = None,
    labels: tuple[str, str] = ("$a_\\psi$ (Sobolev)", "$L^2$ (SR)"),
    chunk: int = 8192,
) -> Optional[Path]:
    """Compare two trained models in one figure (2-D or 3-D).

    2-D layout (reference spans the full left column):
        (a) Reference | (b) <label 1>  | (c) <label 2>
                      | (d) Δ label 1  | (e) Δ label 2

    3-D: shows the z=0 mid-plane slice in the same 2×3 layout.
    """
    run_dir_1 = Path(run_dir_1)
    run_dir_2 = Path(run_dir_2)

    d1 = _load_run(run_dir_1, chunk)
    d2 = _load_run(run_dir_2, chunk)

    if d1["dim"] != d2["dim"]:
        return None

    dim = d1["dim"]
    L = d1["L"]
    device = d1["device"]

    if dim == 2:
        return _pair_plot_2d(d1, d2, L, device, labels, output_path, chunk)
    if dim == 3:
        return _pair_plot_3d(d1, d2, L, device, labels, output_path, chunk)
    return None


def _pair_plot_2d(d1, d2, L, device, labels, output_path, chunk):
    """Internal: 2×3 comparison figure for 2-D runs."""
    ref_density = d1["ref_density"] if d1["ref_density"] is not None else d2["ref_density"]
    res = d1["res"]

    rho1 = _eval_density(d1["model"], d1["Z"], L, res, device, chunk)
    rho2 = _eval_density(d2["model"], d2["Z"], L, res, device, chunk)

    if ref_density is not None and ref_density.shape[0] != res:
        from scipy.ndimage import zoom
        ref_density = zoom(ref_density, res / ref_density.shape[0], order=1)

    vmax_d = float(max(
        (ref_density.max() if ref_density is not None else 0),
        rho1.max(), rho2.max(),
    ))
    diff1 = rho1 - ref_density if ref_density is not None else rho1
    diff2 = rho2 - ref_density if ref_density is not None else rho2
    diff_lim = max(abs(diff1.min()), abs(diff1.max()),
                   abs(diff2.min()), abs(diff2.max())) or 1.0

    ref_norm = float(np.sqrt(np.sum(ref_density ** 2))) if ref_density is not None else 1.0
    err1 = float(np.sqrt(np.sum(diff1 ** 2))) / (ref_norm + 1e-30)
    err2 = float(np.sqrt(np.sum(diff2 ** 2))) / (ref_norm + 1e-30)

    set_plot_style()
    extent = [-L, L, -L, L]

    fig = plt.figure(figsize=(9.0, 5.2))
    gs = GridSpec(2, 3, figure=fig,
                  hspace=0.42, wspace=0.50,
                  left=0.06, right=0.97, top=0.91, bottom=0.09)
    ax_ref = fig.add_subplot(gs[:, 0])
    ax_d1  = fig.add_subplot(gs[0, 1])
    ax_d2  = fig.add_subplot(gs[0, 2])
    ax_df1 = fig.add_subplot(gs[1, 1])
    ax_df2 = fig.add_subplot(gs[1, 2])

    if ref_density is not None:
        _add_panel(ax_ref, ref_density, "Reference (DFTK)", "inferno", extent,
                   vmin=0, vmax=vmax_d, label="(a)", ylabel="$y$")
    else:
        ax_ref.axis("off")
        ax_ref.text(0.5, 0.5, "No reference", transform=ax_ref.transAxes,
                    ha="center", va="center", fontsize=9)

    _add_panel(ax_d1, rho1, labels[0], "inferno", extent, vmin=0, vmax=vmax_d, label="(b)")
    _add_panel(ax_d2, rho2, labels[1], "inferno", extent, vmin=0, vmax=vmax_d, label="(c)")
    _add_panel(ax_df1, diff1, f"$\\Delta$ {labels[0]}", "RdBu_r", extent,
               vmin=-diff_lim, vmax=diff_lim, label="(d)")
    _add_panel(ax_df2, diff2, f"$\\Delta$ {labels[1]}", "RdBu_r", extent,
               vmin=-diff_lim, vmax=diff_lim, label="(e)")

    if ref_density is not None:
        fig.suptitle(
            f"Density L² error — {labels[0]}: {err1:.3e}   |   {labels[1]}: {err2:.3e}",
            fontsize=9, y=0.98,
        )

    out = output_path or Path("density_comparison_pair.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _pair_plot_3d(d1, d2, L, device, labels, output_path, chunk):
    """Internal: 2×3 comparison figure for 3-D runs (z=0 mid-plane slice)."""
    res = d1["res"]

    rho1 = _eval_density_3d_slice(d1["model"], d1["Z"], L, res, device, axis=2, chunk=chunk)
    rho2 = _eval_density_3d_slice(d2["model"], d2["Z"], L, res, device, axis=2, chunk=chunk)

    ref_density_3d = d1["ref_density"] if d1["ref_density"] is not None else d2["ref_density"]
    ref_slice = None
    if ref_density_3d is not None:
        mid = ref_density_3d.shape[0] // 2
        ref_slice = ref_density_3d[:, :, mid]
        if ref_density_3d.shape[0] != res:
            from scipy.ndimage import zoom
            ref_slice = zoom(ref_slice, res / ref_density_3d.shape[0], order=1)

    vmax_d = float(max(
        (ref_slice.max() if ref_slice is not None else 0),
        rho1.max(), rho2.max(),
    ))
    diff1 = rho1 - ref_slice if ref_slice is not None else rho1
    diff2 = rho2 - ref_slice if ref_slice is not None else rho2
    diff_lim = max(abs(diff1.min()), abs(diff1.max()),
                   abs(diff2.min()), abs(diff2.max())) or 1.0

    ref_norm = float(np.sqrt(np.sum(ref_slice ** 2))) if ref_slice is not None else 1.0
    err1 = float(np.sqrt(np.sum(diff1 ** 2))) / (ref_norm + 1e-30)
    err2 = float(np.sqrt(np.sum(diff2 ** 2))) / (ref_norm + 1e-30)

    set_plot_style()
    extent = [-L, L, -L, L]

    fig = plt.figure(figsize=(9.0, 5.2))
    gs = GridSpec(2, 3, figure=fig,
                  hspace=0.42, wspace=0.50,
                  left=0.06, right=0.97, top=0.91, bottom=0.09)
    ax_ref = fig.add_subplot(gs[:, 0])
    ax_d1  = fig.add_subplot(gs[0, 1])
    ax_d2  = fig.add_subplot(gs[0, 2])
    ax_df1 = fig.add_subplot(gs[1, 1])
    ax_df2 = fig.add_subplot(gs[1, 2])

    if ref_slice is not None:
        _add_panel(ax_ref, ref_slice, "Reference (DFTK)\n$z=0$ slice",
                   "inferno", extent, vmin=0, vmax=vmax_d,
                   label="(a)", xlabel="$x$", ylabel="$y$")
    else:
        ax_ref.axis("off")
        ax_ref.text(0.5, 0.5, "No reference", transform=ax_ref.transAxes,
                    ha="center", va="center", fontsize=9)

    _add_panel(ax_d1, rho1, f"{labels[0]}\n$z=0$ slice", "inferno", extent,
               vmin=0, vmax=vmax_d, label="(b)", xlabel="$x$", ylabel="$y$")
    _add_panel(ax_d2, rho2, f"{labels[1]}\n$z=0$ slice", "inferno", extent,
               vmin=0, vmax=vmax_d, label="(c)", xlabel="$x$", ylabel="$y$")
    _add_panel(ax_df1, diff1, f"$\\Delta$ {labels[0]}", "RdBu_r", extent,
               vmin=-diff_lim, vmax=diff_lim, label="(d)", xlabel="$x$", ylabel="$y$")
    _add_panel(ax_df2, diff2, f"$\\Delta$ {labels[1]}", "RdBu_r", extent,
               vmin=-diff_lim, vmax=diff_lim, label="(e)", xlabel="$x$", ylabel="$y$")

    if ref_slice is not None:
        fig.suptitle(
            f"3-D density ($z=0$ slice) — {labels[0]}: {err1:.3e}   |   {labels[1]}: {err2:.3e}",
            fontsize=9, y=0.98,
        )

    out = output_path or Path("density_comparison_pair_3d.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
