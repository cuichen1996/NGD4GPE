"""Command-line interface for :mod:`gpe_ngd`."""
from __future__ import annotations

import argparse
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpe_ngd", description="Projected Sobolev NGD for GPE"
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    train_parser = subcommands.add_parser("train", help="Run a training experiment")
    train_parser.add_argument(
        "--config", required=True, type=Path, help="YAML experiment configuration"
    )
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="new output directory (defaults to the configured run directory)",
    )
    train_parser.add_argument(
        "--seed", type=int, default=None, help="override experiment.seed"
    )

    compare_parser = subcommands.add_parser(
        "compare", help="Compare two or more runs"
    )
    compare_parser.add_argument("run_dirs", nargs="+", type=Path)
    compare_parser.add_argument("--output-dir", required=True, type=Path)
    compare_parser.add_argument("--labels", nargs="*", default=None)
    compare_parser.add_argument(
        "--ref-energy",
        type=float,
        default=None,
        help=(
            "Ground-state energy reference line for the energy panels "
            "(for example, harmonic-trap analytic E_0)"
        ),
    )
    compare_parser.add_argument(
        "--ref-energy-from",
        type=Path,
        default=None,
        help=(
            "Read the reference energy (E_ground) from a DFTK .npz instead "
            "of passing it literally; ignored if --ref-energy is given"
        ),
    )

    plot_parser = subcommands.add_parser(
        "plot", help="Re-generate plots for an existing run"
    )
    plot_parser.add_argument("run_dir", type=Path)
    plot_parser.add_argument(
        "--figures",
        default="all",
        choices=["all", "convergence", "density"],
        help="Which figures to generate (default: all)",
    )
    return parser


def cmd_train(args: argparse.Namespace) -> None:
    from .experiment import run_experiment

    run_experiment(args.config, output_dir=args.output_dir, seed=args.seed)


def cmd_compare(args: argparse.Namespace) -> None:
    from .plotting.multirun import compare_runs
    from .utils.logging import setup_console_logger

    setup_console_logger()
    labels = args.labels or [directory.name for directory in args.run_dirs]
    if len(labels) != len(args.run_dirs):
        raise ValueError("--labels must provide exactly one label per run directory")
    reference_energy = args.ref_energy
    if reference_energy is None and args.ref_energy_from is not None:
        import numpy as np

        data = np.load(str(args.ref_energy_from))
        key = "E_ground" if "E_ground" in data else "energy"
        reference_energy = float(data[key])
    outputs = compare_runs(
        args.run_dirs,
        labels,
        args.output_dir,
        ref_energy=reference_energy,
    )
    from loguru import logger

    for output in outputs:
        logger.info(f"Saved: {output}")


def cmd_plot(args: argparse.Namespace) -> None:
    from loguru import logger

    from .utils.logging import setup_console_logger

    setup_console_logger()
    run_dir = args.run_dir
    figures = args.figures

    if figures in ("all", "convergence"):
        from .plotting.convergence import plot_convergence, plot_lambda

        for x_axis in ["epoch", "wall_clock"]:
            output = plot_convergence(run_dir, x_axis=x_axis)
            logger.info(f"Saved: {output}")
        for x_axis in ["epoch", "wall_clock"]:
            output = plot_lambda(run_dir, x_axis=x_axis)
            logger.info(f"Saved: {output}")

    if figures in ("all", "density"):
        from .plotting.density import load_and_plot_density

        try:
            output = load_and_plot_density(run_dir)
            if output is not None:
                logger.info(f"Saved: {output}")
            else:
                logger.info("Density plot skipped (dim != 2 or no model found).")
        except FileNotFoundError as error:
            logger.warning(f"Density plot skipped: {error}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "train":
        cmd_train(args)
    elif args.command == "compare":
        cmd_compare(args)
    elif args.command == "plot":
        cmd_plot(args)


if __name__ == "__main__":
    main()
