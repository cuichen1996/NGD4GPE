# NGD4GPE

[![arXiv](https://img.shields.io/badge/arXiv-2512.11339-b31b1b.svg)](https://arxiv.org/abs/2512.11339)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation of *Projected Sobolev Natural Gradient Descent for
Neural Variational Monte Carlo Solution of the Gross--Pitaevskii Equation*.
The current implementation is organized as a Python package with a command-line
interface. The original notebook implementation is retained in
[`old notebook/`](old%20notebook/) for reference only.

## Installation

Python 3.9 or newer and PyTorch 2.1 or newer are required. From a source clone:

```bash
python -m pip install -e .
```

CUDA is strongly recommended and is required by the released full-size
experiment launcher.

## Command-line interface

Run one configuration with either the module or installed console command:

```bash
python -m gpe_ngd train --config configs/2d_lattice_sobolev.yaml
gpe-ngd train --config configs/2d_lattice_sobolev.yaml
```

Use `--output-dir PATH` and `--seed INTEGER` to override the configured output
directory or random seed. Existing nonempty output directories are rejected so
artifacts from separate experiments cannot be mixed.

Plot or compare completed runs with:

```bash
python -m gpe_ngd plot runs/2d_lattice_sobolev
python -m gpe_ngd compare RUN_A RUN_B --output-dir figures/comparison
```

The equivalent Python entry point returns the trained model and metric history:

```python
import gpe_ngd

history = gpe_ngd.train(
    config="configs/2d_lattice_sobolev.yaml",
    output_dir="runs/2d_lattice_sobolev",
)
```

## Released experiment configurations

The package-native main experiment set contains 12 runs:

- `2d_lattice_sobolev.yaml`, `2d_lattice_adam.yaml`, and
  `2d_lattice_l2.yaml` for the 2D optical-lattice study;
- `2d_harmonic_beta_sobolev.yaml` and `2d_harmonic_beta_l2.yaml` for the
  nonlinear harmonic Sobolev-versus-$L^2$ comparison;
- `3d_lattice_sobolev.yaml` and `3d_lattice_grid_sobolev.yaml` for the 3D
  ADIS-versus-grid comparison;
- `d4_sobolev_nofff.yaml` through `d8_sobolev_nofff.yaml` for the
  high-dimensional scaling study.

Reference solutions under `data/` are included and used for deterministic
post-training error evaluation.

The released low-dimensional Sobolev configurations use the explicit score and
mixed-derivative representation together with Nyström-preconditioned PCG. The
$d=4,\ldots,8$ configurations use the fully implicit Sobolev operator, which
materializes neither the score Jacobian nor the mixed-derivative tensor. The
implementation also provides `hybrid_implicit` for operator-level comparisons.

## Reproducing the package-native main experiments

Run the complete suite sequentially on one physical GPU so all reported
wall-clock comparisons use the same device:

```bash
bash scripts/run_main_experiments.sh --gpu 0
```

The launcher validates all configurations before starting, records the Python,
PyTorch, CUDA, GPU, Git, and source-hash provenance, rejects incomplete runs,
and refuses to overwrite an existing output directory. Useful options include:

```bash
bash scripts/run_main_experiments.sh --dry-run
bash scripts/run_main_experiments.sh --python /path/to/python --gpu 1
bash scripts/run_main_experiments.sh --output-dir runs/main_release
```

Each invocation creates `runs/main_experiments_<timestamp>/` by default. It
contains the 12 run directories, strict CSV/JSON/LaTeX summary rows under
`summary/`, and 13 run-derived manuscript figures under `figures/`.

Post-processing can also be invoked independently:

```bash
python scripts/summarize_main_experiments.py \
  --runs-root runs/main_experiments_TIMESTAMP \
  --output-dir runs/main_experiments_TIMESTAMP/summary

python scripts/generate_main_figures.py \
  --runs-root runs/main_experiments_TIMESTAMP \
  --output-dir runs/main_experiments_TIMESTAMP/figures
```

The one-command suite covers the experiments implemented natively by this
Python package. It does not recreate external norm-DNN baselines, the Julia
EARCG warm-start workflow, dense resource-table ablations, or supplementary
studies. Those workflows require external implementations or the archived
notebooks and are intentionally not presented as part of the one-command run.

## Tests

Install the development dependencies and run:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The regression tests compare explicit, hybrid-implicit, and fully implicit
Sobolev matrix-vector products and exercise the Nyström-PCG path.

## Citation

```bibtex
@article{bao2025projected,
  title   = {Projected Sobolev Natural Gradient Descent for Neural Variational
             Monte Carlo Solution of the Gross--Pitaevskii Equation},
  author  = {Bao, Chenglong and Cui, Chen and Jiang, Kai and Shu, Shi},
  journal = {arXiv preprint arXiv:2512.11339},
  year    = {2025}
}
```

## License

This project is released under the [MIT License](LICENSE).
