# Archived notebook implementation

These notebooks contain the original research workflow that preceded the
modular `gpe_ngd` package and command-line interface. They are retained for
provenance and for workflows that still depend on Julia or external solvers.

For the supported Python experiments, use the configurations and CLI described
in the repository root `readme.md`. The notebooks are not invoked by
`scripts/run_main_experiments.sh` and are not required for the 12 package-native
main runs.

- `2d_DFTK.ipynb` generates 2D DFTK reference solutions.
- `2d_VMC_NGD.ipynb`, `3d_VMC_NGD.ipynb`, and `10d_VMC_NGD.ipynb` contain the
  earlier neural VMC implementations.
- `3d_Accelerating_with_NN_Warm_Start.ipynb` and
  `3d_NN_initial_EARCG.ipynb` contain the Julia/EARCG warm-start workflow and
  require its external dependencies.
