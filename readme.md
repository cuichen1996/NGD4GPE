

# Projected Sobolev Natural Gradient Descent for the Gross–Pitaevskii Equation

[![arXiv](https://img.shields.io/badge/arXiv-2512.11339-b31b1b.svg)](http://arxiv.org/abs/2512.11339)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the official implementation of the paper **"Projected Sobolev Natural Gradient Descent for the Gross–Pitaevskii Equation"**. The code is provided as Jupyter Notebooks, utilizing a hybrid workflow with **Julia** (for DFTK-based reference solutions) and **Python** (for Neural Network VMC solvers).

## Usage

### 1. 2D Experiments
**Step 1: Generate Reference Solution (Julia)**  
Open and run the `2d_DFTK.ipynb` notebook using a Julia kernel. This will generate the ground truth data file `dftk_2D_kappa_250.npz`.

**Step 2: Neural Network Solver (Python)**  
Open and run `2d_VMC_NGD.ipynb` using a Python kernel to perform the neural network calculation.

### 2. 3D Experiments
**Step 1: Generate Reference Solution (Julia)**  
Open `3d_Accelerating_with_NN_Warm_Start.ipynb` (Julia kernel). Execute the relevant cells to generate the reference file `dftk_3D_BCZ_kappa_200.npz`.

**Step 2: Neural Network Solver (Python)**  
Open and run `3d_VMC_NGD.ipynb` (Python kernel) to train the neural network and obtain the approximate solution.

**Step 3: Test NN Warm Start (Julia)**  
Return to `3d_Accelerating_with_NN_Warm_Start.ipynb`. Execute the full workflow to test the acceleration performance using the trained neural network as a warm start initialization.

### 3. High-Dimensional Experiments
**Step 1: Neural Network Solver (Python)**  
Open `10d_VMC_NGD.ipynb` using a Python kernel. 
*   **Configuration:** You can adjust the problem dimension by modifying the `DIM` variable within the notebook cells before running.

## Citation

```bibtex
@article{bao2025projected,
  title={Projected Sobolev Natural Gradient Descent for Neural Variational Monte Carlo Solution of the Gross-Pitaevskii Equation},
  author={Bao, Chenglong and Cui, Chen and Jiang, Kai and Shu, Shi},
  journal={arXiv preprint arXiv:2512.11339},
  year={2025}
}
```

