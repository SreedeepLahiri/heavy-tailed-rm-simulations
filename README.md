# heavy-tailed-rm-simulations
Supplementary Python code and Matplotlib/numpy plots for Monte Carlo simulations as described in research paper.

Simulation code and figures accompanying:

> **Sreedeep Lahiri**, *"Sharp Non-Asymptotic Escape Bounds for $d$-Dimensional Nonlinear Heavy-Tailed Robbins–Monro Stochastic Approximation"*, Zenodo (Dec. 30, 2026).  
> DOI: [10.5281/zenodo.25797575](https://doi.org/10.5281/zenodo.25797575)

## Contents
- `experimentation/` — Python scripts for Experiments 1–10 (linear 1D and $d$-dimensional nonlinear Robbins–Monro Monte Carlo simulations) and saved `.npz` outputs.
- `figures/` — Generated plots used in the manuscript (e.g., `fig10_beta1_threshold.pdf`).

## Requirements
- Python 3.x
- `numpy`, `scipy`, `matplotlib`

Install dependencies with:
```bash
pip install numpy scipy matplotlib
```

## Repoducibility
- All experiments use the fixed random seed 20261215 for reproducibility. Run any script directly from the experimentation/ folder.

## License
- Code is released under the MIT License.
