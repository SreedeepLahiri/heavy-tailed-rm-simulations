"""
experiment4_noise_robustness.py
Experiment 4: Noise Robustness.
Compares Pareto (alpha=1.5), Student-t (nu=1.5), symmetric alpha-stable
(alpha=1.5), and a Gaussian baseline.

Plots log-log escape curves P(sup_{n<=k<=N} |theta_k| >= eps) vs n for each
noise distribution.
"""

import numpy as np
import matplotlib.pyplot as plt

from common import (
    pareto_noise,
    student_t_noise,
    stable_noise,
    gaussian_noise,
    simulate_paths,
    escape_probability_curve,
)

ALPHA = 1.5
NU = 1.5
GAUSSIAN_SIGMA = 1.0
BETA = 0.85
C = 0.5
MU = 1.0
EPS = 1.0

N = 50000
M = 2000
SEED = 20261215

NOISE_SPECS = {
    "Pareto (alpha=1.5)": lambda size, r: pareto_noise(size, ALPHA, r),
    "Student-t (nu=1.5)": lambda size, r: student_t_noise(size, NU, r),
    "Alpha-stable (alpha=1.5)": lambda size, r: stable_noise(size, ALPHA, r),
    "Gaussian (baseline)": lambda size, r: gaussian_noise(size, GAUSSIAN_SIGMA, r),
}


def main():
    rng = np.random.default_rng(SEED)
    n_values = np.unique(np.logspace(1, 3, 40).astype(int))

    fig, ax = plt.subplots(figsize=(7, 5))

    results = {}
    for label, noise_fn in NOISE_SPECS.items():
        theta, _ = simulate_paths(N, M, C, BETA, MU, noise_fn, rng)
        probs = escape_probability_curve(theta, EPS, n_values)
        results[label] = probs
        ax.loglog(n_values, np.clip(probs, 1e-6, None), 'o-', markersize=3, label=label)

    slope_ref = 1.0 - ALPHA * BETA
    ax.set_xlabel("n (log scale)")
    ax.set_ylabel("Escape probability (log scale)")
    ax.set_title(f"Experiment 4: Noise Robustness (beta={BETA}, "
                 f"reference slope={slope_ref:.3f})")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig("experiment4_noise_robustness.png", dpi=150)
    plt.close(fig)

    safe_keys = {
        label: label.replace(" ", "_").replace("(", "").replace(")", "")
                     .replace("=", "").replace(".", "").replace(",", "")
        for label in results
    }
    np.savez(
        "experiment4_results.npz",
        n_values=n_values,
        **{safe_keys[label]: arr for label, arr in results.items()},
    )


if __name__ == "__main__":
    main()
