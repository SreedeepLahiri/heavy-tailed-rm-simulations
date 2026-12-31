"""
experiment2_theory_vs_empirical.py
Experiment 2: Log-Log Tightness.
Pareto noise (alpha=1.5, beta=0.85, alpha*beta=1.275); M=5000 trials, N=5000.
"""

import numpy as np
import matplotlib.pyplot as plt

from common import (
    pareto_noise,
    simulate_paths,
    cumulative_contraction,
    theorem2_upper_bound,
    theorem3_lower_bound,
    escape_probability_curve,
)

ALPHA = 1.5
BETA = 0.85
K = 1.0
K_LOW = 1.0
C = 0.5
MU = 1.0
EPS = 1.0

N = 50000
M = 5000
SEED = 20261215


def main():
    rng = np.random.default_rng(SEED)

    noise_fn = lambda size, r: pareto_noise(size, ALPHA, r)
    theta, gamma = simulate_paths(N, M, C, BETA, MU, noise_fn, rng)
    P = cumulative_contraction(gamma, MU)

    n_values = np.unique(np.logspace(1, 3, 40).astype(int))

    empirical = escape_probability_curve(theta, EPS, n_values)
    upper = theorem2_upper_bound(n_values, P, gamma, ALPHA, BETA, C, MU, EPS, K)
    lower = theorem3_lower_bound(n_values, ALPHA, BETA, C, EPS, K_LOW)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(n_values, np.clip(empirical, 1e-6, None), 'o-', markersize=3, label="Empirical")
    ax.loglog(n_values, upper, '--', label="Theorem 2 Upper(n)")
    ax.loglog(n_values, lower, ':', label="Theorem 3 Lower(n)")

    slope_ref = 1.0 - ALPHA * BETA
    anchor = empirical[empirical > 0][0] if np.any(empirical > 0) else upper[0]
    anchor_n = n_values[empirical > 0][0] if np.any(empirical > 0) else n_values[0]
    ref_const = anchor / (anchor_n ** slope_ref)
    ax.loglog(n_values, ref_const * n_values ** slope_ref, 'k-.', alpha=0.6,
               label=f"reference slope n^{{{slope_ref:.3f}}}")

    ax.set_xlabel("n (log scale)")
    ax.set_ylabel("Escape probability (log scale)")
    ax.set_title("Experiment 2: Log-Log Tightness (Pareto, alpha=1.5, beta=0.85)")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig("experiment2_log_log_tightness.png", dpi=150)
    plt.close(fig)

    np.savez(
        "experiment2_results.npz",
        n_values=n_values,
        empirical=empirical,
        upper=upper,
        lower=lower,
    )


if __name__ == "__main__":
    main()
