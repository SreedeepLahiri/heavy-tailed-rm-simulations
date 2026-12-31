"""
experiment1_phase_transition.py
Experiment 1: Phase Transition.
Pareto noise (alpha=1.5, K=1); sweep beta in {0.5, 0.67, 0.8, 1.0};
c=0.5, mu=1.0, eps=1.0.

Plots empirical P(sup_{n<=k<=N} |theta_k| >= eps) vs n for each beta.
"""

import numpy as np
import matplotlib.pyplot as plt

from common import (
    pareto_noise, simulate_paths, escape_probability_curve,
    cumulative_contraction, theorem2_upper_bound, theorem3_lower_bound,
)

ALPHA = 1.5
K = 1.0
C = 0.5
MU = 1.0
EPS = 1.0
BETAS = [0.5, 0.67, 0.8, 1.0]

N = 50000
M = 2000
SEED = 20261215


def main():
    rng = np.random.default_rng(SEED)
    n_values = np.unique(np.logspace(1, 3, 40).astype(int))

    fig, ax = plt.subplots(figsize=(7, 5))

    results = {}
    for beta in BETAS:
        noise_fn = lambda size, r: pareto_noise(size, ALPHA, r)
        theta, gamma = simulate_paths(N, M, C, beta, MU, noise_fn, rng)
        probs = escape_probability_curve(theta, EPS, n_values)
        results[beta] = probs
        ab = ALPHA * beta
        line, = ax.plot(n_values, probs, marker='o', markersize=3,
                label=f"beta={beta} (alpha*beta={ab:.3f})")

    ax.set_xlabel("n")
    ax.set_ylabel("Empirical P(sup_{n <= k <= N} |theta_k| >= eps)")
    ax.set_title("Experiment 1: Phase Transition (Pareto, alpha=1.5)")
    ax.axhline(1.0, color='gray', linestyle=':', alpha=0.6, label="Theorem 3 (alpha*beta <= 1)")
    ax.legend()
    ax.grid(True, which="both", ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig("experiment1_phase_transition.png", dpi=150)
    plt.close(fig)

    np.savez("experiment1_results.npz", n_values=n_values,
              betas=np.array(BETAS),
              **{f"probs_beta_{b}": v for b, v in results.items()})


if __name__ == "__main__":
    main()
