"""
experiment3_l2_failure.py
Experiment 3: L2 Failure vs Pathwise Convergence.
Same alpha*beta > 1 Pareto regime as Experiment 2 (alpha=1.5, beta=0.85).
"""

import numpy as np
import matplotlib.pyplot as plt

from common import pareto_noise, simulate_paths, escape_probability_curve

ALPHA = 1.5
BETA = 0.85
C = 0.5
MU = 1.0
EPS = 1.0

N = 5000
M = 5000
SEED = 20261215


def main():
    rng = np.random.default_rng(SEED)

    noise_fn = lambda size, r: pareto_noise(size, ALPHA, r)
    theta, _ = simulate_paths(N, M, C, BETA, MU, noise_fn, rng)

    n_axis = np.arange(0, N + 1)
    second_moment = np.mean(theta ** 2, axis=0)

    n_values = np.unique(np.logspace(1, np.log10(N), 40).astype(int))
    escape_probs = escape_probability_curve(theta, EPS, n_values)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(n_axis, second_moment, lw=0.8)
    ax1.set_xlabel("n")
    ax1.set_ylabel(r"$(1/M) \sum_m \theta_n^{(m)2}$")
    ax1.set_title("Sample Second Moment")
    ax1.grid(True, ls="--", alpha=0.4)

    ax2.plot(n_values, escape_probs, 'o-', markersize=3)
    ax2.set_xlabel("n")
    ax2.set_ylabel("Empirical P(sup_{n <= k <= N} |theta_k| >= eps)")
    ax2.set_title("Escape Probability")
    ax2.grid(True, ls="--", alpha=0.4)

    fig.suptitle("Experiment 3: L2 Failure vs Pathwise Convergence "
                 f"(Pareto, alpha={ALPHA}, beta={BETA})")
    fig.tight_layout()
    fig.savefig("experiment3_l2_failure.png", dpi=150)
    plt.close(fig)

    np.savez(
        "experiment3_results.npz",
        n_axis=n_axis,
        second_moment=second_moment,
        n_values=n_values,
        escape_probs=escape_probs,
    )


if __name__ == "__main__":
    main()
