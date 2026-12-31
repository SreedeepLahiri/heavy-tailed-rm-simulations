"""
experiment3_rd_l2_failure.py
-----------------------------
Show that L2 fails
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common_rd import (
    simulate_norms, escape_probability, print_sanity_check, Timer,
    PLOT_PALETTE, SEED, EPS_DEFAULT,
)

D = 5
ALPHA = 1.5
BETA = 0.85
C = 0.25
M = 3000
N = 5000
HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    print_sanity_check(d=D, alpha=ALPHA, beta=BETA, c=C)

    with Timer("experiment3_rd_l2_failure"):
        norms = simulate_norms(M=M, N=N, d=D, c=C, beta=BETA,
                                noise_kind="pareto",
                                noise_kwargs={"alpha": ALPHA, "scale": 1.0},
                                seed=SEED, trial_chunk=500)
        # Left panel: empirical second moment per step n = 1..N (plus n=0 at theta*=0)
        second_moment = np.mean(norms ** 2, axis=0)  # shape (N,)
        second_moment_full = np.concatenate(([0.0], second_moment))  # prepend n=0
        n_axis_full = np.arange(0, N + 1)

        # Right panel: escape probability, n in [10, N], 35 log-spaced points
        n_points_right = np.unique(np.round(np.logspace(np.log10(10), np.log10(N), 35)).astype(int))
        escape_probs = escape_probability(norms, n_points_right, eps=EPS_DEFAULT)

    print(f"  max second moment observed: {second_moment.max():.3e} at n={np.argmax(second_moment) + 1}")
    print(f"  median second moment: {np.median(second_moment):.3e}")
    print(f"  escape prob at n=10: {escape_probs[0]:.4f}, at n={N}: {escape_probs[-1]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    axes[0].plot(n_axis_full, second_moment_full, linewidth=0.7,
                 color=PLOT_PALETTE["empirical"])
    axes[0].set_xlabel("n")
    axes[0].set_ylabel("Empirical second moment (1/M) sum ||theta_n||_2^2")
    axes[0].set_title("Left: L2 statistic (wild spikes, infinite-variance noise)")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].loglog(n_points_right, escape_probs, marker="o", markersize=4,
                   linewidth=1.5, color=PLOT_PALETTE["lower"])
    axes[1].set_xlabel("n (log scale)")
    axes[1].set_ylabel("Empirical escape probability (log scale)")
    axes[1].set_title("Right: escape probability (smooth decay to 0)")
    axes[1].grid(True, which="both", linestyle=":", alpha=0.5)

    fig.suptitle(f"Exp 3: L2 Failure vs. Escape-Prob Smoothness (d={D}, alpha={ALPHA}, "
                 f"beta={BETA}, M={M}, N={N})")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fig.savefig(os.path.join(HERE, "experiment3_rd_l2_failure.png"), dpi=300)
    np.savez(os.path.join(HERE, "experiment3_rd_l2_failure.npz"),
             n_axis_second_moment=n_axis_full, second_moment=second_moment_full,
             n_points_escape=n_points_right, escape_probs=escape_probs)
    print("Saved experiment3_rd_l2_failure.png and .npz")
