"""
experiment4_rd_noise_robustness.py
------------------------------------
Comparing across noise distributions
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common_rd import (
    simulate_norms, escape_probability, fit_loglog_slope, print_sanity_check,
    Timer, PLOT_PALETTE, SEED, EPS_DEFAULT,
)

D = 5
BETA = 0.85
C = 0.25
M = 2000
N = 20000
ALPHA_FOR_SANITY = 1.5
N_POINTS = np.unique(np.round(np.logspace(np.log10(10), np.log10(1000), 35)).astype(int))
HERE = os.path.dirname(os.path.abspath(__file__))

NOISE_CONFIGS = [
    ("Symmetric Pareto (alpha=1.5)", "pareto", {"alpha": 1.5, "scale": 1.0}, PLOT_PALETTE["empirical"]),
    ("Student-t (nu=1.5)", "student_t", {"nu": 1.5}, PLOT_PALETTE["upper"]),
    ("Symmetric alpha-stable (alpha=1.5)", "alpha_stable", {"alpha": 1.5, "scale": 1.0}, PLOT_PALETTE["extra1"]),
    ("Gaussian (sigma=1.0)", "gaussian", {"sigma": 1.0}, PLOT_PALETTE["extra2"]),
]

if __name__ == "__main__":
    print_sanity_check(d=D, alpha=ALPHA_FOR_SANITY, beta=BETA, c=C)

    fig, ax = plt.subplots(figsize=(8, 6))
    results = {}

    with Timer("experiment4_rd_noise_robustness"):
        for label, kind, kwargs, color in NOISE_CONFIGS:
            norms = simulate_norms(M=M, N=N, d=D, c=C, beta=BETA,
                                    noise_kind=kind, noise_kwargs=kwargs,
                                    seed=SEED, trial_chunk=500)
            probs = escape_probability(norms, N_POINTS, eps=EPS_DEFAULT)
            probs_clipped = np.clip(probs, 1e-6, None)
            results[kind] = probs_clipped
            slope, _ = fit_loglog_slope(N_POINTS, probs_clipped, n_min=100, n_max=1000)
            print(f"  {label}: P(n=10)={probs_clipped[0]:.4g}, P(n=1000)={probs_clipped[-1]:.4g}, "
                  f"fitted slope={slope:.4f}")
            ax.loglog(N_POINTS, probs_clipped, marker="o", markersize=3,
                      linewidth=1.5, color=color, label=label)

    ax.set_xlabel("n (log scale)")
    ax.set_ylabel("Empirical escape probability (log scale, clipped at 1e-6)")
    ax.set_title(f"Exp 4: Noise Robustness (d={D}, beta={BETA}, M={M}, N={N})")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", frameon=True, fontsize=9)
    fig.tight_layout()

    fig.savefig(os.path.join(HERE, "experiment4_rd_noise_robustness.png"), dpi=300)
    np.savez(os.path.join(HERE, "experiment4_rd_noise_robustness.npz"),
             n_points=N_POINTS, **results)
    print("Saved experiment4_rd_noise_robustness.png and .npz")
