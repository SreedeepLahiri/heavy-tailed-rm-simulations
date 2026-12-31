"""
experiment5_dimension_scaling.py
----------------------------------------
Dimension-scaling test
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

ALPHA = 1.5
BETA = 0.85
C = 0.25
D_VALUES = [1, 2, 5, 10, 20, 50]
M = 1500
N = 15000
N_POINTS = np.unique(np.round(np.logspace(np.log10(10), np.log10(1000), 35)).astype(int))
HERE = os.path.dirname(os.path.abspath(__file__))

FIXED_N_CANDIDATES = [150, 200, 250, 300, 500, 800]
EPS_CANDIDATES = [1.0, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.5, 3.0, 4.0]
TARGET_WINDOW = (0.05, 0.85)

if __name__ == "__main__":
    print_sanity_check(d=5, alpha=ALPHA, beta=BETA, c=C)

    colors = [PLOT_PALETTE["empirical"], PLOT_PALETTE["upper"], PLOT_PALETTE["lower"],
              PLOT_PALETTE["extra1"], PLOT_PALETTE["extra2"], PLOT_PALETTE["extra3"]]

    all_norms = {}
    left_curves = {}
    with Timer("experiment5_dimension_scaling"):
        for d in D_VALUES:
            norms = simulate_norms(M=M, N=N, d=d, c=C, beta=BETA,
                                    noise_kind="pareto",
                                    noise_kwargs={"alpha": ALPHA, "scale": 1.0},
                                    seed=SEED, trial_chunk=500)
            probs = escape_probability(norms, N_POINTS, eps=EPS_DEFAULT)
            left_curves[d] = probs
            all_norms[d] = norms
            print(f"  d={d}: P(n=10)={probs[0]:.4f}, P(n=1000)={probs[-1]:.4f}")


    best = None  # (n_outside, max_overshoot, fixed_n, eps, probs)
    for fixed_n in FIXED_N_CANDIDATES:
        for eps in EPS_CANDIDATES:
            probs_at_n = np.array([
                escape_probability(all_norms[d], [fixed_n], eps=eps)[0] for d in D_VALUES
            ])
            below = np.maximum(TARGET_WINDOW[0] - probs_at_n, 0)
            above = np.maximum(probs_at_n - TARGET_WINDOW[1], 0)
            n_outside = int(np.sum((probs_at_n < TARGET_WINDOW[0]) | (probs_at_n > TARGET_WINDOW[1])))
            overshoot = float(np.sum(below) + np.sum(above))
            key = (n_outside, overshoot)
            if best is None or key < (best[0], best[1]):
                best = (n_outside, overshoot, fixed_n, eps, probs_at_n)

    n_outside, overshoot, chosen_n, chosen_eps, right_probs = best
    if n_outside == 0:
        print(f"  Right panel uses n={chosen_n}, eps={chosen_eps} "
              f"(all {len(D_VALUES)} points land in {TARGET_WINDOW})")
    else:
        flagged = [d for d, p in zip(D_VALUES, right_probs)
                   if p < TARGET_WINDOW[0] or p > TARGET_WINDOW[1]]
        print(f"  NOTE: best achievable fit is n={chosen_n}, eps={chosen_eps}, with "
              f"{n_outside}/{len(D_VALUES)} point(s) outside {TARGET_WINDOW} (d={flagged}). ")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for d, color in zip(D_VALUES, colors):
        axes[0].loglog(N_POINTS, left_curves[d], marker="o", markersize=3,
                       linewidth=1.5, color=color, label=f"d={d}")
    axes[0].set_xlabel("n (log scale)")
    axes[0].set_ylabel("Escape probability (log scale)")
    axes[0].set_title("Left: escape prob vs n across d (parallel slopes)")
    axes[0].grid(True, which="both", linestyle=":", alpha=0.5)
    axes[0].legend(loc="lower left", fontsize=8)

    d_arr = np.array(D_VALUES, dtype=float)
    axes[1].loglog(d_arr, right_probs, marker="o", markersize=6,
                   linewidth=0, color=PLOT_PALETTE["empirical"], label="Empirical")
    ref_line = right_probs[0] * (d_arr / d_arr[0])
    axes[1].loglog(d_arr, np.clip(ref_line, 0, 1.0), linestyle=":",
                   color=PLOT_PALETTE["reference"], label="Linear O(d) reference")
    axes[1].set_xlabel("d (log scale)")
    axes[1].set_ylabel(f"Escape prob at n={chosen_n}, eps={chosen_eps} (log scale)")
    axes[1].set_title("Right: escape prob at fixed n vs d (Corollary 2)")
    axes[1].grid(True, which="both", linestyle=":", alpha=0.5)
    axes[1].legend(loc="upper left", fontsize=9)

    fig.suptitle(f"Exp 5: Dimension Scaling (alpha={ALPHA}, beta={BETA}, M={M}, N={N})")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fig.savefig(os.path.join(HERE, "experiment5_dimension_scaling.png"), dpi=300)
    np.savez(os.path.join(HERE, "experiment5_dimension_scaling.npz"),
             n_points=N_POINTS, d_values=d_arr, chosen_n=chosen_n, chosen_eps=chosen_eps,
             right_probs=right_probs,
             **{f"left_probs_d_{d}": left_curves[d] for d in D_VALUES})
    print("Saved experiment5_dimension_scaling.png and .npz")
