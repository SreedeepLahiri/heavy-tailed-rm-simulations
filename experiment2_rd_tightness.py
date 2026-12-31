"""
experiment2_rd_tightness.py
---------------------------
Log-log tightness check
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common_rd import (
    simulate_norms, escape_probability, theorem2_upper_bound,
    theorem3_lower_bound, reference_slope_line, assert_theorem2_weights,
    fit_loglog_slope, print_sanity_check, Timer, PLOT_PALETTE, SEED, EPS_DEFAULT,
)

D = 5
ALPHA = 1.5
BETA = 0.85
C = 0.25
M = 3000
N = 20000
N_POINTS = np.unique(np.round(np.logspace(np.log10(10), np.log10(1000), 35)).astype(int))
HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    print_sanity_check(d=D, alpha=ALPHA, beta=BETA, c=C)
    print(f"alpha*beta = {ALPHA * BETA:.4f}  (theoretical slope = {1 - ALPHA * BETA:.4f})")
    assert_theorem2_weights(N_POINTS, c=C, beta=BETA, alpha=ALPHA)

    with Timer("experiment2_rd_tightness"):
        norms = simulate_norms(M=M, N=N, d=D, c=C, beta=BETA,
                                noise_kind="pareto",
                                noise_kwargs={"alpha": ALPHA, "scale": 1.0},
                                seed=SEED, trial_chunk=500)
        empirical = escape_probability(norms, N_POINTS, eps=EPS_DEFAULT)
        upper = theorem2_upper_bound(N_POINTS, d=D, c=C, beta=BETA, alpha=ALPHA, eps=EPS_DEFAULT)
        lower = theorem3_lower_bound(N_POINTS, d=D, alpha=ALPHA, beta=BETA, c=C, eps=EPS_DEFAULT)
        ref = reference_slope_line(N_POINTS, alpha=ALPHA, beta=BETA,
                                    anchor_n=N_POINTS[0], anchor_val=empirical[0])

    n_violations = np.sum(empirical > upper + 1e-9)
    n_below_lower = np.sum(empirical < lower - 1e-9)
    n_vacuous = np.sum(upper > 1.0)
    print(f"  Points where empirical > upper bound: {n_violations}/{len(N_POINTS)}")
    print(f"  Points where empirical < lower bound: {n_below_lower}/{len(N_POINTS)}")
    print(f"  Points where upper bound itself exceeds 1 (vacuous, K_eff=O(d)): {n_vacuous}/{len(N_POINTS)}")

    slope, intercept = fit_loglog_slope(N_POINTS, empirical, n_min=100, n_max=1000)
    print(f"  Fitted log-log slope (n in [100,1000]): {slope:.4f}  "
          f"(theoretical: {1 - ALPHA * BETA:.4f})")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(N_POINTS, empirical, marker="o", markersize=4, linewidth=1.5,
               color=PLOT_PALETTE["empirical"], label="Empirical escape prob.")
    ax.loglog(N_POINTS, upper, linestyle="--", linewidth=1.8,
               color=PLOT_PALETTE["upper"], label="Theorem 2 Upper(n)")
    ax.loglog(N_POINTS, lower, linestyle="-.", linewidth=1.8,
               color=PLOT_PALETTE["lower"], label="Theorem 3 Lower(n)")
    ax.loglog(N_POINTS, ref, linestyle=":", linewidth=1.5,
              color=PLOT_PALETTE["reference"],
              label=f"Reference n^{{{1 - ALPHA * BETA:.3f}}} (anchored)")
    ax.set_xlabel("n (log scale)")
    ax.set_ylabel("Escape probability (log scale)")
    ax.set_title(f"Exp 2: Tightness (d={D}, alpha={ALPHA}, beta={BETA}, "
                 f"M={M}, N={N})")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", frameon=True, fontsize=9)
    fig.tight_layout()

    fig.savefig(os.path.join(HERE, "experiment2_rd_tightness.png"), dpi=300)
    np.savez(os.path.join(HERE, "experiment2_rd_tightness.npz"),
             n_points=N_POINTS, empirical=empirical, upper=upper, lower=lower,
             reference=ref, fitted_slope=slope, theoretical_slope=1 - ALPHA * BETA)
    print("Saved experiment2_rd_tightness.png and .npz. Dope.")
