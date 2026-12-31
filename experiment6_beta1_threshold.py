"""
experiment6_beta1_threshold.py
---------------------------------------
beta=1.0 threshold test
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common_rd import (
    simulate_norms, escape_probability, compute_burn_in_j, print_sanity_check,
    Timer, PLOT_PALETTE, SEED, EPS_DEFAULT,
)

ALPHA = 1.5
BETA = 1.0
D = 5
C = 0.25
M = 2000
N = 20000
MU_C_VALUES = [0.2, 0.5, 0.9]
MU_C_LABELS = {0.2: "below both", 0.5: "between", 0.9: "above both"}
THRESH_LINEAR = 1 - 1.0 / ALPHA       # 1/3
THRESH_NONLINEAR = 2 * (1 - 1.0 / ALPHA)  # 2/3
N_POINTS = np.unique(np.round(np.logspace(np.log10(20), np.log10(1000), 35)).astype(int))
HERE = os.path.dirname(os.path.abspath(__file__))

NONLINEAR_MU, NONLINEAR_L = 1.0, 2.0  # fixed nonlinear drift constants

if __name__ == "__main__":
    print_sanity_check(d=D, alpha=ALPHA, beta=BETA, c=C)
    print(f"Corollary 1 (linear) threshold: 1 - 1/alpha = {THRESH_LINEAR:.4f}")
    print(f"Theorem 2 (nonlinear) threshold: 2*(1-1/alpha) = {THRESH_NONLINEAR:.4f}")

    with Timer("experiment6_beta1_threshold"):
        # Fixed nonlinear reference curve (mu=1.0, L=2.0, mu*c=0.25 -- below both thresholds)
        norms_nl = simulate_norms(M=M, N=N, d=D, c=C, beta=BETA,
                                   noise_kind="pareto",
                                   noise_kwargs={"alpha": ALPHA, "scale": 1.0},
                                   seed=SEED, trial_chunk=500, mu_override=None)
        nonlinear_probs = escape_probability(norms_nl, N_POINTS, eps=EPS_DEFAULT)
        print(f"  Nonlinear reference (mu=1.0, L=2.0, mu*c={NONLINEAR_MU * C:.3f}): "
              f"P(n=20)={nonlinear_probs[0]:.4f}, P(n=1000)={nonlinear_probs[-1]:.4f}")

        linear_results = {}
        for mu_c in MU_C_VALUES:
            mu = mu_c / C  
            L_linear = mu  
            h(theta)=mu*theta
            j_star = compute_burn_in_j(mu=mu, L=L_linear, c=C, beta=BETA)
            gamma_cap_from = j_star if j_star > 1 else None
            if gamma_cap_from is not None:
                print(f"  mu_c={mu_c} ({MU_C_LABELS[mu_c]}): mu={mu:.3f}, "
                      f"gamma_1={C:.3f} > mu/L^2={mu / L_linear**2:.3f} -> "
                      f"burn-in for j < {j_star}")
            else:
                print(f"  mu_c={mu_c} ({MU_C_LABELS[mu_c]}): mu={mu:.3f}, "
                      f"gamma_1 <= mu/L^2 holds from j=1, no burn-in")

            norms_lin = simulate_norms(M=M, N=N, d=D, c=C, beta=BETA,
                                        noise_kind="pareto",
                                        noise_kwargs={"alpha": ALPHA, "scale": 1.0},
                                        seed=SEED, trial_chunk=500,
                                        mu_override=mu, gamma_cap_from=gamma_cap_from)
            probs = escape_probability(norms_lin, N_POINTS, eps=EPS_DEFAULT)
            linear_results[mu_c] = probs
            print(f"    -> P(n=20)={probs[0]:.4f}, P(n=1000)={probs[-1]:.4f}")

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    colors = [PLOT_PALETTE["empirical"], PLOT_PALETTE["upper"], PLOT_PALETTE["extra1"]]
    for mu_c, color in zip(MU_C_VALUES, colors):
        ax.loglog(N_POINTS, linear_results[mu_c], marker="o", markersize=3, linewidth=1.5,
                  color=color, label=f"Linear, mu*c={mu_c} ({MU_C_LABELS[mu_c]})")
    ax.loglog(N_POINTS, nonlinear_probs, marker="s", markersize=3, linewidth=1.8,
              color=PLOT_PALETTE["lower"], linestyle="--",
              label=f"Nonlinear reference (mu*c={NONLINEAR_MU * C:.2f})")

    ax.set_xlabel("n (log scale)")
    ax.set_ylabel("Empirical escape probability (log scale)")
    ax.set_title(f"Exp 6: beta=1 Threshold Test (d={D}, alpha={ALPHA}, M={M}, N={N})\n"
                 f"Corollary 1 threshold={THRESH_LINEAR:.3f}, Theorem 2 threshold={THRESH_NONLINEAR:.3f}")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", frameon=True, fontsize=8.5)
    fig.tight_layout()

    fig.savefig(os.path.join(HERE, "experiment6_beta1_threshold.png"), dpi=300)
    np.savez(os.path.join(HERE, "experiment6_beta1_threshold.npz"),
             n_points=N_POINTS, nonlinear_probs=nonlinear_probs,
             thresh_linear=THRESH_LINEAR, thresh_nonlinear=THRESH_NONLINEAR,
             **{f"linear_probs_muc_{mc}": linear_results[mc] for mc in MU_C_VALUES})
    print("Saved experiment6_beta1_threshold.png and .npz")
