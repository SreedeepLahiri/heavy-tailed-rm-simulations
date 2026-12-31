"""
experiment1_rd_phase_transition.py
-----------------------------------
Studying alpha*beta at 1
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
C = 0.25
BETAS = [0.5, 0.67, 0.8, 1.0]
M = 2000
N = 20000
N_POINTS = np.unique(np.round(np.logspace(np.log10(10), np.log10(1000), 35)).astype(int))
HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    print_sanity_check(d=D, alpha=ALPHA, beta=BETAS[0], c=C)

    fig, ax = plt.subplots(figsize=(8, 6))
    results = {}

    with Timer("experiment1_rd_phase_transition"):
        colors = [PLOT_PALETTE["empirical"], PLOT_PALETTE["upper"],
                  PLOT_PALETTE["extra1"], PLOT_PALETTE["extra2"]]
        for beta, color in zip(BETAS, colors):
            ab = ALPHA * beta
            norms = simulate_norms(M=M, N=N, d=D, c=C, beta=beta,
                                    noise_kind="pareto",
                                    noise_kwargs={"alpha": ALPHA, "scale": 1.0},
                                    seed=SEED, trial_chunk=500)
            probs = escape_probability(norms, N_POINTS, eps=EPS_DEFAULT)
            results[beta] = probs
            label = f"beta={beta} (alpha*beta={ab:.3f})"
            ax.plot(N_POINTS, probs, marker="o", markersize=3, linewidth=1.5,
                    color=color, label=label)
            regime = "pinned (<=1)" if ab <= 1.0 else "decaying (>1)"
            print(f"  beta={beta}: alpha*beta={ab:.3f} -> {regime}; "
                  f"P(n=10)={probs[0]:.3f}, P(n=1000)={probs[-1]:.3f}")

    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.5,
               label="Theorem 3 (alpha*beta <= 1)")
    ax.set_xscale("linear")
    ax.set_yscale("linear")
    ax.set_xlabel("n")
    ax.set_ylabel("Empirical P(sup_{n<=k<=N} ||theta_k||_2 >= eps)")
    ax.set_title(f"Exp 1: Theorem 3 Phase Transition (d={D}, alpha={ALPHA}, "
                 f"M={M}, N={N}, eps={EPS_DEFAULT})")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    fig.savefig(os.path.join(HERE, "experiment1_rd_phase_transition.png"), dpi=300)
    np.savez(os.path.join(HERE, "experiment1_rd_phase_transition.npz"),
             n_points=N_POINTS, betas=np.array(BETAS),
             **{f"probs_beta_{b}": results[b] for b in BETAS})
    print("Saved experiment1_rd_phase_transition.png and .npz")
