"""
summary_report.py
------------------
Prints a short table of fitted log-log slopes (np.polyfit over n in
[100,1000]) for Experiments 2, 4 and 5.
"""
import os
import numpy as np
from common_rd import fit_loglog_slope

HERE = os.path.dirname(os.path.abspath(__file__))
THEORETICAL_SLOPE = 1 - 1.5 * 0.85  # alpha=1.5, beta=0.85 -> -0.275

if __name__ == "__main__":
    rows = []

    # Experiment 2: single curve
    d2 = np.load(os.path.join(HERE, "experiment2_rd_tightness.npz"))
    rows.append(("Exp 2 (empirical, d=5)", float(d2["fitted_slope"])))

    # Experiment 4: four noise distributions
    d4 = np.load(os.path.join(HERE, "experiment4_rd_noise_robustness.npz"))
    n_points4 = d4["n_points"]
    for key in d4.files:
        if key == "n_points":
            continue
        slope, _ = fit_loglog_slope(n_points4, d4[key], n_min=100, n_max=1000)
        rows.append((f"Exp 4 ({key})", slope))

    # Experiment 5: six dimensions
    d5 = np.load(os.path.join(HERE, "experiment5_dimension_scaling.npz"))
    n_points5 = d5["n_points"]
    for key in d5.files:
        if not key.startswith("left_probs_d_"):
            continue
        slope, _ = fit_loglog_slope(n_points5, d5[key], n_min=100, n_max=1000)
        d_val = key.replace("left_probs_d_", "")
        rows.append((f"Exp 5 (d={d_val})", slope))

    print("=" * 62)
    print(f"{'Curve':35s} {'Fitted slope':>12s} {'Theory':>10s}")
    print("-" * 62)
    for name, slope in rows:
        print(f"{name:35s} {slope:12.4f} {THEORETICAL_SLOPE:10.4f}")
    print("=" * 62)
    print(f"Theoretical slope 1 - alpha*beta = {THEORETICAL_SLOPE:.4f} "
          f"(alpha=1.5, beta=0.85)")
