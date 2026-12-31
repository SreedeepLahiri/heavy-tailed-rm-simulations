import numpy as np
from common_rd import fit_loglog_slope

def fh_slope(n_pts, alpha_beta, N, n_min=100, n_max=1000):
    if alpha_beta <= 1:
        return None
    mask = (n_pts >= n_min) & (n_pts <= n_max)
    ns = n_pts[mask].astype(float)
    y = ns**(1 - alpha_beta) - float(N)**(1 - alpha_beta)
    return float(np.polyfit(np.log10(ns), np.log10(y), 1)[0])

rows = []

# Exp 1 (N=20000, alpha=1.5)
d1 = np.load("experiment1_rd_phase_transition.npz")
n1 = d1["n_points"]
for b in [0.5, 0.67, 0.8, 1.0]:
    s, _ = fit_loglog_slope(n1, d1[f"probs_beta_{b}"], 100, 1000)
    ab = 1.5 * b
    fh = f"${fh_slope(n1, ab, 20000):.3f}$" if ab > 1 else "N/A"
    asy = f"${1 - ab:.3f}$" if ab > 1 else "$0$ (no decay)"
    rows.append((f"Exp 1 ($\\beta={b}$)", f"${s:.4f}$", fh, asy))

# Exp 2 (N=20000, alpha=1.5, beta=0.85)
d2 = np.load("experiment2_rd_tightness.npz")
n2 = d2["n_points"]
fh2 = f"${fh_slope(n2, 1.275, 20000):.3f}$"
rows.append(("Exp 2 (empirical, $d=5$)", f"${float(d2['fitted_slope']):.4f}$", fh2, "$-0.275$"))
for label, key in [("Exp 2 (Thm 2 upper)", "upper"), ("Exp 2 (Thm 3 lower)", "lower")]:
    s, _ = fit_loglog_slope(n2, d2[key], 100, 1000)
    rows.append((label, f"${s:.4f}$", "---", "$-0.275$"))

# Exp 3 (N=5000, alpha=1.5, beta=0.85)
d3 = np.load("experiment3_rd_l2_failure.npz")
n3 = d3["n_points_escape"]
s3, _ = fit_loglog_slope(n3, d3["escape_probs"], 100, 1000)
rows.append(("Exp 3 (escape, $N=5000$)", f"${s3:.4f}$", f"${fh_slope(n3, 1.275, 5000):.3f}$", "$-0.275$"))

# Exp 4 (N=20000, alpha=1.5, beta=0.85)
d4 = np.load("experiment4_rd_noise_robustness.npz")
n4 = d4["n_points"]
names4 = {"pareto": "Pareto", "student_t": "Student-$t$", "alpha_stable": "$\\alpha$-stable", "gaussian": "Gaussian"}
for k, pretty in names4.items():
    s, _ = fit_loglog_slope(n4, d4[k], 100, 1000)
    fh = fh2 if k != "gaussian" else "N/A"
    rows.append((f"Exp 4 ({pretty})", f"${s:.4f}$", fh, "$-0.275$" if k != "gaussian" else "exp. decay"))

# Exp 5 (N=15000, alpha=1.5, beta=0.85)
d5 = np.load("experiment5_dimension_scaling.npz")
n5 = d5["n_points"]
fh5 = f"${fh_slope(n5, 1.275, 15000):.3f}$"
for dval in [1, 2, 5, 10, 20, 50]:
    s, _ = fit_loglog_slope(n5, d5[f"left_probs_d_{dval}"], 100, 1000)
    fh = fh5 if dval <= 5 else "sat."
    rows.append((f"Exp 5 ($d={dval}$)", f"${s:.4f}$", fh, "$-0.275$"))

# Exp 6 (N=20000, alpha=1.5, beta=1.0)
d6 = np.load("experiment6_beta1_threshold.npz")
n6 = d6["n_points"]
fh6 = f"${fh_slope(n6, 1.5, 20000):.3f}$"
for mc, asy, fh in [(0.2, "$-0.300$", "pre-$n$"), (0.5, "$-0.500$", fh6), (0.9, "$-0.500$", fh6)]:
    s, _ = fit_loglog_slope(n6, d6[f"linear_probs_muc_{mc}"], 100, 1000)
    rows.append((f"Exp 6 (lin, $\\mu c={mc}$)", f"${s:.4f}$", fh, asy))
snl, _ = fit_loglog_slope(n6, d6["nonlinear_probs"], 100, 1000)
rows.append(("Exp 6 (nonlinear ref.)", f"${snl:.4f}$", fh6, "$-0.500$*"))

print(r"\begin{table}[H]")
print(r"\centering")
print(r"\begin{tabular}{lrrr}")
print(r"\hline")
print(r"Curve & Fitted ($n\in[100,1000]$) & Finite-Horizon & Asymptotic \\")
print(r"\hline")
for r in rows:
    print(f"{r[0]:28s} & {r[1]:>9s} & {r[2]:>10s} & {r[3]:>12s} \\\\")
print(r"\hline")
print(r"\end{tabular}")
print(r"\caption{Big table caption.}")
print(r"\label{tab:all_slopes}")
print(r"\end{table}")
