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

# Fig 1: Exp 1 (N=50000, alpha=1.5)
d1 = np.load("experiment1_results.npz")
n1 = d1["n_values"]
for b in [0.5, 0.67, 0.8, 1.0]:
    s, _ = fit_loglog_slope(n1, d1[f"probs_beta_{b}"], 100, 1000)
    ab = 1.5 * b
    fh = f"${fh_slope(n1, ab, 50000):.3f}$" if ab > 1 else "N/A"
    asy = f"${1 - ab:.3f}$" if ab > 1 else "$0$ (no decay)"
    rows.append((f"Fig 1 ($\\beta={b}$)", f"${s:.4f}$", fh, asy))

# Fig 2: Exp 2 (N=50000, alpha=1.5, beta=0.85)
d2 = np.load("experiment2_results.npz")
n2 = d2["n_values"]
fh2 = f"${fh_slope(n2, 1.275, 50000):.3f}$"
for label, key, fh in [("Fig 2 (empirical)", "empirical", fh2),
                       ("Fig 2 (Thm 2 upper)", "upper", "---"),
                       ("Fig 2 (Thm 3 lower)", "lower", "---")]:
    s, _ = fit_loglog_slope(n2, d2[key], 100, 1000)
    rows.append((label, f"${s:.4f}$", fh, "$-0.275$"))

# Fig 3: Exp 3 (N=5000, alpha=1.5, beta=0.85)
d3 = np.load("experiment3_results.npz")
n3 = d3["n_values"]
s3, _ = fit_loglog_slope(n3, d3["escape_probs"], 100, 1000)
rows.append(("Fig 3 (escape, $N=5000$)", f"${s3:.4f}$", f"${fh_slope(n3, 1.275, 5000):.3f}$", "$-0.275$"))

# Fig 4: Exp 4 (N=50000, alpha=1.5, beta=0.85)
d4 = np.load("experiment4_results.npz")
n4 = d4["n_values"]
names4 = [
    ("Pareto_alpha15", "Pareto"),
    ("Student-t_nu15", "Student-$t$"),
    ("Alpha-stable_alpha15", "$\\alpha$-stable"),
    ("Gaussian_baseline", "Gaussian"),
]
for k, pretty in names4:
    s, _ = fit_loglog_slope(n4, d4[k], 100, 1000)
    fh = fh2 if k != "Gaussian_baseline" else "N/A"
    asy = "$-0.275$" if k != "Gaussian_baseline" else "exp. decay"
    rows.append((f"Fig 4 ({pretty})", f"${s:.4f}$", fh, asy))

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
print(r"\caption{Caption}")
print(r"\label{tab:linear_slopes}")
print(r"\end{table}")
