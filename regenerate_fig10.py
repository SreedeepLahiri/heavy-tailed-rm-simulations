import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHA = 1.5
D = 5
C = 0.25
M = 2000
N = 20000
THRESH = 1.0 - 1.0 / ALPHA  # 1/3 (shared by Lemma 5 and Corollary 1)

# Load stuff
HERE = os.path.dirname(os.path.abspath(__file__))
NPZ_PATH = os.environ.get(
    "EXP6_NPZ",
    os.path.join(HERE, "experiment6_beta1_threshold.npz"),
)
data = np.load(NPZ_PATH)

n_points = data["n_points"]
curves = [
    (
        r"Linear, $\mu c = 0.2$ (below $\tau_* = 1/3$)",
        data["linear_probs_muc_0.2"],
        "#1f77b4", "-", "o",
    ),
    (
        r"Linear, $\mu c = 0.5$ (above $\tau_* = 1/3$)",
        data["linear_probs_muc_0.5"],
        "#d62728", "-", "s",
    ),
    (
        r"Linear, $\mu c = 0.9$ (above $\tau_* = 1/3$)",
        data["linear_probs_muc_0.9"],
        "#9467bd", "-", "^",
    ),
    (
        r"Nonlinear ref. ($\mu_{\mathrm{global}} c = 0.25,\ \mu_{\mathrm{local}} c = 0.50$)",
        data["nonlinear_probs"],
        "#2ca02c", "--", "D",
    ),
]

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 11,
    "legend.fontsize": 8.9,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "mathtext.fontset": "cm",
})

fig, ax = plt.subplots(figsize=(7.6, 5.0))

# Shading and aesthetics
ax.axvspan(100, 1000, color="#f2f4f8", alpha=0.75, zorder=0)
ax.axvline(100, color="#aab2c0", linestyle=":", linewidth=0.9, zorder=1)
ax.text(104, 0.049, r"fit window $n \in [100, 1000]$", fontsize=8.0, color="#555e6d", va="bottom")

for label, p, color, ls, marker in curves:
    ax.loglog(
        n_points, p,
        linestyle=ls, color=color, linewidth=1.85,
        marker=marker, markersize=3.8, markeredgewidth=0.35,
        label=label, zorder=3,
    )

ax.set_xlim(18, 1120)
ax.set_ylim(0.044, 1.15)

def add_slope_guide(x0, x1, y0, slope, text, color, y_offset=0.86, x_frac=0.50):
    xs = np.array([x0, x1], dtype=float)
    ys = y0 * (xs / x0) ** slope
    ax.loglog(xs, ys, linestyle=(0, (3, 2.5)), color=color, linewidth=1.15, alpha=0.9, zorder=2)
    # Exact display-space angle after setting xlim/ylim
    fig.canvas.draw()
    p0 = ax.transData.transform((x0, ys[0]))
    p1 = ax.transData.transform((x1, ys[1]))
    angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    xt = x0 * (x1 / x0) ** x_frac
    yt = y0 * (xt / x0) ** slope * y_offset
    ax.text(
        xt, yt, text,
        fontsize=8.2, color=color,
        rotation=angle, rotation_mode="anchor",
        ha="center", va="top",
    )

# Slopes
add_slope_guide(
    150.0, 900.0, 0.67, -0.30,
    r"asymptotic slope $-\alpha\mu c = -0.30$",
    color="#1f4e79", y_offset=0.89, x_frac=0.52,
)
add_slope_guide(
    150.0, 900.0, 0.145, -0.50,
    r"asymptotic slope $1 - \alpha = -0.50$",
    color="#444444", y_offset=0.87, x_frac=0.50,
)
ax.set_xlabel(r"$n$ (log scale)")
ax.set_ylabel(r"Empirical escape probability $\mathbb{P}(\sup_{k \geq n} \|\theta_k - \theta_*\|_2 \geq \epsilon)$")
ax.set_title(
    rf"Exp 10: $\beta = 1$ Threshold Test ($d={D},\ \alpha={ALPHA},\ M={M},\ N={N}$)"
    "\n"
    rf"Shared upper-bound threshold: $\tau_* = 1 - 1/\alpha = {THRESH:.3f}$ (Lemma 5 & Corollary 1)",
    pad=10,
)

ax.grid(True, which="major", linestyle="-", linewidth=0.55, alpha=0.35, zorder=0)
ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.22, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    loc="lower left",
    bbox_to_anchor=(0.015, 0.065),
    frameon=True,
    framealpha=0.95,
    edgecolor="#cccccc",
)

fig.tight_layout()
out_png = os.path.join(HERE, "fig10_beta1_threshold.png")
out_pdf = os.path.join(HERE, "fig10_beta1_threshold.pdf")
fig.savefig(out_png, dpi=300)
fig.savefig(out_pdf)
plt.close(fig)

# Print exact fitted slopes on n in [100, 1000]
mask = (n_points >= 100) & (n_points <= 1000)
print("Saved:", out_png)
print("Saved:", out_pdf)
print("\nTable 2 rows (fitted on n in [100, 1000]):")
meta = [
    (r"Exp 10 (lin, $\mu c = 0.2$)", "pre-$n$",  r"$-0.300$"),
    (r"Exp 10 (lin, $\mu c = 0.5$)", r"$-0.576$", r"$-0.500$"),
    (r"Exp 10 (lin, $\mu c = 0.9$)", r"$-0.576$", r"$-0.500$"),
    (r"Exp 10 (nonlinear ref.)",     r"$-0.576$", r"$-0.500^*$"),
]
for (name, fh, asy), (_, p, _, _, _) in zip(meta, curves):
    slope, _ = np.polyfit(np.log(n_points[mask]), np.log(p[mask]), 1)
    print(f"{name} & ${slope:.4f}$ & {fh} & {asy} \\\\")