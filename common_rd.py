import time
import numpy as np

# --------------------------------------------------------------------------
# 1. constants
# --------------------------------------------------------------------------
SEED = 20261215
THETA_STAR = 0.0         

MU = 1.0                  
L = 2.0                   
C_DEFAULT = 0.25           


K1 = 1.0
KLOW_1 = 1.0
ALPHA_DEFAULT = 1.5
EPS_DEFAULT = 1.0


def h_drift(theta):
    return 1.5 * theta + 0.5 * np.sin(theta)


def gamma_step(j, c=C_DEFAULT, beta=0.85):
    j = np.asarray(j, dtype=float)
    return c * np.power(j, -beta)


# --------------------------------------------------------------------------
# 2. Noise: coordinate-wise i.i.d. heavy/light-tailed noise
# --------------------------------------------------------------------------
def sample_pareto_noise(rng, size, alpha=ALPHA_DEFAULT, scale=K1):
    u = rng.uniform(low=1e-12, high=1.0, size=size)  # avoid U=0 -> inf
    s = rng.choice([-1.0, 1.0], size=size)
    return scale * s * np.power(u, -1.0 / alpha)


def sample_student_t_noise(rng, size, nu=1.5):
    return rng.standard_t(df=nu, size=size)


def sample_alpha_stable_noise(rng, size, alpha=ALPHA_DEFAULT, scale=1.0):
    u = rng.uniform(-np.pi / 2, np.pi / 2, size=size)
    w = rng.exponential(1.0, size=size)
    if np.isclose(alpha, 1.0):
        x = (2.0 / np.pi) * ((np.pi / 2 + u) * np.tan(u) - np.log((np.pi / 2 * w * np.cos(u)) / (np.pi / 2 + u)))
    else:
        term1 = np.sin(alpha * u) / np.power(np.cos(u), 1.0 / alpha)
        term2 = np.power(np.cos(u - alpha * u) / w, (1 - alpha) / alpha)
        x = term1 * term2
    return scale * x


def sample_gaussian_noise(rng, size, sigma=1.0):
    return rng.normal(loc=0.0, scale=sigma, size=size)


NOISE_SAMPLERS = {
    "pareto": sample_pareto_noise,
    "student_t": sample_student_t_noise,
    "alpha_stable": sample_alpha_stable_noise,
    "gaussian": sample_gaussian_noise,
}


# --------------------------------------------------------------------------
# 3. Memory-safe sequential simulator
# --------------------------------------------------------------------------
def simulate_norms(
    M,
    N,
    d,
    c=C_DEFAULT,
    beta=0.85,
    noise_kind="pareto",
    noise_kwargs=None,
    seed=SEED,
    trial_chunk=500,
    mu_override=None,
    gamma_cap_from=None,
):
    """Simulate M independent Robbins-Monro trajectories in R^d for N steps,
    without ever allocating a full (M, N, d) float64 tensor (because I don't have RAM lol)
    """

    if noise_kwargs is None:
        noise_kwargs = {}
    sampler = NOISE_SAMPLERS[noise_kind]

    norms = np.empty((M, N), dtype=np.float64)

    n_chunks = int(np.ceil(M / trial_chunk))
    for chunk_idx in range(n_chunks):
        m0 = chunk_idx * trial_chunk
        m1 = min(M, m0 + trial_chunk)
        mb = m1 - m0

        rng = np.random.default_rng(seed + 1_000_003 * chunk_idx)

        theta = np.zeros((mb, d), dtype=np.float64)  # theta_0 = theta* = 0
        for j in range(1, N + 1):
            if gamma_cap_from is not None and j < gamma_cap_from:
                gj = gamma_step(gamma_cap_from, c=c, beta=beta)
            else:
                gj = gamma_step(j, c=c, beta=beta)

            noise = sampler(rng, size=(mb, d), **noise_kwargs)

            if mu_override is not None:
                drift = mu_override * theta
            else:
                drift = h_drift(theta)

            theta = theta - gj * (drift + noise)
            norms[m0:m1, j - 1] = np.linalg.norm(theta, axis=1)

    return norms


def suffix_max(norms):
    return np.maximum.accumulate(norms[:, ::-1], axis=1)[:, ::-1]


def escape_probability(norms, n_values, eps=EPS_DEFAULT):
    M, N = norms.shape
    smax = suffix_max(norms)
    probs = np.empty(len(n_values))
    for i, n in enumerate(n_values):
        n = int(np.clip(n, 1, N))
        probs[i] = np.mean(smax[:, n - 1] >= eps)
    return probs


# --------------------------------------------------------------------------
# 4. Theoretical bound helpers (Theorem 2 / Theorem 3 / Corollary 2)
# --------------------------------------------------------------------------
def k_eff(d, alpha=ALPHA_DEFAULT, k1=K1):
    return d * k1 * (1.0 + 2.0 / (2.0 - alpha))


def k_low(d, klow_1=KLOW_1):
    return (1.0 - np.exp(-1.0)) * d * klow_1


def delta_star(eps=EPS_DEFAULT, alpha=ALPHA_DEFAULT):
    return eps * np.sqrt(alpha / 2.0)


def _cumlog_and_gamma(n_max, mu=MU, c=C_DEFAULT, beta=0.85):
    j = np.arange(1, n_max + 1)
    gamma = gamma_step(j, c=c, beta=beta)
    log_factor = np.log1p(-mu * gamma)
    cumlog = np.concatenate(([0.0], np.cumsum(log_factor)))
    return gamma, cumlog


def weights_column(n, mu=MU, c=C_DEFAULT, beta=0.85):
    """Vectorized O(n): returns (gamma_i, Pi_{i,n}, w_tilde_{i,n}) for i=1..n,"""
    gamma, cumlog = _cumlog_and_gamma(n, mu=mu, c=c, beta=beta)
    i_idx = np.arange(1, n + 1)
    pi_vals = np.exp(cumlog[n] - cumlog[i_idx])  # Pi_{i,n}, i=1..n
    w_tilde = np.sqrt(np.clip(pi_vals, 0.0, None)) * gamma
    return gamma, pi_vals, w_tilde


def theorem2_upper_bound(n_values, d, mu=MU, c=C_DEFAULT, beta=0.85,
                          alpha=ALPHA_DEFAULT, eps=EPS_DEFAULT, k1=K1):
    """Theorem 2 upper bound on P(sup_{k>=n} ||theta_k|| >= eps), evaluated
    at each n in n_values
    """

    Keff = k_eff(d, alpha=alpha, k1=k1)
    dstar = delta_star(eps=eps, alpha=alpha)
    factor = Keff * np.power(dstar, -alpha) + 2 * Keff * np.power(dstar, 2 - alpha) / (eps ** 2 * (2 - alpha))

    bounds = np.empty(len(n_values))
    for idx, n in enumerate(n_values):
        n = int(n)
        _, _, w_tilde = weights_column(n, mu=mu, c=c, beta=beta)
        Wn = np.sum(np.power(np.abs(w_tilde), alpha))
        tail_term = np.power(c, alpha) * np.power(n, 1 - alpha * beta) / (alpha * beta - 1)
        bounds[idx] = (Wn + tail_term) * factor
    return bounds


def assert_theorem2_weights(n_values, mu=MU, c=C_DEFAULT, beta=0.85, eps=EPS_DEFAULT,
                             alpha=ALPHA_DEFAULT, verbose=True):

    dstar = delta_star(eps=eps, alpha=alpha)
    violated = []
    for n in n_values:
        n = int(n)
        gamma_np1 = float(gamma_step(n + 1, c=c, beta=beta))
        _, _, w_tilde = weights_column(n, mu=mu, c=c, beta=beta)
        max_w = float(np.max(w_tilde)) if n > 0 else 0.0
        lhs = max(gamma_np1, max_w)
        if dstar < lhs:
            violated.append((n, lhs))
    if verbose:
        if violated:
            print(f"  [Theorem 2 weight assert] delta*={dstar:.4f} VIOLATED for n={[v[0] for v in violated]}")
        else:
            print(f"  [Theorem 2 weight assert] delta*={dstar:.4f} holds for all checked n in {list(n_values)[:1]}..{list(n_values)[-1:]}")
    return violated


def theorem3_lower_bound(n_values, d, alpha=ALPHA_DEFAULT, beta=0.85, c=C_DEFAULT,
                          eps=EPS_DEFAULT, klow_1=KLOW_1):
    """Theorem 3 lower bound"""

    n_values = np.asarray(n_values, dtype=float)
    Klow = k_low(d, klow_1=klow_1)  # = (1-e^-1) * d * Klow_1  (Corollary 2, independent coords)
    term = Klow * np.power(c / (2.0 * eps), alpha) * np.power(n_values + 1, 1 - alpha * beta) / (alpha * beta - 1)
    lower = (1.0 - np.exp(-1.0)) * term
    return np.clip(lower, 0.0, 1.0)


def compute_burn_in_j(mu, L, c, beta, j_max=200):
    """Smallest j (>=1) such that gamma_j = c*j^{-beta} <= mu/L^2.
    Returns 1 if the condition already holds at j=1 (no burn-in needed).
    Used by Experiment 6 to auto-detect and report cases (e.g. mu_c = 0.9)
    where the default c=0.25 violates gamma_1 <= mu/L^2.
    """
    target = mu / (L ** 2)
    for j in range(1, j_max + 1):
        if gamma_step(j, c=c, beta=beta) <= target + 1e-15:
            return j
    return j_max


def fit_loglog_slope(n_values, probs, n_min=100, n_max=1000):
    """Fit log(probs) ~ slope*log(n) + intercept via np.polyfit over the
    window n in [n_min, n_max], ignoring non-positive probabilities.
    Returns (slope, intercept) or (nan, nan) if too few usable points.
    """
    n_values = np.asarray(n_values, dtype=float)
    probs = np.asarray(probs, dtype=float)
    mask = (n_values >= n_min) & (n_values <= n_max) & (probs > 0)
    if mask.sum() < 2:
        return np.nan, np.nan
    slope, intercept = np.polyfit(np.log(n_values[mask]), np.log(probs[mask]), 1)
    return slope, intercept


def reference_slope_line(n_values, alpha, beta, anchor_n=None, anchor_val=None):
    """Return the power-law reference curve n^{1-alpha*beta}, anchored (scaled)
    to match the empirical/theoretical curve at `anchor_n` if given.
    """
    n_values = np.asarray(n_values, dtype=float)
    exponent = 1.0 - alpha * beta
    curve = np.power(n_values, exponent)
    if anchor_n is not None and anchor_val is not None:
        anchor_curve = np.power(float(anchor_n), exponent)
        curve = curve * (anchor_val / anchor_curve)
    return curve


# --------------------------------------------------------------------------
# 5. Console output
# --------------------------------------------------------------------------
def print_sanity_check(d=5, alpha=ALPHA_DEFAULT, beta=0.85, c=C_DEFAULT, eps=EPS_DEFAULT):
    print("=" * 60)
    print("common_rd.py sanity check")
    print("=" * 60)
    print(f"mu            = {MU}")
    print(f"L             = {L}")
    print(f"c (default)   = {C_DEFAULT}  (mu/L^2 = {MU / L**2})")
    Keff = k_eff(d, alpha=alpha)
    Klow = k_low(d)
    print(f"d             = {d}")
    print(f"K_eff(d={d})  = {Keff}")
    print(f"K_low(d={d})  = {Klow}")
    g1 = gamma_step(1, c=c, beta=beta)
    ok = g1 <= MU / L**2 + 1e-12
    print(f"gamma_1 (beta={beta}) = {g1:.6f}   gamma_1 <= mu/L^2 ? {ok}")
    dstar = delta_star(eps=eps, alpha=alpha)
    print(f"delta*        = {dstar:.6f}")
    print("=" * 60)


class Timer:
    """Small context manager to log wall-clock runtime per script."""
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t0 = time.time()
        print(f"[{self.label}] starting...")
        return self

    def __exit__(self, *exc):
        dt = time.time() - self.t0
        print(f"[{self.label}] done in {dt:.1f}s")


PLOT_PALETTE = {
    "empirical": "#1f77b4",
    "upper": "#d62728",
    "lower": "#2ca02c",
    "reference": "#7f7f7f",
    "extra1": "#9467bd",
    "extra2": "#ff7f0e",
    "extra3": "#8c564b",
}

if __name__ == "__main__":
    print_sanity_check()
