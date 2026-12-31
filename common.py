import numpy as np
from scipy.stats import t as student_t
from scipy.stats import levy_stable


def pareto_noise(size, alpha, rng):
    u = rng.uniform(0.0, 1.0, size=size)
    s = rng.choice([-1.0, 1.0], size=size)
    return s * u ** (-1.0 / alpha)


def student_t_noise(size, nu, rng):
    return student_t.rvs(df=nu, size=size, random_state=rng)


def stable_noise(size, alpha, rng):
    return levy_stable.rvs(alpha=alpha, beta=0.0, size=size, random_state=rng)


def gaussian_noise(size, sigma, rng):
    return rng.normal(loc=0.0, scale=sigma, size=size)


def step_sizes(N, c, beta):
    gamma = np.zeros(N + 1)
    j = np.arange(1, N + 1)
    gamma[1:] = c * j ** (-beta)
    return gamma


def simulate_paths(N, M, c, beta, mu, noise_fn, rng):
    """
    Returns (theta, gamma) where theta has shape (M, N+1).
    """
    gamma = step_sizes(N, c, beta)
    theta = np.zeros((M, N + 1))
    for k in range(1, N + 1):
        eps_k = noise_fn(M, rng)
        theta[:, k] = (1.0 - mu * gamma[k]) * theta[:, k - 1] - gamma[k] * eps_k
    return theta, gamma


def cumulative_contraction(gamma, mu):
    """P[j] = prod_{l=1}^{j} (1 - mu*gamma_l), P[0] = 1.
    Enables Pi_{i,n} = P[n] / P[i] for i <= n."""
    N = len(gamma) - 1
    P = np.ones(N + 1)
    factors = 1.0 - mu * gamma[1:]
    P[1:] = np.cumprod(factors)
    return P


def weight_sum_alpha(n, P, gamma, alpha):
    """sum_{i=1}^{n} w_{i,n}^alpha, where w_{i,n} = Pi_{i,n} * gamma_i
    and Pi_{i,n} = P[n] / P[i] (Pi_{n,n} = 1). See the paper it says the same thing."""
    i = np.arange(1, n + 1)
    Pi_in = P[n] / P[i]
    w = Pi_in * gamma[i]
    return np.sum(np.abs(w) ** alpha)


def theorem2_upper_bound(n_values, P, gamma, alpha, beta, c, mu, eps, K):
    """Theorem 2 upper bound, with delta* = eps*sqrt(alpha/2):"""

    delta_star = eps * np.sqrt(alpha / 2.0)
    factor2 = K * delta_star ** (-alpha) + \
        2.0 * K * delta_star ** (2.0 - alpha) / (eps ** 2 * (2.0 - alpha))

    upper = np.empty(len(n_values), dtype=float)
    for idx, n in enumerate(n_values):
        n = int(n)
        wsum = weight_sum_alpha(n, P, gamma, alpha)
        tail_term = c ** alpha * n ** (1.0 - alpha * beta) / (alpha * beta - 1.0)
        upper[idx] = (wsum + tail_term) * factor2
    return upper


def theorem3_lower_bound(n_values, alpha, beta, c, eps, K_low):
    """Theorem 3 lower bound (K_low = 1 for exact Pareto):"""
    n_values = np.asarray(n_values, dtype=float)
    return (1.0 - np.exp(-1.0)) * K_low * (c / (2.0 * eps)) ** alpha * \
        (n_values + 1.0) ** (1.0 - alpha * beta) / (alpha * beta - 1.0)


def escape_probability_curve(theta, eps, n_values):
    """For each n in n_values, the fraction of trials (paths) for which sup_{n <= k <= N} |theta_k| >= eps."""
    probs = np.empty(len(n_values), dtype=float)
    for idx, n in enumerate(n_values):
        n = int(n)
        running_max = np.max(np.abs(theta[:, n:]), axis=1)
        probs[idx] = np.mean(running_max >= eps)
    return probs
