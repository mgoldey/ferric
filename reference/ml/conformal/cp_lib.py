"""Conformal helpers (numpy/scipy only)."""

import math
import numpy as np
from scipy.optimize import linprog
from scipy.stats import binomtest

ALPHA = 0.10


def cq(scores, alpha=ALPHA):
    """split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score, +inf if it does not exist."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else s[k - 1]


def cp_ci(k, n, conf=0.95):
    """exact (Clopper-Pearson) binomial CI for k successes in n trials"""
    if n == 0:
        return (float("nan"),) * 2
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=conf, method="exact")
    return ci.low, ci.high


def qreg(x, y, tau):
    """linear quantile regression y ~ a + b x (pinball loss) by LP"""
    n = len(x)
    # vars: a, b, u(n)>=0, v(n)>=0 ; y - a - b x = u - v
    c = np.concatenate([[0, 0], tau * np.ones(n), (1 - tau) * np.ones(n)])
    A = np.concatenate(
        [np.ones((n, 1)), np.asarray(x, float)[:, None], np.eye(n), -np.eye(n)], 1
    )
    r = linprog(
        c,
        A_eq=A,
        b_eq=y,
        bounds=[(None, None)] * 2 + [(0, None)] * (2 * n),
        method="highs",
    )
    return r.x[0], r.x[1]


def boot_mean_ci(vals, B=2000, seed=0, conf=0.95):
    """percentile bootstrap CI of the mean of `vals` (resampling the units, here molecules)"""
    vals = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    m = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(B)]
    return tuple(np.quantile(m, [(1 - conf) / 2, 1 - (1 - conf) / 2]))
