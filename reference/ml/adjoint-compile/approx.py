"""Random single-site approximations: reduced mantissa (float32 and below),
truncated SVD of a random matricization, element screening, slab screening."""

from __future__ import annotations

import numpy as np


def round_mantissa(x, bits):
    """Round to `bits` explicit mantissa bits (bits >= 24 -> float32 cast)."""
    if bits >= 24:
        return x.astype(np.float32).astype(np.float64)
    man, ex = np.frexp(x)
    s = 2.0**bits
    return np.ldexp(np.round(man * s) / s, ex)


def low_rank(x, axes_rows, frac):
    """Truncated SVD of x matricised as (axes_rows | rest) keeping ceil(frac*full) values.
    Returns (approx, rank, full_rank)."""
    nd = x.ndim
    rest = [a for a in range(nd) if a not in axes_rows]
    perm = list(axes_rows) + rest
    xt = np.transpose(x, perm)
    sh = xt.shape
    m = int(np.prod([x.shape[a] for a in axes_rows]))
    mat = xt.reshape(m, -1)
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    k = max(1, int(np.ceil(frac * len(s))))
    ap = (u[:, :k] * s[:k]) @ vt[:k]
    ap = np.transpose(ap.reshape(sh), np.argsort(perm))
    return ap, k, len(s)


def screen(x, tau_rel):
    tau = tau_rel * np.abs(x).max()
    return np.where(np.abs(x) < tau, 0.0, x), float(np.mean(np.abs(x) >= tau))


def slab(x, axis, frac):
    """Zero the `frac` fraction of slabs along `axis` with the smallest norm."""
    n = x.shape[axis]
    other = tuple(a for a in range(x.ndim) if a != axis)
    nrm = np.sqrt((x**2).sum(axis=other))
    k = int(round(frac * n))
    idx = np.argsort(nrm)[:k]
    y = x.copy()
    sl = [slice(None)] * x.ndim
    sl[axis] = idx
    y[tuple(sl)] = 0.0
    return y, 1.0 - k / n


def random_approx(rng, x):
    """Draw a random approximation of tensor x. Returns (kind, params, fn) with
    fn(x') -> approximate tensor (applicable to any same-shape value)."""
    kind = rng.choice(["fp", "rank", "screen", "slab"])
    if kind == "fp":
        bits = int(rng.integers(3, 25))
        return "fp", {"bits": bits}, lambda v: round_mantissa(v, bits)
    if kind == "rank" and x.ndim >= 2:
        nd = x.ndim
        while True:
            rows = [a for a in range(nd) if rng.random() < 0.5]
            if 0 < len(rows) < nd:
                break
        frac = float(10 ** rng.uniform(-1.3, -0.01))
        return (
            "rank",
            {"rows": rows, "frac": frac},
            lambda v: low_rank(v, rows, frac)[0],
        )
    if kind == "slab" and x.ndim >= 2:
        axis = int(rng.integers(0, x.ndim))
        frac = float(rng.uniform(0.02, 0.6))
        return "slab", {"axis": axis, "frac": frac}, lambda v: slab(v, axis, frac)[0]
    tau = float(10 ** rng.uniform(-6.0, -0.7))
    return "screen", {"tau_rel": tau}, lambda v: screen(v, tau)[0]
