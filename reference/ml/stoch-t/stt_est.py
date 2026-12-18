"""Estimators for sum_t y_t over a finite population of triples: uniform / importance sampling,
+ cross-fitted learned control variates (ridge, ridge+KRR), adaptive two-stage, semistochastic.
All estimators are unbiased: g that multiplies a sample is always fit on data independent of that sample."""

import numpy as np
from scipy import stats


def load(n, path="cache"):
    d = np.load("%s/sys_%s.npz" % (path, n))
    keep = ~(
        (d["tr"][:, 0] == d["tr"][:, 1]) & (d["tr"][:, 1] == d["tr"][:, 2])
    )  # e_iii == 0 by symmetry
    assert np.abs(d["e"][~keep]).max() < 1e-20
    tr, w, e = d["tr"][keep], d["w"][keep], d["e"][keep]
    e4, e8 = d["e4"][keep], d["e8"][keep]
    N = len(e)
    I, J, K_ = tr[:, 0], tr[:, 1], tr[:, 2]
    eps, nt, K, dp, t1n, eo = (
        d["eps_pair"],
        d["nt"],
        d["K"],
        d["dpair"],
        d["t1n"],
        d["eo"],
    )

    def s3(M, absl=True, log=True):
        v = np.stack([M[I, J], M[I, K_], M[J, K_]], 1)
        if absl:
            v = np.abs(v)
        if log:
            v = np.log(v + 1e-30)
        return np.sort(v, 1)

    diag = np.log(np.abs(eps[I, I] + eps[J, J] + eps[K_, K_]) + 1e-30)
    cheap = np.column_stack(
        [
            s3(eps),
            s3(nt),
            s3(K),
            s3(dp, False, False),
            eo[I] + eo[J] + eo[K_],
            diag,
            np.log(t1n[I] + t1n[J] + t1n[K_] + 1e-30),
        ]
    )
    tv = np.column_stack([np.log(np.abs(e8) + 1e-30), np.log(np.abs(e4) + 1e-30)])
    pe = np.stack([np.abs(eps[I, J]), np.abs(eps[I, K_]), np.abs(eps[J, K_])], 1)
    prox = {
        "mp2": w * np.cbrt(pe.prod(1)),
        "mp2sum": w * pe.sum(1),
        "tv": w * np.abs(e4),
        "tv8": w * np.abs(e8),
    }
    X = {"cheap": cheap, "tv": np.column_stack([cheap, tv]), "tv2": tv}
    for k in X:
        X[k] = (X[k] - X[k].mean(0)) / (X[k].std(0) + 1e-12)
    return dict(
        N=N,
        w=w,
        e=e,
        y=w * e,
        X=X,
        prox=prox,
        cost=d["cost"],
        no=int(d["no"]),
        nv=int(d["nv"]),
        E=float((w * e).sum()),
        e4=e4,
        e8=e8,
    )


def mixture(q, lam=0.1):
    q = q / q.sum()
    return (1 - lam) * q + lam / len(q)


# ---------------- learned control variates ----------------
def _ridge_fit(X, t, om):
    n, d = X.shape
    sw = np.sqrt(om)
    wsum = om.sum()
    xm = (om[:, None] * X).sum(0) / wsum
    tm = (om * t).sum() / wsum
    Xc = (X - xm) * sw[:, None]
    tc = (t - tm) * sw
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    best = None
    for lam in 10.0 ** np.arange(-3, 3.1, 0.5):
        f = s**2 / (s**2 + lam)
        H = (U * f) @ U.T
        h = np.diag(H) + om / wsum
        r = (tc - H @ tc) / (np.sqrt(om) * 0 + (1 - h)) / sw
        loo = np.sum(om * r**2) / wsum
        if best is None or loo < best[0]:
            best = (loo, lam)
    lam = best[1]
    beta = Vt.T @ ((s / (s**2 + lam)) * (U.T @ tc))
    return lambda Z: tm + (Z - xm) @ beta


def _krr_fit(X, r, om):
    n = len(X)
    D2 = ((X[:, None] - X[None]) ** 2).sum(2)
    d = X.shape[1]
    best = None
    for sc in (0.5, 1.0, 2.0):
        K = np.exp(-D2 / (2 * (sc**2) * d))
        for lam in (1e-3, 1e-2, 1e-1, 1.0):
            Ki = np.linalg.inv(K + lam * np.diag(1.0 / om))
            a = Ki @ r
            loo = np.sum(om * (a / np.diag(Ki)) ** 2) / om.sum()
            if best is None or loo < best[0]:
                best = (loo, sc, lam, a)
    _, sc, lam, a = best

    def pred(Z):
        k = np.exp(-((Z[:, None] - X[None]) ** 2).sum(2) / (2 * sc**2 * d))
        return k @ a

    return pred


def make_g(kind, X, e, train_idx, wts=None):
    """e-hat for ALL population rows from a model fit on the DISTINCT rows of train_idx, target log(-e).
    kind: 'lin' (ridge) or 'krr' (ridge + RBF kernel ridge on its residual); wts = per-row fit weights."""
    idx, first = np.unique(train_idx, return_index=True)
    om = np.ones(len(idx)) if wts is None else np.asarray(wts)[first]
    t = np.log(np.abs(e[idx]) + 1e-30)
    Xt = X[idx]  # |e|: one n=5 triple has e > 0
    if len(idx) < 4:
        return np.full(len(X), e[idx].mean() if len(idx) else 0.0)
    lin = _ridge_fit(Xt, t, om)
    p = lin(X)
    if kind.startswith("krr"):
        p = p + _krr_fit(Xt, t - lin(Xt), om)(X)
    return -np.exp(np.clip(p, t.min() - 1.5, t.max() + 1.0))


# ---------------- estimators: return (estimate, se, ndistinct) ----------------
def _finish(u, M, nd):
    return float(u.mean()), float(u.std(ddof=1) / np.sqrt(M)), nd


def est_plain(pop, p, M, rng, idx_pop=None):
    y = pop["y"]
    draw = rng.choice(len(y), size=M, p=p)
    return _finish(y[draw] / p[draw], M, len(np.unique(draw)))


def est_cv(pop, p, M, rng, model, feats, K=2):
    """Cross-fitted CV: M iid draws from p, random K folds; g_{-k} is fit ONLY on the draws outside fold k and applied
    to fold k.  For each draw m the term u_m = sum_t g_{-k(m)}[t] + (y_m - g_{-k(m)}[m]) / p_m has expectation
    sum_t y_t conditional on the other folds, so E[mean u] = E for any model/features (the fit never sees the draw it corrects)."""
    y, w, e, X = pop["y"], pop["w"], pop["e"], pop["X"][feats]
    draw = rng.choice(len(y), size=M, p=p)
    fold = rng.permutation(M) % K
    u = np.empty(M)
    for k in range(K):
        inn = fold == k
        g = w * make_g(model, X, e, draw[~inn])
        u[inn] = g.sum() + (y[draw[inn]] - g[draw[inn]]) / p[draw[inn]]
    return _finish(u, M, len(np.unique(draw)))


def est_adaptive(pop, p0, M, rng, model, feats, lam=0.1):
    """Stage 1: M/2 draws from p0 fit g1; stage 2: M/2 draws from p1 ~ |g1| (mixed with p0); estimate on stage 2 only."""
    y, w, e, X = pop["y"], pop["w"], pop["e"], pop["X"][feats]
    M1 = M // 2
    M2 = M - M1
    d1 = rng.choice(len(y), size=M1, p=p0)
    g = w * make_g(model, X, e, d1)
    p1 = (1 - lam) * np.abs(g) / np.abs(g).sum() + lam * p0
    d2 = rng.choice(len(y), size=M2, p=p1)
    u = g.sum() + (y[d2] - g[d2]) / p1[d2]
    return _finish(u, M2, len(np.unique(np.r_[d1, d2])))


def semi_split(q, M, lam=0.1):
    """Deterministic set D for the semistochastic estimator: iterate {t : M_s p_t >= 1}, M_s = M - |D|.
    Depends only on the a-priori proxy q (never on data), so the split itself cannot bias anything."""
    N = len(q)
    det = np.zeros(N, bool)
    for _ in range(200):
        Ms = max(M - int(det.sum()), 1)
        pr = mixture(q[~det], lam)
        full = np.zeros(N)
        full[~det] = pr
        nd = det | (Ms * full >= 1.0)
        if nd.sum() == det.sum() or nd.sum() > 0.8 * M:
            break
        det = nd
    return det


def expected_distinct(q, M, semi, lam=0.1):
    """E[# distinct triples evaluated] for M iid draws (semi: M total evaluations budget incl. deterministic part)."""
    if not semi:
        p = mixture(q, lam)
        return float(np.sum(1 - np.exp(M * np.log1p(-p))))
    det = semi_split(q, M, lam)
    Ms = max(M - int(det.sum()), 8)
    pr = mixture(q[~det], lam)
    return float(det.sum() + np.sum(1 - np.exp(Ms * np.log1p(-pr))))


def calibrate_M(q, target, semi, lam=0.1):
    """Smallest M whose expected distinct evaluations reach `target` (budgets compared at equal evaluations)."""
    lo, hi = 8, 1
    while expected_distinct(q, hi, semi, lam) < target and hi < 100000:
        hi *= 2
    lo = max(8, hi // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if expected_distinct(q, mid, semi, lam) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def est_semi(pop, q, M, rng, model, feats, K=5, lam=0.1):
    """Semistochastic: D evaluated exactly, the rest sampled iid (cross-fitted CV optional). Total budget M."""
    y = pop["y"]
    det = semi_split(q, M, lam)
    Ms = max(M - int(det.sum()), 8)
    rest = np.where(~det)[0]
    sub = dict(
        y=y[rest],
        w=pop["w"][rest],
        e=pop["e"][rest],
        X={k: v[rest] for k, v in pop["X"].items()},
    )
    pr = mixture(q[rest], lam)
    m, se, nd_ = (
        est_plain(sub, pr, Ms, rng)
        if model is None
        else est_cv(sub, pr, Ms, rng, model, feats, K)
    )
    return m + float(y[det].sum()), se, nd_ + int(det.sum()), Ms


def interval(m, se, M, level=0.95):
    return m - stats.t.ppf(0.5 + level / 2, max(M - 1, 1)) * se, m + stats.t.ppf(
        0.5 + level / 2, max(M - 1, 1)
    ) * se


def inclusion(q, n_target, lam=0.1):
    """pi_t = min(1, c p_t) with sum pi = n_target (p = defensive mixture of q)."""
    p = mixture(q, lam)
    lo, hi = 0.0, 1e6
    for _ in range(100):
        c = 0.5 * (lo + hi)
        if np.minimum(1, c * p).sum() > n_target:
            hi = c
        else:
            lo = c
    return np.minimum(1.0, c * p)


def est_poisson(pop, q, n_target, rng, model=None, feats="tv", lam=0.1):
    """Poisson (independent-inclusion) sampling with Horvitz-Thompson; cross-fitted control variate across a
    random half-split of the TRIPLES. Triples with pi=1 are the deterministic (semistochastic) part.
    Returns (estimate, se, number evaluated, number sampled stochastically)."""
    y, w, e, X = pop["y"], pop["w"], pop["e"], pop["X"][feats]
    N = len(y)
    pi = inclusion(q, n_target, lam)
    S = rng.random(N) < pi
    if model is None:
        r = y
        est = np.sum(r[S] / pi[S])
        var = np.sum(((1 - pi[S]) / pi[S] ** 2) * r[S] ** 2)
    else:
        half = rng.random(N) < 0.5
        est = 0.0
        var = 0.0
        for fit, app in ((half, ~half), (~half, half)):
            tr = np.where(S & fit)[0]
            g = w * make_g(model, X, e, tr, wts=(1 - pi[tr]) + 0.05)
            m = S & app
            r = y - g
            est += g[app].sum() + np.sum(r[m] / pi[m])
            var += np.sum(((1 - pi[m]) / pi[m] ** 2) * r[m] ** 2)
    nst = int((S & (pi < 1)).sum())
    return float(est), float(np.sqrt(var)), int(S.sum()), nst
