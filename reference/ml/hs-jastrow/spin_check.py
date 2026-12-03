"""<S^2> of the optimised Jastrow-Slater states (the 'spin' ansatz has a Jastrow on m_p = n_p,alpha - n_p,beta,
which commutes with S_z but not with S^2).   usage: python spin_check.py SYS BASIS SCALE RANK VARIANT"""

import sys, numpy as np
from scipy.optimize import minimize
from hsj_systems import load
from hsj_core import FCISpace, JS
from hsj_opt import init_x, pct


def s2_expect(sp, psi):
    n, na, nb = sp.n, sp.na, sp.nb
    sa2 = {int(s): i for i, s in enumerate(sp.sa)}
    from hsj_core import strings

    sa_up, sb_dn = strings(n, na + 1), strings(n, nb - 1)
    ia = {int(s): i for i, s in enumerate(sa_up)}
    ib = {int(s): i for i, s in enumerate(sb_dn)}
    out = np.zeros((len(sa_up), len(sb_dn)))
    for p in range(n):
        for i, s in enumerate(sp.sa):
            s = int(s)
            if (s >> p) & 1:
                continue
            sg_a = -1.0 if bin(s & ((1 << p) - 1)).count("1") & 1 else 1.0
            ta = ia[s | (1 << p)]
            for j, t in enumerate(sp.sb):
                t = int(t)
                if not (t >> p) & 1:
                    continue
                sg_b = -1.0 if bin(t & ((1 << p) - 1)).count("1") & 1 else 1.0
                out[ta, ib[t ^ (1 << p)]] += sg_a * sg_b * psi[i, j]
    return (out**2).sum() / (psi**2).sum()


if __name__ == "__main__":
    name, basis, sc, r, var = (
        sys.argv[1],
        sys.argv[2],
        float(sys.argv[3]),
        sys.argv[4],
        sys.argv[5],
    )
    r = "full" if r == "full" else int(r)
    s = load(name, basis, sc)
    sp = FCISpace(s["n"], s["na"], s["nb"])
    ch = [("N", r), ("m", r)] if var == "spin" else [("N", r)]
    m = JS(sp, s["h"], s["eri"], s["ec"], ch, True, False)
    rng = np.random.default_rng(11)
    best = None
    for _ in range(6):
        res = minimize(
            m.fg,
            init_x(m, s, rng),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=3000, maxfun=6000, ftol=1e-14, gtol=1e-8, maxcor=30),
        )
        if best is None or res.fun < best.fun:
            best = res
    x = best.x
    # rebuild psi
    logd = np.zeros((len(sp.sa), len(sp.sb)))
    for ci, (kind, _) in enumerate(m.ch):
        sgn = 1.0 if kind == "N" else -1.0
        J = m.Jmat(x, ci)
        qa = np.einsum("ip,pq,iq->i", sp.A, J, sp.A)
        logd += -0.5 * (qa[:, None] + qa[None, :] + 2 * sgn * sp.A @ J @ sp.B.T)
    d = np.exp(logd - logd.max())
    pa, _ = sp.minors(m.Cmat(x), "a")
    psi = d * np.outer(pa, pa)
    print(
        f"{name} {basis} R/Re={sc} {var} rank={r}: E={best.fun:.8f} pct={pct(best.fun, s):.2f}  <S^2>={s2_expect(sp, psi):.5f}"
    )
