"""Noise in the stochastic long-range K MATRIX, and what it does to an SCF.

K_LR(D)_mn = 2 sum_i (m i|n i) with D = 2 C C^T. With z_s = C eta_s (Rademacher),
E[z z^T] = C C^T, so  K ~ (2/Ns) sum_s sum_P b^P_ms b^P_ns,  b^P_ms = sum_l B^P_ml z_ls.
Control variate:  K = K_cheap(D) [deterministic fit] + K_s,fine - K_s,cheap (same z).

Part A (static, at the converged density): noise of K, of the occupied-virtual Fock
block F_ai (orbital gradient), and the second-order energy error it causes.
Part B (frozen SCF): F(D) = F_other - 1/2 K_LR(D), F_other frozen at the converged
point, so E_model(D) = tr(D F_other) - 1/4 tr(D K_fine(D)) has gradient F(D) with the
deterministic fine K. Iterate with DIIS using the stochastic K (fresh vectors every
iteration, every K built from ferric df_mo on the random vectors, as a real code would),
and judge the result with the deterministic fine K.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from setup import CACHE, system

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pao_df"))
from lr_aux import OMEGA, trimmed  # noqa: E402


def k_stoch(bm, eta):
    """bm (naux, n, nocc), eta (nocc, ns) -> (2/ns) sum_s sum_P b b^T."""
    ns = eta.shape[1]
    k = np.zeros((bm.shape[1], bm.shape[1]))
    for p0 in range(0, bm.shape[0], 128):
        b = np.asarray(bm[p0 : p0 + 128]) @ eta  # (p, n, ns)
        k += np.einsum("pms,pns->mn", b, b, optimize=True)
    return k * (2.0 / ns)


def k_det(bm):
    k = np.zeros((bm.shape[1], bm.shape[1]))
    for p0 in range(0, bm.shape[0], 128):
        b = np.asarray(bm[p0 : p0 + 128])
        k += np.einsum("pmi,pni->mn", b, b, optimize=True)
    return 2.0 * k


def part_a(n, cheap, ns_list, trials):
    b = np.load(CACHE / f"C{n}_base.npz")
    c, eps = b["c"], b["eps"]
    nocc = int(round(np.trace(b["d"] @ b["s"]))) // 2
    bf = np.load(CACHE / f"C{n}_B_full.npy", mmap_mode="r")
    bc = np.load(CACHE / f"C{n}_B_{cheap}.npy", mmap_mode="r")
    kf, kc = k_det(bf), k_det(bc)
    ci, ca = c[:, :nocc], c[:, nocc:]
    de = eps[nocc:][:, None] - eps[:nocc][None, :]
    print(f"C{n}: |K_fullDF - K_exact|max = {np.abs(kf - b['k_lr']).max():.2e},"
          f" |K_{cheap} - K_full|max = {np.abs(kc - kf).max():.2e}"
          f"  gap = {de.min():.3f} Eh")

    def metrics(dk):
        fai = ca.T @ (-0.5 * dk) @ ci
        return (np.linalg.norm(dk), np.abs(dk).max(), np.linalg.norm(fai),
                2 * float(np.sum(fai**2 / de)))

    m0 = metrics(kc - kf)
    print(f"  deterministic {cheap} alone: |dK|F {m0[0]:.2e} |F_ai| {m0[2]:.2e}"
          f" dE2 {1e6*m0[3]:.3f} uEh")
    rng = np.random.default_rng(7)
    print(f"  {'Ns':>4} {'est':>9} {'|dK|_F':>16} {'max|dK|':>16} {'|dF_ai|':>16} {'dE2 uEh':>16}")
    rows = []
    for ns in ns_list:
        for est in ("raw", "cv"):
            ms = []
            for _ in range(trials):
                eta = rng.choice([-1.0, 1.0], size=(nocc, ns))
                if est == "raw":
                    k = k_stoch(bf, eta)
                else:
                    k = kc + k_stoch(bf, eta) - k_stoch(bc, eta)
                ms.append(metrics(k - kf))
            ms = np.array(ms)
            mu, sd = ms.mean(0), ms.std(0, ddof=1)
            rows.append((ns, est, mu, sd))
            print(f"  {ns:>4} {est:>9} " + " ".join(
                f"{a:>9.2e}+-{s:<6.0e}" if j < 3 else f"{1e6*a:>9.3f}+-{1e6*s:<6.3f}"
                for j, (a, s) in enumerate(zip(mu, sd))), flush=True)
    return rows


def diis_scf(f_of_d, d0, s, nocc, iters, energy=None, label=""):
    x = None
    w, v = eigh(s)
    x = v / np.sqrt(w)
    fs, es = [], []
    d = d0
    hist = []
    for it in range(iters):
        f = f_of_d(d, it)
        e = f @ d @ s - s @ d @ f
        fs.append(f)
        es.append(x.T @ e @ x)
        fs, es = fs[-8:], es[-8:]
        m = len(fs)
        bmat = -np.ones((m + 1, m + 1))
        bmat[m, m] = 0
        for i in range(m):
            for j in range(m):
                bmat[i, j] = np.sum(es[i] * es[j])
        rhs = np.zeros(m + 1)
        rhs[m] = -1
        try:
            coef = np.linalg.solve(bmat, rhs)[:m]
        except np.linalg.LinAlgError:
            coef = np.eye(m)[-1]
        fd = sum(c * fi for c, fi in zip(coef, fs))
        _, cc = eigh(fd, s)
        d = 2 * cc[:, :nocc] @ cc[:, :nocc].T
        hist.append(d)
    return d, hist


def part_b(n, cheap, ns_list, iters, seeds):
    mol, bs, ints = system(n)
    b = np.load(CACHE / f"C{n}_base.npz")
    s, d0 = b["s"], b["d"]
    nocc = ints.nelec // 2
    aux_f, _ = trimmed(mol, 1e9, 9)
    aux_c, _ = trimmed(mol, {"c06": 0.6, "c03": 0.3, "c1": 1.0, "c01": 0.1}[cheap], 9)
    dfk_f = ints.df_jk(aux_f, operator="erf", omega=OMEGA)
    dfk_c = ints.df_jk(aux_c, operator="erf", omega=OMEGA)
    k_f = lambda d: np.asarray(dfk_f.k(d))  # noqa: E731
    k_c = lambda d: np.asarray(dfk_c.k(d))  # noqa: E731
    f_other = b["f"] + 0.5 * b["k_lr"]  # F0 = F_other - 1/2 c_lr K_exact(D0)
    eye = np.eye(ints.nao)

    def occ_vectors(d):
        w, v = eigh(d, np.linalg.inv(s)) if False else (None, None)
        # orbitals of D: D = 2 C C^T; C from the generalized eigenproblem (S D S) c = l S c
        lam, cv = eigh(s @ d @ s, s)
        return cv[:, -nocc:] * np.sqrt(np.clip(lam[-nocc:], 0, None) / 2.0)

    def k_cv(d, rng, ns):
        cocc = occ_vectors(d)
        z = cocc @ rng.choice([-1.0, 1.0], size=(nocc, ns))
        out = k_c(d)
        for aux, sign in ((aux_f, 1.0), (aux_c, -1.0)):
            bz = np.asarray(ints.df_mo(aux, eye, z, operator="erf", omega=OMEGA))
            out = out + sign * (2.0 / ns) * np.einsum("pms,pns->mn", bz, bz, optimize=True)
        return out

    def e_model(d):
        return float(np.sum(d * f_other)) - 0.25 * float(np.sum(d * k_f(d)))

    def judge(d):
        f = f_other - 0.5 * k_f(d)
        g = f @ d @ s - s @ d @ f
        return np.abs(g).max()

    t = time.perf_counter()
    d_ref, _ = diis_scf(lambda d, it: f_other - 0.5 * k_f(d), d0, s, nocc, iters)
    t_ref = (time.perf_counter() - t) / iters
    e_ref = e_model(d_ref)
    print(f"C{n} frozen SCF, {iters} iterations each, judged with deterministic full-DF K")
    print(f"  full DF (target): |grad| {judge(d_ref):.1e}, |D-D0| {np.abs(d_ref-d0).max():.1e},"
          f" {t_ref:.2f}s/iter")
    t = time.perf_counter()
    d_c, _ = diis_scf(lambda d, it: f_other - 0.5 * k_c(d), d0, s, nocc, iters)
    t_c = (time.perf_counter() - t) / iters
    e_own = float(np.sum(d_c * f_other)) - 0.25 * float(np.sum(d_c * k_c(d_c)))
    print(f"  {cheap} only: own-fit energy err {1e6*(e_own-e_ref):9.3f} uEh;"
          f" full-DF energy at its density err {1e9*(e_model(d_c)-e_ref):9.3f} nEh;"
          f" |grad| {judge(d_c):.1e} |D-Dref| {np.abs(d_c-d_ref).max():.1e} {t_c:.2f}s/iter")
    for ns in ns_list:
        out = []
        for seed in range(seeds):
            rng = np.random.default_rng(1000 + seed)
            t = time.perf_counter()
            # start from the cheap-converged density, as a real code would switch the CV on late
            d_s, hist = diis_scf(lambda d, it: f_other - 0.5 * k_cv(d, rng, ns), d_c, s, nocc,
                                 iters)
            tt = (time.perf_counter() - t) / iters
            out.append((e_model(d_s) - e_ref, judge(d_s), np.abs(d_s - d_ref).max(), tt))
        o = np.array(out)
        print(f"  {cheap}+stoch Ns={ns:>3}: full-DF energy err {1e9*o[:,0].mean():9.3f}"
              f" +- {1e9*o[:,0].std(ddof=1):.3f} nEh |grad| {o[:,1].mean():.1e} |D-Dref| {o[:,2].mean():.1e}"
              f" {o[:,3].mean():.2f}s/iter ({seeds} seeds)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--cheap", default="c06")
    ap.add_argument("--part", choices=["a", "b", "ab"], default="ab")
    ap.add_argument("--ns", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--iters", type=int, default=12)
    args = ap.parse_args()
    if "a" in args.part:
        part_a(args.n, args.cheap, args.ns, args.trials)
    if "b" in args.part:
        part_b(args.n, args.cheap, args.ns, args.iters, max(3, args.trials // 2))


if __name__ == "__main__":
    main()
