"""Moment-expansion LR exchange vs exact erf: energy per order, per pair, and K.

python run.py --n 4 --nmax 6
"""

from __future__ import annotations

import argparse
import math
import resource
import time

import numpy as np

from mpole import OMEGA, Moments, kernel_W_orders, load, monomials

PRE = 2 * OMEGA / math.sqrt(math.pi)


def nmono(d):
    return (d + 1) * (d + 2) * (d + 3) // 6


def exact_pairs(ints, C, blk=8):
    """(ij|erf|ij) for all i, j by blocks of j (integral-direct ao2mo)."""
    n = C.shape[1]
    P = np.zeros((n, n))
    for j0 in range(0, n, blk):
        Cj = C[:, j0 : j0 + blk]
        X = np.asarray(ints.ao2mo(C, Cj, C, Cj, operator="erf", omega=OMEGA))
        for jj in range(Cj.shape[1]):
            P[:, j0 + jj] = X[:, jj, :, jj].diagonal()
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--nmax", type=int, default=6)
    ap.add_argument("--kN", type=int, nargs="*", default=None, help="orders to build K at")
    ap.add_argument("--pairs", action="store_true", help="exact per-pair reference (ao2mo)")
    args = ap.parse_args()
    mol, bs, ints, D, C, R = load(args.n)
    nao, nocc = C.shape
    print(f"C{args.n}: nao {nao} nocc {nocc}  omega {OMEGA}")

    t = time.perf_counter()
    _, Kex = ints.jk(D, operator="erf", omega=OMEGA)
    Kex = np.asarray(Kex)
    t_jk = time.perf_counter() - t
    t = time.perf_counter()
    Klk = np.asarray(ints.link_k(D, operator="erf", omega=OMEGA, thresh=1e-11, screening="csb")[0])
    t_link = time.perf_counter() - t
    Eex = -0.25 * float(np.sum(D * Kex))
    print(f"exact erf jk {t_jk:.2f}s  link_k {t_link:.2f}s (|dK| {abs(Klk-Kex).max():.1e})")
    print(f"E_LR exact = {Eex:.8f}")

    dmax = 2 * args.nmax
    t = time.perf_counter()
    M = Moments(mol, bs, dmax)
    G = M.contract(C)
    t_mom = time.perf_counter() - t
    A = [M.shifted(G, j, R[j], M.mons) for j in range(nocc)]
    t_shift = time.perf_counter() - t - t_mom
    print(f"moments to degree {dmax} ({len(M.mons)} monomials): {t_mom:.1f}s + shift {t_shift:.1f}s")

    Ws = kernel_W_orders(args.nmax, OMEGA, M.mons)
    # pair moments m[j][a, i] = sum_mu C_mu i A_j[a, mu]
    m = [Aj @ C for Aj in A]
    # per-order pair contributions (ij|ij)_n
    contrib = np.zeros((args.nmax + 1, nocc, nocc))
    for n, W in enumerate(Ws):
        k = nmono(2 * n)
        Wk = W[:k, :k]
        for j in range(nocc):
            mj = m[j][:k]
            contrib[n, :, j] = PRE * np.einsum("ai,ab,bi->i", mj, Wk, mj)
    cum = np.cumsum(contrib, axis=0)

    if args.pairs:
        t = time.perf_counter()
        Pex = exact_pairs(ints, C)
        print(f"exact pairs (ao2mo) {time.perf_counter()-t:.1f}s; check -sum = "
              f"{-Pex.sum():.8f} vs {Eex:.8f}")
    else:
        Pex = None

    print("\nENERGY: order N (terms up to r12^2N), E_N - E_exact (uEh)")
    print(f"{'N':>3} {'dE uEh':>14} {'dE/atom':>10}", end="")
    if Pex is not None:
        print(f" {'max|pair err|':>14} {'diag i=j':>12} {'offdiag':>12}", end="")
    print()
    nat = len(mol.atomic_numbers())
    for n in range(args.nmax + 1):
        E = -cum[n].sum()
        line = f"{n:>3} {(E-Eex)*1e6:>14.3f} {(E-Eex)*1e6/nat:>10.3f}"
        if Pex is not None:
            err = cum[n] - Pex
            dg = -np.trace(err)
            od = -(err.sum() - np.trace(err))
            line += f" {abs(err).max()*1e6:>14.3f} {dg*1e6:>12.3f} {od*1e6:>12.3f}"
        print(line)

    if Pex is not None:
        np.save(f"pairs_C{args.n}.npy", np.stack([Pex, *cum]))
        np.save(f"centers_C{args.n}.npy", R)
        # which pairs fail at the highest order
        err = np.abs(cum[-1] - Pex)
        dist = np.linalg.norm(R[:, None] - R[None], axis=-1)
        print("\nper-pair |error| at N=nmax, by centroid distance (bohr):")
        for lo, hi in ((0, 1e-9), (1e-9, 3), (3, 6), (6, 10), (10, 1e9)):
            sel = (dist >= lo) & (dist < hi) if hi > 1e-9 else dist < hi
            if sel.any():
                print(f"  [{lo:>4g},{hi:>4g}) n={sel.sum():>5} max {err[sel].max()*1e6:10.3f} uEh"
                      f"  sum {err[sel].sum()*1e6:10.3f}  |exact| max {abs(Pex[sel]).max():.2e}")
        # per-order magnitude of diag terms: series behaviour for the worst pair
        w = np.unravel_index(np.argmax(err), err.shape)
        print(f"worst pair {w}: exact {Pex[w]:.8f}, partial sums", [f"{cum[n][w]:.8f}"
              for n in range(args.nmax + 1)])

    if args.kN:
        print("\nK MATRIX")
        for N in args.kN:
            k = nmono(2 * N)
            W = sum(Ws[: N + 1])[:k, :k]
            t = time.perf_counter()
            K = np.zeros((nao, nao))
            for j in range(nocc):
                Aj = A[j][:k]
                K += Aj.T @ (W @ Aj)
            K *= 2 * PRE
            tk = time.perf_counter() - t
            dE = -0.25 * float(np.sum(D * K)) - Eex
            print(f"N={N} (deg {2*N}, {k} mono): max|dK| {abs(K-Kex).max():.2e}  "
                  f"dE {dE*1e6:.3f} uEh  contraction {tk:.2f}s")
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB")


if __name__ == "__main__":
    main()
