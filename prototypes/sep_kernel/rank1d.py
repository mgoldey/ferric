"""Q2: numerical rank of the 1D two-electron factor of exp(-t^2 r12^2) over all 1D
primitive-pair densities of a molecule (def2-SVP), per Cartesian direction.

I^{(t,d)}_{ab} = int int rho_a(x1) exp(-t^2 (x1-x2)^2) rho_b(x2) dx1 dx2, where a, b run over the
distinct 1D primitive-pair densities rho = (x-A)^i e^{-alpha (x-A)^2} (x-B)^j e^{-beta (x-B)^2}
that occur in significant 3D primitive pairs (overlap prefactor > PAIR_CUT).

Factorization used (Gaussian semigroup, exact):
  exp(-T(x1-x2)^2) = sqrt(4T/pi) int g(x1-s) g(s-x2) ds,  g(z) = exp(-2T z^2),
so I = sqrt(4T/pi) * int u_a(s) u_b(s) ds with u_a = g * rho_a (closed form, smooth: its
Gaussian exponent is <= 2T). On a fine s-grid, I = U U^T, so the eigenvalues of I are those of
U^T U (n_s x n_s), which is cheap.  Rows are scaled so that diag(I) = 1; then a rank-r
truncation errs by at most lambda_{r+1} in every entry, relative to sqrt(I_aa I_bb).
The grid is checked by halving h.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import gto

ROOT = Path(__file__).resolve().parents[2]
PAIR_CUT = 1e-12
TOLS = (1e-6, 1e-8, 1e-10)


def xyz_text(name: str) -> str:
    if name.startswith("W") and name[1:].isdigit():
        n = int(name[1:])
        lines = (ROOT / "prototypes/lr_local_k/.cache/water_128.xyz").read_text().splitlines()[2:]
        return "\n".join(lines[: 3 * n])
    if name == "water6":
        return "\n".join((ROOT / "prototypes/pari_lr/water6.xyz").read_text().splitlines()[2:])
    lines = (ROOT / f"testdata/molecules/alkane_{name[1:]}.xyz").read_text().splitlines()[2:]
    return "\n".join(ln for ln in lines if ln.strip())


def primitives(name: str):
    mol = gto.M(atom=xyz_text(name), basis="def2-svp", unit="Angstrom", verbose=0)
    prims = []  # (exponent, center(3), l)
    for b in range(mol.nbas):
        l = mol.bas_angular(b)
        c = mol.bas_coord(b)
        for a in mol.bas_exp(b):
            prims.append((float(a), c, l))
    return mol, prims


def pair_densities(prims, d):
    """Distinct 1D pair densities along direction d from significant 3D primitive pairs.
    Returns arrays (alpha, A, i, beta, B, j)."""
    ex = np.array([p[0] for p in prims])
    C = np.array([p[1] for p in prims])
    L = np.array([p[2] for p in prims])
    seen = set()
    n = len(prims)
    for p in range(n):
        q = np.arange(p, n)
        mu = ex[p] * ex[q] / (ex[p] + ex[q])
        r2 = ((C[q] - C[p]) ** 2).sum(1)
        ok = q[np.exp(-mu * r2) > PAIR_CUT]
        for qq in ok:
            k1 = (ex[p], round(C[p, d], 7))
            k2 = (ex[qq], round(C[qq, d], 7))
            for i in range(L[p] + 1):
                for j in range(L[qq] + 1):
                    a, b = (k1 + (i,)), (k2 + (j,))
                    seen.add((a, b) if a <= b else (b, a))
    arr = np.array([(a[0], a[1], a[2], b[0], b[1], b[2]) for a, b in seen])
    return arr


def poly_coeffs(i, j, PA, PB):
    """coefficients c_n of (y+PA)^i (y+PB)^j in powers of y = x - P."""
    from math import comb
    ca = np.array([comb(i, k) * PA ** (i - k) for k in range(i + 1)])
    cb = np.array([comb(j, k) * PB ** (j - k) for k in range(j + 1)])
    return np.convolve(ca, cb)


def smoothed(arr, beta, s):
    """u_a(s) = int exp(-beta (s-x)^2) rho_a(x) dx for every row of arr, on grid s."""
    al, A, i, be, B, j = arr.T
    p = al + be
    P = (al * A + be * B) / p
    K = np.exp(-al * be / p * (A - B) ** 2)
    out = np.empty((len(arr), len(s)))
    q = p + beta
    for r in range(len(arr)):
        c = poly_coeffs(int(i[r]), int(j[r]), P[r] - A[r], P[r] - B[r])
        z = s - P[r]
        m = beta * z / q[r]
        var = 1 / (2 * q[r])
        # moments of N(m, var): M0=1, M1=m, Mn = m M_{n-1} + (n-1) var M_{n-2}
        Mm2, Mm1 = np.ones_like(z), m
        acc = c[0] * Mm2
        if len(c) > 1:
            acc = acc + c[1] * Mm1
        for n in range(2, len(c)):
            Mn = m * Mm1 + (n - 1) * var * Mm2
            acc = acc + c[n] * Mn
            Mm2, Mm1 = Mm1, Mn
        out[r] = K[r] * np.sqrt(np.pi / q[r]) * np.exp(-p[r] * beta / q[r] * z ** 2) * acc
    return out


def spectrum(arr, t, hfac=0.25):
    T = t * t
    beta = 2 * T
    h = hfac / np.sqrt(beta)
    lo = arr[:, [1, 4]].min() - 9 / np.sqrt(beta)
    hi = arr[:, [1, 4]].max() + 9 / np.sqrt(beta)
    s = np.arange(lo, hi + h, h)
    U = smoothed(arr, beta, s)
    U /= np.linalg.norm(U, axis=1, keepdims=True)  # diag(I) = 1
    G = U.T @ U
    ev = np.linalg.eigvalsh(G)[::-1]
    return ev, len(s), hi - lo


def main():
    names = sys.argv[1].split(",")
    ts = [float(x) for x in sys.argv[2].split(",")]
    out = Path(sys.argv[3])
    for name in names:
        mol, prims = primitives(name)
        coords = mol.atom_coords()
        ext = coords.max(0) - coords.min(0)
        for d in range(3):
            t0 = time.perf_counter()
            arr = pair_densities(prims, d)
            for t in ts:
                ev, ns, span = spectrum(arr, t)
                ev2, ns2, _ = spectrum(arr, t, hfac=0.125)
                row = {"system": name, "nao": mol.nao_nr(), "dir": "xyz"[d],
                       "extent_bohr": round(float(ext[d]), 2), "t": t,
                       "n_pairs_1d": len(arr), "n_s": ns, "lambda_max": float(ev[0])}
                for tol in TOLS:
                    r1 = int((ev > tol).sum())
                    r2 = int((ev2 > tol).sum())
                    row[f"rank_{tol:.0e}"] = r1
                    row[f"rank_{tol:.0e}_h/2"] = r2
                row["sec"] = round(time.perf_counter() - t0, 1)
                print(json.dumps(row), flush=True)
                with out.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
