"""Check the separable form against pyscf erf integrals.

(ab|erf(w r)/r|cd) = (2/sqrt(pi)) int_0^w dt prod_{d=x,y,z} I^{(t,d)}_{ab,cd}, with the 1D
factors from rank1d.smoothed (semigroup form). Basis: decontracted def2-SVP, Cartesian, on a
water dimer; random primitive quartets; compared after dividing by sqrt((ab|ab)(cd|cd)) so
pyscf's normalization cancels. Usage: validate.py [n_t]
"""
import sys

import numpy as np
from pyscf import gto

from rank1d import smoothed

W = 0.3
XYZ = """O 0 0 0; H 0.757 0.586 0; H -0.757 0.586 0;
O 0.3 -0.2 2.9; H 1.0 0.3 3.3; H -0.4 0.3 3.3"""


def main():
    nt = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    mol = gto.M(atom=XYZ, basis={e: gto.uncontract(gto.basis.load("def2-svp", e)) for e in "OH"},
                cart=True, verbose=0)
    fun = []  # (exp, center, (lx,ly,lz)) in pyscf cart order
    for b in range(mol.nbas):
        l = mol.bas_angular(b)
        a = float(mol.bas_exp(b)[0])
        c = mol.bas_coord(b)
        for lx in reversed(range(l + 1)):
            for ly in reversed(range(l + 1 - lx)):
                fun.append((a, c, (lx, ly, l - lx - ly)))
    assert len(fun) == mol.nao
    rng = np.random.default_rng(0)
    nq = 300
    quads = rng.integers(0, mol.nao, size=(nq, 4))
    with mol.with_range_coulomb(W):
        eri = mol.intor("int2e_cart", aosym="s1").reshape([mol.nao] * 4)
    u, wq = np.polynomial.legendre.leggauss(nt)
    tk, wk = W * 0.5 * (u + 1), W * 0.5 * wq

    def sep(a, b, c, d):
        val = 0.0
        for t, w in zip(tk, wk):
            beta = 2 * t * t
            h = 0.1 / np.sqrt(beta)
            prod = 1.0
            for k in range(3):
                lo = min(f[1][k] for f in (a, b, c, d)) - 12 / np.sqrt(beta)
                hi = max(f[1][k] for f in (a, b, c, d)) + 12 / np.sqrt(beta)
                s = np.arange(lo, hi, h)
                rows = np.array([[a[0], a[1][k], a[2][k], b[0], b[1][k], b[2][k]],
                                 [c[0], c[1][k], c[2][k], d[0], d[1][k], d[2][k]]])
                U = smoothed(rows, beta, s)
                prod *= np.sqrt(4 * t * t / np.pi) * h * U[0] @ U[1]
            val += w * prod
        return 2 / np.sqrt(np.pi) * val

    errs = []
    for i, j, k, l in quads:
        if min(eri[i, j, i, j], eri[k, l, k, l]) < 1e-14:
            continue
        ref = eri[i, j, k, l] / np.sqrt(eri[i, j, i, j] * eri[k, l, k, l])
        got = sep(fun[i], fun[j], fun[k], fun[l]) / np.sqrt(
            sep(fun[i], fun[j], fun[i], fun[j]) * sep(fun[k], fun[l], fun[k], fun[l]))
        errs.append(abs(got - ref))
    errs = np.array(errs)
    print(f"n_t={nt}: {len(errs)} random primitive quartets, max |normalized diff| = {errs.max():.2e}, "
          f"median {np.median(errs):.2e}")


if __name__ == "__main__":
    main()
