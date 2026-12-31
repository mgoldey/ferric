#!/usr/bin/env python3
"""PySCF reference functionals for crates/ferric-python/tests/test_localize.py.

Ethylene, cc-pVDZ, all eight occupied orbitals. Prints, for each scheme, the
functional ferric reports, evaluated on PySCF's localized orbitals:

* pipek-mezey: sum over atoms and orbitals of the squared Mulliken population
* ibo: the same over IAO populations with STO-3G as the minimal basis (p = 2)
* edmiston-ruedenberg: sum_i (ii|ii), fitted in def2-universal-jkfit
"""

import numpy as np
from pyscf import df, gto, lib, lo, scf

GEOM = """C 0 0 0.665; C 0 0 -0.665; H 0 0.923 1.237; H 0 -0.923 1.237;
H 0 0.923 -1.237; H 0 -0.923 -1.237"""


def best(make, c, functional, tries=8):
    """The highest functional over several starting rotations."""
    rng = np.random.default_rng(0)
    values = []
    for k in range(tries):
        q = (
            np.eye(c.shape[1])
            if k == 0
            else np.linalg.qr(rng.standard_normal((c.shape[1],) * 2))[0]
        )
        loc = make(c @ q)
        # Start from the rotated orbitals. PySCF's default guess is rebuilt from
        # atomic orbitals on every run and can stop at a lower maximum.
        loc.init_guess = None
        loc.conv_tol = 1e-12
        loc.max_cycle = 500
        values.append(functional(loc.kernel()))
    return max(values)


def main():
    mol = gto.M(atom=GEOM, basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    occ = mf.mo_coeff[:, mf.mo_occ > 0]
    s = mf.get_ovlp()
    atoms = [range(a, b) for _, _, a, b in mol.aoslice_by_atom()]

    def pm(c):
        sc = s @ c
        return sum(float(((c[list(r)] * sc[list(r)]).sum(0) ** 2).sum()) for r in atoms)

    def pipek(c):
        loc = lo.PM(mol, c)
        loc.pop_method = "mulliken"
        loc.exponent = 2
        return loc

    print("PM_REF =", repr(best(pipek, occ, pm)), flush=True)

    iao = lo.iao.iao(mol, occ, minao="sto-3g")
    iao = lo.orth.vec_lowdin(iao, s)
    imol = lo.iao.reference_mol(mol, minao="sto-3g")
    iatoms = [range(a, b) for _, _, a, b in imol.aoslice_by_atom()]

    def ibo(c):
        x = iao.T @ s @ c
        return sum(float(((x[list(r)] ** 2).sum(0) ** 2).sum()) for r in iatoms)

    values = []
    rng = np.random.default_rng(0)
    for k in range(8):
        q = (
            np.eye(occ.shape[1])
            if k == 0
            else np.linalg.qr(rng.standard_normal((occ.shape[1],) * 2))[0]
        )
        loc = lo.ibo.ibo(
            mol,
            occ @ q,
            iaos=lo.iao.iao(mol, occ, minao="sto-3g"),
            exponent=2,
            grad_tol=1e-9,
            max_iter=500,
            verbose=0,
        )
        values.append(ibo(loc))
    print("IBO_REF =", repr(max(values)), flush=True)

    auxmol = df.addons.make_auxmol(mol, "def2-universal-jkfit")
    cderi = df.incore.cholesky_eri(mol, auxmol=auxmol)

    def er(c):
        b = np.array([np.diag(c.T @ lp @ c) for lp in lib.unpack_tril(cderi)])
        return float((b**2).sum())

    # From the canonical orbitals or a random rotation PySCF's ER stops on a
    # lower stationary point, so start it from a perturbed Boys solution.
    boys = lo.Boys(mol, occ)
    boys.init_guess = None
    boys.conv_tol = 1e-12
    x = boys.kernel()
    rng = np.random.default_rng(1)
    values = []
    for _ in range(2):
        q = np.linalg.qr(np.eye(8) + 0.2 * rng.standard_normal((8, 8)))[0]
        loc = lo.ER(mol, x @ q)
        loc.init_guess = None
        loc.conv_tol = 1e-10
        loc.max_cycle = 500
        values.append(er(loc.kernel()))
    print("ER_REF =", repr(max(values)), flush=True)


if __name__ == "__main__":
    main()
