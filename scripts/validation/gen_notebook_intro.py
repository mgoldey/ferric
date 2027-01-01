#!/usr/bin/env python3
"""PySCF reference values for examples/notebooks/01_quickstart.ipynb and
02_orbitals_and_esp.ipynb.

Every number a notebook compares ferric with, where the reference is PySCF, is
printed here. The cation is unrestricted HF at the neutral geometry. The
optimized geometries minimize PySCF energies over the two C2v coordinates of
water (O-H length and H-O-H angle), with no gradient code.

OPENBLAS_NUM_THREADS=1 python scripts/validation/gen_notebook_intro.py
"""

import numpy as np
import pyscf
from pyscf import cc, df, gto, scf
from pyscf.mp import dfmp2
from scipy.optimize import minimize

WATER = "O 0 0 0.117790; H 0 0.755453 -0.471161; H 0 -0.755453 -0.471161"
AMMONIA = (
    "N 0 0 0.116489; H 0 0.939731 -0.271808; "
    "H 0.813831 -0.469865 -0.271808; H -0.813831 -0.469865 -0.271808"
)
# bond length of WATER, Angstrom
R_OH = np.hypot(0.755453, 0.117790 + 0.471161)
AU_TO_DEBYE = 2.541746


def molecule(atom, basis, charge=0, spin=0):
    return gto.M(atom=atom, basis=basis, charge=charge, spin=spin, verbose=0)


def rhf(atom, basis):
    mf = scf.RHF(molecule(atom, basis))
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return mf


def bent(r, degrees):
    half = np.radians(degrees) / 2
    y, z = r * np.sin(half), -r * np.cos(half)
    return f"O 0 0 0; H 0 {y} {z}; H 0 {-y} {z}"


def optimize(energy):
    res = minimize(
        lambda x: energy(bent(*x)),
        [0.96, 104.0],
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-10},
    )
    assert res.success
    return res.x, res.fun


def rimp2_energy(atom, basis="cc-pvdz"):
    mf = rhf(atom, basis)
    mp2 = dfmp2.DFMP2(mf)
    mp2.with_df = df.DF(mf.mol, auxbasis=basis + "-ri")
    return mf.e_tot + mp2.kernel()[0]


def main():
    print("PySCF", pyscf.__version__)
    for basis in ("sto-3g", "cc-pvdz", "cc-pvtz", "cc-pvqz", "def2-tzvp"):
        print(f"water RHF/{basis:10s} {rhf(WATER, basis).e_tot:.10f}")

    mf = rhf(WATER, "cc-pvdz")
    print(f"water RI-MP2/cc-pVDZ   {rimp2_energy(WATER):.10f}")
    ccsd = cc.CCSD(mf)
    ccsd.conv_tol = 1e-9
    ccsd.kernel()
    print(f"water CCSD(T)/cc-pVDZ  {ccsd.e_tot + ccsd.ccsd_t():.10f}")

    print(f"water linear RHF/cc-pVDZ  {rhf(bent(R_OH, 180.0), 'cc-pvdz').e_tot:.10f}")
    print(f"ammonia RHF/cc-pVDZ    {rhf(AMMONIA, 'cc-pvdz').e_tot:.10f}")

    for basis in ("cc-pvdz", "cc-pvtz"):
        for name, energy in (
            ("RHF", lambda a: rhf(a, basis).e_tot),
            ("RI-MP2", lambda a: rimp2_energy(a, basis)),
        ):
            (r, angle), e = optimize(energy)
            print(
                f"optimized {name}/{basis}: r = {r:.5f} A, angle = {angle:.3f}, E = {e:.8f}"
            )

    # orbitals and electrostatic potential
    mol = mf.mol
    n_occ = mol.nelectron // 2
    print("orbital energies", np.round(mf.mo_energy[: n_occ + 1], 8))
    cation = scf.UHF(molecule(WATER, "cc-pvdz", charge=1, spin=1))
    cation.conv_tol = 1e-11
    cation.kernel()
    assert cation.converged
    print(f"cation UHF/cc-pVDZ     {cation.e_tot:.10f}")
    for basis in ("cc-pvdz", "aug-cc-pvdz"):
        mf = rhf(WATER, basis)
        mol, dm = mf.mol, mf.make_rdm1()
        dip = mf.dip_moment(mol, dm, unit="AU", verbose=0)
        print(
            f"dipole RHF/{basis}: {dip} a.u. = {np.linalg.norm(dip) * AU_TO_DEBYE:.5f} D"
        )
        point = np.array([0.0, 0.0, 3.0])  # Bohr
        nuclear = sum(
            z / np.linalg.norm(point - r)
            for z, r in zip(mol.atom_charges(), mol.atom_coords())
        )
        with mol.with_rinv_origin(point):
            electronic = np.einsum("ij,ij->", mol.intor("int1e_rinv"), dm)
        print(f"ESP RHF/{basis} at (0, 0, 3) Bohr: {nuclear - electronic:.10f}")

    mf = rhf(AMMONIA, "cc-pvdz")
    dip = mf.dip_moment(mf.mol, mf.make_rdm1(), unit="AU", verbose=0)
    print(f"ammonia dipole RHF/cc-pVDZ: {np.linalg.norm(dip) * AU_TO_DEBYE:.5f} D")


if __name__ == "__main__":
    main()
