"""Molecular systems -> (h, eri, e_core, na, nb, e_fci) via ferric full-space CASCI (= FCI)."""

import numpy as np
from ferric import Molecule, BasisSet, run_casci
import dualcert as dc


def geometry(name, x):
    """x = bond-length parameter in Angstrom."""
    if name == "H4":  # linear chain, spacing x
        return ["H"] * 4, [[0, 0, i * x] for i in range(4)]
    if name == "H6":
        return ["H"] * 6, [[0, 0, i * x] for i in range(6)]
    if name == "H4sq":  # square, side x
        return ["H"] * 4, [[0, 0, 0], [x, 0, 0], [x, x, 0], [0, x, 0]]
    if name == "LiH":
        return ["Li", "H"], [[0, 0, 0], [0, 0, x]]
    if name == "N2":
        return ["N", "N"], [[0, 0, 0], [0, 0, x]]
    if name == "H2O":  # x = OH length, fixed 104.5 deg
        a = np.deg2rad(104.5) / 2
        return ["O", "H", "H"], [
            [0, 0, 0],
            [x * np.sin(a), 0, x * np.cos(a)],
            [-x * np.sin(a), 0, x * np.cos(a)],
        ]
    raise ValueError(name)


def to_lowdin(mol, bs, h, eri, C):
    """Rotate (h, eri) from the active RHF MOs to the symmetric-orthogonalised (Loewdin) AO basis.
    The full-space energy is invariant; the orbital frame is now geometry-continuous."""
    from ferric import AoIntegrals

    S = AoIntegrals(mol, bs).overlap()
    w, v = np.linalg.eigh(S)
    Sh = (v * np.sqrt(w)) @ v.T
    T = Sh @ C  # (nao, norb), orthogonal since C^T S C = 1
    assert np.allclose(T.T @ T, np.eye(T.shape[1]), atol=1e-8)
    hL = T @ h @ T.T
    eL = np.einsum("pi,qj,rk,sl,ijkl->pqrs", T, T, T, T, eri, optimize=True)
    return hL, eL


def mo_in_lowdin(mol, bs, C):
    """Active RHF MOs expressed in the Loewdin AO basis (columns); used to sign-align MO frames."""
    from ferric import AoIntegrals

    S = AoIntegrals(mol, bs).overlap()
    w, v = np.linalg.eigh(S)
    return ((v * np.sqrt(w)) @ v.T) @ C


def system(name, x, with_rdm=True, frame="mo"):
    el, xyz = geometry(name, x)
    mol = Molecule.from_arrays(el, xyz)
    bs = BasisSet.bundled("sto-3g")
    # number of orbitals / electrons
    Z = {"H": 1, "Li": 3, "N": 7, "O": 8}
    ne = sum(Z[e] for e in el)
    # number of basis functions: from a first call with large n_active would fail; use table
    nb = {"H": 1, "Li": 5, "N": 5, "O": 5}
    norb = sum(nb[e] for e in el)
    r = run_casci(
        mol, bs, norb, (ne // 2, ne // 2), active_start=0, compute_rdms=with_rdm
    )
    h, eri = r.h_active, r.eri_active
    if frame == "lowdin":
        h, eri = to_lowdin(mol, bs, h, eri, r.mo_coeff_active)
    return dict(
        h=h,
        eri=eri,
        e_core=r.e_core,
        na=ne // 2,
        nb=ne // 2,
        e_fci=r.e_total,
        e_hf=r.rhf_energy,
        res=r,
        T=mo_in_lowdin(mol, bs, r.mo_coeff_active),
        name=name,
        x=x,
    )


def problem(s):
    return dc.Problem.build(s["h"], s["eri"], s["e_core"], s["na"], s["nb"])
