"""Shared setup: molecules, RHF reference, orthonormalised DF tensors B_pq^P,
cached to .npz (CACHE dir) so a crash does not lose the SCF/CCD references."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

import ferric

CACHE = Path(
    os.environ.get("ADJC_CACHE", "/home/user/ferric-ml/ms-adjoint-compile/cache")
)

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"
AMMONIA = (
    "4\n\nN 0.0 0.0 0.12\nH 0.0 0.94 -0.28\nH 0.81 -0.47 -0.28\nH -0.81 -0.47 -0.28\n"
)
ETHYLENE = (
    "6\n\nC 0.6695 0 0\nC -0.6695 0 0\n"
    "H 1.2323 0.9289 0\nH 1.2323 -0.9289 0\nH -1.2323 0.9289 0\nH -1.2323 -0.9289 0\n"
)
MOLECULES = {"H2O": WATER, "NH3": AMMONIA, "C2H4": ETHYLENE}


def load(name: str, with_cc: bool = False):
    """dict: eps, Boo (P,i,j), Bov (P,i,a), Bvv (P,a,b) with (pq|rs) = sum_P B_pq^P B_rs^P,
    no, nv, naux, e_mp2/e_mp3 (run_mp3 reference, RI, all electrons), e_ccd if with_cc."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.npz"
    if f.exists():
        d = dict(np.load(f))
        if not with_cc or "e_ccd" in d:
            return {
                k: (np.asarray(v).item() if np.ndim(v) == 0 else v)
                for k, v in d.items()
            }
    mol = ferric.Molecule.from_xyz_string(MOLECULES[name])
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    t0 = time.time()
    ao = ferric.AoIntegrals(mol, bs)
    rhf = ferric.run_rhf(mol, bs, density_conv=1e-11, energy_conv=1e-12)
    C = np.asarray(rhf.mo_coefficients())
    eps = np.asarray(rhf.orbital_energies())
    no = ao.nelec // 2
    T = np.asarray(ao.eri3(aux))
    J = np.asarray(ao.eri2(aux))
    w, U = np.linalg.eigh(J)
    Jmh = (U / np.sqrt(w)) @ U.T
    Bao = np.einsum("PQ,Qmn->Pmn", Jmh, T)
    Bmo = np.einsum("Pmn,mp,nq->Ppq", Bao, C, C)
    d = dict(
        eps=eps,
        Boo=Bmo[:, :no, :no].copy(),
        Bov=Bmo[:, :no, no:].copy(),
        Bvv=Bmo[:, no:, no:].copy(),
        no=no,
        nv=C.shape[1] - no,
        naux=Bmo.shape[0],
        e_hf=rhf.e_total if hasattr(rhf, "e_total") else float("nan"),
    )
    kw = dict(scf_density_conv=1e-11, scf_energy_conv=1e-12)
    r3 = ferric.run_mp3(mol, bs, aux, **kw)
    d["e_mp2"], d["e_mp3"] = r3.e_mp2, r3.e_mp3
    if with_cc:
        rc = ferric.run_ccd(mol, bs, aux, **kw)
        d["e_ccd"] = rc.correlation_energy
    np.savez(f, **d)
    print(f"[{name}] cached {f} in {time.time() - t0:.1f}s", flush=True)
    return {k: (np.asarray(v).item() if np.ndim(v) == 0 else v) for k, v in d.items()}
