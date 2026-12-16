"""C40 at a fixed density via df_mo (no packed AO tensor), plus density-type calibration.

usage: c40.py NAME DENSITY.npy LEVEL...   (LEVEL: m0:1, m1:1, m1:2, recipe)
Exact reference: link_k(erf, 1e-11, csb) at the same density.
"""
import sys
import time

import numpy as np

import family
import ferric
from dfmo import e_lr_dfmo, occ_coeffs
from family import AO, CACHE, OMEGA, ROOT, e_of, family_basis, molecule

sys.path.insert(0, str(ROOT / "prototypes/lr_grid"))
from lr_basis import omega_basis  # noqa: E402

import os

THRESH = float(os.environ.get("THRESH", "1e-11"))
name, dpath, levels = sys.argv[1], sys.argv[2], sys.argv[3:]
mol = molecule(name)
ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled(AO))
d = np.load(dpath)
tag = f"{name}_{dpath.split('/')[-1].replace('.npy', '').replace('D_', '')}"
fe = CACHE / (f"Eexact_dens_{tag}.npy" if THRESH == 1e-11 else f"Eexact_dens_{tag}_{THRESH:g}.npy")
if not fe.exists():
    t = time.perf_counter()
    k, _ = ints.link_k(d, operator="erf", omega=OMEGA, thresh=THRESH, screening="csb")
    np.save(fe, np.array([e_of(d, np.asarray(k)), time.perf_counter() - t]))
ex, tx = (float(v) for v in np.load(fe))
c = occ_coeffs(ints, d)
print(f"{name} [{dpath}]: {mol.natoms()} atoms, nocc {c.shape[1]}, exact {ex:.10f} (link_k {THRESH:g}: {tx:.0f}s)",
      flush=True)
for lev in levels:
    zs = mol.atomic_numbers()
    if lev == "recipe":
        aux = omega_basis(zs)
    else:
        m, n = lev[1:].split(":")
        family.M_RULE = m
        aux = family_basis(zs, int(n))
    e, t = e_lr_dfmo(ints, aux, c)
    de = (e - ex) * 1e6
    print(f"  {lev:>6}: naux {aux.n_functions(mol):5d}  dE {de:.4f} uEh  per atom {de / mol.natoms():.5f}"
          f"  per C {de / int(name.split('_')[1]):.5f}  [df_mo {t:.0f}s]", flush=True)
