"""Size consistency: (H2O)2 at 50 A vs 2 x H2O, error vs exact erf K at fixed density.

Two densities for the dimer: its own SCF density, and the block-diagonal
D_A (+) D_B built from the monomer reference density (so the only difference
from 2 x monomer is the fit itself).
"""
from pathlib import Path

import numpy as np

import ferric
from family import CACHE, JKFIT, OMEGA, ROOT, Case, e_of, family_basis
import sys

sys.path.insert(0, str(ROOT / "prototypes/lr_grid"))
from lr_basis import omega_basis  # noqa: E402

SEP = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
lines = (ROOT / "testdata/molecules/water.xyz").read_text().splitlines()
atoms = [ln for ln in lines[2:] if ln.strip()]
dimer = [f"{len(atoms) * 2}", f"water dimer {SEP} A"] + atoms + [
    (lambda p: f"{p[0]} {float(p[1]) + SEP} {p[2]} {p[3]}")(ln.split()) for ln in atoms]
f = CACHE / f"water2_{SEP:g}.xyz"
f.write_text("\n".join(dimer) + "\n")

mono = Case("water")
dim = Case(f"xyz:{f}")
nm = mono.ao.n_functions(mono.mol)
dblock = np.zeros_like(dim.D)
dblock[:nm, :nm] = mono.D
dblock[nm:, nm:] = mono.D
ints = dim.ints
kx, _ = ints.link_k(dblock, operator="erf", omega=OMEGA, thresh=1e-11, screening="csb")
ex_block = e_of(dblock, np.asarray(kx))
print(f"exact: E(dimer, block D) - 2 E(mono) = {(ex_block - 2 * mono.e_exact) * 1e6:.6f} uEh")
print(f"dimer SCF D vs block D max|dD| = {np.abs(dim.D - dblock).max():.2e}")
for lev in ["jkfit", "recipe", "1", "2", "3"]:
    zs = dim.mol.atomic_numbers()
    aux = (ferric.BasisSet.bundled(JKFIT) if lev == "jkfit" else
           omega_basis(zs) if lev == "recipe" else family_basis(zs, int(lev)))
    em = mono.err(aux)[0]
    ed = dim.err(aux)[0]
    k = np.asarray(ints.df_jk(aux, operator="erf", omega=OMEGA).k(dblock))
    eb = (e_of(dblock, k) - ex_block) * 1e6
    print(f"{lev:>6}: mono {em:.6f}  2x mono {2 * em:.6f}  dimer(SCF D) {ed:.6f}  "
          f"dimer(block D) {eb:.6f}  block - 2 mono {eb - 2 * em:.2e} uEh", flush=True)
