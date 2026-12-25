"""The number of minimal.toml, from Python."""

import ferric
from ferric.units import HARTREE_TO_EV

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("cc-pvdz")
result = ferric.run_gw(mol, basis)
value = -HARTREE_TO_EV * result.eps_qp[result.mo_indices.index(4)]
print(f"HOMO IP (eV) = {value:.10f}")
