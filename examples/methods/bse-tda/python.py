"""The number of minimal.toml, from Python."""

import ferric
from ferric.units import HARTREE_TO_EV

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("cc-pvdz")
result = ferric.run_bse_tda(mol, basis)
value = HARTREE_TO_EV * result.omega[0]
print(f"lowest excitation (eV) = {value:.10f}")
