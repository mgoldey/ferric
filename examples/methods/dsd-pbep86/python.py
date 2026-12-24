"""The number of minimal.toml, from Python."""

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("cc-pvdz")
result = ferric.run_double_hybrid(mol, basis, kind="dsd-pbep86")
value = result.total_energy
print(f"energy = {value:.10f}")
