"""The number of minimal.toml, from Python."""

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("cc-pvdz")
scf = ferric.run_rhf(mol, basis)
result = ferric.run_rpax(mol, basis, None, scf)
value = result["total_energy"]
print(f"energy = {value:.10f}")
