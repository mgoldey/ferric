"""The number of minimal.toml, from Python."""

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("cc-pvdz")
result = ferric.run_tddft(mol, basis, functional="PBE", method="casida")
value = result.excitation_energies[0]
print(f"lowest excitation = {value:.10f}")
