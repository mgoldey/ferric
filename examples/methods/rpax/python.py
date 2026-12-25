"""The number of minimal.toml, from Python."""

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("cc-pvdz")
# None in place of the fitting basis would take exact integrals; the CLI fits them.
aux = ferric.BasisSet.bundled("cc-pvdz-ri")
scf = ferric.run_rhf(mol, basis)
result = ferric.run_rpax(mol, basis, aux, scf)
value = result["total_energy"]
print(f"energy = {value:.10f}")
