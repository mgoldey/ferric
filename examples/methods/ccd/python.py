"""The number of minimal.toml, from Python."""

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("sto-3g")
scf = ferric.run_rhf(mol, basis)
result = ferric.run_ccd(mol, basis)
value = scf.total_energy + result.correlation_energy
print(f"energy = {value:.10f}")
