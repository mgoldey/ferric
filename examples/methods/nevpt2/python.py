"""The number of minimal.toml, from Python."""

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("sto-3g")
result = ferric.run_nevpt2(mol, basis, n_active=4, n_elec_active=(2, 2))
value = result.e_total
print(f"energy = {value:.10f}")
