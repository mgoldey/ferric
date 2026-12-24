"""The number of minimal.toml, from Python."""

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("6-31g")
result = ferric.run_opmp3(mol, basis)
value = result.total("ssd-opmp3")
print(f"energy = {value:.10f}")
