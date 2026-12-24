"""The number of minimal.toml, from Python."""

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/h2.xyz")
basis = ferric.BasisSet.bundled("aug-cc-pvtz")
result = ferric.run_scs_mp2_2terfc(mol, basis)
value = result.total_energy
print(f"energy = {value:.10f}")
