"""The number of minimal.toml, from Python."""

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("cc-pvdz")
result = ferric.run_tdhf_static_polarizability(mol, basis, None, xc="PBE", scissor=0.36)
value = result.iso
print(f"isotropic polarizability (a.u.) = {value:.10f}")
