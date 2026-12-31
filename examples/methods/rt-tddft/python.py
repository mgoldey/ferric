"""The number of minimal.toml, from Python."""

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
basis = ferric.BasisSet.bundled("sto-3g")
result = ferric.run_rt_tddft(mol, basis, dt=0.2, n_steps=300)
omega, _, strength = result.spectrum()
peak = strength.argmax()
print(f"strongest line = {omega[peak]:.4f}")
