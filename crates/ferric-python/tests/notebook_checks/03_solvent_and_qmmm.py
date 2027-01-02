# ruff: noqa: F821
# Runs in the notebook's kernel after its last cell. Values: this notebook,
# HF / MP2 in aug-cc-pVDZ, checked against PySCF 2.15 (point charges and
# counterpoise interaction energies) when written.
shift = {n: (wet[n].energy - gas[n].energy) * KCAL for n in SOLUTES}
assert abs(shift["water"] + 6.49) < 0.05, shift
assert abs(shift["methane"] + 0.33) < 0.05, shift
assert abs(dipole_debye(mols["water"], gas["water"]) - 2.006) < 0.005
assert abs(dipole_debye(mols["water"], wet["water"]) - 2.373) < 0.005
assert dipole_debye(mols["methane"], wet["methane"]) < 0.01

# The dielectric scan: monotonic, and most of it arrives by chloroform.
for name in SOLUTES:
    assert np.all(np.diff(scan[name][:, 1]) < 0), scan[name]
assert (
    scan["water"][list(scan["water"][:, 0]).index(4.71), 1] / scan["water"][-1, 1]
    > 0.65
)
assert np.max(np.abs(np.abs(fraction) - sphere)) < 0.04

# Interaction energies (kcal/mol) at the contact and squeezed distances.
for solute, d, mp2, hf, charges, charges_lj in [
    ("water", 2.9, -4.35, -3.53, -7.06, -6.42),
    ("water", 2.2, 20.93, 23.43, -23.94, 16.12),
    ("methane", 3.7, -0.49, 0.03, -0.75, -0.61),
    ("methane", 2.8, 7.99, 10.53, -4.05, 103.16),
]:
    i = DISTANCES[solute].index(d)
    got = [curves[solute][k][i] for k in ("mp2", "hf", "charges", "charges_lj")]
    assert np.allclose(got, [mp2, hf, charges, charges_lj], atol=0.05), (solute, d, got)

# Bare charges miss the repulsive wall; the full calculation has it.
for solute in SOLUTES:
    assert curves[solute]["charges"][0] < 0 < curves[solute]["mp2"][0]

# The notebook reads "charges only" from res.scf_energy and "charges + LJ" from
# res.energy, so the force field must be in the second and not in the first.
atoms = [a for part in pair_geometry("water", 2.5) for a in part]
system = ferric.QmmmSystem(
    [a[0] for a in atoms],
    [a[1] for a in atoms],
    [0.0] * 3 + TIP3P_CHARGE,
    qm_indices=[0, 1, 2],
)
bare = ferric.run_qmmm(system, "aug-cc-pvdz", method="rhf")
assert (
    abs((bare.energy - ferric.run_rhf(make(atoms[:3]), basis).energy) * KCAL + 13.33)
    < 0.05
)
sigma, eps_lj = zip(*(LJ_SOLUTE["water"] + LJ_WATER))
topology = ferric.MmTopology.from_amber_units(
    [0.0] * 3 + TIP3P_CHARGE,
    list(sigma),
    list(eps_lj),
    [(0, 1, 0.0, 1.0), (0, 2, 0.0, 1.0), (3, 4, 0.0, 1.0), (3, 5, 0.0, 1.0)],
    [],
    [],
)
with_ff = ferric.run_qmmm(system, "aug-cc-pvdz", method="rhf", mm_topology=topology)
assert abs(with_ff.mm_energy["total"]) > 1e-3
assert abs(with_ff.scf_energy - bare.energy) < 1e-8
assert abs(with_ff.energy - bare.energy - with_ff.mm_energy["total"]) < 1e-8

# The distances at which section 3 says the point charges stop agreeing with MP2.
for solute, near, far, off, beyond in [
    ("water", 3.2, 3.8, 0.6, 0.1),
    ("methane", 3.7, 4.1, 0.26, 0.05),
]:
    error = curves[solute]["charges"] - curves[solute]["mp2"]
    i = DISTANCES[solute].index(near)
    assert abs(abs(error[i]) - off) < 0.05, (solute, error)
    assert np.all(np.abs(error[DISTANCES[solute].index(far) :]) < beyond), error
