# ruff: noqa: F821
# Run in the notebook's kernel after its last cell.

# The frequency integral of section 1 against the plasmon formula and the Riccati solve.
plasmon = ferric.run_plasmon_rpa(water, bs, aux, frozen_core=1)
riccati = ferric.run_drpa(water, bs, aux, frozen_core=1)
assert abs(plasmon.e_rpa - e_numpy) < 1e-6
assert abs(riccati["e_corr"] - e_numpy) < 1e-6

# The drawn modes are those of the numpy response (with the 1s, so only close).
assert np.all(np.diff(strength) <= 1e-12) and strength[-1] >= -1e-10
assert abs(strength[0] - largest) < 0.01
assert len(cubes) == 3

# Order 2 is MP2 without exchange; the series alternates and cannot converge.
mp2 = ferric.run_scs_mp2(water, bs, aux, c_os=1.0, c_ss=1.0, frozen_core=1)
assert abs(terms[0] - 2 * mp2.e_os) < 1e-6
assert largest > 1
assert np.all(np.diff(np.sign(terms)) != 0)

# The argon pair: HF repels everywhere, RPA correlation binds.
assert min(hf_curve) > -1e-4
assert -0.08 < min(rpa_curve) < -0.04
assert distances[int(np.argmin(rpa_curve))] == 4.4

# Stretched H2: FCI is the yardstick, and CCSD (exact for two electrons, here
# with fitted integrals) agrees with it.
h2_end = ferric.Molecule.from_xyz_string("2\n\nH 0 0 0\nH 0 0 5.0\n", 0, 1)
ccsd = ferric.run_ccsd(h2_end, h2_basis, h2_aux)
scf_end = ferric.run_rhf(h2_end, h2_basis)
assert abs(scf_end.energy + ccsd.correlation_energy - h2_fci[-1]) < 5e-4
assert abs(h2_fci[-1] - two_atoms) < 1e-4 and abs(fci_10 - two_atoms) < 1e-4
# The eigenvalue passes 1 between 1.0 and 1.5 A and keeps growing.
assert h2_lam[1] < 1 < h2_lam[2] and np.all(np.diff(h2_lam) > 0)
# MP2: above exact, turns round, ends below two atoms and keeps falling.
assert h2_mp2[5] > h2_fci[5] and np.all(np.diff(h2_mp2[5:]) < 0)
assert h2_mp2[-1] < two_atoms - 1e-3 and mp2_10 < two_atoms - 0.25
# RPA: too low near the bond, too high far out, with a hump near 4.5 A.
kcal = units.HARTREE_TO_KCAL_MOL
assert -12 < (h2_rpa[0] - h2_fci[0]) * kcal < -8
assert 55 < (h2_rpa[-1] - h2_fci[-1]) * kcal < 65
assert h2_r[int(np.argmax(h2_rpa[5:])) + 5] == 4.5
assert h2_rpa[-1] < h2_rpa[-2] and rpa_10 < h2_rpa[-1] - 0.01
assert -0.02 < h_rpa.e_rpa < -0.008

# The long-range law.
assert -6.25 < slope < -6.0
assert np.all(np.diff(local) > 0) and np.all(local < -6.0)
assert c6_term < 0 and c8_term < 0 and worst < 0.01
assert abs(hf_curve[-1]) < 1e-3
assert np.all(np.abs(far_hf) * 100 < np.abs(far_corr))

# The comparison with the reference well depth.
assert -0.29 < reference < -0.28
dz_rpa, tz_rpa = table["aug-cc-pvdz", "RPA"], table["aug-cc-pvtz", "RPA"]
dz_mp2, tz_mp2 = table["aug-cc-pvdz", "MP2"], table["aug-cc-pvtz", "MP2"]
assert tz_rpa[1] < 2 * dz_rpa[1] < 0
assert 1.3 < tz_mp2[1] / dz_mp2[1] < 1.7
assert 0.25 < tz_rpa.min() / reference < 0.42 and int(np.argmin(tz_rpa)) > 0
assert reference < tz_mp2.min() < 2 * tz_rpa.min()
# section 5 and section 7 agree where they overlap
assert abs(dz_rpa[1] - rpa_curve[2]) < 1e-5

assert np.isfinite(my_rpa.total_energy) and my_rpa.e_rpa < 0
