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
