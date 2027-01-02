# ruff: noqa: F821
# Regression checks, run in the notebook's kernel after its last cell.

# The excitation the pulse is tuned to (PySCF 2.13 TDHF/STO-3G: 0.296393 Ha,
# 6-31G*: 0.235320 Ha; ferric fits the integrals, hence the tolerance).
assert abs(omega - 0.296393) < 1e-4, omega
assert abs(e_larger - 0.235320) < 2e-4, e_larger

# Electron number: exact in the propagation; on the 0.3 Bohr cube grid within 1.5%
# of 30 and the same in every frame.
assert np.abs(run.electrons - 30).max() < 1e-8
assert abs(count[0] - 30) < 0.45, count[0]
assert np.ptp(count) < 5e-4, np.ptp(count)

# The dipole from the cubes follows the dipole of the run.
assert len(run.density_cubes) == N_STEPS // 4 + 1
assert np.abs(mu_cube - mu_run).max() < 2e-3
assert np.abs(mu_x).max() > 0.5

# Period against the excitation energy.
assert abs(T / period - 1) < 0.01, (T, period)

# The larger time step does not change the picture.
assert difference < 0.02 * np.abs(mu_x).max(), difference

# The four frames: opposite ends, opposite half-periods.
assert right[picks[0]] * right[picks[2]] < 0
assert np.abs(right[picks[1]]) < 0.4 * np.abs(right[picks[0]])
assert 0.05 < swing < 0.5, swing

# Off resonance and across the chain leave much less motion.
resonant = after["resonant, along the chain"]
assert after["wrong colour (0.15 Ha)"] < 0.25 * resonant, after
assert after["across the chain"] < 0.05 * resonant, after

# The grade the text quotes.
assert run.certificate["grade"] == "smoke", run.certificate["grade"]
