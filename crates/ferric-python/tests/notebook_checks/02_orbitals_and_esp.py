# ruff: noqa: F821
# Run in the notebook's kernel after its last cell.
# PySCF 2.13.1; see scripts/validation/gen_notebook_intro.py.

assert rhf.converged and abs(rhf.energy - (-76.0267679974)) < 1e-6
assert np.allclose(C.T @ S @ C, np.eye(len(eps)), atol=1e-8)
assert np.allclose(
    eps[: lumo + 1],
    [-20.55075789, -1.33667333, -0.69819927, -0.56725927, -0.49324284, 0.18537974],
    atol=1e-5,
)
assert np.allclose(on_atom[1], on_atom[2], atol=1e-8)
assert np.allclose(by_hand, from_ferric, atol=1e-10)

# Nodes: 1b1 (the HOMO) is odd across the molecular plane, 1b2 between the H.
_p = np.array([[0.7, 0.9, -0.4], [1.3, -0.5, 0.6]])
for _mo, _mirror in ((homo, [-1, 1, 1]), (2, [1, -1, 1])):
    _a = np.asarray(ferric.eval_mo_on_points(water, bs, rhf, [_mo], _p))
    _b = np.asarray(ferric.eval_mo_on_points(water, bs, rhf, [_mo], _p * _mirror))
    assert np.allclose(_a, -_b, atol=1e-8)
assert np.abs(from_ferric[:, homo]).max() < 1e-8

assert cation.converged and abs(cation.energy - (-75.6317743062)) < 1e-6
assert delta_scf < EXPERIMENT_IE < koopmans
assert abs(koopmans - EXPERIMENT_IE - 0.8) < 0.1
assert abs(EXPERIMENT_IE - delta_scf - 1.9) < 0.1
assert abs(np.sum(P * S) - 10) < 1e-8

assert abs(v_direct - (-0.0823285194)) < 1e-6
assert abs(v_charge - v_direct) < 1e-6
assert abs(np.linalg.norm(dipole) * AU_TO_DEBYE - 2.06294) < 1e-4
assert np.all(np.diff(errors) < 0) and errors[-1] < 0.005

assert lowest[2] > atoms[0, 2] and highest[2] < atoms[1, 2]
# the map reaches the surface minimum
assert abs(lowest[2]) < v7.max() and atoms[0, 2] - 0.8 + 7.0 > lowest[2]

assert np.allclose(mulliken_hand, ferric.mulliken_charges(water, bs, rhf), atol=1e-8)
for _name in schemes:
    assert abs(np.sum(getattr(ferric, _name)(water, bs, rhf))) < 1e-6
assert rms["chelpg_charges"] < min(rms["mulliken_charges"], rms["lowdin_charges"])
assert abs(np.linalg.norm(dipole_aug) * AU_TO_DEBYE - 2.00556) < 1e-4
assert change_lowdin > 5 * change_dipole
_q = [abs(v[0]) for v in on_oxygen.values()] + [abs(v[1]) for v in on_oxygen.values()]
assert max(_q) > 2 * min(_q)

# Carbon dioxide. PySCF RHF at the same geometry (gradient there 2e-5 Ha/Bohr).
CO2_PYSCF = -187.65289562
assert opt.converged and rhf_co2.converged
assert np.linalg.norm(dipole_co2) < 1e-4
assert abs(rhf_co2.energy - CO2_PYSCF) < 1e-5
assert q_co2[0] > 0 > q_co2[1]
assert np.all(far_water[:-1] / far_water[1:] < 5)
assert np.all(far_co2[:-1] / far_co2[1:] > 6.5)

# The exercise checks accept their solutions.
check_exercise_1(np.sum((C[:, 2] * (S @ C[:, 2]))[atom_of_ao == 0]))
_e = [
    ferric.run_rhf(water, bs, point_charges=[(s * q, 3.0, 0.0, 0.0)], **TIGHT).energy
    for s in (1, -1)
]
check_exercise_2((_e[0] - _e[1]) / (2 * q))
_nh3 = ferric.run_rhf(ammonia, bs, **TIGHT)
_x = np.asarray(ferric.AoIntegrals(ammonia, bs).dipole((0.0, 0.0, 0.0)))
_p_nh3 = np.array(ammonia.atomic_numbers()) @ np.array(ammonia.coords_bohr())
_p_nh3 = _p_nh3 - np.einsum("kij,ij->k", _x, np.asarray(_nh3.density()))
check_exercise_3(np.linalg.norm(_p_nh3) * AU_TO_DEBYE)
