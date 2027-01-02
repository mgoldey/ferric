# ruff: noqa: F821
# Run in the notebook's kernel after its last cell.

# The ingredients and the ferric comparison of sections 1 to 5.
assert (n_ao, n_occ) == (7, 5)
assert np.allclose(w.h, w.ints.hcore())
assert np.allclose(np.diag(w.S), 1)
assert np.allclose(w.eri, w.eri.transpose(2, 3, 0, 1))
X = orthogonalizer(w.S)
assert np.allclose(X.T @ w.S @ X, np.eye(7))
J0, K0 = coulomb_exchange(w, P_core)
assert np.allclose(J0, J_ferric, atol=1e-9) and np.allclose(K0, K_ferric, atol=1e-9)
assert abs(np.sum(P_core * w.S) - 10) < 1e-10
assert rhf.converged and d_energy < 1e-8 and d_eps < 1e-6 and d_dens < 1e-6
assert abs(sum(parts.values()) - rhf.energy) < 1e-7
assert parts["Coulomb (J)"] > 0 > parts["exchange (K)"]
assert np.abs(F_mo[w.n_occ :, : w.n_occ]).max() < 1e-6

# Stretched water: plain iteration oscillates, DIIS reaches ferric's energy.
assert abs(plain[-1][0] - plain[-2][0]) > 1e-3
assert reference.converged and abs(diis[-1][0] - reference.energy) < 1e-8

# H2: UHF is never above RHF, and both long-range limits hold.
assert all(e_u < e_r + 1e-8 for e_r, e_u in curve.values())
assert abs(plain_uhf - curve[2.0][0]) < 1e-8
assert abs(curve[8.0][0] - limit) < 1e-7
assert abs(curve[8.0][1] - 2 * e_H) < 1e-6


# The exercise checks accept their solutions.
def _energy(e, P_):
    return e[: w.n_occ].sum() + 0.5 * np.sum(P_ * w.h) + w.e_nuc


def _uhf(m_, Pa, Pb):
    J_, _ = coulomb_exchange(m_, Pa + Pb)
    Fa = m_.h + J_ - coulomb_exchange(m_, Pa)[1]
    Fb = m_.h + J_ - coulomb_exchange(m_, Pb)[1]
    return 0.5 * np.sum((Pa + Pb) * m_.h + Pa * Fa + Pb * Fb) + m_.e_nuc


check_exercise_1(_energy)
check_exercise_2(0.3)
check_exercise_3(_uhf)
