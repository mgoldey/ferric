"""ferric.solvers: Davidson, RPA Davidson, DIIS and preconditioned CG.

Two layers. The first tests check each solver against numpy.linalg on
random operators and exercise the restart, linear-dependence, stall and
non-convergence paths. The integration tests build operators on ferric's
blocks and check the solvers reproduce ferric's own drivers:

* CIS (TDA) and full TDHF (RPA) singlet roots from a df_mo-built matvec equal
  ``run_tddft(functional=None, method="tda" / "rpa")``;
* the singlet orbital Hessian A+B applied through ``AoIntegrals.jk`` (batched
  over the trial block) gives the dense ``ao2mo`` eigenvalues (RHF stability)
  and, through ``solve_linear``, the CPHF solution of ``AoIntegrals.cphf``;
* RHF with ``Diis`` on hcore() + jk() equals ``run_rhf``.

HOW THESE FAIL IF BROKEN: a Davidson that returns unconverged Ritz values or
skips the preconditioner misses eigh by far more than 1e-8 or raises; a
collapse that loses A V consistency gives wrong roots after a restart; RPA
with the A-B and A+B roles swapped, or the square root on the wrong side,
misses run_tddft(rpa) by >1e-3; DIIS without the sum-to-one constraint
diverges on the fixed-point test; CG accepting the recursive residual alone
misses np.linalg.solve.
"""

from __future__ import annotations

from pathlib import Path

import ferric
import numpy as np
import pytest
from ferric import solvers

ROOT = Path(__file__).resolve().parents[3]
WATER = ROOT / "testdata" / "molecules" / "water.xyz"


def _sym_dd(n, seed, spread=1.0, offdiag=0.05):
    """A random symmetric, diagonally dominant matrix with a spread diagonal."""
    rng = np.random.default_rng(seed)
    a = offdiag * rng.standard_normal((n, n))
    a = 0.5 * (a + a.T)
    a[np.diag_indices(n)] += spread * np.arange(1, n + 1) + rng.random(n)
    return a


def _spd(n, seed):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (q * np.geomspace(1.0, 1e3, n)) @ q.T


# --------------------------------------------------------------------- davidson


@pytest.mark.parametrize("block", [True, False])
def test_davidson_symmetric_matches_eigh(block):
    a = _sym_dd(200, 0)
    if block:
        res = solvers.davidson(lambda v: a @ v, np.diag(a), 5, tol=1e-9)
    else:
        res = solvers.davidson(lambda v: a @ v, np.diag(a), 5, tol=1e-9, block=False)
    w, v = np.linalg.eigh(a)
    assert res.converged.all()
    np.testing.assert_allclose(res.eigenvalues, w[:5], rtol=0, atol=1e-12)
    overlap = np.abs(np.sum(res.eigenvectors * v[:, :5], axis=0))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-9)
    assert np.all(res.residual_norms < 1e-9)
    assert res.n_matvec < 200  # never built the matrix


def test_davidson_restart_path_gives_the_same_roots():
    a = _sym_dd(300, 1, spread=0.05, offdiag=0.1)  # slow: many iterations
    w = np.linalg.eigh(a)[0][:4]
    free = solvers.davidson(lambda v: a @ v, np.diag(a), 4, tol=1e-8, max_space=300)
    tight = solvers.davidson(lambda v: a @ v, np.diag(a), 4, tol=1e-8, max_space=8)
    assert free.converged.all() and tight.converged.all()
    # max_space=8 with 4 roots must have collapsed: more iterations than vectors fit.
    assert tight.n_iter > 2 and tight.n_restart > 0 and free.n_restart == 0
    np.testing.assert_allclose(tight.eigenvalues, w, rtol=0, atol=1e-10)
    np.testing.assert_allclose(free.eigenvalues, w, rtol=0, atol=1e-10)


def test_davidson_drops_linearly_dependent_guess_and_new_vectors():
    a = _sym_dd(60, 2)
    g = np.zeros((60, 4))
    g[0, 0] = g[1, 1] = g[2, 2] = 1.0
    g[:, 3] = g[:, 0] + g[:, 1]  # dependent column: dropped, three remain
    res = solvers.davidson(lambda v: a @ v, np.diag(a), 3, guess=g, tol=1e-10)
    np.testing.assert_allclose(res.eigenvalues, np.linalg.eigh(a)[0][:3], atol=1e-12)
    # A diagonal matrix: the unit guesses are exact eigenvectors, the
    # residuals vanish at once, and no new vector is ever needed.
    d = np.diag(np.arange(1.0, 21.0))
    res = solvers.davidson(lambda v: d @ v, np.diag(d), 3)
    assert res.n_iter == 1 and res.n_matvec == 3
    np.testing.assert_allclose(res.eigenvalues, [1.0, 2.0, 3.0])


def test_davidson_full_space_and_ties_in_the_diagonal():
    # A constant diagonal: every entry ties, the guess spans everything, and
    # the subspace is the whole space (exact on the first iteration).
    rng = np.random.default_rng(3)
    a = 0.1 * rng.standard_normal((12, 12))
    a = 0.5 * (a + a.T) + 2.0 * np.eye(12)
    res = solvers.davidson(lambda v: a @ v, np.full(12, 2.0), 2, tol=1e-10)
    np.testing.assert_allclose(res.eigenvalues, np.linalg.eigh(a)[0][:2], atol=1e-12)


def test_davidson_tie_expansion_never_exceeds_max_space():
    # 50,000 tied diagonal entries: the tie group does not fit in max_space=24,
    # so the guess keeps nroots columns instead of building a 50,000-column block.
    n, widths = 50_000, []

    def matvec(v):
        widths.append(v.shape[1])
        return 2.0 * v

    res = solvers.davidson(matvec, np.full(n, 2.0), 2, max_space=24)
    assert max(widths) <= 24
    np.testing.assert_allclose(res.eigenvalues, [2.0, 2.0])


def test_davidson_returns_ritz_pairs_of_the_explored_subspace():
    # The diagonal guess e1 spans an invariant subspace of A: the solver
    # converges (zero residual) on 1.0, although the lowest eigenvalue is 0.5.
    # This is the documented behaviour; a guess overlapping e2 + e3 finds 0.5.
    a = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 1.5], [0.0, 1.5, 2.0]])
    res = solvers.davidson(lambda v: a @ v, np.diag(a), 1)
    assert res.converged.all() and res.residual_norms[0] < 1e-14
    np.testing.assert_allclose(res.eigenvalues, [1.0])
    guess = np.array([0.0, 1.0, 0.0])
    res = solvers.davidson(lambda v: a @ v, np.diag(a), 1, guess=guess)
    np.testing.assert_allclose(res.eigenvalues, [0.5], atol=1e-12)
    rpa = solvers.davidson_rpa(lambda v: a @ v, lambda v: a @ v, np.diag(a), 1)
    np.testing.assert_allclose(rpa.eigenvalues, [1.0])
    rpa = solvers.davidson_rpa(
        lambda v: a @ v, lambda v: a @ v, np.diag(a), 1, guess=guess
    )
    np.testing.assert_allclose(rpa.eigenvalues, [0.5], atol=1e-12)


@pytest.mark.parametrize("rpa", [False, True])
def test_budget_error_is_raised_before_another_operator_call(rpa):
    # max_iter=2 permits the initial block plus one expansion; a third call
    # would be a product nobody uses, and its failure would hide the
    # ConvergenceError.
    a = _spd(200, 5)  # positive definite: valid for davidson_rpa with A+B = A-B
    calls = []

    def matvec(v):
        calls.append(v.shape[1])
        if len(calls) > 2 * (1 + rpa):
            raise KeyError("unused product requested")
        return a @ v

    with pytest.raises(solvers.ConvergenceError) as info:
        if rpa:
            solvers.davidson_rpa(matvec, matvec, np.diag(a), 2, tol=1e-12, max_iter=2)
        else:
            solvers.davidson(matvec, np.diag(a), 2, tol=1e-12, max_iter=2)
    assert info.value.result.n_iter == 2


def test_davidson_nonsymmetric_matches_eig():
    n, rng = 150, np.random.default_rng(4)
    p = np.eye(n) + 0.02 * rng.standard_normal((n, n))
    lam = np.arange(1, n + 1) * 0.5 + 0.1 * rng.random(n)
    a = p @ np.diag(lam) @ np.linalg.inv(p)  # real spectrum, non-normal
    assert np.abs(a - a.T).max() > 1e-2
    res = solvers.davidson(lambda v: a @ v, np.diag(a), 4, tol=1e-9, symmetric=False)
    ref = np.sort(lam)[:4]
    np.testing.assert_allclose(res.eigenvalues, ref, rtol=0, atol=1e-10)
    resid = a @ res.eigenvectors - res.eigenvectors * res.eigenvalues
    assert np.linalg.norm(resid, axis=0).max() < 1e-9


def test_davidson_raises_convergence_error_with_the_last_iterate():
    a = _sym_dd(300, 5, spread=0.01, offdiag=0.2)
    with pytest.raises(solvers.ConvergenceError) as info:
        solvers.davidson(lambda v: a @ v, np.diag(a), 3, tol=1e-12, max_iter=3)
    assert isinstance(info.value, RuntimeError)
    result = info.value.result
    assert result.n_iter == 3 and not result.converged.all()
    assert solvers.ConvergenceError is ferric.ConvergenceError


def test_davidson_rejects_bad_arguments():
    a = np.diag(np.arange(1.0, 6.0))
    with pytest.raises(ValueError):
        solvers.davidson(lambda v: a @ v, np.diag(a), 6)
    with pytest.raises(ValueError):
        solvers.davidson(lambda v: a @ v, np.diag(a), 2, max_space=3)
    with pytest.raises(ValueError, match="returned shape"):
        solvers.davidson(lambda v: v[:2], np.diag(a), 1)
    with pytest.raises(ValueError, match="guess"):
        solvers.davidson(lambda v: a @ v, np.diag(a), 1, guess=3.0)


def _rpa_pair(n, seed):
    rng = np.random.default_rng(seed)
    a = _sym_dd(n, seed, spread=0.5, offdiag=0.05) + 1.0 * np.eye(n)
    b = 0.05 * rng.standard_normal((n, n))
    return a, 0.5 * (b + b.T)


def test_davidson_rpa_matches_the_full_nonhermitian_problem():
    a, b = _rpa_pair(120, 6)
    big = np.block([[a, b], [-b, -a]])
    w = np.sort(np.linalg.eigvals(big).real)
    ref = w[w > 0][:4]
    res = solvers.davidson_rpa(
        lambda v: (a + b) @ v, lambda v: (a - b) @ v, np.diag(a), 4
    )
    assert res.converged.all()
    np.testing.assert_allclose(res.eigenvalues, ref, rtol=0, atol=1e-11)
    x, y = res.eigenvectors, res.y
    np.testing.assert_allclose(np.sum(x * x - y * y, axis=0), 1.0, atol=1e-12)
    resid = big @ np.vstack([x, y]) - np.vstack([x, y]) * res.eigenvalues
    assert np.abs(resid).max() < 1e-7
    # The same with a forced collapse.
    tight = solvers.davidson_rpa(
        lambda v: (a + b) @ v,
        lambda v: (a - b) @ v,
        np.diag(a),
        4,
        max_space=12,
        max_iter=300,
    )
    np.testing.assert_allclose(tight.eigenvalues, ref, rtol=0, atol=1e-11)
    assert tight.n_restart > 0


def test_davidson_rpa_collapse_with_a_y_zero_root_matches_dense():
    # Coordinate 0 is decoupled with B = 0: the lowest root has Y = 0, so
    # X+Y and X-Y are parallel and the collapse basis is rank deficient. A
    # truncated QR there lost the current Ritz vector and gave products
    # inconsistent with the basis: a false "A - B is not positive definite"
    # NumericalError, or a residual stuck near 1e-3 (it never converged).
    rng = np.random.default_rng(0)
    n = 60
    a = np.diag(1.0 + 0.3 * np.arange(n) + 0.1 * rng.random(n))
    off = 0.05 * rng.standard_normal((n, n))
    a += 0.5 * (off + off.T)
    b = 0.1 * rng.standard_normal((n, n))
    b = 0.5 * (b + b.T)
    a[0, :] = a[:, 0] = b[0, :] = b[:, 0] = 0.0
    a[0, 0] = 0.5
    w = np.linalg.eigvals(np.block([[a, b], [-b, -a]])).real
    ref = np.sort(w[w > 0])[:2]
    for max_space in (6, 14):
        res = solvers.davidson_rpa(
            lambda v: (a + b) @ v,
            lambda v: (a - b) @ v,
            np.diag(a),
            2,
            tol=1e-9,
            max_iter=300,
            max_space=max_space,
        )
        assert res.n_restart > 0  # it collapsed
        np.testing.assert_allclose(res.eigenvalues, ref, rtol=0, atol=1e-10)


def test_davidson_rpa_refuses_an_unstable_reference():
    a, b = _rpa_pair(30, 7)
    with pytest.raises(solvers.NumericalError):
        solvers.davidson_rpa(
            lambda v: (a + b) @ v, lambda v: -(a - b) @ v, np.diag(a), 2
        )


# ------------------------------------------------------------------------- DIIS


def test_diis_accelerates_a_linear_fixed_point():
    # x = G x + c with spectral radius 0.95: plain iteration takes 441 steps
    # to |f(x) - x| < 1e-10; DIIS(8) takes 104, DIIS(20) 58 (measured).
    n, rng = 40, np.random.default_rng(8)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    g = (q * np.linspace(-0.95, 0.95, n)) @ q.T
    c = rng.standard_normal(n)
    exact = np.linalg.solve(np.eye(n) - g, c)

    def iterate(diis):
        x = np.zeros(n)
        for it in range(1000):
            fx = g @ x + c
            if np.linalg.norm(fx - x) < 1e-10:
                return it, x
            x = fx if diis is None else diis.update(fx, fx - x)
        raise AssertionError("no convergence")

    plain, _ = iterate(None)
    diis = solvers.Diis(max_vecs=8)
    n_diis, x = iterate(diis)
    assert n_diis < plain / 3
    np.testing.assert_allclose(x, exact, atol=1e-9)
    assert len(diis) == 8


def test_diis_tuple_and_list_structure_round_trips():
    rng = np.random.default_rng(9)
    ga, gb = (0.5 * np.eye(3) + 0.1 * rng.standard_normal((3, 3)) for _ in range(2))
    ca, cb = rng.standard_normal((3, 3)), rng.standard_normal((3, 4))
    diis = solvers.Diis(max_vecs=6, start=2)
    xa, xb = np.zeros((3, 3)), np.zeros((3, 4))
    for _ in range(60):
        fa, fb = ga @ xa + ca, gb @ xb + cb
        if max(np.abs(fa - xa).max(), np.abs(fb - xb).max()) < 1e-12:
            break
        out = diis.update((fa, fb), [fa - xa, fb - xb])
        assert (
            isinstance(out, tuple) and out[0].shape == (3, 3) and out[1].shape == (3, 4)
        )
        xa, xb = out
    np.testing.assert_allclose(xa, np.linalg.solve(np.eye(3) - ga, ca), atol=1e-10)
    np.testing.assert_allclose(xb, np.linalg.solve(np.eye(3) - gb, cb), atol=1e-10)
    lst = solvers.Diis().update([np.ones(2), np.zeros(1)], [np.ones(2), np.ones(1)])
    assert isinstance(lst, list)
    with pytest.raises(ValueError):
        diis.update(
            (np.zeros((3, 3)), np.zeros((3, 5))), (np.zeros((3, 3)), np.zeros((3, 5)))
        )


def test_diis_leaves_out_dependent_errors():
    diis = solvers.Diis(max_vecs=5)
    e = np.array([1.0, 2.0, 3.0])
    assert np.array_equal(diis.update(np.array([1.0]), e), [1.0])
    # The same error twice: B is exactly singular, so the newest x comes back.
    out = diis.update(np.array([5.0]), e)
    np.testing.assert_allclose(out, [5.0])
    assert len(diis) == 2
    # start delays extrapolation; a zero error returns the newest x.
    d2 = solvers.Diis(start=3)
    assert d2.update(7.0, 1.0) == 7.0
    np.testing.assert_allclose(solvers.Diis().update(np.ones(2), np.zeros(2)), 1.0)


def test_diis_integer_errors_do_not_overflow():
    # int64 errors 2**32 and 2**33 square past 2**63 in the Gram matrix; it
    # wrapped to zero and the newest x came back. Promoted to float, the
    # extrapolation is exact: 2 * x1 - x2 = 0.
    diis = solvers.Diis()
    diis.update(np.array([1.0]), np.array([2**32]))
    out = diis.update(np.array([2.0]), np.array([2**33]))
    np.testing.assert_allclose(out, [0.0], atol=1e-9)
    # Complex errors keep the conjugate inner product.
    diis = solvers.Diis()
    diis.update(np.array([1.0]), np.array([1j]))
    out = diis.update(np.array([2.0]), np.array([2j]))
    np.testing.assert_allclose(out, [0.0], atol=1e-9)


# ------------------------------------------------------------------ solve_linear


@pytest.mark.parametrize("precond", ["none", "diag", "callable"])
def test_solve_linear_multiple_rhs_matches_numpy(precond):
    a = _spd(80, 10)
    b = np.random.default_rng(11).standard_normal((80, 3))
    b[:, 2] = 0.0  # a zero column converges at once to x = 0
    kw = {
        "none": {},
        "diag": {"precond": np.diag(a)},
        "callable": {"precond": lambda r: r / np.diag(a)[:, None]},
    }[precond]
    res = solvers.solve_linear(lambda v: a @ v, b, tol=1e-12, max_iter=500, **kw)
    assert res.converged.all()
    np.testing.assert_allclose(res.x, np.linalg.solve(a, b), rtol=0, atol=1e-9)
    assert np.array_equal(res.x[:, 2], np.zeros(80))
    true = np.linalg.norm(b - a @ res.x, axis=0)
    np.testing.assert_allclose(res.residual_norms, true, atol=1e-13)


def test_solve_linear_vector_rhs_one_d_matvec():
    a = _sym_dd(50, 12)
    b = np.arange(50.0)
    res = solvers.solve_linear(lambda v: a @ v, b, precond=np.diag(a), block=False)
    assert res.x.shape == (50,)
    np.testing.assert_allclose(res.x, np.linalg.solve(a, b), atol=1e-9)


def test_solve_linear_raises_rather_than_return_unconverged():
    a = _spd(80, 13)
    b = np.ones(80)
    with pytest.raises(solvers.ConvergenceError) as info:
        solvers.solve_linear(lambda v: a @ v, b, tol=1e-14, max_iter=3)
    assert not info.value.result.converged.all() and info.value.result.n_iter == 3
    indefinite = np.diag(np.r_[1.0, -1.0, np.ones(8)])
    with pytest.raises(solvers.NumericalError):
        solvers.solve_linear(lambda v: indefinite @ v, np.ones(10))


def test_solve_linear_curvature_is_judged_by_sign_not_angle():
    # p.Ap = 2 > 0, but |p| |Ap| ~ 1e30 made an angular threshold call it
    # non-positive curvature.
    d = np.array([1.0, 1e30])
    res = solvers.solve_linear(lambda v: d[:, None] * v, np.array([1.0, 1e-15]))
    assert res.converged.all() and res.residual_norms[0] <= 1e-10
    np.testing.assert_allclose(res.x[0], 1.0, rtol=1e-12)


def test_solve_linear_tiny_rhs_does_not_underflow_to_converged_zero():
    # ||[1e-200]||^2 underflowed to 0, so x = 0 was "converged" in 0 iterations.
    res = solvers.solve_linear(lambda v: v, np.array([1e-200, 3e-200]))
    assert res.converged.all() and res.n_iter >= 1
    np.testing.assert_allclose(res.x, [1e-200, 3e-200], rtol=1e-12)
    assert res.residual_norms[0] <= 1e-10 * np.sqrt(10) * 1e-200
    # A huge column converges too; a genuinely zero column stays at 0 iterations.
    res = solvers.solve_linear(lambda v: 2.0 * v, np.array([[1e300], [1e300]]))
    np.testing.assert_allclose(res.x, 5e299, rtol=1e-12)
    zero = solvers.solve_linear(lambda v: v, np.zeros(3))
    assert zero.converged.all() and zero.n_iter == 0 and zero.n_matvec == 0


@pytest.mark.parametrize("max_space", [6, 8])
def test_davidson_rpa_subspace_never_exceeds_max_space(max_space):
    # 60 dimensions, so the products of an orthonormal block of the subspace
    # and the room left for it are what the cap allows: two roots ask for up to
    # four corrections, and a collapse leaves up to max_space - 2 vectors.
    a, b = _rpa_pair(60, 3)
    blocks = []

    def apb(v):
        blocks.append(v.copy())
        return (a + b) @ v

    res = solvers.davidson_rpa(
        apb,
        lambda v: (a - b) @ v,
        np.diag(a),
        2,
        tol=1e-6,
        max_iter=500,
        max_space=max_space,
    )
    assert res.n_restart > 0
    # Between collapses the blocks are orthonormal to each other, so a run of
    # them is one subspace: none is wider than the cap.
    run = np.zeros((60, 0))
    for v in blocks:
        joined = np.hstack([run, v])
        orthonormal = np.abs(joined.T @ joined - np.eye(joined.shape[1])).max() < 1e-10
        run = joined if orthonormal else v
        assert run.shape[1] <= max_space
    w = np.linalg.eigvals(np.block([[a, b], [-b, -a]])).real
    np.testing.assert_allclose(res.eigenvalues, np.sort(w[w > 0])[:2], atol=1e-5)


@pytest.mark.parametrize("symmetric", [True, False])
def test_davidson_nonpositive_roots_guess_and_all_roots(symmetric):
    # The Rust drivers count roots above a floor and pick their own start; here
    # negative eigenvalues are roots and the guess is used.
    a = _sym_dd(40, 14) - 20.0 * np.eye(40)
    if not symmetric:
        t = np.eye(40) + 0.01 * np.random.default_rng(15).standard_normal((40, 40))
        a = t @ a @ np.linalg.inv(t)
    w = np.sort(np.linalg.eigvals(a).real)
    guess = np.random.default_rng(16).standard_normal((40, 5))
    res = solvers.davidson(
        lambda v: a @ v, np.diag(a), 3, guess=guess, tol=1e-9, symmetric=symmetric
    )
    assert w[0] < 0.0
    np.testing.assert_allclose(res.eigenvalues, w[:3], atol=1e-9)
    small = a[:4, :4]
    res = solvers.davidson(
        lambda v: small @ v, np.diag(small), 4, tol=1e-9, symmetric=symmetric
    )
    np.testing.assert_allclose(
        res.eigenvalues, np.sort(np.linalg.eigvals(small).real), atol=1e-9
    )


def test_solve_linear_continues_a_drifted_recurrence():
    # The product carries an error the recursive residual does not see until it
    # is formed again; the solve goes on from the true residual.
    a = _spd(30, 17)
    b = np.ones((30, 2))
    calls = []

    def matvec(v):
        calls.append(v.shape[1])
        noise = 1e-7 if len(calls) == 2 else 0.0
        return a @ v + noise * v

    res = solvers.solve_linear(matvec, b, precond=np.diag(a), tol=1e-11, max_iter=500)
    true = np.linalg.norm(b - a @ res.x, axis=0)
    assert np.all(true <= 1e-11 * np.linalg.norm(b, axis=0) * 1.01)
    assert res.n_matvec == sum(calls)


def test_solve_linear_scales_by_max_component_not_overflowing_norm():
    # The 2-norm of this column is inf; the max component is finite.
    b = np.full(3, 1.7e308)
    res = solvers.solve_linear(lambda v: v, b)
    assert res.converged.all()
    np.testing.assert_allclose(res.x, b, rtol=1e-12)


def test_solve_linear_warm_start_that_overflows_restarts_from_zero():
    # x0 / colscale is finite per entry but overflows the first products.
    b = np.array([1e-200, 2e-200])
    x0 = np.array([1e150, -1e150])
    res = solvers.solve_linear(lambda v: v, b, x0=x0)
    assert res.converged.all() and np.isfinite(res.x).all()
    np.testing.assert_allclose(res.x, b, rtol=1e-8)
    # An ordinary warm start is still used (solution as x0: no iterations).
    warm = solvers.solve_linear(lambda v: v, b, x0=b)
    assert warm.n_iter == 0


# ------------------------------------------------------------ ferric integration


@pytest.fixture(scope="module")
def water_dz():
    mol = ferric.Molecule.from_xyz(str(WATER))
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ints = ferric.AoIntegrals(mol, bs)
    # The SCF run_tddft runs internally.
    scf = ferric.run_rhf(mol, bs, density_conv=1e-8)
    return mol, bs, aux, ints, scf


def _df_response_ops(ints, aux, scf):
    """Singlet A and B applied to (nocc*nvir, k) blocks from df_mo B^P_pq."""
    c, e = np.asarray(scf.mo_coefficients()), np.asarray(scf.orbital_energies())
    no = ints.nelec // 2
    co, cv = c[:, :no], c[:, no:]
    nv = cv.shape[1]
    b_ov, b_oo, b_vv = (
        ints.df_mo(aux, x, y) for x, y in ((co, cv), (co, co), (cv, cv))
    )
    delta = (e[no:][None, :] - e[:no, None]).ravel()

    def a_op(v):
        u = v.T.reshape(-1, no, nv)
        coul = 2.0 * np.einsum("pia,kp->kia", b_ov, np.einsum("pjb,kjb->kp", b_ov, u))
        exch = np.einsum("pij,kpja->kia", b_oo, np.einsum("pab,kjb->kpja", b_vv, u))
        return delta[:, None] * v + (coul - exch).reshape(len(u), -1).T

    def b_op(v):
        u = v.T.reshape(-1, no, nv)
        coul = 2.0 * np.einsum("pia,kp->kia", b_ov, np.einsum("pjb,kjb->kp", b_ov, u))
        # (ib|ja) U_jb = sum_P B^P_ib (sum_j B^P_ja U_jb)
        exch = np.einsum("pib,kpab->kia", b_ov, np.einsum("pja,kjb->kpab", b_ov, u))
        return (coul - exch).reshape(len(u), -1).T

    return a_op, b_op, delta


def test_davidson_cis_matches_run_tddft_tda(water_dz):
    mol, bs, aux, ints, scf = water_dz
    a_op, _, delta = _df_response_ops(ints, aux, scf)
    res = solvers.davidson(a_op, delta, 4, tol=1e-7)
    ref = ferric.run_tddft(mol, bs, aux, functional=None, n_roots=4, method="tda")
    np.testing.assert_allclose(
        res.eigenvalues, np.asarray(ref.excitation_energies), rtol=0, atol=1e-8
    )


def test_davidson_rpa_matches_run_tddft_rpa(water_dz):
    mol, bs, aux, ints, scf = water_dz
    a_op, b_op, delta = _df_response_ops(ints, aux, scf)
    res = solvers.davidson_rpa(
        lambda v: a_op(v) + b_op(v), lambda v: a_op(v) - b_op(v), delta, 4, tol=1e-7
    )
    ref = ferric.run_tddft(mol, bs, aux, functional=None, n_roots=4, method="rpa")
    np.testing.assert_allclose(
        res.eigenvalues, np.asarray(ref.excitation_energies), rtol=0, atol=1e-8
    )
    tda = ferric.run_tddft(mol, bs, aux, functional=None, n_roots=4, method="tda")
    assert np.all(
        res.eigenvalues < np.asarray(tda.excitation_energies)
    )  # RPA below CIS


EXACT_TIGHT = {
    "df_j_aux": "exact",
    "df_k_aux": "exact",
    "energy_conv": 1e-11,
    "density_conv": 1e-9,
}


@pytest.fixture(scope="module")
def water_631g_exact():
    mol = ferric.Molecule.from_xyz(str(WATER))
    bs = ferric.BasisSet.bundled("6-31g")
    ints = ferric.AoIntegrals(mol, bs)
    scf = ferric.run_rhf(mol, bs, **EXACT_TIGHT)
    c, e = np.asarray(scf.mo_coefficients()), np.asarray(scf.orbital_energies())
    return mol, bs, ints, scf, c, e, ints.nelec // 2


def _apb_jk(ints, c, e, no):
    """Singlet A+B on (nvir*nocc, k) blocks, U (nvir, nocc), through jk()."""
    co, cv = c[:, :no], c[:, no:]
    nv = cv.shape[1]
    delta = (e[no:][:, None] - e[:no][None, :]).ravel()

    def apply(v):
        out = np.empty_like(v)
        for k in range(v.shape[1]):
            u = v[:, k].reshape(nv, no)
            d1 = cv @ u @ co.T
            d1 = 2.0 * (d1 + d1.T)
            j, kk = ints.jk(d1)
            out[:, k] = delta * v[:, k] + (cv.T @ (j - 0.5 * kk) @ co).ravel()
        return out

    return apply, delta


def test_davidson_on_jk_gives_dense_rhf_stability_eigenvalues(water_631g_exact):
    _, _, ints, _, c, e, no = water_631g_exact
    apply, delta = _apb_jk(ints, c, e, no)
    res = solvers.davidson(apply, delta, 3, tol=1e-8)
    co, cv = c[:, :no], c[:, no:]
    iajb = ints.ao2mo(co, cv, co, cv)
    ijab = ints.ao2mo(co, co, cv, cv)
    # (A+B)_{ai,bj} for the (nvir, nocc) ordering of U.
    apb = 4.0 * iajb - ijab.transpose(0, 2, 1, 3) - iajb.transpose(0, 3, 2, 1)
    apb = apb.transpose(1, 0, 3, 2).reshape(delta.size, delta.size)
    apb[np.diag_indices_from(apb)] += delta
    np.testing.assert_allclose(apply(np.eye(delta.size)), apb, atol=1e-10)
    np.testing.assert_allclose(
        res.eigenvalues, np.linalg.eigvalsh(apb)[:3], rtol=0, atol=1e-12
    )
    assert res.eigenvalues[0] > 0  # the RHF solution is a minimum


def test_solve_linear_cphf_matches_ferric_cphf(water_631g_exact):
    _, _, ints, _, c, e, no = water_631g_exact
    apply, delta = _apb_jk(ints, c, e, no)
    co, cv = c[:, :no], c[:, no:]
    r = ints.dipole()
    rhs = np.column_stack([(-cv.T @ r[j] @ co).ravel() for j in range(3)])
    res = solvers.solve_linear(apply, rhs, precond=delta, tol=1e-10)
    # Cphf.matvec is this same operator, so the solutions agree directly.
    cphf = ints.cphf(c, list(e), no)
    nv = cv.shape[1]
    u_ref = np.column_stack(
        [cphf.solve(rhs[:, j].reshape(nv, no), tol=1e-12).ravel() for j in range(3)]
    )
    np.testing.assert_allclose(res.x, u_ref, rtol=0, atol=1e-9)
    alpha = np.array(
        [
            [
                -np.sum(cphf.density(res.x[:, j].reshape(nv, no)) * r[i])
                for j in range(3)
            ]
            for i in range(3)
        ]
    )
    np.testing.assert_allclose(alpha, alpha.T, atol=1e-9)
    assert np.all(np.diag(alpha) > 1.0)  # a.u., water 6-31G is ~ 3-8


def test_diis_rhf_from_blocks_matches_run_rhf(water_631g_exact):
    _, _, ints, scf, *_ = water_631g_exact
    s, h = ints.overlap(), ints.hcore()
    w, v = np.linalg.eigh(s)
    x = v / np.sqrt(w)
    no = ints.nelec // 2

    def density(f):
        _, cc = np.linalg.eigh(x.T @ f @ x)
        cc = x @ cc[:, :no]
        return 2.0 * cc @ cc.T

    diis, dm, e_old = solvers.Diis(max_vecs=8), density(h), 0.0
    for it in range(1, 60):
        j, k = ints.jk(dm)
        f = h + j - 0.5 * k
        e_tot = 0.5 * np.sum(dm * (h + f)) + ints.nuclear_repulsion()
        err = x.T @ (f @ dm @ s - s @ dm @ f) @ x
        if abs(e_tot - e_old) < 1e-11 and np.abs(err).max() < 1e-8:
            break
        e_old = e_tot
        dm = density(diis.update(f, err))
    assert it < 30
    assert abs(e_tot - scf.energy) < 1e-8
