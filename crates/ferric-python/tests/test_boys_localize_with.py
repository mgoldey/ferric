"""`boys_localize_with`: the Newton stage finishes Jacobi sweeps that stopped short.

Reference: the plain sweeps of `boys_localize` run to convergence. Checked on
the active occupied orbitals of pyrazine (three pi orbitals), with the sweeps
of the function under test cut short so that the Newton stage has to run.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")

# second monomer of the S22x5 pyrazine dimer at 1.2 r_eq (Angstrom)
PYRAZINE = """10
pyrazine
C 4.44236747 0.64313200 1.13004500
C 3.90662250 -0.64268943 1.13063100
N 3.63360143 -1.30673885 0.00000000
C 3.90662250 -0.64268943 -1.13063100
C 4.44236747 0.64313200 -1.13004500
N 4.71985240 1.30597985 0.00000000
H 4.65332561 1.15247121 2.06186400
H 3.68688698 -1.14774434 2.06239900
H 3.68688698 -1.14774434 -2.06239900
H 4.65332561 1.15247121 -2.06186400
"""
N_CORE, N_OCC = 6, 21


@functools.cache
def system():
    mol = ferric.Molecule.from_xyz_string(PYRAZINE)
    bs = ferric.BasisSet.bundled("sto-3g")
    c = np.asarray(ferric.run_rhf(mol, bs).mo_coefficients())
    return mol, bs, c[:, N_CORE:N_OCC].copy()


@functools.cache
def full():
    r = ferric.boys_localize(*system(), 20_000)
    assert r.converged and r.iterations >= 8
    assert r.newton_iters == 0
    return r


def functional(r) -> float:
    return float((r.centers() ** 2).sum())


def test_newton_stage_reaches_the_maximum_of_the_sweeps():
    mol, bs, c = system()
    ref = full()
    cut = ref.iterations - ref.iterations // 4
    assert not ferric.boys_localize(mol, bs, c, cut).converged
    r = ferric.boys_localize_with(mol, bs, c, cut)
    assert r.converged and r.iterations == cut and r.newton_iters > 0
    assert abs(functional(r) / functional(ref) - 1.0) < 1e-12
    # Same orbitals up to order and sign. The sweeps stop at 1e-8 rad per
    # sweep; with N sweeps from order 1 to 1e-8 they are within about
    # 1e-8 N/18 of the maximum.
    s = ferric.AoIntegrals(mol, bs).overlap()
    a, b = r.c_loc(), ref.c_loc()
    o = a.T @ s @ b
    match = np.abs(o).argmax(axis=1)
    assert sorted(match) == list(range(a.shape[1]))
    sign = np.sign(o[np.arange(len(match)), match])
    assert np.abs(a - b[:, match] * sign).max() < 1e-8 * max(ref.iterations, 100)


def test_converged_sweeps_are_returned_unchanged():
    mol, bs, c = system()
    r = ferric.boys_localize_with(mol, bs, c, 20_000)
    assert r.newton_iters == 0 and r.iterations == full().iterations
    assert np.array_equal(r.c_loc(), full().c_loc())
    assert np.array_equal(r.centers(), full().centers())


def test_nonconvergence_and_bad_input_raise():
    mol, bs, c = system()
    with pytest.raises(RuntimeError, match="did not converge"):
        ferric.boys_localize_with(mol, bs, c, 1, newton_iters=0)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="grad_tol"):
            ferric.boys_localize_with(mol, bs, c, grad_tol=bad)
        with pytest.raises(ValueError, match="step_tol"):
            ferric.boys_localize_with(mol, bs, c, step_tol=bad)
    with pytest.raises(ValueError, match="n_bf"):
        ferric.boys_localize_with(mol, bs, c[:-1])
