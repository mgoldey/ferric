"""`BasisSet.long_range_aux`: the shells of a fitting set a long-range
interaction needs.

Anchors:

1. DEFINITION: the residual diagonal of the one-centre block, computed here
   from the metric matrices with a linear solve, is at most the threshold for
   the kept set, and above it for the kept set less any one shell that was
   taken last.
2. The set is made of shells of the full set and does not depend on the
   geometry, the order of the atoms or the axes.
3. With the set, terf integrals fitted through erf approach the exact ones as
   the threshold falls.
"""

from __future__ import annotations

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="needs the compiled extension")

A0 = 0.529177210903
WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.47\nH 0 -0.757 -0.47\n"
MOVED = "3\n\nH 1.0 0.3 -0.2\nO 2 1 0.5\nH 3.1 0.9 0.4\n"
AUX = "aug-cc-pvdz-rifit"
OMEGA = 0.673 * A0


def _mol(xyz):
    return ferric.Molecule.from_xyz_string(xyz)


def _full():
    return ferric.BasisSet.bundled(AUX)


def _flags(full, small, z):
    """Per function of `full` on `z`: is its shell in `small`?"""
    kept = small.shells(z)
    return np.concatenate([[s in kept] * (2 * s[0] + 1) for s in full.shells(z)])


@pytest.mark.parametrize("threshold", [3e-2, 1e-2, 3e-3])
@pytest.mark.parametrize("symbol,z", [("O", 8), ("H", 1)])
def test_no_function_keeps_more_than_the_threshold(symbol, z, threshold):
    atom = ferric.Molecule.from_xyz_string(f"1\n\n@{symbol} 0 0 0\n")
    full, orbital = _full(), ferric.BasisSet.bundled("aug-cc-pvdz")
    small = ferric.BasisSet.long_range_aux(full, atom, threshold, omega=OMEGA)
    keep = _flags(full, small, z)
    v = np.asarray(ferric.compute_metric_2c(atom, orbital, full, "erf", omega=OMEGA))
    c = np.diag(np.asarray(ferric.compute_metric_2c(atom, orbital, full)))

    def largest(keep):
        inside = v[np.ix_(keep, keep)]
        cross = v[np.ix_(keep, ~keep)]
        left = np.diag(v)[~keep] - np.sum(
            cross * np.linalg.solve(inside, cross), axis=0
        )
        return np.max(left / c[~keep])

    assert 0 < keep.sum() < len(keep)
    assert largest(keep) <= threshold
    # One shell fewer and the bound fails, for at least one shell of the set.
    shells = full.shells(z)
    first = np.cumsum([0] + [2 * s[0] + 1 for s in shells])
    without = []
    for k in range(len(shells)):
        if keep[first[k]]:
            fewer = keep.copy()
            fewer[first[k] : first[k + 1]] = False
            without.append(largest(fewer))
    assert max(without) > threshold


def test_the_set_does_not_depend_on_the_geometry():
    full = _full()
    a = ferric.BasisSet.long_range_aux(full, _mol(WATER), 1e-2, omega=OMEGA)
    b = ferric.BasisSet.long_range_aux(full, _mol(MOVED), 1e-2, omega=OMEGA)
    assert a.name == b.name
    for z in (1, 8):
        assert a.shells(z) == b.shells(z)
        assert all(s in full.shells(z) for s in a.shells(z))
    assert 0 < a.n_functions(_mol(WATER)) < full.n_functions(_mol(WATER))


@pytest.mark.needs_terf
def test_terf_through_erf_approaches_that_fit_in_the_full_set():
    mol, orbital = _mol(WATER), ferric.BasisSet.bundled("aug-cc-pvdz")
    r0 = 0.73 / A0
    omega = 1 / (np.sqrt(2) * r0)
    scf = ferric.run_rhf(mol, orbital)
    c = np.asarray(scf.mo_coefficients())
    co, cv = c[:, :5], c[:, 5:]

    def fitted(aux):
        """(ia|jb) of terf from the erf fit in `aux`, and (ia|erf|ia)."""

        def three(op, **kw):
            b = ferric.compute_eri3_mo(mol, orbital, aux, co, cv, operator=op, **kw)
            return np.asarray(b).reshape(-1, co.shape[1] * cv.shape[1])

        def two(op, **kw):
            return np.asarray(ferric.compute_metric_2c(mol, orbital, aux, op, **kw))

        fit = np.linalg.lstsq(
            two("erf", omega=omega), three("erf", omega=omega), rcond=1e-12
        )[0]
        kernel = two("coulomb") - two("terfc", r0=r0)
        norm2 = np.einsum("pi,pq,qi->i", fit, two("erf", omega=omega), fit)
        return fit.T @ kernel @ fit, norm2

    full, full2 = fitted(_full())
    steps = (1e-1, 1e-2, 1e-4)
    errors = []
    for t in steps:
        aux = ferric.BasisSet.long_range_aux(_full(), mol, t, "terf", r0=r0)
        small, small2 = fitted(aux)
        error = np.abs(small - full)
        # terf is at most erf in magnitude, so with d the residual of a density
        # in the erf norm the error of (a|b) is at most |d_a||b| + |a'||d_b|,
        # a' the fit in the smaller set. That fit is a projection, so
        # |d|^2 = |a|^2 - |a'|^2.
        d = np.sqrt(np.maximum(full2 - small2, 0.0))
        bound = np.outer(d, np.sqrt(full2)) + np.outer(np.sqrt(small2), d)
        assert (error <= bound + 1e-10).all(), (error - bound).max()
        errors.append(error.max())
    # Linear in the residuals, whose norm goes as the square root of the
    # threshold.
    for k in (0, 1):
        assert errors[k] > np.sqrt(steps[k] / steps[k + 1]) * errors[k + 1], errors


def test_what_cannot_be_chosen_is_refused():
    make, mol = ferric.BasisSet.long_range_aux, _mol(WATER)
    for t in (0.0, 1.0, float("nan")):
        with pytest.raises(ValueError, match="lr_aux_threshold"):
            make(_full(), mol, t, omega=OMEGA)
    with pytest.raises(ValueError, match="erf or a terf"):
        make(_full(), mol, 1e-2, "coulomb")
    with pytest.raises(ValueError, match="keeps no function"):
        make(_full(), mol, 0.9, omega=1e-3)
