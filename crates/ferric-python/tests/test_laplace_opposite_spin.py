"""Laplace opposite-spin MP2 for open shells: `run_laplace_sos_mp2` on a UHF
reference and the numpy building blocks `laplace_opposite_spin_range`,
`laplace_quadrature` and `laplace_opposite_spin_energy`.

Anchors: the explicit four-index numpy sum for the blocks, and `run_scs_mp2`'s
`e_os` (canonical denominators, no Laplace transform) for the driver.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

NAUX = 17


def _spin(seed, eps_occ, eps_vir):
    n = len(eps_occ) * len(eps_vir)
    b = np.random.default_rng(seed).standard_normal((NAUX, n))
    return b, list(eps_occ), list(eps_vir)


ALPHA = _spin(1, [-2.0, -0.8, -0.6], [0.3, 0.9, 1.4, 2.0])
BETA = _spin(2, [-0.4, -2.2], [3.0, -0.1, 0.5, 1.1, 2.4])


def _terms(s, q):
    """(ia|jb)^2 and its denominator for every pair of the two spins."""

    def gaps(t):
        return (np.array(t[2])[None, :] - np.array(t[1])[:, None]).ravel()

    return (s[0].T @ q[0]) ** 2, gaps(s)[:, None] + gaps(q)[None, :]


def _eps(*spins):
    return [(s[1], s[2]) for s in spins]


@pytest.mark.parametrize("spins", [(ALPHA, BETA), (ALPHA,)])
def test_range_is_the_extreme_denominators(spins):
    _, x = _terms(spins[0], spins[-1])
    lo, hi = ferric.laplace_opposite_spin_range(_eps(*spins))
    assert lo == pytest.approx(x.min(), abs=1e-13)
    assert hi == pytest.approx(x.max(), abs=1e-13)


def test_energy_is_the_four_index_sum_at_every_tier():
    pts, wts = ferric.laplace_quadrature(
        5, *ferric.laplace_opposite_spin_range(_eps(ALPHA, BETA))
    )
    for spins in ((ALPHA, BETA), (ALPHA,)):
        g2, x = _terms(spins[0], spins[-1])
        want = -sum(w * (g2 * np.exp(-t * x)).sum() for t, w in zip(pts, wts))
        assert abs(want) > 1.0
        for panel in (None, 1, 2):
            runs = [
                ferric.laplace_opposite_spin_energy(
                    list(spins), pts, wts, panel_rows=panel, storage=s, wave=w
                )
                for s in ("memory", "disk", "recompute")
                for w in (1, 5)
            ]
            assert runs[0] == pytest.approx(want, rel=1e-12)
            assert len(set(runs)) == 1, (panel, runs)


def test_the_mixed_spin_range_is_the_one_that_converges():
    g2, x = _terms(ALPHA, BETA)
    exact = -(g2 / x).sum()

    def error(n_quad, eps):
        grid = ferric.laplace_quadrature(
            n_quad, *ferric.laplace_opposite_spin_range(eps)
        )
        return abs(ferric.laplace_opposite_spin_energy([ALPHA, BETA], *grid) - exact)

    right = [error(n, _eps(ALPHA, BETA)) for n in (3, 5, 7)]
    assert right[2] < right[1] < right[0]
    assert error(7, _eps(ALPHA)) > 10 * right[2]


def test_bad_block_inputs_are_refused():
    with pytest.raises(ValueError):
        ferric.laplace_opposite_spin_range([])
    with pytest.raises(ValueError):
        ferric.laplace_opposite_spin_range([([0.5], [0.1])])
    with pytest.raises(ValueError):
        ferric.laplace_quadrature(4, 1.0, 10.0)
    with pytest.raises(ValueError):
        ferric.laplace_quadrature(5, -1.0, 10.0)
    b, occ, vir = ALPHA
    with pytest.raises(ValueError):
        ferric.laplace_opposite_spin_energy([(b, occ[:-1], vir)], [1.0], [1.0])
    with pytest.raises(ValueError):
        ferric.laplace_opposite_spin_energy([ALPHA], [1.0], [1.0], storage="tape")


@pytest.fixture(scope="module")
def oh():
    mol = ferric.Molecule.from_xyz_string(
        "2\nOH\nO 0 0 0\nH 0 0 0.97\n", charge=0, multiplicity=2
    )
    names = ("6-31g", "cc-pvdz-ri")
    return (mol, *(ferric.BasisSet.bundled(n) for n in names))


def test_uhf_driver_converges_to_the_canonical_opposite_spin_energy(oh):
    ref = ferric.run_scs_mp2(*oh, c_os=1.0, c_ss=0.0)
    assert ref.reference == "UHF" and ref.e_os < -1e-2
    errors = []
    for n in (3, 5, 7):
        r = ferric.run_laplace_sos_mp2(*oh, c_os=1.0, n_quad=n)
        assert r.reference == "UHF"
        assert r.total_energy == pytest.approx(r.rhf_energy + r.sos_corr, abs=1e-12)
        errors.append(abs(r.e_os - ref.e_os))
    assert errors[2] < errors[0] and errors[2] < 1e-5, errors


def test_open_shell_needs_the_mo_formulation(oh):
    for form, cut in (("ao", None), ("ao-sparse", 8.0), ("local", 8.0)):
        with pytest.raises(RuntimeError, match="closed-shell"):
            ferric.run_laplace_sos_mp2(*oh, formulation=form, domain_cutoff_bohr=cut)
