"""AoIntegrals.cosx_k: seminumerical exchange of an AO density."""

import numpy as np
import pytest

import ferric

WATER = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz_string(f"3\n\n{WATER}\n")
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("def2-svp"))
    s, h = ints.overlap(), ints.hcore()
    w, v = np.linalg.eigh(s)
    x = v / np.sqrt(w)
    _, u = np.linalg.eigh(x.T @ h @ x)
    c = (x @ u)[:, : ints.nelec // 2]
    return ints, 2.0 * c @ c.T


def test_matches_exact_exchange(water):
    ints, p = water
    _, k_exact = ints.jk(p)
    k = ints.cosx_k(p)
    assert k.shape == p.shape
    assert np.allclose(k, k.T)
    e = lambda kk: -0.25 * float(np.sum(p * kk))  # noqa: E731
    assert abs(e(k) - e(k_exact)) < 1e-4
    assert np.abs(k - k_exact).max() < 5e-3


def test_finer_grid_is_closer(water):
    ints, p = water
    _, k_exact = ints.jk(p)
    coarse = np.abs(ints.cosx_k(p, grid=(20, 50)) - k_exact).max()
    fine = np.abs(ints.cosx_k(p, grid=(75, 302, "none")) - k_exact).max()
    assert fine < coarse


def test_linear_in_density(water):
    ints, p = water
    assert np.allclose(ints.cosx_k(2.0 * p), 2.0 * ints.cosx_k(p), atol=1e-10)


def test_refusals(water):
    ints, p = water
    with pytest.raises(ValueError, match="nao"):
        ints.cosx_k(p[:-1, :-1])
    bad = p.copy()
    bad[0, 1] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        ints.cosx_k(bad)
    bad = p.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ints.cosx_k(bad)
    with pytest.raises(ValueError, match="grid"):
        ints.cosx_k(p, grid=(10,))


def test_provenance_records_grid(water):
    ints, p = water
    ints.cosx_k(p, grid=(20, 110))
    assert "cosx_k" in str(ints.provenance())


OMEGA = 0.3


@pytest.mark.parametrize("operator", ["erfc", "erf"])
def test_range_separated_converges_to_link_k(water, operator):
    ints, p = water
    k_exact, _ = ints.link_k(p, operator=operator, omega=OMEGA)
    errs = [
        np.abs(ints.cosx_k(p, grid=g, operator=operator, omega=OMEGA) - k_exact).max()
        for g in [(35, 110, "none"), (50, 194, "none"), (75, 302, "none")]
    ]
    assert errs[0] > errs[1] > errs[2], errs
    assert errs[2] < 2e-6, errs


def test_erf_plus_erfc_is_coulomb(water):
    ints, p = water
    g = (50, 194, "none")
    kc = ints.cosx_k(p, grid=g, unit_scale=False)
    ks = ints.cosx_k(p, grid=g, operator="erfc", omega=OMEGA, unit_scale=False)
    kl = ints.cosx_k(p, grid=g, operator="erf", omega=OMEGA, unit_scale=False)
    # erfc screens with its own (attenuated) pair bound, so the identity holds
    # to the screen's precision (1.8e-9 measured here), not to round-off.
    # unit_scale=False is the SCF's absolute screen, at which that was measured.
    assert np.abs(ks + kl - kc).max() < 1e-8
    # The unit-scaled default divides this density (max|D| > 1) down before
    # screening, so the same identity holds to a few times that (1.3e-8).
    kc = ints.cosx_k(p, grid=g)
    ks = ints.cosx_k(p, grid=g, operator="erfc", omega=OMEGA)
    kl = ints.cosx_k(p, grid=g, operator="erf", omega=OMEGA)
    assert np.abs(ks + kl - kc).max() < 3e-8
    # the short-range part is the smaller one at omega = 0.3
    assert np.abs(ks).max() < np.abs(kc).max()


def test_default_operator_is_coulomb(water):
    ints, p = water
    assert np.array_equal(ints.cosx_k(p), ints.cosx_k(p, operator="coulomb"))


def test_range_separated_linear_in_density_unfitted_and_fitted(water):
    ints, p = water
    for fit in (False, True):
        k1 = ints.cosx_k(p, operator="erfc", omega=OMEGA, overlap_fit=fit)
        k2 = ints.cosx_k(3.0 * p, operator="erfc", omega=OMEGA, overlap_fit=fit)
        assert np.allclose(k2, 3.0 * k1, atol=1e-10)


def test_operator_refusals(water):
    ints, p = water
    with pytest.raises(ValueError, match="omega"):
        ints.cosx_k(p, operator="coulomb", omega=OMEGA)
    with pytest.raises(ValueError, match="omega"):
        ints.cosx_k(p, operator="erfc")
    with pytest.raises(ValueError, match="unknown operator"):
        ints.cosx_k(p, operator="yukawa", omega=1.0)
