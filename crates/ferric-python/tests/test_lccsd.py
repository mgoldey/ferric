"""``run_lccsd``: linearized CCSD, full and on an amplitude threshold. The numerical anchors
are crates/ferric-cc/tests/lccsd_amplitude.rs."""

from pathlib import Path

import ferric
import numpy as np
import pytest

WATER = Path(__file__).resolve().parents[3] / "testdata" / "molecules" / "water.xyz"
# PySCF 2.13.1, scripts/validation/gen_local_ccsd_refs.py (RI, all electrons)
E_WATER = -0.21679567659185456


def _system(basis):
    mol = ferric.Molecule.from_xyz(str(WATER))
    return mol, ferric.BasisSet.bundled(basis), ferric.BasisSet.bundled("cc-pvdz-ri")


@pytest.fixture(scope="module")
def water():
    return _system("6-31g")


LOCAL = {"local": "amplitude-threshold"}


def test_canonical_and_local_are_pyscf_s_energy():
    system = _system("cc-pvdz")
    full = ferric.run_lccsd(*system)
    assert full.correlation_energy == pytest.approx(E_WATER, abs=1e-8)
    assert full.local is None and full.ladder_route == "dense"
    assert full.certificate["capability"] == "lccsd"
    r = ferric.run_lccsd(*system, eps=0.0, **LOCAL)
    assert r.correlation_energy == pytest.approx(E_WATER, abs=1e-8)
    assert r.local["keep_fraction"] == 1.0
    assert r.local["kept_singles"] == 5 * 19
    assert 1e-3 < r.local["t1_norm"] < 0.1


def test_the_threshold_is_recorded(water):
    r = ferric.run_lccsd(*water, eps=1e-4, compute_reference=True, **LOCAL)
    assert r.local["eps"] == 1e-4 and r.local["pp_factors"] is None
    assert r.certificate["capability"] == "lccsd"
    assert r.certificate["grade"] == "ungraded"
    exact = ferric.run_lccsd(*water).correlation_energy
    assert r.local["e_corr_exact"] == exact
    assert 0 < r.correlation_energy - exact < 1e-3


def test_the_direct_route_agrees_on_a_small_molecule(water):
    direct = ferric.run_lccsd(*water, eps=1e-3, integral_direct=True, **LOCAL)
    in_core = ferric.run_lccsd(*water, eps=1e-3, **LOCAL)
    assert direct.local["pp_factors"] == "memory"
    assert direct.local["kept_singles"] == in_core.local["kept_singles"]
    assert direct.correlation_energy == pytest.approx(
        in_core.correlation_energy, abs=1e-6
    )
    names = [a["name"] for a in direct.certificate["approximations"]]
    assert "integral-direct" in names


def test_an_open_shell_is_refused():
    mol = ferric.Molecule.from_xyz_string("1\n\nLi 0 0 0\n", multiplicity=2)
    sets = ferric.BasisSet.bundled("6-31g"), ferric.BasisSet.bundled("cc-pvdz-ri")
    with pytest.raises(ferric.ComputationError, match="closed-shell"):
        ferric.run_lccsd(mol, *sets)


def test_keywords_are_checked(water):
    with pytest.raises(TypeError, match="unexpected keyword argument 'ladder'"):
        ferric.run_lccsd(*water, ladder="ri")
    with pytest.raises(ValueError, match="local"):
        ferric.run_lccsd(*water, eps=1e-3)
    with pytest.raises(TypeError):
        ferric.run_lccsd(*water, eps="small")


def test_singles_coupling_is_the_dense_sum(water):
    """`LocalPairs.singles_coupling` on a complete and on a truncated pattern
    against numpy, where a virtual counts in a pair when the pair keeps it."""
    no, nv, naux = 3, 5, 7
    rng = np.random.default_rng(3)
    f_oo, f_vv = np.diag(-1.0 - np.arange(no)), np.diag(1.0 + np.arange(nv))

    def symmetric(n):
        x = rng.standard_normal((naux, n, n))
        return x + x.transpose(0, 2, 1)

    b_oo, b_vv = symmetric(no), symmetric(nv)
    b_ov = rng.standard_normal((naux, no, nv))
    t1 = rng.standard_normal((no, nv))
    t2 = rng.standard_normal((no, no, nv, nv))
    t2 = t2 + t2.transpose(1, 0, 3, 2)
    lists = [(i, j) for i in range(no) for j in range(no)]
    short = [[0, 2, 3] if i != j else list(range(nv)) for i, j in lists]
    for virtuals in (None, short):
        pairs = ferric.LocalPairs(f_oo, f_vv, pairs=lists, virtuals=virtuals)
        on = np.zeros((no, no, nv))
        for p, (i, j) in enumerate(pairs.pairs):
            on[i, j, pairs.virtuals(p)] = 1.0
        kept = pairs.blocks_from_dense(t2)
        flat = (x.reshape(naux, -1) for x in (b_oo, b_ov, b_vv))
        r1, r2 = pairs.singles_coupling(t1, kept, *flat)
        t = kept.to_dense()
        u = 2 * t - t.transpose(0, 1, 3, 2)
        x = np.einsum("Pac,Pjb,ijc,ic->ijab", b_vv, b_ov, on, t1)
        x -= np.einsum("Pki,Pjb,ka->ijab", b_oo, b_ov, t1)
        want = pairs.blocks_from_dense(x + x.transpose(1, 0, 3, 2)).to_dense()
        np.testing.assert_allclose(r2.to_dense(), want, atol=1e-11)
        back = np.einsum("Pac,Pjb,ijc,ijab->ic", b_vv, b_ov, on, u)
        back -= np.einsum("Pki,Pjb,ijab->ka", b_oo, b_ov, u)
        np.testing.assert_allclose(r1, back, atol=1e-11)
    with pytest.raises(ValueError):
        pairs.singles_coupling(t1.T, kept, *(x.reshape(naux, -1) for x in (b_oo,) * 3))
