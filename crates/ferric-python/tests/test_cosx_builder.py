"""AoIntegrals.cosx_builder / CosxK, and the unit-scaled (homogeneous) cosx_k."""

import gc
from pathlib import Path

import numpy as np
import pytest

import ferric

ROOT = Path(__file__).resolve().parents[3]
GRID = (10, 14)


def _core_density(n):
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{n}.xyz"))
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("def2-svp"))
    s, h = ints.overlap(), ints.hcore()
    w, v = np.linalg.eigh(s)
    x = v / np.sqrt(w)
    _, u = np.linalg.eigh(x.T @ h @ x)
    c = (x @ u)[:, : ints.nelec // 2]
    return ints, 2.0 * c @ c.T


@pytest.fixture(scope="module")
def butane():
    return _core_density(4)


@pytest.fixture(scope="module")
def octane():
    return _core_density(8)


def _perturbation(p, delta, seed=0):
    r = np.random.default_rng(seed).uniform(-1, 1, p.shape)
    q = (r + r.T) / 2 * p
    return q * (delta / np.abs(q).max())


def test_builder_equals_cosx_k(butane):
    ints, p = butane
    ck = ints.cosx_builder(grid=GRID, operator="erf", omega=0.3)
    ref = ints.cosx_k(p, grid=GRID, operator="erf", omega=0.3)
    # Bitwise on the filling call and on every later one.
    for _ in range(3):
        assert np.array_equal(ck.k(p), ref)
    q = p + _perturbation(p, 1e-3)
    assert np.array_equal(ck.k(q), ints.cosx_k(q, grid=GRID, operator="erf", omega=0.3))
    assert ck.nao == p.shape[0] and ck.npts > 0
    assert ck.cache_bytes > 0
    assert "CosxK" in repr(ck)


def test_cache_never_changes_a_result(butane):
    ints, p = butane
    off = ints.cosx_builder(grid=GRID, cache_gb=0)
    on = ints.cosx_builder(grid=GRID)
    assert np.array_equal(off.k(p), on.k(p))
    assert np.array_equal(off.k(p), on.k(p))
    assert off.cache_bytes == 0 < on.cache_bytes
    half = ints.cosx_builder(grid=GRID, cache_gb=on.cache_bytes / 2 / 1e9)
    assert np.array_equal(half.k(p), on.k(p))
    assert 0 < half.cache_bytes <= on.cache_bytes / 2


def test_stack_matches_single(butane):
    ints, p = butane
    q = p + _perturbation(p, 1e-2)
    ck = ints.cosx_builder(grid=GRID)
    ks = ck.k(np.stack([p, q, 0.5 * q]))
    assert ks.shape == (3, *p.shape)
    for i, d in enumerate([p, q, 0.5 * q]):
        assert np.array_equal(ks[i], ck.k(d))


@pytest.mark.parametrize("operator,omega", [("coulomb", None), ("erf", 0.3)])
def test_homogeneous_in_density(butane, operator, omega):
    ints, p = butane
    ck = ints.cosx_builder(grid=GRID, operator=operator, omega=omega)
    k1 = ck.k(p, unit_scale=True)
    for c in (1e-6, 1.0, 1e3):
        kc = ck.k(c * p, unit_scale=True)
        assert np.abs(kc - c * k1).max() <= 1e-12 * np.abs(c * k1).max()
        one_shot = ints.cosx_k(
            c * p, grid=GRID, operator=operator, omega=omega, unit_scale=True
        )
        assert np.array_equal(kc, one_shot)


def test_unscaled_mode_is_the_scf_screen(butane):
    ints, p = butane
    small = 1e-6 * p
    # The default screens at the absolute scale, which loses a small density:
    # not homogeneous.
    plain = ints.cosx_k(small, grid=GRID)
    assert np.array_equal(plain, ints.cosx_k(small, grid=GRID, unit_scale=False))
    scaled = ints.cosx_k(small, grid=GRID, unit_scale=True)
    assert np.abs(plain - scaled).max() > 1e-4 * np.abs(scaled).max()
    # The builder's default is cosx_k's.
    assert np.array_equal(ints.cosx_builder(grid=GRID).k(p), ints.cosx_k(p, grid=GRID))


def test_difference_correction_is_screened_on_its_own_scale(octane):
    # C8, core-guess density plus a 1e-5 perturbation: |K(P)| is 5.5e-6 and
    # screening P as given (the SCF's absolute screen) is off by 2e-7, the
    # noise that stalled a dual-level SCF; on its own scale it is not.
    ints, d0 = octane
    dp = _perturbation(d0, 1e-5)
    kw = dict(grid=GRID, operator="erf", omega=0.3)
    ck = ints.cosx_builder(**kw)
    k_dp = ck.k(dp, unit_scale=True)
    plain = ints.cosx_k(dp, **kw)
    assert np.abs(plain - k_dp).max() > 1e-8
    # K(c P) = c K(P) at every scale, so the correction does not depend on the
    # size of the step.
    for c in (1e-3, 1e3):
        kc = ck.k(c * dp, unit_scale=True)
        assert np.abs(kc - c * k_dp).max() <= 1e-12 * c * np.abs(k_dp).max()
    # K(D0 + P) - K(D0) agrees with K(P) to the screen's error on D0 + P.
    lhs = ck.k(d0 + dp, unit_scale=True) - ck.k(d0, unit_scale=True)
    assert np.abs(lhs - k_dp).max() < 1e-9


def test_builder_outlives_its_ints(butane):
    ints, p = butane
    ref = ints.cosx_k(p, grid=GRID)
    mol = ferric.Molecule.from_xyz(str(ROOT / "testdata/molecules/alkane_4.xyz"))
    own = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("def2-svp"))
    ck = own.cosx_builder(grid=GRID)
    del own
    gc.collect()
    assert np.array_equal(ck.k(p), ref)


def test_builder_refusals(butane):
    ints, p = butane
    ck = ints.cosx_builder(grid=GRID)
    with pytest.raises(ValueError, match="shape"):
        ck.k(p[:-1, :-1])
    bad = p.copy()
    bad[0, 1] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        ck.k(bad)
    bad = p.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        ck.k(bad)
    with pytest.raises(ValueError, match="cache_gb"):
        ints.cosx_builder(cache_gb=-1.0)
    with pytest.raises(ValueError, match="omega"):
        ints.cosx_builder(operator="erf")
    assert np.abs(ck.k(np.zeros_like(p))).max() == 0.0


def test_provenance_records_builder(butane):
    ints, _ = butane
    ints.cosx_builder(grid=GRID)
    assert "cosx_builder" in str(ints.provenance())


def test_last_timings_describe_the_last_call(butane):
    ints, p = butane
    ck = ints.cosx_builder(grid=GRID)
    assert all(v == 0.0 for v in ck.last_timings.values())
    ck.k(p)
    one = ck.last_timings["total"]
    assert one > 0
    ck.k(np.stack([p, p]))
    assert ck.last_timings["total"] > 1.2 * one  # two builds, summed
    # Unit scaling skips an all-zero density (s = 0) without a build.
    ck.k(np.zeros_like(p), unit_scale=True)
    assert all(v == 0.0 for v in ck.last_timings.values())
    ck.k(np.zeros((0, *p.shape)))
    assert all(v == 0.0 for v in ck.last_timings.values())


def test_symmetry_check_is_cosx_ks_for_every_member(butane):
    ints, p = butane
    ck = ints.cosx_builder(grid=GRID)
    bad = p.copy()
    bad[0, 1] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        ck.k(np.stack([p, bad]))
    # Within cosx_k's relative tolerance (1e-10 * max(1, max|D|)).
    ok = p.copy()
    ok[0, 1] += 0.5e-10 * max(1.0, np.abs(p).max())
    ck.k(ok)
    ints.cosx_k(ok, grid=GRID)


def test_provenance_separates_the_two_modes(butane):
    ints, p = butane
    ints.cosx_k(p, grid=GRID, unit_scale=True)
    ints.cosx_k(p, grid=GRID, unit_scale=False)
    text = str(ints.provenance())
    assert "unit_scale=true" in text and "unit_scale=false" in text


def test_partition_points_fills_compact_batches():
    r = np.random.default_rng(3)
    # Two interleaved clouds 40 Bohr apart.
    pts = r.uniform(-3, 3, (1000, 3))
    pts[::2, 0] += 40.0
    parts = ferric.partition_points(pts, 100)
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(1000))
    assert [len(p) for p in parts] == [100] * 10
    assert max(np.ptp(pts[p, 0]) for p in parts) < 10 < np.ptp(pts[:100, 0])
    with pytest.raises(ValueError):
        ferric.partition_points(pts[:, :2], 100)
    with pytest.raises(ValueError):
        ferric.partition_points(pts, 0)


def test_spatial_blocks_reorder_only(octane):
    ints, p = octane
    a = ints.cosx_k(p, grid=GRID)
    ck = ints.cosx_builder(grid=GRID, spatial_blocks=True)
    b = ck.k(p)
    # The same quadrature under other block screens: the bar is the screening
    # bar of tests/cosx_k_anchors.rs. Different bits show the order changed.
    assert 0 < np.abs(a - b).max() < 1e-6
    # The kept AO values follow the order too.
    assert ck.cache_bytes > 0 and np.array_equal(ck.k(p), b)
