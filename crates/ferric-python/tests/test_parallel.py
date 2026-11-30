"""``ferric.parallel`` and the banded blocks, in one process (no MPI launcher).

At size 1 the world is rank 0 and every collective is a no-op; a band is a
slice of the full ``df_mo``. The cross-rank behaviour (np = 2 and 3) is in
``test_mpi_world.py``.
"""

from __future__ import annotations

from pathlib import Path

import subprocess
import sys

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")
from ferric import parallel as fparallel  # noqa: E402
from ferric.mo import Reference, ThreeIndex, reduce, replicate, stream_ov  # noqa: E402

MOLECULES = Path(__file__).resolve().parents[3] / "testdata" / "molecules"


def band(n: int, rank: int, size: int) -> tuple[int, int]:
    """The documented split: the first ``n % size`` ranks take one extra."""
    base, extra = divmod(n, size)
    p0 = rank * base + min(rank, extra)
    return p0, p0 + base + (1 if rank < extra else 0)


class FakeWorld:
    """A rank of a multi-rank world whose collectives do nothing: enough to
    build one rank's band without a launcher."""

    def __init__(self, rank: int, size: int):
        self.rank, self.size = rank, size

    def aux_band(self, n):
        return band(n, self.rank, self.size)


def test_serial_world_is_a_no_op():
    w = fparallel.world()
    assert w is fparallel.world()
    assert (w.rank, w.size, w.is_root) == (0, 1, True)
    if w.size == 1:
        a = np.arange(6.0).reshape(2, 3)
        before = a.copy()
        assert w.allreduce_sum(a) is None
        assert w.allreduce_sum(a, identical=True) is None
        w.bcast(a)
        w.barrier()
        assert w.all_true(True) and not w.all_true(False)
        np.testing.assert_array_equal(a, before)
        assert w.aux_band(17) == (0, 17)
        assert reduce(w, a) is a and replicate(w, a) is a


def test_collectives_refuse_a_non_contiguous_array():
    w = fparallel.world()
    a = np.zeros((4, 4))[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        w.allreduce_sum(a)
    with pytest.raises(ValueError, match="contiguous"):
        w.bcast(a)


@pytest.mark.parametrize("n,size", [(10, 3), (7, 7), (3, 5), (100, 1), (0, 2)])
def test_bands_are_disjoint_balanced_and_cover(n, size):
    bands = [band(n, r, size) for r in range(size)]
    assert bands[0][0] == 0 and bands[-1][1] == n
    assert all(a[1] == b[0] for a, b in zip(bands, bands[1:]))
    widths = [b - a for a, b in bands]
    assert max(widths) - min(widths) <= 1 and widths == sorted(widths, reverse=True)


@pytest.fixture(scope="module")
def system():
    mol = ferric.Molecule.from_xyz(str(MOLECULES / "water.xyz"))
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ints = ferric.AoIntegrals(mol, bs)
    scf = ferric.run_rhf(mol, bs)
    return ints, aux, Reference.from_result(scf, ints)


def test_n_aux_is_the_first_axis_of_df_mo(system):
    ints, aux, ref = system
    full = ints.df_mo(aux, ref.c_occ, ref.c_vir)
    assert ints.n_aux(aux) == full.shape[0]


def test_banded_df_mo_rows_equal_rows_of_the_full_tensor(system):
    ints, aux, ref = system
    full = ints.df_mo(aux, ref.c_occ, ref.c_vir)
    naux = full.shape[0]
    for p0, p1 in [(0, naux), (0, 1), (5, 17), (naux - 1, naux), (3, 3)]:
        got = ints.df_mo(aux, ref.c_occ, ref.c_vir, aux_range=(p0, p1))
        assert got.shape == (p1 - p0, ref.nocc, ref.nvir)
        np.testing.assert_allclose(got, full[p0:p1], atol=1e-12, rtol=0)


def test_banded_bands_reassemble_the_full_tensor(system):
    ints, aux, ref = system
    full = ints.df_mo(aux, ref.c_occ, ref.c_occ)
    naux = full.shape[0]
    parts = [
        ints.df_mo(aux, ref.c_occ, ref.c_occ, aux_range=band(naux, r, 3))
        for r in range(3)
    ]
    np.testing.assert_allclose(np.concatenate(parts), full, atol=1e-12, rtol=0)


def test_aux_range_validation(system):
    ints, aux, ref = system
    naux = ints.n_aux(aux)
    for bad in [(5, 3), (0, naux + 1)]:
        with pytest.raises(ValueError, match="aux_range"):
            ints.df_mo(aux, ref.c_occ, ref.c_vir, aux_range=bad)
        with pytest.raises(ValueError, match="aux_range"):
            ints.df_mo_batches(aux, ref.c_occ, ref.c_vir, aux_range=bad)


def test_banded_df_mo_batches_equal_rows_of_the_full_tensor(system):
    ints, aux, ref = system
    full = ints.df_mo(aux, ref.c_occ, ref.c_vir)
    p0, p1 = 4, 20
    it = ints.df_mo_batches(aux, ref.c_occ, ref.c_vir, batch_size=2, aux_range=(p0, p1))
    assert it.naux == p1 - p0 and it.aux_range == (p0, p1)
    seen = 0
    for i0, i1, b in it:
        assert b.shape == (p1 - p0, i1 - i0, ref.nvir)
        np.testing.assert_allclose(b, full[p0:p1, i0:i1], atol=1e-12, rtol=0)
        seen += i1 - i0
    assert seen == ref.nocc


@pytest.mark.parametrize("size", [2, 3])
def test_banded_three_index_factor_and_its_partial_sums(system, size):
    ints, aux, ref = system
    whole = ThreeIndex.density_fitted(ints, aux, ref)
    assert whole.band is None
    g = whole.ovov()
    total = np.zeros_like(g)
    rows = 0
    for r in range(size):
        part = ThreeIndex.density_fitted(ints, aux, ref, FakeWorld(r, size))
        p0, p1 = part.band
        assert part.band == band(whole.naux, r, size) and part.naux == p1 - p0
        np.testing.assert_allclose(part.ov, whole.ov[p0:p1], atol=1e-12, rtol=0)
        total += part.ovov()  # a rank's partial sum over its band of P
        rows += part.naux
    assert rows == whole.naux
    np.testing.assert_allclose(total, g, atol=1e-12, rtol=0)


def test_exact_factor_keeps_a_band_of_rows(system):
    ints, aux, ref = system
    whole = ThreeIndex.exact(ints, ref)
    part = ThreeIndex.exact(ints, ref, world=FakeWorld(1, 2))
    p0, p1 = part.band
    np.testing.assert_array_equal(part.ov, whole.ov[p0:p1])


def test_stream_ov_banded_store_is_this_ranks_rows(system, tmp_path):
    ints, aux, ref = system
    full = ints.df_mo(aux, ref.c_occ, ref.c_vir)
    world = FakeWorld(1, 3)
    store, bounds, plan = stream_ov(
        ints, aux, ref, tmp_path / "ov.npy", batch_size=2, world=world
    )
    p0, p1 = world.aux_band(full.shape[0])
    assert plan["band"] == (p0, p1) and (tmp_path / "ov.npy.rank1").exists()
    np.testing.assert_allclose(np.asarray(store), full[p0:p1], atol=1e-12, rtol=0)
    del store


class SummingWorld:
    """A two-rank world whose every collective fails the test: a complete
    factor must not enter one."""

    rank, size = 0, 2

    def allreduce_sum(self, a, identical=False):
        raise AssertionError("a complete factor must not be reduced")

    bcast = allreduce_sum


def test_complete_factor_ovov_is_not_reduced_over_the_world(system):
    ints, aux, ref = system
    whole = ThreeIndex.density_fitted(ints, aux, ref)
    assert whole.band is None
    np.testing.assert_array_equal(whole.ovov(SummingWorld()), whole.ovov())


class RecordingWorld:
    """Records the buffer a collective receives; size 2 but a no-op."""

    rank, size = 0, 2

    def __init__(self):
        self.seen = []

    def allreduce_sum(self, a, identical=False):
        self.seen.append(a)

    def bcast(self, a):
        self.seen.append(a)


@pytest.mark.parametrize("op", [reduce, replicate])
@pytest.mark.parametrize(
    "dtype",
    [np.int64, np.uint64, np.complex128, np.bool_, object]
    # longdouble only where it is wider than float64: on macOS arm64 (and
    # MSVC) it IS float64, so the collective carries it losslessly.
    + ([np.longdouble] if np.dtype(np.longdouble).itemsize > 8 else []),
)
def test_collectives_refuse_dtypes_float64_cannot_carry(op, dtype):
    w = RecordingWorld()
    a = np.zeros(3, dtype=dtype)
    with pytest.raises(TypeError, match="float64"):
        op(w, a)
    assert not w.seen  # refused before any collective


@pytest.mark.parametrize("op", [reduce, replicate])
def test_collectives_keep_strided_and_float32_arrays_working(op):
    w = RecordingWorld()
    base = np.arange(12.0).reshape(3, 4)
    a = base[:, ::2]
    before = a.copy()
    assert op(w, a) is a
    np.testing.assert_array_equal(a, before)
    assert w.seen[0].flags["C_CONTIGUOUS"] and w.seen[0].dtype == np.float64
    f32 = np.arange(4, dtype=np.float32)
    op(w, f32)
    assert f32.dtype == np.float32
    np.testing.assert_array_equal(f32, np.arange(4, dtype=np.float32))


_EXIT_SCRIPT = """
import sys
from ferric import parallel
parallel._ext._parallel_finalize = lambda: print("FINALIZED")
import atexit
atexit.register(parallel._finalize)
sys.exit({code})
"""


@pytest.mark.parametrize("code,finalized", [(3, False), ("'boom'", False), (0, True)])
def test_nonzero_sys_exit_skips_collective_finalization(code, finalized):
    run = subprocess.run(
        [sys.executable, "-c", _EXIT_SCRIPT.format(code=code)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert ("FINALIZED" in run.stdout) is finalized, run.stdout + run.stderr
