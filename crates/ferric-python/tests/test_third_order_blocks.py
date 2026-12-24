"""The shared third-order pieces (`blocks/third_order.rs`) against dense numpy
einsums over every spin-orbital index, and a third-order energy assembled from
them. Random tensors: the identities hold for any factors with the right
symmetry."""

from __future__ import annotations

from itertools import chain

import ferric
import numpy as np
import pytest

NO = (3, 2)
NV = (4, 5)
NAUX = 7


@pytest.fixture(autouse=True)
def scratch(tmp_path):
    ferric.set_storage(None, str(tmp_path))
    yield
    ferric.set_storage()


def _symmetric(rng, n):
    b = rng.standard_normal((NAUX, n, n))
    return b + b.transpose(0, 2, 1)


@pytest.fixture(scope="module")
def tensors():
    """Per-spin factors, and amplitudes with the symmetry of their block."""
    rng = np.random.default_rng(11)
    b_vv = [_symmetric(rng, n) for n in NV]
    same = []
    for no, nv in zip(NO, NV):
        t = rng.standard_normal((no, no, nv, nv))
        t = t - t.transpose(1, 0, 2, 3)
        same.append(t - t.transpose(0, 1, 3, 2))
    mixed = rng.standard_normal((*NO, *NV))
    return b_vv, same, mixed


def _pack(t):
    (i, j), (a, b) = (np.triu_indices(n, 1) for n in (t.shape[0], t.shape[2]))
    return t[i[:, None], j[:, None], a, b]


def _store(rows, tier):
    store = ferric.PanelStore(*rows.shape, tier, panel_rows=2)
    store.write_rows(0, np.ascontiguousarray(rows))
    store.finish_writes()
    return store


def _panels(b, tier, rows=3):
    return ferric.Panels.from_array(b.reshape(NAUX, -1), tier, panel_rows=rows)


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_same_spin_ladder(tensors, tier):
    b_vv, same, _ = tensors
    for s, (no, nv) in enumerate(zip(NO, NV)):
        t = same[s]
        want = _pack(np.einsum("Pac,Pbd,ijcd->ijab", b_vv[s], b_vv[s], t))
        store, vv = _store(_pack(t), tier), _panels(b_vv[s], tier)
        for rows in (1, 4, None):
            got = ferric.spin_ladder(vv, store, no, nv, rows=rows)
            np.testing.assert_allclose(got, want, atol=1e-10)
            e = ferric.spin_ladder_overlap(vv, store, no, nv, rows=rows)
            assert e == pytest.approx(np.sum(want * _pack(t)), abs=1e-9)
        # a strict-pair sum is a quarter of the full one
        full = np.einsum("Pac,Pbd,ijcd,ijab->", b_vv[s], b_vv[s], t, t)
        assert e == pytest.approx(0.25 * full, abs=1e-9)
    assert abs(e) > 1e-3


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_mixed_spin_ladder(tensors, tier):
    b_vv, _, t = tensors
    want = np.einsum("Pac,Pbd,ijcd->ijab", b_vv[0], b_vv[1], t)
    want = want.reshape(NO[0] * NO[1], -1)
    store = _store(t.reshape(want.shape), tier)
    first, second = (_panels(b, tier) for b in b_vv)
    for rows in (1, 6, None):
        got = ferric.spin_ladder(first, store, NO, NV, second, rows)
        np.testing.assert_allclose(got, want, atol=1e-10)
    e = ferric.spin_ladder_overlap(first, store, NO, NV, second)
    assert e == pytest.approx(np.sum(want * t.reshape(want.shape)), abs=1e-9)
    with pytest.raises(ValueError, match="b_vv_second"):
        ferric.spin_ladder(first, store, NO, NV)
    with pytest.raises(ValueError, match="both"):
        ferric.spin_ladder(first, store, NO, NV[0])


@pytest.mark.parametrize("mixed", [False, True])
def test_ladder_of_integrals_in_panels_of_a(tensors, mixed):
    b_vv, same, t = tensors
    if mixed:
        no, nv, (first, second) = NO, NV, b_vv
        rows = t.reshape(NO[0] * NO[1], -1)
        want = np.einsum("Pac,Pbd,ijcd->ijab", first, second, t).reshape(rows.shape)
    else:
        no, nv, first, second = NO[1], NV[1], b_vv[1], b_vv[1]
        rows = _pack(same[1])
        want = _pack(np.einsum("Pac,Pbd,ijcd->ijab", first, second, same[1]))
    # a, c belong to the second spin and b, d to the first.
    v = np.einsum("Pac,Pbd->abdc", second, first)
    store = _store(rows, "memory")
    seen = []
    for panel in (None, 1, 2):
        formed = []

        def produce(a0, a1, formed=formed):
            formed.append((a0, a1))
            return v[a0:a1]

        vv = ferric.VvBlocks(v.shape[1], v.shape[0], produce, panel)
        assert (vv.inner, vv.outer) == (v.shape[1], v.shape[0])
        got = ferric.spin_ladder(vv, store, no, nv, rows=4)
        np.testing.assert_allclose(got, want, atol=1e-10)
        assert len(set(formed)) == len(formed)
        assert ferric.spin_ladder_overlap(vv, store, no, nv) == pytest.approx(
            np.sum(want * rows), abs=1e-9
        )
        seen.append(got)
    for got in seen[1:]:
        np.testing.assert_array_equal(got, seen[0])


def test_ladder_panels_report_a_bad_producer(tensors):
    _, same, _ = tensors
    store = _store(_pack(same[0]), "memory")
    n = NV[0]

    def broken(a0, a1):
        raise KeyError("no integrals")

    with pytest.raises(KeyError, match="no integrals"):
        ferric.spin_ladder(ferric.VvBlocks(n, n, broken), store, NO[0], n)
    short = ferric.VvBlocks(n, n, lambda a0, a1: np.zeros((1, 1, 1, 1)))
    with pytest.raises(ValueError, match="shape"):
        ferric.spin_ladder(short, store, NO[0], n)
    with pytest.raises(ValueError, match="virtual orbitals"):
        ferric.spin_ladder(short, store, NO[1], NV[1])


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_exact_mo_pass(tier):
    """An AO tensor with no permutation symmetry, so an index contracted with
    the wrong orbitals shows."""
    rng = np.random.default_rng(3)
    n = 5
    ao = rng.standard_normal((n,) * 4)
    first, q1, q2, p, r = (rng.standard_normal((n, m)) for m in (4, 3, 2, 5, 2))
    rest = [(q1, [(p, r), (r, p)]), (q2, [(p, r)])]
    want = [
        [np.einsum("mnls,mp,nq,lr,sa->aqpr", ao, x, q, y, first) for x, y in ends]
        for q, ends in rest
    ]
    whole = None
    for panel_rows in (n, 2):
        panels = ferric.Panels.from_array(
            ao.reshape(n, -1), tier, panel_rows=panel_rows
        )
        got = ferric.exact_mo_pass(panels, first, rest)
        for a, b in zip(chain(*got), chain(*want), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-11)
        whole = whole or got
        for a, b in zip(chain(*got), chain(*whole), strict=True):
            np.testing.assert_array_equal(a, b)
        part = ferric.exact_mo_pass(panels, first, rest, (1, 3))
        np.testing.assert_allclose(part[1][0], want[1][0][1:3], atol=1e-11)
    with pytest.raises(ValueError, match="first_range"):
        ferric.exact_mo_pass(panels, first, rest, (2, 9))
    # Two half-transformed blocks beside one quarter; then the third quarters.
    counts = [(3, [(5, 2), (2, 5)]), (2, [(5, 2)])]
    half = n * n * 4 * (3 + 2)
    assert ferric.exact_mo_pass_elems(n, 4, counts) >= half + n * n * 4


def test_packed_ladder_overlap(tensors):
    b_vv, _, _ = tensors
    nv = NV[0]
    t = np.random.default_rng(3).standard_normal((3, 3, nv, nv))
    t = t + t.transpose(1, 0, 3, 2)
    z = np.einsum("Pac,Pbd,ijcd->ijab", b_vv[0], b_vv[0], t)
    for rows in (1, 3, None):
        plus, minus = ferric.ri_ladder_overlap(_panels(b_vv[0], "memory"), t, rows)
        assert plus + minus == pytest.approx(np.sum(z * t), abs=1e-9)
        swapped = np.sum(z * t.transpose(0, 1, 3, 2))
        assert plus - minus == pytest.approx(swapped, abs=1e-9)


def test_hole_matrices():
    rng = np.random.default_rng(4)
    g = rng.standard_normal((9, 4))
    full = g.reshape(3, 3, 2, 2).transpose(0, 2, 1, 3).reshape(6, 6)
    np.testing.assert_array_equal(ferric.hole_matrix(g, 3, 2), full)
    g = rng.standard_normal((9, 9)).reshape(3, 3, 3, 3)
    i, j = np.triu_indices(3, 1)
    want = np.array(
        [[g[p, k, q, m] - g[p, m, q, k] for k, m in zip(i, j)] for p, q in zip(i, j)]
    )
    got = ferric.hole_matrix(g.reshape(9, 9), 3, strict=True)
    np.testing.assert_allclose(got, want, atol=1e-14)
    with pytest.raises(ValueError, match="img has shape"):
        ferric.hole_matrix(g.reshape(9, 9), 2)


def test_ring_products_land_in_their_slabs():
    """Every fixed index and row virtual, into a residual cut in two panels."""
    rng = np.random.default_rng(6)
    (n1, n2), (na, nb) = NO, NV
    x = rng.standard_normal((n1, n2, na, nb))
    for lo, hi in ((0, 2), (2, n1)):
        for second in (False, True):
            for swapped in (False, True):
                panel = np.zeros((hi - lo, n2, na, nb))
                for fixed in range(n2 if second else n1):
                    free = x[lo:hi, fixed] if second else x[fixed]
                    # [l, a, b] to the product's [a, (l, b)] or [b, (l, a)]
                    order = (2, 0, 1) if swapped else (1, 0, 2)
                    src = free.transpose(order)
                    src = src.reshape(src.shape[0], -1)
                    ferric.ring_slab_add(panel, fixed, src, lo, second, swapped, 2.0)
                np.testing.assert_allclose(panel, 2.0 * x[lo:hi], atol=1e-14)
    with pytest.raises(ValueError, match="src has shape"):
        ferric.ring_slab_add(np.zeros((1, n2, na, nb)), 0, np.zeros((na, 1)))


def test_strict_ring_product_is_antisymmetrized():
    rng = np.random.default_rng(7)
    no, nv = 4, 3
    x = rng.standard_normal((no, nv, no, nv))  # X_iajb
    full = x.transpose(0, 2, 1, 3)
    full = full - full.transpose(1, 0, 2, 3)
    want = _pack(full - full.transpose(0, 1, 3, 2))
    first_index = np.triu_indices(no, 1)[0]
    for lo, hi in ((0, no), (0, 1), (1, 3)):
        rows = (first_index >= lo) & (first_index < hi)
        panel = np.zeros((rows.sum(), nv * (nv - 1) // 2))
        for i in range(no):
            free = ferric.ring_strict_columns(no, (lo, hi), i)
            if free is None:
                continue
            src = x[i][:, slice(*free)].reshape(nv, -1)
            ferric.ring_strict_add(panel, (no, nv), (lo, hi), i, src)
        np.testing.assert_allclose(panel, want[rows], atol=1e-14)


def test_strict_slab(tensors):
    t = tensors[1][0]
    store = _store(_pack(t), "memory")
    for i in range(NO[0]):
        for k in range(NO[0]):
            got = ferric.strict_slab(store, NO[0], NV[0], i, k)
            np.testing.assert_allclose(got, t[i, k], atol=1e-14)
    with pytest.raises(ValueError, match="slab"):
        ferric.strict_slab(store, NO[0], NV[0], 0, NO[0])


def test_third_order_plan():
    ample = 2**62
    closed, opened = (15, 393, 414, 912), ((15, 14), (393, 394), 414, 912)
    # The least peak, in bytes: a run below it is refused, so it must not grow
    # unnoticed. It is the RI setup at 16 AO rows (0.36 GB) beside the resident
    # factors. The plans before the shared planner needed at least 1.31 GB for
    # the closed-shell W matrices and 4.7 GB for the open shell here.
    least = {closed: 417_052_512, opened: 461_813_600}
    for shape in (closed, opened):
        for output in ("energies", "w"):
            widths, plan = ferric.third_order_plan(shape, ample, output)
            assert plan.fits() and widths["vv_rows"] == 912 and widths["r_occ"] == 15
            _, floor = ferric.third_order_plan(shape, 0, output)
            assert floor.peak_bytes == least[shape]
            assert ferric.third_order_plan(shape, floor.peak_bytes, output)[1].fits()
            _, below = ferric.third_order_plan(shape, floor.peak_bytes - 1, output)
            with pytest.raises(ferric.MemoryBudgetError):
                below.check()
    # The energies alone never plan more than the W matrices.
    peaks = [
        ferric.third_order_plan(closed, ample, o)[1].peak_bytes
        for o in ("energies", "w")
    ]
    assert peaks[0] < peaks[1]
    ferric.third_order_plan(((5, 4), (14, 15), 19, None), ample)
    with pytest.raises(ValueError, match="auxiliary basis"):
        ferric.third_order_plan((5, 14, 19, None), ample)
    with pytest.raises(ValueError, match="output"):
        ferric.third_order_plan(closed, ample, "amplitudes")
