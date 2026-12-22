"""``ferric.einsum(..., out=, beta=)`` and the batched / element-wise engine paths.

Randomized against numpy.einsum: the output-buffer form (BLAS ``C = alpha*A.B +
beta*C``), the validation (ValueError, never a crash), and the batched,
element-wise and strided-operand paths behind every spec.
"""

import numpy as np
import pytest

import ferric
from ferric.tensor import contract

RNG = np.random.default_rng(20261129)

# (spec, shapes): every output is batch, left-free, right-free indices.
SPECS = [
    ("ij,jk->ik", [(7, 9), (9, 5)]),
    ("ji,kj->ik", [(300, 6), (5, 300)]),  # strided both, k > engine block
    ("Pia,Pjb->iajb", [(11, 3, 5), (11, 4, 6)]),
    ("ijcd,abcd->ijab", [(3, 4, 6, 5), (7, 2, 6, 5)]),
    ("Pia,Pib->Pab", [(13, 6, 5), (13, 6, 7)]),  # batched, transposed slices
    ("aPi,Pib->Pab", [(5, 13, 6), (13, 6, 7)]),  # batch axis not leading
    ("ijab,ijab->ij", [(4, 5, 6, 7), (4, 5, 6, 7)]),  # batched dot
    ("kij,kij->ij", [(150, 12, 11), (150, 12, 11)]),  # unit-stride batch dot
    ("ijab,jiab->ij", [(4, 5, 6, 7), (5, 4, 6, 7)]),  # gathered batch dot
    ("ijab,ijab->ijab", [(3, 4, 5, 6), (3, 4, 5, 6)]),  # Hadamard
    ("ia,ib->iab", [(5, 4), (5, 6)]),  # batched outer
    ("ia,jb->iajb", [(3, 4), (2, 5)]),  # outer
    ("abc,bc->a", [(5, 4, 6), (4, 6)]),
    ("ij,ij->", [(9, 8), (9, 8)]),
]


def _ops(shapes):
    return [RNG.standard_normal(s) for s in shapes]


@pytest.mark.parametrize("spec,shapes", SPECS)
@pytest.mark.parametrize(
    "scale,beta", [(1.0, 0.0), (-0.5, 0.0), (1.0, 1.0), (0.7, -2.0)]
)
def test_out_beta_matches_numpy(spec, shapes, scale, beta):
    a, b = _ops(shapes)
    ref = np.einsum(spec, a, b)
    start = RNG.standard_normal(np.shape(ref))
    out = start.copy()
    r = ferric.einsum(spec, a, b, scale=scale, out=out, beta=beta)
    assert r is out
    np.testing.assert_allclose(out, scale * ref + beta * start, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("spec,shapes", SPECS)
def test_beta_zero_never_reads_the_old_contents(spec, shapes):
    a, b = _ops(shapes)
    ref = np.einsum(spec, a, b)
    out = np.full(np.shape(ref), np.nan)
    ferric.einsum(spec, a, b, out=out)
    np.testing.assert_allclose(out, ref, rtol=1e-11, atol=1e-11)


def test_unit_scale_out_is_bit_identical_to_the_allocating_call():
    for spec, shapes in SPECS:
        a, b = _ops(shapes)
        fresh = np.asarray(ferric.einsum(spec, a, b))
        out = np.empty(fresh.shape)
        ferric.einsum(spec, a, b, out=out)
        assert np.array_equal(out, fresh), spec


def test_chain_writes_the_last_step():
    a, b, c = _ops([(4, 5), (5, 6), (6, 3)])
    out = np.ones((4, 3))
    ferric.einsum("ij,jk,kl->il", a, b, c, out=out, beta=1.0, scale=2.0)
    np.testing.assert_allclose(out, 1 + 2 * (a @ b @ c), rtol=1e-12)


def test_out_validation_is_value_error():
    a, b = _ops([(4, 5), (5, 6)])
    ok = np.zeros((4, 6))
    with pytest.raises(ValueError, match="shape"):
        ferric.einsum("ij,jk->ik", a, b, out=np.zeros((6, 4)))
    with pytest.raises(ValueError, match="float64"):
        ferric.einsum("ij,jk->ik", a, b, out=np.zeros((4, 6), dtype=np.float32))
    with pytest.raises(ValueError, match="float64"):
        ferric.einsum("ij,jk->ik", a, b, out=[[0.0] * 6] * 4)
    with pytest.raises(ValueError, match="C-contiguous"):
        ferric.einsum("ij,jk->ik", a, b, out=np.zeros((6, 4)).T)
    ro = np.zeros((4, 6))
    ro.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        ferric.einsum("ij,jk->ik", a, b, out=ro)
    with pytest.raises(ValueError, match="beta needs out"):
        ferric.einsum("ij,jk->ik", a, b, beta=1.0)
    sq = RNG.standard_normal((5, 5))
    with pytest.raises(ValueError, match="share no memory"):
        ferric.einsum("ij,jk->ik", sq, sq, out=sq)
    # a failed call leaves the buffer alone
    ok[:] = 3.0
    with pytest.raises(ValueError):
        ferric.einsum("ij,jk->ik", a, b[:, :4], out=ok)
    assert (ok == 3.0).all()


def test_scalar_spec_into_a_0d_buffer():
    a = RNG.standard_normal((9, 8))
    acc = np.zeros(())
    r = ferric.einsum("ij,ij->", a, a, out=acc, beta=1.0)
    r = ferric.einsum("ij,ij->", a, a, out=acc, beta=1.0)
    assert r is acc
    assert float(acc) == pytest.approx(2 * np.sum(a * a))


def test_empty_operand_is_beta_times_out():
    a, b = np.zeros((3, 0)), np.zeros((0, 4))
    out = np.full((3, 4), 2.0)
    ferric.einsum("ij,jk->ik", a, b, out=out, beta=0.5)
    assert (out == 1.0).all()
    out[:] = np.nan
    ferric.einsum("ij,jk->ik", a, b, out=out)
    assert (out == 0.0).all()


def test_views_of_larger_arrays_and_transposes_are_read_correctly():
    big_a, big_b = RNG.standard_normal((14, 12)), RNG.standard_normal((10, 16))
    a, b = big_a[1:11, 2:9], big_b[2:9, 3:11]
    out = np.empty((10, 8))
    ferric.einsum("ij,jk->ik", a, b, out=out)
    np.testing.assert_allclose(out, a @ b, rtol=1e-12)
    ferric.einsum("ji,jk->ik", np.asfortranarray(a.T), b, out=out)
    np.testing.assert_allclose(out, a @ b, rtol=1e-12)


# --------------------------------------------------------------------------
# contract(out=, accumulate=) goes native on the last step
# --------------------------------------------------------------------------


def test_contract_out_is_written_by_the_engine(monkeypatch):
    from ferric import tensor

    calls = []
    real = tensor._ferric_engine_into

    def spy(spec, a, b, scale, out, beta):
        calls.append((spec, scale, beta))
        return real(spec, a, b, scale, out, beta)

    monkeypatch.setattr(tensor, "_ferric_engine_into", spy)
    a, b = _ops([(4, 5), (5, 6)])
    out = np.full((4, 6), 7.0)
    assert contract("ij,jk->ik", a, b, out=out, scale=2.0) is out
    np.testing.assert_allclose(out, 2 * (a @ b))
    assert calls == [("ij,jk->ik", 2.0, 0.0)]
    contract("ij,jk->ik", a, b, out=out, accumulate=True)
    np.testing.assert_allclose(out, 3 * (a @ b))
    assert calls[-1] == ("ij,jk->ik", 1.0, 1.0)


def test_contract_out_falls_back_when_it_cannot_write_in_place():
    a, b = _ops([(5, 5), (5, 5)])
    # out aliases an operand: the copy path reads everything first
    c = a.copy()
    contract("ij,jk->ik", c, b, out=c)
    np.testing.assert_allclose(c, a @ b)
    # not C-contiguous
    big = np.zeros((10, 5))
    view = big[::2]
    contract("ij,jk->ik", a, b, out=view)
    np.testing.assert_allclose(view, a @ b)
    # result needs a transposed layout the planner cannot avoid
    x, y = _ops([(4, 5), (5, 6)])
    out_t = np.zeros((6, 4))
    contract("ij,jk->ki", x, y, out=out_t)
    np.testing.assert_allclose(out_t, (x @ y).T)


@pytest.mark.parametrize("spec,shapes", SPECS)
def test_contract_matches_numpy_on_every_path(spec, shapes):
    ops = _ops(shapes)
    ref = np.einsum(spec, *ops)
    np.testing.assert_allclose(contract(spec, *ops), ref, rtol=1e-11, atol=1e-11)
    out = np.full(np.shape(ref), np.nan)
    contract(spec, *ops, out=out)
    np.testing.assert_allclose(out, ref, rtol=1e-11, atol=1e-11)
    contract(spec, *ops, out=out, accumulate=True, scale=-1.0)
    np.testing.assert_allclose(out, 0.0, atol=1e-10)
