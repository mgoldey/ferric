"""ferric.tensor.contract / contract_path against numpy.einsum.

Every value comparison is against numpy.einsum on random float64 operands;
the path tests compare FLOP estimates (deterministic), never wall time.
"""

import ferric
import numpy as np
import pytest
from ferric import tensor
from ferric.tensor import ContractionPath, contract, contract_path

RNG = np.random.default_rng(20261129)


def _ops(shapes):
    return [RNG.standard_normal(s) for s in shapes]


def _check(spec, shapes, **kw):
    ops = _ops(shapes)
    ref = np.einsum(spec, *ops)
    got = contract(spec, *ops, **kw)
    assert np.shape(got) == np.shape(ref), (spec, np.shape(got), np.shape(ref))
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)
    return got


o, v, P = 3, 5, 7

SPECS = [
    # binary, the engine's own rules and beyond them
    ("ij,jk->ik", [(4, 5), (5, 6)]),
    ("ij,jk->ki", [(4, 5), (5, 6)]),  # output order the engine refuses
    ("ijk,kl->jil", [(2, 3, 4), (4, 5)]),
    ("i,j->ij", [(4,), (5,)]),
    ("i,j->ji", [(4,), (5,)]),
    ("ij,ij->", [(4, 5), (4, 5)]),
    ("ij,ij->ij", [(4, 5), (4, 5)]),
    ("ij,j->ij", [(4, 5), (5,)]),
    ("kij,kij->ij", [(3, 4, 5), (3, 4, 5)]),
    ("bij,bjk->bik", [(3, 4, 5), (3, 5, 2)]),  # batch
    ("bij,bjk->kib", [(3, 4, 5), (3, 5, 2)]),
    # MP2 / CC shapes
    ("Pia,Pjb->iajb", [(P, o, v), (P, o, v)]),
    ("Pia,Pjb->ijab", [(P, o, v), (P, o, v)]),
    ("iajb,iajb->", [(o, v, o, v), (o, v, o, v)]),
    ("ijab,kcjb,klcd->iald", [(o, o, v, v), (o, v, o, v), (o, o, v, v)]),
    ("ikac,kcjb->ijab", [(o, o, v, v), (o, v, o, v)]),
    ("ijcd,abcd->ijab", [(o, o, v, v), (v, v, v, v)]),
    ("Pia,Qjb,PQ->iajb", [(P, o, v), (P, o, v), (P, P)]),
    ("Pia,Pjb,ijab->", [(P, o, v), (P, o, v), (o, o, v, v)]),
    ("ijab,ijab->ij", [(o, o, v, v), (o, o, v, v)]),
    ("pi,pq,qj->ij", [(6, 4), (6, 6), (6, 4)]),
    ("ai,bj,ck,dl,abcd->ijkl", [(4, 2), (4, 2), (4, 3), (4, 3), (4, 4, 4, 4)]),
    # diagonals, traces, single-operand sums
    ("ii->i", [(4, 4)]),
    ("ii->", [(4, 4)]),
    ("iij->j", [(3, 3, 5)]),
    ("iji->ij", [(3, 4, 3)]),
    ("ij->", [(3, 4)]),
    ("ij->j", [(3, 4)]),
    ("ij->ji", [(3, 4)]),
    ("ii,ij->j", [(4, 4), (4, 5)]),
    ("ij,jk,kk->i", [(3, 4), (4, 5), (5, 5)]),
    ("ijk,jl->il", [(3, 4, 5), (4, 2)]),  # k summed alone
    ("ia,ib,ii->ab", [(4, 3), (4, 5), (4, 4)]),  # 3-operand diagonal (FNO-like)
    ("ii,jj,ij->", [(3, 3), (3, 3), (3, 3)]),
    # implicit output
    ("ij,jk", [(4, 5), (5, 6)]),
    ("ba,ac", [(4, 5), (5, 6)]),
    ("ii", [(4, 4)]),
    ("iJ,Jk", [(3, 4), (4, 2)]),
    ("i,i", [(5,), (5,)]),
    # scalars, ellipsis, broadcasting
    (",ij->ij", [(), (3, 4)]),
    ("i,i,i->", [(5,), (5,), (5,)]),
    ("ij,ij,k->k", [(3, 4), (3, 4), (5,)]),
    ("...ij,...jk->...ik", [(2, 3, 4), (2, 4, 5)]),
    ("...ij,jk->...ik", [(2, 3, 4), (4, 5)]),
    ("...ij,...jk", [(2, 3, 4), (4, 5)]),
    ("ij,ij->ij", [(1, 4), (3, 4)]),
    ("i...->...", [(3, 4, 2)]),
]


@pytest.mark.parametrize("spec,shapes", SPECS, ids=[s for s, _ in SPECS])
@pytest.mark.parametrize("optimize", ["greedy", "optimal", False])
def test_matches_numpy_einsum(spec, shapes, optimize):
    _check(spec, shapes, optimize=optimize)


def test_randomized_specs_match_numpy():
    """Random 2-4 operand contractions over a small label set."""
    letters = "abcdefg"
    for trial in range(150):
        rng = np.random.default_rng(trial)
        ext = {c: int(rng.integers(1, 5)) for c in letters}
        n_ops = int(rng.integers(1, 5))
        terms = []
        for _ in range(n_ops):
            k = int(rng.integers(0, 5))
            terms.append("".join(rng.choice(list(letters), size=k)))  # repeats allowed
        used = sorted(set("".join(terms)))
        out = "".join(c for c in used if rng.random() < 0.4)
        out = "".join(rng.permutation(list(out))) if out else ""
        spec = ",".join(terms) + "->" + out
        ops = [rng.standard_normal([ext[c] for c in t]) for t in terms]
        ref = np.einsum(spec, *ops)
        for opt in ("greedy", "optimal", False):
            got = contract(spec, *ops, optimize=opt)
            np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10, err_msg=spec)


def test_scalar_output_is_a_float():
    a, b = _ops([(4, 5), (4, 5)])
    r = contract("ij,ij->", a, b)
    assert isinstance(r, float) and np.ndim(r) == 0
    assert r == pytest.approx(float(np.sum(a * b)))


def test_scale():
    a, b, c = _ops([(4, 5), (5, 6), (6, 3)])
    np.testing.assert_allclose(
        contract("ij,jk,kl->il", a, b, c, scale=-0.5),
        -0.5 * np.einsum("ij,jk,kl->il", a, b, c),
    )
    np.testing.assert_allclose(contract("ii->i", np.eye(3) * 2, scale=3.0), [6, 6, 6])
    np.testing.assert_allclose(contract("ij,ij->ij", a, a, scale=2.0), 2 * a * a)


def test_out_overwrites_and_accumulate_adds():
    a, b = _ops([(4, 5), (5, 6)])
    ref = a @ b
    out = np.full((4, 6), 7.0)
    r = contract("ij,jk->ik", a, b, out=out)
    assert r is out
    np.testing.assert_allclose(out, ref)
    r = contract("ij,jk->ik", a, b, out=out, accumulate=True, scale=2.0)
    assert r is out
    np.testing.assert_allclose(out, 3 * ref)
    # transposed output into a C-contiguous buffer
    out_t = np.zeros((6, 4))
    contract("ij,jk->ki", a, b, out=out_t)
    np.testing.assert_allclose(out_t, ref.T)
    # scalar output into a 0-d buffer
    acc = np.zeros(())
    contract("ij,ij->", a, a, out=acc, accumulate=True)
    contract("ij,ij->", a, a, out=acc, accumulate=True)
    assert float(acc) == pytest.approx(2 * np.sum(a * a))


def test_out_errors():
    a, b = _ops([(4, 5), (5, 6)])
    with pytest.raises(ValueError, match="shape"):
        contract("ij,jk->ik", a, b, out=np.zeros((6, 4)))
    with pytest.raises(TypeError, match="float64"):
        contract("ij,jk->ik", a, b, out=np.zeros((4, 6), dtype=np.float32))
    with pytest.raises(ValueError, match="accumulate"):
        contract("ij,jk->ik", a, b, accumulate=True)


def test_dtypes():
    a = np.arange(12).reshape(3, 4)
    np.testing.assert_allclose(contract("ij,kj->ik", a, a), a @ a.T)
    f32 = RNG.standard_normal((3, 4)).astype(np.float32)
    r = contract("ij,kj->ik", f32, f32)
    assert r.dtype == np.float64
    with pytest.raises(TypeError, match="complex"):
        contract("ij,jk->ik", np.ones((2, 2), complex), np.ones((2, 2)))


def test_result_does_not_alias_input():
    a = RNG.standard_normal((3, 3))
    for spec in ("ij->ij", "ij->ji", "ii->i"):
        r = contract(spec, a)
        assert not np.shares_memory(r, a)
        r[...] = 0
    assert np.any(a != 0)


def test_non_contiguous_operands():
    big = RNG.standard_normal((8, 10, 6))
    a = big[::2, 1:9, ::-1]  # strided, negative stride
    b = RNG.standard_normal((8, 6)).T  # Fortran order, (l=6, j=8)
    np.testing.assert_allclose(
        contract("ijk,lj->ikl", a, b), np.einsum("ijk,lj->ikl", a, b), rtol=1e-12
    )


def test_zero_extent():
    a, b = np.zeros((0, 4)), np.zeros((4, 3))
    r = contract("ij,jk->ik", a, b)
    assert r.shape == (0, 3)
    assert contract("ij,ij->", np.zeros((0, 2)), np.zeros((0, 2))) == 0.0


def test_spec_errors():
    a = np.ones((3, 4))
    with pytest.raises(ValueError, match="operand"):
        contract("ij,jk->ik", a)
    with pytest.raises(ValueError, match="axes"):
        contract("ijk->i", a)
    with pytest.raises(ValueError, match="no input"):
        contract("ij->iz", a)
    with pytest.raises(ValueError, match="repeated"):
        contract("ij->ii", a)
    with pytest.raises(ValueError, match="extent"):
        contract("ij,jk->ik", a, np.ones((5, 2)))
    with pytest.raises(ValueError, match="unequal"):
        contract("ii->i", a)
    with pytest.raises(ValueError, match="optimize"):
        contract("ij,jk->ik", a, np.ones((4, 2)), optimize="fastest")


# ---------------------------------------------------------------- paths


BAD = "ia,bc,ab->ic"  # written order starts with an N^4 outer product
N = 40


def test_greedy_beats_written_order_on_a_bad_chain():
    p = contract_path(BAD, (N, N), (N, N), (N, N))
    assert isinstance(p, ContractionPath)
    # written: outer product (N^4) + contraction (2 N^4); greedy: 2 x 2 N^3
    assert p.naive_flops == 3 * N**4
    assert p.flops == 4 * N**3
    assert p.naive_flops >= 10 * p.flops
    assert p.speedup == pytest.approx(30.0)
    assert p.naive_largest_intermediate == N**4
    assert p.largest_intermediate == N**2
    assert all(s.engine == "ferric" for s in p.steps)
    assert "30.0x" in str(p)
    # the written-order plan reports the bad cost as its own
    w = contract_path(BAD, (N, N), (N, N), (N, N), optimize=False)
    assert w.flops == w.naive_flops == 3 * N**4
    assert w.path == w.naive_path == ((0, 1), (0, 1))


def test_matrix_vector_chain_is_reordered():
    p = contract_path("ij,jk,k->i", (N, N), (N, N), (N,))
    assert p.path[0] == (1, 2)  # B.v first
    assert p.flops == 4 * N**2
    assert p.naive_flops == 2 * N**3 + 2 * N**2


def test_optimal_never_worse_than_greedy():
    specs = [
        ("ai,bj,ck,dl,abcd->ijkl", [(30, 5), (30, 5), (30, 6), (30, 6), (30,) * 4]),
        ("ij,jk,kl,lm,mn->in", [(2, 50), (50, 3), (3, 60), (60, 4), (4, 70)]),
        ("Pia,Qjb,PQ,ijab->", [(50, 5, 20), (50, 5, 20), (50, 50), (5, 5, 20, 20)]),
    ]
    for spec, shapes in specs:
        g = contract_path(spec, *shapes, optimize="greedy")
        o_ = contract_path(spec, *shapes, optimize="optimal")
        assert o_.flops <= g.flops <= g.naive_flops, spec
        if spec.startswith("ij,jk"):  # greedy's local choice loses on this chain
            assert o_.flops < g.flops
        ops = _ops(shapes)
        np.testing.assert_allclose(
            contract(spec, *ops, optimize=o_), np.einsum(spec, *ops), rtol=1e-10
        )


def test_ao_to_mo_transform_path_is_n5():
    """The 4-index transform must be one index at a time (N^5), not N^8."""
    n = 10
    p = contract_path("pi,qj,rk,sl,pqrs->ijkl", *[(n, n)] * 4, (n,) * 4)
    assert p.flops == 4 * 2 * n**5
    assert p.largest_intermediate == n**4


def test_explicit_paths_are_followed():
    shapes = [(N, N), (N, N), (N, N)]
    ops = _ops(shapes)
    greedy = contract_path(BAD, *shapes)
    np.testing.assert_allclose(
        contract(BAD, *ops, optimize=list(greedy.path)), np.einsum(BAD, *ops)
    )
    np_path, _ = np.einsum_path(BAD, *ops, optimize="greedy")
    np.testing.assert_allclose(
        contract(BAD, *ops, optimize=np_path), np.einsum(BAD, *ops)
    )
    with pytest.raises(ValueError, match="pairs"):
        contract(BAD, *ops, optimize=[(0, 1, 2)])
    with pytest.raises(ValueError, match="every operand"):
        contract(BAD, *ops, optimize=[(0, 1)])


def test_path_reports_preprocessing_and_engines():
    p = contract_path("ia,ib,ii->ab", (4, 3), (4, 5), (4, 4))
    assert any("diagonal" in n for n in p.preprocessing)
    p = contract_path("ijk,jl->il", (3, 4, 5), (4, 2))
    assert any("sum over 'k'" in n for n in p.preprocessing)
    p = contract_path("ij,ij->ij", (4, 5), (4, 5))
    assert [s.engine for s in p.steps] == ["ferric"]  # element-wise kernel
    p = contract_path("ij,j->ij", (4, 5), (5,))
    assert [s.engine for s in p.steps] == ["numpy"]  # broadcast product
    p = contract_path("Pia,Pjb->iajb", (P, o, v), (P, o, v))
    assert [s.engine for s in p.steps] == ["ferric"]
    assert p.steps[0].spec == "Pia,Pjb->iajb" and p.output_transpose is None
    p = contract_path("ijab,ijab->ij", (o, o, v, v), (o, o, v, v))
    assert [s.engine for s in p.steps] == ["ferric"]  # batched dot kernel
    p = contract_path("ijab,jiab->ij", (o, o, v, v), (o, o, v, v))
    assert [s.engine for s in p.steps] == ["numpy"]  # batch order differs: gather


def test_gemm_steps_run_on_ferric_and_satisfy_its_grammar(monkeypatch):
    """Every GEMM-shaped step goes to ferric.einsum with a spec it accepts."""
    calls = []
    real = tensor._ferric_engine

    def spy(spec, a, b, scale):
        calls.append(spec)
        return real(spec, a, b, scale)

    monkeypatch.setattr(tensor, "_ferric_engine", spy)
    tensor._cached_plan.cache_clear()
    for spec, shapes in SPECS:
        calls.clear()
        ops = _ops(shapes)
        p = contract_path(spec, *shapes)
        got = contract(spec, *ops)
        np.testing.assert_allclose(got, np.einsum(spec, *ops), rtol=1e-11, atol=1e-11)
        assert calls == [s.spec for s in p.steps if s.engine == "ferric"], spec


def test_ferric_refusal_on_a_gemm_step_is_not_hidden(monkeypatch):
    def refuse(spec, a, b, scale):
        raise ValueError("engine refused")

    monkeypatch.setattr(tensor, "_ferric_engine", refuse)
    a, b = _ops([(4, 5), (5, 6)])
    with pytest.raises(ValueError, match="engine refused"):
        contract("ij,jk->ik", a, b)


def test_contract_path_accepts_arrays():
    a, b = _ops([(4, 5), (5, 6)])
    assert contract_path("ij,jk", a, b) == contract_path("ij,jk", (4, 5), (5, 6))


def test_matches_ferric_einsum_where_it_applies():
    a, b, c = _ops([(P, o, v), (P, o, v), (o, o, v, v)])
    assert contract("Pia,Pjb,ijab->", a, b, c) == pytest.approx(
        ferric.einsum("Pia,Pjb,ijab->", a, b, c), rel=1e-12
    )


def test_numpy_steps_get_ascii_labels_for_ellipsis():
    # "..." becomes internal non-ASCII labels; numpy.einsum takes only ASCII.
    a, b = _ops([(2, 3), (3,)])
    assert contract_path("...i,i->...i", a, b).steps[0].engine == "numpy"
    np.testing.assert_allclose(
        contract("...i,i->...i", a, b), np.einsum("...i,i->...i", a, b)
    )
    a, b = _ops([(2, 3), (2, 3)])
    np.testing.assert_allclose(
        contract("...i,...i->...", a, b), np.einsum("...i,...i->...", a, b)
    )
    a, b = _ops([(4, 2, 3), (3,)])
    np.testing.assert_allclose(
        contract("...ij,j->j...", a, b), np.einsum("...ij,j->j...", a, b)
    )


def test_ellipsis_rank_is_not_capped_by_a_label_pool():
    x = np.ones((1,) * 26)
    assert contract("...->...", x).shape == x.shape
    assert contract_path("...->...", x.shape).steps == ()
    assert contract("...,...->...", x, x).shape == x.shape  # a 26-label numpy step
    a, b = np.full((1,) * 26 + (2,), 2.0), np.full((2,), 3.0)
    np.testing.assert_allclose(contract("...i,i->...", a, b), np.full((1,) * 26, 12.0))


def test_explicit_path_with_nothing_left_to_contract_is_rejected():
    a, b = _ops([(2, 3), (4,)])  # k is summed away: one live operand
    for fn, args in ((contract, (a, b)), (contract_path, ((2, 3), (4,)))):
        with pytest.raises(ValueError, match="nothing to contract"):
            fn("ij,k->ij", *args, optimize=[(0, 1)])
    np.testing.assert_allclose(
        contract("ij,k->ij", a, b, optimize=[]), np.einsum("ij,k->ij", a, b)
    )
    assert contract_path("ij,k->ij", (2, 3), (4,), optimize=[]).path == ()


def test_empty_native_contraction_applies_scale():
    a, b = np.ones((2, 0)), np.ones((0, 3))
    assert contract_path("ij,jk->ik", a, b).steps[-1].engine == "ferric"
    with np.errstate(invalid="ignore"):
        assert np.isnan(contract("ij,jk->ik", a, b, scale=np.inf)).all()
    np.testing.assert_array_equal(
        contract("ij,jk->ik", a, b, scale=2.0), np.zeros((2, 3))
    )
