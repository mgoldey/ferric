"""`ferric.tensor_adjoint`: reverse/forward derivatives of recorded programs.

Each test names what a wrong adjoint would get wrong. Oracles: the dot-product
identity <VJP(ct), dx> = <ct, JVP(dx)> (two independently written transforms
must agree to round-off), central finite differences of the EAGER function
(numpy einsum, not the IR), and closed-form derivatives.
"""

from __future__ import annotations

import string

import numpy as np
import pytest

pytest.importorskip("ferric")
from ferric import tensor_adjoint as ta
from ferric import tensor_program as tp
from ferric.tensor_program import Program, contract


def _rand(rng, shapes):
    # Positive inputs: safe denominators for element-wise division.
    return [rng.uniform(1.0, 2.0, size=s) for s in shapes]


def _dot(a, b):
    return float(np.sum(np.asarray(a) * np.asarray(b)))


def _dot_test(prog, rng, rtol=1e-12):
    xs = _rand(rng, prog.input_shapes)
    v = ta.vjp(prog)
    j = ta.jvp(prog)
    outs = prog(*xs)
    outs = (outs,) if prog._single else outs
    cts = [rng.normal(size=np.shape(o)) for o in outs]
    dxs = [rng.normal(size=s) for s in prog.input_shapes]
    g = v(*xs, *cts)
    t = j(*xs, *dxs)
    t = (t,) if not isinstance(t, tuple) else t
    lhs = sum(_dot(a, b) for a, b in zip(g, dxs))
    rhs = sum(_dot(a, b) for a, b in zip(cts, t))
    scale = (
        sum(abs(np.asarray(a)).sum() * abs(b).max() for a, b in zip(g, dxs)) + 1e-300
    )
    assert abs(lhs - rhs) <= rtol * scale, (lhs, rhs)
    return lhs, rhs


def _fd(fn, xs, cts, h=1e-5):
    """Central differences of sum_j <ct_j, fn(x)_j> on the eager function."""
    grads = []
    for i, x in enumerate(xs):
        g = np.zeros_like(x)
        for idx in np.ndindex(*x.shape):
            vals = []
            for sgn in (1, -1):
                xp = [a.copy() for a in xs]
                xp[i][idx] += sgn * h
                o = fn(*xp)
                o = o if isinstance(o, tuple) else (o,)
                vals.append(sum(_dot(c, a) for c, a in zip(cts, o)))
            g[idx] = (vals[0] - vals[1]) / (2 * h)
        grads.append(g)
    return grads


# ---- hand-written programs, each exercising a distinct op family ---------


def f_chain(a, b, c):
    x = contract("ij,jk->ik", a, b)
    y = x.T * c - 0.5 * x
    return contract("ik,ik->", y, y), y


def f_three(a, b, c):  # 3-operand path, scale=, outer index kept, trace-free
    return contract("ia,ab,bj->ij", a, b, c, scale=-2.0)


def f_batch(a, b):  # batch index i in both operands and the output
    return contract("ijk,ikl->ijl", a, b)


def f_broadcast(a, v, w):  # bias adds / broadcast products and quotients
    return (a + v) * w, a / v, (a - w) / w


def f_views(a, b):  # transposes and reshapes feeding a contraction
    m = a.reshape(6, 2).T
    return contract("ij,jk->ik", m, b.reshape(6, 2)) + 0.25 * contract(
        "ij,jk->ik", m, b.reshape(6, 2)
    )


def f_reuse(a, b):  # one value used by three consumers, an input returned
    s = contract("ij,jk->ik", a, b)
    return s * s + s / s.T.T, a, -s


CASES = {
    "chain": (f_chain, [(3, 4), (4, 3), (3, 3)]),
    "three": (f_three, [(3, 4), (4, 5), (5, 2)]),
    "batch": (f_batch, [(2, 3, 4), (2, 4, 5)]),
    "broadcast": (f_broadcast, [(3, 4), (4,), (3, 1)]),
    "views": (f_views, [(3, 4), (2, 6)]),
    "reuse": (f_reuse, [(3, 3), (3, 3)]),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_dot_product_identity(name):
    """A transposed or mis-scaled adjoint breaks <VJP(ct),dx> = <ct,JVP(dx)>."""
    fn, shapes = CASES[name]
    prog = Program.trace(fn, *shapes)
    _dot_test(prog, np.random.default_rng(1))


@pytest.mark.parametrize("name", sorted(CASES))
def test_finite_difference_of_the_eager_function(name):
    """The adjoint program vs central differences of numpy-eager `fn`."""
    fn, shapes = CASES[name]
    prog = Program.trace(fn, *shapes)
    rng = np.random.default_rng(2)
    xs = _rand(rng, shapes)
    outs = fn(*xs)
    outs = outs if isinstance(outs, tuple) else (outs,)
    cts = [rng.normal(size=np.shape(o)) for o in outs]
    g = ta.vjp(prog)(*xs, *cts)
    ref = _fd(fn, xs, cts)
    for a, b in zip(g, ref):
        assert np.max(np.abs(a - b)) <= 1e-8 * max(1.0, np.max(np.abs(b)))


def _random_program(rng):
    """A random op sequence over every op kind; returns (fn, shapes)."""
    dims = [2, 3, 4]
    n_in = int(rng.integers(2, 4))
    shapes = [
        tuple(int(rng.choice(dims)) for _ in range(int(rng.integers(1, 4))))
        for _ in range(n_in)
    ]
    steps = []
    for _ in range(int(rng.integers(4, 8))):
        steps.append((int(rng.integers(0, 6)), int(rng.integers(0, 10**6))))

    def fn(*xs):
        pool = list(xs)
        for kind, seed in steps:
            r = np.random.default_rng(seed)
            a = pool[int(r.integers(len(pool)))]
            b = pool[int(r.integers(len(pool)))]
            if kind == 0:  # contract along shared dims, optional batch axis
                pairs = [
                    (i, j)
                    for i in range(a.ndim)
                    for j in range(b.ndim)
                    if a.shape[i] == b.shape[j]
                ]
                if not pairs:
                    continue
                r.shuffle(pairs)
                used_a, used_b, chosen = set(), set(), []
                for i, j in pairs:
                    if i not in used_a and j not in used_b and len(chosen) < 2:
                        chosen.append((i, j))
                        used_a.add(i)
                        used_b.add(j)
                la = [None] * a.ndim
                lb = [None] * b.ndim
                letters = iter(string.ascii_lowercase)
                summed, batch = [], []
                for n, (i, j) in enumerate(chosen):
                    ch = next(letters)
                    la[i] = lb[j] = ch
                    (batch if (n == 1 and r.random() < 0.5) else summed).append(ch)
                for k in range(a.ndim):
                    la[k] = la[k] or next(letters)
                for k in range(b.ndim):
                    lb[k] = lb[k] or next(letters)
                free = [c for c in la + lb if c not in summed]
                free = list(dict.fromkeys(free))
                r.shuffle(free)
                if len(free) > 4:
                    continue
                spec = f"{''.join(la)},{''.join(lb)}->{''.join(free)}"
                pool.append(
                    contract(spec, a, b, scale=float(r.choice([1.0, -0.5, 2.0])))
                )
            elif kind == 1 and a.shape == b.shape:
                pool.append(a * float(r.choice([1.0, 0.5])) - b * 0.3 + a)
            elif kind == 2 and a.shape == b.shape:
                pool.append(a * b)
            elif kind == 3 and a.ndim >= 2:
                pool.append(a.transpose(*[int(i) for i in r.permutation(a.ndim)]))
            elif kind == 4 and a.ndim >= 2:
                pool.append(a.reshape(-1))
            elif kind == 5:  # broadcast a vector over a matrix
                if b.ndim == 1 and a.ndim >= 1 and a.shape[-1] == b.shape[0]:
                    pool.append(a + b)
                    pool.append(a * b)
        outs = pool[n_in:][-2:] or pool[-1:]
        return tuple(outs)

    return fn, shapes


def test_dot_product_random_programs():
    """1e-12 dot-product identity over random programs using every op kind."""
    kinds = {"bin": 0, "lin": 0, "mul": 0, "div": 0}
    ran = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        fn, shapes = _random_program(rng)
        try:
            prog = Program.trace(fn, *shapes)
        except (tp.ProgramError, ValueError):
            continue
        for op in prog._ops:
            kinds[op.kind] += 1
        _dot_test(prog, np.random.default_rng(seed + 100))
        ran += 1
    assert ran >= 40 and kinds["bin"] and kinds["lin"] and kinds["mul"]


def test_primal_wrt_and_zero_gradient():
    prog = Program.trace(
        lambda a, b, c: contract("ij,jk->ik", a, b), (2, 3), (3, 2), (2, 2)
    )
    rng = np.random.default_rng(3)
    a, b, c = _rand(rng, [(2, 3), (3, 2), (2, 2)])
    ct = rng.normal(size=(2, 2))
    out, ga, gc = ta.vjp(prog, wrt=(0, 2), primal=True)(a, b, c, ct)
    assert np.allclose(out, a @ b, atol=1e-14)
    assert np.allclose(ga, ct @ b.T, atol=1e-14)
    assert np.all(gc == 0.0) and gc.shape == (2, 2)  # c is unused
    g1 = ta.vjp(prog, wrt=1)(a, b, c, ct)
    assert np.allclose(g1, a.T @ ct, atol=1e-14)


def test_adjoint_program_is_a_program_and_emits_rust():
    """The derivative is an ordinary Program, so to_rust works on it."""
    prog = Program.trace(f_three, (3, 4), (4, 5), (5, 2))
    adj = ta.vjp(prog)
    assert isinstance(adj.program, Program)
    src = adj.to_rust("three_vjp")
    assert "pub fn three_vjp(" in src and src.count("einsum!(") >= 5


def test_flops_ratio_of_a_contraction_chain():
    """Forward + reverse of a matmul chain costs at most 3x the forward."""
    shapes = [(30, 40), (40, 50), (50, 20)]
    prog = Program.trace(lambda a, b, c: contract("ij,jk,kl->il", a, b, c), *shapes)
    adj = ta.vjp(prog)
    fwd, tot = ta.flops(prog), ta.flops(adj)
    assert 1.0 < tot / fwd <= 3.0
    assert ta.peak_words(adj) >= ta.peak_words(prog)


def test_fixed_point_linear_symmetric():
    """R(t,x) = A t + b with A symmetric: dL/db = -A^{-1}-weighted, closed form."""
    rng = np.random.default_rng(4)
    n = 5
    m = rng.normal(size=(n, n))
    A = m @ m.T + n * np.eye(n)
    res = Program.trace(
        lambda t, A, b: contract("ij,j->i", A, t) + b, (n,), (n, n), (n,)
    )
    obj = Program.trace(
        lambda t, A, b: contract("i,i->", t, t) * 0.5 + contract("i,i->", t, b),
        (n,),
        (n, n),
        (n,),
    )
    b = rng.normal(size=n)
    fp = ta.FixedPoint(res, obj)
    t = ta.solve_linear_residual(res, A, b, tol=1e-13)
    assert np.allclose(A @ t + b, 0, atol=1e-11)
    val, (gA, gb), lam = fp.gradient(t, A, b, tol=1e-13)

    def L(Av, bv):
        tv = -np.linalg.solve(Av, bv)
        return 0.5 * tv @ tv + tv @ bv

    h = 1e-6
    fd_b = np.array([(L(A, b + h * e) - L(A, b - h * e)) / (2 * h) for e in np.eye(n)])
    assert np.max(np.abs(gb - fd_b)) < 1e-8
    fd_A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            E = np.zeros((n, n))
            E[i, j] = h
            fd_A[i, j] = (L(A + E, b) - L(A - E, b)) / (2 * h)
    assert np.max(np.abs(gA - fd_A)) < 1e-7
    assert np.isclose(val, L(A, b), rtol=1e-11)


def test_fixed_point_nonsymmetric_normal_equations():
    """A non-symmetric Jacobian: the normal-equation path agrees with FD."""
    rng = np.random.default_rng(5)
    n = 4
    A = rng.normal(size=(n, n)) + 4 * np.eye(n)
    b = rng.normal(size=n)
    res = Program.trace(
        lambda t, A, b: contract("ij,j->i", A, t) - b, (n,), (n, n), (n,)
    )
    obj = Program.trace(
        lambda t, A, b: contract("i,i->", t, t) + contract("i,i->", t, b),
        (n,),
        (n, n),
        (n,),
    )
    fp = ta.FixedPoint(res, obj, symmetric=False)
    t = np.linalg.solve(A, b)
    _, (gA, gb), _ = fp.gradient(t, A, b, tol=1e-13, max_iter=500)

    def L(Av, bv):
        tv = np.linalg.solve(Av, bv)
        return tv @ tv + tv @ bv

    h = 1e-6
    fd_b = np.array([(L(A, b + h * e) - L(A, b - h * e)) / (2 * h) for e in np.eye(n)])
    assert np.max(np.abs(gb - fd_b)) < 1e-7
