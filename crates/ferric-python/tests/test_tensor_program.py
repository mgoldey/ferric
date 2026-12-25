"""`ferric.tensor_program`: compiled plans, recorded programs, batched calls.

The contract with `ferric.tensor.contract` is round-off equality (the compiled
form runs the same plan on the same engine; only the summation order of the
in-file element-wise steps and the merge order of linear combinations can
differ). Each test names what a wrong implementation would get wrong.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from types import SimpleNamespace

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")
from ferric import tensor as ft  # noqa: E402
from ferric import tensor_program as tp  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "examples" / "python"
GOLDEN = Path(__file__).parent / "data" / "program_golden.rs"


def _load(name: str):
    saved = list(sys.path)
    sys.path.insert(0, str(EXAMPLES))
    try:
        spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = saved


def close(a, b, tol=1e-11):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    scale = max(1.0, float(np.abs(b).max())) if b.size else 1.0
    assert np.abs(a - b).max() <= tol * scale if a.size else True


# --------------------------------------------------------------------------
# Compiled plans
# --------------------------------------------------------------------------

LETTERS = "abcdefg"


def _random_spec(rng):
    """A numpy.einsum spec with repeats, sums, broadcasts and scalars, plus
    the operand shapes. Letters of one operand repeat only at equal extents."""
    n_ops = int(rng.integers(1, 5))
    ext = {c: int(rng.integers(1, 5)) for c in LETTERS}
    terms, shapes = [], []
    for _ in range(n_ops):
        rank = int(rng.integers(0, 5))
        t = "".join(rng.choice(list(LETTERS), size=rank))
        terms.append(t)
        shapes.append([ext[c] for c in t])
    # a size-1 axis where the extent is larger (numpy broadcasting)
    for t, shape in zip(terms, shapes):
        for a, c in enumerate(t):
            if t.count(c) == 1 and ext[c] > 1 and rng.random() < 0.15:
                shape[a] = 1
    present = sorted(set("".join(terms)))
    if rng.random() < 0.3:
        spec = ",".join(terms)  # implicit output
    else:
        k = int(rng.integers(0, len(present) + 1))
        out = "".join(rng.permutation(present)[:k]) if present else ""
        spec = ",".join(terms) + "->" + out
    return spec, [tuple(s) for s in shapes]


def test_compiled_plan_equals_contract_on_random_specs():
    """Diagonals, traces, single-operand sums, size-1 broadcasts, 0-d operands,
    implicit outputs, 1-4 operands: the compiled plan must agree with
    `contract` (and so with numpy.einsum) on all of them."""
    rng = np.random.default_rng(20261129)
    checked = 0
    for _ in range(300):
        spec, shapes = _random_spec(rng)
        ops = [rng.standard_normal(s) for s in shapes]
        try:
            np.einsum(spec, *ops)
        except ValueError:
            continue  # a spec numpy itself rejects (e.g. conflicting extents)
        # numpy accepted it, so a Ferric failure from here on is a real failure
        want = ft.contract(spec, *ops)
        plan = tp.compile(spec, *shapes)
        got = plan(*ops)
        close(got, want)
        close(got, np.einsum(spec, *ops))
        close(plan(*ops, scale=-2.5), -2.5 * want)
        checked += 1
    assert checked > 200


def test_compiled_plan_equals_contract_with_out_scale_accumulate():
    rng = np.random.default_rng(1)
    a, b, c = (
        rng.standard_normal((4, 5)),
        rng.standard_normal((5, 6)),
        rng.standard_normal((6, 3)),
    )
    plan = tp.compile("ij,jk,kl->il", a, b, c)
    want = ft.contract("ij,jk,kl->il", a, b, c)
    out = np.zeros((4, 3))
    assert plan(a, b, c, out=out, scale=2.0) is out
    close(out, 2.0 * want)
    plan(a, b, c, out=out, accumulate=True)
    close(out, 3.0 * want)
    with pytest.raises(ValueError, match="accumulate"):
        plan(a, b, c, accumulate=True)
    with pytest.raises(ValueError, match="shape"):
        plan(a, b, c, out=np.zeros((3, 4)))
    with pytest.raises(TypeError, match="float64"):
        plan(a, b, c, out=np.zeros((4, 3), dtype=np.float32))
    # a transposed output order is written through the transpose
    t = tp.compile("ij,jk->ki", a, b)
    o2 = np.zeros((6, 4))
    t(a, b, out=o2)
    close(o2, (a @ b).T)


def test_compiled_plan_output_layout_and_scalar():
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal((3, 4)), rng.standard_normal((4, 5))
    r = tp.compile("ij,jk->ki", a, b)(a, b)
    assert r.shape == (5, 3)
    close(r, (a @ b).T)
    s = tp.compile("ij,ij->", a, a)(a, a)
    assert isinstance(s, np.float64)
    close(s, np.sum(a * a))
    assert tp.compile(",->", 2.0, 3.0)(np.float64(2.0), np.float64(3.0)) == 6.0


def test_compiled_plan_accepts_integer_and_refuses_complex():
    plan = tp.compile("ij,jk->ik", (2, 2), (2, 2))
    i = np.arange(4).reshape(2, 2)
    close(plan(i, i), i @ i)
    with pytest.raises(TypeError, match="complex"):
        plan(i * 1j, i)


def test_plan_serves_other_shapes_with_their_own_buffers():
    rng = np.random.default_rng(3)
    plan = tp.compile("ij,jk,kl->il", (2, 3), (3, 4), (4, 2))
    for n in (2, 5, 2):
        a, b, c = (
            rng.standard_normal((n, 3)),
            rng.standard_normal((3, 4)),
            rng.standard_normal((4, n)),
        )
        close(plan(a, b, c), a @ b @ c)


def test_plan_keeps_no_engine_result_and_returns_fresh_arrays():
    """A contraction's result is the engine's own allocation and is not kept
    (copying it into a persistent slot measured slower); returned arrays are
    never overwritten by a later call."""
    rng = np.random.default_rng(4)
    shapes = [(8, 9), (9, 10), (10, 11), (11, 7)]
    ops1 = [rng.standard_normal(s) for s in shapes]
    ops2 = [rng.standard_normal(s) for s in shapes]
    plan = tp.compile("ij,jk,kl,lm->im", *shapes, optimize=False)
    r1 = plan(*ops1)
    assert plan.buffer_allocs == 0 and plan.nbytes == 0
    snap = r1.copy()
    r2 = plan(*ops2)
    np.testing.assert_array_equal(r1, snap)
    close(r2, ft.contract("ij,jk,kl,lm->im", *ops2, optimize=False))


def test_program_element_wise_buffers_are_reused_across_calls():
    """The sums and scalings of a program write into buffers it keeps: the
    first call allocates them, the second reuses the same memory and allocates
    nothing; release() drops them; a changed result array is a fresh one."""
    rng = np.random.default_rng(5)

    def f(a, b, c):
        x = tp.contract("ij,jk->ik", a, b)
        y = tp.contract("ij,jk->ik", a, c)
        z = (x + y) * 2.0 - x.T.T * 0.5  # a lin chain: merged, one kept buffer
        w = z.reshape(-1) * z.reshape(-1)  # a second, an element-wise product
        return tp.contract("i,i->", w, w)

    shapes = [(6, 7), (7, 8), (7, 8)]
    prog = tp.Program.trace(f, *shapes)
    ops = [rng.standard_normal(s) for s in shapes]
    assert prog.buffer_allocs == 0
    r1 = prog(*ops)
    n, ptrs = prog.buffer_allocs, prog.buffer_ptrs()
    assert n >= 1 and any(ptrs) and prog.nbytes > 0
    r2 = prog(*ops)
    assert prog.buffer_allocs == n
    assert prog.buffer_ptrs() == ptrs
    assert r1 == r2
    ops2 = [rng.standard_normal(s) for s in shapes]
    prog(*ops2)
    assert prog.buffer_allocs == n and prog.buffer_ptrs() == ptrs
    prog.release()
    assert prog.nbytes == 0
    prog(*ops)
    assert prog.buffer_allocs == 2 * n


# --------------------------------------------------------------------------
# Programs
# --------------------------------------------------------------------------


def _factor(rng, naux=7, no=3, nv=5):
    return (
        rng.standard_normal((naux, no, no)),
        rng.standard_normal((naux, nv, nv)),
        rng.standard_normal((naux, no, nv)),
        no,
        nv,
    )


@pytest.mark.parametrize("rings", [True, False])
@pytest.mark.parametrize("quad", [True, False])
def test_program_traces_the_ccd_port_residual(rings, quad):
    """The CCD port's own ``linear`` / ``quadratic`` (written with
    ``ferric.tensor_program.contract``, which is ``ferric.tensor.contract`` on
    arrays) traced into one Program: equal to the eager residual."""
    ccd = _load("ccd_from_blocks")
    rng = np.random.default_rng(6)
    oo, vv, ov, no, nv = _factor(rng)
    g = rng.standard_normal((no, nv, no, nv))
    gt = np.ascontiguousarray(g.transpose(0, 2, 1, 3))
    t = rng.standard_normal((no, no, nv, nv))

    def residual(oo, vv, ov, g, gt, t):
        r = gt + ccd.linear(SimpleNamespace(oo=oo, vv=vv, ov=ov), t, rings)
        return r + ccd.quadratic(g, t) if quad else r

    shapes = [x.shape for x in (oo, vv, ov, g, gt, t)]
    prog = tp.Program.trace(residual, *shapes, name="residual")
    r = prog(oo, vv, ov, g, gt, t)
    close(r, residual(oo, vv, ov, g, gt, t))
    # by default every recorded operation keeps its boundary (no reassociation)
    assert prog.n_ops == prog.raw_ops
    # opting in folds the scalar factors and chains the sums: fewer native ops
    # than the trace recorded, and independent contractions share a level
    prog = tp.Program.trace(residual, *shapes, name="residual", reassociate=True)
    r = prog(oo, vv, ov, g, gt, t)
    close(r, residual(oo, vv, ov, g, gt, t))
    assert prog.n_ops < prog.raw_ops
    assert max(len(level) for level in prog.levels) > 1
    np.testing.assert_array_equal(r, prog(oo, vv, ov, g, gt, t))


def test_program_traces_the_tdhf_port_contractions():
    td = _load("tdhf_from_blocks")
    rng = np.random.default_rng(7)
    oo, vv, ov, no, nv = _factor(rng)
    for k in (1, 4):
        xs = rng.standard_normal((no, nv, k))
        prog = tp.Program.trace(
            lambda oo, vv, ov, xs: td.factor_contractions(
                SimpleNamespace(oo=oo, vv=vv, ov=ov), xs
            ),
            oo.shape,
            vv.shape,
            ov.shape,
            xs.shape,
        )
        got = prog(oo, vv, ov, xs)
        want = td.factor_contractions(SimpleNamespace(oo=oo, vv=vv, ov=ov), xs)
        assert len(got) == 3
        for a, b in zip(got, want):
            close(a, b)


class _CountingWorld:
    """A 2-rank world whose collectives change nothing (every rank holds the
    whole factor), counting the all-reduces."""

    size, rank, is_root = 2, 0, True

    def __init__(self):
        self.reduces = 0

    def allreduce_sum(self, a, identical=True):
        self.reduces += 1

    def bcast(self, a):
        pass


def test_tdhf_factor_terms_reduce_once_and_cache_the_last_block():
    td = _load("tdhf_from_blocks")
    rng = np.random.default_rng(16)
    oo, vv, ov, no, nv = _factor(rng)
    ref = SimpleNamespace(nocc=no, nvir=nv)
    f = SimpleNamespace(oo=oo, vv=vv, ov=ov)
    x = rng.standard_normal((no * nv, 3))
    world = _CountingWorld()
    terms = td.factor_terms(f, ref, world)
    got = terms(x)
    assert world.reduces == 1
    assert terms(x) is got and world.reduces == 1  # A+B then A-B: one build
    for a, b in zip(got, td.factor_terms(f, ref)(x)):
        close(a, b)


def test_program_supports_the_ops_the_ports_use():
    rng = np.random.default_rng(9)
    a, b = rng.standard_normal((3, 4)), rng.standard_normal((3, 4))
    e = rng.standard_normal(3)

    def f(a_, b_, e_):
        x = a_ + b_ - a_ * 0.5
        y = -x.T / 4.0
        z = a_ * b_ + a_ / (b_ + b_)
        w = e_.reshape(3, 1) - b_ + e_.reshape(-1, 1)
        return y, z, w.reshape(2, 6), tp.contract("ij,ij->", x, b_)

    prog = tp.Program.trace(f, a.shape, b.shape, e.shape)
    y, z, w, s = prog(a, b, e)
    x = a + b - a * 0.5
    close(y, -x.T / 4.0)
    close(z, a * b + a / (b + b))
    close(w, (e.reshape(3, 1) - b + e.reshape(-1, 1)).reshape(2, 6))
    close(s, np.sum(x * b))


def test_program_refuses_what_it_cannot_record():
    shape = (3, 3)

    def trace(fn):
        return tp.Program.trace(fn, shape, shape)

    for fn, match in [
        (lambda a, b: a[0], "indexing"),
        (lambda a, b: a + 1.0, "with a float"),
        (lambda a, b: 1.0 - a, "constant"),
        (lambda a, b: 1.0 / a, "constant"),
        (lambda a, b: a + np.ones(shape), "with a ndarray"),
        (lambda a, b: np.sin(a), "numpy.sin"),
        (lambda a, b: a.sum(), r"\.sum"),
        (lambda a, b: np.asarray(a), "numpy array"),
        (lambda a, b: float(a), "float"),
        (lambda a, b: tp.contract("ij,ij->ij", a, np.ones(shape)), "array operand"),
        (lambda a, b: tp.contract("ii->i", a), "diagonal"),
        (lambda a, b: tp.contract("ij->", a), "single-operand sum"),
        (lambda a, b: a.reshape(5, 5), "cannot reshape"),
        (lambda a, b: a.transpose(0, 0), "permutation"),
        (lambda a, b: a * np.ones(shape), "with a ndarray"),
        (lambda a, b: 3.0, "return"),
        (lambda a, b: (a, 2.0), "return"),
        (lambda a, b: a + b.reshape(9, 1), "broadcast"),
    ]:
        with pytest.raises(tp.ProgramError, match=match):
            trace(fn)
    assert issubclass(tp.ProgramError, TypeError)


def test_program_checks_call_arguments():
    prog = tp.Program.trace(lambda a, b: tp.contract("ij,jk->ik", a, b), (2, 3), (3, 4))
    with pytest.raises(ValueError, match="shapes"):
        prog(np.ones((2, 3)), np.ones((4, 4)))
    with pytest.raises(ValueError, match="accumulate"):
        prog(np.ones((2, 3)), np.ones((3, 4)), accumulate=True)
    out = np.zeros((2, 4))
    assert prog(np.ones((2, 3)), np.ones((3, 4)), out=out) is out
    np.testing.assert_allclose(out, 3.0)
    prog(np.ones((2, 3)), np.ones((3, 4)), out=out, accumulate=True)
    np.testing.assert_allclose(out, 6.0)


def test_contract_on_arrays_is_ferric_tensor_contract():
    a, b = np.random.default_rng(10).standard_normal((2, 3, 4)), np.ones((4, 3))
    np.testing.assert_array_equal(
        tp.contract("ijk,kj->i", a, b), ft.contract("ijk,kj->i", a, b)
    )


def test_ferric_tensor_reexports_the_compiled_forms():
    assert ft.compile is tp.compile
    assert ft.Program is tp.Program
    assert ft.contract_many is tp.contract_many


# --------------------------------------------------------------------------
# Batched calls
# --------------------------------------------------------------------------


def test_contract_many_equals_a_loop():
    rng = np.random.default_rng(11)
    items = [
        (rng.standard_normal((5, 4, 3)), rng.standard_normal((5, 6, 2)))
        for _ in range(9)
    ] + [
        (rng.standard_normal((5, 2, 3)), rng.standard_normal((5, 3, 2)))
    ]  # other shapes
    got = tp.contract_many("Pia,Pjb->iajb", items)
    assert len(got) == len(items)
    for g, it in zip(got, items):
        close(g, ft.contract("Pia,Pjb->iajb", *it))
    got = tp.contract_many("Pia,Pjb->iajb", items, scale=0.5)
    close(got[3], 0.5 * ft.contract("Pia,Pjb->iajb", *items[3]))
    assert tp.contract_many("ij,jk->ik", []) == []


def test_contract_many_with_preprocessing_and_scalars():
    rng = np.random.default_rng(12)
    items = [
        (rng.standard_normal((3, 3)), rng.standard_normal((3, 4)), np.float64(k + 1.5))
        for k in range(5)
    ]
    spec = "ii,jk,->jk"  # a trace, a matrix and a 0-d factor
    got = tp.contract_many(spec, items)
    for g, it in zip(got, items):
        close(g, ft.contract(spec, *it))
    scalars = tp.contract_many("ij,ij->", [(a, a) for a, _, _ in items])
    assert all(isinstance(s, np.float64) for s in scalars)


def test_program_map_equals_a_loop_and_groups():
    rng = np.random.default_rng(13)
    prog = tp.Program.trace(
        lambda a, b: (tp.contract("ij,jk->ik", a, b), tp.contract("ij,ij->", a, a)),
        (4, 5),
        (5, 3),
    )
    items = [
        (rng.standard_normal((4, 5)), rng.standard_normal((5, 3))) for _ in range(7)
    ]
    for group in (None, 1, 3):
        got = prog.map(items, group=group)
        for (m, s), it in zip(got, items):
            close(m, it[0] @ it[1])
            close(s, np.sum(it[0] ** 2))
    assert prog.map([]) == []
    # throwaway buffers: the program's own are untouched
    assert prog.buffer_allocs == 0


# --------------------------------------------------------------------------
# Graduation to Rust
# --------------------------------------------------------------------------


def _small_program():
    def f(oo, ov, t):
        r = tp.contract("Pki,Pjc,kjcb->ib", oo, ov, t)
        s = 2.0 * tp.contract("Pia,Pjb->iajb", ov, ov)
        q = r.reshape(4, 2) - 0.5 * r.T
        return tp.contract("iajb,iajb->", s, s), q

    return tp.Program.trace(f, (3, 2, 2), (3, 2, 4), (2, 2, 4, 4), name="small")


def test_to_rust_matches_the_golden_file():
    """The emitted source is a reviewed artifact: change it on purpose. The
    golden file is also what `test_emitted_rust_compiles_and_matches` builds."""
    text = _small_program().to_rust("small_program")
    if not GOLDEN.exists():  # pragma: no cover - first generation
        GOLDEN.write_text(text)
    assert text == GOLDEN.read_text()
    assert 'einsum!("' in text and "pub fn small_program(" in text


def test_to_rust_refuses_numpy_engine_steps():
    # batch indices in a different order in the two operands stay on numpy
    prog = tp.Program.trace(
        lambda a, b: tp.contract("ijab,jiab->ij", a, b), (2, 3, 4, 5), (3, 2, 4, 5)
    )
    with pytest.raises(tp.ProgramError, match="GEMM"):
        prog.to_rust()


def _rust_expected():
    """The small program's outputs on the inputs the Rust test builds."""
    prog = _small_program()
    ins = [_rust_input(s, k) for k, s in enumerate(prog.input_shapes)]
    return prog, ins, prog(*ins)


def _rust_input(shape, k):
    n = int(np.prod(shape))
    return (np.sin(np.arange(n) * 0.7 + k) + 0.1 * k).reshape(shape)


def _rust_main(prog, expected) -> str:
    """A main() building the same inputs as `_rust_input` and printing outputs."""
    lines = ["fn main() {"]
    for k, s in enumerate(prog.input_shapes):
        n = int(np.prod(s))
        lines.append(
            f"    let x{k} = ArrayD::from_shape_vec(IxDyn(&{list(s)}), (0..{n}).map(|i| "
            f"(i as f64 * 0.7 + {k}.0).sin() + 0.1 * {k}.0).collect()).unwrap();"
        )
    args = ", ".join(f"&x{k}" for k in range(len(prog.input_shapes)))
    lines.append(f"    let (s, q) = small_program({args});")
    lines.append('    println!("{:.15e}", s);')
    lines.append('    for v in q.iter() { println!("{:.15e}", v); }')
    lines.append("}")
    return "\n".join(lines)


def test_emitted_rust_compiles_and_matches(tmp_path):
    """Compile the golden source in a scratch crate against the workspace's own
    ferric-tensors and run it: the numbers must equal the Python program's.

    This builds a crate (a minute on a cold target dir), so it runs only when
    cargo is present and FERRIC_TEST_EMITTED_RUST=1; the golden-file test above
    always runs. CI sets the variable.
    """
    import os
    import re
    import shutil
    import subprocess

    if os.environ.get("FERRIC_TEST_EMITTED_RUST") != "1" or not shutil.which("cargo"):
        pytest.skip(
            "set FERRIC_TEST_EMITTED_RUST=1 (and have cargo) to build the emitted Rust"
        )
    prog, _, (s, q) = _rust_expected()
    crate = tmp_path / "emitted"
    (crate / "src").mkdir(parents=True)
    tensors = ROOT / "crates" / "ferric-tensors"
    # The emitted code passes its arrays to ferric-tensors, so both must use
    # one ndarray: the workspace's.
    ndarray = re.search(
        r'^ndarray = "([^"]+)"$', (ROOT / "Cargo.toml").read_text(), re.M
    ).group(1)
    (crate / "Cargo.toml").write_text(
        '[package]\nname = "emitted"\nversion = "0.0.0"\nedition = "2021"\n\n'
        f'[dependencies]\nferric-tensors = {{ path = "{tensors}" }}\nndarray = "{ndarray}"\n\n'
        "[workspace]\n"
    )
    (crate / "src" / "main.rs").write_text(
        GOLDEN.read_text() + "\n" + _rust_main(prog, (s, q))
    )
    env = dict(os.environ)
    env.setdefault("CARGO_TARGET_DIR", str(tmp_path / "target"))
    run = subprocess.run(
        [
            "cargo",
            "run",
            "--release",
            "--quiet",
            "--manifest-path",
            str(crate / "Cargo.toml"),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=1800,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    nums = [float(x) for x in run.stdout.split()]
    assert abs(nums[0] - s) <= 1e-10 * max(1.0, abs(s))
    np.testing.assert_allclose(nums[1:], np.asarray(q).ravel(), rtol=1e-10, atol=1e-10)


# --------------------------------------------------------------------------
# The one coupling to tensor.py
# --------------------------------------------------------------------------


def _interpret(lw, arrays, scale=1.0):
    """Run a `Lowered` with numpy alone, the way its docstring says to."""
    pre = []
    for a, (diag, squeeze, sum_axes) in zip(arrays, lw.pre):
        if diag is not None:
            a = np.lib.stride_tricks.as_strided(
                a,
                tuple(a.shape[g[0]] for g in diag),
                tuple(sum(a.strides[x] for x in g) for g in diag),
            )
        if squeeze:
            a = np.squeeze(a, axis=squeeze)
        if sum_axes:
            a = a.sum(axis=sum_axes)
        pre.append(a)
    for k in lw.scalars:
        scale *= float(pre[k])
    cur = [pre[k] for k in lw.live]
    if not cur:
        return np.asarray(scale)
    for (i, j), left, spec, engine, flops, is_final in lw.steps:
        assert engine in ("ferric", "numpy") and flops >= 0
        a, b = cur[left], cur[j if left == i else i]
        r = np.einsum(spec, a, b)
        del cur[j], cur[i]
        cur.append(r * scale if is_final else r)
    r = cur[0]
    if not lw.steps:
        r = r * scale
    return r if lw.transpose is None else r.transpose(lw.transpose)


def test_lowered_contract():
    """`ferric.tensor._lowered` is what tensor_program reads and nothing else
    of tensor.py. Interpreting its plain data with numpy must give
    numpy.einsum on random specs: this pins the meaning of pre / scalars /
    live / steps (pair, left, spec, engine, flops, is_final) / transpose that
    the executor behind `contract` must keep providing."""
    lw = ft._lowered("ij,jk,kl->li", [(2, 3), (3, 4), (4, 5)])
    assert isinstance(lw, ft.Lowered)
    assert lw.live == (0, 1, 2) and lw.scalars == () and len(lw.steps) == 2
    assert [s[5] for s in lw.steps] == [False, True]
    assert all(len(s) == 6 for s in lw.steps)
    assert lw.pre == ((None, (), ()),) * 3
    diag = ft._lowered("ii,ij->j", [(3, 3), (3, 2)])
    assert diag.pre[0][0] == ((0, 1),)
    assert ft._lowered(",ij->ij", [(), (2, 2)]).scalars == (0,)
    assert ft._lowered("ij,jk->k", [(2, 3), (3, 4)]).pre[0][2] != ()  # sums i first
    rng = np.random.default_rng(99)
    n = 0
    for _ in range(200):
        spec, shapes = _random_spec(rng)
        ops = [rng.standard_normal(s) for s in shapes]
        try:
            want = np.einsum(spec, *ops)
        except ValueError:
            continue  # a spec numpy itself rejects
        lw = ft._lowered(spec, shapes)
        close(_interpret(lw, ops, 1.5), 1.5 * want)
        n += 1
    assert n > 120


# --------------------------------------------------------------------------
# Review findings (PR 727): one regression test per finding
# --------------------------------------------------------------------------


def test_trace_keeps_operation_boundaries_unless_asked_to_reassociate():
    """`c * (a + b)` rounds as written by default; folding it into
    `c*a + c*b` is opt-in (it changes the floating-point result)."""
    rng = np.random.default_rng(11)
    a, b = rng.standard_normal(4000), rng.standard_normal(4000)
    want = 0.1 * (a + b)
    assert not np.array_equal(0.1 * a + 0.1 * b, want)  # the fold would show
    f = lambda x, y: 0.1 * (x + y)  # noqa: E731
    prog = tp.Program.trace(f, a.shape, b.shape)
    assert prog.n_ops == prog.raw_ops
    np.testing.assert_array_equal(prog(a, b), want)
    folded = tp.Program.trace(f, a.shape, b.shape, reassociate=True)
    assert folded.n_ops < folded.raw_ops
    close(folded(a, b), want)


def test_trace_rejects_an_output_from_another_trace():
    leaked = []
    tp.Program.trace(lambda x: leaked.append(x) or x * 1.0, (2,))
    with pytest.raises(tp.ProgramError, match="another trace"):
        tp.Program.trace(lambda x: leaked[0], (2,))
    with pytest.raises(tp.ProgramError, match="another trace"):
        tp.Program.trace(lambda x: (x * 1.0, leaked[0]), (2,))


def test_map_group_is_validated_and_consumes_incrementally():
    prog = tp.Program.trace(lambda x: x * 2.0, (3,))
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValueError, match="group"):
            prog.map([(np.ones(3),)], group=bad)

    pulled = []

    def gen():
        for k in range(7):
            pulled.append(k)
            yield (np.full(3, float(k)),)

    class Spy:
        """Records how many items had been pulled at each native call."""

        def __init__(self, native):
            self.native, self.calls = native, []

        def run_many(self, batch, scale):
            self.calls.append((len(batch), len(pulled)))
            return self.native.run_many(batch, scale)

    spy = prog._native = Spy(prog._native)
    got = prog.map(gen(), group=3)
    assert [g[0] for g in got] == [2.0 * k for k in range(7)]
    assert spy.calls == [(3, 3), (3, 6), (1, 7)]


def test_emitted_broadcast_helper_takes_the_other_extent_when_one_is_1():
    text = _small_program().to_rust("small_program")
    assert "x.max(y)" not in text
    assert "if x == 1 { y } else { x }" in text  # (1, 0) -> 0 and (0, 1) -> 0


def test_to_rust_names_are_valid_rust_identifiers():
    prog = tp.Program.trace(lambda x: x * 2.0, (2,))  # name is "<lambda>"
    assert "pub fn program(" in prog.to_rust()
    assert "pub fn my_prog(" in prog.to_rust("my-prog")
    hyphen = tp.Program.trace(lambda x: x * 2.0, (2,), name="my-prog")
    assert "pub fn my_prog(" in hyphen.to_rust()
    odd = tp.Program.trace(lambda x: x * 2.0, (2,), name="fn")
    assert "pub fn program(" in odd.to_rust()
    for bad in ("fn", "1a", "a b", "", "_", "<lambda>", "einsum", "__lin", "né"):
        with pytest.raises(ValueError, match="Rust function name"):
            prog.to_rust(bad)


def test_to_rust_coefficients_are_valid_rust_at_every_site():
    inf, nan = float("inf"), float("nan")

    def f(a, b):
        r = tp.contract("ij,jk->ik", a, b, scale=inf)  # a GEMM scale
        return r * -inf + a * nan, (a * b) * 0.25  # lin terms, element-wise

    text = tp.Program.trace(f, (2, 2), (2, 2), name="f").to_rust("f")
    assert "f64::INFINITY" in text and "f64::NEG_INFINITY" in text
    assert "f64::NAN" in text
    for token in ("inf_f64", "nan_f64", "-inf", "inf)"):
        assert token not in text.replace("f64::INFINITY", "").replace(
            "f64::NEG_INFINITY", ""
        ), token
    assert "-0.5_f64" in tp.Program.trace(lambda x: x * -0.5, (2,)).to_rust("g")


def test_to_rust_scales_an_empty_contraction_like_the_engine():
    """engine_binary applies the scale to an EMPTY result (0 * inf = NaN) and
    folds it into a non-empty contraction once."""

    def f(a, b):
        return tp.contract("ij,jk->ik", a, b, scale=2.5)

    empty = tp.Program.trace(f, (2, 0), (0, 3), name="f").to_rust("f")
    assert 'einsum!("ij,jk->ik", x0, x1);' in empty
    assert "mapv_inplace(|x| x * 2.5_f64)" in empty
    full = tp.Program.trace(f, (2, 4), (4, 3), name="f").to_rust("f")
    assert "x1, 2.5_f64);" in full and "mapv_inplace" not in full


def test_contract_many_reads_nested_lists_as_operands():
    got = tp.contract_many("i,i->", [([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])] * 2)
    assert [float(g) for g in got] == [32.0, 32.0]
    got = tp.contract_many("ij,j->i", [([[1, 2], [3, 4]], [1, 1])])
    close(got[0], [3.0, 7.0])


@pytest.mark.parametrize("first", ["tensor_program", "tensor"])
def test_import_order_does_not_matter(first):
    import subprocess

    code = (
        f"import ferric.{first}\n"
        "import ferric.tensor as t, ferric.tensor_program as p\n"
        "assert t.Plan is p.Plan and t.Program is p.Program\n"
        "assert t.compile is p.compile and t.contract_many is p.contract_many\n"
        "from ferric.tensor import Plan, Program, compile, contract_many\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert run.returncode == 0, run.stderr[-2000:]


def test_run_out_that_aliases_an_input_or_is_read_only_is_a_python_error():
    rng = np.random.default_rng(5)
    a, b = rng.standard_normal((3, 3)), rng.standard_normal((3, 3))
    want = a @ b
    plan = tp.compile("ij,jk->ik", a, b)
    r = plan(a, b, out=a)  # reads and writes one array: a normal result
    assert r is a
    close(a, want)
    ro = np.zeros((3, 3))
    ro.flags.writeable = False
    with pytest.raises(ValueError, match="writ"):
        plan(rng.standard_normal((3, 3)), b, out=ro)


def test_a_bad_destination_leaves_every_output_untouched():
    prog = tp.Program.trace(lambda x: (x * 2.0, x.reshape(-1) * 3.0), (2, 3))
    x = np.ones((2, 3))
    o1, o2 = np.zeros((2, 3)), np.zeros(5)
    with pytest.raises(ValueError, match="shape"):
        prog(x, out=(o1, o2))
    assert not o1.any() and not o2.any()
    o2 = np.zeros(6)
    prog(x, out=(o1, o2))
    close(o1, 2 * x)
    close(o2, np.full(6, 3.0))


def test_native_naive_step_with_an_empty_output_skips_the_offset_table():
    """The planner routes empty problems to the engine, but the native op
    itself must not fail on a huge summed extent when nothing is computed."""
    from ferric.ferric import _NativeProgram

    shape = [0, 9000, 9000]  # 81e6 summed offsets > the loop's cap, 0 outputs
    native = _NativeProgram(
        2,
        [shape, shape],
        [("bin", [(0, []), (1, [])], [1.0], "zab,zab->z", True, False, 0.0)],
        [(2, [])],
    )
    a = np.empty(shape)
    (r,) = native.run([a, a], [], False, 1.0)
    assert r.shape == (0,)
