"""Reverse- and forward-mode differentiation ON a recorded tensor program.

``ferric.tensor_program.Program`` records contractions, linear combinations,
element-wise products/quotients and views as an op list. This module turns that
op list into a NEW ``Program`` that computes derivatives, so the derivative of
any method written as a traced tensor program is itself a program: it runs
through the same native executor and emits through the same ``to_rust``.

* ``vjp(program, wrt=None, primal=False)`` -> ``Adjoint``: inputs are the
  program's inputs followed by one cotangent per output; the result is the
  gradient of ``sum_j <ct_j, out_j>`` with respect to the inputs in ``wrt``
  (all by default). The forward ops and the reverse ops live in ONE program, so
  forward intermediates are shared (they are the tape).
* ``jvp(program, wrt=None)`` -> ``Adjoint``: inputs are the program's inputs
  followed by one tangent per ``wrt`` input; the result is the tangents of the
  outputs. Exact forward mode; the dot-product test pairs it with ``vjp``.
* ``FixedPoint(residual, objective)``: implicit differentiation of a quantity
  that depends on inputs ``x`` through amplitudes ``t`` with ``R(t, x) = 0``.
  The adjoint solves ``(dR/dt)^T lam = -dL/dt`` (the Lambda / Z-vector
  equations) with ``ferric.solvers.solve_linear``, every matrix-vector product
  being a VJP program; nothing is unrolled and no equation is derived by hand.
* ``flops``, ``peak_words`` and ``tape_words``: cost and memory read off the op
  list (no timing).

The ops differentiated are exactly the ones a ``Program`` records: pairwise
contractions (as the engine lowered them: repeated/diagonal indices, traces and
single-operand sums are not recordable in a ``Program`` at all), linear
combinations with numpy broadcasting, element-wise ``*`` and ``/``, transposes
and reshapes. Broadcast adjoints are sums over the broadcast axes; those are
contractions against vectors of ones, which become extra program inputs the
``Adjoint`` wrapper supplies (``Adjoint.consts``; ``to_rust`` of the bare
program takes them as trailing arguments).
"""

from __future__ import annotations

import math
import string
from dataclasses import dataclass

import numpy as np

from . import tensor_program as _tp
from .tensor_program import Program, ProgramError, Sym, _lin, _Op, _Ref

__all__ = [
    "Adjoint",
    "FixedPoint",
    "flops",
    "jvp",
    "peak_words",
    "solve_linear_residual",
    "tape_words",
    "vjp",
]


# --------------------------------------------------------------------------
# Small helpers over traced tensors
# --------------------------------------------------------------------------


def _bld(*syms):
    for s in syms:
        if isinstance(s, Sym):
            return s._b
    raise ProgramError("no traced tensor among the operands")


def _linear(terms) -> Sym:
    """One recorded linear-combination op over ``[(Sym, coef), ...]``."""
    terms = [(s, float(c)) for s, c in terms]
    return Sym(terms[0][0]._b, _lin(terms[0][0]._b, [(s._ref, c) for s, c in terms]))


def _ewop(kind: str, a: Sym, b: Sym, coef: float = 1.0) -> Sym:
    shape = _tp._broadcast(a.shape, b.shape)
    ref = a._b.add(
        _Op(kind, [a._ref, b._ref], [float(coef)], shape, flops=float(math.prod(shape)))
    )
    return Sym(a._b, ref)


def _apply_steps(x: Sym, steps) -> Sym:
    for kind, v in steps:
        x = x.transpose(v) if kind == "p" else x.reshape(v)
    return x


def _invert_steps(g: Sym, base_shape: tuple, steps) -> Sym:
    """Pull a cotangent of a viewed value back to the viewed value's base."""
    shapes = [tuple(base_shape)]
    for kind, v in steps:
        if kind == "p":
            shapes.append(tuple(shapes[-1][a] for a in v))
        else:
            shapes.append(tuple(v))
    for k in range(len(steps) - 1, -1, -1):
        kind, v = steps[k]
        if kind == "p":
            g = g.transpose(tuple(int(i) for i in np.argsort(v)))
        else:
            g = g.reshape(shapes[k])
    return g


def _bin_adjoint(g: Sym, out: str, other: Sym, ot: str, tgt: str, c: float) -> Sym:
    """``contract(out,ot->tgt, g, other, scale=c)``; a scalar side (which a
    Program cannot contract) is an element-wise product after a transpose."""
    if out and ot:
        return _tp.contract(f"{out},{ot}->{tgt}", g, other, scale=c)
    x, lx = (other, ot) if out == "" else (g, out)
    s = g if out == "" else other
    if sorted(lx) != sorted(tgt):
        raise ProgramError(
            f"cannot differentiate a contraction with a scalar side ({out!r},{ot!r}->{tgt!r})"
        )
    if lx != tgt:
        x = x.transpose(tuple(lx.index(ch) for ch in tgt))
    return _ewop("mul", s, x, c)


def _sum_axes(out_shape: tuple, in_shape: tuple) -> list:
    """Axes of ``out_shape`` a numpy-broadcast ``in_shape`` was stretched over."""
    pad = len(out_shape) - len(in_shape)
    return [
        k
        for k in range(len(out_shape))
        if k < pad or (in_shape[k - pad] == 1 and out_shape[k] != 1)
    ]


def _ones_needed(prog: Program) -> list:
    """Lengths of the all-ones vectors the reverse pass of ``prog`` contracts
    with (the sums over broadcast axes), sorted."""
    need = set()
    for op in prog._ops:
        if op.kind == "bin":
            continue
        for r in op.operands:
            if r.shape != op.shape:
                for k in _sum_axes(op.shape, r.shape):
                    need.add(op.shape[k])
    return sorted(need)


def _sum_to(g: Sym, shape: tuple, ones: dict) -> Sym:
    """Sum ``g`` over the axes numpy broadcast ``shape`` to ``g.shape``."""
    if g.shape == shape:
        return g
    axes = _sum_axes(g.shape, shape)
    letters = string.ascii_letters[: g.ndim]
    keep = "".join(letters[k] for k in range(g.ndim) if k not in axes)
    spec = letters + "".join("," + letters[k] for k in axes) + "->" + keep
    r = _tp.contract(spec, g, *[ones[g.shape[k]] for k in axes])
    return r.reshape(shape) if r.shape != shape else r


# --------------------------------------------------------------------------
# The wrapper a derivative program is returned in
# --------------------------------------------------------------------------


@dataclass
class Adjoint:
    """A derivative ``Program`` plus the constant ones it needs.

    ``program`` has inputs ``[*primal inputs, *seeds, *consts]``; calling the
    ``Adjoint`` takes ``(*primal inputs, *seeds)`` and appends the constants.
    ``seeds`` are cotangents (``vjp``) or tangents (``jvp``).
    """

    program: Program
    kind: str  # "vjp" | "jvp"
    n_primal: int
    wrt: tuple
    consts: tuple
    primal: bool = False

    def __call__(self, *args):
        return self.program(*args, *self.consts)

    @property
    def n_ops(self) -> int:
        return self.program.n_ops

    def to_rust(self, name: str | None = None) -> str:
        """Rust source of the derivative program (constants are trailing inputs)."""
        return self.program.to_rust(name)

    def __str__(self) -> str:
        return str(self.program)


# --------------------------------------------------------------------------
# Forward replay (shared by both modes)
# --------------------------------------------------------------------------


def _eval_op(op: _Op, args: list) -> Sym:
    if op.kind == "bin":
        return _tp.contract(op.spec, args[0], args[1], scale=op.coefs[0])
    if op.kind == "lin":
        return _linear(list(zip(args, op.coefs)))
    return _ewop(op.kind, args[0], args[1], op.coefs[0])


def _replay(prog: Program, ins: list) -> list:
    """Re-record every op of ``prog`` on traced ``ins``; returns all values."""
    vals = list(ins)
    for op in prog._ops:
        vals.append(
            _eval_op(op, [_apply_steps(vals[r.id], r.steps) for r in op.operands])
        )
    return vals


def _wrt_tuple(prog: Program, wrt) -> tuple:
    n = len(prog._input_shapes)
    if wrt is None:
        return tuple(range(n))
    if isinstance(wrt, int):
        wrt = (wrt,)
    wrt = tuple(int(i) for i in wrt)
    if any(not 0 <= i < n for i in wrt) or len(set(wrt)) != len(wrt):
        raise ValueError(f"wrt {wrt} is not distinct input indices of 0..{n - 1}")
    return wrt


def _consts_for(lengths) -> tuple:
    return tuple(np.ones(n) for n in lengths)


# --------------------------------------------------------------------------
# Reverse mode
# --------------------------------------------------------------------------


def vjp(prog: Program, wrt=None, *, primal: bool = False) -> Adjoint:
    """The vector-Jacobian product of ``prog`` as a new program.

    ``adj(*x, *ct)`` returns the tuple of gradients of ``sum_j <ct_j, out_j>``
    with respect to the inputs listed in ``wrt`` (a single array if ``wrt`` is
    an int); with ``primal=True`` the primal outputs come first. A gradient that
    is identically zero (the output does not depend on that input) is returned
    as zeros. Cotangent ``j`` has the shape of output ``j``.
    """
    single_wrt = isinstance(wrt, (int, np.integer))
    wrt_t = _wrt_tuple(prog, wrt)
    n_in = len(prog._input_shapes)
    m = len(prog._outs)
    lengths = _ones_needed(prog)
    shapes = (
        list(prog._input_shapes)
        + [r.shape for r in prog._outs]
        + [(n,) for n in lengths]
    )

    def build(*syms):
        xs = list(syms[:n_in])
        cts = list(syms[n_in : n_in + m])
        ones = dict(zip(lengths, syms[n_in + m :]))
        vals = _replay(prog, xs)
        acc: dict = {}

        def push(ref: _Ref, g: Sym, coef: float = 1.0):
            base = (
                prog._input_shapes[ref.id]
                if ref.id < n_in
                else prog._ops[ref.id - n_in].shape
            )
            acc.setdefault(ref.id, []).append((_invert_steps(g, base, ref.steps), coef))

        def take(i: int):
            terms = acc.pop(i, None)
            if terms is None:
                return None
            if len(terms) == 1 and terms[0][1] == 1.0:
                return terms[0][0]
            return _linear(terms)

        for r, ct in zip(prog._outs, cts):
            push(r, ct)
        for k in range(len(prog._ops) - 1, -1, -1):
            op = prog._ops[k]
            vid = n_in + k
            g = take(vid)
            if g is None:
                continue
            ops_v = [_apply_steps(vals[r.id], r.steps) for r in op.operands]
            if op.kind == "bin":
                lt, rt = op.spec.split("->")[0].split(",")
                out = op.spec.split("->")[1]
                c = op.coefs[0]
                push(op.operands[0], _bin_adjoint(g, out, ops_v[1], rt, lt, c))
                push(op.operands[1], _bin_adjoint(g, out, ops_v[0], lt, rt, c))
            elif op.kind == "lin":
                for r, c in zip(op.operands, op.coefs):
                    push(r, _sum_to(g, r.shape, ones), c)
            elif op.kind == "mul":
                c = op.coefs[0]
                push(
                    op.operands[0],
                    _sum_to(_ewop("mul", g, ops_v[1]), op.operands[0].shape, ones),
                    c,
                )
                push(
                    op.operands[1],
                    _sum_to(_ewop("mul", g, ops_v[0]), op.operands[1].shape, ones),
                    c,
                )
            else:  # div: out = c * a / b
                c = op.coefs[0]
                push(
                    op.operands[0],
                    _sum_to(_ewop("div", g, ops_v[1]), op.operands[0].shape, ones),
                    c,
                )
                t = _ewop("div", _ewop("mul", g, vals[vid]), ops_v[1])
                push(op.operands[1], _sum_to(t, op.operands[1].shape, ones), -1.0)
        grads = []
        for i in wrt_t:
            gi = take(i)
            if gi is None:
                gi = _linear([(xs[i], 0.0)])
            grads.append(gi)
        outs = (
            [_apply_steps(vals[r.id], r.steps) for r in prog._outs] if primal else []
        ) + grads
        return tuple(outs)

    traced = Program.trace(build, *shapes, name=f"{prog.name}_vjp")
    if single_wrt and not primal:
        traced._single = True
    return Adjoint(traced, "vjp", n_in, wrt_t, _consts_for(lengths), primal)


# --------------------------------------------------------------------------
# Forward mode
# --------------------------------------------------------------------------


def jvp(prog: Program, wrt=None) -> Adjoint:
    """The Jacobian-vector product of ``prog`` as a new program.

    ``adj(*x, *dx)`` takes one tangent per input in ``wrt`` (all by default)
    and returns the tangents of the outputs (a tuple, as ``prog`` returns).
    """
    wrt_t = _wrt_tuple(prog, wrt)
    n_in = len(prog._input_shapes)
    shapes = list(prog._input_shapes) + [prog._input_shapes[i] for i in wrt_t]

    def build(*syms):
        xs = list(syms[:n_in])
        tang: dict = {i: t for i, t in zip(wrt_t, syms[n_in:])}
        vals = _replay(prog, xs)

        def tview(r: _Ref):
            t = tang.get(r.id)
            return None if t is None else _apply_steps(t, r.steps)

        for k, op in enumerate(prog._ops):
            vid = n_in + k
            ops_v = [_apply_steps(vals[r.id], r.steps) for r in op.operands]
            ts = [tview(r) for r in op.operands]
            terms: list = []
            if op.kind == "bin":
                c = op.coefs[0]
                if ts[0] is not None:
                    terms.append(_tp.contract(op.spec, ts[0], ops_v[1], scale=c))
                if ts[1] is not None:
                    terms.append(_tp.contract(op.spec, ops_v[0], ts[1], scale=c))
                terms = [(t, 1.0) for t in terms]
            elif op.kind == "lin":
                terms = [(t, c) for t, c in zip(ts, op.coefs) if t is not None]
            elif op.kind == "mul":
                c = op.coefs[0]
                if ts[0] is not None:
                    terms.append((_ewop("mul", ts[0], ops_v[1]), c))
                if ts[1] is not None:
                    terms.append((_ewop("mul", ops_v[0], ts[1]), c))
            else:  # div
                c = op.coefs[0]
                if ts[0] is not None:
                    terms.append((_ewop("div", ts[0], ops_v[1]), c))
                if ts[1] is not None:
                    terms.append(
                        (_ewop("div", _ewop("mul", vals[vid], ts[1]), ops_v[1]), -1.0)
                    )
            if terms:
                tang[vid] = (
                    terms[0][0]
                    if len(terms) == 1 and terms[0][1] == 1.0
                    else _linear(terms)
                )
        outs = []
        for r in prog._outs:
            t = tview(r)
            if t is None:
                t = _linear([(_apply_steps(vals[r.id], r.steps), 0.0)])
            outs.append(t)
        return tuple(outs)

    traced = Program.trace(build, *shapes, name=f"{prog.name}_jvp")
    traced._single = prog._single
    return Adjoint(traced, "jvp", n_in, wrt_t, ())


# --------------------------------------------------------------------------
# Cost and memory, read off the op list
# --------------------------------------------------------------------------


def flops(prog) -> float:
    """Recorded floating-point work of a program: 2*m*n*k-style counts the
    engine's plan reports per contraction, one pass per element-wise op."""
    p = prog.program if isinstance(prog, Adjoint) else prog
    return float(sum(op.flops for op in p._ops))


def _ref_words(r: _Ref) -> int:
    return math.prod(r.shape)


def tape_words(prog) -> int:
    """Words (float64) of every intermediate a program produces: what a
    keep-everything tape holds if nothing is freed."""
    p = prog.program if isinstance(prog, Adjoint) else prog
    return int(sum(math.prod(op.shape) for op in p._ops))


def peak_words(prog) -> int:
    """Peak simultaneously live words when the ops run in recorded order and
    each value is freed after its last use (inputs and outputs included)."""
    p = prog.program if isinstance(prog, Adjoint) else prog
    n_in = len(p._input_shapes)
    last: dict = {}
    for k, op in enumerate(p._ops):
        for r in op.operands:
            last[r.id] = k
    for r in p._outs:
        last[r.id] = len(p._ops)
    size = {i: math.prod(s) for i, s in enumerate(p._input_shapes)}
    live = sum(size.values())
    peak = live
    for k, op in enumerate(p._ops):
        size[n_in + k] = math.prod(op.shape)
        live += size[n_in + k]
        peak = max(peak, live)
        for r in op.operands:
            if last[r.id] == k and r.id in size:
                live -= size.pop(r.id)
    return int(peak)


# --------------------------------------------------------------------------
# Implicit differentiation of a fixed point R(t, x) = 0
# --------------------------------------------------------------------------


def _one(r) -> np.ndarray:
    """The array of a one-output result (a tuple of one, or the array)."""
    return np.asarray(r[0] if isinstance(r, tuple) else r)


def solve_linear_residual(residual: Program, *x, precond=None, tol=1e-12, max_iter=200):
    """Solve ``R(t, x) = 0`` for ``t`` when ``R`` is linear in ``t`` and its
    ``t``-Jacobian is symmetric positive definite: ``t = -A^{-1} R(0, x)``,
    ``A v`` being the ``t``-tangent of the residual program (a JVP program).
    ``x`` are the residual's remaining inputs; returns ``t`` (shape of input 0).
    """
    from . import solvers

    shape = residual._input_shapes[0]
    tj = jvp(residual, wrt=0)
    zero = np.zeros(shape)
    r0 = _one(residual(zero, *x))

    def mv(v):
        cols = [
            _one(tj(zero, *x, v[:, c].reshape(shape))).reshape(-1)
            for c in range(v.shape[1])
        ]
        return np.stack(cols, axis=1)

    res = solvers.solve_linear(
        mv, -r0.reshape(-1), precond=precond, tol=tol, max_iter=max_iter
    )
    return res.x.reshape(shape)


class FixedPoint:
    """Implicit gradients of ``L(t*(x), x)`` where ``R(t*, x) = 0``.

    ``residual``: Program with inputs ``(t, *x)`` returning the residual (same
    shape as ``t``). ``objective``: Program with the same inputs returning a
    scalar. ``gradient(t, *x)`` returns ``(L, (dL/dx_1, ...), lam)`` with

        (dR/dt)^T lam = -dL/dt        (the Lambda / Z-vector equations)
        dL/dx         = dL/dx|_t + (dR/dx)^T lam

    The left-hand matrix is applied as a VJP program of the residual and
    solved by ``ferric.solvers.solve_linear`` (CG: ``(dR/dt)`` must be
    symmetric positive definite, as for Hylleraas-type amplitude equations).
    ``symmetric=False`` solves the normal equations instead, using the VJP
    program and the JVP program as the two matrix-vector products.
    """

    def __init__(
        self, residual: Program, objective: Program, *, symmetric: bool = True
    ):
        if residual._input_shapes != objective._input_shapes:
            raise ValueError("residual and objective must take the same inputs")
        if tuple(r.shape for r in residual._outs) != (residual._input_shapes[0],):
            raise ValueError("the residual must return one tensor shaped like input 0")
        if objective._outs[0].shape != () or len(objective._outs) != 1:
            raise ValueError("the objective must return one scalar")
        self.residual, self.objective, self.symmetric = residual, objective, symmetric
        self._n = len(residual._input_shapes)
        self._obj = vjp(objective, primal=True)
        self._res_all = vjp(residual)
        self._res_t = vjp(residual, wrt=0)
        self._res_fwd = jvp(residual, wrt=0) if not symmetric else None
        self.last = None

    def gradient(self, t, *x, tol: float = 1e-12, max_iter: int = 200, precond=None):
        from . import solvers

        t = np.asarray(t, dtype=float)
        shape = t.shape
        val, *g = self._obj(t, *x, 1.0)
        gt, gx = g[0], g[1:]

        def vjp_t(v):
            return _one(self._res_t(t, *x, v.reshape(shape))).reshape(-1)

        def mv(v):
            return np.stack([vjp_t(v[:, c]) for c in range(v.shape[1])], axis=1)

        rhs = -np.asarray(gt).reshape(-1)
        if self.symmetric:
            sol = solvers.solve_linear(
                mv, rhs, precond=precond, tol=tol, max_iter=max_iter
            )
        else:
            # A = J^T: A lam = rhs; normal equations A^T A lam = A^T rhs, A^T = J.
            def a_t_rhs(v):
                return _one(self._res_fwd(t, *x, v.reshape(shape))).reshape(-1)

            def mv_aat(v):
                cols = []
                for c in range(v.shape[1]):
                    av = vjp_t(v[:, c])
                    cols.append(a_t_rhs(av))
                return np.stack(cols, axis=1)

            sol = solvers.solve_linear(
                mv_aat, a_t_rhs(rhs), precond=precond, tol=tol, max_iter=max_iter
            )
        lam = sol.x.reshape(shape)
        full = self._res_all(t, *x, lam)
        gx_tot = tuple(np.asarray(a) + np.asarray(b) for a, b in zip(gx, full[1:]))
        self.last = sol
        return float(val[0] if isinstance(val, (tuple, list)) else val), gx_tot, lam
