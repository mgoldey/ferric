"""Compiled contraction plans and recorded programs: one Rust call per iteration.

``ferric.tensor.contract`` pays, per binary step, a Python -> Rust call, a fresh
result allocation and (between steps) copies and transposes. A prototype that
runs the same contractions every iteration pays that on every iteration. This
module lowers the same plans (``contract_path``'s pairwise order, the same
per-step specs and engines) to a program the Rust side runs in ONE call, with
the GIL released once and the intermediates in buffers the plan keeps between
calls.

* ``compile(spec, *shapes)`` -> ``Plan``: one contraction. ``plan(*operands,
  out=None, scale=1.0, accumulate=False)`` equals ``contract(spec, *operands,
  scale=scale)`` to round-off. A plan serves any operand shapes it is called
  with (one buffer set per distinct shape set).
* ``Program.trace(fn, *shapes)`` -> ``Program``: run ``fn`` once on placeholder
  tensors and record what it does. ``fn`` may use ``contract`` (THIS module's,
  which falls through to ``ferric.tensor.contract`` on real arrays, so the same
  function also runs eagerly), ``+``, ``-``, unary ``-``, ``*`` and ``/`` by a
  scalar, ``*`` and ``/`` between two tensors (numpy broadcasting),
  ``.transpose(...)``, ``.T`` and ``.reshape(...)``. It returns a tensor or a
  tuple of tensors. Anything else (indexing, ufuncs, ``numpy`` functions,
  constants other than Python scalars, diagonals, traces or single-operand sums
  in a spec) raises ``ProgramError``: pass arrays the function needs as
  program INPUTS. ``program(*arrays)`` replays it natively: independent ops of
  one dependency level run in parallel on rayon, dependent ones in order.
* ``contract_many(spec, operand_tuples)`` and ``Program.map(items)`` run many
  independent contractions (or programs) in one call, items in parallel, each
  with throwaway buffers: peak memory is ``threads`` items' worth.
* ``Program.to_rust(name)`` emits Rust source for the recorded program using
  the ``einsum!`` macro, to move a prototype into a Rust crate.

Buffers: the element-wise ops of a program (sums, scalings, products) write
into buffers the program keeps between calls and reuses while the shapes hold
(``buffer_allocs`` counts their allocations, ``nbytes`` is what is held,
``release()`` drops them). A contraction's result is allocated by the engine and
is dropped at the end of the call: copying it into a persistent buffer measured
slower, so a ``Plan`` (contractions only) holds none. A returned array is never
one of the kept buffers. See ``tensor_plan.rs`` for what changes when the
engine can write into a caller's buffer.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
from dataclasses import dataclass

import numpy as np

from . import tensor as _t
from .ferric import _NativeProgram

__all__ = [
    "Plan",
    "Program",
    "ProgramError",
    "Sym",
    "compile",
    "contract",
    "contract_many",
]


class ProgramError(TypeError):
    """An operation a ``Program`` cannot record (or replay)."""


# --------------------------------------------------------------------------
# References and the recorded IR
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Ref:
    """A value id plus a chain of views (axis permutation / C-order reshape)."""

    id: int
    steps: tuple
    shape: tuple

    def permuted(self, axes) -> _Ref:
        axes = tuple(int(a) for a in axes)
        if sorted(axes) != list(range(len(self.shape))):
            raise ProgramError(
                f"transpose axes {axes} are not a permutation of {len(self.shape)} axes"
            )
        if axes == tuple(range(len(axes))):
            return self
        return _Ref(
            self.id,
            self.steps + (("p", axes),),
            tuple(self.shape[a] for a in axes),
        )

    def reshaped(self, shape) -> _Ref:
        shape = tuple(int(n) for n in shape)
        size = math.prod(self.shape)
        if shape.count(-1) > 1:
            raise ProgramError("reshape: only one dimension can be -1")
        if -1 in shape:
            known = math.prod(n for n in shape if n != -1)
            if known == 0 or size % known:
                raise ProgramError(f"cannot reshape {self.shape} to {shape}")
            shape = tuple(size // known if n == -1 else n for n in shape)
        if math.prod(shape) != size:
            raise ProgramError(f"cannot reshape {self.shape} to {shape}")
        if shape == self.shape:
            return self
        return _Ref(self.id, self.steps + (("r", shape),), shape)

    def native(self):
        return (self.id, [(k, list(v)) for k, v in self.steps])


@dataclass
class _Op:
    kind: str  # "bin" | "lin" | "mul" | "div"
    operands: list
    coefs: list
    shape: tuple
    spec: str = ""
    naive: bool = False
    scaled: bool = False
    flops: float = 0.0
    dead: bool = False

    def native(self):
        return (
            self.kind,
            [r.native() for r in self.operands],
            [float(c) for c in self.coefs],
            self.spec,
            self.naive,
            self.scaled,
            float(self.flops),
        )


class _Builder:
    def __init__(self, input_shapes):
        self.input_shapes = tuple(tuple(int(n) for n in s) for s in input_shapes)
        self.n_inputs = len(self.input_shapes)
        self.ops: list[_Op] = []

    def inputs(self):
        return [_Ref(i, (), s) for i, s in enumerate(self.input_shapes)]

    def add(self, op: _Op) -> _Ref:
        self.ops.append(op)
        return _Ref(self.n_inputs + len(self.ops) - 1, (), op.shape)


def _broadcast(a: tuple, b: tuple) -> tuple:
    try:
        return tuple(np.broadcast_shapes(a, b))
    except ValueError:
        raise ProgramError(f"shapes {a} and {b} do not broadcast") from None


def _lin(b: _Builder, terms) -> _Ref:
    shape = terms[0][0].shape
    for r, _ in terms[1:]:
        shape = _broadcast(shape, r.shape)
    size = math.prod(shape)
    return b.add(
        _Op(
            "lin",
            [r for r, _ in terms],
            [c for _, c in terms],
            shape,
            flops=float(size * len(terms)),
        )
    )


def _emit_plan(
    b: _Builder, plan: _t.Lowered, refs: list, coef: float, scaled: bool
) -> _Ref:
    """Append the binary steps of ``plan`` over the live operand ``refs``."""
    cur = list(refs)
    if not plan.steps:
        r = cur[0]
        if plan.transpose is not None:
            r = r.permuted(plan.transpose)
        op = _Op("lin", [r], [coef], r.shape, scaled=scaled, flops=math.prod(r.shape))
        return b.add(op)
    for (i, j), left, step_spec, engine, flops, is_final in plan.steps:
        a = cur[left]
        c = cur[j if left == i else i]
        ins, res = step_spec.split("->")
        lt, rt = ins.split(",")
        ext = dict(zip(lt, a.shape))
        ext.update(zip(rt, c.shape))
        shape = tuple(ext[ch] for ch in res)
        op = _Op(
            "bin",
            [a, c],
            [coef if is_final else 1.0],
            shape,
            spec=step_spec,
            naive=engine == "numpy",
            scaled=scaled and is_final,
            flops=float(flops),
        )
        ref = b.add(op)
        del cur[j], cur[i]
        cur.append(ref)
    out = cur[0]
    if plan.transpose is not None:
        out = out.permuted(plan.transpose)
    return out


def _simplify(n_in: int, ops: list, outs: list, reassociate: bool = False):
    """Drop copies and dead ops; with ``reassociate``, also fold scalar factors
    into GEMM scales and merge chains of linear combinations. Returns (ops,
    outs) renumbered.

    Folding changes the floating-point operation order (``c * (a + b)`` becomes
    ``c*a + c*b``, ``c * (A.B)`` becomes ``(c*A).B``), so it is off unless the
    caller opts in: by default every recorded operation keeps its boundary.
    """

    def counts():
        cnt: dict[int, int] = {}
        for op in ops:
            if not op.dead:
                for r in op.operands:
                    cnt[r.id] = cnt.get(r.id, 0) + 1
        for r in outs:
            cnt[r.id] = cnt.get(r.id, 0) + 1
        return cnt

    cnt = counts()
    outset = {r.id for r in outs}

    for op in ops:
        if not reassociate or op.kind != "lin":
            continue
        terms = list(zip(op.operands, op.coefs))
        new_ops, new_c = [], []
        while terms:
            ref, c = terms.pop(0)
            src = ref.id - n_in
            prod = ops[src] if src >= 0 else None
            single = (
                prod is not None
                and not prod.dead
                and cnt.get(ref.id) == 1
                and ref.id not in outset
            )
            if single and prod.kind == "lin" and not ref.steps and not prod.scaled:
                prod.dead = True
                terms = [
                    (r, c * pc) for r, pc in zip(prod.operands, prod.coefs)
                ] + terms
            elif single and prod.kind == "bin" and not prod.scaled:
                prod.coefs[0] *= c
                new_ops.append(ref)
                new_c.append(1.0)
            else:
                new_ops.append(ref)
                new_c.append(c)
        op.operands, op.coefs = new_ops, new_c

    # Copies: a one-term, unit-coefficient lin is its operand.
    alias: dict[int, _Ref] = {}

    def resolve(r: _Ref) -> _Ref:
        while r.id in alias:
            a = alias[r.id]
            r = _Ref(a.id, a.steps + r.steps, r.shape)
        return r

    for k, op in enumerate(ops):
        if op.dead:
            continue
        op.operands = [resolve(r) for r in op.operands]
        if (
            op.kind == "lin"
            and len(op.operands) == 1
            and op.coefs[0] == 1.0
            and not op.scaled
            and op.operands[0].shape == op.shape
        ):
            alias[n_in + k] = op.operands[0]
            op.dead = True
    outs = [resolve(r) for r in outs]

    live = set()
    for r in outs:
        live.add(r.id)
    for k in range(len(ops) - 1, -1, -1):
        if n_in + k in live and not ops[k].dead:
            for r in ops[k].operands:
                live.add(r.id)
    keep = [k for k, op in enumerate(ops) if not op.dead and n_in + k in live]
    new_id = {i: i for i in range(n_in)}
    new_id.update({n_in + k: n_in + n for n, k in enumerate(keep)})

    def renumber(r: _Ref) -> _Ref:
        return _Ref(new_id[r.id], r.steps, r.shape)

    out_ops = []
    for k in keep:
        op = ops[k]
        op.operands = [renumber(r) for r in op.operands]
        out_ops.append(op)
    return out_ops, [renumber(r) for r in outs]


# --------------------------------------------------------------------------
# Placeholder tensors
# --------------------------------------------------------------------------

_UNSUPPORTED = (
    "{what} is not an operation a ferric.tensor_program.Program can record "
    "(supported: contract, +, -, unary -, * and / by a scalar or another "
    "tensor, .transpose, .T, .reshape); pass arrays the function needs as "
    "program inputs, or call ferric.tensor.contract eagerly"
)


def _is_scalar(x) -> bool:
    return (
        isinstance(x, (int, float, np.integer, np.floating))
        and not isinstance(x, (bool, np.bool_))
    ) or (isinstance(x, np.ndarray) and x.ndim == 0 and x.dtype.kind in "iuf")


class Sym:
    """A placeholder for an array while a ``Program`` is being traced."""

    __array_priority__ = 1000.0

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # Also what `ndarray + Sym` lands in: numpy asks the Sym first.
        raise ProgramError(
            _UNSUPPORTED.format(what=f"numpy.{ufunc.__name__} on a traced tensor")
        )

    def __init__(self, builder: _Builder, ref: _Ref):
        self._b = builder
        self._ref = ref

    @property
    def shape(self) -> tuple:
        return self._ref.shape

    @property
    def ndim(self) -> int:
        return len(self._ref.shape)

    def _new(self, ref: _Ref) -> Sym:
        return Sym(self._b, ref)

    def _other(self, o) -> _Ref:
        if isinstance(o, Sym):
            if o._b is not self._b:
                raise ProgramError("tensors from two different traces were combined")
            return o._ref
        raise ProgramError(
            _UNSUPPORTED.format(
                what=f"combining a traced tensor with a {type(o).__name__}"
            )
        )

    def __add__(self, o):
        return self._new(_lin(self._b, [(self._ref, 1.0), (self._other(o), 1.0)]))

    def __sub__(self, o):
        return self._new(_lin(self._b, [(self._ref, 1.0), (self._other(o), -1.0)]))

    def __neg__(self):
        return self._new(_lin(self._b, [(self._ref, -1.0)]))

    def __mul__(self, o):
        if _is_scalar(o):
            return self._new(_lin(self._b, [(self._ref, float(o))]))
        return self._ew("mul", o)

    __rmul__ = __mul__

    def __truediv__(self, o):
        if _is_scalar(o):
            return self._new(_lin(self._b, [(self._ref, 1.0 / float(o))]))
        return self._ew("div", o)

    def _ew(self, kind: str, o) -> Sym:
        other = self._other(o)
        shape = _broadcast(self._ref.shape, other.shape)
        ref = self._b.add(
            _Op(kind, [self._ref, other], [1.0], shape, flops=float(math.prod(shape)))
        )
        return self._new(ref)

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        if not axes:
            axes = tuple(reversed(range(self.ndim)))
        return self._new(self._ref.permuted(axes))

    @property
    def T(self):
        return self.transpose()

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return self._new(self._ref.reshaped(shape))

    def _no(self, what):
        raise ProgramError(_UNSUPPORTED.format(what=what))

    def __radd__(self, o):
        self._no("adding a constant to a traced tensor")

    def __rsub__(self, o):
        self._no("subtracting a traced tensor from a constant")

    def __rtruediv__(self, o):
        self._no("dividing a constant by a traced tensor")

    def __getitem__(self, k):
        self._no("indexing")

    def __array__(self, *a, **k):
        self._no("converting to a numpy array")

    def __float__(self):
        self._no("converting to a float")

    def __bool__(self):
        self._no("a truth test")

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        self._no(f"`.{name}`")

    def __repr__(self):
        return f"Sym(shape={self.shape})"


_ACTIVE: list = []


def _record_contract(spec, operands, optimize, scale) -> Sym:
    syms = [o for o in operands if isinstance(o, Sym)]
    if len(syms) != len(operands):
        raise ProgramError(
            _UNSUPPORTED.format(what="a contraction with an array operand")
            + " (a constant array must be a program input)"
        )
    b = syms[0]._b
    if any(s._b is not b for s in syms):
        raise ProgramError("tensors from two different traces were combined")
    shapes = tuple(s.shape for s in syms)
    plan = _t._lowered(spec, shapes, _okey(optimize))
    if plan.scalars or any(any(p) for p in plan.pre):
        raise ProgramError(
            f"contraction {spec!r} needs a diagonal, trace, size-1 broadcast, "
            "single-operand sum or 0-d operand, which a Program does not record "
            "(use ferric.tensor.contract outside it)"
        )
    refs = [syms[k]._ref for k in plan.live]
    return Sym(b, _emit_plan(b, plan, refs, float(scale), False))


def contract(
    spec: str,
    *operands,
    optimize="greedy",
    scale: float = 1.0,
    out=None,
    accumulate=False,
):
    """``ferric.tensor.contract`` that also records into a ``Program`` trace.

    With real arrays this IS ``ferric.tensor.contract`` (same arguments, same
    result); with traced tensors (inside ``Program.trace``) it appends the
    contraction to the program (``out=`` is not available there).
    """
    if any(isinstance(o, Sym) for o in operands):
        if out is not None or accumulate:
            raise ProgramError("out= / accumulate= are not available inside a Program")
        return _record_contract(spec, operands, optimize, scale)
    return _t.contract(
        spec, *operands, optimize=optimize, scale=scale, out=out, accumulate=accumulate
    )


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


def _shapes_of(items) -> tuple:
    shapes = []
    for x in items:
        if hasattr(x, "shape"):
            shapes.append(tuple(int(n) for n in x.shape))
        elif isinstance(x, (tuple, list)) and all(
            isinstance(n, (int, np.integer)) for n in x
        ):
            shapes.append(tuple(int(n) for n in x))
        else:
            shapes.append(np.shape(x))
    return tuple(shapes)


def _okey(optimize):
    """A hashable form of ``optimize`` (a ``ContractionPath`` or list of pairs
    becomes a tuple of pairs)."""
    path = getattr(optimize, "path", None)
    if path is not None:
        optimize = path
    if isinstance(optimize, (list, tuple)):
        items = list(optimize)
        if items and items[0] == "einsum_path":
            items = items[1:]
        return tuple(tuple(int(x) for x in step) for step in items)
    return optimize


def _as_f64(x, k: int) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype == np.float64:
        return a
    if a.dtype.kind in "biuf":
        return a.astype(np.float64)
    raise TypeError(
        f"operand {k} has dtype {a.dtype}; ferric.tensor_program is real float64 only "
        "(bool/int/float inputs are converted)"
    )


def _apply_pre(a: np.ndarray, pre: tuple) -> np.ndarray:
    """Diagonal view, squeeze, sum: ``Lowered.pre`` for one operand."""
    diag, squeeze, sum_axes = pre
    if diag is not None:
        shape = tuple(a.shape[g[0]] for g in diag)
        strides = tuple(sum(a.strides[ax] for ax in g) for g in diag)
        a = np.lib.stride_tricks.as_strided(a, shape, strides, writeable=False)
    if squeeze:
        a = np.squeeze(a, axis=squeeze)
    if sum_axes:
        a = a.sum(axis=sum_axes)
    return a


def _f64(operands) -> list:
    arrays = []
    for k, x in enumerate(operands):
        if type(x) is np.ndarray and x.dtype == np.float64:
            arrays.append(x)
        else:
            arrays.append(_as_f64(x, k))
    return arrays


def _check_out(out):
    if not isinstance(out, np.ndarray) or out.dtype != np.float64:
        raise TypeError("out must be a float64 numpy array")


def _shape_error(got, want):
    return ValueError(
        f"operand shapes {list(got)} differ from the program's {list(want)}; "
        "trace or compile again for these shapes"
    )


class Program:
    """A recorded function of contractions, replayed natively in one call.

    Build with ``Program.trace(fn, *shapes)``. ``program(*arrays)`` returns what
    ``fn`` returned (an array, or a tuple of arrays; a 0-d result is a
    ``numpy.float64``). Input shapes are fixed by the trace.
    """

    def __init__(
        self,
        builder: _Builder,
        outs: list,
        single: bool,
        name: str,
        reassociate: bool = False,
    ):
        self._input_shapes = builder.input_shapes
        self._raw_ops = len(builder.ops)
        self._ops, self._outs = _simplify(
            builder.n_inputs, builder.ops, outs, reassociate
        )
        self._single = single
        self.name = name
        self._native = _NativeProgram(
            builder.n_inputs,
            [list(s) for s in self._input_shapes],
            [op.native() for op in self._ops],
            [r.native() for r in self._outs],
        )

    @classmethod
    def trace(
        cls, fn, *shapes, name: str | None = None, reassociate: bool = False
    ) -> Program:
        """Run ``fn`` once on placeholders of ``shapes`` and record it.

        ``shapes`` are shape tuples or arrays. See the module docstring for the
        operations ``fn`` may use. By default every recorded operation keeps its
        boundary and order, so the program rounds like ``fn`` run eagerly.
        ``reassociate=True`` lets the simplifier fold scalar factors into GEMM
        scales and merge chains of sums (fewer passes over memory, at the cost
        of a different floating-point operation order).
        """
        b = _Builder(_shapes_of(shapes))
        result = fn(*(Sym(b, r) for r in b.inputs()))
        single = isinstance(result, Sym)
        items = (
            [result]
            if single
            else list(result)
            if isinstance(result, (tuple, list))
            else None
        )
        if items is None or not items or not all(isinstance(x, Sym) for x in items):
            raise ProgramError(
                "the traced function must return a traced tensor or a tuple of "
                f"them, not {type(result).__name__}"
            )
        if any(x._b is not b for x in items):
            raise ProgramError(
                "the traced function returned a tensor from another trace"
            )
        return cls(
            b,
            [x._ref for x in items],
            single,
            name or getattr(fn, "__name__", "program"),
            reassociate,
        )

    @classmethod
    def from_contract(cls, spec: str, *shapes, optimize="greedy") -> Program:
        """The program of one ``contract(spec, ...)`` over ``shapes``."""
        return cls.trace(
            lambda *xs: contract(spec, *xs, optimize=optimize),
            *shapes,
            name="contraction",
        )

    @property
    def input_shapes(self) -> tuple:
        return self._input_shapes

    @property
    def n_ops(self) -> int:
        """Native ops after merging (``raw_ops`` is what the trace recorded)."""
        return len(self._ops)

    @property
    def raw_ops(self) -> int:
        return self._raw_ops

    @property
    def levels(self) -> list:
        """Op indices per dependency level; ops of one level run in parallel."""
        return self._native.levels()

    @property
    def buffer_allocs(self) -> int:
        return self._native.buffer_allocs

    @property
    def calls(self) -> int:
        return self._native.calls

    @property
    def nbytes(self) -> int:
        return self._native.nbytes

    def buffer_ptrs(self) -> list:
        return self._native.buffer_ptrs()

    def release(self) -> None:
        """Drop the intermediate buffers (the next call reallocates them)."""
        self._native.release()

    def _inputs(self, arrays):
        arrays = _f64(arrays)
        got = tuple(a.shape for a in arrays)
        if got != self._input_shapes:
            raise _shape_error(got, self._input_shapes)
        return arrays

    def _pack(self, values):
        values = [np.float64(v) if isinstance(v, float) else v for v in values]
        return values[0] if self._single else tuple(values)

    def __call__(self, *inputs, out=None, accumulate: bool = False):
        arrays = self._inputs(inputs)
        if out is None:
            if accumulate:
                raise ValueError("accumulate=True needs out=")
            outs = []
        else:
            outs = [out] if self._single else list(out)
            if len(outs) != len(self._outs):
                raise ValueError(f"out needs {len(self._outs)} array(s)")
            for o in outs:
                _check_out(o)
        res = self._native.run(arrays, outs, accumulate, 1.0)
        if outs:
            return out
        return self._pack(res)

    def map(self, items, group: int | None = None) -> list:
        """Run the program on each tuple of ``items``, items in parallel.

        Each item runs with its own throwaway buffers, so peak memory is about
        ``rayon threads`` items; ``group`` bounds how many items are handed to
        one native call (and so how many input tuples the caller must hold):
        with ``group`` set, ``items`` is consumed incrementally, ``group``
        tuples at a time. ``group`` is ``None`` (everything in one call) or a
        positive int.
        """
        if group is not None and (
            isinstance(group, bool)
            or not isinstance(group, (int, np.integer))
            or group < 1
        ):
            raise ValueError(f"group must be None or a positive int, not {group!r}")
        it = iter(items)
        out = []
        while True:
            chunk = list(itertools.islice(it, None if group is None else int(group)))
            if not chunk:
                return out
            batch = [self._inputs(t) for t in chunk]
            out.extend(self._pack(r) for r in self._native.run_many(batch, 1.0))
            if group is None:
                return out

    def __str__(self) -> str:
        lines = [
            f"Program {self.name}: {len(self._input_shapes)} input(s), "
            f"{self.n_ops} op(s) ({self._raw_ops} recorded)"
        ]
        for k, shape in enumerate(self._input_shapes):
            lines.append(f"  x{k}  {shape}")
        for k, op in enumerate(self._ops):
            vid = len(self._input_shapes) + k
            args = ", ".join(_fmt_ref(r, c) for r, c in zip(op.operands, _coefs(op)))
            tag = f"{op.kind} {op.spec}".strip()
            lines.append(f"  v{vid}  {tag}  ({args})  -> {op.shape}")
        lines.append("  returns " + ", ".join(_fmt_ref(r, None) for r in self._outs))
        return "\n".join(lines)

    # ---- graduation to Rust -------------------------------------------------

    def to_rust(self, name: str | None = None) -> str:
        """Rust source of a function equivalent to this program.

        The contractions are ``einsum!`` calls with the same specs the engine
        runs here; the rest is a few small helper functions emitted with it.
        Views (transposes, reshapes) are materialized as owned arrays, since
        ``einsum!`` takes arrays, not views. The function takes each input as
        ``&ArrayD<f64>`` and returns the outputs (``f64`` for a 0-d one, else
        ``ArrayD<f64>``) as a tuple, or bare for one output. The crate that
        compiles it needs ``ferric-tensors`` and ``ndarray``.
        """
        return _emit_rust(self, name)

    # ---- derivatives (see ferric.tensor_adjoint) ------------------------------

    def vjp(self, wrt=None, *, primal: bool = False):
        """Reverse-mode derivative program: ``ferric.tensor_adjoint.vjp``."""
        from . import tensor_adjoint

        return tensor_adjoint.vjp(self, wrt, primal=primal)

    def jvp(self, wrt=None):
        """Forward-mode derivative program: ``ferric.tensor_adjoint.jvp``."""
        from . import tensor_adjoint

        return tensor_adjoint.jvp(self, wrt)


def _coefs(op: _Op):
    return op.coefs if op.kind == "lin" else [None] * len(op.operands)


def _fmt_ref(r: _Ref, c) -> str:
    s = f"#{r.id}"
    for kind, v in r.steps:
        s += f".T{list(v)}" if kind == "p" else f".reshape{list(v)}"
    return s if c is None or c == 1.0 else f"{c:g}*{s}"


# --------------------------------------------------------------------------
# Rust emission
# --------------------------------------------------------------------------

_RUST_HELPERS = """\
fn __view_steps(x: &ArrayD<f64>, steps: &[(char, &[usize])]) -> ArrayD<f64> {
    let mut cur = x.clone();
    for (kind, v) in steps {
        cur = match kind {
            'p' => cur.permuted_axes(IxDyn(v)),
            _ => cur
                .as_standard_layout()
                .into_owned()
                .into_shape_with_order(IxDyn(v))
                .expect("reshape of a standard-layout array"),
        };
    }
    cur.as_standard_layout().into_owned()
}

fn __bshape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let n = a.len().max(b.len());
    (0..n)
        .map(|k| {
            let x = if k + a.len() >= n { a[k + a.len() - n] } else { 1 };
            let y = if k + b.len() >= n { b[k + b.len() - n] } else { 1 };
            if x == 1 { y } else { x }
        })
        .collect()
}

fn __lin(terms: &[(f64, &ArrayD<f64>)]) -> ArrayD<f64> {
    let mut shape = terms[0].1.shape().to_vec();
    for (_, t) in &terms[1..] {
        shape = __bshape(&shape, t.shape());
    }
    let mut out = ArrayD::<f64>::zeros(IxDyn(&shape));
    for (c, t) in terms {
        let b = t.broadcast(IxDyn(&shape)).expect("broadcastable terms");
        out.zip_mut_with(&b, |o, &x| *o += c * x);
    }
    out
}

fn __ew(a: &ArrayD<f64>, b: &ArrayD<f64>, div: bool, c: f64) -> ArrayD<f64> {
    let shape = __bshape(a.shape(), b.shape());
    let mut out = a.broadcast(IxDyn(&shape)).expect("broadcastable operands").to_owned();
    let bb = b.broadcast(IxDyn(&shape)).expect("broadcastable operands");
    out.zip_mut_with(&bb, |o, &y| *o = if div { c * (*o / y) } else { c * (*o * y) });
    out
}
"""


_RUST_KEYWORDS = frozenset(
    "as async await break const continue crate dyn else enum extern false fn for "
    "if impl in let loop match mod move mut pub ref return self Self static struct "
    "super trait true type unsafe use where while abstract become box do final gen "
    "macro override priv try typeof unsized virtual yield".split()
)
# Names the emitted file already defines or imports.
_RUST_TAKEN = frozenset({"einsum", "ArrayD", "IxDyn", "main"})
_RUST_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def _rust_fn_name(name: str | None, default: str) -> str:
    """A valid Rust function name. An explicit ``name`` must already be one
    (``-`` is read as ``_``); the traced function's own name (``<lambda>``,
    ``my-prog``) is sanitized, falling back to ``program``."""
    explicit = name is not None
    ident = (name if explicit else default).replace("-", "_")
    ok = (
        _RUST_IDENT.match(ident) is not None
        and ident != "_"
        and ident not in _RUST_KEYWORDS
        and ident not in _RUST_TAKEN
        and not ident.startswith("__")
    )
    if ok:
        return ident
    if explicit:
        raise ValueError(
            f"{name!r} is not usable as a Rust function name (an ASCII "
            "identifier that is not a keyword, `einsum`, `main` or `__*`)"
        )
    return "program"


def _rs_f64(c) -> str:
    """A Rust `f64` expression for a coefficient (inf and NaN have no literal)."""
    c = float(c)
    if math.isnan(c):
        return "f64::NAN"
    if math.isinf(c):
        return "f64::INFINITY" if c > 0 else "f64::NEG_INFINITY"
    return f"{c!r}_f64"


def _emit_rust(prog: Program, name: str | None) -> str:
    n_in = len(prog._input_shapes)
    for op in prog._ops:
        if op.kind == "bin" and op.naive:
            raise ProgramError(
                f"step {op.spec!r} is an element-wise / batched-dot step the engine "
                "does not take; to_rust supports GEMM steps only"
            )
    ident = _rust_fn_name(name, prog.name)
    lines = [
        f"// Generated by ferric.tensor_program.Program.to_rust for {prog.name!r}.",
        "// Needs the crates `ferric-tensors` and `ndarray`.",
        "use ferric_tensors::einsum;",
        "use ndarray::{ArrayD, IxDyn};",
        "",
        _RUST_HELPERS,
    ]
    params = ", ".join(f"x{i}: &ArrayD<f64>" for i in range(n_in))
    outs_ty = ", ".join("f64" if not r.shape else "ArrayD<f64>" for r in prog._outs)
    ret_ty = outs_ty if len(prog._outs) == 1 else f"({outs_ty})"
    lines.append(f"pub fn {ident}({params}) -> {ret_ty} {{")
    for i, shape in enumerate(prog._input_shapes):
        lines.append(f"    debug_assert_eq!(x{i}.shape(), &{list(shape)});")
    n_tmp = 0

    def ref(r: _Ref) -> str:
        """An expression of type `&ArrayD<f64>` for the (viewed) value."""
        nonlocal n_tmp
        base = f"x{r.id}" if r.id < n_in else f"&v{r.id}"
        if not r.steps:
            return base
        steps = ", ".join(f"('{k}', &{list(v)}[..])" for k, v in r.steps)
        n_tmp += 1
        lines.append(f"    let t{n_tmp} = __view_steps({base}, &[{steps}]);")
        return f"&t{n_tmp}"

    for k, op in enumerate(prog._ops):
        vid = n_in + k
        args = [ref(r) for r in op.operands]
        if op.kind == "bin":
            coef = op.coefs[0]
            # Like the engine: an empty operand makes an empty sum, so the
            # scale is applied to that (zero) result afterwards; otherwise it
            # goes into the contraction once.
            empty = any(math.prod(r.shape) == 0 for r in op.operands)
            post = coef != 1.0 and empty
            scale = "" if coef == 1.0 or post else f", {_rs_f64(coef)}"
            call = f'einsum!("{op.spec}", {args[0]}, {args[1]}{scale})'
            if not op.shape:
                call = f"ArrayD::from_elem(IxDyn(&[]), {call})"
            if post:
                lines.append(f"    let mut v{vid}: ArrayD<f64> = {call};")
                lines.append(f"    v{vid}.mapv_inplace(|x| x * {_rs_f64(coef)});")
            else:
                lines.append(f"    let v{vid}: ArrayD<f64> = {call};")
        elif op.kind == "lin":
            terms = ", ".join(f"({_rs_f64(c)}, {a})" for c, a in zip(op.coefs, args))
            lines.append(f"    let v{vid}: ArrayD<f64> = __lin(&[{terms}]);")
        else:
            div = "true" if op.kind == "div" else "false"
            lines.append(
                f"    let v{vid}: ArrayD<f64> = "
                f"__ew({args[0]}, {args[1]}, {div}, {_rs_f64(op.coefs[0])});"
            )
    rets = []
    for r in prog._outs:
        a = ref(r).lstrip("&")
        rets.append(
            f'*{a}.iter().next().expect("scalar")' if not r.shape else f"{a}.clone()"
        )
    lines.append("    " + (rets[0] if len(rets) == 1 else "(" + ", ".join(rets) + ")"))
    lines.append("}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Compiled plans
# --------------------------------------------------------------------------


def _post_shape(shape: tuple, pre: tuple) -> tuple:
    diag, squeeze, sum_axes = pre
    if diag is not None:
        shape = tuple(shape[g[0]] for g in diag)
    if squeeze:
        shape = tuple(n for a, n in enumerate(shape) if a not in squeeze)
    if sum_axes:
        shape = tuple(n for a, n in enumerate(shape) if a not in sum_axes)
    return shape


class _Variant:
    """One plan lowered for one set of operand shapes."""

    def __init__(self, spec: str, shapes: tuple, optimize_key):
        plan = _t._lowered(spec, shapes, optimize_key)
        self.plan = plan
        self.simple = (
            not plan.scalars
            and len(plan.live) == len(shapes)
            and not any(any(p) for p in plan.pre)
        )
        live_shapes = [_post_shape(shapes[k], plan.pre[k]) for k in plan.live]
        self.native = None
        self.result_shape = None
        if plan.live:
            b = _Builder(live_shapes)
            ref = _emit_plan(b, plan, b.inputs(), 1.0, True)
            ops, outs = _simplify(b.n_inputs, b.ops, [ref])
            self.native = _NativeProgram(
                b.n_inputs,
                [list(s) for s in live_shapes],
                [op.native() for op in ops],
                [r.native() for r in outs],
            )

    def prepare(self, arrays, scale: float):
        """(live arrays, scale) after the numpy-semantics preprocessing."""
        if self.simple:
            return arrays, scale
        plan = self.plan
        pre = [_apply_pre(a, p) for a, p in zip(arrays, plan.pre)]
        for k in plan.scalars:
            scale *= float(pre[k])
        return [pre[k] for k in plan.live], scale


class Plan:
    """A compiled contraction: ``plan(*operands)`` equals ``contract(spec, ...)``.

    The whole pairwise plan runs in one Rust call with the GIL released, with
    no Python between steps. A plan called with operand shapes other than the
    ones it was compiled for lowers (and keeps) a second program for them, up
    to ``MAX_SHAPE_SETS``.
    """

    MAX_SHAPE_SETS = 8

    def __init__(self, spec: str, shapes: tuple, optimize="greedy"):
        self.spec = spec
        self.shapes = shapes
        self._key = _okey(optimize)
        self._variants: dict = {}
        self.path = _t.contract_path(spec, *shapes, optimize=optimize)
        self._variant(shapes)

    def _variant(self, shapes) -> _Variant:
        v = self._variants.get(shapes)
        if v is None:
            if len(self._variants) >= self.MAX_SHAPE_SETS:
                self._variants.pop(next(iter(self._variants)))
            v = self._variants[shapes] = _Variant(self.spec, shapes, self._key)
        return v

    @property
    def buffer_allocs(self) -> int:
        """Intermediate buffers allocated so far (across shape sets)."""
        return sum(v.native.buffer_allocs for v in self._variants.values() if v.native)

    @property
    def nbytes(self) -> int:
        return sum(v.native.nbytes for v in self._variants.values() if v.native)

    def buffer_ptrs(self) -> list:
        v = self._variant(self.shapes)
        return v.native.buffer_ptrs() if v.native else []

    def release(self) -> None:
        for v in self._variants.values():
            if v.native:
                v.native.release()

    def __call__(
        self, *operands, out=None, scale: float = 1.0, accumulate: bool = False
    ):
        arrays = _f64(operands)
        shapes = tuple(a.shape for a in arrays)
        v = self._variants.get(shapes) or self._variant(shapes)
        live, scale = v.prepare(arrays, float(scale))
        if out is None:
            if accumulate:
                raise ValueError("accumulate=True needs out=")
            if v.native is None:
                return np.float64(scale)
            r = v.native.run(live, [], False, scale)[0]
            return np.float64(r) if isinstance(r, float) else r
        _check_out(out)
        if v.native is None:
            if out.shape != ():
                raise ValueError(f"out has shape {out.shape}, the result has shape ()")
            if accumulate:
                out += scale
            else:
                out[...] = scale
            return out
        v.native.run(live, [out], accumulate, scale)
        return out

    def map(self, operand_tuples, scale: float = 1.0) -> list:
        """The plan on each operand tuple, items in parallel, one native call
        per distinct shape set; results in input order."""
        items = [_f64(t) for t in operand_tuples]
        results: list = [None] * len(items)
        groups: dict = {}
        for n, arrays in enumerate(items):
            groups.setdefault(tuple(a.shape for a in arrays), []).append(n)
        for shapes, idx in groups.items():
            v = self._variant(shapes)
            prepped = [v.prepare(items[n], float(scale)) for n in idx]
            if v.native is None:
                for n, (_, sc) in zip(idx, prepped):
                    results[n] = np.float64(sc)
                continue
            # Scalar operands fold into a per-item factor; otherwise every item
            # shares `scale` and it goes into the call.
            per_item = bool(v.plan.scalars)
            res = v.native.run_many(
                [p[0] for p in prepped], 1.0 if per_item else float(scale)
            )
            for n, (_, sc), r in zip(idx, prepped, res):
                val = r[0]
                if per_item:
                    val = val * sc
                results[n] = np.float64(val) if isinstance(val, float) else val
        return results

    def __repr__(self) -> str:
        return f"Plan({self.spec!r}, shapes={list(self.shapes)})"


def compile(spec: str, *shapes_or_operands, optimize="greedy") -> Plan:  # noqa: A001
    """Compile ``contract(spec, ...)`` for operands of the given shapes.

    Takes shape tuples or arrays (as ``contract_path`` does). ``optimize`` is
    ``contract``'s: ``"greedy"``, ``"optimal"``, ``False``, an explicit path or
    a ``ContractionPath`` from ``contract_path``.
    """
    return Plan(spec, _shapes_of(shapes_or_operands), optimize)


@functools.lru_cache(maxsize=64)
def _plan_for(spec, shapes, key) -> Plan:
    return Plan(spec, shapes, key)


def contract_many(
    spec: str, operand_tuples, optimize="greedy", scale: float = 1.0
) -> list:
    """``[contract(spec, *t, scale=scale) for t in operand_tuples]`` in one call.

    The items are independent, so they run in parallel on rayon (one native
    call per distinct shape set), each with throwaway buffers: peak memory is
    about ``rayon threads`` items' intermediates plus all the results. Hold the
    input tuples in groups to bound the inputs as well.
    """
    items = [tuple(t) for t in operand_tuples]
    if not items:
        return []
    # Operands, not shape descriptors: nested lists are data here (as in
    # `contract`), so the shapes come from the converted values.
    shapes = tuple(a.shape for a in _f64(items[0]))
    plan = _plan_for(spec, shapes, _okey(optimize))
    return plan.map(items, scale)
