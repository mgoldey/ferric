"""Minimal reverse-mode autodiff over numpy einsum (just enough for the CCSD residual).

Used ONLY to apply the transposed Jacobian J^T to a vector (Lambda equations, certificate); every
use is checked against finite differences in checks.py.  Ops: einsum (no repeated letters inside one
operand), +, -, unary -, scalar *, transpose, basic slicing.
"""

import numpy as np


class V:
    __slots__ = ("val", "parents", "back")
    __array_ufunc__ = None

    def __init__(self, val, parents=(), back=None):
        self.val, self.parents, self.back = np.asarray(val, float), parents, back

    def __add__(s, o):
        return add(s, o)

    __radd__ = __add__

    def __sub__(s, o):
        return add(s, neg(o))

    def __rsub__(s, o):
        return add(o, neg(s))

    def __neg__(s):
        return neg(s)

    def __mul__(s, c):
        return scale(s, c)

    __rmul__ = __mul__

    def __getitem__(s, idx):
        return getitem(s, idx)

    @property
    def T(s):
        return transpose(s, tuple(reversed(range(s.val.ndim))))


def val(x):
    return x.val if isinstance(x, V) else np.asarray(x, float)


def _mk(v, ps, back):
    ps = [p for p in ps if isinstance(p, V)]
    return V(v, tuple(ps), back)


def add(a, b):
    return _mk(val(a) + val(b), (a, b), lambda g: [(a, g), (b, g)])


def neg(a):
    return _mk(-val(a), (a,), lambda g: [(a, -g)])


def scale(a, c):
    return _mk(val(a) * c, (a,), lambda g: [(a, g * c)])


def transpose(a, axes):
    inv = np.argsort(axes)
    return _mk(val(a).transpose(axes), (a,), lambda g: [(a, g.transpose(inv))])


def getitem(a, idx):
    def back(g):
        z = np.zeros_like(val(a))
        z[idx] = g
        return [(a, z)]

    return _mk(val(a)[idx], (a,), back)


def einsum(sub, *ops):
    ins, out = sub.split("->")
    ins = ins.split(",")
    vals = [val(o) for o in ops]
    res = np.einsum(sub, *vals, optimize=True)

    def back(g):
        outl = []
        for i, o in enumerate(ops):
            if not isinstance(o, V):
                continue
            others = [k for k in range(len(ops)) if k != i]
            s = ",".join([out] + [ins[k] for k in others]) + "->" + ins[i]
            outl.append((o, np.einsum(s, g, *[vals[k] for k in others], optimize=True)))
        return outl

    return _mk(res, ops, back)


def grad(out, seed, wrt):
    """Backprop `seed` (same shape as out.val) from out; return gradients for the V's in wrt."""
    order, seen = [], set()

    def visit(n):
        if id(n) in seen:
            return
        seen.add(id(n))
        for p in n.parents:
            visit(p)
        order.append(n)

    visit(out)
    g = {id(out): np.asarray(seed, float)}
    for n in reversed(order):
        gn = g.get(id(n))
        if gn is None or n.back is None:
            continue
        for p, gp in n.back(gn):
            if not isinstance(p, V):
                continue
            g[id(p)] = g[id(p)] + gp if id(p) in g else gp
    return [g.get(id(w), np.zeros_like(w.val)) for w in wrt]
