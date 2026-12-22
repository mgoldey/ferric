"""numpy.einsum-compatible contractions on ferric's GEMM engine.

``contract(spec, *operands)`` takes any spec ``numpy.einsum`` takes (implicit
or explicit output, ``...``, any number of operands, repeated indices) and
runs it on ``ferric.einsum``, the engine behind ferric's own MP2/CC code. It
lifts the restrictions of ``ferric.einsum`` (see the einsum grammar page) in
Python, before and around the engine, and never changes the engine itself:

- **Diagonals** (``"ii->i"``, ``"iij->j"``) are strided numpy views, taken
  before any binary step; no copy.
- **Single-operand sums** (an index in one operand only and not in the
  output, including traces ``"ii->"``) are ``ndarray.sum`` on that operand
  before any binary step, so the big steps see fewer, smaller operands.
- **Size-1 broadcasting** (numpy's rule for ``...`` and size-1 axes) squeezes
  the size-1 axis; the factor is constant along it.
- **Contraction order** is searched: ``optimize="greedy"`` (the default; the
  opt_einsum greedy rule, replaced by the written order when that is
  cheaper, so it is never worse than written order) or ``"optimal"`` (exhaustive over pairwise trees,
  up to ``OPTIMAL_MAX_OPERANDS`` operands, greedy beyond), or ``False`` for
  the order written. A written chain that costs an extra power of N is
  reordered; ``contract_path`` shows what the search saved.
- **Output grouping**: every binary step is handed to ``ferric.einsum`` with
  an intermediate index order that satisfies its (batch, left-free,
  right-free) rule, chosen so the final step lands in the requested order
  when it can; otherwise the result is a transposed view of the engine's
  output (numpy.einsum also returns non-contiguous results).
- **Scalar operands** (0-d inputs, or operands summed to 0-d) fold into
  ``scale``.

Steps the engine would run as a loop of degenerate GEMMs go to numpy
instead: element-wise or broadcast products (no summed index, and one side
contributes no free index, e.g. ``"ij,ij->ij"``, ``"ij,j->ij"``), and batched
dot products with no free index on either side (``"ijab,ijab->ij"``). Every
step with a free index and a summed index, or an outer product, always runs
on ferric; a refusal from the engine there is raised, never retried in numpy.
``contract_path`` reports the engine of each step.

Inputs must be real: bool, integer and float inputs are converted to float64
(the engine is float64 only), complex and object inputs raise ``TypeError``.
The result is always float64.
"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "OPTIMAL_MAX_OPERANDS",
    "ContractionPath",
    "ContractionStep",
    "contract",
    "contract_path",
]

#: ``optimize="optimal"`` searches every pairwise tree (3^n subset splits) up
#: to this many operands after preprocessing, and falls back to greedy above.
OPTIMAL_MAX_OPERANDS = 10

# Labels substituted for "..." axes start here (Greek alpha) and run on as far
# as the rank needs, skipping any character the spec already uses; they are
# never numpy einsum letters, so _numpy_engine maps every label to ASCII.
_ELLIPSIS_START = 0x3B1

# numpy.einsum accepts only these 52 labels.
_NUMPY_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _ellipsis_labels(n: int, used: set) -> str:
    """n distinct labels, none in `used` (generated, so any rank fits)."""
    labels = []
    c = _ELLIPSIS_START
    while len(labels) < n:
        if chr(c) not in used:
            labels.append(chr(c))
        c += 1
    return "".join(labels)


# --------------------------------------------------------------------------
# Public result types
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractionStep:
    """One binary step of a contraction path.

    ``operands`` are positions in the CURRENT operand list (opt_einsum /
    numpy.einsum_path convention: both are removed and the result is appended
    at the end). ``spec`` is the binary spec executed, ``engine`` is
    ``"ferric"`` or ``"numpy"``, ``flops`` counts a multiply-add as 2, and
    ``size`` is the number of elements of the step's result.
    """

    operands: tuple[int, int]
    spec: str
    engine: str
    flops: int
    size: int


@dataclass(frozen=True)
class ContractionPath:
    """The plan ``contract`` would run, with the naive (written-order) cost.

    ``flops`` and ``largest_intermediate`` cover the pairwise steps (the
    preprocessing views and sums are the same for every order and listed in
    ``preprocessing``). ``naive_*`` are the same numbers for contracting the
    preprocessed operands left to right as written, which is what
    ``ferric.einsum`` does with a chain. ``path`` can be passed back as
    ``contract(..., optimize=path)`` (or the ContractionPath itself).
    """

    spec: str
    path: tuple[tuple[int, int], ...]
    steps: tuple[ContractionStep, ...]
    preprocessing: tuple[str, ...]
    flops: int
    largest_intermediate: int
    naive_path: tuple[tuple[int, int], ...]
    naive_flops: int
    naive_largest_intermediate: int
    output_transpose: tuple[int, ...] | None

    @property
    def speedup(self) -> float:
        """naive_flops / flops (1.0 when there is nothing to contract)."""
        return self.naive_flops / self.flops if self.flops else 1.0

    def __str__(self) -> str:
        lines = [f"contraction  {self.spec}"]
        for note in self.preprocessing:
            lines.append(f"  pre   {note}")
        for k, s in enumerate(self.steps):
            lines.append(
                f"  step {k}  {s.operands}  {s.spec:<24} {s.engine:<6} "
                f"flops {s.flops:.3e}  size {s.size}"
            )
        if self.output_transpose is not None:
            lines.append(f"  final transpose {self.output_transpose} (a view)")
        lines.append(
            f"  flops {self.flops:.3e} (written order {self.naive_flops:.3e}, "
            f"{self.speedup:.1f}x); largest intermediate {self.largest_intermediate} "
            f"(written order {self.naive_largest_intermediate})"
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Spec parsing
# --------------------------------------------------------------------------


def _parse(spec: str, shapes: tuple[tuple[int, ...], ...]) -> tuple[list[str], str]:
    """Return (input terms, output term) with "..." replaced by labels."""
    if not isinstance(spec, str):
        raise TypeError(f"spec must be a str, got {type(spec).__name__}")
    s = spec.replace(" ", "")
    if s.count("->") > 1:
        raise ValueError(f"einsum spec {spec!r} has more than one '->'")
    explicit = "->" in s
    ins, out = s.split("->") if explicit else (s, None)
    terms = ins.split(",")
    if len(terms) != len(shapes):
        raise ValueError(
            f"einsum spec {spec!r} has {len(terms)} input term(s) but "
            f"{len(shapes)} operand(s) were given"
        )
    for t in terms + ([out] if out is not None else []):
        if "." in t.replace("...", "") or t.count("...") > 1:
            raise ValueError(f"einsum spec {spec!r}: '.' only as one '...' per term")
        if any(c in "->," for c in t):
            raise ValueError(f"einsum spec {spec!r} is malformed")
    ell_rank = 0
    for t, shape in zip(terms, shapes):
        if "..." in t:
            r = len(shape) - (len(t) - 3)
            if r < 0:
                raise ValueError(
                    f"operand of shape {shape} has fewer axes than term {t!r} names"
                )
            ell_rank = max(ell_rank, r)
    ell = _ellipsis_labels(ell_rank, set(s))
    new_terms = []
    for t, shape in zip(terms, shapes):
        if "..." in t:
            r = len(shape) - (len(t) - 3)
            t = t.replace("...", ell[ell_rank - r :])
        if len(t) != len(shape):
            raise ValueError(
                f"term {t!r} of spec {spec!r} names {len(t)} axes but its operand "
                f"has shape {shape}"
            )
        new_terms.append(t)
    if out is None:
        counts: dict[str, int] = {}
        for t in new_terms:
            for c in t:
                counts[c] = counts.get(c, 0) + 1
        single = sorted(c for c, n in counts.items() if n == 1 and c not in ell)
        out = ell + "".join(single)
    else:
        out = out.replace("...", ell)
        if len(set(out)) != len(out):
            raise ValueError(f"einsum spec {spec!r}: an output index is repeated")
        known = set("".join(new_terms))
        for c in out:
            if c not in known:
                raise ValueError(
                    f"einsum spec {spec!r}: output index {c!r} is in no input term"
                )
    return new_terms, out


# --------------------------------------------------------------------------
# Planning (pure: shapes in, plan out)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Pre:
    """Per-operand preprocessing: diagonal view, squeeze, sum; then a term."""

    diag: tuple[tuple[int, ...], tuple[str, ...]] | None  # (axis groups, labels)
    squeeze: tuple[int, ...]
    sum_axes: tuple[int, ...]
    term: str


@dataclass(frozen=True)
class _Step:
    pair: tuple[int, int]  # positions in the current list
    left: int  # which of pair is the engine's left operand
    spec: str
    engine: str
    flops: int
    size: int
    is_final: bool


@dataclass(frozen=True)
class _Plan:
    spec: str  # normalized explicit spec
    pre: tuple[_Pre, ...]
    scalars: tuple[int, ...]  # operands that are 0-d after preprocessing
    live: tuple[int, ...]  # operands entering the pairwise steps, in order
    steps: tuple[_Step, ...]
    final_term: str  # term of the last result (or the single live operand)
    transpose: tuple[int, ...] | None
    out: str
    notes: tuple[str, ...]
    naive_path: tuple[tuple[int, int], ...]
    naive_flops: int
    naive_largest: int
    out_shape: tuple[int, ...]


def _size(labels, ext) -> int:
    return math.prod(ext[c] for c in labels)


def _step_cost(ta: frozenset, tb: frozenset, keep: frozenset, ext) -> tuple[int, int]:
    """(flops, result size) of contracting ta with tb, keeping `keep`."""
    union = ta | tb
    res = union & keep
    summed = bool(union - keep)
    return _size(union, ext) * (2 if summed else 1), _size(res, ext)


def _keep_after(terms: list[frozenset], i: int, j: int, out: frozenset) -> frozenset:
    keep = set(out)
    for k, t in enumerate(terms):
        if k != i and k != j:
            keep |= t
    return frozenset(keep)


def _simulate(terms, path, out, ext) -> tuple[int, int]:
    """Total flops and largest intermediate of following `path`."""
    terms = list(terms)
    flops = largest = 0
    for i, j in path:
        keep = _keep_after(terms, i, j, out)
        f, size = _step_cost(terms[i], terms[j], keep, ext)
        flops += f
        largest = max(largest, size)
        res = (terms[i] | terms[j]) & keep
        for k in sorted((i, j), reverse=True):
            del terms[k]
        terms.append(res)
    return flops, largest


def _written_path(n: int) -> list[tuple[int, int]]:
    # ((A B) C) D in the remove-and-append convention.
    return [(0, 1)] + [(0, n - 2 - k) for k in range(n - 2)]


def _greedy_path(terms, out, ext) -> list[tuple[int, int]]:
    terms = list(terms)
    path = []
    while len(terms) > 1:
        best = None
        for i, j in itertools.combinations(range(len(terms)), 2):
            keep = _keep_after(terms, i, j, out)
            f, size = _step_cost(terms[i], terms[j], keep, ext)
            removed = size - _size(terms[i], ext) - _size(terms[j], ext)
            key = (not (terms[i] & terms[j]), removed, f, i, j)
            if best is None or key < best[0]:
                best = (key, i, j, (terms[i] | terms[j]) & keep)
        _, i, j, res = best
        path.append((i, j))
        del terms[j], terms[i]
        terms.append(res)
    return path


def _optimal_path(terms, out, ext) -> list[tuple[int, int]]:
    n = len(terms)
    full = (1 << n) - 1
    labels_of = {}
    for mask in range(1, full + 1):
        inside = frozenset().union(*(terms[k] for k in range(n) if mask >> k & 1))
        outside = set(out)
        for k in range(n):
            if not mask >> k & 1:
                outside |= terms[k]
        labels_of[mask] = inside & frozenset(outside)
    best: dict[int, tuple[tuple[int, int], int | None]] = {}
    for k in range(n):
        best[1 << k] = ((0, 0), None)
    for mask in sorted(range(1, full + 1), key=int.bit_count):
        if mask in best:
            continue
        low = mask & -mask
        choice = None
        sub = (mask - 1) & mask
        while sub:
            if sub & low:  # each unordered split once
                other = mask ^ sub
                fa, la = best[sub][0]
                fb, lb = best[other][0]
                f, size = _step_cost(
                    labels_of[sub], labels_of[other], labels_of[mask], ext
                )
                big = max(la, lb, size if mask != full else 0)
                key = (fa + fb + f, big)
                if choice is None or key < choice[0]:
                    choice = (key, sub)
            sub = (sub - 1) & mask
        best[mask] = choice
    # Post-order over the tree, converted to remove-and-append positions.
    order: list[tuple[int, int]] = []

    def walk(mask):
        sub = best[mask][1]
        if sub is None:
            return
        walk(sub)
        walk(mask ^ sub)
        order.append((sub, mask ^ sub))

    walk(full)
    cur = [1 << k for k in range(n)]
    path = []
    for a, b in order:
        i, j = sorted((cur.index(a), cur.index(b)))
        path.append((i, j))
        del cur[j], cur[i]
        cur.append(a | b)
    return path


def _check_path(path, n: int) -> list[tuple[int, int]]:
    out = []
    for step in path:
        i, j = (int(x) for x in step)
        if not (0 <= i < n and 0 <= j < n and i != j):
            raise ValueError(f"explicit path step {step} is invalid for {n} operands")
        out.append((min(i, j), max(i, j)))
        n -= 1
    if n != 1:
        raise ValueError("explicit path does not contract every operand")
    return out


def _engine_for(left: str, right: str, keep: frozenset) -> str:
    """Which engine runs one binary step.

    ferric takes every GEMM-shaped step. The batched steps (no contracted
    index, or no free index) used to be numpy's: the engine ran one tiny GEMM
    per batch slice and lost 3-7x. It now has rayon batched / element-wise /
    dot kernels (MEASURED on 4 cores against ``numpy.einsum(optimize=True)``:
    ``ijab,ijab->ij`` 1.0-1.4 ms vs 2.5 ms, ``kij,kij->ij`` 0.35 vs 1.5 ms,
    ``Pia,Pia->P`` 0.2 vs 0.4 ms, ``ijab,ijab->ijab`` 2.9 vs 3.7 ms; one thread
    they tie at large sizes and win small ones, where numpy's per-call
    overhead is 10x). numpy keeps the two shapes ferric still does not win:

    - a broadcast product (one side has free indices, nothing is summed);
    - a batched dot whose batch indices come in a different order in the two
      operands (``ijab,jiab->ij``): the engine gathers one operand first,
      which numpy's strided loop avoids.
    """
    shared = set(left) & set(right)
    summed = shared - keep
    lfree = set(left) - set(right)
    rfree = set(right) - set(left)
    if not summed and (not lfree or not rfree):
        return "ferric" if not lfree and not rfree else "numpy"
    if summed and not lfree and not rfree and shared - summed:
        batch = shared - summed
        same_order = [c for c in left if c in batch] == [c for c in right if c in batch]
        return "ferric" if same_order else "numpy"
    return "ferric"


def _build_plan(spec: str, shapes: tuple[tuple[int, ...], ...], optimize) -> _Plan:
    terms, out = _parse(spec, shapes)
    notes = []
    # 1. Diagonals, with per-operand extents.
    pre_diag = []
    after_shapes = []
    after_terms = []
    for k, (t, shape) in enumerate(zip(terms, shapes)):
        if len(set(t)) == len(t):
            pre_diag.append(None)
            after_terms.append(t)
            after_shapes.append(tuple(shape))
            continue
        labels = tuple(dict.fromkeys(t))
        groups = tuple(tuple(a for a, c in enumerate(t) if c == lab) for lab in labels)
        for lab, g in zip(labels, groups):
            if len({shape[a] for a in g}) != 1:
                raise ValueError(
                    f"repeated index {lab!r} of operand {k} has unequal extents "
                    f"{[shape[a] for a in g]}"
                )
        pre_diag.append((groups, labels))
        new_t = "".join(labels)
        notes.append(f"operand {k}: diagonal view {t!r} -> {new_t!r}")
        after_terms.append(new_t)
        after_shapes.append(tuple(shape[g[0]] for g in groups))
    # 2. Extents with size-1 broadcasting.
    ext: dict[str, int] = {}
    for t, shape in zip(after_terms, after_shapes):
        for c, n in zip(t, shape):
            prev = ext.get(c)
            if prev is None or prev == 1:
                ext[c] = n
            elif n != 1 and n != prev:
                raise ValueError(
                    f"index {c!r} has extent {prev} in one operand and {n} in another"
                )
    squeezes = []
    for k, (t, shape) in enumerate(zip(after_terms, after_shapes)):
        axes = tuple(
            a for a, (c, n) in enumerate(zip(t, shape)) if n == 1 and ext[c] != 1
        )
        squeezes.append(axes)
        if axes:
            notes.append(f"operand {k}: squeeze broadcast size-1 axes {axes}")
            after_terms[k] = "".join(c for a, c in enumerate(t) if a not in axes)
    # 3. Single-operand sums: an index in exactly one operand, not in output.
    counts: dict[str, int] = {}
    for t in after_terms:
        for c in t:
            counts[c] = counts.get(c, 0) + 1
    pre = []
    for k, t in enumerate(after_terms):
        axes = tuple(a for a, c in enumerate(t) if counts[c] == 1 and c not in out)
        new_t = "".join(c for a, c in enumerate(t) if a not in axes)
        if axes:
            notes.append(
                f"operand {k}: sum over {''.join(t[a] for a in axes)!r} -> {new_t!r}"
            )
        pre.append(_Pre(pre_diag[k], squeezes[k], axes, new_t))
    scalars = tuple(k for k, p in enumerate(pre) if not p.term)
    live = tuple(k for k, p in enumerate(pre) if p.term)
    for k in scalars:
        notes.append(f"operand {k}: 0-d, folded into scale")
    live_terms = [pre[k].term for k in live]
    sets = [frozenset(t) for t in live_terms]
    out_set = frozenset(out)
    n = len(live)
    # 4. Pairwise order.
    if n <= 1:
        if isinstance(optimize, tuple) and optimize:
            raise ValueError(
                f"explicit path {optimize} has steps, but only {n} operand(s) are "
                "left after preprocessing (single-operand sums, scalars), so there "
                "is nothing to contract pairwise; pass optimize=[]"
            )
        path: list[tuple[int, int]] = []
    elif isinstance(optimize, tuple):
        path = _check_path(optimize, n)
    elif optimize is False or optimize is None:
        path = _written_path(n)
    elif optimize in (True, "greedy") or (
        optimize == "optimal" and n > OPTIMAL_MAX_OPERANDS
    ):
        # Greedy can lose to the written order (a chain of matrices whose
        # cheap pair is not the locally best one); keep whichever is cheaper.
        path = min(
            (_greedy_path(sets, out_set, ext), _written_path(n)),
            key=lambda p: _simulate(sets, p, out_set, ext),
        )
    elif optimize == "optimal":
        path = _optimal_path(sets, out_set, ext)
    else:
        raise ValueError(
            f"optimize must be 'greedy', 'optimal', True, False or a path, got {optimize!r}"
        )
    naive = _written_path(n) if n > 1 else []
    naive_flops, naive_largest = _simulate(sets, naive, out_set, ext)
    # 5. Index orders. First find each node's consumer (partner + keep).
    cur = list(range(n))  # node ids
    node_sets = list(sets)
    consumer: dict[int, tuple[frozenset, frozenset]] = {}
    for step_no, (i, j) in enumerate(path):
        keep = _keep_after(node_sets, i, j, out_set)
        consumer[cur[i]] = (node_sets[j], keep)
        consumer[cur[j]] = (node_sets[i], keep)
        res = (node_sets[i] | node_sets[j]) & keep
        del cur[j], cur[i], node_sets[j], node_sets[i]
        cur.append(n + step_no)
        node_sets.append(res)

    outpos = {c: p for p, c in enumerate(out)}

    def order_key(node_id, appearance):
        cons = consumer.get(node_id)

        def key(c):
            role = 0
            if cons is not None:
                partner, keep = cons
                role = (
                    0
                    if (c in partner and c in keep)
                    else (1 if c not in partner else 2)
                )
            return (role, outpos.get(c, len(out)), appearance.index(c))

        return key

    cur_terms = list(live_terms)
    cur = list(range(n))
    steps = []
    for step_no, (i, j) in enumerate(path):
        final = step_no == len(path) - 1
        ti, tj = cur_terms[i], cur_terms[j]
        keep = _keep_after([frozenset(t) for t in cur_terms], i, j, out_set)
        node = n + step_no
        appearance = ti + "".join(c for c in tj if c not in ti)
        key = order_key(node, appearance)
        candidates = []
        for lpos, (lt, rt) in ((i, (ti, tj)), (j, (tj, ti))):
            batch = sorted((c for c in lt if c in rt and c in keep), key=key)
            lfree = sorted((c for c in lt if c not in rt), key=key)
            rfree = sorted((c for c in rt if c not in lt), key=key)
            res = "".join(batch + lfree + rfree)
            candidates.append((lpos, lt, rt, res))
        chosen = candidates[0]
        if final:
            for cand in candidates:
                if cand[3] == out:
                    chosen = cand
                    break
        lpos, lt, rt, res = chosen
        engine = _engine_for(lt, rt, keep)
        if final and engine == "numpy":
            res = out  # numpy has no grouping rule: emit the requested order
        f, size = _step_cost(frozenset(ti), frozenset(tj), keep, ext)
        steps.append(
            _Step(
                (i, j),
                lpos,
                f"{lt},{rt}->{res}",
                engine,
                f,
                size,
                final,
            )
        )
        del cur_terms[j], cur_terms[i]
        cur_terms.append(res)
    final_term = cur_terms[0] if cur_terms else ""
    transpose = None
    if final_term != out:
        transpose = tuple(final_term.index(c) for c in out)
    norm = ",".join(terms) + "->" + out
    return _Plan(
        norm,
        tuple(pre),
        scalars,
        live,
        tuple(steps),
        final_term,
        transpose,
        out,
        tuple(notes),
        tuple(naive),
        naive_flops,
        naive_largest,
        tuple(ext[c] for c in out),
    )


def _optimize_key(optimize):
    if isinstance(optimize, ContractionPath):
        return optimize.path
    if isinstance(optimize, (list, tuple)):
        items = list(optimize)
        if items and items[0] == "einsum_path":  # numpy.einsum_path output
            items = items[1:]
        for step in items:
            if len(tuple(step)) != 2:
                raise ValueError(
                    f"explicit path steps must be pairs, got {step!r} "
                    "(ferric contracts pairwise)"
                )
        return tuple(tuple(int(x) for x in step) for step in items)
    if isinstance(optimize, (bool, str)) or optimize is None:
        return optimize
    raise ValueError(f"unsupported optimize={optimize!r}")


@functools.lru_cache(maxsize=512)
def _cached_plan(spec, shapes, optimize_key) -> _Plan:
    return _build_plan(spec, shapes, optimize_key)


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------


def _as_float64(x, k: int) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype == np.float64:
        return a
    if a.dtype.kind in "biuf":
        return a.astype(np.float64)
    raise TypeError(
        f"operand {k} has dtype {a.dtype}; ferric.tensor.contract is real float64 "
        "only (bool/int/float inputs are converted). For complex tensors contract "
        "the real and imaginary parts separately or use numpy.einsum."
    )


def _apply_pre(a: np.ndarray, p: _Pre) -> np.ndarray:
    if p.diag is not None:
        groups, _ = p.diag
        shape = tuple(a.shape[g[0]] for g in groups)
        strides = tuple(sum(a.strides[ax] for ax in g) for g in groups)
        a = np.lib.stride_tricks.as_strided(a, shape, strides, writeable=False)
    if p.squeeze:
        a = np.squeeze(a, axis=p.squeeze)
    if p.sum_axes:
        a = a.sum(axis=p.sum_axes)
    return a


def _ferric_engine(spec, a, b, scale):
    from ferric import einsum

    return np.asarray(einsum(spec, a, b, scale=scale), dtype=np.float64)


def _ferric_engine_into(spec, a, b, scale, out, beta):
    """``out = scale * einsum(spec, a, b) + beta * out`` inside the engine."""
    from ferric import einsum

    einsum(spec, a, b, scale=scale, out=out, beta=beta)
    return out


def _ascii_spec(spec: str) -> str:
    """`spec` with every label renamed to a numpy letter, consistently."""
    names: dict[str, str] = {}
    out = []
    for c in spec:
        if c in ",->":
            out.append(c)
            continue
        if c not in names:
            if len(names) == len(_NUMPY_LETTERS):
                raise ValueError(
                    f"step {spec!r} uses more than {len(_NUMPY_LETTERS)} distinct "
                    "indices, the most numpy.einsum can label"
                )
            names[c] = _NUMPY_LETTERS[len(names)]
        out.append(names[c])
    return "".join(out)


def _numpy_engine(spec, a, b, scale):
    r = np.einsum(_ascii_spec(spec), a, b)
    if scale != 1.0:
        r *= scale
    return np.asarray(r, dtype=np.float64)


def _native_out_ok(plan: _Plan, arrays, pre, out) -> bool:
    """Can the last engine step write straight into ``out``?

    It must be a ferric step whose result is already in the requested index
    order (a transposed result is not a C-contiguous buffer), ``out`` must be
    a writable C-contiguous array that shares no memory with any operand (the
    engine writes while it reads, whereas the copy path reads everything
    first), and no operand may be empty (the empty-sum rules live in the
    copy path).
    """
    if out is None or not plan.steps or plan.transpose is not None:
        return False
    if plan.steps[-1].engine != "ferric":
        return False
    if not (out.flags.c_contiguous and out.flags.writeable):
        return False
    if any(a.size == 0 for a in arrays):
        return False
    return not any(np.may_share_memory(out, x) for x in list(arrays) + [p for p in pre])


def _execute(
    plan: _Plan, arrays, scale: float, engine=None, out=None, accumulate=False
):
    """Run ``plan``. With ``out`` the last step may write into it (see
    ``_native_out_ok``); the return value is then ``out`` itself, and
    otherwise the result array (the caller copies or adds it into ``out``)."""
    engine = engine or _ferric_engine
    scale = float(scale)
    pre = [_apply_pre(a, p) for a, p in zip(arrays, plan.pre)]
    for k in plan.scalars:
        scale *= float(pre[k])
    cur = [pre[k] for k in plan.live]
    if not cur:
        return np.asarray(scale, dtype=np.float64)
    if not plan.steps:
        r = cur[0]
        if plan.transpose is not None:
            r = r.transpose(plan.transpose)
        return np.multiply(r, scale) if scale != 1.0 else np.array(r, order="K")
    native = _native_out_ok(plan, arrays, pre, out)
    for s in plan.steps:
        i, j = s.pair
        a = cur[s.left]
        b = cur[j if s.left == i else i]
        step_scale = scale if s.is_final else 1.0
        if native and s.is_final:
            return _ferric_engine_into(
                s.spec, a, b, step_scale, out, 1.0 if accumulate else 0.0
            )
        run = engine if s.engine == "ferric" else _numpy_engine
        # An empty contraction is all zeros, which the engine returns without
        # applying scale; scale * 0 is NaN for a non-finite scale, as in
        # scale * numpy.einsum, so apply it here.
        post = 1.0
        if step_scale != 1.0 and (a.size == 0 or b.size == 0):
            step_scale, post = 1.0, step_scale
        r = run(s.spec, a, b, step_scale)
        if post != 1.0:
            r = r * post
        del cur[j], cur[i]
        cur.append(r)
    r = cur[0]
    if plan.transpose is not None:
        r = r.transpose(plan.transpose)
    return r


def _shapes_of(items) -> tuple[tuple[int, ...], ...]:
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


def contract(
    spec: str,
    *operands,
    optimize="greedy",
    scale: float = 1.0,
    out: np.ndarray | None = None,
    accumulate: bool = False,
):
    """Contract ``operands`` under a numpy.einsum spec, on ferric's GEMM engine.

    Returns ``scale * numpy.einsum(spec, *operands)`` as float64 (a
    ``numpy.float64`` for a scalar output). Accepts implicit and explicit
    output, ``...``, repeated indices (diagonals, traces), single-operand
    sums and any number of operands.

    optimize: ``"greedy"`` (default; ``True`` is the same), ``"optimal"``
        (exhaustive up to ``OPTIMAL_MAX_OPERANDS``), ``False`` (the order
        written, left to right), or an explicit pairwise path (a list of
        pairs, numpy.einsum_path's list, a ``ContractionPath`` or its
        ``.path``) over the operands left after preprocessing.
    scale: multiplies the result (applied inside the last engine call).
    out: a float64 array of the output's shape. Without ``accumulate`` the
        result is written into it (``out[...] = result``); with
        ``accumulate=True`` it is added (``out += result``). ``out`` is then
        returned. When the last step runs on the ferric engine, ``out`` is a
        C-contiguous writable array that shares no memory with an operand,
        and the result needs no transposition, that step writes into ``out``
        itself (``ferric.einsum(..., out=out, beta=...)``: ``scale`` and the
        accumulation happen inside the GEMM, no result allocation, no extra
        pass). Otherwise the result is computed first and copied or added.

    The plan (path, per-step specs, index orders) is cached per (spec,
    shapes, optimize), so repeated calls in an iteration plan once.
    """
    arrays = [_as_float64(x, k) for k, x in enumerate(operands)]
    if not arrays:
        raise ValueError("contract needs at least one operand")
    plan = _cached_plan(spec, _shapes_of(arrays), _optimize_key(optimize))
    if out is None:
        if accumulate:
            raise ValueError("accumulate=True needs out=")
        result = _execute(plan, arrays, scale)
        return np.float64(result) if np.ndim(result) == 0 else result
    if not isinstance(out, np.ndarray) or out.dtype != np.float64:
        raise TypeError("out must be a float64 numpy array")
    if out.shape != plan.out_shape:
        raise ValueError(
            f"out has shape {out.shape}, the result has shape {plan.out_shape}"
        )
    result = _execute(plan, arrays, scale, out=out, accumulate=accumulate)
    if result is out:
        return out
    if accumulate:
        out += result
    else:
        np.copyto(out, result)
    return out


def contract_path(spec: str, *shapes_or_operands, optimize="greedy") -> ContractionPath:
    """The plan ``contract`` would run, and what it saves over written order.

    Takes arrays or shapes (tuples of ints). Returns a ``ContractionPath``:
    the pairwise ``path``, each step's binary spec, engine, FLOPs and result
    size, the totals, and the same totals for contracting the operands left
    to right as written (``naive_*``). ``print(path)`` gives a table.
    """
    shapes = _shapes_of(shapes_or_operands)
    plan = _cached_plan(spec, shapes, _optimize_key(optimize))
    steps = tuple(
        ContractionStep(s.pair, s.spec, s.engine, s.flops, s.size) for s in plan.steps
    )
    flops = sum(s.flops for s in steps)
    largest = max((s.size for s in steps), default=0)
    return ContractionPath(
        spec=plan.spec,
        path=tuple(s.pair for s in plan.steps),
        steps=steps,
        preprocessing=plan.notes,
        flops=flops,
        largest_intermediate=largest,
        naive_path=plan.naive_path,
        naive_flops=plan.naive_flops,
        naive_largest_intermediate=plan.naive_largest,
        output_transpose=plan.transpose,
    )


@dataclass(frozen=True)
class Lowered:
    """The plan ``contract`` runs, as plain data (what ``tensor_program`` reads).

    The ONLY coupling between this module's executor and ``tensor_program``;
    ``tests/test_tensor_program.py::test_lowered_contract`` pins it. Whatever
    the executor becomes, ``_lowered`` must keep returning these fields with
    these meanings:

    ``pre[k]`` = ``(diag, squeeze, sum_axes)`` for operand ``k``, applied in
    that order: ``diag`` is None or a tuple of axis groups (each group of
    equal-extent axes becomes one axis, strided, no copy); ``squeeze`` and
    ``sum_axes`` are axis tuples into the array as it is at that point.
    ``scalars`` are the operands that are 0-d after ``pre`` (their values
    multiply the scale); ``live`` the others, in order. ``steps`` are
    ``(pair, left, spec, engine, flops, is_final)``: ``pair`` (i, j) are
    positions in the current operand list (both removed, result appended),
    ``left`` is which of i, j is the left operand of the binary ``spec``
    ``"lt,rt->res"``, ``engine`` is "ferric" or "numpy" (a hint: element-wise
    or batched-dot step), and the last step carries the scale. ``transpose``
    is None or the axes that put the last result in the requested output order.
    """

    pre: tuple
    scalars: tuple
    live: tuple
    steps: tuple
    transpose: tuple | None


def _lowered(spec: str, shapes, optimize="greedy") -> Lowered:
    """``contract``'s plan for ``spec`` over ``shapes`` as a ``Lowered``."""
    plan = _cached_plan(spec, tuple(tuple(s) for s in shapes), _optimize_key(optimize))
    return Lowered(
        tuple((p.diag[0] if p.diag else None, p.squeeze, p.sum_axes) for p in plan.pre),
        plan.scalars,
        plan.live,
        tuple(
            (s.pair, s.left, s.spec, s.engine, s.flops, s.is_final) for s in plan.steps
        ),
        plan.transpose,
    )


# Compiled plans, recorded programs and batched calls live in tensor_program.py,
# which imports this module; they are re-exported lazily (PEP 562) so that
# importing either module first works.
_LAZY = ("Plan", "Program", "compile", "contract_many")

__all__ += list(_LAZY)


def __getattr__(name: str):
    if name in _LAZY:
        from . import tensor_program

        value = getattr(tensor_program, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
