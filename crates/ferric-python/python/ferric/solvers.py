"""Iterative solvers for methods written in numpy on ferric's building blocks.

The three loops every Python method author otherwise rewrites, each run by the
Rust solver ferric's own methods use, behind a numpy interface:

* :func:`davidson` -- block Davidson for the lowest eigenpairs of a matrix
  given only as a matrix-vector product (CIS/TDA, CI, EOM, stability), and
  :func:`davidson_rpa` -- the same for full (non-TDA) TDHF/RPA, solved in the
  Hermitian reduced form of Stratmann, Scuseria and Frisch.
* :class:`Diis` -- Pulay DIIS extrapolation of arrays, or of tuples/lists of
  arrays (``(F_a, F_b)``, ``(t1, t2)``).
* :func:`solve_linear` -- preconditioned conjugate gradient for symmetric
  positive-definite operators, several right-hand sides at once (CPHF, Z-vector).

The operators can be built on ``AoIntegrals.jk``, ``df_jk``, ``ao2mo`` or
anything else.

Operator convention: a ``matvec`` takes an ``(n, k)`` block of column vectors
and returns the ``(n, k)`` block of products, so a caller can batch its J/K
builds over the ``k`` trial vectors. Pass ``block=False`` for a matvec that
takes one 1-D vector of length ``n``; the solver then calls it once per column.

Error policy (one rule for every solver here): a solve that does not reach
``tol`` within ``max_iter`` raises ``ferric.ConvergenceError`` (a
``RuntimeError``), never returns the unconverged answer. The exception carries
the last iterate as ``err.result`` (with ``converged`` flags and residual norms)
for callers that want to inspect or restart from it. An operator that violates
the method's assumption (negative curvature in CG, ``A - B`` not positive
definite in :func:`davidson_rpa`) raises ``ferric.NumericalError`` (also a
``RuntimeError``). Invalid arguments raise ``ValueError``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .ferric import (
    ConvergenceError,
    NumericalError,
    StoreDiis,
    davidson_casida_from,
    davidson_nonsymmetric_from,
    davidson_symmetric_extended,
    pcg_block,
)

__all__ = [
    "DavidsonResult",
    "Diis",
    "LinearSolveResult",
    "davidson",
    "davidson_rpa",
    "solve_linear",
]

# A guess whose columns span fewer than nroots directions, to this relative
# size of a singular value, is refused.
LINDEP = 1e-10

MatVec = Callable[[np.ndarray], np.ndarray]


@dataclass
class DavidsonResult:
    """Lowest eigenpairs from :func:`davidson` / :func:`davidson_rpa`.

    ``eigenvalues`` (nroots,) ascending; ``eigenvectors`` (n, nroots), unit
    2-norm columns (for :func:`davidson_rpa`: X, with ``y`` holding Y and
    X^T X - Y^T Y = 1 per root); ``converged`` (nroots,) bool;
    ``residual_norms`` (nroots,) 2-norm of A x - w x at return; ``n_iter``
    subspace iterations; ``n_matvec`` single-vector products applied (for
    :func:`davidson_rpa`, products with A+B, each paired with one by A-B);
    ``n_restart`` subspace collapses (none costs a product).
    """

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    converged: np.ndarray
    residual_norms: np.ndarray
    n_iter: int
    n_matvec: int
    y: np.ndarray | None = None
    n_restart: int = 0


@dataclass
class LinearSolveResult:
    """Solution from :func:`solve_linear`.

    ``x`` has the shape of ``rhs``; ``converged`` and ``residual_norms``
    (true residual 2-norms ||b - A x|| per column) are (k,) arrays;
    ``n_iter`` CG iterations; ``n_matvec`` single-vector products applied.
    """

    x: np.ndarray
    converged: np.ndarray
    residual_norms: np.ndarray
    n_iter: int
    n_matvec: int


def _not_converged(message: str, result: Any) -> ConvergenceError:
    err = ConvergenceError(message)
    try:
        err.result = result
    except AttributeError:  # pragma: no cover - a class without __dict__
        pass
    return err


class _Op:
    """A matvec normalized to (n, k) -> (n, k), counting single-vector products."""

    def __init__(self, matvec: MatVec, n: int, block: bool, name: str = "matvec"):
        self.f, self.n, self.block, self.name, self.count = matvec, n, block, name, 0

    def __call__(self, v: np.ndarray) -> np.ndarray:
        k = v.shape[1]
        if k == 0:
            return np.zeros((self.n, 0))
        self.count += k
        if self.block:
            out = np.asarray(self.f(v), dtype=float)
        else:
            out = np.column_stack(
                [
                    np.asarray(self.f(v[:, i].copy()), dtype=float).reshape(-1)
                    for i in range(k)
                ]
            )
        if out.shape != (self.n, k):
            raise ValueError(
                f"{self.name} returned shape {out.shape} for an input of shape {(self.n, k)}"
            )
        return out


def _colnorm(m: np.ndarray) -> np.ndarray:
    """Column 2-norms computed on max-abs-scaled columns (no under/overflow)."""
    s = np.max(np.abs(m), axis=0) if m.shape[0] else np.zeros(m.shape[1])
    safe = np.where(s > 0.0, s, 1.0)
    return s * np.sqrt(np.sum((m / safe) ** 2, axis=0))


def _initial_space(
    diag: np.ndarray, nroots: int, guess: np.ndarray | None, max_space: int
) -> np.ndarray:
    n = diag.shape[0]
    if guess is not None:
        g = np.asarray(guess, dtype=float)
        if g.ndim == 1:
            g = g[:, None]
        if g.ndim != 2:
            raise ValueError(
                f"guess must be (n,) or (n, m), got shape {np.shape(guess)}"
            )
        if g.shape[0] != n:
            raise ValueError(f"guess has {g.shape[0]} rows, diag has {n}")
        if g.shape[1] < nroots:
            raise ValueError(
                f"guess has {g.shape[1]} columns, need at least nroots={nroots}"
            )
    else:
        order = np.argsort(diag, kind="stable")
        # Extend over exact ties at the cut so a degenerate diagonal does not
        # pick one symmetry arbitrarily -- but only when the whole tie group
        # fits in max_space; otherwise keep nroots (never exceed the limit).
        k = nroots
        while k < n and abs(diag[order[k]] - diag[order[nroots - 1]]) < 1e-12:
            k += 1
        if k > max_space:
            k = nroots
        g = np.zeros((n, k))
        g[order[:k], np.arange(k)] = 1.0
        return g
    norm = np.linalg.norm(g, axis=0)
    usable = np.isfinite(norm) & (norm > 0.0)
    g = g[:, usable] / norm[usable]
    if g.shape[1] < nroots or np.linalg.matrix_rank(g, tol=LINDEP) < nroots:
        raise ValueError(
            "guess vectors are linearly dependent (fewer than nroots remain)"
        )
    return g


def _check_common(diag, nroots, max_space, tol, max_iter):
    d = np.asarray(diag, dtype=float).reshape(-1)
    n = d.shape[0]
    if not 1 <= nroots <= n:
        raise ValueError(f"nroots must be in 1..{n}, got {nroots}")
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter}")
    if max_space is None:
        max_space = max(6 * nroots, 2 * nroots + 20)
    if max_space < 2 * nroots:
        raise ValueError(
            f"max_space must be at least 2 * nroots = {2 * nroots}, got {max_space}"
        )
    return d, n, min(max_space, n)


def _eigen_result(out: dict, op: _Op, tol: float) -> DavidsonResult:
    """A bound solver's report as a :class:`DavidsonResult`."""
    residuals = np.asarray(out["residuals"], dtype=float)
    return DavidsonResult(
        np.asarray(out["eigenvalues"], dtype=float),
        out["vectors"],
        residuals <= tol,
        residuals,
        out["iterations"],
        op.count,
        n_restart=out["restarts"],
    )


def _checked(who: str, out: dict, result: DavidsonResult, nroots: int, tol: float):
    """``result``, or ConvergenceError when the solver stopped short."""
    stopped = out["stopped"]
    if stopped is None:
        return result
    worst = result.residual_norms.max(initial=0.0)
    if stopped == "max_iterations":
        done = int(result.converged.sum())
        raise _not_converged(
            f"{who} did not converge in {result.n_iter} iterations "
            f"({nroots - done} of {nroots} roots above tol {tol:.1e}, "
            f"max residual {worst:.2e})",
            result,
        )
    raise _not_converged(
        f"{who} stalled after {result.n_iter} iterations: no new independent direction "
        f"({len(result.eigenvalues)} of {nroots} roots found, "
        f"max residual {worst:.2e}, tol {tol:.1e})",
        result,
    )


def davidson(
    matvec: MatVec,
    diag: np.ndarray,
    nroots: int,
    *,
    guess: np.ndarray | None = None,
    tol: float = 1e-8,
    max_iter: int = 100,
    max_space: int | None = None,
    symmetric: bool = True,
    block: bool = True,
) -> DavidsonResult:
    """Lowest ``nroots`` eigenpairs of a real matrix A known only through ``matvec``.

    ``diag`` is A's diagonal (or an approximation, e.g. orbital-energy
    differences), used for the guess and the Jacobi preconditioner
    t = r / (w - diag). ``guess`` (n, >=nroots) replaces the default unit
    vectors on the smallest ``diag`` entries. A root is converged when
    ||A x - w x||_2 <= ``tol`` for its unit eigenvector x. When the subspace
    would exceed ``max_space`` (default max(6 nroots, 2 nroots + 20), capped at
    n) it collapses onto the current Ritz vectors. Asking for all n roots of a
    symmetric A does not iterate: n products and one dense eigensolve.

    The result is the ``nroots`` lowest converged Ritz pairs of the subspace
    explored from the starting space -- the lowest eigenpairs of A only if that
    space overlaps them. The default unit-vector guess on the smallest ``diag``
    entries is a heuristic: if it spans an invariant subspace of A that misses
    a lower eigenvector, the iteration converges (zero residual) on the higher
    root it holds. Pass a ``guess`` overlapping the wanted roots when the
    diagonal does not order them.

    ``symmetric=False`` handles a non-symmetric A with a real spectrum: right
    eigenvectors, eigenvalues sorted by real part, real parts returned (a root
    that stays complex never counts as converged). It
    picks the lowest real parts, so for the full TDHF/RPA matrix
    (A B; -B -A), whose spectrum is +-w, use :func:`davidson_rpa` instead.

    Raises ConvergenceError (``err.result`` = the last iterate) if any root is
    unconverged after ``max_iter`` iterations, or the iteration stalls with no
    new independent direction.
    """
    d, n, max_space = _check_common(diag, nroots, max_space, tol, max_iter)
    op = _Op(matvec, n, block)
    start = _initial_space(d, nroots, guess, max_space)
    solve = davidson_symmetric_extended if symmetric else davidson_nonsymmetric_from
    out = solve(
        op,
        d,
        start,
        nroots,
        conv_tol=tol,
        max_iter=max_iter,
        max_space=max(max_space, start.shape[1]),
    )
    return _checked("davidson", out, _eigen_result(out, op, tol), nroots, tol)


def davidson_rpa(
    apb_matvec: MatVec,
    amb_matvec: MatVec,
    diag: np.ndarray,
    nroots: int,
    *,
    guess: np.ndarray | None = None,
    tol: float = 1e-8,
    max_iter: int = 100,
    max_space: int | None = None,
    block: bool = True,
) -> DavidsonResult:
    """Lowest positive ``nroots`` excitation energies of full TDHF/RPA (no TDA).

    Solves (A B; B A)(X; Y) = w (1 0; 0 -1)(X; Y) through
    (A+B)(X+Y) = w (X-Y) and (A-B)(X-Y) = w (X+Y), given the two symmetric
    products ``apb_matvec`` (A+B) and ``amb_matvec`` (A-B). One subspace V
    serves both and never exceeds ``max_space``; the reduced problem is the symmetric
    (V^T(A-B)V)^{1/2} (V^T(A+B)V) (V^T(A-B)V)^{1/2} z = w^2 z (Stratmann,
    Scuseria, Frisch, JCP 109, 8218 (1998)). A - B must be positive definite
    (a stable reference); otherwise NumericalError. Only roots with
    w^2 > 1e-10 count.

    ``diag`` approximates A's diagonal (e_a - e_i for HF orbitals). A root is
    converged when sqrt((|r+|^2 + |r-|^2) / 2) <= ``tol`` for the two residuals
    r+ = (A+B)(X+Y) - w(X-Y), r- = (A-B)(X-Y) - w(X+Y) of the normalized root:
    the residual norm of the full (X; Y) problem. Returns X as ``eigenvectors`` and Y as ``y``, with X^T X - Y^T Y = 1.
    As for :func:`davidson`, these are the lowest converged roots of the
    subspace explored from the starting space; the default diagonal guess is a
    heuristic, so pass a ``guess`` overlapping the wanted roots when ``diag``
    does not order them.

    A ``max_space`` of fewer than about 4 vectors per root converges slowly: each
    collapse of the subspace then discards most of what it had learned.

    Raises ConvergenceError (``err.result`` = last iterate) as :func:`davidson`.
    """
    d, n, max_space = _check_common(diag, nroots, max_space, tol, max_iter)
    opp, opm = (
        _Op(apb_matvec, n, block, "apb_matvec"),
        _Op(amb_matvec, n, block, "amb_matvec"),
    )
    start = _initial_space(d, nroots, guess, max_space)
    out = davidson_casida_from(
        lambda v: (opp(v), opm(v)),
        d,
        start,
        nroots,
        conv_tol=tol,
        max_iter=max_iter,
        max_space=max(max_space, start.shape[1]),
    )
    result = _eigen_result(out, opp, tol)
    xpy, xmy = out["vectors"], out["partners"]
    result.eigenvectors, result.y = 0.5 * (xpy + xmy), 0.5 * (xpy - xmy)
    return _checked("davidson_rpa", out, result, nroots, tol)


class Diis:
    """Pulay DIIS (direct inversion in the iterative subspace).

    ``update(x, err)`` stores the pair and returns the extrapolation
    sum_i c_i x_i with sum_i c_i = 1 minimizing |sum_i c_i err_i|. ``x`` and
    ``err`` are arrays of any shape, or tuples/lists of arrays (e.g.
    ``(F_a, F_b)`` with ``(e_a, e_b)``, or ``(t1, t2)``); the result has the
    structure of ``x``. The error inner product is the sum over all parts.
    Entries are real or complex, the same from one call to the next.

    Keeps the last ``max_vecs`` pairs; returns ``x`` unchanged until ``start``
    pairs are stored. When the errors are linearly dependent, the step leaves
    out the oldest pairs until they are not (``x`` itself if even the newest
    two are).
    """

    def __init__(self, max_vecs: int = 8, start: int = 1):
        if max_vecs < 1:
            raise ValueError(f"max_vecs must be at least 1, got {max_vecs}")
        if start < 1:
            raise ValueError(f"start must be at least 1, got {start}")
        self.max_vecs, self.start = max_vecs, start
        self.reset()

    def reset(self) -> None:
        """Forget every stored pair."""
        self._history = StoreDiis(self.max_vecs)
        self._x_spec: tuple | None = None
        self._e_spec: tuple | None = None

    def __len__(self) -> int:
        return len(self._history)

    @staticmethod
    def _flatten(obj: Any) -> tuple[np.ndarray, tuple]:
        if isinstance(obj, (tuple, list)):
            parts = [np.asarray(p) for p in obj]
            kind = type(obj)
        else:
            parts = [np.asarray(obj)]
            kind = None
        flat = np.concatenate([p.ravel() for p in parts]) if parts else np.zeros(0)
        is_complex = np.iscomplexobj(flat)
        spec = (kind, tuple(p.shape for p in parts), is_complex)
        # A complex vector as its real and imaginary parts: the real dot product
        # is then Re <e_i, e_j>, and the coefficients are real either way.
        flat = flat.astype(complex if is_complex else float)
        return flat.view(float).reshape(1, -1), spec

    @staticmethod
    def _unflatten(flat: np.ndarray, spec: tuple) -> Any:
        kind, shapes, is_complex = spec
        flat = flat.reshape(-1)
        flat = flat.view(complex) if is_complex else flat
        parts, off = [], 0
        for shape in shapes:
            size = int(np.prod(shape, dtype=int))
            parts.append(flat[off : off + size].reshape(shape))
            off += size
        return parts[0] if kind is None else kind(parts)

    def update(self, x: Any, err: Any) -> Any:
        """Store (x, err) and return the DIIS extrapolation (structure of ``x``)."""
        xf, xs = self._flatten(x)
        ef, es = self._flatten(err)
        if self._x_spec is not None and (xs != self._x_spec or es != self._e_spec):
            raise ValueError(
                "Diis.update: x/err structure or shapes changed; call reset() first"
            )
        self._x_spec, self._e_spec = xs, es
        out = self._history.step(xf, ef)
        return x if len(self) < self.start else self._unflatten(out, xs)


def solve_linear(
    matvec: MatVec,
    rhs: np.ndarray,
    *,
    precond: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 100,
    x0: np.ndarray | None = None,
    block: bool = True,
) -> LinearSolveResult:
    """Solve A x = b for symmetric positive-definite A by preconditioned CG.

    ``rhs`` is (n,) or (n, k); the k columns run as independent CG recurrences
    sharing one batched ``matvec`` call per iteration (only the unconverged
    columns are applied). ``precond`` is an approximation to A^{-1}: a callable
    on an (n, 1) column, or an (n,) array taken as A's diagonal (Jacobi; zero
    entries are not divided by). Column j is converged when the TRUE residual
    satisfies ||b_j - A x_j||_2 <= ``tol`` * ||b_j||_2 (a zero column gives
    x_j = 0); the recursive CG residual is checked against A once more before
    it is accepted, and the recurrence restarts from the true residual if it
    drifted. ``max_iter`` counts the iterations of a column over its restarts.

    Raises ConvergenceError (``err.result`` = last iterate) when a column is
    unconverged after ``max_iter`` iterations, NumericalError on a direction of
    non-positive curvature (A is not positive definite), ValueError on bad
    arguments.
    """
    b = np.asarray(rhs, dtype=float)
    vector = b.ndim == 1
    if vector:
        b = b[:, None]
    if b.ndim != 2:
        raise ValueError(f"rhs must be (n,) or (n, k), got shape {np.shape(rhs)}")
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter}")
    n, k = b.shape
    op = _Op(matvec, n, block)
    approx: dict[str, Any] = {}
    if callable(precond):

        def apply_m(r):
            z = np.asarray(precond(r), dtype=float)
            if z.shape != r.shape:
                raise ValueError(f"precond returned shape {z.shape} for {r.shape}")
            return z

        approx["precond"] = apply_m
    elif precond is not None:
        pd = np.asarray(precond, dtype=float).reshape(-1)
        if pd.shape != (n,):
            raise ValueError(f"precond diagonal has shape {pd.shape}, expected ({n},)")
        approx["diag"] = np.where(pd != 0.0, pd, 1.0)

    # Solve for b_j / ||b_j|| (A is linear) so tiny or huge right-hand sides
    # neither underflow nor overflow the CG inner products; scaled back at return.
    # The largest |component| (not the 2-norm, which overflows to inf for entries
    # near the float limit) is finite for every finite rhs.
    colscale = np.max(np.abs(b), axis=0) if n else np.zeros(k)
    colscale = np.where(colscale > 0.0, colscale, 1.0)  # zero column: unscaled
    b = b / colscale
    target = tol * _colnorm(b)
    x, r = np.zeros((n, k)), b.copy()
    if x0 is not None:
        # The start is used where it is finite once divided by colscale and its
        # residual can be squared; other columns start from zero.
        with np.errstate(all="ignore"):
            warm = np.array(x0, dtype=float).reshape(n, k) / colscale
            residual = b - op(warm)
            good = np.isfinite(warm).all(axis=0)
            good &= np.isfinite(np.sum(residual**2, axis=0))
        x[:, good], r[:, good] = warm[:, good], residual[:, good]
    rnorm = _colnorm(r)
    conv = rnorm <= target
    steps = np.zeros(k, dtype=int)
    # Each round solves A d = r for the corrections of the columns still open,
    # which continues their iteration, and forms their true residuals.
    while (todo := np.flatnonzero(~conv & (steps < max_iter))).size:
        out = pcg_block(
            op,
            r[:, todo],
            target[todo].tolist(),
            (max_iter - steps[todo]).tolist(),
            **approx,
        )
        for j, end, pap in zip(todo, out["ends"], out["curvatures"]):
            if end == "breakdown":
                raise NumericalError(
                    f"solve_linear: numerical breakdown, p.Ap = {pap} (column {j})"
                )
            if end == "curvature":
                raise NumericalError(
                    f"solve_linear: non-positive curvature p.Ap = {pap:.3e} "
                    f"(column {j}); the operator is not positive definite"
                )
        taken = np.asarray(out["iterations"], dtype=int)
        x[:, todo] += out["x"]
        steps[todo] += taken
        r[:, todo] = b[:, todo] - op(x[:, todo])
        rnorm[todo] = _colnorm(r[:, todo])
        # No step taken: the solver finds the true residual within the target.
        conv[todo] = (rnorm[todo] <= target[todo]) | (taken == 0)
    xs = x * colscale
    result = LinearSolveResult(
        xs[:, 0] if vector else xs,
        conv,
        rnorm * colscale,
        int(steps.max(initial=0)),
        op.count,
    )
    if not conv.all():
        raise _not_converged(
            f"solve_linear did not converge in {max_iter} iterations "
            f"({int((~conv).sum())} of {k} columns above tol {tol:.1e} relative, "
            f"max residual {result.residual_norms.max():.2e})",
            result,
        )
    return result
