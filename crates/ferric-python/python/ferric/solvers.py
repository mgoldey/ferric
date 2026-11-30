"""Iterative solvers for methods written in numpy on ferric's building blocks.

The three loops every Python method author otherwise rewrites:

* :func:`davidson` -- block Davidson for the lowest eigenpairs of a matrix
  given only as a matrix-vector product (CIS/TDA, CI, EOM, stability), and
  :func:`davidson_rpa` -- the same for full (non-TDA) TDHF/RPA, solved in the
  Hermitian reduced form of Stratmann, Scuseria and Frisch.
* :class:`Diis` -- Pulay DIIS extrapolation of arrays, or of tuples/lists of
  arrays (``(F_a, F_b)``, ``(t1, t2)``).
* :func:`solve_linear` -- preconditioned conjugate gradient for symmetric
  positive-definite operators, several right-hand sides at once (CPHF, Z-vector).

Pure numpy; no ferric call is made here, so the operators can be built on
``AoIntegrals.jk``, ``df_jk``, ``ao2mo`` or anything else.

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

try:  # inside the ferric package: the extension's typed exception classes
    from .ferric import ConvergenceError, NumericalError
except ImportError:  # loaded as a standalone file (no extension): same bases

    class ConvergenceError(RuntimeError):  # type: ignore[no-redef]
        """Stand-in for ferric.ConvergenceError when the extension is absent."""

    class NumericalError(RuntimeError):  # type: ignore[no-redef]
        """Stand-in for ferric.NumericalError when the extension is absent."""


__all__ = [
    "DavidsonResult",
    "Diis",
    "LinearSolveResult",
    "davidson",
    "davidson_rpa",
    "solve_linear",
]

# A new direction whose norm falls below this after two Gram-Schmidt passes
# (relative to its norm before them) is linearly dependent on the subspace.
LINDEP = 1e-10
# Smallest |theta - diag| the Jacobi preconditioner divides by.
_DENOM_FLOOR = 1e-8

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
    ``n_restart`` subspace collapses (each costs :func:`davidson_rpa` one
    extra A+B and one A-B call on the collapsed basis; :func:`davidson` none).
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


def _orthonormalize(new: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Columns of ``new`` made orthonormal to ``basis`` and to each other.

    Two passes of (block) classical Gram-Schmidt per vector; a vector whose norm
    drops below LINDEP of its starting norm is dropped as linearly dependent.
    """
    kept: list[np.ndarray] = []
    for i in range(new.shape[1]):
        t = new[:, i]
        norm0 = np.linalg.norm(t)
        if not np.isfinite(norm0) or norm0 == 0.0:
            continue
        t = t / norm0
        q = np.column_stack([basis, *kept]) if kept else basis
        for _ in range(2):
            if q.shape[1]:
                t = t - q @ (q.T @ t)
        norm = np.linalg.norm(t)
        if norm > LINDEP:
            kept.append(t / norm)
    return np.column_stack(kept) if kept else np.zeros((new.shape[0], 0))


def _colnorm(m: np.ndarray) -> np.ndarray:
    """Column 2-norms computed on max-abs-scaled columns (no under/overflow)."""
    s = np.max(np.abs(m), axis=0) if m.shape[0] else np.zeros(m.shape[1])
    safe = np.where(s > 0.0, s, 1.0)
    return s * np.sqrt(np.sum((m / safe) ** 2, axis=0))


def _precondition(r: np.ndarray, theta: np.ndarray, diag: np.ndarray) -> np.ndarray:
    """Jacobi correction r / (theta - diag), with |denominator| floored."""
    denom = theta[None, :] - diag[:, None]
    small = np.abs(denom) < _DENOM_FLOOR
    denom[small] = np.where(denom[small] < 0.0, -_DENOM_FLOOR, _DENOM_FLOOR)
    return r / denom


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
    v = _orthonormalize(g, np.zeros((n, 0)))
    if v.shape[1] < nroots:
        raise ValueError(
            "guess vectors are linearly dependent (fewer than nroots remain)"
        )
    return v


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
    ||A x - w x||_2 < ``tol`` for its unit eigenvector x. When the subspace
    would exceed ``max_space`` (default max(6 nroots, 2 nroots + 20), capped at
    n) it collapses onto the current Ritz vectors.

    The result is the ``nroots`` lowest converged Ritz pairs of the subspace
    explored from the starting space -- the lowest eigenpairs of A only if that
    space overlaps them. The default unit-vector guess on the smallest ``diag``
    entries is a heuristic: if it spans an invariant subspace of A that misses
    a lower eigenvector, the iteration converges (zero residual) on the higher
    root it holds. Pass a ``guess`` overlapping the wanted roots when the
    diagonal does not order them.

    ``symmetric=False`` handles a non-symmetric A with a real spectrum: right
    eigenvectors, eigenvalues sorted by real part, real parts returned. It
    picks the lowest real parts, so for the full TDHF/RPA matrix
    (A B; -B -A), whose spectrum is +-w, use :func:`davidson_rpa` instead.

    Raises ConvergenceError (``err.result`` = the last iterate) if any root is
    unconverged after ``max_iter`` iterations, or the iteration stalls with no
    new independent direction.
    """
    d, n, max_space = _check_common(diag, nroots, max_space, tol, max_iter)
    op = _Op(matvec, n, block)
    v = _initial_space(d, nroots, guess, max_space)
    av = op(v)
    result, n_restart = None, 0
    for it in range(1, max_iter + 1):
        h = v.T @ av
        if symmetric:
            theta, s = np.linalg.eigh(0.5 * (h + h.T))
            theta, s = theta[:nroots], s[:, :nroots]
        else:
            w, s = np.linalg.eig(h)
            order = np.argsort(w.real, kind="stable")[:nroots]
            theta, s = w.real[order], s[:, order].real
            s = s / np.linalg.norm(s, axis=0)
        x, ax = v @ s, av @ s
        if not symmetric:
            norms = np.linalg.norm(x, axis=0)
            x, ax = x / norms, ax / norms
        r = ax - x * theta
        rnorm = np.linalg.norm(r, axis=0)
        conv = rnorm < tol
        result = DavidsonResult(
            theta.copy(), x, conv, rnorm, it, op.count, n_restart=n_restart
        )
        if conv.all():
            return result
        if it == max_iter:  # budget spent: no trial block whose product is unused
            break
        t = _precondition(r[:, ~conv], theta[~conv], d)
        if v.shape[1] + t.shape[1] > max_space:
            # Collapse onto the Ritz vectors (QR keeps V orthonormal and A V consistent).
            q, rq = np.linalg.qr(x)
            v, av = q, np.linalg.solve(rq.T, ax.T).T
            n_restart += 1
        t = _orthonormalize(t, v)
        if t.shape[1] == 0:
            raise _not_converged(
                f"davidson stalled after {it} iterations: no new independent direction "
                f"(max residual {rnorm.max():.2e}, tol {tol:.1e})",
                result,
            )
        v = np.hstack([v, t])
        av = np.hstack([av, op(t)])
    raise _not_converged(
        f"davidson did not converge in {max_iter} iterations "
        f"({int((~result.converged).sum())} of {nroots} roots above tol {tol:.1e}, "
        f"max residual {result.residual_norms.max():.2e})",
        result,
    )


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
    serves both; the reduced problem is the symmetric
    (V^T(A-B)V)^{1/2} (V^T(A+B)V) (V^T(A-B)V)^{1/2} z = w^2 z (Stratmann,
    Scuseria, Frisch, JCP 109, 8218 (1998)). A - B must be positive definite
    (a stable reference); otherwise NumericalError.

    ``diag`` approximates A's diagonal (e_a - e_i for HF orbitals). A root is
    converged when sqrt(|r+|^2 + |r-|^2) / sqrt(|X+Y|^2 + |X-Y|^2) < ``tol``
    for the two residuals r+ = (A+B)(X+Y) - w(X-Y), r- = (A-B)(X-Y) - w(X+Y).
    Returns X as ``eigenvectors`` and Y as ``y``, with X^T X - Y^T Y = 1.
    As for :func:`davidson`, these are the lowest converged roots of the
    subspace explored from the starting space; the default diagonal guess is a
    heuristic, so pass a ``guess`` overlapping the wanted roots when ``diag``
    does not order them.

    Raises ConvergenceError (``err.result`` = last iterate) as :func:`davidson`.
    """
    d, n, max_space = _check_common(diag, nroots, max_space, tol, max_iter)
    opp, opm = (
        _Op(apb_matvec, n, block, "apb_matvec"),
        _Op(amb_matvec, n, block, "amb_matvec"),
    )
    v = _initial_space(d, nroots, guess, max_space)
    pv, mv = opp(v), opm(v)
    result, n_restart = None, 0
    for it in range(1, max_iter + 1):
        hp = v.T @ pv
        hm = v.T @ mv
        hp, hm = 0.5 * (hp + hp.T), 0.5 * (hm + hm.T)
        lam, u = np.linalg.eigh(hm)
        if lam.min() <= 1e-12 * max(1.0, abs(lam).max()):
            raise NumericalError(
                f"davidson_rpa: A - B is not positive definite in the subspace "
                f"(smallest eigenvalue {lam.min():.3e}); the reference is unstable"
            )
        hm_half = (u * np.sqrt(lam)) @ u.T
        w2, z = np.linalg.eigh(hm_half @ hp @ hm_half)
        w2, z = w2[:nroots], z[:, :nroots]
        if w2.min() <= 0.0:
            raise NumericalError(
                f"davidson_rpa: non-positive w^2 = {w2.min():.3e}; A + B is not positive "
                "definite (the reference is unstable)"
            )
        w = np.sqrt(w2)
        p = hm_half @ z  # X + Y in the subspace
        m = (hp @ p) / w  # X - Y
        xpy, xmy = v @ p, v @ m
        rp = pv @ p - xmy * w
        rm = mv @ m - xpy * w
        scale = np.sqrt(np.sum(xpy**2, axis=0) + np.sum(xmy**2, axis=0))
        rnorm = np.sqrt(np.sum(rp**2, axis=0) + np.sum(rm**2, axis=0)) / scale
        conv = rnorm < tol
        # Normalize (X+Y).(X-Y) = X.X - Y.Y = 1.
        c = np.sqrt(np.sum(xpy * xmy, axis=0))
        xv, yv = 0.5 * (xpy + xmy) / c, 0.5 * (xpy - xmy) / c
        result = DavidsonResult(
            w.copy(), xv, conv, rnorm, it, opp.count, y=yv, n_restart=n_restart
        )
        if conv.all():
            return result
        if it == max_iter:  # budget spent: no trial block whose product is unused
            break
        tp = _precondition(rp[:, ~conv], w[~conv], d)
        tm = _precondition(rm[:, ~conv], w[~conv], d)
        # Interleaved per root, so truncating to the free capacity keeps whole roots.
        t = np.stack([tp, tm], axis=2).reshape(n, -1)
        if v.shape[1] + t.shape[1] > max_space:
            # Collapse onto span(X+Y, X-Y), which is rank deficient when a root
            # has Y = 0. Truncating a QR there is wrong twice over: a dropped
            # row of R can be nonzero in a kept column, so Q[:, keep] neither
            # spans the kept columns nor has products old_products @ R^-1.
            # Gram-Schmidt with dependency dropping spans them exactly, and
            # the products are recomputed on that basis.
            v = _orthonormalize(
                np.stack([xpy, xmy], axis=2).reshape(n, -1), np.zeros((n, 0))
            )
            # Reserve room for corrections (up to nroots of them): keep a leading
            # prefix (whole roots, X+Y then X-Y) of the restart basis, never fewer than nroots
            # columns (max_space >= 2 nroots), so the subspace stays <= max_space.
            keep = max(nroots, max_space - min(t.shape[1], nroots))
            v = v[:, :keep]
            pv, mv = opp(v), opm(v)
            n_restart += 1
        t = _orthonormalize(t, v)[:, : max_space - v.shape[1]]
        if t.shape[1] == 0:
            raise _not_converged(
                f"davidson_rpa stalled after {it} iterations: no new independent direction "
                f"(max residual {rnorm.max():.2e}, tol {tol:.1e})",
                result,
            )
        v = np.hstack([v, t])
        pv, mv = np.hstack([pv, opp(t)]), np.hstack([mv, opm(t)])
    raise _not_converged(
        f"davidson_rpa did not converge in {max_iter} iterations "
        f"({int((~result.converged).sum())} of {nroots} roots above tol {tol:.1e}, "
        f"max residual {result.residual_norms.max():.2e})",
        result,
    )


class Diis:
    """Pulay DIIS (direct inversion in the iterative subspace).

    ``update(x, err)`` stores the pair and returns the extrapolation
    sum_i c_i x_i with sum_i c_i = 1 minimizing |sum_i c_i err_i|. ``x`` and
    ``err`` are arrays of any shape, or tuples/lists of arrays (e.g.
    ``(F_a, F_b)`` with ``(e_a, e_b)``, or ``(t1, t2)``); the result has the
    structure of ``x``. The error inner product is the sum over all parts.

    Keeps the last ``max_vecs`` pairs; returns ``x`` unchanged until ``start``
    pairs are stored. An ill-conditioned or singular B matrix drops the oldest
    pair (permanently) until the system is well conditioned.
    """

    COND_MAX = 1e12

    def __init__(self, max_vecs: int = 8, start: int = 1):
        if max_vecs < 1:
            raise ValueError(f"max_vecs must be at least 1, got {max_vecs}")
        if start < 1:
            raise ValueError(f"start must be at least 1, got {start}")
        self.max_vecs, self.start = max_vecs, start
        self.reset()

    def reset(self) -> None:
        """Forget every stored pair."""
        self._xs: list[np.ndarray] = []
        self._errs: list[np.ndarray] = []
        self._x_spec: tuple | None = None
        self._e_spec: tuple | None = None

    def __len__(self) -> int:
        return len(self._xs)

    @staticmethod
    def _flatten(obj: Any) -> tuple[np.ndarray, tuple]:
        if isinstance(obj, (tuple, list)):
            parts = [np.asarray(p) for p in obj]
            kind = type(obj)
        else:
            parts = [np.asarray(obj)]
            kind = None
        spec = (kind, tuple(p.shape for p in parts))
        flat = np.concatenate([p.ravel() for p in parts]) if parts else np.zeros(0)
        return flat, spec

    @staticmethod
    def _unflatten(flat: np.ndarray, spec: tuple) -> Any:
        kind, shapes = spec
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
        self._xs.append(xf.copy())
        self._errs.append(ef.copy())
        if len(self._xs) > self.max_vecs:
            del self._xs[0], self._errs[0]
        if len(self._xs) < self.start:
            return x
        while len(self._xs) > 1:
            coef = self._coefficients()
            if coef is not None:
                break
            del self._xs[0], self._errs[0]
        else:
            return self._unflatten(self._xs[-1].copy(), xs)
        out = sum(c * v for c, v in zip(coef, self._xs))
        return self._unflatten(np.asarray(out), xs)

    def _coefficients(self) -> np.ndarray | None:
        e = np.array(self._errs)
        if e.dtype.kind in "biu":  # integer products overflow; complex stays complex
            e = e.astype(float)
        be = np.real(e.conj() @ e.T)
        scale = np.max(np.abs(np.diag(be)))
        if not np.isfinite(scale):
            return None
        if scale == 0.0:  # every error is zero: the newest x is exact
            coef = np.zeros(len(e))
            coef[-1] = 1.0
            return coef
        n = len(e)
        b = -np.ones((n + 1, n + 1))
        b[:n, :n] = be / scale
        b[n, n] = 0.0
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0
        try:
            if np.linalg.cond(b) > self.COND_MAX:
                return None
            coef = np.linalg.solve(b, rhs)[:n]
        except np.linalg.LinAlgError:
            return None
        return coef if np.all(np.isfinite(coef)) else None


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
    on an (n, m) block, or an (n,) array taken as A's diagonal (Jacobi; zero
    entries are not divided by). Column j is converged when the TRUE residual
    satisfies ||b_j - A x_j||_2 <= ``tol`` * ||b_j||_2 (a zero column gives
    x_j = 0); the recursive CG residual is checked against A once more before
    it is accepted, and the recurrence restarts from the true residual if it
    drifted.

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
    if precond is None:

        def apply_m(r):
            return r.copy()
    elif callable(precond):

        def apply_m(r):
            z = np.asarray(precond(r), dtype=float)
            if z.shape != r.shape:
                raise ValueError(f"precond returned shape {z.shape} for {r.shape}")
            return z
    else:
        pd = np.asarray(precond, dtype=float).reshape(-1)
        if pd.shape != (n,):
            raise ValueError(f"precond diagonal has shape {pd.shape}, expected ({n},)")
        inv = np.where(pd != 0.0, 1.0 / np.where(pd != 0.0, pd, 1.0), 1.0)

        def apply_m(r):
            return r * inv[:, None]

    # Solve for b_j / ||b_j|| (A is linear) so tiny or huge right-hand sides
    # neither underflow nor overflow the CG inner products; scaled back at return.
    # The largest |component| (not the 2-norm, which overflows to inf for entries
    # near the float limit) is finite for every finite rhs.
    colscale = np.max(np.abs(b), axis=0) if n else np.zeros(k)
    colscale = np.where(colscale > 0.0, colscale, 1.0)  # zero column: unscaled
    b = b / colscale
    bnorm = _colnorm(b)
    target = tol * bnorm
    if x0 is None:
        x = np.zeros((n, k))
        r = b.copy()
    else:
        with np.errstate(all="ignore"):
            x = np.array(x0, dtype=float).reshape(n, k) / colscale
            r = b - op(x)
    rnorm = _colnorm(r)
    conv = rnorm <= target
    z = np.zeros((n, k))
    p = np.zeros((n, k))
    rz = np.zeros(k)
    act = ~conv
    with np.errstate(all="ignore"):
        z[:, act] = apply_m(r[:, act])
        p[:, act] = z[:, act]
        rz[act] = np.sum(r[:, act] * z[:, act], axis=0)
        # A warm start that is finite but overflows once divided by colscale gives a
        # non-finite residual or initial direction; start those columns from zero.
        bad = ~(
            np.isfinite(x).all(axis=0)
            & np.isfinite(r).all(axis=0)
            & np.isfinite(p).all(axis=0)
            & np.isfinite(rz)
        )
    if bad.any():
        x[:, bad] = 0.0
        r[:, bad] = b[:, bad]
        rnorm[bad] = _colnorm(r[:, bad])
        conv[bad] = rnorm[bad] <= target[bad]
        act = ~conv
        bi = np.flatnonzero(bad & act)
        z[:, bad] = 0.0
        p[:, bad] = 0.0
        rz[bad] = 0.0
        z[:, bi] = apply_m(r[:, bi])
        p[:, bi] = z[:, bi]
        rz[bi] = np.sum(r[:, bi] * z[:, bi], axis=0)
    it = 0

    def finish():
        xs = x * colscale
        out = xs[:, 0] if vector else xs
        return LinearSolveResult(out, conv.copy(), rnorm * colscale, it, op.count)

    while it < max_iter and not conv.all():
        it += 1
        act = np.flatnonzero(~conv)
        ap = op(p[:, act])
        pap = np.sum(p[:, act] * ap, axis=0)
        broken = ~np.isfinite(pap)
        if broken.any():
            raise NumericalError(
                f"solve_linear: numerical breakdown, p.Ap = {pap[broken][0]} "
                f"(column {int(act[broken][0])})"
            )
        bad = pap <= 0.0
        if bad.any():
            raise NumericalError(
                f"solve_linear: non-positive curvature p.Ap = {pap[bad].min():.3e} "
                f"(column {int(act[bad][0])}); the operator is not positive definite"
            )
        alpha = rz[act] / pap
        x[:, act] += p[:, act] * alpha
        r[:, act] -= ap * alpha
        rnorm[act] = _colnorm(r[:, act])
        done = act[rnorm[act] <= target[act]]
        if done.size:
            # Accept only on the true residual; restart a drifted recurrence.
            true_r = b[:, done] - op(x[:, done])
            true_n = _colnorm(true_r)
            r[:, done] = true_r
            rnorm[done] = true_n
            ok = true_n <= target[done]
            conv[done[ok]] = True
            restart = done[~ok]
            if restart.size:
                z[:, restart] = apply_m(r[:, restart])
                p[:, restart] = z[:, restart]
                rz[restart] = np.sum(r[:, restart] * z[:, restart], axis=0)
        cont = np.setdiff1d(act, done)
        if cont.size:
            zc = apply_m(r[:, cont])
            rz_new = np.sum(r[:, cont] * zc, axis=0)
            beta = rz_new / rz[cont]
            p[:, cont] = zc + p[:, cont] * beta
            z[:, cont] = zc
            rz[cont] = rz_new
    result = finish()
    if not conv.all():
        raise _not_converged(
            f"solve_linear did not converge in {max_iter} iterations "
            f"({int((~conv).sum())} of {k} columns above tol {tol:.1e} relative, "
            f"max residual {result.residual_norms.max():.2e})",
            result,
        )
    return result
