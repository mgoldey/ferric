"""Orbital-space building blocks for writing correlated and response methods.

The ``AoIntegrals`` blocks speak AOs; a method speaks occupied and virtual
orbitals. The objects here hold that translation once, so a method script
does not re-derive it:

* :class:`Reference`: a closed-shell set of canonical orbitals (coefficients,
  energies, the occupied count) with the occupied/virtual slices, the
  orbital-energy denominators, and the maps between ov amplitudes and AO
  matrices that an integral-direct response product needs
  (:meth:`Reference.transition_densities`, :meth:`Reference.ov_part`,
  :meth:`Reference.vo_part`).
* :class:`ThreeIndex`: a three-index factor of the MO integrals,
  ``(pq|rs) = sum_P B[P,p,q] B[P,r,s]``, in its oo, ov and vv blocks, built
  density-fitted (``df_mo``) or exactly (an eigenvalue factorization of the
  ``ao2mo`` tensor, small bases only).
* :func:`stream_ov`: the ov block streamed from ``AoIntegrals.df_mo_batches``
  into a disk-backed ``numpy.memmap``, for methods that read it batch by batch.

Conventions are the blocks': Bohr, Hartree, AOs in ferric's shell order,
chemists' notation for integrals. Pure numpy; every contraction that matters
goes through :func:`ferric.tensor.contract`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tensor import contract

__all__ = ["Reference", "ThreeIndex", "stream_ov"]


@dataclass(frozen=True)
class Reference:
    """Closed-shell canonical orbitals: ``mo_coeff`` (nao, nmo), ``mo_energy``
    (nmo,) in ascending order, and ``nocc`` doubly occupied orbitals."""

    mo_coeff: np.ndarray
    mo_energy: np.ndarray
    nocc: int

    def __post_init__(self):
        c = np.ascontiguousarray(self.mo_coeff, dtype=np.float64)
        e = np.ascontiguousarray(self.mo_energy, dtype=np.float64)
        if c.ndim != 2 or e.shape != (c.shape[1],):
            raise ValueError(
                f"mo_coeff must be (nao, nmo) and mo_energy (nmo,), got {c.shape} and {e.shape}"
            )
        if not 0 < self.nocc < c.shape[1]:
            raise ValueError(f"nocc must be in (0, nmo={c.shape[1]}), got {self.nocc}")
        object.__setattr__(self, "mo_coeff", c)
        object.__setattr__(self, "mo_energy", e)

    @classmethod
    def from_result(cls, result, ints) -> Reference:
        """From an RHF or RKS result (``mo_coefficients()``,
        ``orbital_energies()``) and the ``AoIntegrals`` of the same molecule and
        basis set.

        The occupied count is ``ints.nelec // 2``: the electrons the SCF
        occupies, after an ECP has removed its core electrons. A ``Molecule``
        does not know the basis set's ECP (``Molecule.nelec()`` of HI is 54;
        in def2-SVP the SCF occupies 26), so it is not accepted here.
        """
        nelec = getattr(ints, "nelec", None)
        if not isinstance(nelec, int):
            raise TypeError(
                "Reference.from_result needs the AoIntegrals of the molecule and basis "
                f"set (for its ECP-aware nelec), got {type(ints).__name__}"
            )
        if nelec % 2:
            raise ValueError(
                f"Reference is closed-shell; the SCF has {nelec} electrons"
            )
        return cls(result.mo_coefficients(), result.orbital_energies(), nelec // 2)

    @property
    def nao(self) -> int:
        return self.mo_coeff.shape[0]

    @property
    def nmo(self) -> int:
        return self.mo_coeff.shape[1]

    @property
    def nvir(self) -> int:
        return self.nmo - self.nocc

    @property
    def c_occ(self) -> np.ndarray:
        return self.mo_coeff[:, : self.nocc]

    @property
    def c_vir(self) -> np.ndarray:
        return self.mo_coeff[:, self.nocc :]

    @property
    def e_occ(self) -> np.ndarray:
        return self.mo_energy[: self.nocc]

    @property
    def e_vir(self) -> np.ndarray:
        return self.mo_energy[self.nocc :]

    def excitation_gaps(self) -> np.ndarray:
        """e_a - e_i as a flat (nocc*nvir,) vector, ia order: the diagonal of
        the zeroth-order response matrix (a Davidson preconditioner)."""
        return (self.e_vir[None, :] - self.e_occ[:, None]).reshape(-1)

    def denominators(self, layout: str = "ijab") -> np.ndarray:
        """e_i + e_j - e_a - e_b (negative), as a 4-index array in ``layout``
        ("ijab" or "iajb")."""
        eia = self.e_occ[:, None] - self.e_vir[None, :]
        if layout == "ijab":
            return eia[:, None, :, None] + eia[None, :, None, :]
        if layout == "iajb":
            return eia[:, :, None, None] + eia[None, None, :, :]
        raise ValueError(f"layout must be 'ijab' or 'iajb', not {layout!r}")

    def _ov_block(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        n = self.nocc * self.nvir
        if x.shape[0] != n or x.ndim not in (1, 2):
            raise ValueError(
                f"expected ov amplitudes of shape ({n},) or ({n}, k), got {x.shape}"
            )
        return x.reshape(self.nocc, self.nvir, -1)

    def transition_densities(self, x: np.ndarray) -> np.ndarray:
        """AO transition densities D_k = C_v X_k^T C_o^T, shape (k, nao, nao),
        of ov amplitudes ``x`` ((nocc*nvir,) or (nocc*nvir, k), ia order).

        Not symmetric: pass them to ``AoIntegrals.jk(d, hermi=0)``. With J and K
        of D, ``ov_part(J)`` is (ia|jb) x_jb, ``ov_part(K)`` is (ib|ja) x_jb and
        ``vo_part(K)`` is (ij|ab) x_jb.
        """
        xs = self._ov_block(x)
        return contract("va,iak,ui->kvu", self.c_vir, xs, self.c_occ)

    def ov_part(self, m: np.ndarray) -> np.ndarray:
        """(C_o^T M_k C_v)_ia for a (k, nao, nao) stack, as (nocc*nvir, k)."""
        m = _stack(m)
        out = contract("ui,kuv,va->iak", self.c_occ, m, self.c_vir)
        return out.reshape(self.nocc * self.nvir, -1)

    def vo_part(self, m: np.ndarray) -> np.ndarray:
        """(C_v^T M_k C_o)_ai, transposed to ia, for a (k, nao, nao) stack, as
        (nocc*nvir, k)."""
        m = _stack(m)
        out = contract("va,kvu,ui->iak", self.c_vir, m, self.c_occ)
        return out.reshape(self.nocc * self.nvir, -1)


def _stack(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    if m.ndim == 2:
        return m[None]
    if m.ndim != 3:
        raise ValueError(f"expected (nao, nao) or (k, nao, nao), got {m.shape}")
    return m


@dataclass(frozen=True)
class ThreeIndex:
    """(pq|rs) = sum_P B[P,p,q] B[P,r,s], held by orbital block: ``oo``
    (naux, nocc, nocc), ``ov`` (naux, nocc, nvir), ``vv`` (naux, nvir, nvir)."""

    oo: np.ndarray
    ov: np.ndarray
    vv: np.ndarray

    @classmethod
    def density_fitted(cls, ints, aux, ref: Reference) -> ThreeIndex:
        """The RI fit ``AoIntegrals.df_mo`` builds (the drivers' integrals)."""
        co, cv = ref.c_occ, ref.c_vir
        return cls(
            ints.df_mo(aux, co, co), ints.df_mo(aux, co, cv), ints.df_mo(aux, cv, cv)
        )

    @classmethod
    def exact(cls, ints, ref: Reference, cutoff: float = 1e-13) -> ThreeIndex:
        """An exact factor of the MO ``ao2mo`` tensor (small bases only).

        The (pq, rs) supermatrix is symmetric positive semidefinite; its
        eigenvectors with eigenvalue above ``cutoff`` times the largest give
        B = sqrt(w) V^T, reproducing (pq|rs) to round-off. Holds nmo^4 floats.
        """
        c, n = ref.mo_coeff, ref.nmo
        g = ints.ao2mo(c, c, c, c).reshape(n * n, n * n)
        w, v = np.linalg.eigh(0.5 * (g + g.T))
        keep = w > cutoff * w[-1]
        b = (v[:, keep] * np.sqrt(w[keep])).T.reshape(-1, n, n)
        o, vv = slice(0, ref.nocc), slice(ref.nocc, n)
        return cls(b[:, o, o].copy(), b[:, o, vv].copy(), b[:, vv, vv].copy())

    @property
    def naux(self) -> int:
        return self.ov.shape[0]

    def ovov(self) -> np.ndarray:
        """(ia|jb) as g[i, a, j, b]."""
        return contract("Pia,Pjb->iajb", self.ov, self.ov)


def stream_ov(ints, aux, ref: Reference, path, *, max_gb=None, batch_size=None):
    """Write ``df_mo(aux, C_occ, C_vir)`` to an ``.npy`` memmap at ``path``,
    batch by batch from ``AoIntegrals.df_mo_batches``.

    Returns ``(store, bounds, plan)``: the (naux, nocc, nvir) memmap (opened
    read-write; delete it before removing the file), the list of occupied
    ``(i0, i1)`` batches as streamed, and the iterator's planner record
    ``{"path", "batch_size", "peak_gb", "n_batches"}``. Peak memory is the
    iterator's (two batches), not the tensor's.
    """
    it = ints.df_mo_batches(
        aux, ref.c_occ, ref.c_vir, max_gb=max_gb, batch_size=batch_size
    )
    store = np.lib.format.open_memmap(
        Path(path), mode="w+", dtype=np.float64, shape=(it.naux, ref.nocc, ref.nvir)
    )
    bounds = []
    for i0, i1, b in it:
        store[:, i0:i1, :] = b
        bounds.append((i0, i1))
    store.flush()
    plan = {
        "path": it.path,
        "batch_size": it.batch_size,
        "peak_gb": it.peak_gb,
        "n_batches": len(bounds),
    }
    return store, bounds, plan
