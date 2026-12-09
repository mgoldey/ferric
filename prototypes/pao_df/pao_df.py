"""Frozen polarized atomic orbitals (PAOs) with density-fitted exchange.

The idea (Lee and Head-Gordon, JCP 107, 9085 (1997); Berghold, Parrinello,
Hutter, JCP 116, 1800 (2002)): give every atom a few functions built only from
its own AOs, about a minimal basis's worth, and run the SCF in that small space.
Here the PAOs are FROZEN: built once, before the SCF, and never optimized. The
SCF is then an ordinary SCF in a fixed contracted basis, so the fitted
three-index factor can be transformed to PAO pairs once,

    B^P_pq = sum_{mu nu} A_mu,p A_nu,q B^P_mu,nu        (ints.df_mo(aux, A, A))

and every exchange build afterwards costs naux * M^2 * nocc instead of
naux * N^2 * nocc (M PAOs, N AOs).

A single full-basis step then corrects for the PAO space (the dual-basis
correction of Liang and Head-Gordon, JPCA 108, 3206 (2004)): one Fock build of
the PAO density P0 in the full basis, one diagonalization, and

    E_db = E[P0] + Tr[(P1 - P0) F[P0]],

with P1 the density of the lowest eigenvectors of F[P0]. E[P1] (one more Fock
build) is reported too: unlike E_db it is variational. Attenuated MP2,
erfc(omega r)/r in the correlation only (Goldey and Head-Gordon, JPCL 3, 3592
(2012)), is evaluated on the orbitals of F[P0], as dual-basis RI-MP2 does.

Three ways to freeze the PAOs, all a per-atom generalized eigenproblem
M_A v = lambda S_AA v on atom A's AO block, keeping the n_A largest:

    "projected"  M_A from atom A's own minimal-basis functions: the minimal AOs
                 projected into the large basis. No SCF at all.
    "minimal"    M_A = S_A,min P_min S_min,A from an SCF in the minimal basis
                 (STO-3G): the molecular density as atom A's functions see it.
    "oracle"     M_A = S_A P_ref S_A from the converged full-basis density. Not
                 a method (it needs the answer), and NOT a bound either: the
                 density's dominant directions on an atom are not the
                 energy-optimal PAOs, and it loses to "projected" (README.md).

M_A has rank about the minimal count for every source, so PAOs beyond it
(--extra) are null-space directions of M_A: whatever eigh returns there.

Run as a script for the tables in README.md. Bohr and Hartree throughout.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.linalg

import ferric

ROOT = Path(__file__).resolve().parents[2]
MOLECULES = ROOT / "testdata" / "molecules"
ANGSTROM_TO_BOHR = 1.0 / 0.529177210903


def minimal_count(z: int) -> int:
    """Functions per atom in a minimal basis (core + valence s, p)."""
    if z <= 2:
        return 1
    if z <= 10:
        return 5
    if z <= 18:
        return 9
    raise ValueError(f"no minimal count for Z={z}")


def _atomic_numbers(mol: ferric.Molecule) -> list[int]:
    z = mol.atomic_numbers
    return list(z() if callable(z) else z)


def atom_blocks(ints: ferric.AoIntegrals, natoms: int) -> list[np.ndarray]:
    """AO indices of each atom, in atom order."""
    owner = np.asarray(ints.ao_atoms())
    return [np.flatnonzero(owner == a) for a in range(natoms)]


def orthogonalizer(s: np.ndarray, lindep: float = 1e-8) -> np.ndarray:
    """Canonical orthogonalizer X, X^T S X = 1, dropping S eigenvalues < lindep."""
    w, v = np.linalg.eigh(s)
    keep = w > lindep
    return v[:, keep] / np.sqrt(w[keep])


# ---------------------------------------------------------------------------
# Building the frozen PAOs
# ---------------------------------------------------------------------------


def paos_from_atom_matrices(
    s: np.ndarray,
    blocks: list[np.ndarray],
    m_atoms: list[np.ndarray],
    counts: list[int],
) -> np.ndarray:
    """A (nao, M), block-diagonal by atom: the counts[a] leading solutions of
    M_a v = lambda S_aa v on each atom's AO block, S_aa-normalized."""
    cols = []
    for idx, m, n in zip(blocks, m_atoms, counts):
        sa = s[np.ix_(idx, idx)]
        _, v = scipy.linalg.eigh(0.5 * (m + m.T), sa)
        a = np.zeros((s.shape[0], n))
        a[idx] = v[:, ::-1][:, :n]
        cols.append(a)
    return np.hstack(cols)


@dataclass
class System:
    """One molecule in the large basis plus everything the PAO builders share."""

    mol: ferric.Molecule
    basis: ferric.BasisSet
    jk_aux: ferric.BasisSet
    ints: ferric.AoIntegrals = field(init=False)
    s: np.ndarray = field(init=False)
    h: np.ndarray = field(init=False)
    blocks: list[np.ndarray] = field(init=False)
    z: list[int] = field(init=False)

    def __post_init__(self) -> None:
        self.ints = ferric.AoIntegrals(self.mol, self.basis)
        self.s, self.h = self.ints.overlap(), self.ints.hcore()
        self.z = _atomic_numbers(self.mol)
        self.blocks = atom_blocks(self.ints, len(self.z))

    @property
    def nocc(self) -> int:
        return self.ints.nelec // 2

    def counts(self, extra: int = 0) -> list[int]:
        """PAOs per atom: the minimal count plus `extra` (capped at the block)."""
        return [
            min(minimal_count(z) + extra, len(idx))
            for z, idx in zip(self.z, self.blocks)
        ]

    def paos(
        self, source: str, extra: int = 0, p_ref: np.ndarray | None = None
    ) -> np.ndarray:
        """Frozen PAO coefficients A (nao, M) from `source` (see module doc)."""
        counts = self.counts(extra)
        if source == "oracle":
            if p_ref is None:
                raise ValueError("oracle PAOs need the full-basis density p_ref")
            ms = [self.s[idx] @ p_ref @ self.s[:, idx] for idx in self.blocks]
            return paos_from_atom_matrices(self.s, self.blocks, ms, counts)
        minimal = ferric.BasisSet.bundled("sto-3g")
        cross = self.ints.overlap_with(minimal)  # (nao, n_min)
        min_ints = ferric.AoIntegrals(self.mol, minimal)
        min_blocks = atom_blocks(min_ints, len(self.z))
        if source == "projected":
            ms = [
                cross[np.ix_(i, j)] @ cross[np.ix_(i, j)].T
                for i, j in zip(self.blocks, min_blocks)
            ]
        elif source == "minimal":
            p_min = ferric.run_rhf(self.mol, minimal).density()
            ms = [cross[i] @ p_min @ cross[i].T for i in self.blocks]
        else:
            raise ValueError(f"unknown PAO source {source!r}")
        return paos_from_atom_matrices(self.s, self.blocks, ms, counts)


# ---------------------------------------------------------------------------
# Density-fitted closed-shell SCF in any (non-orthogonal) basis
# ---------------------------------------------------------------------------


def df_jk(
    b: np.ndarray, dm: np.ndarray, c_occ: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """J and K of the total density dm = 2 c_occ c_occ^T from a fitted factor
    b (naux, n, n): J = B (B : D), K = 2 sum_P (B_P C)(B_P C)^T."""
    naux, n, _ = b.shape
    flat = b.reshape(naux, n * n)
    j = (flat.T @ (flat @ dm.ravel())).reshape(n, n)
    x = (b.reshape(naux * n, n) @ c_occ).reshape(naux, n, -1)  # (P, p, i)
    x = x.transpose(1, 0, 2).reshape(n, -1)
    return j, 2.0 * (x @ x.T)


@dataclass
class ScfResult:
    e_tot: float
    mo_energy: np.ndarray
    mo_coeff: np.ndarray
    dm: np.ndarray
    iterations: int
    k_seconds: float  # wall time in df_jk summed over iterations (numpy, indicative)


def df_rhf(
    b: np.ndarray,
    s: np.ndarray,
    h: np.ndarray,
    nocc: int,
    e_nuc: float,
    dm0: np.ndarray | None = None,
    e_conv: float = 1e-10,
    d_conv: float = 1e-8,
    max_iter: int = 100,
    diis_size: int = 8,
) -> ScfResult:
    """Closed-shell RHF with DIIS on a density-fitted factor in the basis of s.

    Starts from dm0 (projected onto the occupied space of the core
    Hamiltonian's metric) or from the core Hamiltonian."""
    x = orthogonalizer(s)

    def diagonalize(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e, c = np.linalg.eigh(x.T @ f @ x)
        return e, x @ c

    if dm0 is None:
        _, c = diagonalize(h)
    else:
        # Natural orbitals of dm0 in the metric of s: its occupied space.
        w, v = np.linalg.eigh(x.T @ s @ dm0 @ s @ x)
        c = x @ v[:, ::-1]
    c_occ = c[:, :nocc]
    dm = 2.0 * c_occ @ c_occ.T
    e_old, focks, errors, k_seconds = 0.0, [], [], 0.0
    for it in range(1, max_iter + 1):
        t0 = time.perf_counter()
        j, k = df_jk(b, dm, c_occ)
        k_seconds += time.perf_counter() - t0
        f = h + j - 0.5 * k
        e_tot = 0.5 * np.sum(dm * (h + f)) + e_nuc
        err = x.T @ (f @ dm @ s - s @ dm @ f) @ x
        focks, errors = (focks + [f])[-diis_size:], (errors + [err])[-diis_size:]
        nv = len(focks)
        bm = -np.ones((nv + 1, nv + 1))
        bm[nv, nv] = 0.0
        bm[:nv, :nv] = [[np.sum(ei * ej) for ej in errors] for ei in errors]
        rhs = np.zeros(nv + 1)
        rhs[nv] = -1.0
        coef = np.linalg.solve(bm, rhs)[:nv]
        _, c = diagonalize(sum(ci * fi for ci, fi in zip(coef, focks)))
        c_occ = c[:, :nocc]
        dm_new = 2.0 * c_occ @ c_occ.T
        d_change = np.abs(dm_new - dm).max()
        dm = dm_new
        if abs(e_tot - e_old) < e_conv and d_change < d_conv:
            break
        e_old = e_tot
    else:
        raise RuntimeError(f"DF-RHF did not converge in {max_iter} iterations")
    j, k = df_jk(b, dm, c_occ)
    f = h + j - 0.5 * k
    e_mo, c = diagonalize(f)
    return ScfResult(0.5 * np.sum(dm * (h + f)) + e_nuc, e_mo, c, dm, it, k_seconds)


# ---------------------------------------------------------------------------
# The full-basis correction and attenuated MP2
# ---------------------------------------------------------------------------


@dataclass
class Correction:
    e0: float  # E[P0] in the full basis (equals the PAO-SCF energy)
    e_db: float  # E[P0] + Tr[(P1 - P0) F[P0]]
    e_p1: float  # E[P1], variational
    mo_energy: np.ndarray  # eigenvalues of F[P0]
    mo_coeff: np.ndarray  # eigenvectors of F[P0]


def dual_basis_correction(
    sys: System, b_ao: np.ndarray, c_occ: np.ndarray
) -> Correction:
    """One full-basis Fock build of the PAO density, one diagonalization."""
    e_nuc = sys.ints.nuclear_repulsion()
    p0 = 2.0 * c_occ @ c_occ.T
    j, k = df_jk(b_ao, p0, c_occ)
    f0 = sys.h + j - 0.5 * k
    e0 = 0.5 * np.sum(p0 * (sys.h + f0)) + e_nuc
    x = orthogonalizer(sys.s)
    e1, v = np.linalg.eigh(x.T @ f0 @ x)
    c1 = x @ v
    c1_occ = c1[:, : sys.nocc]
    p1 = 2.0 * c1_occ @ c1_occ.T
    e_db = e0 + np.sum((p1 - p0) * f0)
    j1, k1 = df_jk(b_ao, p1, c1_occ)
    e_p1 = 0.5 * np.sum(p1 * (2.0 * sys.h + j1 - 0.5 * k1)) + e_nuc
    return Correction(e0, e_db, e_p1, e1, c1)


def att_mp2_correlation(
    ints: ferric.AoIntegrals,
    ri_aux: ferric.BasisSet,
    mo_coeff: np.ndarray,
    mo_energy: np.ndarray,
    nocc: int,
    omega_per_angstrom: float = 0.420,
) -> float:
    """Closed-shell attenuated RI-MP2 correlation energy, erfc(omega r)/r, on
    canonical orbitals of any Fock matrix. All electrons correlated."""
    co, cv = mo_coeff[:, :nocc], mo_coeff[:, nocc:]
    eo, ev = mo_energy[:nocc], mo_energy[nocc:]
    b = ints.df_mo(
        ri_aux, co, cv, operator="erfc", omega=omega_per_angstrom / ANGSTROM_TO_BOHR
    )
    naux = b.shape[0]
    e = 0.0
    for i in range(nocc):
        bi = b[:, i, :]  # (P, a)
        g = (bi.T @ b.reshape(naux, -1)).reshape(
            cv.shape[1], nocc, cv.shape[1]
        )  # (a, j, b)
        g = g.transpose(1, 0, 2)  # (j, a, b) = (ia|jb)
        denom = eo[i] + eo[:, None, None] - ev[None, :, None] - ev[None, None, :]
        e += np.sum(g * (2.0 * g - g.transpose(0, 2, 1)) / denom)
    return float(e)


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------


@dataclass
class Run:
    label: str
    n: int
    m: int
    naux: int
    nocc: int
    e_ref: float
    iters_ref: int
    k_ref_s: float
    rows: dict  # source -> dict of results


def k_flops(naux: int, n: int, nocc: int) -> float:
    """Multiply-adds of one DF exchange build: B C then X X^T."""
    return 2.0 * naux * n * n * nocc


def run_system(
    sys: System,
    sources: tuple[str, ...] = ("projected", "minimal", "oracle"),
    extra: int = 0,
    ri_aux: ferric.BasisSet | None = None,
    omega_per_angstrom: float = 0.420,
) -> Run:
    """Full-basis DF-RHF reference, then each frozen-PAO route against it."""
    e_nuc = sys.ints.nuclear_repulsion()
    n = sys.s.shape[0]
    b_ao = sys.ints.df_mo(sys.jk_aux, np.eye(n), np.eye(n))
    ref = df_rhf(b_ao, sys.s, sys.h, sys.nocc, e_nuc)
    att_ref = None
    if ri_aux is not None:
        att_ref = att_mp2_correlation(
            sys.ints, ri_aux, ref.mo_coeff, ref.mo_energy, sys.nocc, omega_per_angstrom
        )
    rows = {}
    m = 0
    for source in sources:
        a = sys.paos(source, extra=extra, p_ref=ref.dm)
        m = a.shape[1]
        b_pao = sys.ints.df_mo(sys.jk_aux, a, a)
        pao = df_rhf(b_pao, a.T @ sys.s @ a, a.T @ sys.h @ a, sys.nocc, e_nuc)
        corr = dual_basis_correction(sys, b_ao, a @ pao.mo_coeff[:, : sys.nocc])
        row = {
            "e_pao": pao.e_tot,
            "e0_full": corr.e0,
            "e_db": corr.e_db,
            "e_p1": corr.e_p1,
            "iters": pao.iterations,
            "k_s": pao.k_seconds,
        }
        if ri_aux is not None:
            row["e_att"] = att_mp2_correlation(
                sys.ints,
                ri_aux,
                corr.mo_coeff,
                corr.mo_energy,
                sys.nocc,
                omega_per_angstrom,
            )
        rows[source] = row
    out = Run(
        label="",
        n=n,
        m=m,
        naux=b_ao.shape[0],
        nocc=sys.nocc,
        e_ref=ref.e_tot,
        iters_ref=ref.iterations,
        k_ref_s=ref.k_seconds,
        rows=rows,
    )
    out.att_ref = att_ref  # type: ignore[attr-defined]
    return out


def split_dimer(
    mol: ferric.Molecule, n_first: int
) -> tuple[ferric.Molecule, ferric.Molecule]:
    """The two monomers of a dimer, first n_first atoms and the rest, at the
    dimer geometry (no ghost functions: attenuated MP2 is used without
    counterpoise)."""
    sym = list(mol.symbols() if callable(mol.symbols) else mol.symbols)
    xyz = np.asarray(mol.coords() if callable(mol.coords) else mol.coords)
    a = ferric.Molecule.from_arrays(sym[:n_first], xyz[:n_first])
    b = ferric.Molecule.from_arrays(sym[n_first:], xyz[n_first:])
    return a, b


MH = 627.509474  # kcal/mol per Hartree


def interaction_table(basis: str, jk_aux: str, ri_aux: str, extra: int) -> None:
    """S22 water dimer: HF and HF + att-MP2 interaction energies per route."""
    dimer = ferric.Molecule.from_xyz(str(MOLECULES / "s22" / "water_dimer.xyz"))
    bs, jk, ri = (ferric.BasisSet.bundled(x) for x in (basis, jk_aux, ri_aux))
    parts = [dimer, *split_dimer(dimer, 3)]
    runs = [run_system(System(m, bs, jk), extra=extra, ri_aux=ri) for m in parts]

    def e_int(get) -> float:
        d, a, b = (get(r) for r in runs)
        return (d - a - b) * MH

    print(
        f"\nWater dimer (S22), {basis}, JK fit {jk_aux}, RI fit {ri_aux}, extra={extra}"
    )
    print(f"{'route':<12}{'E_int HF':>12}{'E_int HF+attMP2':>18}   kcal/mol")
    print(
        f"{'full basis':<12}{e_int(lambda r: r.e_ref):>12.3f}"
        f"{e_int(lambda r: r.e_ref + r.att_ref):>18.3f}"
    )
    for src in runs[0].rows:
        print(
            f"{src + ' +DB':<12}{e_int(lambda r: r.rows[src]['e_db']):>12.3f}"
            f"{e_int(lambda r: r.rows[src]['e_db'] + r.rows[src]['e_att']):>18.3f}"
        )


def energy_table(names: list[str], basis: str, jk_aux: str, extra: int) -> None:
    """Total-energy errors (mEh) of each route, plus sizes and K costs."""
    bs, jk = ferric.BasisSet.bundled(basis), ferric.BasisSet.bundled(jk_aux)
    print(
        f"\n{basis}, JK fit {jk_aux}, extra={extra}: errors vs full-basis DF-RHF, mEh"
    )
    print(
        f"{'molecule':<14}{'N':>5}{'M':>5}{'naux':>6}{'(N/M)^2':>9}  "
        f"{'source':<10}{'PAO':>9}{'+DB':>9}{'E[P1]':>9}{'it':>4}{'it_ref':>7}"
    )
    for name in names:
        mol = ferric.Molecule.from_xyz(str(MOLECULES / name))
        r = run_system(System(mol, bs, jk), extra=extra)
        for i, (src, row) in enumerate(r.rows.items()):
            head = (
                f"{name.removesuffix('.xyz'):<14}{r.n:>5}{r.m:>5}{r.naux:>6}{(r.n / r.m) ** 2:>9.1f}  "
                if i == 0
                else " " * 41
            )
            print(
                f"{head}{src:<10}{(row['e_pao'] - r.e_ref) * 1e3:>9.2f}"
                f"{(row['e_db'] - r.e_ref) * 1e3:>9.3f}{(row['e_p1'] - r.e_ref) * 1e3:>9.3f}"
                f"{row['iters']:>4}{r.iters_ref:>7}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="aug-cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--ri-aux", default="aug-cc-pvdz-rifit")
    ap.add_argument("--extra", type=int, default=0, help="PAOs per atom beyond minimal")
    ap.add_argument(
        "--molecules",
        nargs="*",
        default=["water.xyz", "nh3.xyz", "methane.xyz", "h2co.xyz", "benzene.xyz"],
    )
    ap.add_argument("--no-dimer", action="store_true")
    args = ap.parse_args()
    energy_table(args.molecules, args.basis, args.jk_aux, args.extra)
    if not args.no_dimer:
        interaction_table(args.basis, args.jk_aux, args.ri_aux, args.extra)


if __name__ == "__main__":
    main()
