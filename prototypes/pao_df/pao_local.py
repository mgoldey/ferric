"""A screened full-basis correction step for the PAO route.

pao_scale.py found that the PAO-space SCF is cheap but the correction to the
full basis is not: one full-basis Fock build for the dual-basis energy (+DB)
and one more for E[P1], each with ferric's RI-K over the whole molecule. From
C16 on (aug-cc-pVDZ) those two builds cost more than the whole PAO SCF, and
their 3-index tensor no longer fits in memory.

Here the correction step is built from pieces whose cost grows linearly with
chain length:

  J   ferric's Split-RI-J (`AoIntegrals.split_ri_j`): no stored 3-index
      tensor, integrals recomputed in contracted form, shell pairs screened.
      Its cost grows faster than linearly but its memory does not.

  K   local density fitting over localized occupied orbitals (in the spirit
      of Polly, Werner, Manby and Knowles, Mol. Phys. 102, 2311 (2004)):
          K = 2 sum_i |mu i)(i nu|,   (mu i|nu i) ~ sum_PQ (mu i|P)[V_F^-1]_PQ(Q|nu i)
      with two domains per orbital i, both atoms within a radius of the atoms
      that carry the orbital:
        F(i), radius `fit_radius`: the fitting functions P, Q (ferric's
             `df_mo_domain`);
        E(i), radius `ext_radius` > fit_radius: the AO rows mu, nu and the
             support of orbital i itself (`df_mo` on a sub-molecule of E).
      Both are fixed-size pieces of the chain, so the number of domains, not
      their size, grows with it.

      Why two: cutting the AO rows at the fitting radius (one domain for
      everything) was tried first and fails. In aug-cc-pVDZ, products of a
      diffuse function with orbital i reach several Angstrom, a cut K is no
      longer bounded by the exact K, and the near-linear dependence of the
      diffuse functions turns that into states below the occupied ones: the
      diagonalization collapsed by -36 mEh on C8 even at 7 Angstrom, while
      E[P0] itself was right to 1 microhartree. Restricting only the FIT
      keeps each orbital's fitted exchange a Coulomb projection of the full
      fit, so K_local <= K (min eigenvalue of the gap >= 0) and the
      diagonalization is safe; the AO rows only have to reach where the
      products mu*i vanish.

  The local orbitals of P0 come from Pipek-Mezey localization in the PAO
  space, where every basis function already belongs to one atom. Those of
  P1 are the P0 orbitals projected onto P1's occupied space and orthonormalized,
  which keeps them local without a second localization in the full basis.

What is screened away: fitting functions outside F(i), AO rows and the tail
of orbital i outside E(i). The fit is the plain (non-robust) one, so the
exchange energy is approached from below as F grows. The full-basis
diagonalization (N^3) stays.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import ferric
from pao_df import System

ANGSTROM = 1.0 / 0.529177210903  # bohr per angstrom


# ---------------------------------------------------------------------------
# Localization
# ---------------------------------------------------------------------------


def mulliken_charges(c: np.ndarray, s: np.ndarray, blocks) -> np.ndarray:
    """Q[A, i, j] = 1/2 (c_i^T S c_j restricted on one side to atom A's functions)."""
    sc = s @ c
    q = np.stack([c[idx].T @ sc[idx] for idx in blocks])
    return 0.5 * (q + q.transpose(0, 2, 1))


def pipek_mezey(
    c: np.ndarray, s: np.ndarray, blocks, tol: float = 1e-10, max_sweeps: int = 100
) -> np.ndarray:
    """Pipek-Mezey localization by Jacobi sweeps on Mulliken charges."""
    c = c.copy()
    q = mulliken_charges(c, s, blocks)
    k = c.shape[1]
    for _ in range(max_sweeps):
        largest = 0.0
        for i in range(k - 1):
            for j in range(i + 1, k):
                qij, d = q[:, i, j], q[:, i, i] - q[:, j, j]
                a = float(np.sum(qij * qij - 0.25 * d * d))
                b = float(np.sum(qij * d))
                if a * a + b * b < 1e-24:
                    continue
                theta = 0.25 * np.arctan2(b, -a)
                if abs(theta) < 1e-12:
                    continue
                largest = max(largest, abs(theta))
                cs, sn = np.cos(theta), np.sin(theta)
                ci, cj = c[:, i].copy(), c[:, j].copy()
                c[:, i], c[:, j] = cs * ci + sn * cj, -sn * ci + cs * cj
                qi, qj = q[:, i, :].copy(), q[:, j, :].copy()
                q[:, i, :], q[:, j, :] = cs * qi + sn * qj, -sn * qi + cs * qj
                qi, qj = q[:, :, i].copy(), q[:, :, j].copy()
                q[:, :, i], q[:, :, j] = cs * qi + sn * qj, -sn * qi + cs * qj
        if largest < tol:
            return c
    return c


def project_local(c_loc: np.ndarray, c_target: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Local orbitals of span(c_target): project c_loc onto it, Loewdin-orthonormalize."""
    t = c_target @ (c_target.T @ (s @ c_loc))
    w, v = np.linalg.eigh(t.T @ s @ t)
    return t @ (v / np.sqrt(w)) @ v.T


# ---------------------------------------------------------------------------
# Domains and the local exchange build
# ---------------------------------------------------------------------------


@dataclass
class Domain:
    atoms: np.ndarray  # E: atom indices, ascending
    aos: np.ndarray  # full-basis AO indices of E's atoms, in full AO order
    fit: list[int]  # F: positions within `atoms` that carry fitting functions
    orbitals: np.ndarray  # indices of the local orbitals fitted in this domain
    ints: ferric.AoIntegrals = field(repr=False)


class LocalK:
    """Domain-local density-fitted exchange for one molecule.

    Domains are fixed from the P0 local orbitals (`setup`) and reused for P1,
    whose local orbitals are projections of the same ones."""

    def __init__(
        self,
        sys: System,
        fit_radius: float,
        ext_radius: float,
        core_charge: float = 0.05,
        screen: float | None = None,
        kept: np.ndarray | None = None,
    ):
        if ext_radius < fit_radius:
            raise ValueError("ext_radius must be at least fit_radius")
        self.sys = sys
        self.fit_radius = fit_radius * ANGSTROM
        self.ext_radius = ext_radius * ANGSTROM
        self.core_charge = core_charge
        self.screen = screen
        self.kept = np.ones(sys.s.shape[0], dtype=bool) if kept is None else kept
        sym = list(sys.mol.symbols() if callable(sys.mol.symbols) else sys.mol.symbols)
        xyz = np.asarray(sys.mol.coords() if callable(sys.mol.coords) else sys.mol.coords)
        self.sym = sym
        self.xyz = xyz * ANGSTROM  # bohr
        self.domains: list[Domain] = []
        self.setup_s = 0.0
        self.build_s = 0.0

    def setup(self, q_diag: np.ndarray, c_loc: np.ndarray | None = None) -> None:
        """Group orbitals by the heavy atom carrying most of their charge (so a
        C-H bond joins its carbon); a group's domains are the atoms within each
        radius of any atom carrying >= core_charge of any of its orbitals.
        q_diag: (natoms, k) Mulliken charges of each local orbital.

        With `screen` set, E is chosen by size instead of distance: an atom is
        kept when some AO mu on it has |(S c)_mu,i| >= screen for an orbital i of
        the group, plus every fitting atom (`ext_radius` is then unused). The
        overlap of mu with orbital i tracks the fitted row norm ||B_.mu i|| to a
        factor of 2 at every distance (measured, aug-cc-pVDZ C16), while the
        rigorous Schwarz bound sum_nu Q_mu,nu |c_nu,i| was useless: it was still
        0.04 at 8.8 Angstrom and kept every atom at any threshold, because
        absolute values discard the cancellation that makes mu*i small. Per AO
        the overlap is not safe (one can vanish by symmetry while the product
        does not), so the decision is per atom."""
        t0 = time.perf_counter()
        heavy = np.array([s != "H" for s in self.sym])
        owner = np.argmax(np.where(heavy[:, None], q_diag, -np.inf), axis=0)
        if not heavy.any():
            owner = np.argmax(q_diag, axis=0)
        dist = np.linalg.norm(self.xyz[:, None, :] - self.xyz[None, :, :], axis=-1)
        bound = None
        if self.screen is not None:
            if c_loc is None:
                raise ValueError("integral screening needs the local orbitals")
            bound = np.abs(self.sys.s @ c_loc)  # (N, k)
            ao_atom = np.empty(bound.shape[0], dtype=int)
            for at, idx in enumerate(self.sys.blocks):
                ao_atom[idx] = at
        for a in np.unique(owner):
            orbs = np.flatnonzero(owner == a)
            core = np.flatnonzero((q_diag[:, orbs] >= self.core_charge).any(axis=1))
            near = dist[:, core].min(axis=1)
            if bound is None:
                atoms = np.flatnonzero(near <= self.ext_radius)
            else:
                big = bound[:, orbs].max(axis=1) >= self.screen
                keep = np.zeros(len(self.sym), dtype=bool)
                keep[ao_atom[big]] = True
                keep |= near <= self.fit_radius
                atoms = np.flatnonzero(keep)
            fit = [i for i, at in enumerate(atoms) if near[at] <= self.fit_radius]
            mol = _submolecule([self.sym[i] for i in atoms], self.xyz[atoms])
            ints = ferric.AoIntegrals(mol, self.sys.basis)
            aos = np.concatenate([self.sys.blocks[i] for i in atoms])
            if ints.nao != len(aos):
                raise AssertionError("sub-molecule AO count differs from the full basis")
            self.domains.append(Domain(atoms, aos, fit, orbs, ints))
        self.setup_s = time.perf_counter() - t0

    def k(self, c_loc: np.ndarray) -> np.ndarray:
        """K of P = 2 c_loc c_loc^T, assembled domain by domain."""
        t0 = time.perf_counter()
        n = self.sys.s.shape[0]
        k = np.zeros((n, n))
        for d in self.domains:
            c = c_loc[np.ix_(d.aos, d.orbitals)]
            rows = np.flatnonzero(self.kept[d.aos])  # AO rows in the reduced basis
            b = d.ints.df_mo_domain(self.sys.jk_aux, np.eye(len(d.aos))[:, rows], c, d.fit)
            x = b.transpose(1, 0, 2).reshape(len(rows), -1)
            idx = d.aos[rows]
            k[np.ix_(idx, idx)] += 2.0 * (x @ x.T)
        self.build_s += time.perf_counter() - t0
        return k

    def sizes(self) -> tuple[float, float, int]:
        """(mean atoms in E, mean atoms in F, max AOs in E) per domain."""
        return (
            float(np.mean([len(d.atoms) for d in self.domains])),
            float(np.mean([len(d.fit) for d in self.domains])),
            int(max(len(d.aos) for d in self.domains)),
        )


def _submolecule(sym, xyz_bohr) -> ferric.Molecule:
    """The atoms alone; the electron count only has to be possible."""
    z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
    odd = sum(z[s] for s in sym) % 2
    return ferric.Molecule.from_arrays(sym, xyz_bohr, units="bohr", multiplicity=1 + odd)


# ---------------------------------------------------------------------------
# Removing the near-linear dependence locally
# ---------------------------------------------------------------------------


def local_lindep_mask(sys: System, delta: float, radius_angstrom: float = 6.0) -> np.ndarray:
    """Kept-AO mask: a local pivoted Cholesky of the overlap.

    AOs are visited from compact to diffuse (decreasing kinetic-energy diagonal),
    and an AO is dropped when its squared residual after projection onto the AOs
    already kept on atoms within `radius_angstrom` is below `delta`. The kept
    functions are a subset of the original atom-centred AOs, so everything local
    stays local; the residual is taken against neighbours only, so the cost per
    AO is constant. The global residual can only be smaller than the local one,
    so the reduced overlap's conditioning is checked by the caller, not assumed."""
    s = sys.s
    n = s.shape[0]
    ao_atom = np.empty(n, dtype=int)
    for at, idx in enumerate(sys.blocks):
        ao_atom[idx] = at
    xyz = np.asarray(sys.mol.coords() if callable(sys.mol.coords) else sys.mol.coords)
    near = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) <= radius_angstrom
    t_diag = np.diag(sys.ints.kinetic()) / np.diag(s)
    kept = np.zeros(n, dtype=bool)
    for mu in np.argsort(-t_diag, kind="stable"):
        nb = np.flatnonzero(kept & near[ao_atom[mu]][ao_atom])
        r = s[mu, mu]
        if len(nb):
            v = s[nb, mu]
            r -= float(v @ np.linalg.solve(s[np.ix_(nb, nb)], v))
        kept[mu] = r / s[mu, mu] >= delta
    return kept


# ---------------------------------------------------------------------------
# The screened correction step
# ---------------------------------------------------------------------------


def reduced_orthogonalizer(s: np.ndarray, kept: np.ndarray, lindep: float = 1e-8) -> np.ndarray:
    """Canonical orthogonalizer of the kept AOs, embedded in the full AO space
    (zero rows for dropped AOs)."""
    idx = np.flatnonzero(kept)
    w, v = np.linalg.eigh(s[np.ix_(idx, idx)])
    good = w > lindep
    x = np.zeros((s.shape[0], int(good.sum())))
    x[idx] = v[:, good] / np.sqrt(w[good])
    return x


@dataclass
class LocalCorrection:
    e0: float  # E[P0] with local K (equals the PAO-SCF energy as domains grow)
    e_db: float
    e_p1: float
    j_s: float
    k_s: float
    setup_s: float
    diag_s: float
    localize_s: float
    domains: int
    mean_ext_atoms: float
    mean_fit_atoms: float
    max_aos: int


def local_correction(
    sys: System,
    a: np.ndarray,
    c_pao: np.ndarray,
    counts: list[int],
    jbuild,
    fit_radius: float,
    ext_radius: float,
    screen: float | None = None,
    with_p1: bool = True,
    kept: np.ndarray | None = None,
) -> LocalCorrection:
    """+DB and E[P1] from the PAO-space occupied orbitals c_pao (M x nocc),
    with J from `jbuild(P)` and K from domain-local fitting."""
    e_nuc = sys.ints.nuclear_repulsion()
    t0 = time.perf_counter()
    sp = a.T @ sys.s @ a
    cols = np.concatenate([[0], np.cumsum(counts)])
    pao_blocks = [np.arange(cols[i], cols[i + 1]) for i in range(len(counts))]
    c_loc_pao = pipek_mezey(c_pao, sp, pao_blocks)
    q = mulliken_charges(c_loc_pao, sp, pao_blocks)
    q_diag = np.einsum("aii->ai", q)
    c0 = a @ c_loc_pao
    localize_s = time.perf_counter() - t0

    lk = LocalK(sys, fit_radius, ext_radius, screen=screen, kept=kept)
    lk.setup(q_diag, c0)

    j_s = 0.0
    p0 = 2.0 * c0 @ c0.T
    t = time.perf_counter()
    j0 = jbuild(p0)
    j_s += time.perf_counter() - t
    k0 = lk.k(c0)
    f0 = sys.h + j0 - 0.5 * k0
    e0 = 0.5 * float(np.sum(p0 * (sys.h + f0))) + e_nuc

    t = time.perf_counter()
    x = reduced_orthogonalizer(sys.s, lk.kept)
    _, u = np.linalg.eigh(x.T @ f0 @ x)
    c1 = (x @ u)[:, : sys.nocc]
    diag_s = time.perf_counter() - t
    p1 = 2.0 * c1 @ c1.T
    e_db = e0 + float(np.sum((p1 - p0) * f0))

    e_p1 = float("nan")
    if with_p1:
        c1_loc = project_local(c0, c1, sys.s)
        t = time.perf_counter()
        j1 = jbuild(p1)
        j_s += time.perf_counter() - t
        k1 = lk.k(c1_loc)
        e_p1 = 0.5 * float(np.sum(p1 * (2.0 * sys.h + j1 - 0.5 * k1))) + e_nuc
    mean_ext, mean_fit, max_aos = lk.sizes()
    return LocalCorrection(
        e0,
        e_db,
        e_p1,
        j_s,
        lk.build_s,
        lk.setup_s,
        diag_s,
        localize_s,
        len(lk.domains),
        mean_ext,
        mean_fit,
        max_aos,
    )


# ---------------------------------------------------------------------------
# The experiment: the alkane series, full-basis correction vs screened
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    from pao_df import df_rhf
    from pao_scale import FullBasis, alkane, pao_factor, reference, transfer_paos

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--sizes", type=int, nargs="*", default=[8, 12, 16, 24])
    ap.add_argument("--fit", type=float, default=5.0, help="fitting radius, Angstrom")
    ap.add_argument("--ext", type=float, default=7.0, help="extension radius, Angstrom")
    ap.add_argument(
        "--screen", type=float, help="overlap threshold |(Sc)_mu,i| for the AO rows (replaces --ext)"
    )
    ap.add_argument("--no-p1", action="store_true", help="skip the E[P1] build")
    ap.add_argument(
        "--lindep", type=float, help="drop AOs whose local squared residual is below this"
    )
    ap.add_argument("--lindep-radius", type=float, default=6.0)
    ap.add_argument("--exact-max-n", type=int, default=16)
    ap.add_argument("--memory-gb", type=float, default=4.0)
    ap.add_argument("--cache", default=str(Path(__file__).with_name(".pao_scale_cache")))
    ap.add_argument("--json", help="append each row as JSON to this file")
    args = ap.parse_args()
    cache = Path(args.cache)
    bs, jk = ferric.BasisSet.bundled(args.basis), ferric.BasisSet.bundled(args.jk_aux)
    tmpl = alkane(8, bs, jk)
    a_t = np.load(cache / f"paos_{args.basis}_{args.jk_aux}_C8.npy")

    ext = f"overlap screen {args.screen:g}" if args.screen else f"extension {args.ext} A"
    print(
        f"{args.basis}, fit {args.fit} A, {ext}; "
        "errors vs full-basis RI-JK RHF in mEh per carbon, local minus unscreened in uEh"
    )
    print(
        f"{'n':>3}{'N':>6}{'dom':>5}{'E at':>6}{'F at':>6}"
        f"{'+DB':>8}{'E[P1]':>8}{'dDB':>8}{'dP1':>8}"
        f"{'full J/K':>10}{'J':>7}{'K':>8}{'K/dom':>7}{'diag':>6}"
    )
    for n in args.sizes:
        sys = alkane(n, bs, jk)
        counts = sys.counts(0)
        e_ref = reference(n, args.basis, args.jk_aux, args.memory_gb, cache)[0]
        a = transfer_paos(tmpl, a_t, sys, counts)
        kept = np.ones(sys.s.shape[0], dtype=bool)
        if args.lindep:
            kept = local_lindep_mask(sys, args.lindep, args.lindep_radius)
            a = a * kept[:, None]  # PAOs restricted to the kept AOs
            idx = np.flatnonzero(kept)
            w_min = np.linalg.eigvalsh(sys.s[np.ix_(idx, idx)])[0]
            print(
                f"    C{n}: kept {kept.sum()}/{len(kept)} AOs, "
                f"min eig of S {np.linalg.eigvalsh(sys.s)[0]:.1e} -> {w_min:.1e}",
                flush=True,
            )
        e_nuc = sys.ints.nuclear_repulsion()
        pao = df_rhf(pao_factor(sys, a), a.T @ sys.s @ a, a.T @ sys.h @ a, sys.nocc, e_nuc)
        cp = pao.mo_coeff[:, : sys.nocc]
        exact = None
        if n <= args.exact_max_n:
            full = FullBasis(sys, args.memory_gb)
            c0 = a @ cp
            f0, e0 = full.fock(c0)
            x = reduced_orthogonalizer(sys.s, kept)
            _, u = np.linalg.eigh(x.T @ f0 @ x)
            c1 = (x @ u)[:, : sys.nocc]
            e_db = e0 + float(np.sum((2.0 * c1 @ c1.T - 2.0 * c0 @ c0.T) * f0))
            _, e_p1 = full.fock(c1)
            exact = (e_db, e_p1, full.build_s / full.builds)
            del full
        sj = sys.ints.split_ri_j(jk)
        lc = local_correction(
            sys, a, cp, counts, sj.j, args.fit, args.ext, args.screen, not args.no_p1, kept
        )
        nb = 1 if args.no_p1 else 2
        d_db = f"{1e6 * (lc.e_db - exact[0]):8.1f}" if exact else f"{'-':>8}"
        d_p1 = f"{1e6 * (lc.e_p1 - exact[1]):8.1f}" if exact else f"{'-':>8}"
        one = f"{exact[2]:10.2f}" if exact else f"{'-':>10}"
        print(
            f"{n:>3}{sys.s.shape[0]:>6}{lc.domains:>5}{lc.mean_ext_atoms:>6.1f}"
            f"{lc.mean_fit_atoms:>6.1f}{(lc.e_db - e_ref) * 1e3 / n:>8.3f}"
            f"{(lc.e_p1 - e_ref) * 1e3 / n:>8.3f}{d_db}{d_p1}{one}"
            f"{lc.j_s / nb:>7.2f}{lc.k_s / nb:>8.2f}{lc.k_s / nb / lc.domains:>7.2f}"
            f"{lc.diag_s:>6.2f}",
            flush=True,
        )
        if args.json:
            row = {"basis": args.basis, "fit": args.fit, "ext": args.ext, "n": n,
                   "N": sys.s.shape[0], "e_ref": e_ref, "e_db": lc.e_db, "e_p1": lc.e_p1,
                   "exact": exact, "j_s": lc.j_s / nb, "k_s": lc.k_s / nb,
                   "screen": args.screen,
                   "domains": lc.domains, "diag_s": lc.diag_s}
            with open(args.json, "a") as fh:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
