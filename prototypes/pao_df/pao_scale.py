"""PAOs at scale: the n-alkane series in aug-cc-pVDZ.

pao_df.py and pao_opt.py hold the full-basis fitted factor (naux x N^2) in
numpy, which stops fitting in memory around C10 in aug-cc-pVDZ. Here every
full-basis piece goes through ferric itself: the reference is `run_rhf` with
RI-J/RI-K, and full-basis Fock builds are `AoIntegrals.df_jk(aux).jk(D)`. Only
the PAO-space factor `df_mo(aux, A, A)` (naux x M^2) is held in numpy.

The PAOs come from optimization on a SMALL alkane, carried to the long one:
in an all-anti chain every atom's local environment (within 3 Angstrom)
appears in C8 up to a pure translation, so the AO block of each atom's
optimized PAOs is copied unchanged (same element, same basis, same AO order;
no rotation needed). Optionally a few gradient steps then polish them in the
long chain. The two questions are:

  1. accuracy: is the error per carbon constant along the series (size
     extensive), and does transfer from C8 cost anything?
  2. cost: what does an SCF iteration cost in the PAO space against the
     full basis, and what do the one-time pieces (the PAO factor, the
     full-basis correction) cost against the full-basis SCF they replace?

Timings: ferric's J/K runs on all cores (rayon); numpy's PAO-space K runs on
one (OPENBLAS_NUM_THREADS=1, the repo's rule). The PAO-space times are
therefore pessimistic; the FLOP counts are the portable number.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.optimize

import ferric
from pao_df import MOLECULES, System, df_jk, df_rhf
from pao_opt import normalize_blocks


class FullBasis:
    """Full-basis Fock builds through ferric's RI-J/RI-K."""

    def __init__(self, sys: System, memory_gb: float | None = None):
        self.sys = sys
        t0 = time.perf_counter()
        self.dfjk = sys.ints.df_jk(sys.jk_aux, memory_budget_gb=memory_gb)
        self.setup_s = time.perf_counter() - t0
        self.e_nuc = sys.ints.nuclear_repulsion()
        self.builds = 0
        self.build_s = 0.0

    def fock(self, c_occ: np.ndarray) -> tuple[np.ndarray, float]:
        """F[P] and E[P] for P = 2 c_occ c_occ^T (total density)."""
        p = 2.0 * c_occ @ c_occ.T
        t0 = time.perf_counter()
        j, k = self.dfjk.jk(p)
        self.build_s += time.perf_counter() - t0
        self.builds += 1
        f = self.sys.h + j - 0.5 * k
        return f, 0.5 * float(np.sum(p * (self.sys.h + f))) + self.e_nuc


@dataclass
class PaoRun:
    e_pao: float
    e_db: float
    e_p1: float
    iterations: int
    factor_s: float  # df_mo(aux, A, A)
    pao_k_s: float  # numpy K in the PAO space, all iterations
    correction_s: float  # full-basis builds for +DB and E[P1]


def pao_factor(sys: System, a: np.ndarray, max_gb: float = 1.5) -> np.ndarray:
    """df_mo(aux, A, A) assembled from df_mo_batches under a memory cap: the
    plain call builds the whole raw (P|mu nu) (6.6 GB at C16 aug-cc-pVDZ),
    which beside the full-basis df_jk builder was OOM-killed."""
    m = a.shape[1]
    out = np.empty((sys.ints.n_aux(sys.jk_aux), m, m))
    for i0, i1, blk in sys.ints.df_mo_batches(sys.jk_aux, a, a, max_gb=max_gb):
        out[:, i0:i1, :] = blk
    return out


def pao_scf(sys: System, full: FullBasis, a: np.ndarray) -> PaoRun:
    """PAO-space DF-SCF, then the dual-basis correction in the full basis."""
    t0 = time.perf_counter()
    b = pao_factor(sys, a)
    factor_s = time.perf_counter() - t0
    pao = df_rhf(b, a.T @ sys.s @ a, a.T @ sys.h @ a, sys.nocc, full.e_nuc)
    built = full.build_s
    c0 = a @ pao.mo_coeff[:, : sys.nocc]
    f0, e0 = full.fock(c0)
    x = _orthogonalizer(sys.s)
    _, v = np.linalg.eigh(x.T @ f0 @ x)
    c1 = (x @ v)[:, : sys.nocc]
    e_db = e0 + float(np.sum((2.0 * c1 @ c1.T - 2.0 * c0 @ c0.T) * f0))
    _, e_p1 = full.fock(c1)
    if abs(e0 - pao.e_tot) > 1e-7:
        raise AssertionError(f"E[P0] {e0} != PAO-SCF energy {pao.e_tot}")
    return PaoRun(
        pao.e_tot,
        e_db,
        e_p1,
        pao.iterations,
        factor_s,
        pao.k_seconds,
        full.build_s - built,
    )


def _orthogonalizer(s: np.ndarray, lindep: float = 1e-8) -> np.ndarray:
    w, v = np.linalg.eigh(s)
    keep = w > lindep
    return v[:, keep] / np.sqrt(w[keep])


# ---------------------------------------------------------------------------
# Optimizing (or polishing) PAOs with full-basis builds from ferric
# ---------------------------------------------------------------------------


class PaoObjective:
    """E(A), dE/dA with the PAO factor from df_mo and F from ferric's df_jk."""

    def __init__(self, sys: System, full: FullBasis, counts: list[int]):
        self.sys, self.full, self.counts = sys, full, counts
        self.mask = np.zeros((sys.s.shape[0], sum(counts)), dtype=bool)
        col = 0
        for idx, k in zip(sys.blocks, counts):
            self.mask[idx, col : col + k] = True
            col += k
        self._p: np.ndarray | None = None
        self.evaluations = 0
        self.trace: list[float] = []

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        sys, nocc = self.sys, self.sys.nocc
        a = np.zeros(self.mask.shape)
        a[self.mask] = x
        sp = a.T @ sys.s @ a
        dm0 = None
        if self._p is not None:
            t = np.linalg.solve(sp, a.T @ sys.s)
            dm0 = t @ self._p @ t.T
        b = pao_factor(sys, a)
        scf = df_rhf(b, sp, a.T @ sys.h @ a, nocc, self.full.e_nuc, dm0, 1e-12, 1e-10)
        cp, eps = scf.mo_coeff[:, :nocc], scf.mo_energy[:nocc]
        f, _ = self.full.fock(a @ cp)
        grad = 2.0 * (f @ a @ (2.0 * cp @ cp.T) - sys.s @ a @ (2.0 * (cp * eps) @ cp.T))
        self._p = 2.0 * (a @ cp) @ (a @ cp).T
        self.evaluations += 1
        self.trace.append(scf.e_tot)
        return scf.e_tot, grad[self.mask]


def optimize(
    sys: System, full: FullBasis, a0: np.ndarray, counts, max_iter: int, gtol=1e-5
):
    obj = PaoObjective(sys, full, counts)
    a0 = normalize_blocks(sys, a0, counts)
    res = scipy.optimize.minimize(
        obj,
        a0[obj.mask],
        jac=True,
        method="L-BFGS-B",
        options={"gtol": gtol, "maxiter": max_iter, "maxcor": 20},
    )
    a = np.zeros(obj.mask.shape)
    a[obj.mask] = res.x
    return normalize_blocks(sys, a, counts), obj, bool(res.success)


# ---------------------------------------------------------------------------
# Carrying PAOs from a small alkane to a long one
# ---------------------------------------------------------------------------


def _environment(sym, xyz, i, r=3.0):
    d = xyz - xyz[i]
    near = np.flatnonzero(np.linalg.norm(d, axis=1) < r)
    return tuple(sorted((sym[j], *np.round(d[j], 3)) for j in near))


def _geometry(mol: ferric.Molecule):
    sym = list(mol.symbols() if callable(mol.symbols) else mol.symbols)
    xyz = np.asarray(mol.coords() if callable(mol.coords) else mol.coords)
    return sym, xyz


def transfer_paos(src: System, a_src: np.ndarray, dst: System, counts_dst: list[int]):
    """Copy each atom's PAO block from the translation-equivalent atom of `src`."""
    s_sym, s_xyz = _geometry(src.mol)
    d_sym, d_xyz = _geometry(dst.mol)
    lookup = {}
    for i in range(len(s_sym)):
        lookup.setdefault(_environment(s_sym, s_xyz, i), i)
    src_counts = src.counts(0)
    if a_src.shape[1] != sum(src_counts):
        raise ValueError("transfer_paos expects minimal-size source PAOs")
    src_cols = np.concatenate([[0], np.cumsum(src_counts)[:-1]])
    a = np.zeros((dst.s.shape[0], sum(counts_dst)))
    col = 0
    for i, (idx, k) in enumerate(zip(dst.blocks, counts_dst)):
        j = lookup.get(_environment(d_sym, d_xyz, i))
        if j is None:
            raise ValueError(f"atom {i} of the target has no equivalent in the source")
        a[idx, col : col + k] = a_src[src.blocks[j], src_cols[j] : src_cols[j] + k]
        col += k
    return a


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------


def _reference(n: int, basis: str, jk_aux: str, memory_gb: float) -> tuple[float, int, float]:
    """Full-basis RI-JK RHF of alkane n: (energy, iterations, seconds). Run in
    a subprocess so its density-fitting tensors are returned to the OS before
    the PAO route builds its own (C16 aug-cc-pVDZ was OOM-killed otherwise)."""
    mol = ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{n}.xyz"))
    t0 = time.perf_counter()
    ref = ferric.run_rhf(
        mol,
        ferric.BasisSet.bundled(basis),
        df_j_aux=jk_aux,
        df_k_aux=jk_aux,
        energy_conv=1e-10,
        density_conv=1e-8,
        memory_budget_gb=memory_gb,
    )
    return ref.energy, ref.iterations, time.perf_counter() - t0


def reference(n: int, basis: str, jk_aux: str, memory_gb: float, cache: Path):
    path = cache / f"ref_{basis}_{jk_aux}_C{n}.json"
    if path.exists():
        return tuple(json.loads(path.read_text()))
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=ctx) as pool:
        out = pool.submit(_reference, n, basis, jk_aux, memory_gb).result()
    path.write_text(json.dumps(out))
    return out


def alkane(n: int, basis: ferric.BasisSet, jk: ferric.BasisSet) -> System:
    return System(
        ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{n}.xyz")), basis, jk
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="aug-cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--sizes", type=int, nargs="*", default=[4, 8, 12, 16])
    ap.add_argument("--template", type=int, default=8)
    ap.add_argument(
        "--polish", type=int, default=15, help="gradient steps on the long chain"
    )
    ap.add_argument("--polish-max-n", type=int, default=16)
    ap.add_argument("--memory-gb", type=float, default=4.0)
    ap.add_argument("--cache", default=str(Path(__file__).with_name(".pao_scale_cache")))
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(exist_ok=True)
    bs, jk = ferric.BasisSet.bundled(args.basis), ferric.BasisSet.bundled(args.jk_aux)

    # 1. Optimize the template's PAOs from the projected guess.
    tmpl = alkane(args.template, bs, jk)
    a_path = cache / f"paos_{args.basis}_{args.jk_aux}_C{args.template}.npy"
    if a_path.exists():
        a_t = np.load(a_path)
        print(f"template C{args.template}: optimized PAOs from {a_path.name}", flush=True)
    else:
        full_t = FullBasis(tmpl, args.memory_gb)
        t0 = time.perf_counter()
        a_t, obj, ok = optimize(tmpl, full_t, tmpl.paos("projected"), tmpl.counts(0), 500)
        np.save(a_path, a_t)
        print(
            f"template C{args.template}: {obj.evaluations} evaluations, "
            f"{time.perf_counter() - t0:.0f} s, converged={ok}",
            flush=True,
        )
        del full_t

    print(
        f"\n{args.basis}, JK fit {args.jk_aux}; errors vs full-basis RI-JK RHF, mEh per carbon"
    )
    print(
        f"{'n':>3}{'N':>6}{'M':>5}{'naux':>6}{'nocc':>5}{'(N/M)^2':>8}  {'PAOs':<12}"
        f"{'PAO':>8}{'+DB':>8}{'E[P1]':>8}{'it':>4}"
    )
    costs = []
    for n in args.sizes:
        sys = alkane(n, bs, jk)
        n_ao, counts = sys.s.shape[0], sys.counts(0)
        m = sum(counts)
        e_ref, ref_it, ref_s = reference(n, args.basis, args.jk_aux, args.memory_gb, cache)
        full = FullBasis(sys, args.memory_gb)
        a_x = transfer_paos(tmpl, a_t, sys, counts)
        routes = [("transferred", a_x)]
        if args.polish and n <= args.polish_max_n:
            a_p, obj_p, _ = optimize(sys, full, a_x, counts, args.polish)
            routes.append((f"+{obj_p.evaluations} steps", a_p))
        for i, (label, a) in enumerate(routes):
            r = pao_scf(sys, full, a)
            head = (
                f"{n:>3}{n_ao:>6}{m:>5}{sys.ints.n_aux(jk):>6}{sys.nocc:>5}{(n_ao / m) ** 2:>8.1f}  "
                if i == 0
                else " " * 35
            )
            print(
                f"{head}{label:<12}{(r.e_pao - e_ref) * 1e3 / n:>8.3f}"
                f"{(r.e_db - e_ref) * 1e3 / n:>8.3f}{(r.e_p1 - e_ref) * 1e3 / n:>8.3f}"
                f"{r.iterations:>4}",
                flush=True,
            )
            if i == 0:
                transferred = r
        one_build = full.build_s / max(full.builds, 1)
        costs.append(
            (n, n_ao, m, ref_it, ref_s, full.setup_s, one_build, transferred)
        )

    print("\nCost per route (s); full-basis J/K on all cores, PAO-space K numpy on one")
    print(
        f"{'n':>3}{'ref it':>7}{'ref SCF':>9}{'df_jk setup':>12}{'1 full J/K':>11}"
        f"{'PAO factor':>11}{'PAO K, all it':>14}{'PAO it':>7}{'K flops ratio':>14}"
    )
    for n, n_ao, m, it, ref_s, setup_s, one, r in costs:
        print(
            f"{n:>3}{it:>7}{ref_s:>9.1f}{setup_s:>12.1f}{one:>11.2f}{r.factor_s:>11.2f}"
            f"{r.pao_k_s:>14.2f}{r.iterations:>7}{(n_ao / m) ** 2:>14.1f}"
        )


if __name__ == "__main__":
    main()
