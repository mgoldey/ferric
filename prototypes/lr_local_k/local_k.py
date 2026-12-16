"""Linear-cost (mu, i) robust local fit of long-range (erf, omega = 0.3) exchange.

The scheme is lr_local_fit's `mi_R` robust fit (see ../lr_local_fit/README.md):
each half-transformed product (mu i), mu on atom A, i a Boys LMO, is fitted
with the omega-basis aux functions on the atoms within R bohr of A or of i's
centroid, and

    K = 2 sum_i (X_i^T Cf_i + Cf_i^T X_i - Cf_i^T V Cf_i),   X_i = (P|mu i).

lr_local_fit built the full (P|mu nu) tensor and sliced it, and fitted every
(mu, i) pair (nao * nocc fits: quadratic). Here each LMO keeps only the mu
that meet it, and the integrals come in blocks from `AoIntegrals.eri3_block`:

    M_i  atoms whose mu meet i:       max_{mu on A} |(S C)_mu,i| >= t_m
    L_i  AO-pair neighbours of M_i:   max_{mu on A, lam on B} |S_mu,lam| >= t_p
         (t_p is the --tc option; C is never truncated)
    D_i  aux atoms within R of M_i or of i's centroid (the union of the
         (A, i) domains, A in M_i)

    X_i[P, mu] = sum_lam (P|mu lam) C_lam,i   P in D_i, mu in M_i, lam near mu
    fit=pair: Cf_i[d(A,i), mu on A] = V[d, d]^-1 X_i[d, mu on A]  (lr_local_fit's
              (A, i) domain d = atoms within R of A or of i's centroid; one
              Cholesky per (A, i))
    fit=lmo:  Cf_i = V[D_i, D_i]^-1 X_i  (one domain per LMO, one Cholesky)
    K[M_i, M_i] += 2 (X^T Cf + Cf^T X - Cf^T V_DD Cf)

mode=atom (default) computes X with one eri3_block per mu-atom A, (P on the
union of the D_i that need A | mu on A, lam on A's pair neighbours), shared by
every LMO whose M_i holds A; mode=lmo calls eri3_block once per LMO (M_i x L_i),
recomputing every triple shared between LMOs (~10x slower at C12).

|M_i|, |L_i|, |D_i| are bounded for a gapped system, so the work per LMO is
bounded and the build is linear in the number of LMOs. --tc 0 --tm 0 is
lr_local_fit's mi_R exactly (every atom on both AO sides).

Usage: local_k.py N [--R 6] [--tc 1e-6] [--tm 1e-5 1e-4] [--fit pair lmo]
                    [--mode atom lmo] [--exact] [--global] [--eig] [--proj]
                    [--repeat 2] [--json OUT]
  N is the alkane chain length (testdata/molecules/alkane_N.xyz, def2-SVP).
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sl

import ferric
from lr_basis import omega_basis

ROOT = Path("/home/user/ferric")
OMEGA = 0.3
HERE = Path(__file__).parent
CACHE = HERE / ".cache"


def rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def density(n: int, proj: bool = False) -> np.ndarray:
    """RHF/def2-SVP density: lr_local_fit's (pao_df cache) for C4/C20, else ours.
    proj: the STO-3G-projected timing density (projected_density.py)."""
    if proj:
        return np.load(CACHE / f"Dproj_C{n}.npy")
    pao = ROOT / f"prototypes/pao_df/.lr_aux_cache/D_C{n}.npy"
    return np.load(pao if pao.exists() else CACHE / f"D_C{n}.npy")


def lmos(mol, bs, S, D):
    """Boys LMOs with D = 2 C C^T, and their centroids (lr_local_fit's recipe)."""
    w, U = sl.eigh(S @ D @ S, S)
    occ = w > 1.0
    C = U[:, occ] * np.sqrt(w[occ] / 2)
    bo = ferric.boys_localize(mol, bs, C)
    return np.asarray(bo.c_loc()), np.array(bo.centers()), bool(bo.converged)


class LocalK:
    """The per-LMO domains of a molecule, and the robust local K built from them."""

    def __init__(self, mol, bs, ints, aux, C, cent, R=6.0, tc=1e-3, tm=1e-4):
        self.ints, self.aux, self.C = ints, aux, C
        xyz = np.array(mol.coords_bohr())
        nat = len(xyz)
        S = np.asarray(ints.overlap())
        ao_at = np.array(ints.ao_atoms())
        self.ao_of = [np.flatnonzero(ao_at == A) for A in range(nat)]
        aux_at = np.array(ferric.AoIntegrals(mol, aux).ao_atoms())
        self.naux_atom = np.bincount(aux_at, minlength=nat)
        self.aux_off = np.concatenate([[0], np.cumsum(self.naux_atom)])
        dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        dci = np.linalg.norm(cent[:, None] - xyz[None], axis=-1)  # (nocc, nat)
        # M_i: atoms whose functions meet phi_i, max_{mu on A} |(S C)_mu,i| >=
        # t_m. (S C)_mu,i = <mu|phi_i> decays like the populations; the raw
        # coefficients do NOT (they keep ~1e-3 tails 20 bohr out, cancelling
        # in the non-orthogonal basis), so C itself is never cut.
        # L_i: the AO-pair neighbours of M_i, max |S_AB| >= t_p. For mu on A,
        # mu phi_i only needs the lam near A, and the cancellation that makes
        # phi_i small near A happens among exactly those lam.
        SC = S @ C
        qmax = np.array([np.abs(SC[a]).max(0) for a in self.ao_of])  # (nat, nocc)
        smax = np.array([[np.abs(S[np.ix_(a, b)]).max() for b in self.ao_of] for a in self.ao_of])
        nbr = smax >= tc
        self.nbr = nbr
        self.near = dist <= R  # (nat, nat)
        self.dom = []
        for i in range(C.shape[1]):
            M = np.flatnonzero(qmax[:, i] >= tm)
            L = np.flatnonzero(nbr[M].any(0))
            ci = dci[i] <= R
            Dm = np.flatnonzero(self.near[M].any(0) | ci)
            self.dom.append((L, M, Dm, ci))
        self.R = R

    def stats(self):
        f = lambda k: np.array([len(d[k]) for d in self.dom])  # noqa: E731
        ao = lambda atoms: sum(len(self.ao_of[A]) for A in atoms)  # noqa: E731
        return {
            "L_atoms": f(0).mean(), "M_atoms": f(1).mean(), "D_atoms": f(2).mean(),
            "L_ao": np.mean([ao(d[0]) for d in self.dom]),
            "M_ao": np.mean([ao(d[1]) for d in self.dom]),
            "D_aux": np.mean([self.naux_atom[d[2]].sum() for d in self.dom]),
            "D_aux_max": max(self.naux_atom[d[2]].sum() for d in self.dom),
        }

    def _aux_index(self, atoms):
        """Global aux indices of the functions on `atoms` (ascending)."""
        return np.concatenate([np.arange(self.aux_off[A], self.aux_off[A + 1]) for A in atoms])

    def x_lmo(self, t, flops):
        """X_i = (P|mu i) on D_i x M_i, one eri3_block per LMO (L_i = right side)."""
        for i, (L, M, Dm, ci) in enumerate(self.dom):
            t0 = time.perf_counter()
            blk, ia, il, ir = self.ints.eri3_block(
                self.aux, Dm.tolist(), M.tolist(), L.tolist(), operator="erf", omega=OMEGA)
            t1 = time.perf_counter()
            nP, nM, nL = blk.shape
            X = (blk.reshape(nP * nM, nL) @ self.C[ir, i]).reshape(nP, nM)
            flops["contract"] += 2.0 * nP * nM * nL
            flops["triples_ao"] += nP * nM * nL
            t["eri3_block"] += t1 - t0
            t["contract"] += time.perf_counter() - t1
            yield i, X, ia, il

    def x_atom(self, t, flops):
        """The same X_i, from one eri3_block per mu-atom A: (P|mu lam) for P on
        the union of the D_i of the LMOs whose M_i holds A, mu on A, lam on A's
        AO-pair neighbours, computed once and contracted with every such LMO.
        No integral is computed twice."""
        nocc = len(self.dom)
        ia_i = [self._aux_index(d[2]) for d in self.dom]
        mcols = []  # per LMO: {A: column offset in M_i's AO list}
        X = []
        for L, M, Dm, ci in self.dom:
            off, c = {}, 0
            for A in M:
                off[A] = c
                c += len(self.ao_of[A])
            mcols.append(off)
            X.append(np.zeros((len(ia_i[len(X)]), c)))
        users = [[] for _ in self.ao_of]
        for i, d in enumerate(self.dom):
            for A in d[1]:
                users[A].append(i)
        for A, ia_users in enumerate(users):
            if not ia_users:
                continue
            Dhat = np.unique(np.concatenate([self.dom[i][2] for i in ia_users]))
            t0 = time.perf_counter()
            blk, ia, il, ir = self.ints.eri3_block(
                self.aux, Dhat.tolist(), [A], np.flatnonzero(self.nbr[A]).tolist(),
                operator="erf", omega=OMEGA)
            t1 = time.perf_counter()
            nP, nA, nR = blk.shape
            Y = (blk.reshape(nP * nA, nR) @ self.C[np.ix_(ir, ia_users)]).reshape(nP, nA, len(ia_users))
            flops["contract"] += 2.0 * nP * nA * nR * len(ia_users)
            flops["triples_ao"] += nP * nA * nR
            for k, i in enumerate(ia_users):
                rows = np.searchsorted(ia, ia_i[i])
                c = mcols[i][A]
                X[i][:, c:c + nA] = Y[rows, :, k]
            t["eri3_block"] += t1 - t0
            t["contract"] += time.perf_counter() - t1
        for i in range(nocc):
            il = np.concatenate([self.ao_of[A] for A in self.dom[i][1]])
            yield i, X[i], ia_i[i], il

    def build(self, V, mode="atom", fit="pair"):
        """K (robust), the time split, and a flop count of the dense algebra."""
        nao = sum(len(a) for a in self.ao_of)
        K = np.zeros((nao, nao))
        t = dict(eri3_block=0.0, contract=0.0, fit=0.0, kloc=0.0, other=0.0)
        flops = dict(contract=0.0, fit=0.0, kloc=0.0, triples_ao=0.0)
        n_solves = 0
        t_all = time.perf_counter()
        xs = self.x_atom(t, flops) if mode == "atom" else self.x_lmo(t, flops)
        for i, X, ia, il in xs:
            L, M, Dm, ci = self.dom[i]
            nP, nM = X.shape
            t2 = time.perf_counter()
            Vd = V[np.ix_(ia, ia)]
            p_atom = np.repeat(Dm, self.naux_atom[Dm])  # aux atom of each local row
            Cf = np.zeros_like(X)
            col0 = 0
            if fit == "lmo":  # one domain per LMO: all of D_i, one factorization
                Cf = sl.cho_solve(sl.cho_factor(Vd, check_finite=False), X, check_finite=False)
                flops["fit"] += nP**3 / 3 + 2.0 * nP * nP * nM
                n_solves += 1
                M = []
            for A in M:
                nA = len(self.ao_of[A])
                d = np.flatnonzero((self.near[A] | ci)[p_atom])
                cols = slice(col0, col0 + nA)
                Cf[d, cols] = sl.cho_solve(
                    sl.cho_factor(Vd[np.ix_(d, d)], check_finite=False),
                    X[d, cols], check_finite=False)
                nd = len(d)
                flops["fit"] += nd**3 / 3 + 2.0 * nd * nd * nA
                n_solves += 1
                col0 += nA
            t3 = time.perf_counter()
            cx = Cf.T @ X
            kl = cx + cx.T - Cf.T @ (Vd @ Cf)
            K[np.ix_(il, il)] += 2.0 * kl
            flops["kloc"] += 2.0 * nP * nM * nM * 2 + 2.0 * nP * nP * nM
            t["fit"] += t3 - t2
            t["kloc"] += time.perf_counter() - t3
        t["total"] = time.perf_counter() - t_all
        t["other"] = t["total"] - sum(v for k, v in t.items() if k not in ("total", "other"))
        return 0.5 * (K + K.T), t, flops, n_solves


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int, help="alkane chain length")
    ap.add_argument("--R", type=float, default=6.0)
    ap.add_argument("--tc", type=float, nargs="*", default=[1e-3])
    ap.add_argument("--tm", type=float, nargs="*", default=[1e-4])
    ap.add_argument("--exact", action="store_true", help="exact erf K by link_k (thresh 1e-11, csb)")
    ap.add_argument("--global", dest="glob", action="store_true", help="global omega fit by df_jk")
    ap.add_argument("--eig", action="store_true", help="min eig of K c = l S c")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--repeat", type=int, default=1, help="local builds per setting (min time)")
    ap.add_argument("--proj", action="store_true", help="use the STO-3G-projected density")
    ap.add_argument("--mode", nargs="*", default=["atom"], choices=["atom", "lmo"])
    ap.add_argument("--fit", nargs="*", default=["pair"], choices=["pair", "lmo"],
                    help="pair: lr_local_fit's (A, i) domains; lmo: one domain D_i per LMO")
    a = ap.parse_args()

    out = {"n": a.n, "R": a.R, "proj": a.proj}
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{a.n}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    ints = ferric.AoIntegrals(mol, bs)
    aux = omega_basis(mol.atomic_numbers())
    D = density(a.n, a.proj)
    S = np.asarray(ints.overlap())
    e = lambda K: -0.25 * float(np.sum(D * K))  # noqa: E731
    mineig = lambda K: float(sl.eigh(K, S, eigvals_only=True, subset_by_index=[0, 0])[0])  # noqa: E731

    t = time.perf_counter()
    C, cent, conv = lmos(mol, bs, S, D)
    out["t_localize"] = time.perf_counter() - t
    nao, nocc = C.shape
    out.update(nat=mol.natoms(), nao=nao, nocc=nocc, boys_conv=conv,
               idem=float(np.abs(D - 2 * C @ C.T).max()))
    print(f"C{a.n}: nat={mol.natoms()} nao={nao} nocc={nocc} "
          f"|D-2CC^T|={out['idem']:.1e} boys conv={conv} ({out['t_localize']:.1f}s)", flush=True)

    t = time.perf_counter()
    V = np.asarray(ints.eri2(aux, operator="erf", omega=OMEGA))
    out["t_metric"] = time.perf_counter() - t
    out["naux"] = len(V)

    ex = None
    if a.exact:
        t = time.perf_counter()
        Kx, st = ints.link_k(D, operator="erf", omega=OMEGA, thresh=1e-11, screening="csb")
        out["t_exact"] = time.perf_counter() - t
        Kx = np.asarray(Kx)
        ex = e(Kx)
        out["E_exact"] = ex
        print(f"  exact link_k erf: {out['t_exact']:.2f}s E_LR={ex:.9f} quartets={st['quartets']}"
              f" rss={rss():.2f}GB", flush=True)
        if a.eig:
            out["mineig_exact"] = mineig(Kx)
    if a.glob:
        t = time.perf_counter()
        df = ints.df_jk(aux, operator="erf", omega=OMEGA, memory_budget_gb=2)
        t1 = time.perf_counter()
        Kg = np.asarray(df.k(D))
        t2 = time.perf_counter()
        del df
        out.update(t_global_setup=t1 - t, t_global_k=t2 - t1, E_global=e(Kg))
        msg = f"  global df_jk: setup {t1 - t:.2f}s k {t2 - t1:.2f}s E_LR={e(Kg):.9f}"
        if ex is not None:
            out["dE_global"] = (e(Kg) - ex) * 1e6
            msg += f" dE={out['dE_global']:.3f} uEh"
        print(msg + f" rss={rss():.2f}GB", flush=True)
        del Kg

    out["runs"] = []
    for mode, fit, tc, tm in [(m, f, c, t) for m in a.mode for f in a.fit for c in a.tc
                              for t in a.tm]:
        if True:
            t = time.perf_counter()
            lk = LocalK(mol, bs, ints, aux, C, cent, R=a.R, tc=tc, tm=tm)
            t_dom = time.perf_counter() - t
            st = lk.stats()
            K, tt, fl, ns = lk.build(V, mode, fit)
            for _ in range(a.repeat - 1):  # keep the fastest build (shared, loaded machine)
                tt2 = lk.build(V, mode, fit)[1]
                tt = tt2 if tt2["total"] < tt["total"] else tt
            r = {"mode": mode, "fit": fit, "tc": tc, "tm": tm, "t_domains": t_dom, "time": tt, "flops": fl,
                 "n_solves": ns, "E": e(K), **{k: float(v) for k, v in st.items()}}
            msg = (f"  {mode:4s} fit={fit:4s} R={a.R:g} tc={tc:g} tm={tm:g}: {tt['total']:.2f}s "
                   f"[eri3_block {tt['eri3_block']:.2f} contract {tt['contract']:.2f} "
                   f"fit {tt['fit']:.2f} kloc {tt['kloc']:.2f} other {tt['other']:.2f}; "
                   f"domains {t_dom:.2f}] |L|={st['L_atoms']:.1f} |M|={st['M_atoms']:.1f} "
                   f"|D|={st['D_atoms']:.1f} atoms (aux {st['D_aux']:.0f}/{st['D_aux_max']}) "
                   f"GF={(fl['contract'] + fl['fit'] + fl['kloc']) / 1e9:.2f} "
                   f"Gtrip={fl['triples_ao'] / 1e9:.2f}")
            if ex is not None:
                r["dE"] = (e(K) - ex) * 1e6
                msg += f" dE={r['dE']:.3f} uEh"
            if a.eig:
                r["mineig"] = mineig(K)
                msg += f" mineig={r['mineig']:.2e}"
            print(msg + f" rss={rss():.2f}GB", flush=True)
            out["runs"].append(r)
    out["maxrss_gb"] = rss()
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
