"""Sparse (atom-blocked) robust PARI-K for long-range (erf) exchange, AO-direct (no LMOs).

For an AO product (m on A, l on B), c^{AB} = V_dd^-1 (d|ml) with d = dom(A, B) (pair atoms plus
atoms within rc bohr of A or B; rc = 0 is pure PARI). With Z_{P,ns} = (P|ns) - 1/2 (V c^{ns})_P
(robust; plain: Z = 1/2 V c^{ns}),

    K = Y + Y^T,   Y_mn = sum_{l in B, P in dom(A,B)} c^{AB}_{P,ml} H^B_{P,l,n},
    H^B_{P,l,n} = sum_{E near B} sum_{s in E} D_ls Z^E_{P,s,n}

which is the Dunlap form  sum_ls D_ls [(ml~|ns) + (ml|ns~) - (ml~|ns~)].

Sets (all atom lists, fixed by geometry, never by the density):
    Dn[B]  atoms E with max|D_BE| Qmax^2 >= t_K: the density blocks a build uses. Set from the
           density (an SCF would refresh the lists when the pattern changes). A geometric
           range |R_B - R_E| <= r_D fails: def2-SVP AO density tails reach 1e-2 at 14 bohr,
           and r_D = 8 bohr costs 900 uEh at C8.
    Pn[B]  atoms A whose products with B are kept (LinK-style, see PariK)
    U_B    union of dom(A, B) over A in Pn[B]       (the aux functions of H^B)
    N_E    union of U_B over B in Dn[E]             (the aux rows of Z^E)

Setup (density independent): X^E = eri3_block(aux on N_E | Pn[E], E), fits, Z^E.
Build (per density): H^B, then Y. Operation counts are kept for every step.

    pari_k.py alkane_32 --extra 1 --rc 0 --dens proj [--exact]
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
from pari_acc import OMEGA, ROOT, molecule, omega_basis

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"


def rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def proj_density(name: str) -> np.ndarray:
    """Timing density: converged RHF/STO-3G orbitals projected into def2-SVP and
    S-orthonormalized (lr_local_k/projected_density.py's recipe), cached."""
    stem = Path(name).stem
    f = CACHE / f"Dproj_{stem}.npy"
    if f.exists():
        return np.load(f)
    mol = molecule(name)
    sto, svp = ferric.BasisSet.bundled("sto-3g"), ferric.BasisSet.bundled("def2-svp")
    t = time.perf_counter()
    r = ferric.run_rhf(mol, sto, density_conv=1e-6, energy_conv=1e-7, eri="direct",
                       k_builder="link", df_guess=False)
    nocc = sum(mol.atomic_numbers()) // 2
    c_sto = np.asarray(r.mo_coefficients())[:, :nocc]
    ints = ferric.AoIntegrals(mol, svp)
    S = np.asarray(ints.overlap())
    C = sl.solve(S, np.asarray(ints.overlap_with(sto)) @ c_sto, assume_a="pos")
    w, U = np.linalg.eigh(C.T @ S @ C)
    C = C @ (U / np.sqrt(w)) @ U.T
    D = 2 * C @ C.T
    CACHE.mkdir(exist_ok=True)
    np.save(f, D)
    print(f"  [projected density {stem}: {time.perf_counter() - t:.0f}s]", flush=True)
    return D


class PariK:
    """Robust (or plain) PARI-K with LinK-style atom-block screening.

    An exchange contribution K_mn <- (ml|ns) D_ls, m on A, l on B, s on E, n on C, is kept when
    the separable bound Q_AB D_BE Qmax >= t_K (row side) and Qmax D_BE Q_CE >= t_K (column
    side), Q = erf Schwarz atom-block maxima, D_BE = max |D| over the atom block."""

    def __init__(self, mol, bs, aux, D, *, rc=0.0, t_K=1e-8, robust=True, omega=OMEGA,
                 verbose=True, count_only=False, r_rob=None):
        t0 = time.perf_counter()
        self.ints = ints = ferric.AoIntegrals(mol, bs)
        self.robust = robust
        xyz = np.array(mol.coords_bohr())
        nat = self.nat = len(xyz)
        ao_at = np.array(ints.ao_atoms())
        aux_at = np.array(ferric.AoIntegrals(mol, aux).ao_atoms())
        self.nao, self.naux = len(ao_at), len(aux_at)
        self.ao_of = ao_of = [np.where(ao_at == A)[0] for A in range(nat)]
        aux_of = [np.where(aux_at == A)[0] for A in range(nat)]
        dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        self.ops = ops = {}
        auxi = lambda ats: np.concatenate([aux_of[k] for k in ats] + [np.zeros(0, int)])  # noqa: E731
        aoi = lambda ats: np.concatenate([ao_of[k] for k in ats] + [np.zeros(0, int)])  # noqa: E731
        pos = lambda sub, sup: np.searchsorted(sup, sub)  # noqa: E731

        # atom-block bounds
        Q = np.asarray(ints.schwarz(operator="erf", omega=omega))
        sa = np.array(ints.shell_atoms())
        QA = np.zeros((nat, nat))
        np.maximum.at(QA, (sa[:, None], sa[None, :]), Q)
        DA = np.zeros((nat, nat))
        np.maximum.at(DA, (ao_at[:, None], ao_at[None, :]), np.abs(D))
        qm = QA.max()
        self.Dn = Dn = [np.where(DA[B] * qm * qm >= t_K)[0] for B in range(nat)]
        rowsA = {}  # (B, E) -> atoms A (products m l, m on A, l on B) kept
        colsC = {}  # (B, E) -> atoms C (products n s, n on C, s on E) kept
        for B in range(nat):
            for E in Dn[B]:
                w = DA[B, E] * qm
                rowsA[B, E] = np.where(QA[:, B] * w >= t_K)[0]
                colsC[B, E] = np.where(QA[:, E] * w >= t_K)[0]
        Pn = [np.unique(np.concatenate([rowsA[B, E] for E in Dn[B]]
                                       + [colsC[E, B] for E in Dn[B]])) for B in range(nat)]
        dom = {}
        for B in range(nat):
            for A in Pn[B]:
                dom[A, B] = np.unique(np.concatenate(
                    [[A, B], np.where((dist[A] <= rc) | (dist[B] <= rc))[0]])) if rc > 0 \
                    else np.unique([A, B])
        patoms = {k: np.unique(np.concatenate([dom[A, k[0]] for A in v]))
                  for k, v in rowsA.items() if len(v)}
        N = [np.unique(np.concatenate([patoms[B, E] for B in Dn[E] if (B, E) in patoms]))
             for E in range(nat)]
        Cz = [np.unique(np.concatenate([colsC[B, E] for B in Dn[E]])) for E in range(nat)]
        U = [np.unique(np.concatenate([patoms[B, E] for E in Dn[B] if (B, E) in patoms]))
             for B in range(nat)]
        self.Ay = [np.unique(np.concatenate([rowsA[B, E] for E in Dn[B]])) for B in range(nat)]
        self.U_aux = [auxi(u) for u in U]
        N_aux = [auxi(n) for n in N]
        self.nu = [aoi(c) for c in Cz]
        # near rows: aux atoms within r_rob of E get the robust Z = X - 1/2 V c; farther rows
        # the plain 1/2 V c (X ~ V c there), so the 3-index integrals stay local
        NR = N if r_rob is None else [n[dist[n, E] <= r_rob] for E, n in enumerate(N)]
        near = [np.isin(N_aux[E], auxi(NR[E])) for E in range(nat)]
        t_lists = time.perf_counter() - t0

        # operation counts from the lists alone (checked against the real run below)
        na = lambda ats: sum(aux_of[k].size for k in ats)  # noqa: E731
        no = lambda ats: sum(ao_of[k].size for k in ats)  # noqa: E731
        cnt = {}
        cnt["eri3_robust"] = sum(na(NR[E]) * no(Cz[E]) * ao_of[E].size for E in range(nat)) \
            if robust else 0
        cnt["eri3_fit"] = sum(na(np.unique(np.concatenate([dom[A, B] for A in Pn[B]])))
                              * no(Pn[B]) * ao_of[B].size for B in range(nat))
        cnt["coef_words"] = sum(na(dom[A, B]) * ao_of[A].size * ao_of[B].size
                                for B in range(nat) for A in Pn[B])
        cnt["fit_flops"] = sum(na(dom[A, B]) ** 3 / 3 + 2 * na(dom[A, B]) ** 2 * ao_of[A].size
                               * ao_of[B].size for B in range(nat) for A in Pn[B])
        cnt["z_flops"] = sum(2 * na(N[E]) * na(dom[C, E]) * ao_of[C].size * ao_of[E].size
                             for E in range(nat) for C in Cz[E])
        cnt["z_words"] = sum(na(N[E]) * ao_of[E].size * no(Cz[E]) for E in range(nat))
        nut = [no(np.unique(np.concatenate([colsC[B, E] for E in Dn[B]]))) for B in range(nat)]
        cnt["h_flops"] = sum(2 * ao_of[B].size * ao_of[E].size * na(patoms[B, E]) * no(colsC[B, E])
                             for B in range(nat) for E in Dn[B]
                             if (B, E) in patoms and len(colsC[B, E]))
        cnt["y_flops"] = sum(2 * na(dom[A, B]) * ao_of[A].size * ao_of[B].size * nut[B]
                             for B in range(nat) for A in self.Ay[B])
        self.counts = cnt
        mean = lambda xs: float(np.mean([len(x) for x in xs]))  # noqa: E731
        self.sizes = dict(Pn_mean=mean(Pn), Dn_mean=mean(Dn), Ay_mean=mean(self.Ay),
                          Cz_mean=mean(Cz), U_aux_mean=mean(self.U_aux), N_aux_mean=mean(N_aux),
                          nutot_mean=float(np.mean(nut)))
        self.t_setup = dict(lists=t_lists)
        if count_only:
            return

        # metric (prototype: the full matrix; only local blocks are ever read)
        t = time.perf_counter()
        V = np.asarray(ferric.compute_metric_2c(mol, bs, aux, operator="erf", omega=omega))
        t_metric = time.perf_counter() - t

        # 3-index integrals: X^E = (N_E | Cz(E), E) for the robust term, and the fit blocks
        # (U'_B | Pn(B), B), U'_B = union of dom(A, B) over A in Pn(B)
        t = time.perf_counter()
        nint = 0
        X = []
        for E in range(nat):
            if robust and len(Cz[E]):
                xn, ai, li, ri = ints.eri3_block(aux, [int(k) for k in NR[E]],
                                                 [int(k) for k in Cz[E]], [E],
                                                 operator="erf", omega=omega)
                xn = np.asarray(xn)
                assert np.array_equal(np.asarray(ai), N_aux[E][near[E]])
                assert np.array_equal(np.asarray(li), self.nu[E])
                nint += xn.size
                x = np.zeros((len(N_aux[E]), self.nu[E].size, ao_of[E].size))
                x[near[E]] = xn
                del xn
            else:
                x = np.zeros((len(N_aux[E]), self.nu[E].size, ao_of[E].size))
            X.append(x)
        ops["eri3_robust"] = nint
        t_eri = time.perf_counter() - t

        t = time.perf_counter()
        self.c = {}
        fit_flops = nd_sum = nfit = 0
        for B in range(nat):
            ub = np.unique(np.concatenate([dom[A, B] for A in Pn[B]]))
            x, ai, li, _ = ints.eri3_block(aux, [int(k) for k in ub], [int(k) for k in Pn[B]], [B],
                                           operator="erf", omega=omega)
            x, ai = np.asarray(x), np.asarray(ai)
            nfit += x.size
            colstart = np.cumsum([0] + [ao_of[k].size for k in Pn[B]])
            for j, A in enumerate(Pn[B]):
                d = auxi(dom[A, B])
                blk = x[pos(d, ai)][:, colstart[j]:colstart[j + 1], :]
                cho = sl.cho_factor(V[np.ix_(d, d)])
                self.c[A, B] = sl.cho_solve(cho, blk.reshape(len(d), -1)).reshape(blk.shape)
                n = len(d)
                fit_flops += n ** 3 / 3 + 2 * n * n * blk.shape[1] * blk.shape[2]
                nd_sum += n
        ops["eri3_fit"] = nfit
        ops["eri3_integrals"] = nint + nfit
        ops["fit_flops"] = fit_flops
        ops["n_pairs"] = len(self.c)
        ops["aux_per_pair_mean"] = nd_sum / len(self.c)
        ops["coef_words"] = sum(v.size for v in self.c.values())
        t_fit = time.perf_counter() - t

        # Z^E = X^E - 1/2 V c (robust) or 1/2 V c (plain), stored (|N_E|, nE, n_nuE)
        t = time.perf_counter()
        zfl = 0
        self.Z = []
        for E in range(nat):
            z = X[E]
            colstart = np.cumsum([0] + [ao_of[k].size for k in Cz[E]])
            for j, C in enumerate(Cz[E]):
                d = auxi(dom[C, E])
                c = self.c[C, E]
                w = V[np.ix_(N_aux[E], d)] @ c.reshape(len(d), -1)
                zfl += 2 * w.size * len(d)
                sign = np.where(near[E], -0.5, 0.5) if robust else np.full(len(N_aux[E]), 0.5)
                z[:, colstart[j]:colstart[j + 1], :] += sign[:, None, None] * w.reshape(
                    len(N_aux[E]), c.shape[1], c.shape[2])
            self.Z.append(np.ascontiguousarray(z.transpose(0, 2, 1)))
            X[E] = None
        ops["z_flops"] = zfl
        ops["z_words"] = sum(z.size for z in self.Z)

        # build index maps
        self.nutot, self.blocks, self.c_rows = [], {}, {}
        for B in range(nat):
            nt = np.unique(np.concatenate([aoi(colsC[B, E]) for E in Dn[B]]))
            self.nutot.append(nt)
            for E in Dn[B]:
                if (B, E) not in patoms or not len(colsC[B, E]):
                    continue
                pa = auxi(patoms[B, E])
                nc = aoi(colsC[B, E])
                self.blocks[B, E] = (pos(pa, N_aux[E]), pos(pa, self.U_aux[B]),
                                     pos(nc, self.nu[E]), pos(nc, nt))
            for A in self.Ay[B]:
                self.c_rows[A, B] = pos(auxi(dom[A, B]), self.U_aux[B])
        t_z = time.perf_counter() - t
        self.t_setup = dict(lists=t_lists, metric=t_metric, eri3=t_eri, fit=t_fit, z=t_z)
        for k in ("eri3_robust", "eri3_fit", "coef_words", "z_words"):
            assert ops[k] == cnt[k], (k, ops[k], cnt[k])
        if verbose:
            print("  setup: " + " ".join(f"{k}={v:.1f}s" for k, v in self.t_setup.items())
                  + f"  sizes {self.sizes}  rss={rss():.2f}GB", flush=True)

    def k(self, D):
        """K (robust or plain) of a symmetric AO density (the one the lists were made from, or
        one with the same block pattern); returns (K, ops)."""
        ao_of = self.ao_of
        Y = np.zeros((self.nao, self.nao))
        hfl = yfl = 0
        for B in range(self.nat):
            aB = ao_of[B]
            nU = len(self.U_aux[B])
            nt = self.nutot[B]
            H = np.zeros((nU, aB.size, nt.size))
            for E in self.Dn[B]:
                blk = self.blocks.get((B, E))
                if blk is None:
                    continue
                rN, rU, cZ, cT = blk
                Zs = self.Z[E][rN][:, :, cZ]  # (r, nE, c)
                r, nE, nc = Zs.shape
                tmp = D[np.ix_(aB, ao_of[E])] @ Zs.transpose(1, 0, 2).reshape(nE, -1)
                H[np.ix_(rU, np.arange(aB.size), cT)] += tmp.reshape(aB.size, r, nc).transpose(1, 0, 2)
                hfl += 2 * aB.size * nE * r * nc
            for A in self.Ay[B]:
                c = self.c[A, B]  # (nd, nA, nB)
                h = H[self.c_rows[A, B]].reshape(-1, nt.size)
                Y[np.ix_(ao_of[A], nt)] += c.transpose(1, 0, 2).reshape(c.shape[1], -1) @ h
                yfl += 2 * c.size * nt.size
        return Y + Y.T, dict(h_flops=hfl, y_flops=yfl)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--extra", type=int, default=1)
    ap.add_argument("--rc", type=float, default=0.0)
    ap.add_argument("--t-k", type=float, nargs="+", default=[1e-8])
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--dens", choices=["proj", "scf"], default="proj")
    ap.add_argument("--exact", action="store_true", help="also time exact erf LinK (link_k, CSB)")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--r-rob", type=float, default=None,
                    help="robust (exact 3-index) rows only for aux atoms within r_rob of the s atom E")
    ap.add_argument("--count-only", action="store_true", help="operation counts from the lists only")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    mol = molecule(a.name)
    bs = ferric.BasisSet.bundled("def2-svp")
    zs = mol.atomic_numbers()
    aux = omega_basis(zs, extra=a.extra)
    if a.dens == "proj":
        D = proj_density(a.name)
    else:
        from pari_acc import density
        D = density(a.name, mol, bs)
    nheavy = sum(z > 1 for z in zs)
    rec = dict(mol=Path(a.name).stem, nat=len(zs), heavy=nheavy, extra=a.extra, rc=a.rc,
               r_rob=a.r_rob,
               robust=not a.plain, dens=a.dens)
    ex = None
    if a.exact:
        ints = ferric.AoIntegrals(mol, bs)
        t = time.perf_counter()
        Kx, st = ints.link_k(D, operator="erf", omega=OMEGA, screening="csb")
        rec["t_link"] = time.perf_counter() - t
        rec["link_quartets"] = st["quartets"]
        ex = -0.25 * float(np.sum(D * np.asarray(Kx)))
        rec["E_exact"] = ex
        print(f"{rec['mol']}: exact LinK erf K {rec['t_link']:.1f}s quartets={st['quartets']:.3e}"
              f" E_LR={ex:.9f}", flush=True)
        del Kx, ints
    for t_K in a.t_k:
        t = time.perf_counter()
        pk = PariK(mol, bs, aux, D, rc=a.rc, t_K=t_K, robust=not a.plain,
                   count_only=a.count_only, r_rob=a.r_rob)
        t_setup = time.perf_counter() - t
        c = pk.counts
        print(f"{rec['mol']} t_K={t_K:g} counts: " + " ".join(f"{k}={v:.3e}" for k, v in c.items())
              + f"  sizes {pk.sizes}", flush=True)
        if a.count_only:
            if a.json:
                with open(a.json, "a") as fh:
                    fh.write(json.dumps(dict(rec, t_K=t_K, nao=pk.nao, naux=pk.naux, counts=c,
                                             sizes=pk.sizes, count_only=True)) + "\n")
            continue
        times = []
        for _ in range(a.reps):
            t = time.perf_counter()
            K, bops = pk.k(D)
            times.append(time.perf_counter() - t)
        assert bops["h_flops"] == c["h_flops"] and bops["y_flops"] == c["y_flops"]
        e = -0.25 * float(np.sum(D * K))
        out = dict(rec, t_K=t_K, nao=pk.nao, naux=pk.naux, t_setup=t_setup, setup=pk.t_setup,
                   t_build=min(times), ops={**pk.ops, **bops}, counts=c, sizes=pk.sizes, E=e,
                   dE=None if ex is None else (e - ex) * 1e6, rss=rss())
        print(f"{rec['mol']} nao={pk.nao} naux={pk.naux} t_K={t_K:g} rc={a.rc} extra={a.extra}: "
              f"setup {t_setup:.1f}s build {min(times):.2f}s  E={e:.9f}"
              + ("" if ex is None else f"  dE={out['dE']:.3f} uEh ({out['dE'] / nheavy:.4f}/heavy)")
              + f"  build GF={(bops['h_flops'] + bops['y_flops']) / 1e9:.2f}"
              f" coef={pk.ops['coef_words'] * 8 / 1e9:.3f}GB Z={pk.ops['z_words'] * 8 / 1e9:.3f}GB"
              f" eri3={pk.ops['eri3_integrals']:.3e} rss={rss():.2f}GB", flush=True)
        if a.json:
            with open(a.json, "a") as fh:
                fh.write(json.dumps(out) + "\n")
        del pk


if __name__ == "__main__":
    main()
