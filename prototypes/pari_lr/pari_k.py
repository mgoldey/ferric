"""Sparse (atom-blocked) robust PARI-K for long-range (erf) exchange, AO-direct (no LMOs).

For an AO product (m on A, l on B), c^{AB} = V_dd^-1 (d|ml) with d = dom(A, B) (pair atoms plus
atoms within rc bohr of A or B; rc = 0 is pure PARI). With Z_{P,ns} = (P|ns) - 1/2 (V c^{ns})_P
(robust; plain: Z = 1/2 V c^{ns}),

    K = Y + Y^T,   Y_mn = sum_{l in B, P in dom(A,B)} c^{AB}_{P,ml} H^B_{P,l,n},
    H^B_{P,l,n} = sum_{E near B} sum_{s in E} D_ls Z^E_{P,s,n}

which is the Dunlap form  sum_ls D_ls [(ml~|ns) + (ml|ns~) - (ml~|ns~)].

Sets (all atom lists, fixed by geometry, never by the density):
    Pn[B]  atoms A whose products with B are kept: max erf Schwarz Q_AB >= t_pair
    Dn[B]  atoms E with max |D_BE| >= t_D (density blocks a build may use; set from the first
           density: an SCF would refresh the lists when the pattern changes). The geometric
           alternative |R_B - R_E| <= r_D fails: AO density tails reach 1e-2 at 14 bohr.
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
    def __init__(self, mol, bs, aux, *, rc=0.0, t_pair=1e-10, r_D=None, D=None, t_D=1e-5,
                 robust=True, omega=OMEGA, verbose=True):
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

        # pair and density neighbour lists
        Q = np.asarray(ints.schwarz(operator="erf", omega=omega))
        sa = np.array(ints.shell_atoms())
        QA = np.zeros((nat, nat))
        np.maximum.at(QA, (sa[:, None], sa[None, :]), Q)
        self.Pn = Pn = [np.where(QA[:, B] >= t_pair)[0] for B in range(nat)]
        if r_D is not None:
            self.Dn = Dn = [np.where(dist[B] <= r_D)[0] for B in range(nat)]
        else:  # from the density: atom blocks with max |D_BE| >= t_D
            DA = np.zeros((nat, nat))
            np.maximum.at(DA, (ao_at[:, None], ao_at[None, :]), np.abs(D))
            self.Dn = Dn = [np.where(DA[B] >= t_D)[0] for B in range(nat)]
        dom = {}
        for B in range(nat):
            for A in Pn[B]:
                dom[A, B] = np.unique(np.concatenate(
                    [[A, B], np.where((dist[A] <= rc) | (dist[B] <= rc))[0]])) if rc > 0 \
                    else np.unique([A, B])
        U = [np.unique(np.concatenate([dom[A, B] for A in Pn[B]])) for B in range(nat)]
        N = [np.unique(np.concatenate([U[B] for B in Dn[E]])) for E in range(nat)]
        auxi = lambda ats: np.concatenate([aux_of[k] for k in ats])  # noqa: E731
        self.U_aux = [auxi(U[B]) for B in range(nat)]
        N_aux = [auxi(N[E]) for E in range(nat)]
        t_lists = time.perf_counter() - t0

        # metric (prototype: the full matrix; only local blocks are ever read)
        t = time.perf_counter()
        V = np.asarray(ferric.compute_metric_2c(mol, bs, aux, operator="erf", omega=omega))
        t_metric = time.perf_counter() - t

        # 3-index integrals per E: (N_E | Pn[E], E)
        t = time.perf_counter()
        X = []
        nint = 0
        for E in range(nat):
            x, ai, li, ri = ints.eri3_block(aux, [int(k) for k in N[E]], [int(k) for k in Pn[E]],
                                            [E], operator="erf", omega=omega)
            x = np.asarray(x)
            assert np.array_equal(np.asarray(ai), N_aux[E]) and np.array_equal(np.asarray(ri), ao_of[E])
            assert np.array_equal(np.asarray(li), np.concatenate([ao_of[k] for k in Pn[E]]))
            X.append(x)
            nint += x.size
        ops["eri3_integrals"] = nint
        t_eri = time.perf_counter() - t

        # positions helper: rows of aux set `sub` inside aux set `sup` (both sorted)
        pos = lambda sub, sup: np.searchsorted(sup, sub)  # noqa: E731

        # fits c^{AB} (n_d, nA, nB), read from X^B
        t = time.perf_counter()
        self.c = {}
        self.c_rows = {}  # rows of dom(A,B) inside U_B
        fit_flops = 0
        nd_sum = 0
        for B in range(nat):
            colstart = np.cumsum([0] + [ao_of[k].size for k in Pn[B]])
            for j, A in enumerate(Pn[B]):
                d = auxi(dom[A, B])
                blk = X[B][pos(d, N_aux[B])][:, colstart[j]:colstart[j + 1], :]
                cho = sl.cho_factor(V[np.ix_(d, d)])
                c = sl.cho_solve(cho, blk.reshape(len(d), -1)).reshape(blk.shape)
                self.c[A, B] = c
                self.c_rows[A, B] = pos(d, self.U_aux[B])
                n = len(d)
                fit_flops += n ** 3 / 3 + 2 * n * n * blk.shape[1] * blk.shape[2]
                nd_sum += n
        ops["fit_flops"] = fit_flops
        ops["n_pairs"] = len(self.c)
        ops["aux_per_pair_mean"] = nd_sum / len(self.c)
        ops["coef_words"] = sum(v.size for v in self.c.values())
        t_fit = time.perf_counter() - t

        # Z^E = X^E - 1/2 V c  (robust) or 1/2 V c (plain), stored (|N_E|, nE, n_nuE)
        t = time.perf_counter()
        zfl = 0
        self.Z = []
        self.nu = []
        for E in range(nat):
            z = X[E] if robust else np.zeros_like(X[E])
            colstart = np.cumsum([0] + [ao_of[k].size for k in Pn[E]])
            for j, C in enumerate(Pn[E]):
                d = auxi(dom[C, E])
                c = self.c[C, E]
                w = V[np.ix_(N_aux[E], d)] @ c.reshape(len(d), -1)
                zfl += 2 * w.size * len(d)
                z[:, colstart[j]:colstart[j + 1], :] += (-0.5 if robust else 0.5) * w.reshape(
                    len(N_aux[E]), c.shape[1], c.shape[2])
            self.Z.append(np.ascontiguousarray(z.transpose(0, 2, 1)))
            self.nu.append(np.concatenate([ao_of[k] for k in Pn[E]]))
            X[E] = None
        ops["z_flops"] = zfl
        ops["z_words"] = sum(z.size for z in self.Z)
        self.Zrows = {(B, E): pos(self.U_aux[B], N_aux[E]) for B in range(nat) for E in Dn[B]}
        # columns of each E's nu set inside nutot(B)
        self.nutot, self.nucols = [], {}
        for B in range(nat):
            nt = np.unique(np.concatenate([self.nu[E] for E in Dn[B]]))
            self.nutot.append(nt)
            for E in Dn[B]:
                self.nucols[B, E] = pos(self.nu[E], nt)
        t_z = time.perf_counter() - t
        self.t_setup = dict(lists=t_lists, metric=t_metric, eri3=t_eri, fit=t_fit, z=t_z)
        self.sizes = dict(
            Pn_mean=float(np.mean([len(p) for p in Pn])), Dn_mean=float(np.mean([len(d) for d in Dn])),
            U_aux_mean=float(np.mean([len(u) for u in self.U_aux])),
            N_aux_mean=float(np.mean([len(n) for n in N_aux])),
            nutot_mean=float(np.mean([len(n) for n in self.nutot])))
        if verbose:
            print(f"  setup: " + " ".join(f"{k}={v:.1f}s" for k, v in self.t_setup.items())
                  + f"  sizes {self.sizes}  rss={rss():.2f}GB", flush=True)

    def k(self, D, t_D=1e-10):
        """K (robust or plain) of a symmetric AO density; returns (K, ops)."""
        ao_of = self.ao_of
        Y = np.zeros((self.nao, self.nao))
        hfl = yfl = 0
        skipped = 0
        for B in range(self.nat):
            aB = ao_of[B]
            nU = len(self.U_aux[B])
            nt = self.nutot[B]
            H = np.zeros((nU, aB.size, nt.size))
            for E in self.Dn[B]:
                DBE = D[np.ix_(aB, ao_of[E])]
                if np.abs(DBE).max() < t_D:
                    skipped += 1
                    continue
                Zs = self.Z[E][self.Zrows[B, E]]  # (nU, nE, nnu)
                nE, nnu = Zs.shape[1], Zs.shape[2]
                tmp = DBE @ Zs.transpose(1, 0, 2).reshape(nE, -1)  # (nB, nU*nnu)
                H[:, :, self.nucols[B, E]] += tmp.reshape(aB.size, nU, nnu).transpose(1, 0, 2)
                hfl += 2 * aB.size * nE * nU * nnu
            for A in self.Pn[B]:
                c = self.c[A, B]  # (nd, nA, nB)
                h = H[self.c_rows[A, B]].reshape(-1, nt.size)  # (nd*nB, nnut)
                Y[np.ix_(ao_of[A], nt)] += c.transpose(1, 0, 2).reshape(c.shape[1], -1) @ h
                yfl += 2 * c.size * nt.size
        return Y + Y.T, dict(h_flops=hfl, y_flops=yfl, skipped_DBE=skipped)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--extra", type=int, default=1)
    ap.add_argument("--rc", type=float, default=0.0)
    ap.add_argument("--t-pair", type=float, default=1e-10)
    ap.add_argument("--r-d", type=float, default=None, help="geometric density range (fails)")
    ap.add_argument("--t-d", type=float, nargs="+", default=[1e-5])
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--dens", choices=["proj", "scf"], default="proj")
    ap.add_argument("--exact", action="store_true", help="also time exact erf LinK (link_k, CSB)")
    ap.add_argument("--reps", type=int, default=1)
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
               t_pair=a.t_pair, robust=not a.plain, dens=a.dens)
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
    r_D = a.r_d
    for t_D in a.t_d:
        t = time.perf_counter()
        pk = PariK(mol, bs, aux, rc=a.rc, t_pair=a.t_pair, r_D=r_D, D=D, t_D=t_D,
                   robust=not a.plain)
        t_setup = time.perf_counter() - t
        times = []
        for _ in range(a.reps):
            t = time.perf_counter()
            K, bops = pk.k(D, t_D=0.0)
            times.append(time.perf_counter() - t)
        e = -0.25 * float(np.sum(D * K))
        out = dict(rec, r_D=r_D, t_D=t_D, nao=pk.nao, naux=pk.naux, t_setup=t_setup, setup=pk.t_setup,
                   t_build=min(times), ops={**pk.ops, **bops}, sizes=pk.sizes, E=e,
                   dE=None if ex is None else (e - ex) * 1e6, rss=rss())
        print(f"{rec['mol']} nao={pk.nao} naux={pk.naux} t_D={t_D:g} t_pair={a.t_pair:g} rc={a.rc} extra={a.extra}: "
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
