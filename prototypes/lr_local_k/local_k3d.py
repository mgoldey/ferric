"""The local LR K of local_k.py (fit=lmo, mode=atom) with bounded memory, for 3D.

local_k.py's x_atom keeps every X_i = (P|mu i) on D_i x M_i at once, and one
eri3_block per mu-atom over the union of D_i: in a 3D cluster both are GBs. Here:

  * LMOs are split into spatially compact groups (recursive coordinate bisection of
    the centroids) whose X_i fit in --xgb; each group runs local_k's atom-blocked
    integral pass over only its own LMOs. Integrals shared by two groups are
    computed twice: `recompute` reports the integral triples / the unbatched count.
  * each (aux union | A | nbr(A)) block is cut along nbr(A) into pieces <= --bgb.

The result is the same K as LocalK.build(V, "atom", "lmo") (checked by --check on
small systems).

  local_k3d.py XYZ DENS.npy [--tm 1e-5 1e-4] [--tc 1e-6] [--R 6] [--exact] [--global]
               [--stats-only] [--exact-cache J] [--json OUT]
  (exact: set RAYON_NUM_THREADS in the environment; it is recorded)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sl

sys.path.insert(0, "/home/user/ferric/prototypes/lr_family")
import ferric  # noqa: E402
from family import family_basis  # noqa: E402
from local_k import OMEGA, LocalK, lmos, rss  # noqa: E402


def groups(cent, weight, cap):
    """Recursive bisection of the LMO centroids until each group's weight <= cap."""
    out = []

    def split(idx):
        if weight[idx].sum() <= cap or len(idx) == 1:
            out.append(idx)
            return
        ax = np.ptp(cent[idx], axis=0).argmax()
        o = idx[np.argsort(cent[idx, ax], kind="stable")]
        h = len(o) // 2
        split(o[:h])
        split(o[h:])

    split(np.arange(len(cent)))
    return out


class LocalK3D(LocalK):
    def per_lmo(self):
        ao = lambda atoms: sum(len(self.ao_of[A]) for A in atoms)  # noqa: E731
        m_ao = np.array([ao(d[1]) for d in self.dom])
        d_aux = np.array([self.naux_atom[d[2]].sum() for d in self.dom])
        return m_ao, d_aux

    def triples(self, members=None):
        """AO-level integral triples of the atom-blocked pass over these LMOs."""
        members = range(len(self.dom)) if members is None else members
        users = {}
        for i in members:
            for A in self.dom[i][1]:
                users.setdefault(A, []).append(i)
        nao_nbr = [sum(len(self.ao_of[B]) for B in np.flatnonzero(self.nbr[A]))
                   for A in range(len(self.ao_of))]
        tot = 0
        for A, us in users.items():
            dh = np.unique(np.concatenate([self.dom[i][2] for i in us]))
            tot += self.naux_atom[dh].sum() * len(self.ao_of[A]) * nao_nbr[A]
        return float(tot)

    def build_batched(self, V, xgb=0.8, bgb=0.25):
        nao = sum(len(a) for a in self.ao_of)
        K = np.zeros((nao, nao))
        t = dict(eri3_block=0.0, contract=0.0, fit=0.0, kloc=0.0)
        m_ao, d_aux = self.per_lmo()
        cent = self.cent
        gs = groups(cent, m_ao * d_aux * 8.0 / 1e9, xgb)
        trip = 0.0
        t_all = time.perf_counter()
        for g in gs:
            users = {}
            for i in g:
                for A in self.dom[i][1]:
                    users.setdefault(A, []).append(i)
            ia_i = {i: self._aux_index(self.dom[i][2]) for i in g}
            mcol = {}
            X = {}
            for i in g:
                off, c = {}, 0
                for A in self.dom[i][1]:
                    off[A] = c
                    c += len(self.ao_of[A])
                mcol[i] = off
                X[i] = np.zeros((len(ia_i[i]), c))
            for A, us in users.items():
                dh = np.unique(np.concatenate([self.dom[i][2] for i in us]))
                right = np.flatnonzero(self.nbr[A])
                nP = self.naux_atom[dh].sum()
                nA = len(self.ao_of[A])
                per = max(1, int(bgb * 1e9 / (8.0 * nP * nA)))  # right AOs per piece
                pieces, cur, n = [], [], 0
                for B in right:
                    nb = len(self.ao_of[B])
                    if cur and n + nb > per:
                        pieces.append(cur)
                        cur, n = [], 0
                    cur.append(int(B))
                    n += nb
                pieces.append(cur)
                Y = None
                for pc in pieces:
                    t0 = time.perf_counter()
                    blk, ia, il, ir = self.ints.eri3_block(self.aux, dh.tolist(), [int(A)], pc,
                                                           operator="erf", omega=OMEGA)
                    t1 = time.perf_counter()
                    p, a_, r = blk.shape
                    trip += p * a_ * r
                    y = (blk.reshape(p * a_, r) @ self.C[np.ix_(ir, us)]).reshape(p, a_, len(us))
                    del blk
                    Y = y if Y is None else Y + y
                    t["eri3_block"] += t1 - t0
                    t["contract"] += time.perf_counter() - t1
                for k, i in enumerate(us):
                    rows = np.searchsorted(ia, ia_i[i])
                    c = mcol[i][A]
                    X[i][:, c:c + nA] = Y[rows, :, k]
                del Y
            for i in g:
                t2 = time.perf_counter()
                ia = ia_i[i]
                Vd = V[np.ix_(ia, ia)]
                Xi = X.pop(i)
                Cf = sl.cho_solve(sl.cho_factor(Vd, check_finite=False), Xi, check_finite=False)
                t3 = time.perf_counter()
                cx = Cf.T @ Xi
                kl = cx + cx.T - Cf.T @ (Vd @ Cf)
                il = np.concatenate([self.ao_of[A] for A in self.dom[i][1]])
                K[np.ix_(il, il)] += 2.0 * kl
                t["fit"] += t3 - t2
                t["kloc"] += time.perf_counter() - t3
        t["total"] = time.perf_counter() - t_all
        return 0.5 * (K + K.T), t, {"groups": len(gs), "triples": trip}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz", type=Path)
    ap.add_argument("dens", type=Path)
    ap.add_argument("--tm", type=float, nargs="*", default=[1e-5, 1e-4])
    ap.add_argument("--tc", type=float, default=1e-6)
    ap.add_argument("--R", type=float, default=6.0)
    ap.add_argument("--xgb", type=float, default=0.8)
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--global", dest="glob", action="store_true")
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--check", action="store_true", help="compare with LocalK.build (small only)")
    ap.add_argument("--exact-cache", type=Path, help="E_exact json cache")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    mol = ferric.Molecule.from_xyz(str(a.xyz))
    bs = ferric.BasisSet.bundled("def2-svp")
    ints = ferric.AoIntegrals(mol, bs)
    aux = family_basis(mol.atomic_numbers(), 1)
    D = np.load(a.dens)
    S = np.asarray(ints.overlap())
    e = lambda K: -0.25 * float(np.sum(D * K))  # noqa: E731
    out = {"xyz": a.xyz.name, "dens": a.dens.name, "nat": mol.natoms(), "nao": ints.nao,
           "naux": ints.n_aux(aux), "runs": []}
    t = time.perf_counter()
    C, cent, conv = lmos(mol, bs, S, D)
    out.update(nocc=C.shape[1], t_localize=time.perf_counter() - t, boys_conv=conv)
    print(f"{a.xyz.stem} [{a.dens.stem}]: nat={mol.natoms()} nao={ints.nao} naux={out['naux']} "
          f"nocc={C.shape[1]} boys {out['t_localize']:.1f}s conv={conv}", flush=True)
    if a.exact:
        ex = None
        if a.exact_cache and a.exact_cache.exists():
            ex = json.loads(a.exact_cache.read_text())
            out.update(E_exact=ex["E_exact"], t_exact=ex["t_exact"], exact_threads=ex["threads"])
        else:
            t = time.perf_counter()
            Kx, st = ints.link_k(D, operator="erf", omega=OMEGA, thresh=1e-11, screening="csb")
            out.update(E_exact=e(np.asarray(Kx)), t_exact=time.perf_counter() - t,
                       exact_threads=os.environ.get("RAYON_NUM_THREADS", "?"), quartets=st["quartets"])
            del Kx
            if a.exact_cache:
                a.exact_cache.write_text(json.dumps({"E_exact": out["E_exact"], "t_exact": out["t_exact"],
                                                     "threads": out["exact_threads"]}))
        print(f"  exact erf link_k: {out['t_exact']:.1f}s ({out['exact_threads']} thr) "
              f"E_LR={out['E_exact']:.9f} rss={rss():.2f}GB", flush=True)
    V = None
    if not a.stats_only:
        t = time.perf_counter()
        V = np.asarray(ints.eri2(aux, operator="erf", omega=OMEGA))
        out["t_metric"] = time.perf_counter() - t
    if a.glob:
        nocc = C.shape[1]
        t = time.perf_counter()
        Kg = np.zeros((ints.nao, ints.nao))
        for _i0, _i1, b in ints.df_mo_batches(aux, C, np.eye(ints.nao), max_gb=0.5,
                                               operator="erf", omega=OMEGA):
            x = np.asarray(b).reshape(-1, ints.nao)
            Kg += x.T @ x
        Kg *= 2.0
        out.update(t_global=time.perf_counter() - t, E_global=e(Kg))
        msg = f"  global family-1 fit (df_mo): {out['t_global']:.1f}s E_LR={out['E_global']:.9f}"
        if "E_exact" in out:
            out["dE_global"] = (out["E_global"] - out["E_exact"]) * 1e6
            msg += f" dE={out['dE_global']:.3f} uEh"
        print(msg + f" nocc={nocc} rss={rss():.2f}GB", flush=True)
        del Kg
    for tm in a.tm:
        t = time.perf_counter()
        lk = LocalK3D(mol, bs, ints, aux, C, cent, R=a.R, tc=a.tc, tm=tm)
        lk.cent = cent
        t_dom = time.perf_counter() - t
        st = lk.stats()
        m_ao, d_aux = lk.per_lmo()
        r = {"tm": tm, "tc": a.tc, "R": a.R, "t_domains": t_dom,
             **{k: float(v) for k, v in st.items()},
             "M_ao_max": int(m_ao.max()), "D_atoms_max": int(max(len(d[2]) for d in lk.dom)),
             "M_atoms_max": int(max(len(d[1]) for d in lk.dom)),
             "nbr_ao_mean": float(np.mean([sum(len(lk.ao_of[B]) for B in np.flatnonzero(lk.nbr[A]))
                                           for A in range(len(lk.ao_of))])),
             "X_gb_total": float((m_ao * d_aux).sum() * 8 / 1e9),
             "triples_unbatched": lk.triples(),
             "fit_flops": float((d_aux**3 / 3 + 2.0 * d_aux**2 * m_ao).sum())}
        # the bulk value: LMOs whose centroid is within 6 bohr of the cluster centre
        xyz_ = np.array(mol.coords_bohr())
        core = np.linalg.norm(cent - xyz_.mean(0), axis=1) <= 6.0
        r.update(n_core=int(core.sum()),
                 core_M_atoms=float(np.mean([len(lk.dom[i][1]) for i in np.flatnonzero(core)])),
                 core_D_atoms=float(np.mean([len(lk.dom[i][2]) for i in np.flatnonzero(core)])),
                 core_M_ao=float(m_ao[core].mean()), core_D_aux=float(d_aux[core].mean()))
        msg = (f"  tm={tm:g}: |M| {st['M_atoms']:.1f} (max {r['M_atoms_max']}) atoms / {st['M_ao']:.0f} AO,"
               f" |L| {st['L_atoms']:.1f}, |D| {st['D_atoms']:.1f} atoms (max {r['D_atoms_max']}) /"
               f" aux {st['D_aux']:.0f} (max {st['D_aux_max']}), nbr AO {r['nbr_ao_mean']:.0f},"
               f" X {r['X_gb_total']:.2f} GB, triples {r['triples_unbatched'] / 1e9:.2f}e9,"
               f" fit {r['fit_flops'] / 1e9:.1f} GF; core ({r['n_core']} LMOs) |M| {r['core_M_atoms']:.1f}"
               f" atoms / {r['core_M_ao']:.0f} AO, |D| {r['core_D_atoms']:.1f} atoms / {r['core_D_aux']:.0f} aux")
        if not a.stats_only:
            K, tt, info = lk.build_batched(V, xgb=a.xgb)
            r.update(time=tt, **info, E=e(K))
            msg += (f"\n     build {tt['total']:.1f}s [eri3 {tt['eri3_block']:.1f} contract "
                    f"{tt['contract']:.1f} fit {tt['fit']:.1f} kloc {tt['kloc']:.1f}] groups "
                    f"{info['groups']} recompute {info['triples'] / r['triples_unbatched']:.2f}")
            if "E_exact" in out:
                r["dE"] = (r["E"] - out["E_exact"]) * 1e6
                msg += f" dE={r['dE']:.3f} uEh"
            if "E_global" in out:
                r["dE_vs_global"] = (r["E"] - out["E_global"]) * 1e6
                msg += f" (vs global {r['dE_vs_global']:+.3f})"
            if a.check:
                K2 = lk.build(V, "atom", "lmo")[0]
                r["check_maxdiff"] = float(np.abs(K - K2).max())
                msg += f" check |dK|={r['check_maxdiff']:.1e}"
            del K
        print(msg + f" rss={rss():.2f}GB", flush=True)
        out["runs"].append(r)
    out["maxrss_gb"] = rss()
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
