"""Exact shell-quartet survivors (from full 4-index ERIs) vs a distance-aware estimator.

Exchange term (mu nu|lam sig) D_{nu sig} kept when max|(..)| * max|D_{nu sig}| > t.
Estimator for erfc: min(Q^e_mn Q^e_ls, Q^c_mn Q^c_ls * erfc(w * R_eff)), with
R_eff = max(0, |P_mn - P_ls| - x_mn - x_ls), P the Gaussian-product centre of the
pairs' most diffuse primitives and x = sqrt(ln(1/eps)/p) their extent.
"""

import argparse
import math
import time

import numpy as np
import ferric
from scipy.special import erfc

ANG = 1.0 / 0.529177210903


def shell_meta(mol, bas, ints):
    z = mol.atomic_numbers()
    xyz = np.asarray(mol.coords_bohr())
    atoms = ints.shell_atoms()
    amin, cen = [], []
    k = 0
    while k < len(atoms):
        a = atoms[k]
        for sh in bas.shells(z[a]):
            amin.append(min(sh[2]))
            cen.append(xyz[a])
            k += 1
    return np.array(amin), np.array(cen)


def pair_geom(amin, cen, eps):
    p = amin[:, None] + amin[None, :]
    pc = (amin[:, None, None] * cen[:, None, :] + amin[None, :, None] * cen[None, :, :]) / p[..., None]
    ext = np.sqrt(math.log(1.0 / eps) / p)
    return pc, ext


def survivors(bound4_fn, dsh, t, ns):
    tot = 0
    for nu in range(ns):
        for sig in range(ns):
            d = dsh[nu, sig]
            if d == 0:
                continue
            tot += int(np.count_nonzero(bound4_fn(nu, sig) * d > t))
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz", nargs="+")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--thresh", type=float, default=1e-10)
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-2, 1e-4, 1e-6])
    ap.add_argument("--exact", action="store_true")
    args = ap.parse_args()
    w = args.omega / ANG
    for path in args.xyz:
        mol = ferric.Molecule.from_xyz(path)
        bas = ferric.BasisSet.bundled(args.basis)
        res = ferric.run_rhf(mol, bas)
        dm = np.asarray(res.density() if callable(res.density) else res.density)
        ints = ferric.AoIntegrals(mol, bas)
        off = list(ints.shell_offsets())
        off = off + [dm.shape[0]] if off[-1] != dm.shape[0] else off
        ns = len(off) - 1
        sl = [slice(off[i], off[i + 1]) for i in range(ns)]
        dsh = np.array([[np.abs(dm[sl[i], sl[j]]).max() for j in range(ns)] for i in range(ns)])
        qc = np.asarray(ints.schwarz("coulomb"))
        qe = np.asarray(ints.schwarz("erfc", w))
        amin, cen = shell_meta(mol, bas, ints)
        mcs = {"coulomb": np.asarray(ints.csb_m("coulomb")), "erfc": np.asarray(ints.csb_m("erfc", w))}
        qs = {"coulomb": qc, "erfc": qe}

        def csb(nu, sig, op):
            """(mu nu|lam sig) <= min(Q_mn Q_ls, M_ml M_ns, M_ms M_nl), over (mu, lam)."""
            m_, q_ = mcs[op], qs[op]
            mm = np.minimum(m_ * m_[nu, sig], np.outer(m_[:, sig], m_[nu, :]))
            return np.minimum(np.outer(q_[:, nu], q_[:, sig]), mm)
        print(f"{path.split('/')[-1]}: {mol.natoms()} atoms nao={dm.shape[0]} shells={ns}", flush=True)
        t = args.thresh
        n_c = survivors(lambda nu, sig: np.outer(qc[:, nu], qc[:, sig]), dsh, t, ns)
        n_s = survivors(lambda nu, sig: np.outer(qe[:, nu], qe[:, sig]), dsh, t, ns)
        print(f"  Schwarz: coulomb {n_c:.3e}  erfc {n_s:.3e}  ratio {n_s/n_c:.3f}", flush=True)
        n_cb = survivors(lambda nu, sig: csb(nu, sig, "coulomb"), dsh, t, ns)
        n_eb = survivors(lambda nu, sig: csb(nu, sig, "erfc"), dsh, t, ns)
        print(f"  CSB: coulomb {n_cb:.3e}  erfc {n_eb:.3e}  erfc/coulomb-Schwarz {n_eb/n_c:.3f}  "
              f"erfc/coulomb-CSB {n_eb/n_cb:.3f}", flush=True)
        for eps in args.eps:
            pc, ext = pair_geom(amin, cen, eps)

            def est(nu, sig, pc=pc, ext=ext):
                r = np.linalg.norm(pc[:, nu][:, None, :] - pc[:, sig][None, :, :], axis=-1)
                reff = np.maximum(0.0, r - ext[:, nu][:, None] - ext[:, sig][None, :])
                return np.minimum(np.outer(qe[:, nu], qe[:, sig]),
                                  np.outer(qc[:, nu], qc[:, sig]) * erfc(w * reff))

            n_e = survivors(est, dsh, t, ns)
            print(f"  estimator eps={eps:g}: erfc {n_e:.3e}  ratio {n_e/n_c:.3f}", flush=True)
            if args.exact:
                args._est = getattr(args, "_est", {})
                args._est[eps] = est
        if args.exact:
            for op, om in (("coulomb", None), ("erfc", w)):
                tt = time.perf_counter()
                g = np.asarray(ints.eri(op, om, max_gb=8.0))
                mx = np.zeros((ns, ns, ns, ns))
                for a in range(ns):
                    for b in range(ns):
                        blk = np.abs(g[sl[a], sl[b]])  # (na, nb, nao, nao)
                        r = np.maximum.reduceat(np.maximum.reduceat(blk, off[:-1], axis=2), off[:-1], axis=3)
                        mx[a, b] = r.max(axis=(0, 1))
                del g
                n_x = survivors(lambda nu, sig: mx[:, nu, :, sig], dsh, t, ns)
                print(f"  exact {op}: {n_x:.3e} ({time.perf_counter()-tt:.0f}s)", flush=True)
                worst = max(float((mx[:, nu, :, sig] / np.maximum(csb(nu, sig, op), 1e-300)).max())
                            for nu in range(ns) for sig in range(ns))
                print(f"    CSB {op}: max |exact|/bound over all quartets {worst:.6f} (<= 1 = rigorous)", flush=True)
                if op == "erfc":
                    for eps, est in args._est.items():
                        bad = 0
                        for nu in range(ns):
                            for sig in range(ns):
                                if dsh[nu, sig] == 0:
                                    continue
                                ex = mx[:, nu, :, sig] * dsh[nu, sig] > t
                                bad += int(np.count_nonzero(ex & ~(est(nu, sig) * dsh[nu, sig] > t)))
                        print(f"    eps={eps:g}: exact survivors the estimator drops: {bad}", flush=True)


if __name__ == "__main__":
    main()
