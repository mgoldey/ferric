"""Sparse count of exchange quartets surviving screening, Coulomb vs erfc, at scale.

Term (mu nu|lam sig) D_{nu sig} kept when bound * |D_{nu sig}| > t. Bounds:
  coulomb  Q^c_{mu nu} Q^c_{lam sig}                         (LinK's Schwarz)
  erfc-S   Q^e_{mu nu} Q^e_{lam sig}                         (Schwarz, erfc)
  erfc-R   min(Q^e Q^e, Q^c Q^c erfc(w R_eff))               (distance-aware estimate)
  CSB      min(Q Q, M_{mu lam} M_{nu sig}, M_{mu sig} M_{nu lam}), M = sqrt(max|(mu mu|lam lam)|)
           (Thompson & Ochsenfeld 2017: RIGOROUS and distance-including), for both
           the coulomb and the erfc kernel
R_eff = max(0, |P_bra - P_ket| - x_bra - x_ket), P the product centre of the two
shells' most diffuse primitives, x = sqrt(ln(1/eps)/p). erfc-R dropped no exact
survivor on butane/hexane (sr_screen_exact.py).

Schwarz counts are exact over all nu (sorted search). erfc-R is evaluated on a
stride sample of nu rows and scaled; 'bulk' restricts nu to shells whose atom
lies within half the system's radius of its centroid, the large-N limit.
"""

import argparse
import math
import time

import numpy as np
import ferric
from scipy.special import erfc

ANG = 1.0 / 0.529177210903


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz")
    ap.add_argument("density")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--thresh", type=float, default=1e-10)
    ap.add_argument("--eps", type=float, default=1e-2)
    ap.add_argument("--sample", type=int, default=200)
    args = ap.parse_args()
    t0 = time.perf_counter()
    w, t = args.omega / ANG, args.thresh
    mol = ferric.Molecule.from_xyz(args.xyz)
    bas = ferric.BasisSet.bundled(args.basis)
    ints = ferric.AoIntegrals(mol, bas)
    dm = np.abs(np.load(args.density))
    off = list(ints.shell_offsets())
    off = off[:-1] if off[-1] == dm.shape[0] else off
    ns = len(off)
    dsh = np.maximum.reduceat(np.maximum.reduceat(dm, off, axis=0), off, axis=1)
    qc = np.asarray(ints.schwarz("coulomb"))
    qe = np.asarray(ints.schwarz("erfc", w))
    mc = np.asarray(ints.csb_m("coulomb"))
    me = np.asarray(ints.csb_m("erfc", w))
    z, xyz = mol.atomic_numbers(), np.asarray(mol.coords_bohr())
    sat = np.asarray(ints.shell_atoms())
    amin = []
    k = 0
    while k < ns:
        for sh in bas.shells(z[sat[k]]):
            amin.append(min(sh[2]))
            k += 1
    amin = np.array(amin)
    cen = xyz[sat]
    p = amin[:, None] + amin[None, :]
    pc = (amin[:, None, None] * cen[:, None, :] + amin[None, :, None] * cen[None, :, :]) / p[..., None]
    ext = np.sqrt(math.log(1.0 / args.eps) / p)

    qmax = qc.max()
    dmax = dsh.max(axis=1)
    near = [np.nonzero(qc[:, s] * qmax * dmax[s] > t)[0] for s in range(ns)]
    qbra = np.array([qc[near[s], s].max() if len(near[s]) else 0.0 for s in range(ns)])
    rad = np.linalg.norm(xyz - xyz.mean(0), axis=1)
    bulk_atoms = rad <= 0.5 * rad.max()

    nc = ne = 0
    for nu in range(ns):
        sig = np.nonzero(dsh[nu] * qbra[nu] * qbra > t)[0]
        a_c = np.sort(qc[near[nu], nu])
        a_e = np.sort(qe[near[nu], nu])
        for s in sig:
            d = dsh[nu, s]
            nb = near[s]
            nc += int(np.sum(len(a_c) - np.searchsorted(a_c, t / (d * qc[nb, s]), side="right")))
            ne += int(np.sum(len(a_e) - np.searchsorted(a_e, t / (d * np.maximum(qe[nb, s], 1e-300)), side="right")))
    print(f"{args.xyz.split('/')[-1]}: atoms={mol.natoms()} nao={dm.shape[0]} shells={ns}  "
          f"Schwarz coulomb {nc:.3e} erfc {ne:.3e} ratio {ne/nc:.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)

    rows = np.arange(ns)
    for label, pool in (("all", rows), ("bulk", rows[bulk_atoms[sat]])):
        pick = pool[:: max(1, len(pool) // args.sample)]
        sc = sr = scb = seb = 0
        for nu in pick:
            sig = np.nonzero(dsh[nu] * qbra[nu] * qbra > t)[0]
            if len(sig) == 0:
                continue
            mb = near[nu]
            ket_l = np.concatenate([near[s] for s in sig])
            ket_s = np.concatenate([np.full(len(near[s]), s) for s in sig])
            dk = dsh[nu, ket_s]
            kc, ke = qc[ket_l, ket_s] * dk, qe[ket_l, ket_s] * dk
            kp, kx = pc[ket_l, ket_s], ext[ket_l, ket_s]
            bc, be, bp, bx = qc[mb, nu], qe[mb, nu], pc[mb, nu], ext[mb, nu]
            step = max(1, 4_000_000 // max(1, len(mb)))
            for j in range(0, len(ket_l), step):
                sl = slice(j, j + step)
                cpass = bc[:, None] * kc[None, sl] > t
                r = np.linalg.norm(bp[:, None, :] - kp[None, sl, :], axis=-1)
                reff = np.maximum(0.0, r - bx[:, None] - kx[None, sl])
                est = np.minimum(be[:, None] * ke[None, sl], bc[:, None] * kc[None, sl] * erfc(w * reff))
                sc += int(np.count_nonzero(cpass))
                sr += int(np.count_nonzero(est > t))
                ll, ss, dd = ket_l[sl], ket_s[sl], dk[sl]
                for m_, q_, b_, k_, tag in ((mc, bc, None, kc, "c"), (me, be, None, ke, "e")):
                    mm = np.minimum(m_[mb][:, ll] * m_[nu, ss][None, :], m_[mb][:, ss] * m_[nu, ll][None, :])
                    csb = np.minimum(q_[:, None] * k_[None, sl], mm * dd[None, :])
                    n_ = int(np.count_nonzero(csb > t))
                    if tag == "c":
                        scb += n_
                    else:
                        seb += n_
        print(f"  {label}: sampled {len(pick)}/{len(pool)} shell rows  coulomb {sc:.3e} "
              f"erfc-R {sr:.3e}  ratio {sr/max(sc,1):.3f} | CSB coulomb {scb:.3e} erfc {seb:.3e} "
              f"erfc/coulomb-Schwarz {seb/max(sc,1):.3f} erfc/coulomb-CSB {seb/max(scb,1):.3f}  "
              f"({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
