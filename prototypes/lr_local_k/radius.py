"""How far M_i reaches: q(A, i) = max_{mu on A} |(S C)_mu,i| against the distance of
atom A from LMO i's centroid, for the LMOs near the cluster centre (bulk-like).

  radius.py XYZ DENS.npy   -> per t_m: the distance within which M_i is complete for
                              95% / 50% of the core LMOs, and q's decay length

The bulk |M| then follows from the liquid's atom density (3 x 0.0334 A^-3) without
needing a cluster large enough to contain the domain.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import ferric
from local_k import lmos

BOHR = 0.52917721
xyzf, densf = Path(sys.argv[1]), Path(sys.argv[2])
mol = ferric.Molecule.from_xyz(str(xyzf))
bs = ferric.BasisSet.bundled("def2-svp")
ints = ferric.AoIntegrals(mol, bs)
S = np.asarray(ints.overlap())
D = np.load(densf)
C, cent, _ = lmos(mol, bs, S, D)
xyz = np.array(mol.coords_bohr())
ao_at = np.array(ints.ao_atoms())
SC = np.abs(S @ C)
q = np.array([SC[ao_at == A].max(0) for A in range(len(xyz))])  # (nat, nocc)
dist = np.linalg.norm(xyz[:, None] - cent[None], axis=-1)  # (nat, nocc)
rc = np.linalg.norm(cent - xyz.mean(0), axis=1)
rmax_cluster = np.linalg.norm(xyz - xyz.mean(0), axis=1).max()
core = np.flatnonzero(rc <= 6.0)
out = {"xyz": xyzf.name, "nat": len(xyz), "n_core": len(core), "cluster_radius_bohr": rmax_cluster}
print(f"{xyzf.stem}: nat {len(xyz)}, cluster radius {rmax_cluster:.1f} bohr, core LMOs {len(core)}")
# decay: median log10 q in distance bins, core LMOs
bins = np.arange(0, rmax_cluster + 4, 2.0)
dc, qc = dist[:, core].ravel(), q[:, core].ravel()
dec = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (dc >= lo) & (dc < hi)
    if m.sum() > 5:
        dec.append((float(lo), float(hi), int(m.sum()), float(np.median(np.log10(qc[m]))),
                    float(np.log10(qc[m].max()))))
out["decay"] = dec
print("  d (bohr)   n   median log10 q   max log10 q")
for lo, hi, n, med, mx in dec:
    print(f"  {lo:4.0f}-{hi:<4.0f} {n:5d}   {med:6.2f}         {mx:6.2f}")
out["tm"] = {}
for tm in (1e-6, 1e-5, 1e-4):
    # r_out: the farthest atom with q >= tm, per core LMO
    r_out = np.array([dist[q[:, i] >= tm, i].max() for i in core])
    out["tm"][f"{tm:g}"] = {"r_out_median": float(np.median(r_out)), "r_out_max": float(r_out.max()),
                            "touches_surface": float(np.mean(r_out + rc[core] > rmax_cluster - 2))}
    print(f"  tm {tm:g}: farthest M atom from the centroid, core LMOs: median {np.median(r_out):.1f} "
          f"max {r_out.max():.1f} bohr ({np.median(r_out) * BOHR:.1f} A); "
          f"share reaching the cluster surface {out['tm'][f'{tm:g}']['touches_surface']:.2f}")
# bulk estimate of |M_i|: P(q >= tm | d) from the core LMOs where sampled, a normal model of
# log10 q (mean linear in d, spread from 8-14 bohr) beyond, times the liquid's atom density.
from math import erf, sqrt  # noqa: E402

RHO = 3 * 0.0334 * BOHR**3  # atoms per bohr^3
fit = (dc >= 8) & (dc < min(rmax_cluster, 18))
a1, a0 = np.polyfit(dc[fit], np.log10(qc[fit]), 1)
sd = float(np.std(np.log10(qc[fit]) - (a0 + a1 * dc[fit])))
out["log10q_fit"] = {"slope_per_bohr": float(a1), "intercept": float(a0), "sd": sd}
print(f"  log10 q ~ {a0:.2f} {a1:+.3f} d (bohr), spread sd {sd:.2f} (8-{min(rmax_cluster, 18):.0f} bohr)")
edges = np.arange(0, 60.01, 1.0)
for tm in (1e-6, 1e-5, 1e-4):
    tot, tot_d = 0.0, 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dc >= lo) & (dc < hi)
        if m.sum() >= 20 and hi <= rmax_cluster:
            p = float(np.mean(qc[m] >= tm))
        else:
            z = (np.log10(tm) - (a0 + a1 * 0.5 * (lo + hi))) / sd
            p = 0.5 * (1 - erf(z / sqrt(2)))
        tot += p * RHO * 4 / 3 * np.pi * (hi**3 - lo**3)
    # D_i: every atom within R = 6 bohr of an M atom; approximate the M region by the
    # sphere holding |M| atoms at liquid density, padded by R
    r_m = (tot / (RHO * 4 / 3 * np.pi)) ** (1 / 3)
    tot_d = RHO * 4 / 3 * np.pi * (r_m + 6.0) ** 3
    out["tm"][f"{tm:g}"].update(bulk_M_atoms=tot, bulk_D_atoms=tot_d, bulk_D_aux=tot_d / 3 * 64)
    print(f"  tm {tm:g}: bulk |M| ~ {tot:.0f} atoms ({tot / 3:.0f} waters, sphere r {r_m:.1f} bohr), "
          f"|D| ~ {tot_d:.0f} atoms ({tot_d / 3:.0f} waters, ~{tot_d / 3 * 64:.0f} aux)")
Path(f"water/radius_{xyzf.stem}.json").write_text(json.dumps(out, indent=1))
