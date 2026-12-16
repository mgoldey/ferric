"""Collocation points per shell pair: one grid vs a power-of-2 multigrid (CP2K-style).

Smoothed pair (exponent q) times the potential (residual kernel wr) has bandwidth ~q + wr^2,
so the spacing it needs is h(q) = c / sqrt(q + wr^2). c is calibrated so the most compact
pair (q -> beta) gets the spacing that measured 3e-5 uEh/atom at omega=0.3 (h=1.0).
Single grid: every pair on h(beta). Multigrid: each pair on the coarsest level h_fine*2^k
<= h(q_pair). Box radius per primitive as in lrgrid.collocate_pair.
usage: multigrid_count.py 20 --omega 0.15 0.3 0.6 1.0
"""
import argparse, json, math, sys
import numpy as np
import ferric
sys.path.insert(0, "/home/user/ferric/prototypes/lr_grid")
import lrgrid as lg

ap = argparse.ArgumentParser(); ap.add_argument("n", type=int)
ap.add_argument("--omega", type=float, nargs="+", default=[0.15, 0.3, 0.6, 1.0])
ap.add_argument("--eps", type=float, default=1e-11)
a = ap.parse_args()
mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{a.n}.xyz")
sh = lg.build_shells(mol, ferric.BasisSet.bundled("def2-svp"))
b3 = lg.optimal_beta(0.3); c = 1.0 * math.sqrt(b3 + lg.kernel_split(0.3, b3) ** 2)
for w in a.omega:
    beta = lg.optimal_beta(w); wr = lg.kernel_split(w, beta)
    hf = c / math.sqrt(beta + wr * wr)
    single = multi = 0.0; npairs = 0; levels = {}
    for A in range(len(sh)):
        for B in range(A + 1):
            sa, sb = sh[A], sh[B]; R2 = float(((sa.center - sb.center) ** 2).sum())
            rad, qmin = 0.0, None
            for ea, ca in zip(sa.exps, sa.coefs):
                for eb, cb in zip(sb.exps, sb.coefs):
                    p = ea + eb
                    pref = abs(ca * cb) * math.exp(-ea * eb / p * R2) * (math.pi / p) ** 1.5
                    if pref < a.eps * 1e-2:
                        continue
                    q, _ = lg.smoothed_params(p, beta)
                    r = math.sqrt(max(math.log(pref / a.eps), 0.0) / q) + 0.75 * (sa.l + sb.l) / math.sqrt(q)
                    rad = max(rad, r + math.sqrt(R2) / 2); qmin = q if qmin is None else min(qmin, q)
            if qmin is None:
                continue
            npairs += 1
            single += (2 * rad / hf + 1) ** 3
            k = max(0, int(math.floor(math.log2((c / math.sqrt(qmin + wr * wr)) / hf))))
            levels[k] = levels.get(k, 0) + 1
            multi += (2 * rad / (hf * 2 ** k) + 1) ** 3
    print(json.dumps(dict(n=a.n, omega=w, h_fine=round(hf, 3), pairs=npairs,
                          single_pts_per_pair=round(single / npairs), multigrid_pts_per_pair=round(multi / npairs),
                          pairs_per_level=dict(sorted(levels.items())))), flush=True)
