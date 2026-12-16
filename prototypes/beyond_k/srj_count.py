"""Work model for the SHORT-RANGE half of an omega-split Coulomb build.

Counts shell quartets (bra pair, ket pair) of erfc(omega_J r)/r J whose s-type bound
    |(ab|erfc|cd)| <~ M_ab M_cd [erf(sqrt(mu) R)/R - erf(sqrt(mu_w) R)/R],
    mu = pq/(p+q), 1/mu_w = 1/p + 1/q + 1/omega^2, R = |P - Q|
exceeds tau (default 1e-10), with M_ab = max over primitive pairs of
|c_a c_b| e^{-ab/p R_AB^2} (pi/p)^1.5 and p the most diffuse primitive pair of the shell
pair (largest extent). This is an ESTIMATE (s-type, no angular factors), density-free,
so it counts the SR work's growth, not its exact size. The full-Coulomb count with the
same rule is ~N_pairs^2 (1/R never drops below tau for any molecule here).
usage: srj_count.py N [omega_J ...]  -> JSON lines
"""
import json, math, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erf
import ferric
import lrgrid as lg

n = int(sys.argv[1]); omegas = [float(x) for x in sys.argv[2:]] or [0.3]
tau, pair_tau = 1e-10, 1e-12
mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{n}.xyz")
bs = ferric.BasisSet.bundled("def2-svp")
sh = lg.build_shells(mol, bs)
P, M, pmin = [], [], []
for A in range(len(sh)):
    for B in range(A + 1):
        a, b = sh[A], sh[B]; R2 = float(((a.center - b.center) ** 2).sum())
        best, pm, cen = 0.0, None, None
        for ea, ca in zip(a.exps, a.coefs):
            for eb, cb in zip(b.exps, b.coefs):
                p = ea + eb
                m = abs(ca * cb) * math.exp(-ea * eb / p * R2) * (math.pi / p) ** 1.5
                best = max(best, m)
                if pm is None or p < pm:
                    pm, cen = p, (ea * a.center + eb * b.center) / p
        if best > pair_tau:
            P.append(cen); M.append(best); pmin.append(pm)
P, M, pmin = np.array(P), np.array(M), np.array(pmin)
npairs = len(M); tree = cKDTree(P); Mmax = M.max()
for w in omegas:
    # cutoff radius where the largest possible SR term falls below tau
    pq = pmin.min()
    def f(R, p=pq, q=pq):
        mu = p * q / (p + q); muw = 1 / (1 / p + 1 / q + 1 / w**2)
        return (erf(np.sqrt(mu) * R) - erf(np.sqrt(muw) * R)) / R
    rc = next(r for r in np.arange(0.5, 200, 0.25) if Mmax * Mmax * f(r) < tau)
    count = 0
    for i0 in range(0, npairs, 2000):
        i1 = min(npairs, i0 + 2000)
        nb = tree.query_ball_point(P[i0:i1], rc)
        for k, js in enumerate(nb):
            i = i0 + k; js = np.array(js); js = js[js <= i]
            R = np.maximum(np.linalg.norm(P[js] - P[i], axis=1), 1e-9)
            p, q = pmin[i], pmin[js]
            mu = p * q / (p + q); muw = 1 / (1 / p + 1 / q + 1 / w**2)
            b = M[i] * M[js] * (erf(np.sqrt(mu) * R) - erf(np.sqrt(muw) * R)) / R
            count += int((b > tau).sum())
    print(json.dumps({"n": n, "omega_J": w, "nao": int(sum(s.nf for s in sh)), "shell_pairs": npairs,
                      "sr_quartets": count, "coulomb_quartets": npairs * (npairs + 1) // 2,
                      "sr_partners_per_pair": 2 * count / npairs, "r_cut": float(rc)}), flush=True)
