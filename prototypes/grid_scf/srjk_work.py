"""SR (erfc, omega=0.3) work at a converged density: LinK K quartets (csb, ferric's counter)
vs SR-J quartets screened by the same rigorous CSB bound,
    |(ij|kl)| <= min(Q_ij Q_kl, M_ik M_jl, M_il M_jk),  kept if bound * Dmax_kl > thresh
(the J build contracts D over the ket). If omega_J = omega_K, one erfc pass serves both.
usage: srjk_work.py 8 16 [--thresh 1e-12]
"""
import json, sys, time
import numpy as np
import ferric
bs = ferric.BasisSet.bundled("def2-svp"); thresh = 1e-12; w = 0.3
for n in map(int, sys.argv[1:]):
    mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{n}.xyz")
    ints = ferric.AoIntegrals(mol, bs)
    r = ferric.run_rhf(mol, bs, df_j_aux="def2-universal-jkfit", df_k_aux="def2-universal-jkfit")
    D = np.asarray(r.density()) if callable(getattr(r, "density", None)) else np.asarray(r.density)
    t0 = time.perf_counter(); K, work = ints.link_k(D, operator="erfc", omega=w, screening="csb"); tk = time.perf_counter() - t0
    Q = np.asarray(ints.schwarz(operator="erfc", omega=w)); M = np.asarray(ints.csb_m(operator="erfc", omega=w))
    off = list(ints.shell_offsets()); ns = Q.shape[0]
    if len(off) == ns:
        off = off + [D.shape[0]]
    Dm = np.array([[np.abs(D[off[i]:off[i + 1], off[j]:off[j + 1]]).max() for j in range(ns)] for i in range(ns)])
    I, J = np.triu_indices(ns); q = Q[I, J]; keep = q * Q.max() > thresh; I, J, q = I[keep], J[keep], q[keep]
    dm = Dm[I, J]; cnt = 0; cnt_schwarz = 0
    for c0 in range(0, len(I), 2000):
        i, j, qi = I[c0:c0 + 2000, None], J[c0:c0 + 2000, None], q[c0:c0 + 2000, None]
        b = np.minimum(qi * q[None], np.minimum(M[i, I[None]] * M[j, J[None]], M[i, J[None]] * M[j, I[None]]))
        cnt += int((b * dm[None] > thresh).sum()); cnt_schwarz += int((qi * q[None] * dm[None] > thresh).sum())
    print(json.dumps(dict(n=n, nao=D.shape[0], shell_pairs=len(I), t_link_k_sr=round(tk, 2),
                          k_quartets=work["quartets"], j_quartets_csb=cnt, j_quartets_schwarz=cnt_schwarz,
                          j_over_k=cnt / work["quartets"])), flush=True)
