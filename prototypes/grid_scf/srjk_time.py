"""Time ferric's existing jk(D, erfc) with screening=schwarz vs csb (J and K in one pass),
against LinK K alone, at a converged density. usage: srjk_time.py 8 16 32"""
import json, sys, time
import numpy as np
import ferric
bs = ferric.BasisSet.bundled("def2-svp"); w = 0.3
for n in map(int, sys.argv[1:]):
    mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{n}.xyz")
    ints = ferric.AoIntegrals(mol, bs)
    r = ferric.run_rhf(mol, bs, df_j_aux="def2-universal-jkfit", df_k_aux="def2-universal-jkfit")
    D = np.asarray(r.density()) if callable(getattr(r, "density", None)) else np.asarray(r.density)
    out = dict(n=n, nao=D.shape[0])
    ref = None
    for scr in ["schwarz", "csb"]:
        t0 = time.perf_counter(); J, K = ints.jk(D, operator="erfc", omega=w, screening=scr); out[f"t_jk_{scr}"] = round(time.perf_counter() - t0, 2)
        J, K = np.asarray(J), np.asarray(K)
        if ref is None: ref = (J, K)
        else: out["csb_vs_schwarz_max_dJ"] = float(np.abs(J - ref[0]).max()); out["max_dK"] = float(np.abs(K - ref[1]).max())
    t0 = time.perf_counter(); ints.link_k(D, operator="erfc", omega=w, screening="csb"); out["t_link_k_csb"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out), flush=True)
