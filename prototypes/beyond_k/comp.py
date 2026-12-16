"""Per-component cost of one wB97X/def2-SVP SCF iteration at a FIXED density (alkane C_n).

Times each non-exchange piece with ferric's own builders, one thread:
  J      split RI-J (def2-universal-jkfit), direct: what run_dft switches to when the stored
         RI-J tensor does not fit; set-up and one build.
  XC     AoIntegrals.xc_functional("HYB_GGA_XC_WB97X") construction (grid) and .eval(D).
  diag   X^T F X, eigh, back-transform (numpy/OpenBLAS, 1 thread): ferric's 'diagonalize'.
  orth   S eigendecomposition -> X (once per geometry).
  DIIS   commutator FDS - SDF and an 8-vector extrapolation.
  dens   C_occ C_occ^T.
  boys   ferric.boys_localize of the occupied orbitals (what a local-exchange route needs).
usage: comp.py N DENSITY.npy [--skip xc,boys]   -> one JSON line on stdout
"""
import json, resource, sys, time
from pathlib import Path
import numpy as np
import ferric

n, dpath = int(sys.argv[1]), sys.argv[2]
skip = set(sys.argv[sys.argv.index("--skip") + 1].split(",")) if "--skip" in sys.argv else set()
mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{n}.xyz")
bs = ferric.BasisSet.bundled("def2-svp")
aux = ferric.BasisSet.bundled("def2-universal-jkfit")
ints = ferric.AoIntegrals(mol, bs)
nao, nocc = ints.nao, ints.nelec // 2
D = np.load(dpath)
out = {"n": n, "nao": nao, "nocc": nocc}

def tm(f, reps=1):
    best = 1e30
    for _ in range(reps):
        t = time.perf_counter(); r = f(); best = min(best, time.perf_counter() - t)
    return best, r

t, S = tm(ints.overlap); out["t_S"] = t
t, H = tm(ints.hcore); out["t_hcore"] = t
t, (w, U) = tm(lambda: np.linalg.eigh(S), 2); X = U / np.sqrt(w); out["t_orth"] = t

t, jb = tm(lambda: ints.split_ri_j(aux)); out["t_J_setup"] = t; out["naux"] = jb.naux
t, J = tm(lambda: jb.j(D), 2); out["t_J"] = t

if "xc" not in skip:
    t, xcf = tm(lambda: ints.xc_functional("HYB_GGA_XC_WB97X")); out["t_XC_setup"] = t
    t, (exc, V) = tm(lambda: xcf.eval(D), 2); out["t_XC"] = t
    out["rss_after_xc_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
else:
    V = np.zeros_like(D)
F = H + J + V  # exchange omitted: costs are independent of the matrix values

def diag():
    e, c = np.linalg.eigh(X.T @ F @ X)
    return X @ c
t, C = tm(diag, 2); out["t_diag"] = t
Cocc = C[:, :nocc]
t, _ = tm(lambda: 2.0 * Cocc @ Cocc.T, 3); out["t_dens"] = t

rng = np.random.default_rng(0)
Fs = [F + 1e-3 * rng.standard_normal(F.shape) for _ in range(8)]
def diis():
    errs = []
    for f in Fs:
        fds = f @ D @ S
        e = X.T @ (fds - fds.T) @ X
        errs.append(e)
    B = np.array([[np.vdot(a, b) for b in errs] for a in errs])
    m = len(errs); A = -np.ones((m + 1, m + 1)); A[:m, :m] = B; A[m, m] = 0
    rhs = np.zeros(m + 1); rhs[m] = -1
    cof = np.linalg.solve(A, rhs)[:m]
    return sum(c * f for c, f in zip(cof, Fs))
# per iteration ferric forms ONE commutator and one m-term extrapolation; time all 8, divide.
t, _ = tm(diis, 2); out["t_diis_8comm"] = t

if "boys" not in skip:
    t, br = tm(lambda: ferric.boys_localize(mol, bs, Cocc)); out["t_boys"] = t
    out["boys_iters"] = br.iterations
out["peak_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(json.dumps(out), flush=True)
