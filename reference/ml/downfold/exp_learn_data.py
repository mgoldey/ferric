"""Generate dressing data for C2v-deformed H2O: for each (r,theta) compute H_eff (k virtuals, nested=4),
express in the local basis, store plain bare/dressed spatial tensors.  usage: exp_learn_data.py K"""

import sys, os, numpy as np, time
import lib, downfold as df, local
from exp_gate1 import system
from geoms import h2o

K = int(sys.argv[1]) if len(sys.argv) > 1 else 2
OUT = f"/home/user/ferric-ml/ms-downfold/data_k{K}"
os.makedirs(OUT, exist_ok=True)
GRID = {  # name -> (r, theta)
    **{
        f"tr{i}": rt
        for i, rt in enumerate(
            [
                (0.88, 100),
                (0.88, 110),
                (0.95, 98),
                (0.95, 105),
                (1.00, 112),
                (1.00, 102),
                (1.06, 100),
                (1.06, 110),
                (0.92, 108),
                (1.03, 106),
            ]
        )
    },
    **{
        f"te{i}": rt
        for i, rt in enumerate([(0.91, 103), (0.98, 108), (1.04, 104), (0.90, 111)])
    },
    **{f"ex{i}": rt for i, rt in enumerate([(1.15, 105), (0.82, 104)])},
}


def anchors(S, atoms):
    from exp_gate1b import SPECS
    import downfold2 as d2

    return d2.ao_subset(atoms, "cc-pvdz", SPECS["min"])


for name, (r, th) in GRID.items():
    fn = f"{OUT}/{name}.npz"
    if os.path.exists(fn):
        continue
    t = time.time()
    atoms = h2o(r, th)
    S = system(atoms, "cc-pvdz")
    e0, f, v, no, N = S["e0"], S["f"], S["v"], S["no"], S["N"]
    nP = 2 * K
    n = no + nP
    npP = n // 2
    keep = anchors(S, atoms)
    I = S["I"]
    C = S["C"]
    nocc = S["nocc"]
    Cp = C[:, : nocc + K]
    M = Cp.T @ I["S"][:, keep]  # (nP_spatial, nanchor)
    assert M.shape[0] == M.shape[1], M.shape
    w, U = np.linalg.eigh(M.T @ M)
    Lm = (
        M @ U @ np.diag(w**-0.5) @ U.T
    )  # projected anchors, Loewdin, in canonical-P' coords
    # Lm columns = local orbitals expressed in canonical P' orbitals (orthonormal)
    assert np.allclose(Lm.T @ Lm, np.eye(Lm.shape[1]), atol=1e-8)
    H = df.heff(e0, f, v, no, nP, nested=4)
    e0p, fp, vp = df.p_block(H, no, nP)
    fb, vb = f[:n, :n], v[:n, :n, :n, :n]
    # spin-orbital canonical (interleaved) -> local: Uso = kron(Lm, 1)
    Us = np.kron(Lm, np.eye(2))
    out = {}
    for tag, (ff, vv, ee) in dict(eff=(fp, vp, e0p), bare=(fb, vb, e0)).items():
        c, h, vpl = local.to_plain(ee, ff, vv, no)
        h = Us.T @ h @ Us
        vpl = np.einsum("pqrs,pa,qb,rc,sd->abcd", vpl, Us, Us, Us, Us, optimize=True)
        hs, G = local.spatial(h, vpl)
        out[f"c_{tag}"] = c
        out[f"h_{tag}"] = hs
        out[f"G_{tag}"] = G
    # canonical HF occupied in local basis (spin orbital coefficients) for the SCF guess
    Cocc = Us.T @ np.eye(n)[:, :no]
    out["Cocc"] = Cocc
    out["Ef"] = lib.ccsd_so(f, v, no) + e0 if name.startswith(("te", "ex")) else np.nan
    out["e0"] = e0
    out["r"] = r
    out["th"] = th
    np.savez(fn, **out)
    print(name, r, th, f"{time.time() - t:.0f}s", flush=True)
