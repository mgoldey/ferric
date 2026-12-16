"""Feasibility: long-range Coulomb J_erf(omega_J) on ONE coarse uniform grid at fixed density.

Reuses prototypes/lr_grid/lrgrid.py (analytic collocation of Gaussian-smoothed AO pair
products + Hockney isolated FFT convolution). lr_grid refuted this for EXCHANGE because K
needs nao*nocc Poisson solves; Coulomb needs ONE density and ONE solve per iteration:

    rho~(g) = sum_{mu nu} D_{mu nu} rho~_{mu nu}(g)        (collocation pass 1, linear)
    V(g)    = h^3 sum_g' erf(wr|g-g'|)/|g-g'| rho~(g')      (one FFT, M log M)
    J_{mu nu} = h^3 sum_g rho~_{mu nu}(g) V(g)              (collocation pass 2, linear)

exact as h -> 0 (trapezoid on band-limited integrands). Blocks are recomputed in each
pass (nothing stored: memory = the grid). --neutral adds the nuclei (smoothed point
charges) so the grid sees the NEUTRAL total charge: the quantity an omega-split
electrostatics would put on the grid (J_LR + V_ne,LR + V_nn,LR together).

usage: jgrid.py N DENSITY.npy --h 0.8 [--omega 0.3] [--margin 10] [--ref] [--neutral]
"""
import argparse, json, math, resource, time
import numpy as np
import ferric
import lrgrid as lg

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int); ap.add_argument("dens")
ap.add_argument("--h", type=float, nargs="+", default=[0.8])
ap.add_argument("--omega", type=float, default=0.3)
ap.add_argument("--margin", type=float, default=10.0)
ap.add_argument("--eps", type=float, default=1e-11)
ap.add_argument("--ref", action="store_true")
ap.add_argument("--neutral", action="store_true")
ap.add_argument("--shift", type=float, default=0.0, help="grid origin shift, in units of h (egg-box test)")
a = ap.parse_args()

mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{a.n}.xyz")
bs = ferric.BasisSet.bundled("def2-svp")
ints = ferric.AoIntegrals(mol, bs)
D = np.load(a.dens); nao = D.shape[0]
coords = np.array(mol.coords_bohr()); Z = np.array(mol.atomic_numbers(), float)
t0 = time.perf_counter(); shells = lg.build_shells(mol, bs); t_shells = time.perf_counter() - t0
w = a.omega; beta = lg.optimal_beta(w); wr = lg.kernel_split(w, beta)

ref = None
if a.ref:
    t0 = time.perf_counter()
    Jref = np.asarray(ints.jk(D, operator="erf", omega=w)[0])
    ref = {"t_exact_jk": time.perf_counter() - t0, "EJ": 0.5 * float(np.vdot(D, Jref))}

def blocks():
    for A in range(len(shells)):
        for B in range(A + 1):
            r = lg.collocate_pair(shells[A], shells[B], grid, beta, a.eps)
            if r is not None:
                yield A, B, r

for h in a.h:
    grid = lg.make_grid(coords, h, a.margin)
    grid.origin = grid.origin + a.shift * h
    out = {"n": a.n, "nao": nao, "omega": w, "beta": beta, "wr": wr, "h": h, "margin": a.margin,
           "grid": list(grid.n), "npts": int(np.prod(grid.n)), "shift": a.shift, "t_shells": t_shells}
    # pass 1: density
    t0 = time.perf_counter(); rho = np.zeros(grid.n); nblk = 0; npairpts = 0
    for A, B, (lo, hi, blk) in blocks():
        sa, sb = shells[A], shells[B]
        d = D[sa.off:sa.off + sa.nf, sb.off:sb.off + sb.nf] * (1.0 if A == B else 2.0)
        rho[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += np.einsum("ab,abxyz->xyz", d, blk)
        nblk += 1; npairpts += blk[0, 0].size
    out["t_pass1"] = time.perf_counter() - t0; out["nblocks"] = nblk; out["pts_per_block"] = npairpts / nblk
    out["Nelec_grid"] = float(rho.sum() * h**3)
    src = -rho
    if a.neutral:  # nuclei smoothed by the same beta: Z (beta/pi)^1.5 exp(-beta r^2), sampled
        ax = [grid.axis(d, 0, grid.n[d]) for d in range(3)]
        for zA, R in zip(Z, coords):
            g = [np.exp(-beta * (ax[d] - R[d]) ** 2) for d in range(3)]
            src += zA * (beta / math.pi) ** 1.5 * np.einsum("x,y,z->xyz", *g)
    t0 = time.perf_counter(); hk = lg.Hockney(grid, wr); out["t_fft_setup"] = time.perf_counter() - t0
    t0 = time.perf_counter(); V = hk.potential(src); out["t_fft"] = time.perf_counter() - t0
    # pass 2: matrix (J of electrons = -(potential of -rho)); with --neutral it is J_LR + V_ne,LR
    t0 = time.perf_counter(); J = np.zeros((nao, nao))
    for A, B, (lo, hi, blk) in blocks():
        sa, sb = shells[A], shells[B]
        v = V[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        m = -np.einsum("abxyz,xyz->ab", blk, v) * h**3
        J[sa.off:sa.off + sa.nf, sb.off:sb.off + sb.nf] = m
        J[sb.off:sb.off + sb.nf, sa.off:sa.off + sa.nf] = m.T
    out["t_pass2"] = time.perf_counter() - t0
    out["E_mat"] = 0.5 * float(np.vdot(D, J))          # electrons-only: E_J,LR
    out["E_src"] = 0.5 * float(np.vdot(src, V)) * h**3  # whole-source electrostatic energy
    if ref and not a.neutral:
        out["t_exact_jk"] = ref["t_exact_jk"]; out["EJ_ref"] = ref["EJ"]
        out["dE_uEh"] = (out["E_mat"] - ref["EJ"]) * 1e6
        out["max_dJ"] = float(np.abs(J - Jref).max())
    out["peak_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(json.dumps(out), flush=True)
