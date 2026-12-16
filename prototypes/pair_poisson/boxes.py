"""Pair-Poisson stage 0, grid part: s_ij, pair-density supports and box sizes (no FFT).

For Boys LMOs φ_i (common.setup) and the exact pair energies e_ij from pairs.py:

1. s_ij = ∫|φ_i φ_j| on a pyscf Becke grid (level 3, the "medium" XC grid stand-in), and
   the brainstorm's rigorous bound e_ij <= (2ω/√π) s_ij².
2. φ_i evaluated POINTWISE on a uniform sampling grid (spacing HV) — never truncated by C.
   For each kept pair (e_ij >= PAIR_CUT) and value cut c in VCUTS:
     supp_c(ρ_ij) = {r : |φ_i(r) φ_j(r)| >= c}
   its bounding box, its volume, the Becke points inside it, and the |ρ_ij| mass outside it.
3. Box on the Hockney lattice (h in HS, snapped to a global lattice) =
   bbox(supp) + smoothing margin m, with m from ρ̃ = G_β * ρ (β = 0.307, lr_grid):
     ρ̃(r) <= s_ij (β/π)^{3/2} exp(-β d²) <= c  =>  m = sqrt(ln(s_ij (β/π)^{3/2} / c) / β).
   Hockney isolated-boundary padding doubles every axis (padded = Π 2 n_a).
   The W box (what W = K C needs: u_ij over supp φ_j and supp φ_i) is the bbox of
   {s_ij |φ_j| >= c} ∪ {s_ij |φ_i| >= c} plus the same margin (u_ij <= (2ω/√π) s_ij).
Writes .cache/boxes_<name>.npz (per-pair arrays) for cost.py.

    python boxes.py NAME
"""

from __future__ import annotations

import sys
import time

import numpy as np
from scipy.special import erf

import common
import ferric

HV = 0.5                    # sampling spacing (bohr) for value supports
PAD = 12.0                  # sampling box beyond the outermost atom (bohr)
VCUTS = (1e-6, 1e-8, 1e-10)
HS = (1.0, 1.2)
PAIR_CUT = 1e-11            # pairs evaluated: e_ij >= this (the loosest pair cut reported)
PHI_FLOOR = 1e-11           # per-LMO crop: |φ| >= this
B32 = (common.BETA / np.pi) ** 1.5
LOGBIN = 10.0 ** np.arange(-14, 2.01, 0.05)   # Becke-count bins in |φ| (conservative)


def becke_grid(mol):
    from pyscf import dft, gto
    z = mol.atomic_numbers()
    xyz = np.asarray(mol.coords_bohr())
    sym = {1: "H", 6: "C", 8: "O"}
    pm = gto.M(atom=[(sym[int(a)], tuple(r)) for a, r in zip(z, xyz)], unit="Bohr",
               basis="sto-3g", verbose=0)
    g = dft.gen_grid.Grids(pm)
    g.level = 3
    g.build(with_non0tab=False)
    return np.asarray(g.coords), np.asarray(g.weights)


def kern(r):
    """erf(ωr)/r and its r-derivative (finite at r = 0)."""
    w = common.OMEGA
    r = np.maximum(r, 1e-8)
    k = erf(w * r) / r
    dk = (2 * w / np.sqrt(np.pi) * np.exp(-(w * r) ** 2) * r - erf(w * r)) / r**2
    return k, dk


def trunc_first_order(pr, rho, m, X):
    """First-order energy lost by dropping ρ outside supp m: 2 (ρ_in | erf | ρ_out), with
    ρ_in as monopole + dipole about its |ρ| centroid, ρ_out on a stride-2 subgrid (|ρ| >= 1e-13).
    Positive = the pair energy e_ij is underestimated (E_K too high by this)."""
    hv3 = HV**3
    w = np.where(m, rho, 0.0)
    W = w.sum(dtype=np.float64)
    R = np.array([np.einsum("ijk,i->", w, X[0]), np.einsum("ijk,j->", w, X[1]),
                  np.einsum("ijk,k->", w, X[2])]) / W
    pin = np.where(m, pr, 0.0)
    Q = float(pin.sum(dtype=np.float64)) * hv3
    d = np.array([np.einsum("ijk,i->", pin, X[0] - R[0]), np.einsum("ijk,j->", pin, X[1] - R[1]),
                  np.einsum("ijk,k->", pin, X[2] - R[2])]) * hv3
    sub = (slice(None, None, 2),) * 3
    o = (~m[sub]) & (rho[sub] >= 1e-13)
    if not o.any():
        return 0.0
    ii = np.nonzero(o)
    q = pr[sub][o].astype(np.float64) * 8 * hv3
    rv = np.column_stack([X[a][::2][ii[a]] - R[a] for a in range(3)])
    dist = np.sqrt((rv**2).sum(1))
    k, dk = kern(dist)
    V = Q * k - (rv @ d) / np.maximum(dist, 1e-8) * dk
    return 2.0 * float((q * V).sum())


def lmo_values(mol, bs, C, pts, batch=20000):
    out = np.empty((len(pts), C.shape[1]))
    for a in range(0, len(pts), batch):
        ao = np.asarray(ferric.eval_ao_on_points(mol, bs, pts[a:a + batch], memory_budget_gb=1.0))
        out[a:a + batch] = ao @ C
    return out


def main(name: str):
    t0 = time.perf_counter()
    mol, bs, ints, C = common.setup(name)
    nocc = C.shape[1]
    e = np.load(common.CACHE / f"e_{name}_1e-11.npy")
    xyz = np.asarray(mol.coords_bohr())
    # --- 1. s_ij on the Becke grid
    bp, bw = becke_grid(mol)
    s = np.zeros((nocc, nocc))
    for a in range(0, len(bp), 20000):
        ph = np.abs(lmo_values(mol, bs, C, bp[a:a + 20000]))
        s += ph.T @ (ph * bw[a:a + 20000, None])
    t_s = time.perf_counter() - t0
    print(f"{name}: becke {len(bp)} pts, s_ij done {t_s:.0f}s rss={common.rss():.2f}GB", flush=True)
    # --- 2. uniform sampling grid, per-LMO crops
    lo = xyz.min(0) - PAD
    n = np.ceil((xyz.max(0) + PAD - lo) / HV).astype(int) + 1
    axes = [lo[a] + HV * np.arange(n[a]) for a in range(3)]
    # Becke points per sampling cell (for collocation counts)
    cell = np.floor((bp - lo) / HV + 0.5).astype(int)
    ok = np.all((cell >= 0) & (cell < n), axis=1)
    nbecke = np.zeros(n, dtype=np.int32)
    np.add.at(nbecke, tuple(cell[ok].T), 1)
    del bp, bw, cell
    # pass 1: per-LMO crop box (|φ| >= PHI_FLOOR), streamed over x-slabs
    bmin = np.full((nocc, 3), 10**9)
    bmax = np.full((nocc, 3), -1)
    yy, zz = np.meshgrid(axes[1], axes[2], indexing="ij")
    slab_pts = lambda ix: np.column_stack([np.full(yy.size, axes[0][ix]), yy.ravel(), zz.ravel()])
    xs = range(n[0])
    for ix in xs:
        v = lmo_values(mol, bs, C, slab_pts(ix)).reshape(n[1], n[2], nocc)
        m = np.abs(v) >= PHI_FLOOR
        anyy, anyz = m.any(1), m.any(0)
        for i in np.nonzero(m.any((0, 1)))[0]:
            jy = np.nonzero(anyy[:, i])[0]
            jz = np.nonzero(anyz[:, i])[0]
            bmin[i] = np.minimum(bmin[i], (ix, jy[0], jz[0]))
            bmax[i] = np.maximum(bmax[i], (ix, jy[-1], jz[-1]))
    crops = [np.zeros(bmax[i] - bmin[i] + 1, dtype=np.float32) for i in range(nocc)]
    mb = sum(c.nbytes for c in crops) / 1e9
    print(f"  crops {mb:.2f} GB, mean crop {np.mean([c.size for c in crops]):.0f} pts "
          f"({time.perf_counter()-t0:.0f}s)", flush=True)
    for ix in xs:
        v = lmo_values(mol, bs, C, slab_pts(ix)).reshape(n[1], n[2], nocc).astype(np.float32)
        for i in range(nocc):
            if bmin[i, 0] <= ix <= bmax[i, 0]:
                crops[i][ix - bmin[i, 0]] = v[bmin[i, 1]:bmax[i, 1] + 1,
                                              bmin[i, 2]:bmax[i, 2] + 1, i]
    print(f"  sampled ({time.perf_counter()-t0:.0f}s) rss={common.rss():.2f}GB", flush=True)
    # --- 3. per pair (i <= j, e_ij >= PAIR_CUT)
    # ordered pairs (i, j) for every built column j (all of them unless pairs.py sampled);
    # weights turn sums over these into estimates over all unordered / ordered pairs
    cols = np.nonzero(~np.isnan(e[0]))[0]
    es = np.where(np.isnan(e.T), e, 0.5 * (e + e.T))      # symmetrize where both are built
    jj, ii = np.meshgrid(cols, np.arange(nocc), indexing="ij")
    jj, ii = jj.ravel(), ii.ravel()
    keep = es[ii, jj] >= PAIR_CUT
    iu, ju = ii[keep], jj[keep]
    scale = nocc / len(cols)
    w_unord = scale * np.where(iu == ju, 1.0, 0.5)
    w_ord = np.full(len(iu), scale)
    npair = len(iu)
    nv = len(VCUTS)
    sup_lo = np.full((npair, nv, 3), np.nan)
    sup_hi = np.full((npair, nv, 3), np.nan)
    wlo = np.full((npair, nv, 3), np.nan)
    whi = np.full((npair, nv, 3), np.nan)
    vol = np.zeros((npair, nv))
    nbk = np.zeros((npair, nv))
    out_mass = np.zeros((npair, nv))
    wbk = np.zeros((npair, nv))
    s_unif = np.zeros(npair)
    dE_tr = np.zeros((npair, nv))
    edge = np.zeros((npair, nv), dtype=bool)
    origin = lambda i: lo + HV * bmin[i]

    # per-LMO envelopes: bbox of {|φ_i| >= t} from three 1D max-profiles (exact for any t),
    # Becke points in {|φ_i| >= t} from the values sorted once
    prof, cnb = [], np.zeros((nocc, len(LOGBIN) + 1))
    for i in range(nocc):
        a = np.abs(crops[i])
        prof.append([a.max(axis=tuple(b for b in range(3) if b != k)) for k in range(3)])
        nbi = nbecke[tuple(slice(bmin[i, k], bmax[i, k] + 1) for k in range(3))]
        b = np.searchsorted(LOGBIN, a[nbi > 0].ravel(), side="right")   # bin q: LOGBIN[q-1] <= v
        h = np.bincount(b, weights=nbi[nbi > 0].ravel(), minlength=len(LOGBIN) + 1)
        cnb[i] = np.cumsum(h[::-1])[::-1]           # cnb[i, q] = Becke pts with v >= LOGBIN[q-1]

    def phi_thresh_box(i, thr):
        if prof[i][0].max() < thr:
            return None
        lo_, hi_ = [], []
        for k in range(3):
            x = np.nonzero(prof[i][k] >= thr)[0]
            lo_.append(x[0])
            hi_.append(x[-1])
        q = max(int(np.searchsorted(LOGBIN, thr, side="right")), 1)  # LOGBIN[q-1] <= thr
        return origin(i) + HV * np.array(lo_), origin(i) + HV * np.array(hi_), float(cnb[i, q])

    for p, (i, j) in enumerate(zip(iu, ju)):
        a0 = np.maximum(bmin[i], bmin[j])
        a1 = np.minimum(bmax[i], bmax[j])
        sij = s[i, j]
        if np.all(a1 >= a0):
            sl_i = tuple(slice(a0[a] - bmin[i, a], a1[a] - bmin[i, a] + 1) for a in range(3))
            sl_j = tuple(slice(a0[a] - bmin[j, a], a1[a] - bmin[j, a] + 1) for a in range(3))
            pr = crops[i][sl_i] * crops[j][sl_j]
            rho = np.abs(pr)
            X = [axes[a][a0[a]:a1[a] + 1] for a in range(3)]
            nb = nbecke[tuple(slice(a0[a], a1[a] + 1) for a in range(3))]
            tot = float(rho.sum(dtype=np.float64)) * HV**3
            s_unif[p] = tot
            for k, c in enumerate(VCUTS):
                m = rho >= c
                if m.any():
                    idx = [np.nonzero(m.any(axis=tuple(b for b in range(3) if b != a)))[0]
                           for a in range(3)]
                    sup_lo[p, k] = lo + HV * (a0 + [x[0] for x in idx])
                    sup_hi[p, k] = lo + HV * (a0 + [x[-1] for x in idx])
                    edge[p, k] = any(a0[a] + idx[a][0] == 0 or a0[a] + idx[a][-1] == n[a] - 1
                                     for a in range(3))
                    vol[p, k] = m.sum() * HV**3
                    nbk[p, k] = nb[m].sum()
                    out_mass[p, k] = tot - float(rho[m].sum(dtype=np.float64)) * HV**3
                    dE_tr[p, k] = trunc_first_order(pr, rho, m, X)
                else:
                    out_mass[p, k] = tot
        for k, c in enumerate(VCUTS):
            thr = c / max(sij, 1e-300)
            boxes = [b for b in (phi_thresh_box(i, thr), phi_thresh_box(j, thr)) if b]
            if boxes:
                wlo[p, k] = np.min([b[0] for b in boxes], axis=0)
                whi[p, k] = np.max([b[1] for b in boxes], axis=0)
                wbk[p, k] = sum(b[2] for b in boxes)
        if p % 2000 == 0:
            print(f"  pair {p}/{npair} ({time.perf_counter()-t0:.0f}s)", flush=True)
    np.savez(common.CACHE / f"boxes_{name}.npz", i=iu, j=ju, e_ij=es[iu, ju], w_unord=w_unord, w_ord=w_ord, cols=cols, s_ij=s[iu, ju],
             s_unif=s_unif, sup_lo=sup_lo, sup_hi=sup_hi, vol=vol, nbecke=nbk,
             out_mass=out_mass, dE_trunc=dE_tr, edge=edge, wlo=wlo, whi=whi, wbecke=wbk, s_full=s, e_full=es,
             vcuts=np.array(VCUTS), hv=HV, lattice_origin=np.zeros(3))
    print(f"{name}: {npair} pairs, {time.perf_counter()-t0:.0f}s, rss={common.rss():.2f}GB",
          flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
