"""Localized MP2 pair energies, grid on-top features and Procrustes pair matching.

All-electron canonical (DF) MP2, occupied index rotated to Boys-localized
orbitals (core block and valence block localized SEPARATELY, so the frozen-core
energy is exactly the valence-valence sum of the same calculation).
"""

import time
import numpy as np
import ferric
from ferric.mo import Reference, ThreeIndex
from scipy.integrate import lebedev_rule

BOHR = 0.52917721092
BRAGG = {1: 0.35, 3: 1.45, 5: 0.85, 6: 0.70, 7: 0.65, 8: 0.60, 9: 0.50}


def ncore_of(zs):
    return sum(1 for z in zs if z > 2)


# ------------------------------------------------------------------ grid
def becke_grid(zs, coords_bohr, nrad=75, nleb=29):
    ang_x, ang_w = lebedev_rule(nleb)
    ang_x, ang_w = ang_x.T, ang_w / ang_w.sum()
    n = np.arange(1, nrad + 1)
    xc = np.cos(n * np.pi / (nrad + 1))
    wc = np.pi / (nrad + 1) * np.sin(n * np.pi / (nrad + 1)) ** 2 / np.sqrt(1 - xc**2)
    pts, wts, owner = [], [], []
    R = np.asarray(coords_bohr)
    for a, (z, c) in enumerate(zip(zs, R)):
        xi = max(0.5 * BRAGG[z] / BOHR, 0.5)
        r = xi * (1 + xc) / (1 - xc)
        dr = 2 * xi / (1 - xc) ** 2
        wr = wc * dr * r**2 * 4 * np.pi
        p = c + r[:, None, None] * ang_x[None]
        w = wr[:, None] * ang_w[None]
        pts.append(p.reshape(-1, 3))
        wts.append(w.reshape(-1))
        owner.append(np.full(p.shape[0] * p.shape[1], a))
    P, W, O = np.concatenate(pts), np.concatenate(wts), np.concatenate(owner)
    if len(zs) > 1:
        W = W * becke_weights(P, O, R)
    return P, W


def becke_weights(P, owner, R, k=3):
    na = len(R)
    out = np.empty(len(P))
    dRab = np.linalg.norm(R[:, None] - R[None], axis=-1) + np.eye(na)
    for s in range(0, len(P), 40000):
        p = P[s : s + 40000]
        d = np.linalg.norm(p[:, None] - R[None], axis=-1)  # (n, na)
        cell = np.ones((len(p), na))
        for a in range(na):
            for b in range(na):
                if a == b:
                    continue
                mu = (d[:, a] - d[:, b]) / dRab[a, b]
                for _ in range(k):
                    mu = 1.5 * mu - 0.5 * mu**3
                cell[:, a] *= 0.5 * (1 - mu)
        out[s : s + 40000] = cell[np.arange(len(p)), owner[s : s + 40000]] / cell.sum(1)
    return out


def eval_occ(mol, bs, res, nocc, pts, chunk=40000):
    out = []
    idx = list(range(nocc))
    for s in range(0, len(pts), chunk):
        out.append(
            np.asarray(ferric.eval_mo_on_points(mol, bs, res, idx, pts[s : s + chunk]))
        )
    return np.concatenate(out)


# ------------------------------------------------------------------ MP2
def scf_mp2(mol, basis):
    """canonical SCF + DF-MP2 amplitudes in the canonical occupied basis."""
    bs = ferric.BasisSet.bundled(basis)
    res = ferric.run_rhf(mol, bs, energy_conv=1e-10, density_conv=1e-8)
    ints = ferric.AoIntegrals(mol, bs)
    ref = Reference.from_result(res, ints)
    aux = ferric.BasisSet.bundled(basis + "-ri")
    g = ThreeIndex.density_fitted(ints, aux, ref).ovov()  # g[i,a,j,b]
    o = ref.nocc
    e = ref.mo_energy
    D = (
        e[:o, None, None, None]
        - e[None, o:, None, None]
        + e[None, None, :o, None]
        - e[None, None, None, o:]
    )
    t = g / D
    return dict(
        bs=bs,
        res=res,
        ints=ints,
        ref=ref,
        g=g,
        t=t,
        e_scf=res.energy,
        S=ints.overlap(),
        nocc=o,
    )


def pair_energies(t, g, U):
    """Unordered pair energies (nocc,nocc symmetric, diag = e_ii; off-diag e_ij+e_ji
    stored in [i,j] with i<j, zero below) split into OS and SS parts. U: C_can^T S C_loc."""
    tl = np.einsum("iajb,ik,jl->kalb", t, U, U, optimize=True)
    gl = np.einsum("iajb,ik,jl->kalb", g, U, U, optimize=True)
    os_ = np.einsum("iajb,iajb->ij", tl, gl, optimize=True)
    ex = np.einsum("iajb,ibja->ij", tl, gl, optimize=True)
    tot = 2 * os_ - ex
    ss = os_ - ex
    n = tot.shape[0]
    iu = np.triu_indices(n)
    sym = lambda m: np.where(np.eye(n, dtype=bool), m, m + m.T)[iu]
    return iu, sym(tot), sym(os_), sym(ss)


def procrustes(phi, w, loc_ref, blocks):
    """Rotate canonical occupied orbitals `phi` (grid values) to best match `loc_ref`
    (grid values of the reference-basis localized orbitals), block by block.
    Returns V (nocc,nocc) with loc = canonical @ V and per-orbital overlaps."""
    n = phi.shape[1]
    V = np.zeros((n, n))
    for sl in blocks:
        Y = phi[:, sl].T @ (w[:, None] * loc_ref[:, sl])
        P, _, Qt = np.linalg.svd(Y)
        V[sl, sl] = P @ Qt
    ov = np.einsum("pi,p,pi->i", phi @ V, w, loc_ref)
    return V, ov


def occ_blocks(nocc, ncore):
    bl = []
    if ncore:
        bl.append(slice(0, ncore))
    if nocc > ncore:
        bl.append(slice(ncore, nocc))
    return bl


def localize(mol, bs, S, C, nocc, ncore):
    """Boys localize core and valence blocks separately; returns C_loc (nao,nocc), U."""
    Cl = C[:, :nocc].copy()
    for sl in occ_blocks(nocc, ncore):
        if sl.stop - sl.start > 1:
            r = ferric.boys_localize(
                mol, bs, np.ascontiguousarray(C[:, sl]), max_iter=3000
            )
            if (
                not r.converged
            ):  # flat (cylindrical lone-pair) directions: any rotation is as good
                print(
                    f"  WARNING boys_localize not converged in {r.iterations} its (block {sl})"
                )
            Cl[:, sl] = r.c_loc()
    U = C[:, :nocc].T @ S @ Cl
    return Cl, U


def orbital_props(F, w, pts):
    """F: (N,nocc) values; returns P (nocc,nocc)=int phi_i^2 phi_j^2, centers, spreads."""
    rho = F**2
    P = rho.T @ (w[:, None] * rho)
    cen = (rho * w[:, None]).T @ pts
    sig2 = np.array(
        [
            np.sum(w * rho[:, i] * np.sum((pts - cen[i]) ** 2, 1))
            for i in range(F.shape[1])
        ]
    )
    return P, cen, sig2


def analyze(
    mol,
    zs,
    coords_bohr,
    bases=("cc-pvdz", "cc-pvtz", "cc-pvqz"),
    nrad=75,
    nleb=29,
    log=print,
):
    """Full pipeline for one molecule. Returns dict of per-pair arrays and totals."""
    t0 = time.time()
    ncore = ncore_of(zs)
    pts, w = becke_grid(zs, coords_bohr, nrad, nleb)
    out = {}
    loc_ref = None
    for bi, basis in enumerate(bases):
        d = scf_mp2(mol, basis)
        o = d["nocc"]
        C = d["ref"].mo_coeff
        phi = eval_occ(mol, d["bs"], d["res"], o, pts)
        blocks = occ_blocks(o, ncore)
        if bi == 0:
            Cl, U = localize(mol, d["bs"], d["S"], C, o, ncore)
            Floc = phi @ U
            ref_floc = Floc
            ov = np.ones(o)
            out["cen"], out["sig2"] = None, None
        else:
            U, ov = procrustes(phi, w, ref_floc, blocks)
            Floc = phi @ U
        iu, tot, os_, ss = pair_energies(d["t"], d["g"], U)
        # canonical check
        eo = d["ref"].mo_energy
        Ecan = float(np.sum(d["t"] * (2 * d["g"] - d["g"].transpose(0, 3, 2, 1))))
        P, cen, sig2 = orbital_props(Floc, w, pts)
        norm_err = float(np.abs(np.einsum("pi,p,pi->i", Floc, w, Floc) - 1).max())
        key = ["dz", "tz", "qz"][bi]
        out.update(
            {
                f"e_{key}": tot,
                f"eos_{key}": os_,
                f"ess_{key}": ss,
                f"P_{key}": P[iu],
                f"Ecan_{key}": Ecan,
                f"Escf_{key}": float(d["e_scf"]),
                f"match_{key}": ov,
                f"normerr_{key}": norm_err,
                f"sum_err_{key}": float(tot.sum() - Ecan),
                f"nbf_{key}": d["ref"].nao,
            }
        )
        if bi == 0:
            out.update(
                iu_i=iu[0],
                iu_j=iu[1],
                cen=cen,
                sig2=sig2,
                nocc=o,
                ncore=ncore,
                dist=np.linalg.norm(cen[iu[0]] - cen[iu[1]], axis=1),
                sig2_i=sig2[iu[0]],
                sig2_j=sig2[iu[1]],
            )
        log(
            f"  {basis}: nbf={d['ref'].nao} Ecorr(AE)={Ecan:.8f} sumerr={tot.sum() - Ecan:.1e} "
            f"minmatch={ov.min():.4f} normerr={norm_err:.1e} t={time.time() - t0:.0f}s"
        )
        del d
    ic, jc = out["iu_i"], out["iu_j"]
    typ = np.where(
        (ic < ncore) & (jc < ncore), 0, np.where((ic < ncore) | (jc < ncore), 1, 2)
    )
    out["ptype"] = typ  # 0 core-core, 1 core-valence, 2 valence-valence
    return out


def cbs(eX, eY, X=4, Y=3):
    return (X**3 * eX - Y**3 * eY) / (X**3 - Y**3)
