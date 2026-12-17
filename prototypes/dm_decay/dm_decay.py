"""How far does the one-particle density matrix reach, in different orbital representations?

  dm_decay.py NAME XYZ [--basis def2-svp] [--errors] [--reps ...]

Representations of the same converged density D (total, AO basis, tr(DS) = N):

  ao        D                                 (raw AOs)
  lowdin    P = S^1/2 D S^1/2                 (orthonormal basis phi S^-1/2)
  chol      P = L^T D L, S = L L^T            (basis phi L^-T, AOs in a locality-preserving
                                               atom order: `axis` = along the principal axis,
                                               `morton` = space-filling curve)
  lmo       C, the Boys-localized occupied coefficients (AO basis; D = 2 C C^T)
  lmo_orth  S^1/2 C, the same orbitals in the Lowdin basis

Outputs (results/NAME_BASIS.json): binned max |element| per 1-bohr atom-atom distance,
per-row counts above 1e-4/1e-6/1e-8, the reach (largest distance with an element above t),
the error of dropping elements below t in the exact erf (omega = 0.3) exchange energy, and
the spatial extent of each transformed function at 1e-6 with the work estimate built from it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import ferric
import numpy as np
import scipy.linalg as sl

OMEGA = 0.3
THRS = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7, 1e-8)  # sweep
HEAD = (1e-4, 1e-6, 1e-8)  # headline thresholds
HERE = Path(__file__).parent
BIN = 1.0  # bohr


# ---------------------------------------------------------------- setup
def load(xyz: str, basis: str, dfile: str):
    mol = ferric.Molecule.from_xyz(xyz)
    bs = ferric.BasisSet.bundled(basis)
    ints = ferric.AoIntegrals(mol, bs)
    S = np.asarray(ints.overlap())
    D = np.load(dfile)
    ne = float(np.trace(D @ S))
    assert abs(ne - round(ne)) < 1e-4, ne
    return mol, bs, ints, S, D


def atom_order(xyz: np.ndarray, kind: str) -> np.ndarray:
    """Atom permutation that keeps neighbours close in the list."""
    n = len(xyz)
    if kind == "input":
        return np.arange(n)
    c = xyz - xyz.mean(0)
    if kind == "axis":
        w, v = np.linalg.eigh(c.T @ c)
        return np.argsort(c @ v[:, -1], kind="stable")
    if kind == "morton":  # space-filling curve over a 2.5-bohr grid, major axis first
        w, v = np.linalg.eigh(c.T @ c)
        q = c @ v[:, ::-1]
        g = np.floor((q - q.min(0)) / 2.5).astype(np.int64)
        key = np.zeros(n, dtype=object)
        for i in range(n):
            k = 0
            for b in range(12):
                for ax in range(3):
                    k |= ((int(g[i, ax]) >> b) & 1) << (3 * b + (2 - ax))
            key[i] = k
        return np.array(sorted(range(n), key=lambda i: (key[i], i)))
    raise ValueError(kind)


def lmos(mol, bs, S, D):
    w, U = sl.eigh(S @ D @ S, S)
    occ = w > 1.0
    C = U[:, occ] * np.sqrt(w[occ] / 2)
    bo = ferric.boys_localize(mol, bs, C)
    return np.asarray(bo.c_loc()), bo.converged


# ---------------------------------------------------------------- representations
class Rep:
    """name, matrix P, the AO->rep transform T (phi' = phi T), distance bookkeeping."""

    def __init__(self, name, P, back, T, row_atom, col_atom=None, dist=None, kind="dm"):
        self.name, self.P, self.back, self.T = name, P, back, T
        self.row_atom, self.col_atom = row_atom, col_atom if col_atom is not None else row_atom
        self.dist, self.kind = dist, kind


def sym_inv_sqrt(S):
    w, v = np.linalg.eigh(S)
    return (v * np.sqrt(w)) @ v.T, (v / np.sqrt(w)) @ v.T, w


def build_reps(names, mol, bs, ints, S, D, ao_atom, xyz, ordering):
    reps = {}
    dmat = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    nao = S.shape[0]
    Sh = Smh = None
    need_low = any(n in names for n in ("lowdin", "lmo_orth"))
    if need_low:
        Sh, Smh, w = sym_inv_sqrt(S)
        print(f"  S eig range {w[0]:.2e} .. {w[-1]:.2e}", flush=True)
    if "ao" in names:
        reps["ao"] = Rep("ao", D, lambda P: P, np.eye(nao), ao_atom)
    if "lowdin" in names:
        reps["lowdin"] = Rep("lowdin", Sh @ D @ Sh, lambda P: Smh @ P @ Smh, Smh, ao_atom)
    for name in names:
        if name.startswith("chol"):
            kind = name.split("-")[1] if "-" in name else ordering
            ao_perm = np.concatenate([np.where(ao_atom == a)[0] for a in atom_order(xyz, kind)])
            Sp = S[np.ix_(ao_perm, ao_perm)]
            L = np.linalg.cholesky(Sp)
            Li = sl.solve_triangular(L, np.eye(nao), lower=True)  # L^-1
            Dp = D[np.ix_(ao_perm, ao_perm)]
            inv = np.argsort(ao_perm)

            def back(P, Li=Li, inv=inv):
                Dq = Li.T @ P @ Li
                return Dq[np.ix_(inv, inv)]

            # phi' = phi_p L^-T  ->  T (in the original AO order) = P_perm^T L^-T
            T = np.zeros((nao, nao))
            T[ao_perm, :] = Li.T
            reps[name] = Rep(name, L.T @ Dp @ L, back, T, ao_atom[ao_perm])
            reps[name].perm = ao_perm
    if "lmo" in names or "lmo_orth" in names:
        t = time.perf_counter()
        C, conv = lmos(mol, bs, S, D)
        dip = np.asarray(ints.dipole())
        cen = np.einsum("xmn,mi,ni->ix", dip, C, C)
        print(f"  Boys: {C.shape[1]} LMOs, converged={conv}, {time.perf_counter() - t:.0f}s,"
              f" |D-2CC^T|={np.abs(D - 2 * C @ C.T).max():.1e}", flush=True)
        dist = np.linalg.norm(xyz[ao_atom][:, None] - cen[None], axis=-1)  # (nao, nocc)
        near = np.argmin(np.linalg.norm(xyz[:, None] - cen[None], axis=-1), axis=0)
        if "lmo" in names:
            reps["lmo"] = Rep("lmo", C, lambda P: 2 * P @ P.T, None, ao_atom, near, dist, "lmo")
            reps["lmo"].cen = cen
        if "lmo_orth" in names:
            reps["lmo_orth"] = Rep("lmo_orth", Sh @ C, lambda P: 2 * (Smh @ P) @ (Smh @ P).T, None,
                                   ao_atom, near, dist, "lmo")
            reps["lmo_orth"].cen = cen
    return reps, dmat


# ---------------------------------------------------------------- decay statistics
def binned_max(P, dist, nbin):
    """max |P| per 1-bohr distance bin (index floor(d))."""
    idx = np.minimum((dist / BIN).astype(np.int64), nbin - 1).ravel()
    out = np.zeros(nbin)
    np.maximum.at(out, idx, np.abs(P).ravel())
    return out


def stats(rep, dmat, nbin):
    P = rep.P
    if rep.kind == "dm":
        dist = dmat[np.ix_(rep.row_atom, rep.row_atom)]
    else:
        dist = rep.dist
    bm = binned_max(P, dist, nbin)
    A = np.abs(P)
    out = {"binned_max": bm.tolist(), "rows": {}, "reach": {}}
    for t in THRS:
        m = A > t
        per = m.sum(1) if rep.kind == "dm" else m.sum(0)  # per AO row, or per LMO
        out["rows"][str(t)] = {"mean": float(per.mean()), "max": int(per.max()),
                               "total": int(m.sum())}
        out["reach"][str(t)] = float(dist[m].max()) if m.any() else 0.0
    return out


# ---------------------------------------------------------------- truncation error
def truncated_ao_density(rep, t):
    Q = np.where(np.abs(rep.P) >= t, rep.P, 0.0)
    Dp = rep.back(Q)
    return 0.5 * (Dp + Dp.T)


def link(ints, X, thresh=1e-12):
    K, st = ints.link_k(np.ascontiguousarray(X), operator="erf", omega=OMEGA, thresh=thresh,
                        screening="csb")
    return np.asarray(K), st


ERR_BUILD = (3e-4, 1e-4, 3e-5, 1e-5, 1e-6)  # thresholds that also get a K[dD] build


def errors(rep, ints, D, K, heavy, check=False, build=ERR_BUILD):
    """Exact change of E_LR = -1/4 tr(D K[D]) when elements below t are dropped.
    With dD = D' - D:  dE = -1/4 (2 tr(dD K[D]) + tr(dD K[dD])).  The first term needs only the
    reference K; the second is one LinK build of the small matrix dD (thresh 1e-10, absolute),
    done for the thresholds in `build` and taken as zero below them (it is O(dD^2))."""
    res = {}
    for t in THRS:
        Dt = truncated_ao_density(rep, t)
        dD = Dt - D
        t0 = time.perf_counter()
        e1 = -0.5 * float(np.sum(dD * K))
        r = {"first_order_uEh": e1 * 1e6, "dD_max": float(np.abs(dD).max()),
             "kept_frac": float((np.abs(rep.P) >= t).mean())}
        if t in build or check:
            Kd, st = link(ints, dD, thresh=1e-10)
            e2 = -0.25 * float(np.sum(dD * Kd))
            r["second_order_uEh"] = e2 * 1e6
            r["dK_max_uEh"] = float(np.abs(Kd).max()) * 1e6
            r["quartets_dD"] = st["quartets"]
        else:
            e2 = 0.0
            r["second_order_uEh"] = None
        r["dE_uEh"] = (e1 + e2) * 1e6
        r["per_heavy_uEh"] = r["dE_uEh"] / heavy
        if check and t in build:  # full rebuild, no linearity
            Kf, _ = link(ints, Dt)
            r["dE_full_uEh"] = (-0.25 * float(np.sum(Dt * Kf)) + 0.25 * float(np.sum(D * K))) * 1e6
        r["t"] = time.perf_counter() - t0
        res[str(t)] = r
        print(f"    {rep.name:9s} t={t:.0e} dE={r['dE_uEh']:+10.3f} uEh (1st {e1 * 1e6:+10.3f})"
              f" kept={r['kept_frac']:.3f} {r['t']:.0f}s", flush=True)
    return res


# ---------------------------------------------------------------- function extents
def atom_envelopes(bs, zs, rmax=45.0, dr=0.05):
    """Per element: the radial envelope max_dir |phi_mu(r)| of each AO of an isolated atom,
    made non-increasing (running max from the outside)."""
    r = np.arange(0.0, rmax, dr)
    rng = np.random.default_rng(0)
    dirs = rng.standard_normal((40, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    tabs = {}
    for z in sorted(set(zs)):
        m = ferric.Molecule.from_arrays([int(z)], np.zeros((1, 3)), units="bohr",
                                        multiplicity=1 if z % 2 == 0 else 2)
        pts = (r[:, None, None] * dirs[None]).reshape(-1, 3)
        v = np.abs(np.asarray(ferric.eval_ao_on_points(m, bs, pts)))  # (nr*ndir, nao)
        env = v.reshape(len(r), len(dirs), -1).max(1).T  # (nao_atom, nr)
        env = np.maximum.accumulate(env[:, ::-1], axis=1)[:, ::-1]
        tabs[z] = env
    return r, tabs


def ao_tables(zs, ao_atom, tabs):
    """(nao, nr) envelope per AO of the molecule, rows ordered like the basis."""
    rows = []
    for a in range(len(zs)):
        rows.append(tabs[zs[a]])
    # AO order within each atom matches the isolated atom's
    tab = np.concatenate([rows[a] for a in range(len(zs))], axis=0)
    assert tab.shape[0] == len(ao_atom)
    return tab


def radius_at(tab, r, x):
    """Largest r with env >= x for each AO row (tab (n, nr)) and threshold x (n, m); 0 if none."""
    n, m = x.shape
    out = np.zeros((n, m))
    neg = -tab
    for i in range(n):
        cnt = np.searchsorted(neg[i], -x[i], side="right")  # neg ascending (env non-increasing)
        out[i] = np.where(cnt > 0, r[np.maximum(cnt - 1, 0)], -1e9)
    return out


def extents(T, ao_atom_of_rows, centre_xyz, xyz, r, tab, eps, rows_ao_atom=None):
    """extent_k = max_mu [ |x_mu - c_k| + R_mu(eps/|T_mu,k|) ] over terms with |T| > 0."""
    nao, nf = T.shape
    absT = np.abs(T)
    x = eps / np.maximum(absT, 1e-300)
    R = radius_at(tab, r, x)
    R = np.where(absT > 1e-14, R, -1e9)
    d = np.linalg.norm(xyz[ao_atom_of_rows][:, None, :] - centre_xyz[None, :, :], axis=-1)
    return np.max(R + d, axis=0)


# ---------------------------------------------------------------- sampled extents
def grid_points(xyz, spacing, margin):
    lo, hi = xyz.min(0) - margin, xyz.max(0) + margin
    ax = [np.arange(lo[i], hi[i] + spacing, spacing) for i in range(3)]
    return ax


def sampled_extents(mol, bs, transforms, xyz, eps_list=(1e-4, 1e-6, 1e-8), spacing=0.7,
                    margin=12.0, chunk=6000):
    """True amplitude extent: for each transformed function f_k = sum_mu phi_mu T_mu,k, the
    largest distance from its centre of any grid point with |f_k| > eps. `transforms` maps
    name -> (T or None for identity, centres (nf, 3)). A grid LOWER bound on the extent."""
    ax = grid_points(xyz, spacing, margin)
    nx, ny, nz = (len(a) for a in ax)
    print(f"    extent grid {nx}x{ny}x{nz} = {nx * ny * nz / 1e6:.2f}M points", flush=True)
    ext = {n: {e: np.zeros(c.shape[0]) for e in eps_list} for n, (_, c) in transforms.items()}
    X, Y = np.meshgrid(ax[0], ax[1], indexing="ij")
    for ix0 in range(0, nx, max(1, chunk // (ny * nz))):
        xs = ax[0][ix0:ix0 + max(1, chunk // (ny * nz))]
        gx, gy, gz = np.meshgrid(xs, ax[1], ax[2], indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
        phi = np.asarray(ferric.eval_ao_on_points(mol, bs, pts))
        p2 = (pts**2).sum(1)[:, None]
        for n, (T, cen) in transforms.items():
            f = np.abs(phi if T is None else phi @ T)
            d = np.sqrt(np.maximum(p2 + (cen**2).sum(1)[None] - 2 * pts @ cen.T, 0.0))
            for e in eps_list:
                ext[n][e] = np.maximum(ext[n][e], np.where(f > e, d, 0.0).max(0))
    return ext


def pair_counts(ext, cen_xyz):
    d = np.linalg.norm(cen_xyz[:, None] - cen_xyz[None], axis=-1)
    sig = d <= ext[:, None] + ext[None, :]
    return sig.sum(1), sig


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("xyz")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--dens", default=None)
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--check", action="store_true", help="also rebuild K[D'] in full once")
    ap.add_argument("--order", default="axis")
    ap.add_argument("--reps", nargs="*", default=["ao", "lowdin", "chol", "lmo", "lmo_orth"])
    ap.add_argument("--skip-extent", action="store_true")
    ap.add_argument("--spacing", type=float, default=0.7)
    ap.add_argument("--tag", default="")
    ap.add_argument("--build", type=float, nargs="*", default=list(ERR_BUILD),
                    help="thresholds that also get a K[dD] build (others: first order only)")
    a = ap.parse_args()
    t0 = time.perf_counter()
    dfile = a.dens or str(HERE / ".cache" / f"D_{a.name}_{a.basis}.npy")
    mol, bs, ints, S, D = load(a.xyz, a.basis, dfile)
    xyz = np.array(mol.coords_bohr())
    zs = list(mol.atomic_numbers())
    heavy = sum(z > 1 for z in zs)
    ao_atom = np.array(ints.ao_atoms())
    nao = len(ao_atom)
    names = ["chol-" + a.order if n == "chol" else n for n in a.reps]
    print(f"{a.name} {a.basis}: nat={len(zs)} heavy={heavy} nao={nao}", flush=True)
    reps, dmat = build_reps(names, mol, bs, ints, S, D, ao_atom, xyz, a.order)
    nbin = int(np.ceil(dmat.max() / BIN)) + 2
    out = {"name": a.name, "basis": a.basis, "nat": len(zs), "heavy": heavy, "nao": nao,
           "nbin": nbin, "thresholds": list(THRS), "size_bohr": float(dmat.max()), "reps": {}}
    for nm, rep in reps.items():
        out["reps"][nm] = stats(rep, dmat, nbin)
        rc = out["reps"][nm]["reach"]
        print(f"  {nm:10s} reach@1e-4/6/8 = {rc['0.0001']:.1f} {rc['1e-06']:.1f} {rc['1e-08']:.1f}"
              f"  rows@1e-6 mean={out['reps'][nm]['rows']['1e-06']['mean']:.1f}", flush=True)

    if a.errors:
        t = time.perf_counter()
        K, st = link(ints, D)
        Eref = -0.25 * float(np.sum(D * K))
        out["E_LR_ref"] = Eref
        out["link_quartets"] = st["quartets"]
        out["t_link_ref"] = time.perf_counter() - t
        print(f"  exact erf LinK K[D]: {out['t_link_ref']:.0f}s quartets={st['quartets']:.3e}"
              f" E_LR={Eref:.9f}", flush=True)
        for nm, rep in reps.items():
            out["reps"][nm]["err"] = errors(rep, ints, D, K, heavy, check=a.check, build=tuple(a.build))

    if not a.skip_extent:
        t = time.perf_counter()
        tr = {}
        for nm, rep in reps.items():
            if nm == "lmo_orth":
                continue
            if nm == "ao":
                tr[nm] = (None, xyz[ao_atom])
            elif rep.kind == "dm":
                tr[nm] = (rep.T, xyz[rep.row_atom])
            else:
                tr[nm] = (rep.P, rep.cen)
        ext = sampled_extents(mol, bs, tr, xyz, spacing=a.spacing)
        print(f"  sampled extents {time.perf_counter() - t:.0f}s", flush=True)
        # union-of-terms bound (upper-bound-like, cancellation ignored)
        r, tabs = atom_envelopes(bs, zs)
        tab = ao_tables(zs, ao_atom, tabs)
        n_ao = None
        for nm, rep in reps.items():
            if nm == "lmo_orth":
                continue
            o = out["reps"][nm]
            e6 = ext[nm][1e-6]
            o["extent"] = {str(e): {"mean": float(v.mean()), "max": float(v.max())}
                           for e, v in ext[nm].items()}
            if nm != "ao":
                T, cen = tr[nm]
                tt = rep.T if rep.kind == "dm" else rep.P
                cx = cen
                bound = extents(tt, ao_atom, cx, xyz, r, tab, 1e-6)
                o["extent_bound_1e-6"] = {"mean": float(bound.mean()), "max": float(bound.max())}
            if rep.kind == "dm":
                n_pair, _ = pair_counts(e6, tr[nm][1])
                o["pairs_per_function"] = float(n_pair.mean())
                if nm == "ao":
                    n_ao = n_pair
                o["work"] = {str(tt): float(np.einsum("ij,i,j->", (np.abs(rep.P) >= tt).astype(float),
                                                      n_pair, n_pair)) for tt in THRS}
        # LMO route: sum_i (sum_{l in dom_i} n_ao(l))^2 over the AO coefficients kept
        for nm in ("lmo", "lmo_orth"):
            if nm in reps and n_ao is not None:
                o = out["reps"][nm]
                if nm == "lmo":
                    C = reps[nm].P
                    o["work"] = {str(tt): float(((np.abs(C) >= tt) * n_ao[:, None]).sum(0).__pow__(2).sum())
                                 for tt in THRS}
                else:
                    o["work"] = {str(tt): float(((np.abs(reps[nm].P) >= tt) * n_ao[:, None])
                                                .sum(0).__pow__(2).sum()) for tt in THRS}
                    # (lmo_orth coefficients live in the Lowdin basis: use that basis' counts)
                    o["work_note"] = "uses AO pair counts (lower estimate)"
        if "lowdin" in reps:  # the orthogonal-basis LMO route should use Lowdin pair counts
            n_low, _ = pair_counts(ext["lowdin"][1e-6], xyz[ao_atom])
            if "lmo_orth" in reps:
                o = out["reps"]["lmo_orth"]
                o["work"] = {str(tt): float(((np.abs(reps["lmo_orth"].P) >= tt) * n_low[:, None])
                                            .sum(0).__pow__(2).sum()) for tt in THRS}
                o["work_note"] = "Lowdin pair counts"
        for nm, rep in reps.items():
            if nm in out["reps"] and "extent" in out["reps"][nm]:
                o = out["reps"][nm]
                print(f"  {nm:10s} extent@1e-6 mean/max = {o['extent']['1e-06']['mean']:.1f}/"
                      f"{o['extent']['1e-06']['max']:.1f} bohr bound mean "
                      f"{o.get('extent_bound_1e-6', {}).get('mean', float('nan')):.1f}"
                      f" pairs/function={o.get('pairs_per_function', float('nan')):.0f}", flush=True)

    (HERE / "results").mkdir(exist_ok=True)
    path = HERE / "results" / f"{a.name}_{a.basis}{a.tag}.json"
    path.write_text(json.dumps(out))
    print(f"  wrote {path.name}  total {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
