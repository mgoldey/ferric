"""Accuracy of pair-atomic RI (PARI) for long-range (erf) exchange, in the erf metric, omega basis.

Closed shell, fixed density D = 2 L L^T (L = Boys LMOs), K_mn = sum_ls D_ls (ml|erf|ns),
E_LR = -1/4 tr(D K). Reference: ferric's exact erf jk (NOT a global fit).

Every scheme is a set of fit coefficients for the AO products (m on A, l on B):
  c^{ml} = V_dd^-1 (d|ml), d = the fit domain of the atom pair (A, B):
    pari      d = aux on {A, B}
    pari_rc   d = aux on atoms within rc bohr of A or of B
    global    d = every aux function (= ferric df_jk(aux, erf))
then l -> i (LMO), Cf[P, m, i] = sum_l c^{ml}_P L_li.

  plain  K = 2 sum_i Cf_i^T V Cf_i                                  (Gram, first-order error)
  robust K = 2 sum_i (X_i^T Cf_i + Cf_i^T X_i - Cf_i^T V Cf_i)       (Dunlap, X = exact (P|m i))
         = K_exact - Delta, Delta_mn = sum_ls D_ls (r_ml|r_ns), r = erf-metric fit residual
         -> dE_robust = sum_ij ||r_ij||^2 >= 0 exactly (second order).

Per-pair error estimate: ||r_ml||^2 = (ml|ml) - (d|ml)^T V_dd^-1 (d|ml) in the erf metric
((ml|ml) from a two-atom sub-molecule), and the rigorous bound
dE_robust <= sum_ij (|L_i|^T R |L_j|)^2, R_ml = ||r_ml||.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sl

import ferric

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "prototypes/lr_grid"))
from lr_basis import K_ROW, raw_exponents, row  # noqa: E402

CACHE = HERE / ".cache"
XC = "HYB_GGA_XC_WB97X"
OMEGA = 0.3


def rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def omega_basis(zs, omega=OMEGA, extra=0, x0=0.9, r=1.2, extra_h=None) -> ferric.BasisSet:
    """lr_basis.omega_basis with `extra` more shells per l (k -> k + extra) on every element
    (`extra_h` on hydrogen, default `extra`)."""
    import tempfile
    elements = {}
    for z in sorted(set(zs)):
        k = K_ROW.get(row(z), 5) + (extra if (z > 2 or extra_h is None) else extra_h)
        shells = []
        for l in range(min(k, 4)):
            for a in raw_exponents(x0, r, k - l, omega):
                shells.append({"function_type": "gto_spherical", "angular_momentum": [l],
                               "exponents": [repr(a)], "coefficients": [["1.0"]]})
        elements[str(z)] = {"electron_shells": shells}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"name": f"lr-omega-{omega:g}-{extra}-{extra_h}", "elements": elements}, fh)
    return ferric.BasisSet.from_bse_json(fh.name)


def molecule(name: str) -> ferric.Molecule:
    p = Path(name)
    if not p.exists():
        p = ROOT / f"testdata/molecules/{name}.xyz"
    return ferric.Molecule.from_xyz(str(p))


def density(name: str, mol, bs) -> np.ndarray:
    """Converged wB97X/def2-SVP density (exact SR, jkfit LR), cached; reuses lr_local_fit's."""
    stem = Path(name).stem
    for f in (CACHE / f"D_{stem}.npy", ROOT / f"prototypes/lr_local_fit/.cache/D_{stem}.npy"):
        if f.exists():
            return np.load(f)
    CACHE.mkdir(exist_ok=True)
    t = time.perf_counter()
    r = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb",
                       df_k_aux="def2-universal-jkfit")
    d = np.asarray(r.density())
    np.save(CACHE / f"D_{stem}.npy", d)
    print(f"  [wB97X SCF {stem}: {time.perf_counter() - t:.0f}s, E={r.energy:.8f}]", flush=True)
    return d


def lmos(mol, bs, S, D):
    w, U = sl.eigh(S @ D @ S, S)
    occ = w > 1.0
    C = U[:, occ] * np.sqrt(w[occ] / 2)
    bo = ferric.boys_localize(mol, bs, C)
    return np.asarray(bo.c_loc())


def pair_diag(mol, bs, ao_of, pairs, omega) -> dict:
    """(ml|erf|ml) for m on A, l on B, from the two-atom sub-molecule (A, B)."""
    xyz = np.array(mol.coords_bohr())
    zs = mol.atomic_numbers()
    out = {}
    for A, B in pairs:
        at = [A] if A == B else [A, B]
        sub = ferric.Molecule.from_arrays([zs[k] for k in at], xyz[at], units="bohr",
                                          multiplicity=2 if sum(zs[k] for k in at) % 2 else 1)
        si = ferric.AoIntegrals(sub, bs)
        g = np.asarray(si.eri(operator="erf", omega=omega))
        n = g.shape[0]
        dg = np.einsum("ijij->ij", g.reshape(n, n, n, n))
        na = ao_of[A].size
        out[(A, B)] = dg[:na, :na] if A == B else dg[:na, na:]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--rc", type=float, nargs="*", default=[3.0, 4.0, 5.0])
    ap.add_argument("--omega", type=float, default=OMEGA)
    ap.add_argument("--extra", type=int, default=0, help="extra shells per l in the omega basis")
    ap.add_argument("--extra-h", type=int, default=None, help="extra shells on H (default --extra)")
    ap.add_argument("--no-diag", action="store_true", help="skip the per-pair residual estimate")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    om = a.omega
    mol = molecule(a.name)
    bs = ferric.BasisSet.bundled("def2-svp")
    ints = ferric.AoIntegrals(mol, bs)
    aux = omega_basis(mol.atomic_numbers(), omega=om, extra=a.extra, extra_h=a.extra_h)
    D = density(a.name, mol, bs)
    S = np.asarray(ints.overlap())
    xyz = np.array(mol.coords_bohr())
    zs = mol.atomic_numbers()
    nat = len(xyz)
    nheavy = sum(z > 1 for z in zs)
    ao_at = np.array(ints.ao_atoms())
    aux_at = np.array(ferric.AoIntegrals(mol, aux).ao_atoms())
    nao, naux = len(ao_at), len(aux_at)
    ao_of = [np.where(ao_at == A)[0] for A in range(nat)]
    aux_of = [np.where(aux_at == A)[0] for A in range(nat)]
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    L = lmos(mol, bs, S, D)
    nocc = L.shape[1]
    print(f"{Path(a.name).stem}: nat={nat} heavy={nheavy} nao={nao} naux={naux} nocc={nocc} "
          f"omega={om} extra={a.extra}/H{a.extra_h} |D-2LL^T|={np.abs(D - 2 * L @ L.T).max():.1e}", flush=True)

    e = lambda K: -0.25 * float(np.sum(D * K))  # noqa: E731
    _, Kx = ints.jk(D, operator="erf", omega=om)
    Kx = np.asarray(Kx)
    ex = e(Kx)
    V = np.asarray(ferric.compute_metric_2c(mol, bs, aux, operator="erf", omega=om))
    E3 = np.asarray(ints.eri3(aux, operator="erf", omega=om))
    X = np.ascontiguousarray((E3.reshape(-1, nao) @ L).reshape(naux, nao, nocc))
    print(f"  exact E_LR={ex:.9f}  setup {time.perf_counter() - t0:.0f}s rss={rss():.2f}GB", flush=True)

    pairs = [(A, B) for A in range(nat) for B in range(A, nat)
             if np.abs(E3[:, ao_of[A]][:, :, ao_of[B]]).max() >= 1e-13]
    diag = None if a.no_diag else pair_diag(mol, bs, ao_of, pairs, om)

    def kmat(Cf, robust):
        K = np.zeros((nao, nao))
        for i0 in range(0, nocc, 8):
            sl_ = slice(i0, i0 + 8)
            c = np.ascontiguousarray(Cf[:, :, sl_].transpose(1, 0, 2)).reshape(nao, -1)
            w = np.ascontiguousarray(np.tensordot(V, Cf[:, :, sl_], axes=(1, 0))
                                     .transpose(1, 0, 2)).reshape(nao, -1)
            if robust:
                x = np.ascontiguousarray(X[:, :, sl_].transpose(1, 0, 2)).reshape(nao, -1)
                cx = c @ x.T
                K += 2 * (cx + cx.T - c @ w.T)
            else:
                K += 2 * (c @ w.T)
        return 0.5 * (K + K.T)

    rows = []

    def fit(domain_fn):
        """Cf (naux, nao, nocc) and the residual-norm matrix R (nao, nao)."""
        Cf = np.zeros((naux, nao, nocc))
        R = np.zeros((nao, nao))
        sizes = []
        chos = {}
        for A, B in pairs:
            dat = tuple(int(k) for k in domain_fn(A, B))
            d = np.concatenate([aux_of[k] for k in dat])
            blk = E3[np.ix_(d, ao_of[A], ao_of[B])]
            sizes.append(len(d))
            if dat not in chos:
                chos = {dat: sl.cho_factor(V[np.ix_(d, d)])}
            cho = chos[dat]
            c = sl.cho_solve(cho, blk.reshape(len(d), -1)).reshape(blk.shape)
            Cf[np.ix_(d, ao_of[A])] += np.tensordot(c, L[ao_of[B]], axes=(2, 0))
            if A != B:
                Cf[np.ix_(d, ao_of[B])] += np.tensordot(c.transpose(0, 2, 1), L[ao_of[A]],
                                                        axes=(2, 0))
            if diag is not None:
                r2 = diag[(A, B)] - np.einsum("pml,pml->ml", blk, c)
                R[np.ix_(ao_of[A], ao_of[B])] = np.sqrt(np.maximum(r2, 0))
                R[np.ix_(ao_of[B], ao_of[A])] = R[np.ix_(ao_of[A], ao_of[B])].T
                if r2.min() < -1e-9:
                    print(f"    WARN negative residual {r2.min():.2e} pair {A},{B}", flush=True)
        return Cf, R, sizes

    def report(label, Cf, R, sizes):
        out = {"scheme": label, "aux_mean": float(np.mean(sizes)), "aux_max": int(np.max(sizes))}
        for kind in ("plain", "robust"):
            K = kmat(Cf, kind == "robust")
            de = (e(K) - ex) * 1e6
            mine = float(sl.eigh(K, S, eigvals_only=True).min())
            out[kind] = {"dE": de, "dE_per_heavy": de / nheavy,
                         "max_dK": float(np.abs(K - Kx).max()), "min_eig": mine}
        if R is not None and diag is not None:
            M = np.abs(L).T @ R @ np.abs(L)
            out["bound"] = float(np.sum(M * M)) * 1e6
            out["max_pair_resid"] = float(R.max())
        rows.append(out)
        p, r = out["plain"], out["robust"]
        print(f"  {label:>9}  plain dE={p['dE']:10.3f}  robust dE={r['dE']:9.3f} "
              f"({r['dE_per_heavy']:.3f}/heavy) maxdK={r['max_dK']:.1e} mineig(rob)={r['min_eig']:.1e}"
              f"  bound={out.get('bound', float('nan')):.3g} maxres={out.get('max_pair_resid', 0):.1e}"
              f"  aux/pair {out['aux_mean']:.0f}/{out['aux_max']}"
              f"  [{time.perf_counter() - t0:.0f}s {rss():.2f}GB]", flush=True)

    allat = list(range(nat))
    report("global", *fit(lambda A, B: allat))
    report("pari", *fit(lambda A, B: [A] if A == B else [A, B]))
    for rc in a.rc:
        report(f"pari_r{rc:g}", *fit(lambda A, B: np.where((dist[A] <= rc) | (dist[B] <= rc))[0]))

    if a.json:
        rec = {"mol": Path(a.name).stem, "nat": nat, "heavy": nheavy, "nao": nao, "naux": naux,
               "omega": om, "extra": a.extra, "extra_h": a.extra_h, "E_exact": ex, "rows": rows}
        with open(a.json, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    print(f"  done {time.perf_counter() - t0:.0f}s maxrss={rss():.2f}GB", flush=True)


if __name__ == "__main__":
    main()
