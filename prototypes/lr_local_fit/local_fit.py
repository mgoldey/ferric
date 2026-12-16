"""Block-diagonal (local) density fitting of long-range (erf) exchange with the omega basis.

Closed shell, D = 2 C C^T, K_mn = sum_ls D_ls (ml|ns), E_LR = -1/4 tr(D K).
Every scheme is expressed as a fit-coefficient tensor Cf[P, mu, i] for the
half-transformed pair densities (mu i) (i = Boys-localized occupied):

  plain  : (mi|nj) ~ Cf_mi^T V Cf_nj          -> K = 2 sum_i Cf_i^T V Cf_i  (a Gram matrix: PSD)
  robust : (mi|nj) ~ X_mi^T Cf_nj + Cf_mi^T X_nj - Cf_mi^T V Cf_nj  (Dunlap; X = exact (P|mi))
           -> K = 2 sum_i (X_i^T Cf_i + Cf_i^T X_i - Cf_i^T V Cf_i), symmetric, NOT a Gram matrix

Schemes building Cf:
  global       : Cf = V^-1 X (all aux)
  pari         : AO-pair (m on A, l on B) fitted with aux on A u B, then l -> i
  pari_R<r>    : AO-pair fitted with aux on atoms within r bohr of A or B
  mi_R<r>      : (m, i) fitted with aux on atoms within r bohr of A(m) or i's Boys centroid
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sl

import ferric
from lr_basis import omega_basis

ROOT = Path("/home/user/ferric")
OMEGA = 0.3
CACHE = Path(__file__).with_name(".cache")


def rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def density(name: str, mol, bs) -> np.ndarray:
    pao = ROOT / "prototypes/pao_df/.lr_aux_cache"
    if name.startswith("alkane_"):
        return np.load(pao / f"D_C{name.split('_')[1]}.npy")
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"D_{name}.npy"
    if not f.exists():
        r = ferric.run_dft(mol, bs, "HYB_GGA_XC_WB97X", rsh_sr_exchange="link",
                           screening="csb", df_k_aux="def2-universal-jkfit")
        np.save(f, np.asarray(r.density()))
    return np.load(f)


def kmat(Cf, X, V, robust: bool, chunk: int = 8) -> np.ndarray:
    naux, nao, nocc = Cf.shape
    K = np.zeros((nao, nao))
    for i0 in range(0, nocc, chunk):
        c = np.ascontiguousarray(Cf[:, :, i0:i0 + chunk].transpose(1, 0, 2)).reshape(nao, -1)
        w = np.ascontiguousarray(
            np.tensordot(V, Cf[:, :, i0:i0 + chunk], axes=(1, 0)).transpose(1, 0, 2)).reshape(nao, -1)
        if robust:
            x = np.ascontiguousarray(X[:, :, i0:i0 + chunk].transpose(1, 0, 2)).reshape(nao, -1)
            cx = c @ x.T
            K += 2 * (cx + cx.T - c @ w.T)
        else:
            K += 2 * (c @ w.T)
    return 0.5 * (K + K.T)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--pari-r", type=float, nargs="*", default=[4.0, 6.0, 8.0])
    ap.add_argument("--mi-r", type=float, nargs="*", default=[4.0, 6.0, 8.0, 10.0])
    a = ap.parse_args()
    t0 = time.perf_counter()
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/{a.name}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    ints = ferric.AoIntegrals(mol, bs)
    aux = omega_basis(mol.atomic_numbers())
    D = density(a.name, mol, bs)
    S = np.asarray(ints.overlap())
    xyz = np.array(mol.coords_bohr())
    nat = len(xyz)
    ao_at = np.array(ints.ao_atoms())
    aux_at = np.array(ferric.AoIntegrals(mol, aux).ao_atoms())
    nao, naux = len(ao_at), len(aux_at)
    ao_of = [np.where(ao_at == A)[0] for A in range(nat)]
    aux_of = [np.where(aux_at == A)[0] for A in range(nat)]
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)

    # occupied orbitals with D = 2 C C^T, then Boys
    w, U = sl.eigh(S @ D @ S, S)
    occ = w > 1.0
    C = U[:, occ] * np.sqrt(w[occ] / 2)
    bo = ferric.boys_localize(mol, bs, C)
    C = np.asarray(bo.c_loc())
    cent = np.array(bo.centers())
    nocc = C.shape[1]
    print(f"{a.name}: nat={nat} nao={nao} naux={naux} nocc={nocc} |D-2CC^T|={np.abs(D - 2 * C @ C.T).max():.1e}"
          f" boys conv={bo.converged}", flush=True)

    e = lambda K: -0.25 * float(np.sum(D * K))  # noqa: E731
    t = time.perf_counter()
    _, Kx = ints.jk(D, operator="erf", omega=OMEGA)
    Kx = np.asarray(Kx)
    ex = e(Kx)
    print(f"  exact K: min eig (K c = l S c) = {sl.eigh(Kx, S, eigvals_only=True).min():.2e}", flush=True)
    print(f"  exact erf K {time.perf_counter() - t:.1f}s  E_LR={ex:.9f}", flush=True)

    V = np.asarray(ferric.compute_metric_2c(mol, bs, aux, operator="erf", omega=OMEGA))
    t = time.perf_counter()
    E3 = np.asarray(ints.eri3(aux, operator="erf", omega=OMEGA))
    X = np.ascontiguousarray((E3.reshape(-1, nao) @ C).reshape(naux, nao, nocc))
    print(f"  eri3 {time.perf_counter() - t:.1f}s rss={rss():.2f}GB", flush=True)

    rows = []

    def report(label, Cf, dom_sizes):
        Kp = kmat(Cf, X, V, False)
        Kr = kmat(Cf, X, V, True)
        for kind, K in (("plain", Kp), ("robust", Kr)):
            mine = sl.eigh(K, S, eigvals_only=True).min()
            mino = np.linalg.eigvalsh(C.T @ K @ C).min()
            ds = np.asarray(dom_sizes)
            r = (label, kind, (e(K) - ex) * 1e6, (e(K) - eg) * 1e6 if label != "global" else 0.0,
                 np.abs(K - Kx).max(), mine, mino, ds.mean(), ds.max())
            rows.append(r)
            print(f"  {label:>10} {kind:>6} dE(exact)={r[2]:10.3f} uEh dE(global)={r[3]:10.3f}"
                  f" max|dK|={r[4]:.2e} min eig K,S={mine:.2e} occ={mino:.2e}"
                  f" dom mean={r[7]:.0f} max={r[8]:.0f}  [{time.perf_counter() - t0:.0f}s rss={rss():.2f}GB]",
                  flush=True)
        return Kp

    # global
    cho = sl.cho_factor(V)
    Cf = sl.cho_solve(cho, X.reshape(naux, -1)).reshape(naux, nao, nocc)
    eg = e(kmat(Cf, X, V, False))
    if nao < 300:  # ferric's DF object at C20 does not fit beside eri3
        df = ints.df_jk(aux, operator="erf", omega=OMEGA, memory_budget_gb=1.0)
        kdf = np.asarray(df.k(D))
        del df
        print(f"  global(numpy chol) vs ferric df_jk: dE={(eg - e(kdf)) * 1e6:.4f} uEh"
              f" max|dK|={np.abs(kmat(Cf, X, V, False) - kdf).max():.1e}", flush=True)
    report("global", Cf, [naux])

    # AO-pair schemes (PARI and extended)
    def pair_fit(domain_fn):
        Cf = np.zeros((naux, nao, nocc))
        sizes = []
        for A in range(nat):
            for B in range(nat):
                d = np.concatenate([aux_of[k] for k in domain_fn(A, B)])
                blk = E3[np.ix_(d, ao_of[A], ao_of[B])]
                if np.abs(blk).max() < 1e-13:
                    continue
                sizes.append(len(d))
                c = sl.solve(V[np.ix_(d, d)], blk.reshape(len(d), -1), assume_a="pos")
                Cf[np.ix_(d, ao_of[A])] += (c.reshape(-1, ao_of[B].size) @ C[ao_of[B]]).reshape(
                    len(d), ao_of[A].size, nocc)
        return Cf, sizes

    Cf, sz = pair_fit(lambda A, B: [A] if A == B else sorted([A, B]))
    report("pari", Cf, sz)
    for R in a.pari_r:
        Cf, sz = pair_fit(lambda A, B: np.where((dist[A] <= R) | (dist[B] <= R))[0])
        report(f"pari_R{R:g}", Cf, sz)
    del E3

    # (mu, i) schemes
    dci = np.linalg.norm(cent[:, None] - xyz[None], axis=-1)  # (nocc, nat)
    for R in a.mi_r:
        Cf = np.zeros((naux, nao, nocc))
        sz = []
        for A in range(nat):
            for i in range(nocc):
                at = np.where((dist[A] <= R) | (dci[i] <= R))[0]
                d = np.concatenate([aux_of[k] for k in at])
                sz.append(len(d))
                Cf[d[:, None], ao_of[A][None, :], i] = sl.solve(
                    V[np.ix_(d, d)], X[d][:, ao_of[A], i], assume_a="pos")
        report(f"mi_R{R:g}", Cf, sz)

    print(f"  done {time.perf_counter() - t0:.0f}s maxrss={rss():.2f}GB")


if __name__ == "__main__":
    main()
