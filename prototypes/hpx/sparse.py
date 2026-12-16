"""HPX step 5: sparsity statistics and the projected compiled cost (W32 by default).

With Boys LMOs C (D = 2 C Cᵀ) and Y_k = M_k C, a sparse build truncates Y_k[:, i] to the
domain M_i (AOs on atoms A with max_{μ∈A} |(S C)_μi| >= t_m, lr_local_k's definition), so

    K ≈ Σ_k w_k Re(Ỹ_k Ỹ_kᴴ),   cost per complex k ≈ 50·nnz(M_k) + Σ_i 4|M_i|·|M_i| (Y)
                                                     + Σ_i 4|M_i|² (K accumulation)

and the W = K C route (what ACE needs) replaces the |M_i|² accumulation by |M_i|·partners(i),
partners = LMO pairs (ij) whose Σ_k w_k |Z_k,ij|² is kept. This script measures, on the
sag P=33 k_max=2.5 set:
  - |M_i| at t_m in {1e-4, 1e-5, 1e-6} and the energy change from truncating Y to M_i;
  - nnz(M_k) (|M_k,μν| >= 1e-10) on sampled k;
  - the per-pair energy e_ij and partners per LMO at pair cuts;
and prints the projected flop count against the measured exact erf LinK time.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import scipy.linalg as sl

import ferric
import kernel
import pw
import systems

P, KMAX, R = 33.0, 2.5, 16.5
TMS = (1e-4, 1e-5, 1e-6)


def lmos(mol, bs, S, D):
    w, U = sl.eigh(S @ D @ S, S)
    occ = w > 1.0
    C = U[:, occ] * np.sqrt(w[occ] / 2)
    bo = ferric.boys_localize(mol, bs, C)
    return np.asarray(bo.c_loc()), bool(bo.converged)


def main(name="W32"):
    t0 = time.perf_counter()
    mol, bs = systems.molecule(name), systems.basis()
    D = systems.density(name)
    ints = ferric.AoIntegrals(mol, bs)
    S = np.asarray(ints.overlap())
    C, conv = lmos(mol, bs, S, D)
    assert np.abs(2 * C @ C.T - D).max() < 1e-8
    t_boys = time.perf_counter() - t0
    ao_atom = np.asarray(ints.ao_atoms())
    nat = ao_atom.max() + 1
    SC = np.abs(S @ C)
    atom_max = np.zeros((nat, C.shape[1]))
    np.maximum.at(atom_max, ao_atom, SC)
    masks = {}
    for tm in TMS:
        keep_atoms = atom_max >= tm                     # (nat, nocc)
        masks[tm] = keep_atoms[ao_atom]                 # (nao, nocc)
    A = pw.PlaneWaveAO(mol, bs)
    n, g, mult = kernel.lattice(P, KMAX)
    w = mult * kernel.vhat_sag(g, R) / (4 * P**3)
    Cq = A.B @ C
    nocc = C.shape[1]
    eij = np.zeros((nocc, nocc))
    e_full = 0.0
    e_tr = {tm: 0.0 for tm in TMS}
    nnz = []
    sample = set(np.linspace(0, len(n) - 1, 12).astype(int))
    for cnt, (idx, Gr, Gi) in enumerate(A.iter_lattice(n, P)):
        Yq_r, Yq_i = Gr @ Cq, Gi @ Cq
        Yr, Yi = A.B.T @ Yq_r, A.B.T @ Yq_i            # Y = M_k C (nao, nocc)
        Zr, Zi = C.T @ Yr, C.T @ Yi
        z2 = Zr * Zr + Zi * Zi
        eij += w[idx] * 4 * z2
        e_full += w[idx] * 4 * z2.sum()
        for tm in TMS:
            m = masks[tm]
            zr, zi = C.T @ (Yr * m), C.T @ (Yi * m)
            e_tr[tm] += w[idx] * 4 * ((zr * zr).sum() + (zi * zi).sum())
        if idx in sample:
            M = A.B.T @ Gr @ A.B, A.B.T @ Gi @ A.B
            nnz.append(dict(k=float(g[idx]), nnz=int((np.hypot(*M) >= 1e-10).sum())))
        if cnt % 500 == 0:
            print(f"  {cnt}/{len(n)} {time.perf_counter()-t0:.0f}s", flush=True)
    e_full, e_tr = -e_full, {tm: -v for tm, v in e_tr.items()}
    eij = -eij
    exact = json.loads((systems.HERE / ".cache" / f"exact_{name}.json").read_text())
    nao = A.nao
    rows = []
    msize = {tm: masks[tm].sum(0) for tm in TMS}
    for tm in TMS:
        rows.append(dict(name=name, kind="domain", t_m=tm, mean_M_ao=float(msize[tm].mean()),
                         max_M_ao=int(msize[tm].max()), nao=nao,
                         dE_trunc_uEh=1e6 * (e_tr[tm] - e_full)))
    # pair partners: drop pairs (ij) whose |e_ij| is below cut, report energy dropped
    off = np.abs(eij)
    for cut in (1e-8, 1e-9, 1e-10, 1e-11):
        keep = off >= cut
        rows.append(dict(name=name, kind="pairs", e_cut=cut,
                         mean_partners=float(keep.sum(1).mean()),
                         dropped_uEh=1e6 * float(eij[~keep].sum())))
    nnz_mean = float(np.mean([r["nnz"] for r in nnz]))
    nk_half = len(n)
    link_t = exact.get("t_link")
    for tm in TMS:
        Mi = msize[tm].astype(float)
        keep = off >= 1e-10
        partners = keep.sum(1).astype(float)
        f_eval = 50 * nnz_mean
        f_y = 4 * float((Mi * Mi).sum())
        f_k = 4 * float((Mi * Mi).sum())
        f_w = 4 * float((Mi * partners).sum()) * 2   # Z on kept pairs + W = Re(Ỹ Zᴴ)
        per_k_K = f_eval + f_y + f_k
        per_k_W = f_eval + f_y + f_w
        for rate in (28e9, 10e9):
            rows.append(dict(name=name, kind="cost", t_m=tm, nk_half=nk_half, nnz_Mk=nnz_mean,
                             gflop_K=nk_half * per_k_K / 1e9, gflop_W=nk_half * per_k_W / 1e9,
                             rate_gflops=rate / 1e9, t_K=nk_half * per_k_K / rate,
                             t_W=nk_half * per_k_W / rate, t_link_2thr=link_t,
                             ratio_K_over_link=nk_half * per_k_K / rate / link_t if link_t else None,
                             ratio_W_over_link=nk_half * per_k_W / rate / link_t if link_t else None))
    meta = dict(name=name, kind="meta", boys_converged=conv, t_boys=t_boys, nnz_samples=nnz,
                E_full_hpx=e_full, E_exact=exact["E"], dE_hpx_uEh=1e6 * (e_full - exact["E"]),
                seconds=time.perf_counter() - t0)
    rows.append(meta)
    with open("results_sparse.jsonl", "a") as f:
        for r in rows:
            print(json.dumps(r), flush=True)
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
