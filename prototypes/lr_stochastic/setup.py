"""Cache everything the stochastic-LR-exchange experiments need, once per alkane.

From the converged wB97X/def2-SVP density of ../pao_df/.lr_aux_cache:
  - Fock matrix F (exact SR + exact LR + XC), canonical occupied orbitals, eps
  - Boys-localized occupied orbitals (same span)
  - exact erf (LR) K(D) and E_K,LR = -1/4 tr(D K)     [validation reference only]
  - fitted B^P_{m i} (erf metric, omega = 0.3) for def2-universal-jkfit and
    trimmed copies (exponent <= 1, 0.3, 0.1), in the canonical occupied basis.
Caches go to $LRS_CACHE (default: scratchpad), they are large (C20 full B ~0.7 GB).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

import ferric

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pao_df"))
from lr_aux import OMEGA, XC, density, trimmed  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(
    os.environ.get(
        "LRS_CACHE",
        "/tmp/claude-0/-home-user/37b0fb18-072d-5ab7-963f-01d12f03848d/scratchpad/lrs_cache",
    )
)
CUTS = {"full": 1e9, "c1": 1.0, "c06": 0.6, "c045": 0.45, "c03": 0.3, "c01": 0.1}


def system(n: int):
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{n}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    return mol, bs, ferric.AoIntegrals(mol, bs)


def main(n: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    mol, bs, ints = system(n)
    d = density(n, mol, bs)
    nocc = ints.nelec // 2
    base = CACHE / f"C{n}_base.npz"
    if not base.exists():
        t = time.perf_counter()
        xc = ints.xc_functional(XC)
        _, v = ints.veff(d, xc)
        f = ints.hcore() + np.asarray(v)
        s = ints.overlap()
        from scipy.linalg import eigh

        eps, c = eigh(f, s)
        c_occ = c[:, :nocc]
        d_chk = 2 * c_occ @ c_occ.T
        print(f"C{n}: |D - 2CC^T| = {np.abs(d_chk - d).max():.2e}", flush=True)
        d = d_chk  # work with the idempotent density of the occupied orbitals
        _, k_lr = ints.jk(d, operator="erf", omega=OMEGA)
        k_lr = np.asarray(k_lr)
        c_loc = np.asarray(ferric.boys_localize(mol, bs, c_occ).c_loc())
        e_lr = -0.25 * float(np.sum(d * k_lr))
        np.savez(base, f=f, s=s, eps=eps, c=c, c_loc=c_loc, k_lr=k_lr, e_lr=e_lr, d=d)
        print(f"C{n}: base cached ({time.perf_counter()-t:.0f}s), E_LR = {e_lr:.8f}", flush=True)
    b = np.load(base)
    c_occ = b["c"][:, :nocc]
    for tag, cut in CUTS.items():
        out = CACHE / f"C{n}_B_{tag}.npy"
        if out.exists():
            continue
        t = time.perf_counter()
        aux, naux = trimmed(mol, cut, 9)
        # streamed (the one-shot df_mo of the full aux basis at C20 exceeded 7 GB)
        tmp = out.with_suffix(".part.npy")
        bm = np.lib.format.open_memmap(tmp, mode="w+", shape=(naux, ints.nao, nocc))
        it = ints.df_mo_batches(aux, c_occ, np.eye(ints.nao), max_gb=1.0,
                                operator="erf", omega=OMEGA)
        for i0, i1, blk in it:
            bm[:, :, i0:i1] = np.asarray(blk).transpose(0, 2, 1)
        bm.flush()
        del bm
        tmp.rename(out)
        print(f"C{n}: B {tag} naux={naux} ({time.perf_counter()-t:.0f}s)", flush=True)


if __name__ == "__main__":
    for n in map(int, sys.argv[1:] or ["4", "20"]):
        main(n)
