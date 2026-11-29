"""Memory-bounded SCS- and SOS-MP2 from streamed DF integrals, on ferric's blocks.

Spin-component-scaled MP2 (Grimme, J. Chem. Phys. 118, 9095 (2003)) and its
scaled-opposite-spin variant (Jung, Lochan, Dutoi, Head-Gordon, J. Chem. Phys.
121, 9793 (2004)) for a closed-shell RHF reference:

    E_os = sum_ijab (ia|jb)^2 / D_ijab,
    E_ss = sum_ijab (ia|jb) [(ia|jb) - (ib|ja)] / D_ijab,
    E    = c_os E_os + c_ss E_ss,  D_ijab = e_i + e_j - e_a - e_b,

with (ia|jb) = sum_P B_ia^P B_jb^P the RI-MP2 fit. ``df_mo`` would hold the
whole (naux, nocc, nvir) tensor. Here ``AoIntegrals.df_mo_batches`` streams it
in occupied batches whose size it picks from ``max_gb``, and each batch is
written once to a disk-backed ``numpy.memmap``. The energy is then a loop over
pairs of batches (I, J >= I), reading two batches at a time: memory holds two
batches plus one (ia|jb) block, never the full tensor. Off-diagonal pairs
count twice, since (ia|jb) for (I, J) and (J, I) are transposes.

Every contraction goes through ``ferric.tensor.contract``. Hartree, all
electrons correlated.

Run as a script: water/cc-pVDZ with cc-pVDZ-RI, comparing with
``run_scs_mp2`` at default and SOS coefficients, then benzene/cc-pVDZ under a
0.01 GiB budget, which forces several batches.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

import ferric
from ferric.tensor import contract

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ccd_from_blocks import reference  # noqa: E402
from rhf_from_blocks import ROOT, WATER  # noqa: E402

BENZENE = ROOT / "testdata" / "molecules" / "benzene.xyz"
SCS = (1.2, 1.0 / 3.0)  # Grimme's c_os, c_ss
SOS = (1.3, 0.0)  # Jung et al.'s c_os


def stream_to_disk(ints, aux, c_occ, c_vir, path, max_gb=None, batch_size=None):
    """Write df_mo(aux, c_occ, c_vir) to a memmap at ``path`` batch by batch.

    Returns (memmap of shape (naux, nocc, nvir), list of (i0, i1), the
    iterator's planner record).
    """
    it = ints.df_mo_batches(aux, c_occ, c_vir, max_gb=max_gb, batch_size=batch_size)
    store = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float64,
        shape=(it.naux, c_occ.shape[1], c_vir.shape[1]),
    )
    bounds = []
    for i0, i1, b in it:
        store[:, i0:i1, :] = b
        bounds.append((i0, i1))
    store.flush()
    plan = {"path": it.path, "batch_size": it.batch_size, "peak_gb": it.peak_gb}
    return store, bounds, plan


def spin_components(store, bounds, e_occ, e_vir) -> tuple[float, float]:
    """(E_os, E_ss) by pairs of occupied batches read from ``store``."""
    e_os = e_ss = 0.0
    for n, (i0, i1) in enumerate(bounds):
        bi = np.asarray(store[:, i0:i1, :])
        for j0, j1 in bounds[n:]:
            bj = bi if j0 == i0 else np.asarray(store[:, j0:j1, :])
            g = contract("Pia,Pjb->iajb", bi, bj)
            d = (
                e_occ[i0:i1, None, None, None]
                + e_occ[None, None, j0:j1, None]
                - e_vir[None, :, None, None]
                - e_vir[None, None, None, :]
            )
            t = g / d
            weight = 1.0 if j0 == i0 else 2.0
            os_ = float(contract("iajb,iajb->", t, g))
            ex = float(contract("iajb,ibja->", t, g))
            e_os += weight * os_
            e_ss += weight * (os_ - ex)
    return e_os, e_ss


def scs_mp2(mol, bs, aux, max_gb=None, batch_size=None, workdir=None):
    """(E_os, E_ss, planner record) for ``mol`` with a tight exact-J/K RHF."""
    ints = ferric.AoIntegrals(mol, bs)
    c, e, nocc = reference(mol, bs)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        store, bounds, plan = stream_to_disk(
            ints,
            aux,
            c[:, :nocc],
            c[:, nocc:],
            Path(tmp) / "b_ov.npy",
            max_gb,
            batch_size,
        )
        e_os, e_ss = spin_components(store, bounds, e[:nocc], e[nocc:])
        del store
    plan["n_batches"] = len(bounds)
    return e_os, e_ss, plan


def main() -> None:
    drv = {"frozen_core": 0, "scf_energy_conv": 1e-11, "scf_density_conv": 1e-9}
    mol = ferric.Molecule.from_xyz(str(WATER))
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    e_os, e_ss, plan = scs_mp2(mol, bs, aux, batch_size=2)
    for name, (cos, css) in (("SCS", SCS), ("SOS", SOS)):
        ref = ferric.run_scs_mp2(mol, bs, aux, c_os=cos, c_ss=css, **drv)
        e = cos * e_os + css * e_ss
        print(
            f"water {name}-MP2 {e:.12f}  run_scs_mp2 diff {e - ref.scs_corr:.1e}  {plan}"
        )
    mol = ferric.Molecule.from_xyz(str(BENZENE))
    e_os, e_ss, plan = scs_mp2(mol, bs, aux, max_gb=0.01)
    e = SCS[0] * e_os + SCS[1] * e_ss
    ref = ferric.run_scs_mp2(mol, bs, aux, **drv).scs_corr
    print(f"benzene SCS-MP2 {e:.12f}  run_scs_mp2 diff {e - ref:.1e}  {plan}")


if __name__ == "__main__":
    main()
