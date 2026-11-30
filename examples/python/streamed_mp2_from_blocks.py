"""Memory-bounded SCS- and SOS-MP2 from streamed DF integrals, on ferric's blocks.

Spin-component-scaled MP2 (Grimme, J. Chem. Phys. 118, 9095 (2003)) and its
scaled-opposite-spin variant (Jung, Lochan, Dutoi, Head-Gordon, J. Chem. Phys.
121, 9793 (2004)) for a closed-shell RHF reference:

    E_os = sum_ijab (ia|jb)^2 / D_ijab,
    E_ss = sum_ijab (ia|jb) [(ia|jb) - (ib|ja)] / D_ijab,
    E    = c_os E_os + c_ss E_ss,  D_ijab = e_i + e_j - e_a - e_b,

with (ia|jb) = sum_P B_ia^P B_jb^P the RI-MP2 fit. ``df_mo`` would hold the
whole (naux, nocc, nvir) tensor. Here ``ferric.mo.stream_ov`` streams it from
``AoIntegrals.df_mo_batches`` in occupied batches whose size it picks from
``max_gb``, writing each batch once to a disk-backed ``numpy.memmap``. The
energy is then a loop over pairs of batches (I, J >= I), reading two batches
at a time: memory holds two batches plus two (b_I, nvir, b_J, nvir) blocks,
never the full tensor. ``max_gb`` bounds the integral stream only; the energy
stage's blocks are sized by ``batch_size`` (see ``spin_components``).
Off-diagonal pairs count twice, since (ia|jb) for (I, J) and (J, I) are
transposes.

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
import ferric.parallel
from ferric.mo import Reference, reduce, stream_ov
from ferric.tensor import contract

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ccd_from_blocks import reference  # noqa: E402
from rhf_from_blocks import ROOT, WATER  # noqa: E402

BENZENE = ROOT / "testdata" / "molecules" / "benzene.xyz"
SCS = (1.2, 1.0 / 3.0)  # Grimme's c_os, c_ss
SOS = (1.3, 0.0)  # Jung et al.'s c_os


def spin_components(store, bounds, ref: Reference, world=None) -> tuple[float, float]:
    """(E_os, E_ss) by pairs of occupied batches read from ``store``.

    With a banded store (``stream_ov(..., world=)``: this rank's rows of P) the
    pair integrals g = (ia|jb) are partial sums over P, and the energy is
    quadratic in g, so each pair block is summed over the ranks BEFORE it is
    squared: one (b_I, nvir, b_J, nvir) all-reduce per batch pair, the same
    pairs in the same order on every rank.

    Per (I, J) pair this holds the two batches read from disk and two
    (b_I, nvir, b_J, nvir) blocks: g = (ia|jb) and t, whose denominators are
    built in place: 2 b^2 nvir^2 + 2 naux b nvir words. ``max_gb`` bounds
    only the integral stream, so choose ``batch_size`` for this stage too when
    nvir is large.
    """
    e_occ, e_vir = ref.e_occ, ref.e_vir
    e_os = e_ss = 0.0
    for n, (i0, i1) in enumerate(bounds):
        bi = np.asarray(store[:, i0:i1, :])
        for j0, j1 in bounds[n:]:
            bj = bi if j0 == i0 else np.asarray(store[:, j0:j1, :])
            g = reduce(world, contract("Pia,Pjb->iajb", bi, bj))
            t = np.empty_like(g)  # D_ijab in place, then (ia|jb) / D
            np.subtract(
                e_occ[i0:i1, None, None, None], e_vir[None, :, None, None], out=t
            )
            t += e_occ[None, None, j0:j1, None]
            t -= e_vir[None, None, None, :]
            np.divide(g, t, out=t)
            weight = 1.0 if j0 == i0 else 2.0
            os_ = float(contract("iajb,iajb->", t, g))
            ex = float(contract("iajb,ibja->", t, g))
            e_os += weight * os_
            e_ss += weight * (os_ - ex)
            # Release this pair before the next is built: otherwise the old g
            # and t are still alive while the next g is allocated (three
            # pair blocks, and three batches, at the peak).
            del g, t, bj
    return e_os, e_ss


def scs_mp2(mol, bs, aux, max_gb=None, batch_size=None, workdir=None, world=None):
    """(E_os, E_ss, planner record) for ``mol`` with a tight exact-J/K RHF.

    ``world``: each rank streams and stores only its band of P (the store is
    ``naux / size`` rows on disk per rank); E_os and E_ss are the same on
    every rank."""
    ints = ferric.AoIntegrals(mol, bs)
    ref = reference(mol, bs, world)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        path = Path(tmp) / "b_ov.npy"
        store, bounds, plan = stream_ov(
            ints, aux, ref, path, max_gb=max_gb, batch_size=batch_size, world=world
        )
        e_os, e_ss = spin_components(store, bounds, ref, world)
        del store
    return e_os, e_ss, plan


def main() -> None:
    world = ferric.parallel.world()
    say = print if world.is_root else (lambda *a, **k: None)
    drv = {"frozen_core": 0, "scf_energy_conv": 1e-11, "scf_density_conv": 1e-9}
    mol = ferric.Molecule.from_xyz(str(WATER))
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    e_os, e_ss, plan = scs_mp2(mol, bs, aux, batch_size=2, world=world)
    for name, (cos, css) in (("SCS", SCS), ("SOS", SOS)):
        ref = ferric.run_scs_mp2(mol, bs, aux, c_os=cos, c_ss=css, **drv)
        e = cos * e_os + css * e_ss
        say(
            f"water {name}-MP2 {e:.12f}  run_scs_mp2 diff {e - ref.scs_corr:.1e}  {plan}"
        )
    mol = ferric.Molecule.from_xyz(str(BENZENE))
    e_os, e_ss, plan = scs_mp2(mol, bs, aux, max_gb=0.01, world=world)
    e = SCS[0] * e_os + SCS[1] * e_ss
    ref = ferric.run_scs_mp2(mol, bs, aux, **drv).scs_corr
    say(f"benzene SCS-MP2 {e:.12f}  run_scs_mp2 diff {e - ref:.1e}  {plan}")


if __name__ == "__main__":
    main()
