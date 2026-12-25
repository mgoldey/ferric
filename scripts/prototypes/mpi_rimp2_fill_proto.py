#!/usr/bin/env python3
"""Distributed RI-MP2 fill: which partition, and does the fake-rank loop reproduce serial?

Production target: `ferric_mp2::mpi_rimp2::run_mpi_ri_mp2`. Serial reference:
`ferric_mp2::rimp2::ri_mp2_spin_components` (fill (P|mn) -> per-row MO transform
c_occ^T (P|mn) c_vir -> k-chunked dressing B = L^-1 (P|ia) -> per-i pair GEMMs
g_i = B_i^T B_{j>=i} -> i-ordered serial sum of per-i (e_os, e_ss) partials).

Chosen partition ("aux fill, occupied ownership"):

  1. Fill + MO transform by AUX SHELL: rank r owns a contiguous run of aux shells
     (balanced by function count), fills (P|mn) for those rows only and transforms
     them row by row. No rank does any other rank's integrals.
  2. Transpose (one all-to-all-v): rank r receives (P|ia) for ALL P and its own
     occupied columns.  Occupied ownership is a contiguous i range balanced on
     the per-i cost  (nocc - i) + naux/(2 nvir)  (pair GEMM width + its share of
     the triangular dressing); the column range is widened to the 128-column
     blocks of `par_gemm_into` so the dressing GEMM sees the same column blocks
     as the serial one.
  3. Dress locally with the replicated (broadcast) L^-1, same k-chunks as serial.
  4. Tail exchange (second all-to-all-v): rank r needs B columns j >= i0_r, i.e.
     the owned blocks of every higher rank. Only those travel.
  5. Pair energies for owned i against the local tail; per-i partials are
     gathered and summed in i order, so the summation order is the serial one.

Run: python mpi_rimp2_fill_proto.py      (water + C3H8 / cc-pVDZ, cc-pVDZ-RI)
Prints the fake-rank energy difference vs serial at size 1..4 and the
FLOP / per-rank memory / communication table for the production shapes.
"""

from __future__ import annotations

import numpy as np

from protokit import df_inputs, mol_from_xyz, rhf_reference

COL_BLOCK = 128  # ferric_core::linalg::PAR_GEMM_COL_BLOCK
CHUNK = 256  # ferric_mo::mo_rows::MO_STREAM_CHUNK


def balanced_cuts(weights, size):
    """Contiguous split of `weights` into `size` runs with near-equal sums (ferric's cost split)."""
    w = np.asarray(weights, float)
    cum = np.concatenate([[0.0], np.cumsum(w)])
    cuts = [0]
    for r in range(1, size):
        target = cum[-1] * r / size
        k = int(np.searchsorted(cum, target))
        k = max(cuts[-1], min(k, len(w)))
        cuts.append(k)
    cuts.append(len(w))
    return cuts


def dress(linv, mo, b):
    """b += L^-1 mo over fixed k-chunks of CHUNK rows (the serial beta=1 accumulation)."""
    naux = mo.shape[0]
    for q0 in range(0, naux, CHUNK):
        q1 = min(q0 + CHUNK, naux)
        b += linv[:, q0:q1] @ mo[q0:q1]


def pair_partials(b, i_lo, i_hi, col0, eps_o, eps_v):
    """Per-i (e_os, e_ss) for i in [i_lo, i_hi) from a local tensor whose column 0 is global col0."""
    nvir = eps_v.size
    nocc = eps_o.size
    out = []
    for i in range(i_lo, i_hi):
        bi = b[:, i * nvir - col0 : (i + 1) * nvir - col0]
        tail = b[:, i * nvir - col0 :]
        g = bi.T @ tail
        eos = ess = 0.0
        for j in range(i, nocc):
            gij = g[:, (j - i) * nvir : (j - i + 1) * nvir]
            d = eps_o[i] + eps_o[j] - eps_v[:, None] - eps_v[None, :]
            fac = 1.0 if i == j else 2.0
            eos += fac * np.sum(gij * gij / d)
            ess += fac * np.sum(gij * (gij - gij.T) / d)
        out.append((eos, ess))
    return out


def serial(ints, c_occ, c_vir, linv, eps_o, eps_v):
    naux = ints.naux
    mo = np.stack([(c_occ.T @ ints.eri3[p] @ c_vir).ravel() for p in range(naux)])
    b = np.zeros_like(mo)
    dress(linv, mo, b)
    parts = pair_partials(b, 0, eps_o.size, 0, eps_o, eps_v)
    return sum(p[0] for p in parts) + sum(p[1] for p in parts)


def distributed(ints, aux_shell_rows, c_occ, c_vir, linv, eps_o, eps_v, size):
    """Fake-rank loop: every 'message' is an explicit slice, so the data flow is the MPI one."""
    naux, nocc, nvir = ints.naux, eps_o.size, eps_v.size
    width = nocc * nvir
    # 1. aux-shell ownership, balanced on function count
    sh_cuts = balanced_cuts([p1 - p0 for p0, p1 in aux_shell_rows], size)
    starts = [p0 for p0, _ in aux_shell_rows] + [naux]
    aux_band = [(starts[sh_cuts[r]], starts[sh_cuts[r + 1]]) for r in range(size)]
    filled = np.zeros(naux, int)
    mo_band = []
    for p0, p1 in aux_band:
        filled[p0:p1] += 1
        mo_band.append(
            np.stack([(c_occ.T @ ints.eri3[p] @ c_vir).ravel() for p in range(p0, p1)])
            if p1 > p0
            else np.zeros((0, width))
        )
    assert (filled == 1).all(), "aux rows must be filled by exactly one rank"
    # 2. occupied ownership, cost-balanced; dressing column range widened to COL_BLOCK
    cost = [(nocc - i) + naux / (2.0 * nvir) for i in range(nocc)]
    oc = balanced_cuts(cost, size)
    own = [(oc[r], oc[r + 1]) for r in range(size)]
    dcols = [
        (
            (lo * nvir) // COL_BLOCK * COL_BLOCK,
            min(-(-(hi * nvir) // COL_BLOCK) * COL_BLOCK, width),
        )
        if hi > lo
        else (0, 0)
        for lo, hi in own
    ]
    # transpose: rank s receives rows of every r, columns dcols[s]
    b_own = []
    for s in range(size):
        c0, c1 = dcols[s]
        raw = np.concatenate([mo_band[r][:, c0:c1] for r in range(size)], axis=0)
        b = np.zeros_like(raw)
        dress(linv, raw, b)
        b_own.append(b)
    # 4. tail exchange: rank r gets columns [own[r].lo*nvir, width) from the owners
    partials = []
    for r in range(size):
        lo, hi = own[r]
        if hi == lo:
            continue
        pieces = []
        for s in range(r, size):
            slo, shi = own[s]
            if shi == slo:
                continue
            c0 = dcols[s][0]
            pieces.append(b_own[s][:, slo * nvir - c0 : shi * nvir - c0])
        tail = np.concatenate(pieces, axis=1)
        partials += pair_partials(tail, lo, hi, lo * nvir, eps_o, eps_v)
    assert len(partials) == nocc
    return sum(p[0] for p in partials) + sum(p[1] for p in partials)


def check(xyz):
    mol = mol_from_xyz(xyz, "cc-pvdz")
    ints = df_inputs(mol, "cc-pvdz-ri")
    ref = rhf_reference(mol, None)
    from pyscf import df

    auxmol = df.addons.make_auxmol(mol, "cc-pvdz-ri")
    off = auxmol.ao_loc_nr()
    rows = [(int(off[s]), int(off[s + 1])) for s in range(auxmol.nbas)]
    nocc = ref.nocc
    c, e = ref.mo_coeff, None
    from pyscf import scf

    mf = scf.RHF(mol)
    e = mf.eig(mf.get_fock(dm=ref.dm), mf.get_ovlp())[0]
    c_occ, c_vir = c[:, :nocc], c[:, nocc:]
    linv = np.linalg.inv(np.linalg.cholesky(ints.metric))
    eo, ev = e[:nocc], e[nocc:]
    e_ser = serial(ints, c_occ, c_vir, linv, eo, ev)
    print(
        f"{xyz}: naux={ints.naux} nocc={nocc} nvir={ev.size}  serial E_corr={e_ser:.15f}"
    )
    for size in (1, 2, 3, 4):
        e_d = distributed(ints, rows, c_occ, c_vir, linv, eo, ev, size)
        print(f"  size={size}: E_corr={e_d:.15f}  diff={e_d - e_ser:+.2e}")
        assert abs(e_d - e_ser) < 1e-12


def cost_table():
    """Per-rank FLOPs, memory (MB) and bytes communicated (MB) for the candidate designs."""
    print(
        "\nshape (nocc,nvir,naux) size | B MB | A allreduce g_i | B reduce g to owner |"
        " C transpose+tail (chosen) | D transpose+allgather B | C peak B/rank"
    )
    for o, v, naux in ((49, 249, 1036), (50, 250, 1000), (100, 500, 2500)):
        bmb = naux * o * v * 8 / 1e6
        for size in (2, 3, 6):
            # A: current code: Allreduce (nvir x nocc*nvir) per i to all ranks
            a = o * o * v * v * 8 / 1e6
            # B: aux-band B, partial g_ij reduced to the pair owner: each rank sends its
            #    partial for every pair it does not own (o(o+1)/2 pairs of v^2)
            b = o * (o + 1) / 2 * v * v * 8 / 1e6 * (size - 1) / size
            # C: transpose ((size-1)/size of B moves) + tails
            cost = [(o - i) + naux / (2 * v) for i in range(o)]
            cuts = balanced_cuts(cost, size)
            tails = sum((o - cuts[r]) - (cuts[r + 1] - cuts[r]) for r in range(size))
            c = bmb * (size - 1) / size + bmb * tails / o
            d = bmb * (size - 1) / size + bmb * (size - 1)
            peak = (o - cuts[0]) / o
            print(
                f"({o},{v},{naux}) x{size} | {bmb:7.0f} | {a:9.0f} per rank | {b:9.0f} per rank |"
                f" {c:7.0f} total | {d:7.0f} total | {peak:.2f} B"
            )
    print(
        "FLOPs: every design does the serial fill, MO transform, dressing and pair GEMMs once"
        " in total (A additionally replicates the whole fill on every rank)."
    )


if __name__ == "__main__":
    check("water")
    check("alkane_3")
    cost_table()
