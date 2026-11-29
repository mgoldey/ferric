#!/usr/bin/env python3
"""LMP2 strips under MPI: disjoint aux-shell ownership + one ragged exchange.

Production target: `ferric_mp2::lmp2_direct` stage 3 (`Eri3Pass::AuxMajor`)
under a rank stripe (`DirectConfig::mpi`).

Today every rank builds the strips its own pair groups read, from aux-shell
tasks restricted to its own partners. Partner sets span the chain, so the
ranks re-evaluate the same shell triples: summed over ranks 1.94x / 2.89x /
5.57x the serial count at 2 / 3 / 6 ranks (C20 / 6-31G, eps 1e-4).

Proposed:
  1. The aux-shell TASKS of the serial build (same occupied lists, same slab
     axes, so the same bits) get exactly one owner each: a contiguous run of
     aux shells per rank, cost-balanced on the task's slab size
     (`contiguous_cost_split`, a pure function, so every rank agrees).
  2. The owner writes each task's rows into PARTIAL strips: the strip of
     every occupied the task covers, restricted to the owner's aux shells,
     in the serial (global) column set.
  3. One ragged all-to-all (in rounds over contiguous occupied ranges when a
     message would pass the int count or the budget) sends rank r, for each
     occupied i its pairs read, the rows of i's strip on r's local aux
     domain and r's local columns. Message layout needs no header: for
     sender s, receiver r, occupied i ascending, aux shell sp in
     owned(s) & aux_ext_r[i] ascending, an (np_sp x |virt_ext_r[i]|) block.
  4. The receiver's strip has today's local shape and the SERIAL strip's
     values: entries are copied, never recomputed.

This prototype runs the ownership, packing, rounds and unpacking on a
synthetic chain (fake ranks in one process), asserts that every
(aux shell, occupied) piece is built once, that the summed task count
equals serial, and that every rank's strips equal the serial strips on its
rows/columns bit for bit; then prints the C20 cost table from the measured
per-rank strip bytes and triple counts.

Production result (C20, mpi_lmp2_bench, min of 3): shell triples summed over
ranks 3461944 == serial at 2 / 3 / 6 ranks (was 1.94x / 2.89x / 5.57x);
strips shipped 103 / 190 / 378 MiB in total in 10 rounds, 0.16-0.17 s;
slowest-rank t_eri3 1.81 -> 1.66, 2.51 -> 1.48, 4.27 -> 1.53 s; E_corr
unchanged to the last printed digit.

Run: python mpi_lmp2_strip_owner_proto.py
"""

from __future__ import annotations

import numpy as np


def contiguous_cost_split(w, size):
    """`ferric_mp2::mpi_rimp2::contiguous_cost_split` (midpoint rule)."""
    n, total = len(w), float(sum(w))
    if n > 0 and not total > 0.0:
        return contiguous_cost_split([1.0] * n, size)
    cuts, prefix, k = [0], 0.0, 0
    for r in range(1, size):
        target = total * r / size
        while k < n and prefix + 0.5 * w[k] < target:
            prefix += w[k]
            k += 1
        cuts.append(k)
    cuts.append(n)
    return cuts


def chain(no=24, nsh=40, nv=60, seed=3):
    """Occupieds, aux shells and virtuals along a line; domains by distance."""
    rng = np.random.default_rng(seed)
    xo = np.sort(rng.uniform(0, 30, no))
    xs = np.sort(rng.uniform(0, 30, nsh))
    xv = np.sort(rng.uniform(0, 30, nv))
    npf = rng.integers(1, 6, nsh)  # functions per aux shell
    aux_dom = [[s for s in range(nsh) if abs(xs[s] - xo[i]) < 4.0] for i in range(no)]
    virt_dom = [[a for a in range(nv) if abs(xv[a] - xo[i]) < 5.0] for i in range(no)]
    keep = np.abs(xo[:, None] - xo[None, :]) < 12.0
    return xo, npf, aux_dom, virt_dom, keep, rng


def union(lists):
    return sorted(set().union(*map(set, lists))) if lists else []


def pair_owner(keep, xo, size, aux_dom, npf):
    """Rank of every kept pair (i <= j): contiguous along the chain by a d^3 proxy."""
    no = len(xo)
    pairs = [(i, j) for i in range(no) for j in range(i, no) if keep[i, j]]
    pairs.sort(key=lambda p: (min(xo[p[0]], xo[p[1]]), max(xo[p[0]], xo[p[1]]), p))
    w = [
        float(sum(npf[s] for s in union([aux_dom[i], aux_dom[j]])) ** 3)
        for i, j in pairs
    ]
    cuts = contiguous_cost_split(w, size)
    return {p: r for r in range(size) for p in pairs[cuts[r] : cuts[r + 1]]}


def partners_of(owner, no, rank):
    part = [set() for _ in range(no)]
    for (i, j), r in owner.items():
        if rank is None or r == rank:
            part[i] |= {i, j}
            part[j] |= {i, j}
    return [sorted(p) for p in part]


def extended(partners, aux_dom, virt_dom):
    aux = [union([aux_dom[j] for j in p]) for p in partners]
    vir = [union([virt_dom[j] for j in p]) for p in partners]
    return aux, vir


def task_rows(sp, occs, npf, vir_glob, rng_vals):
    """One aux-shell task: rows (np_sp x |virt_glob[i]|) for each covered i.

    A wide GEMM over the task's union axis stands in for the slab transform,
    so the values depend on the task's occupied list, as in production."""
    width = max(len(vir_glob[i]) for i in occs)
    t = rng_vals[sp][: npf[sp] * width].reshape(npf[sp], width)
    c = np.stack([np.cos(np.arange(width) * (i + 1) * 0.37) for i in occs])
    h = np.einsum("pw,kw->kpw", t, c)  # depends on the whole occs list's width
    return {i: h[k][:, : len(vir_glob[i])].copy() for k, i in enumerate(occs)}


def build(tasks, npf, vir_glob, rng_vals, shells):
    """Strip pieces {(i, sp): rows} from the tasks of `shells`."""
    out = {}
    for sp in shells:
        occs = tasks[sp]
        if occs:
            for i, rows in task_rows(sp, occs, npf, vir_glob, rng_vals).items():
                out[(i, sp)] = rows
    return out


def distributed(size, model, cap_elems):
    xo, npf, aux_dom, virt_dom, keep, rng = model
    no, nsh = len(xo), len(npf)
    owner = pair_owner(keep, xo, size, aux_dom, npf)
    glob_aux, glob_vir = extended(partners_of(owner, no, None), aux_dom, virt_dom)
    loc = [extended(partners_of(owner, no, r), aux_dom, virt_dom) for r in range(size)]
    tasks = [[i for i in range(no) if sp in glob_aux[i]] for sp in range(nsh)]
    rng_vals = [
        np.random.default_rng(100 + sp).standard_normal(8 * 400) for sp in range(nsh)
    ]

    serial = build(tasks, npf, glob_vir, rng_vals, range(nsh))
    serial_tasks = sum(1 for t in tasks if t)

    # 1. task ownership: contiguous shells, cost = np * (covered occupieds) * width
    cost = [
        float(
            npf[sp] * len(tasks[sp]) * max([len(glob_vir[i]) for i in tasks[sp]] or [0])
        )
        for sp in range(nsh)
    ]
    cuts = contiguous_cost_split(cost, size)
    owned = [range(cuts[r], cuts[r + 1]) for r in range(size)]
    built_count = {}
    partial = []
    n_tasks = 0
    for r in range(size):
        p = build(tasks, npf, glob_vir, rng_vals, owned[r])
        n_tasks += sum(1 for sp in owned[r] if tasks[sp])
        for key in p:
            built_count[key] = built_count.get(key, 0) + 1
        partial.append(p)
    assert all(c == 1 for c in built_count.values()), "a strip piece built twice"
    assert set(built_count) == set(serial), "pieces differ from serial"
    assert n_tasks == serial_tasks, "summed tasks != serial"

    def piece(s, r, i, sp):
        """Block s sends r: rows of shell sp, r's local columns of strip i."""
        cols = [glob_vir[i].index(a) for a in loc[r][1][i]]
        return partial[s][(i, sp)][:, cols]

    def msg_elems(s, r, i):
        return sum(npf[sp] * len(loc[r][1][i]) for sp in owned[s] if sp in loc[r][0][i])

    # 2. rounds over contiguous occupied ranges, the same on every rank
    rounds, lo, acc = [], 0, np.zeros((size, size))
    for i in range(no):
        add = np.array([[msg_elems(s, r, i) for r in range(size)] for s in range(size)])
        if (
            lo < i
            and max((acc + add).sum(1).max(), (acc + add).sum(0).max()) > cap_elems
        ):
            rounds.append((lo, i))
            lo, acc = i, np.zeros((size, size))
        acc += add
    rounds.append((lo, no))

    held = [dict() for _ in range(size)]
    bytes_moved = 0
    for i0, i1 in rounds:
        # pack (every sender, every receiver), then "exchange", then unpack
        sends = [[[] for _ in range(size)] for _ in range(size)]
        for s in range(size):
            for r in range(size):
                for i in range(i0, i1):
                    for sp in owned[s]:
                        if sp in loc[r][0][i]:
                            sends[s][r].append(piece(s, r, i, sp).ravel())
        for r in range(size):
            for s in range(size):
                flat = np.concatenate(sends[s][r]) if sends[s][r] else np.zeros(0)
                if s != r:
                    bytes_moved += 8 * flat.size
                at = 0
                for i in range(i0, i1):
                    ncol = len(loc[r][1][i])
                    for sp in owned[s]:
                        if sp in loc[r][0][i]:
                            blk = flat[at : at + npf[sp] * ncol].reshape(npf[sp], ncol)
                            at += npf[sp] * ncol
                            held[r][(i, sp)] = blk
                assert at == flat.size, "layout mismatch"

    # 3. every rank's strips == serial strips on its rows / columns, bit for bit
    for r in range(size):
        aux_r, vir_r = loc[r]
        for i in range(no):
            for sp in aux_r[i]:
                cols = [glob_vir[i].index(a) for a in vir_r[i]]
                want = serial[(i, sp)][:, cols]
                assert np.array_equal(held[r][(i, sp)], want), (r, i, sp)
            assert {sp for (k, sp) in held[r] if k == i} == set(aux_r[i])
    return len(rounds), bytes_moved


def c20_table():
    """Measured C20 / 6-31G / cc-pVDZ-RI, eps 1e-4 (mpi_lmp2_bench, today's code)."""
    serial_triples = 3_461_944
    t_eri3_1x6 = 1.19  # s, 6 threads, one process: ~7.1 thread-s for the serial build
    rows = {
        2: ([115.2, 100.5], [3461944, 3257858], [1.95, 1.61]),
        3: ([102.7, 98.0, 84.9], [3461626, 3461944, 3087220], [2.56, 2.52, 2.13]),
        6: (
            [88.9, 68.5, 89.7, 78.9, 74.7, 56.7],
            [3454396, 3461626, 3461944, 3257858, 3087220, 2543764],
            [4.27, 3.77, 4.32, 3.93, 3.71, 2.98],
        ),
    }
    print("C20 cost table (shipping must cost less than recomputing):")
    print(
        "ranks | strip MiB held (sum) | upper bound shipped MiB (sum, max/rank) | triples saved | "
        "slowest t_eri3 today | ideal t_eri3 (1/size of serial thread-s) | ship @1 GB/s per rank"
    )
    for size, (mb, tri, te) in rows.items():
        threads = 6 // size
        shipped_max = max(mb) * (
            1 - 1 / size
        )  # receiver holds; ~1/size of its rows are its own
        saved = sum(tri) - serial_triples
        ideal = t_eri3_1x6 * 6 / threads / size
        print(
            f"{size} | {sum(mb):.0f} | {sum(mb) * (1 - 1 / size):.0f}, {shipped_max:.0f} | "
            f"{saved / 1e6:.1f}M ({sum(tri) / serial_triples:.2f}x -> 1.00x) | {max(te):.2f} s | "
            f"{ideal:.2f} s | {shipped_max / 1024:.2f} s"
        )


if __name__ == "__main__":
    model = chain()
    for size in (1, 2, 3, 4, 6):
        for cap in (10**9, 2000):
            n_rounds, moved = distributed(size, model, cap)
            print(
                f"size {size} cap {cap}: OK (pieces once, tasks == serial, strips bit-identical), "
                f"rounds {n_rounds}, bytes moved {moved}"
            )
    c20_table()
