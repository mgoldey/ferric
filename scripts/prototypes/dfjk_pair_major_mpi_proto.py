#!/usr/bin/env python3
"""Prototype: the pair-major RI-JK tensor (crates/ferric-scf/src/df_pair.rs) distributed over MPI ranks.

The single-rank tensor is `B_mu[P, nu in sig(mu)]` (P fastest), filled for nu <= mu, dressed in
place by one TRMM per mu with the Cholesky L^-1, then mirrored to nu > mu. This mock checks the
partition chosen for several ranks, with a fake rank loop standing in for MPI:

  1. FILL + DRESS over the ORBITAL index. Rank r owns a contiguous, cost-balanced range of shells
     (weight: the lower partners of their functions, which is what the fill and the TRMM both
     cost). It fills and dresses only those columns, for every P. No communication: the TRMM of
     one mu reads only that mu's block, so every dressed column is BIT-IDENTICAL to the serial one.
  2. ONE redistribution at set-up. Rank r receives, from every rank, the rows P in its aux band
     [p0, p1) of the dressed lower columns, and mirrors nu > mu locally (both halves of a mirrored
     pair are now on the same rank). Each rank then holds the band rows of the serial tensor, bit
     for bit.
  3. J and K per SCF iteration are band-local, as in the serial kernels with naux -> the band:
       g_P = sum_{mu nu} B[P, mu nu] D[mu nu]   for P in the band (complete: every mu is local)
       J_r = sum_{P in band} B_P g_P,  K_r = sum_{P in band} (B_P C)(B_P C)^T,
     then one all-reduce of J and one of K (n^2 each). The sums over P are split across ranks, so
     J and K differ from the serial ones by reassociation only; the bound is checked below.

`analysis()` prints FLOPs, memory and bytes moved per rank for the three partitions considered.

    python3 scripts/prototypes/dfjk_pair_major_mpi_proto.py
"""

from __future__ import annotations

import numpy as np

EPS = np.finfo(float).eps


# --------------------------------------------------------------------------- serial pair-major


def make_system(rng, nsh=14, naux=61, nocc=5, drop=0.35):
    """Random shells, a symmetric shell-pair mask, a raw tensor symmetric in (mu, nu) and zero on
    dropped pairs, an SPD metric and an occupied factor."""
    dims = rng.choice([1, 3, 5], size=nsh)
    offs = np.concatenate([[0], np.cumsum(dims)[:-1]])
    n = int(dims.sum())
    keep_sh = rng.random((nsh, nsh)) > drop
    keep_sh = keep_sh | keep_sh.T
    np.fill_diagonal(keep_sh, True)
    keep = np.zeros((n, n), dtype=bool)
    for a in range(nsh):
        for b in range(nsh):
            keep[offs[a] : offs[a] + dims[a], offs[b] : offs[b] + dims[b]] = keep_sh[
                a, b
            ]
    raw = rng.standard_normal((naux, n, n))
    raw = 0.5 * (raw + raw.transpose(0, 2, 1))
    raw[:, ~keep] = 0.0
    x = rng.standard_normal((naux, naux))
    v = x @ x.T + naux * np.eye(naux)
    linv = np.linalg.inv(np.linalg.cholesky(v))
    c = rng.standard_normal((n, nocc))
    sig = [np.flatnonzero(keep[mu]) for mu in range(n)]
    return dict(dims=dims, offs=offs, n=n, raw=raw, linv=linv, c=c, sig=sig)


def n_lower(sig, mu):
    return int(np.searchsorted(sig[mu], mu, side="right"))


def dress_column_block(linv, raw, mu, sig):
    """The TRMM of one mu: L^-1 times the (naux, n_lower) block. One call per mu, same shape on
    every route, which is what makes the dressed columns route-independent."""
    nl = n_lower(sig, mu)
    return linv @ raw[:, mu, sig[mu][:nl]]


def serial_tensor(s):
    """blocks[mu] = (naux, |sig(mu)|) dressed block, lower columns dressed, upper mirrored."""
    n, sig = s["n"], s["sig"]
    lower = [dress_column_block(s["linv"], s["raw"], mu, sig) for mu in range(n)]
    return mirror(lower, sig, n)


def mirror(lower, sig, n):
    blocks = []
    for mu in range(n):
        nl = n_lower(sig, mu)
        cols = [lower[mu][:, k] for k in range(nl)]
        for nu in sig[mu][nl:]:
            pos = int(np.searchsorted(sig[nu], mu))
            cols.append(lower[nu][:, pos])
        blocks.append(
            np.stack(cols, axis=1) if cols else np.zeros((lower[mu].shape[0], 0))
        )
    return blocks


def build_j(blocks, sig, d):
    n, w = len(blocks), blocks[0].shape[0]
    g = np.zeros(w)
    for mu in range(n):
        nl = n_lower(sig, mu)
        wts = np.array(
            [d[mu, nu] if nu == mu else d[mu, nu] + d[nu, mu] for nu in sig[mu][:nl]]
        )
        g += blocks[mu][:, :nl] @ wts
    j = np.zeros((n, n))
    for mu in range(n):
        j[mu, sig[mu]] = blocks[mu].T @ g
    return j


def build_k(blocks, sig, c):
    n, w = len(blocks), blocks[0].shape[0]
    t = np.zeros((n, w, c.shape[1]))
    for mu in range(n):
        t[mu] = blocks[mu] @ c[sig[mu]]
    t = t.reshape(n, -1)
    return t @ t.T


# --------------------------------------------------------------------------- distributed


def shell_partition(s, size):
    """Contiguous shell ranges, cut where the cumulative lower-partner weight crosses r W / size.
    Deterministic from the layout alone, so every rank computes the same ranges."""
    dims, offs, sig = s["dims"], s["offs"], s["sig"]
    wt = np.array(
        [
            sum(n_lower(sig, offs[a] + i) for i in range(dims[a]))
            for a in range(len(dims))
        ],
        float,
    )
    cum = np.cumsum(wt)
    total = cum[-1]
    cuts = [0]
    for r in range(1, size):
        cuts.append(
            max(cuts[-1], int(np.searchsorted(cum, r * total / size, side="left")) + 1)
        )
    cuts.append(len(dims))
    cuts = [min(x, len(dims)) for x in cuts]
    return [(cuts[r], cuts[r + 1]) for r in range(size)]


def aux_band(n, rank, size):
    base, rem = divmod(n, size)
    p0 = rank * base + min(rank, rem)
    return p0, p0 + base + (1 if rank < rem else 0)


def distributed(s, size, d):
    n, sig, naux = s["n"], s["sig"], s["raw"].shape[0]
    dims, offs = s["dims"], s["offs"]
    parts = shell_partition(s, size)
    # Stage 1: each rank fills and dresses its own mu columns (full naux).
    local = []
    for s_lo, s_hi in parts:
        m_lo = offs[s_lo] if s_lo < len(dims) else n
        m_hi = offs[s_hi] if s_hi < len(dims) else n
        local.append(
            {
                mu: dress_column_block(s["linv"], s["raw"], mu, sig)
                for mu in range(m_lo, m_hi)
            }
        )
    covered = sorted(mu for loc in local for mu in loc)
    assert covered == list(range(n)), "the shell ranges must cover every function once"
    # Stage 2: rank r gathers band rows of every lower column (in mu order = source-rank order),
    # then mirrors locally.
    j_sum, k_sum, bytes_moved = np.zeros((n, n)), np.zeros((n, n)), 0
    bands = []
    for r in range(size):
        p0, p1 = aux_band(naux, r, size)
        lower_band = [None] * n
        for src, loc in enumerate(local):
            for mu, blk in loc.items():
                lower_band[mu] = blk[p0:p1].copy()
                if src != r:
                    bytes_moved += lower_band[mu].size * 8
        bands.append(mirror(lower_band, sig, n))
    # Stage 3: band-local J/K, then the all-reduce (a sum in rank order here).
    for r in range(size):
        j_sum += build_j(bands[r], sig, d)
        k_sum += build_k(bands[r], sig, s["c"])
    return bands, j_sum, k_sum, bytes_moved, parts


def abs_bounds(blocks, sig, d, c):
    """Reference |B| |g| and (|B||C|)(|B||C|)^T: the scale of a reassociation error."""
    ab = [np.abs(b) for b in blocks]
    n, w = len(blocks), blocks[0].shape[0]
    g = np.zeros(w)
    for mu in range(n):
        nl = n_lower(sig, mu)
        wts = np.array([abs(d[mu, nu]) * (1 if nu == mu else 2) for nu in sig[mu][:nl]])
        g += ab[mu][:, :nl] @ wts
    ja = np.zeros((n, n))
    for mu in range(n):
        ja[mu, sig[mu]] = ab[mu].T @ g
    ka = build_k(ab, sig, np.abs(c))
    return ja, ka


def check(seed=0, sizes=(1, 2, 3, 4, 5)):
    rng = np.random.default_rng(seed)
    s = make_system(rng)
    n = s["n"]
    d = s["c"] @ s["c"].T
    ser = serial_tensor(s)
    j_ser, k_ser = build_j(ser, s["sig"], d), build_k(ser, s["sig"], s["c"])
    ja, ka = abs_bounds(ser, s["sig"], d, s["c"])
    naux, nocc = s["raw"].shape[0], s["c"].shape[1]
    nsig = max(len(x) for x in s["sig"])
    # Two summation orders of one element differ by at most 2 gamma_N sum|terms| (Higham 3.1):
    # J: g over the lower pairs then a dot over P; K: the half transform over sig, then P * i.
    gam = lambda m: m * EPS / (1 - m * EPS)  # noqa: E731
    bj = 2 * gam(n * n + naux) * ja
    bk = 2 * gam(nsig + naux * nocc) * ka
    print(
        f"system: nao={n} naux={naux} nocc={nocc} stored={sum(len(x) for x in s['sig'])}/{n * n}"
    )
    for size in sizes:
        bands, j, k, moved, parts = distributed(s, size, d)
        for r in range(size):
            p0, p1 = aux_band(naux, r, size)
            for mu in range(n):
                assert np.array_equal(bands[r][mu], ser[mu][p0:p1]), (
                    "band rows must be bit-identical"
                )
        ej, ek = np.abs(j - j_ser), np.abs(k - k_ser)
        assert np.all(ej <= bj), (
            f"J off by more than the reassociation bound at size {size}"
        )
        assert np.all(ek <= bk), (
            f"K off by more than the reassociation bound at size {size}"
        )
        exact = size == 1 and np.array_equal(j, j_ser) and np.array_equal(k, k_ser)
        print(
            f"  ranks={size}: shells/rank={[b - a for a, b in parts]} tensor bitwise=yes "
            f"max|dJ|={ej.max():.1e} (bound {bj.max():.1e}) max|dK|={ek.max():.1e} "
            f"(bound {bk.max():.1e}) set-up bytes moved={moved}{' J,K bitwise' if exact else ''}"
        )


# --------------------------------------------------------------------------- cost analysis


def analysis():
    """Per rank, per SCF iteration unless marked set-up. f = stored fraction of nao^2."""
    gb = 1e9
    print(
        "\nPartition costs (per rank). T = f nao^2 naux 8 B, H = nao naux nocc 8 B (half-transformed)."
    )
    hdr = f"{'nao':>4} {'naux':>5} {'nocc':>4} {'R':>2} | {'T/R GB':>7} {'H GB':>6} | "
    hdr += f"{'opt1 comm/it':>12} {'opt2 comm/it':>12} {'opt3 setup':>10} {'opt3 comm/it':>12} | {'K GF/R':>7}"
    print(hdr)
    for nao, naux, nocc, f in [
        (300, 1500, 50, 0.8),
        (450, 2200, 75, 0.7),
        (600, 3000, 100, 0.6),
    ]:
        for size in (2, 3, 6):
            t = f * nao * nao * naux * 8
            h = nao * naux * nocc * 8
            # 1: mu-distributed T; K[mu, :] = T_mu T^T needs all of T on every rank: all-gather H.
            o1 = h * (size - 1) / size
            # 2: mu-distributed T, all-to-all to a (P, i) slice, DSYRK on the slice, reduce K.
            o2 = h * (size - 1) / size / size + nao * nao * 8
            # 3: mu-distributed fill + dress, ONE all-to-all of the lower half of T to aux bands,
            #    then per iteration only the J and K all-reduces (2 n^2).
            o3s = 0.5 * t * (size - 1) / size / size
            o3 = 2 * nao * nao * 8
            kfl = (
                (2 * f * nao * nao * naux * nocc + nao * nao * naux * nocc) / size / 1e9
            )
            print(
                f"{nao:>4} {naux:>5} {nocc:>4} {size:>2} | {t / size / gb:>7.2f} {h / gb:>6.2f} | "
                f"{o1 / gb:>10.2f}GB {o2 / gb:>10.2f}GB {o3s / gb:>8.2f}GB {o3 / 1e6:>10.1f}MB | {kfl:>7.1f}"
            )


if __name__ == "__main__":
    for seed in range(3):
        check(seed)
    analysis()
