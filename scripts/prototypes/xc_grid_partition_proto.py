#!/usr/bin/env python3
"""Prototype: how to split the screened XC grid's batches over MPI ranks.

Input: the per-batch CSV `dump_batch_costs` writes (ferric-dft xc_batch tests,
`#[ignore]`d): for every spatial batch of a real grid, in the bisection's leaf
order, its point count `nb`, the function count passing the radius prefilter
`npre` (known before any AO evaluation), the exactly screened count `nact`,
and the measured serial seconds of each per-Fock-build piece: AO evaluation
`t_ao` (paid per build only when the AO blocks are recomputed), density GEMM
+ reductions `t_dens`, the PBE kernel `t_xc`, potential GEMM + scatter
`t_pot`.

The "true" cost of a batch is the measured time of one Fock build:
`t_dens + t_xc + t_pot` (resident AO blocks, the production default when they
fit) or that plus `t_ao` (recompute). Candidate proxies use only what every
rank can compute without evaluating an AO: `nb` and `npre`.

Schemes, each a map batch -> rank, scored by the imbalance
`max_r(cost_r) / mean_r(cost_r)` of the TRUE cost at 2, 3 and 6 ranks:

* `contig-count`  contiguous ranges of equal batch count (cost-blind);
* `round-robin`   batch i -> rank i mod R (what `ParallelContext::stripe` does);
* `contig-<p>`    contiguous ranges of near-equal summed PROXY p (nearest
                  prefix boundary);
* `lpt-<p>`       greedy longest-processing-time on proxy p (not contiguous;
                  what Rust's `ranks::balanced_owners` does, with c = 16);
* `greedy-<p>`    batches dealt in leaf order to the least-loaded rank by
                  proxy p (interleaved like round-robin, proxy-corrected).

Contiguous ranges of the leaf order are bisection subtrees, i.e. spatially
compact regions; round-robin and LPT scatter a rank's batches over the
molecule. The proxy family is `nb * npre * (npre + c)`: the GEMMs scale as
`nb * nact**2`, the per-point work (libxc, row reductions) as `nb`. The script
fits `c` (least squares of the true cost on `nb*npre**2` and `nb*npre`) and
reports the imbalance for the fitted and a few fixed values.

Usage: xc_grid_partition_proto.py COSTS.csv [COSTS2.csv ...]
"""

from __future__ import annotations

import csv
import sys

import numpy as np


def load(path: str) -> dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def contiguous(costs: np.ndarray, parts: int) -> np.ndarray:
    """Rank of each item: the nearest-prefix contiguous split."""
    n = len(costs)
    prefix = np.concatenate([[0.0], np.cumsum(np.maximum(costs, 0.0))])
    total = prefix[-1]
    bounds = [0]
    i = 0
    for k in range(1, parts):
        target = total * k / parts
        while i < n and prefix[i + 1] <= target:
            i += 1
        pick = i + 1 if i < n and prefix[i + 1] - target < target - prefix[i] else i
        bounds.append(max(pick, bounds[-1]))
    bounds.append(n)
    owner = np.empty(n, dtype=int)
    for r in range(parts):
        owner[bounds[r] : bounds[r + 1]] = r
    return owner


def lpt(costs: np.ndarray, parts: int) -> np.ndarray:
    load_ = np.zeros(parts)
    owner = np.empty(len(costs), dtype=int)
    for i in np.argsort(-costs, kind="stable"):
        r = int(np.argmin(load_))
        owner[i] = r
        load_[r] += costs[i]
    return owner


def greedy_in_order(costs: np.ndarray, parts: int) -> np.ndarray:
    """Deal the batches in leaf order, each to the rank with the least
    accumulated proxy so far (ties to the lowest rank): interleaved like
    round-robin, but corrected by the proxy."""
    load_ = np.zeros(parts)
    owner = np.empty(len(costs), dtype=int)
    for i, c in enumerate(costs):
        r = int(np.argmin(load_))
        owner[i] = r
        load_[r] += c
    return owner


def proxy(nb: np.ndarray, npre: np.ndarray, c: float) -> np.ndarray:
    """The proxy family `nb * npre * (npre + c) + nb`."""
    return nb * npre * (npre + c) + nb


def fitted_c(nb: np.ndarray, npre: np.ndarray, resident: np.ndarray) -> float | None:
    """The least-squares `c` of `resident ~ a nb npre**2 + b nb npre`
    (`c = b / a`, rounded to 0.1), or None when the fit cannot weigh a
    schedule: a leading coefficient `a` that is not positive (the GEMM term
    must grow with `npre`), or a weight that is not finite and nonnegative
    (`contiguous` would clip it to zero and `lpt` chase the most negative
    load, either putting every batch on one rank)."""
    a = np.stack([nb * npre**2, nb * npre], axis=1)
    coef, *_ = np.linalg.lstsq(a, resident, rcond=None)
    if not (np.isfinite(coef).all() and coef[0] > 0.0):
        return None
    c = round(float(coef[1] / coef[0]), 1)
    w = proxy(nb, npre, c)
    if not (np.isfinite(w).all() and (w >= 0.0).all()):
        return None
    return c


def imbalance(true: np.ndarray, owner: np.ndarray, parts: int) -> float:
    per = np.bincount(owner, weights=true, minlength=parts)
    return float(per.max() / per.mean())


def main(paths: list[str]) -> None:
    for path in paths:
        d = load(path)
        nb, npre, nact = d["nb"], d["npre"], d["nact"]
        resident = d["t_dens"] + d["t_xc"] + d["t_pot"]
        recompute = resident + d["t_ao"]
        a = np.stack([nb * npre**2, nb * npre], axis=1)
        coef, *_ = np.linalg.lstsq(a, resident, rcond=None)
        rel = np.abs(a @ coef - resident).sum() / resident.sum()
        c_fit = fitted_c(nb, npre, resident)
        print(f"== {path}: {len(nb)} batches, {int(nb.sum())} points")
        print(
            f"   mean nact/npre = {nact.sum() / npre.sum():.3f}; "
            f"resident build {resident.sum():.3f} s serial "
            f"(ao {d['t_ao'].sum():.3f}, dens {d['t_dens'].sum():.3f}, "
            f"xc {d['t_xc'].sum():.3f}, pot {d['t_pot'].sum():.3f})"
        )
        if c_fit is None:
            print(
                f"   fit resident ~ nb*npre*(npre + c): unavailable (coefficients "
                f"{coef[0]:.3e}, {coef[1]:.3e} give no nonnegative weights); "
                f"only the fixed c are scored"
            )
        else:
            print(
                f"   fit resident ~ nb*npre*(npre + c): c = {c_fit:.1f} "
                f"(sum |residual| / sum = {rel:.3f})"
            )
        cs = (0.0, 16.0) if c_fit is None else (0.0, 16.0, c_fit)
        n = len(nb)
        idx = np.arange(n)
        schemes: dict[str, callable] = {
            "contig-count": lambda p: contiguous(np.ones(n), p),
            "round-robin": lambda p: idx % p,
            "contig-nb": lambda p: contiguous(nb, p),
            "contig-nb*npre": lambda p: contiguous(nb * npre, p),
        }
        for c in cs:
            w = proxy(nb, npre, c)
            schemes[f"contig-npre(c={c:g})"] = lambda p, w=w: contiguous(w, p)
        schemes["contig-oracle"] = lambda p: contiguous(resident, p)
        for c in cs:
            w = proxy(nb, npre, c)
            schemes[f"lpt-npre(c={c:g})"] = lambda p, w=w: lpt(w, p)
        w16 = proxy(nb, npre, 16.0)
        schemes["greedy-npre(c=16)"] = lambda p: greedy_in_order(w16, p)
        schemes["greedy-nb"] = lambda p: greedy_in_order(nb, p)
        print(
            f"   {'scheme':<22} {'resident 2/3/6 ranks':>24}   {'recompute 2/3/6 ranks':>24}"
        )
        for name, f in schemes.items():
            res = [imbalance(resident, f(p), p) for p in (2, 3, 6)]
            rec = [imbalance(recompute, f(p), p) for p in (2, 3, 6)]
            print(
                f"   {name:<22} {' '.join(f'{x:7.3f}' for x in res):>24}   "
                f"{' '.join(f'{x:7.3f}' for x in rec):>24}"
            )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
