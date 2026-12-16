"""Stochastic long-range exchange ENERGY with and without a deterministic control variate.

E_LR = -1/4 tr(D K_erf(D)) = -sum_ij (ij|ij)_erf, D = 2 C C^T (closed shell, c_LR = 1).
The fitted tensor B^P_ij ((ij|kl) ~ sum_P B^P_ij B^P_kl, erf metric) is formed once
here as a SHORTCUT for measuring variances; the cost model (README / cost.py) counts
what each draw would cost contracted from AO 3-index integrals (P|mn), never forming
B^P_ij for all occupied orbitals (that IS the deterministic fit).

Estimators (one "draw"; the standard error with Ns draws is sigma_1 / sqrt(Ns)):
  orb1   one random occupied vector z = C eta (Rademacher eta):
         X = -sum_{P,i} (sum_j B^P_ij eta_j)^2      E[X] = E_fit      ~ naux n^2 per vector
  orb2   two independent vectors:  X = -sum_P (eta^T B^P eta')^2       ~ naux n^2 per pair
  sri    stochastic RI, Rademacher xi over the aux index:  X = -|sum_P xi_P B^P|_F^2
  probeK orb1 on Boys orbitals split into K colour classes by position along the chain
         (rank mod K), random signs inside a class; one draw = K vectors.
  CV     X = E_cheap + X_fine(eta) - X_cheap(eta), the SAME eta, E_cheap deterministic;
         fine = full def2-universal-jkfit or its exponent<=1 trim (c1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from setup import CACHE

RNG_SEED = 20261216
TAGS = ("full", "c1", "c06", "c045", "c03", "c01")
CHEAP = ("c06", "c045", "c03", "c01")


def load(n: int, basis: str):
    b = np.load(CACHE / f"C{n}_base.npz")
    nocc = int(round(np.trace(b["d"] @ b["s"]))) // 2
    c = b["c"][:, :nocc]
    u = c.T @ b["s"] @ b["c_loc"] if basis == "loc" else np.eye(nocc)
    bij = {}
    for tag in TAGS:
        f = CACHE / f"C{n}_B_{tag}.npy"
        if not f.exists():
            continue
        bm = np.load(f, mmap_mode="r")
        x = np.empty((bm.shape[0], nocc, nocc))
        for p0 in range(0, bm.shape[0], 256):
            blk = np.einsum("pmi,mj->pij", bm[p0 : p0 + 256], c, optimize=True)
            x[p0 : p0 + 256] = u.T @ blk @ u
        bij[tag] = x
    return b, bij, c @ u


def colours(b, c_orb, k: int) -> np.ndarray:
    """Colour class per orbital: rank of its Mulliken AO-index centroid mod k.
    ferric orders AOs by atom and the alkane xyz files list atoms along the chain,
    so the AO-index centroid is a position along the chain."""
    w = c_orb * (b["s"] @ c_orb)
    centre = (w * np.arange(w.shape[0])[:, None]).sum(0) / w.sum(0)
    order = np.argsort(centre)
    col = np.empty(len(order), dtype=int)
    col[order] = np.arange(len(order)) % k
    return col


def draws_orb1(bij, eta):  # eta (ns, nocc) -> (ns,)
    v = np.einsum("pij,sj->spi", bij, eta, optimize=True)
    return -np.einsum("spi,spi->s", v, v)


def draws_orb2(bij, eta, eta2):
    v = np.einsum("pij,sj->spi", bij, eta2, optimize=True)
    w = np.einsum("spi,si->sp", v, eta)
    return -np.einsum("sp,sp->s", w, w)


def draws_sri(bij, xi):
    m = np.einsum("sp,pij->sij", xi, bij, optimize=True)
    return -np.einsum("sij,sij->s", m, m)


def draws_probe(bij, eta, col, k):
    out = np.zeros(eta.shape[0])
    for c in range(k):
        out += draws_orb1(bij, eta * (col == c))
    return out


def batched(fn, ns, batch, *arrs):
    return np.concatenate([fn(*[a[s : s + batch] for a in arrs]) for s in range(0, ns, batch)])


def summarize(name, x, vec, det_fine, m=8):
    sig = float(np.std(x, ddof=1))
    tr = x[: (len(x) // m) * m].reshape(-1, m).mean(1)
    return dict(
        vec=vec, draws=len(x), sigma1=sig, bias=float(np.mean(x) - det_fine),
        sem=sig / np.sqrt(len(x)), trial_sd_8=float(np.std(tr, ddof=1)), n_trials=len(tr),
        vec_10uEh=vec * max(1.0, (sig / 10e-6) ** 2), vec_1uEh=vec * max(1.0, (sig / 1e-6) ** 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--basis", choices=["can", "loc"], default="loc")
    ap.add_argument("--ns", type=int, default=1024)
    ap.add_argument("--probe", type=int, nargs="*", default=[2, 4, 8])
    ap.add_argument("--raw", action="store_true", help="also orb2/sri without CV")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    b, bij, c_orb = load(args.n, args.basis)
    nocc = c_orb.shape[1]
    e_exact = float(b["e_lr"])
    det = {t: -float(np.einsum("pij,pij->", x, x)) for t, x in bij.items()}
    naux = {t: int(x.shape[0]) for t, x in bij.items()}
    print(f"C{args.n} {args.basis} nocc={nocc} E_exact={e_exact:.8f}")
    for t, e in det.items():
        print(f"  deterministic DF {t:>4} naux={naux[t]:>5}: err {1e6*(e-e_exact):12.3f} uEh")
    rng = np.random.default_rng(RNG_SEED)
    ns = args.ns
    bt = max(1, int(2e7 // bij["full"].size * 8))
    eta = rng.choice([-1.0, 1.0], size=(ns, nocc))
    rows = {}
    x = {t: batched(lambda e, t=t: draws_orb1(bij[t], e), ns, bt, eta) for t in bij}
    rows["orb1"] = (x["full"], 1, "full")
    for fine in ("full", "c1"):
        for ch in CHEAP:
            if ch in bij:
                rows[f"orb1 {fine}-{ch}"] = (det[ch] + x[fine] - x[ch], 1, fine)
    if args.raw:
        eta2 = rng.choice([-1.0, 1.0], size=(ns, nocc))
        y = {t: batched(lambda e, f, t=t: draws_orb2(bij[t], e, f), ns, bt, eta, eta2)
             for t in ("full", "c03")}
        rows["orb2"] = (y["full"], 2, "full")
        rows["orb2 full-c03"] = (det["c03"] + y["full"] - y["c03"], 2, "full")
        nsr = min(ns, 256)
        xi = rng.choice([-1.0, 1.0], size=(nsr, naux["full"]))
        rows["sri"] = (batched(lambda q: draws_sri(bij["full"], q), nsr, 1, xi), 1, "full")
    if args.basis == "loc":
        for k in args.probe:
            col = colours(b, c_orb, k)
            nsp = max(128, ns // k)
            p = {t: batched(lambda e, t=t: draws_probe(bij[t], e, col, k), nsp, bt, eta[:nsp])
                 for t in ("full", "c1", "c06", "c03")}
            rows[f"probe{k}"] = (p["full"], k, "full")
            for fine in ("full", "c1"):
                for ch in ("c06", "c03"):
                    rows[f"probe{k} {fine}-{ch}"] = (det[ch] + p[fine] - p[ch], k, fine)
    print(f"{'estimator':>18} {'vec':>4} {'draws':>6} {'bias':>8} {'+-':>6} {'sigma1':>10}"
          f" {'vec@10':>9} {'vec@1':>10}   (uEh; vec@X = vectors for X uEh std error)")
    out = {}
    for name, (xs, vec, fine) in rows.items():
        r = summarize(name, xs, vec, det[fine])
        out[name] = r
        print(f"{name:>18} {vec:>4} {r['draws']:>6} {1e6*r['bias']:>8.2f} {1e6*r['sem']:>6.2f}"
              f" {1e6*r['sigma1']:>10.3f} {r['vec_10uEh']:>9.0f} {r['vec_1uEh']:>10.0f}"
              f"   8-draw trials: sd {1e6*r['trial_sd_8']:.3f} (pred {1e6*r['sigma1']/8**.5:.3f})")
    if args.out:
        res = dict(n=args.n, basis=args.basis, nocc=nocc, nao=int(b["s"].shape[0]),
                   natoms=None, e_exact=e_exact, det=det, naux=naux, rows=out)
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
