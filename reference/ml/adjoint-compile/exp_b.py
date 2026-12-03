"""(b) DF auxiliary compression at fixed |dE|: Frobenius SVD vs NAF vs adjoint-weighted.

    python exp_b.py MOL METHOD [STEP]    METHOD in mp2 | mp3 | ccd

One common reduced auxiliary space Q (naux x k, orthonormal columns) is applied to every
block, B_pq^P -> sum_Q (Q Q^T)_PR B_pq^R. Orderings of the eigen-directions of a naux x naux matrix:
  frob  : G   = sum_blocks B_blk B_blk^T            (SVD of all blocks, Frobenius optimal)
  naf   : W   = sum_ia B_ia^P B_ia^Q                (the brief's NAF; only the ov block)
  naf_d : W_d = sum_ia B_ia^P B_ia^Q / (e_a - e_i)  (NAF with an MP2-denominator weight)
  adj   : M   = sum_blocks sym(B_blk Bbar_blk^T), ranked by |eigenvalue|   (first-order
          adjoint-weighted: removing direction u changes E by -u^T M u to first order)
  adjmid: the same with Bbar evaluated at the 'frob' truncation at rank kmid (second pass)
For MP2 frob == naf by construction (only the ov block exists), reported as a check.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from cases import Case

TOLS = (1e-6, 1e-5, 1e-4)


def blocks_mat(case, which=None):
    ns = which or case.names
    return [(n, case.base[case.bidx[n]].reshape(case.naux, -1)) for n in ns]


def order_eig(M, by_abs=False):
    w, U = np.linalg.eigh(0.5 * (M + M.T))
    idx = np.argsort(-np.abs(w) if by_abs else -w)
    return w[idx], U[:, idx]


def bases(case, bbar=None, eps_w=None):
    P = case.naux
    out = {}
    G = sum(b @ b.T for _, b in blocks_mat(case))
    out["frob"] = order_eig(G)
    ov = case.base[case.bidx["Bov"]]
    W = ov.reshape(P, -1) @ ov.reshape(P, -1).T
    out["naf"] = order_eig(W)
    # MP2-denominator weighted: only for the ov block
    eo = case.eps[: case.no]
    ev = case.eps[case.no :]
    dl = ev[None, :] - eo[:, None]  # (no, nv)
    Bw = ov / np.sqrt(dl)[None]
    out["naf_d"] = order_eig(Bw.reshape(P, -1) @ Bw.reshape(P, -1).T)
    if bbar is not None:
        M = sum(b @ bbar[n].reshape(P, -1).T for n, b in blocks_mat(case))
        out["adj"] = order_eig(M, by_abs=True)
    return out


def direction_contribs(case, U, bbar, second_order=True, oracle=False):
    """Contribution of removing each eigen-direction u_p of U ALONE (B -> B - u u^T B):
    adjoint prediction (first order, plus 1/2 d^T H d by jvp-of-vjp when explicit) and,
    optionally, the exact energy change (oracle, no adjoint)."""
    P = case.naux
    pred, exact = np.zeros(P), np.zeros(P)
    for p in range(P):
        u = U[:, p]
        dd = {
            n: -np.einsum("P,Q,Qxy->Pxy", u, u, case.base[i])
            for n, i in case.bidx.items()
        }
        first = sum(float((bbar[n] * dd[n]).sum()) for n in dd)
        sec = 0.0
        if second_order and case.method in ("mp2", "mp3"):
            sec = 0.5 * case.m.hessian_form(case.base, None, {n: dd[n] for n in dd})
        pred[p] = first + sec
        if oracle:
            b = list(case.base)
            for n, i in case.bidx.items():
                b[i] = b[i] + dd[n]
            exact[p] = case.energy(b) - case.e0
    return pred, exact


def scan(case, U, ks):
    errs = []
    for k in ks:
        Q = U[:, :k]
        errs.append(case.energy(case.project(Q)) - case.e0)
    return np.array(errs)


def k_at(ks, errs, tol):
    """smallest k such that |err| <= tol for this k and every larger k scanned."""
    ok = np.abs(errs) <= tol
    best = None
    for i in range(len(ks) - 1, -1, -1):
        if ok[i]:
            best = ks[i]
        else:
            break
    return best


def main():
    mol, meth = sys.argv[1], sys.argv[2]
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    case = Case(mol, meth)
    t0 = time.time()
    case.e0, bbar = case.adjoints()
    P = case.naux
    ks = list(range(step, P + 1, step))
    if P not in ks:
        ks.append(P)
    B = bases(case, bbar)
    # adjmid: Bbar at the frob truncation of rank kmid (self-consistent second pass)
    res = {}
    for name, (w, U) in B.items():
        errs = scan(case, U, ks)
        res[name] = dict(
            errs=errs.tolist(), **{f"k_{t:g}": k_at(ks, errs, t) for t in TOLS}
        )
        print(
            f"{mol} {meth} {name:6s}",
            {t: res[name][f"k_{t:g}"] for t in TOLS},
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
    # per-direction contributions in the Frobenius eigenbasis: adjoint (1st + 2nd order) vs exact
    if meth in ("mp2", "mp3") and (
        meth == "mp2" or P <= 100
    ):  # C2H4 mp3: jvp-of-vjp OOMs
        Ug = B["frob"][1]
        pred, exact = direction_contribs(case, Ug, bbar, True, oracle=True)
        for name, score in (("adj2", pred), ("oracle", exact)):
            o = np.argsort(-np.abs(score))
            errs = scan(case, Ug[:, o], ks)
            res[name] = dict(
                errs=errs.tolist(), **{f"k_{t:g}": k_at(ks, errs, t) for t in TOLS}
            )
            print(
                f"{mol} {meth} {name:6s}",
                {t: res[name][f"k_{t:g}"] for t in TOLS},
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
        res["_dir"] = dict(pred=pred.tolist(), exact=exact.tolist())
    # second pass for the adjoint ordering: adjoints at the compressed point
    for k0 in (res["adj"]["k_1e-05"] or P // 2,):
        Q = B["adj"][1][:, :k0]
        case2 = Case(mol, meth)
        case2.base = case.project(Q)
        _, bb2 = case2.adjoints()
        # use the compressed point's B and adjoint, but rank directions of the FULL B against it
        Mmid = sum(b @ bb2[n].reshape(P, -1).T for n, b in blocks_mat(case))
        w, U = order_eig(Mmid, by_abs=True)
        errs = scan(case, U, ks)
        res["adjmid"] = dict(
            errs=errs.tolist(), k0=k0, **{f"k_{t:g}": k_at(ks, errs, t) for t in TOLS}
        )
        print(
            f"{mol} {meth} adjmid",
            {t: res["adjmid"][f"k_{t:g}"] for t in TOLS},
            flush=True,
        )
    # first-order predicted error curve for adj ordering (certificate vs realised)
    w = B["adj"][0]
    pred = [float(-w[k:].sum()) for k in ks]
    out = dict(
        mol=mol,
        method=meth,
        e0=case.e0,
        ref=case.ref,
        naux=P,
        ks=ks,
        naux_total=P,
        res=res,
        adj_pred=pred,
        seconds=time.time() - t0,
    )
    json.dump(out, open(f"results/exp_b_{mol}_{meth}.json", "w"))
    print("done", mol, meth, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
