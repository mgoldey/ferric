"""Two-sided bracket study: selected CI (PT2-contribution selection) vs FCI oracle.

usage: run_study.py SYSTEM [delta ...]      SYSTEM = h2o | n2_2.20 | n2_1.10 ...
Writes results/<SYSTEM>.json (one row per selection threshold, appended and
resumable) and cache/oracle_<SYSTEM>.npz (FCI roots, FCI ground state).
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.linalg import eigh

from fci_core import Space, integrals, lowest

HERE = os.path.dirname(os.path.abspath(__file__))
DELTAS = [3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7, 3e-8, 1e-8]
KMAX = 6
NROOT = 4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def oracle(space, name):
    f = os.path.join(HERE, "cache", f"oracle_{name}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["w"], z["v0"]
    log("oracle FCI roots ...")
    w, v = lowest(space, NROOT, tol=1e-11)
    np.savez(f, w=w, v0=v[:, 0])
    return w, v[:, 0]


def solve_restricted(space, mask, v0, tol, k=2):
    idx = np.flatnonzero(mask)
    n = len(idx)
    if n < 12:
        Hm = np.zeros((n, n))
        buf = np.zeros(space.N)
        for i in range(n):
            buf[:] = 0
            buf[idx[i]] = 1.0
            Hm[:, i] = space.sigma(buf.reshape(space.ns, space.ns)).ravel()[idx]
        w, v = eigh(0.5 * (Hm + Hm.T))
        return w[:2], v[:, :2], idx
    w, v = lowest(
        space, k, v0=None if v0 is None else v0[idx] + 1e-8, tol=tol, mask=mask
    )
    return w, v, idx


def lehmann(T, G, S, theta, rho, j):
    """Lehmann bounds for lambda_1..lambda_j from the j lowest Ritz vectors of a Krylov
    space (T = V'HV, G = (HV)'(HV), S Ritz coefficients), valid iff
    theta_j < rho <= lambda_{j+1}.  Returns ascending lower bounds or None."""
    k = len(theta)
    if not theta[j - 1] < rho:
        return None
    M = G - 2 * rho * T + rho * rho * np.eye(k)
    Sj = S[:, :j]
    B = Sj.T @ M @ Sj
    A = np.diag(rho - theta[:j])
    mu = eigh(B, A, eigvals_only=True)  # all > 0
    return np.sort(rho - mu)


def krylov(space, psi, hpsi):
    """Lanczos from psi (full-grid vector, norm 1) with full reorthogonalisation, KMAX vectors."""
    V, W = [psi], [hpsi]
    for _ in range(KMAX - 1):
        w = W[-1].copy()
        for v in V:
            w -= (v @ w) * v
        for v in V:
            w -= (v @ w) * v
        b = np.linalg.norm(w)
        v = w / b
        V.append(v)
        W.append(space.sigma(v.reshape(space.ns, space.ns)).ravel())
    V, W = np.array(V), np.array(W)
    T = V @ W.T
    T = 0.5 * (T + T.T)
    G = W @ W.T
    return T, G, V


def row_for(space, mask, e_var, psi, hpsi, lam, theta2_S, tag):
    N = space.N
    sig2 = float(hpsi @ hpsi - e_var**2)
    outside = ~mask
    den = e_var - space.diag.ravel()
    den = np.minimum(den, -1e-3)
    pt2 = float(np.sum(hpsi[outside] ** 2 / den[outside]))
    efci = lam[0]
    r = dict(
        tag=tag,
        nS=int(mask.sum()),
        frac=float(mask.sum() / N),
        E=float(e_var),
        err=float(e_var - efci),
        var=sig2,
        pt2=pt2,
        err_pt2=float(e_var + pt2 - efci),
    )
    # Temple with oracle E1 (rigorous GIVEN the oracle input)
    r["temple_oracle"] = float(e_var - sig2 / (lam[1] - e_var))
    r["temple_S2"] = (
        float(e_var - sig2 / (theta2_S - e_var)) if theta2_S > e_var else None
    )
    T, G, V = krylov(space, psi, hpsi)
    r["n_first_order"] = int(np.count_nonzero(np.abs(hpsi) > 1e-13))
    r["lanczos_k"] = {}
    for k in range(2, KMAX + 1):
        th, S = np.linalg.eigh(T[:k, :k])
        d = {
            "theta1_err": float(th[0] - efci),
            "theta2_err": float(th[1] - lam[1]),
            "support": int(np.count_nonzero(np.abs(V[k - 1]) > 1e-12)),
        }
        # variance of lowest Ritz vector
        d["var1"] = float(S[:, 0] @ G[:k, :k] @ S[:, 0] - th[0] ** 2)
        for j in (1, 2, 3):
            if j > k or j + 1 > NROOT:
                continue
            L = lehmann(
                T[:k, :k], G[:k, :k], S, th, lam[j], j
            )  # oracle seed rho = lambda_{j+1}
            d[f"lm_j{j}_oracle"] = None if L is None else float(L[0])
            if k >= j + 1:
                L = lehmann(
                    T[:k, :k], G[:k, :k], S, th, th[j], j
                )  # estimate seed: Ritz theta_{j+1}
                # rho must exceed theta_j strictly -> theta_{j+1} > theta_j ok
                d[f"lm_j{j}_ritzseed"] = None if L is None else float(L[0])
            if theta2_S is not None and j == 1:
                L = lehmann(T[:k, :k], G[:k, :k], S, th, theta2_S, 1)
                d["lm_j1_Sseed"] = None if L is None else float(L[0])
        # PM-style self-consistent chain, seeded at lambda_{m+1} (oracle), m = 2, 3
        for m in (2, 3):
            if m > k:
                continue
            L = lehmann(T[:k, :k], G[:k, :k], S, th, lam[m], m)
            if L is None:
                continue
            rho = L[m - 1]  # bound for lambda_m feeds the level below
            best = L[0]
            for jj in range(m - 1, 0, -1):
                L2 = lehmann(T[:k, :k], G[:k, :k], S, th, rho, jj)
                if L2 is None:
                    break
                best = max(best, L2[0])
                rho = L2[jj - 1]
            d[f"pm_chain_m{m}_oracle"] = float(best)
        r["lanczos_k"][str(k)] = d
    return r


def main():
    name = sys.argv[1]
    deltas = [float(x) for x in sys.argv[2:]] or DELTAS
    for d in ("cache", "results"):
        os.makedirs(os.path.join(HERE, d), exist_ok=True)
    h, eri, ec, na = integrals(name)
    space = Space(h, eri, ec, na)
    ns = space.ns
    log(name, "norb", space.n, "na", na, "dets", space.N)
    lam, c0 = oracle(space, name)
    log("FCI roots", lam)
    neff = int(np.sum(np.abs(c0) > 1e-9))
    out = os.path.join(HERE, "results", f"{name}.json")
    res = json.load(open(out)) if os.path.exists(out) else {"rows": []}
    res.update(
        system=name,
        n_dets=space.N,
        n_eff=neff,
        fci_roots=lam.tolist(),
        norb=space.n,
        na=na,
    )
    done = {r["tag"] for r in res["rows"]}
    st = os.path.join(HERE, "cache", f"state_{name}.npz")
    mask = np.zeros(space.N, bool)
    hf = space.hf_index()
    mask[hf * ns + hf] = True
    psi_full = None
    if os.path.exists(st):
        z = np.load(st)
        mask, psi_full = z["mask"], z["psi"]
    diag = space.diag.ravel()
    for dl in deltas:
        tag = f"{dl:g}"
        if tag in done:
            continue
        for it in range(8):
            w, v, idx = solve_restricted(space, mask, psi_full, 1e-6, k=1)
            psi_full = np.zeros(space.N)
            psi_full[idx] = v[:, 0]
            hpsi = space.sigma(psi_full.reshape(ns, ns)).ravel()
            e = w[0]
            den = np.minimum(e - diag, -1e-3)
            contrib = hpsi**2 / (-den)
            new = (~mask) & (contrib > dl)
            log(
                f"  delta {dl:g} it {it} nS {mask.sum()} E-FCI {e - lam[0]:.3e} +{new.sum()}"
            )
            if not new.any():
                break
            mask |= new
        # final tight solve for the row
        w, v, idx = solve_restricted(space, mask, psi_full, 1e-12, k=2)
        psi_full = np.zeros(space.N)
        psi_full[idx] = v[:, 0]
        hpsi = space.sigma(psi_full.reshape(ns, ns)).ravel()
        e = float(psi_full @ hpsi)
        row = row_for(
            space,
            mask,
            e,
            psi_full,
            hpsi,
            lam,
            float(w[1]) if len(w) > 1 else None,
            tag,
        )
        row["delta"] = dl
        row["theta2_S_err"] = float(w[1] - lam[1]) if len(w) > 1 else None
        res["rows"].append(row)
        json.dump(res, open(out, "w"), indent=1)
        np.savez(st, mask=mask, psi=psi_full)
        log(
            f"ROW nS {row['nS']} ({100 * row['frac']:.2f}%) err {row['err']:.3e} var {row['var']:.3e} "
            f"temple {row['temple_oracle'] - lam[0]:.3e}"
        )
        if mask.sum() > 0.5 * neff:
            break


if __name__ == "__main__":
    main()
