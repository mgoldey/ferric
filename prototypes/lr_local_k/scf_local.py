"""wB97X/def2-SVP DIIS SCF with the long-range (erf) exchange built three ways:

  exact   link_k(D, "erf", 0.3, thresh=1e-11, screening="csb")
  global  the global omega-family level-1 fit (df_mo route, nothing nao^2 x naux stored)
  local   LocalK (local_k.py, fit=lmo, mode=atom) on Boys LMOs of the CURRENT density,
          re-localized every iteration; --warm starts Boys from the previous LMOs
          rotated onto the new occupied space (Procrustes), else from the canonical MOs.

Everything else is few_builds' System (split-RI-J jkfit, exact SR K_erfc by LinK+CSB
every iteration, V_xc from XcFunctional.eval), same MINAO guess, same DIIS.
The loop runs to rms(dD) < --conv (default 1e-8) and records the iteration at which
ferric's gate (rms 1e-6, max 1e-5, |dE| 1e-3) is first met.

Per iteration of the local run it logs the Boys sweeps, and how many LMOs changed
their M_i / D_i atom sets vs the previous iteration (LMOs matched by max overlap).

Usage: scf_local.py N --lr exact|global|local [--tm 1e-5] [--warm] [--conv 1e-8]
                      [--json OUT] [--save-d OUT.npy] [--probe]
  --probe (local only): at the converged density, E_loc along a random occupied-
  virtual rotation, to test smoothness and whether the Fock is the energy's gradient.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sl

sys.path[:0] = ["/home/user/ferric/prototypes/few_builds", "/home/user/ferric/prototypes/lr_family"]
import ferric  # noqa: E402
from family import family_basis  # noqa: E402
from fb import System, minao_guess  # noqa: E402
from local_k import OMEGA, LocalK  # noqa: E402
from scf import Diis  # noqa: E402


class LrBuilder:
    def __init__(self, sys_: System, kind: str, tm=1e-5, tc=1e-6, R=6.0, warm=False):
        self.s, self.kind, self.tm, self.tc, self.R, self.warm = sys_, kind, tm, tc, R, warm
        self.aux = family_basis(sys_.mol.atomic_numbers(), 1)
        self.naux = sys_.ints.n_aux(self.aux)
        self.prev = None  # previous LMOs and domains
        self.log = []
        if kind == "local":
            self.V = np.asarray(sys_.ints.eri2(self.aux, operator="erf", omega=OMEGA))

    def localize(self, c_occ):
        s = self.s
        c0 = c_occ
        if self.warm and self.prev is not None:
            u, _, vt = np.linalg.svd(c_occ.T @ s.s @ self.prev["C"])
            c0 = c_occ @ (u @ vt)  # span(c_occ), closest to the previous LMOs
        t = time.perf_counter()
        bo = ferric.boys_localize(s.mol, s.bs, c0)
        return (np.asarray(bo.c_loc()), np.array(bo.centers()), int(bo.iterations),
                bool(bo.converged), time.perf_counter() - t)

    def __call__(self, d, c_occ):
        s = self.s
        t = time.perf_counter()
        if self.kind == "exact":
            k = np.asarray(s.ints.link_k(d, operator="erf", omega=OMEGA, thresh=1e-11,
                                         screening="csb")[0])
            self.log.append({"t": time.perf_counter() - t})
            return k
        if self.kind == "global":
            k = s.k_fit(d, "erf", self.aux)
            self.log.append({"t": time.perf_counter() - t})
            return k
        C, cent, sweeps, conv, t_boys = self.localize(c_occ)
        lk = LocalK(s.mol, s.bs, s.ints, self.aux, C, cent, R=self.R, tc=self.tc, tm=self.tm)
        k, tt, _, _ = lk.build(self.V, "atom", "lmo")
        rec = {"t": time.perf_counter() - t, "t_boys": t_boys, "boys_sweeps": sweeps,
               "boys_conv": conv, "t_build": tt["total"], **{k_: float(v) for k_, v in lk.stats().items()}}
        if self.prev is not None:  # domain flips vs the previous iteration
            ov = np.abs(self.prev["C"].T @ s.s @ C)
            match = ov.argmax(0)  # new i -> old j
            rec["min_match_overlap"] = float(ov.max(0).min())
            dm = dd = n_at = 0
            for i, (_, M, Dm, _) in enumerate(lk.dom):
                _, Mo, Do, _ = self.prev["dom"][match[i]]
                sm, so = set(M.tolist()), set(Mo.tolist())
                dm += sm != so
                dd += set(Dm.tolist()) != set(Do.tolist())
                n_at += len(sm ^ so)
            rec.update(lmo_M_changed=dm, lmo_D_changed=dd, M_atoms_flipped=n_at)
        self.prev = {"C": C, "dom": lk.dom}
        self.log.append(rec)
        return k


def scf(s: System, lr: LrBuilder, d0, conv=1e-8, max_iter=60, verbose=True):
    diis = Diis()
    d = d0.copy()
    w, u = sl.eigh(s.s @ d @ s.s, s.s)  # occupied NOs of the guess
    c_occ = u[:, ::-1][:, : s.nocc] * np.sqrt(np.clip(w[::-1][: s.nocc], 0, None) / 2)
    e_old, gate_it, hist = None, None, []
    for it in range(1, max_iter + 1):
        t = time.perf_counter()
        klr = lr(d, c_occ)
        ksr = s.k_sr_exact(d)
        j = s.j(d)
        exc, vxc = s.vxc(d)
        k = s.c_sr * ksr + s.c_lr * klr
        f = s.h + j - 0.5 * k + vxc
        e = (float(np.sum(d * s.h)) + 0.5 * float(np.sum(d * j)) - 0.25 * float(np.sum(d * k))
             + exc + s.enuc)
        err = s.x.T @ (f @ d @ s.s - s.s @ d @ f) @ s.x
        ev, uu = np.linalg.eigh(s.x.T @ diis(f, err) @ s.x)
        c_occ = (s.x @ uu)[:, : s.nocc]
        d_new = 2.0 * c_occ @ c_occ.T
        dd = d_new - d
        rms, mx = float(np.sqrt(np.mean(dd**2))), float(np.abs(dd).max())
        de = abs(e - e_old) if e_old is not None else np.inf
        if gate_it is None and rms < 1e-6 and mx < 1e-5 and de < 1e-3:
            gate_it = it
        hist.append({"it": it, "E": e, "rms": rms, "max": mx, "err": float(np.abs(err).max()),
                     "t": time.perf_counter() - t})
        if verbose:
            extra = ""
            if lr.kind == "local":
                r = lr.log[-1]
                extra = (f" boys {r['boys_sweeps']:3d} sw {r['t_boys']:.1f}s |M| {r['M_atoms']:.1f}"
                         f" |D| {r['D_atoms']:.1f}")
                if "lmo_M_changed" in r:
                    extra += (f" flips M {r['lmo_M_changed']} D {r['lmo_D_changed']}"
                              f" (atoms {r['M_atoms_flipped']})")
            print(f"  it {it:2d} E {e:.10f} rms {rms:.2e} max {mx:.2e} err {np.abs(err).max():.2e}"
                  f" {time.perf_counter() - t:.1f}s{extra}", flush=True)
        e_old, d = e, d_new
        if rms < conv:
            break
    return {"iters": it, "gate_iter": gate_it, "E": e, "hist": hist, "d": d, "c_occ": c_occ,
            "converged": rms < conv}


def energy(s, lr, d, c_occ):
    klr = lr(d, c_occ)
    j, (exc, _) = s.j(d), s.vxc(d)
    ksr = s.k_sr_exact(d)
    k = s.c_sr * ksr + s.c_lr * klr
    return (float(np.sum(d * s.h)) + 0.5 * float(np.sum(d * j)) - 0.25 * float(np.sum(d * k))
            + exc + s.enuc), klr, ksr, j


def probe(s, lr, d, c_occ, steps=(-2e-3, -1e-3, -5e-4, -1e-4, 1e-4, 5e-4, 1e-3, 2e-3), seed=0):
    """E_loc(D(eps)) along a random occ-virt rotation; compare dE/deps with the Fock's."""
    rng = np.random.default_rng(seed)
    w, u = np.linalg.eigh(s.x.T @ (s.s @ d @ s.s) @ s.x)
    c_all = s.x @ u[:, ::-1]  # occupied first
    co, cv = c_all[:, : s.nocc], c_all[:, s.nocc:]
    kappa = rng.standard_normal((cv.shape[1], s.nocc))
    kappa /= np.linalg.norm(kappa)

    def rot(eps):
        a = np.zeros((s.nao, s.nao))
        a[s.nocc:, : s.nocc] = eps * kappa
        a = a - a.T
        c = c_all @ sl.expm(a)
        return c[:, : s.nocc]

    lr.prev = None
    e0, klr, ksr, j = energy(s, lr, d, co)
    base = lr.prev
    _, vxc = s.vxc(d)
    f = s.h + j - 0.5 * (s.c_sr * ksr + s.c_lr * klr) + vxc
    g_fock = 4.0 * float(np.sum(cv * (f @ co @ kappa.T)))  # dE/deps = 4 tr(cv^T F co kappa^T)
    out = {"E0": e0, "g_fock": g_fock, "scan": []}
    for eps in steps:
        lr.prev = base  # flips are counted against the eps = 0 domains
        co_e = rot(eps)
        e = energy(s, lr, 2 * co_e @ co_e.T, co_e)[0]
        fl = lr.log[-1].get("lmo_M_changed", -1) if lr.kind == "local" else -1
        fd = lr.log[-1].get("lmo_D_changed", -1) if lr.kind == "local" else -1
        out["scan"].append((eps, e - e0, fl, fd))
        print(f"  probe eps {eps:+.1e} dE {e - e0:+.6e} lin {g_fock * eps:+.6e} "
              f"resid {(e - e0 - g_fock * eps):+.3e} flips M {fl} D {fd}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--lr", choices=["exact", "global", "local"], required=True)
    ap.add_argument("--tm", type=float, default=1e-5)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--conv", type=float, default=1e-8)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--save-d", type=Path)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--purify", action="store_true",
                    help="start from 2 C C^T of the guess' nocc top natural orbitals (all LR kinds "
                         "then see the same idempotent start; local K needs D = 2 C C^T)")
    ap.add_argument("--eval-at", type=Path, help="skip the SCF; energy at this density")
    ap.add_argument("--probe-at", type=Path, help="skip the SCF; probe at this density")
    ap.add_argument("--at", type=Path, help="also evaluate this LR at the density in this .npy")
    a = ap.parse_args()
    s = System(a.n, stored=False)
    lr = LrBuilder(s, a.lr, tm=a.tm, warm=a.warm)
    print(f"C{a.n} nao={s.nao} nocc={s.nocc} naux(family-1)={lr.naux} lr={a.lr} tm={a.tm} "
          f"warm={a.warm}", flush=True)
    t = time.perf_counter()
    if a.eval_at:  # this LR's total energy at a stored density, no SCF
        d = np.load(a.eval_at)
        w, u = sl.eigh(s.s @ d @ s.s, s.s)
        c = u[:, ::-1][:, : s.nocc]
        e_at = energy(s, lr, 2 * c @ c.T, c)[0]
        print(f"  E at {a.eval_at.name}: {e_at:.10f}", flush=True)
        if a.json:
            a.json.write_text(json.dumps({"E_at": e_at, "at": str(a.eval_at), "lr": a.lr, "tm": a.tm}))
        return
    if a.probe_at:
        d = np.load(a.probe_at)
        w, u = sl.eigh(s.s @ d @ s.s, s.s)
        c = u[:, ::-1][:, : s.nocc]
        r = probe(s, lr, 2 * c @ c.T, c)
        if a.json:
            a.json.write_text(json.dumps({"probe": r, "at": str(a.probe_at)}, indent=1, default=float))
        return
    d0 = minao_guess(s)
    if a.purify:
        w, u = sl.eigh(s.s @ d0 @ s.s, s.s)
        c0 = u[:, ::-1][:, : s.nocc]
        d0 = 2.0 * c0 @ c0.T
    r = scf(s, lr, d0, conv=a.conv)
    out = {"n": a.n, "lr": a.lr, "purify": a.purify, "tm": a.tm, "warm": a.warm, "iters": r["iters"],
           "gate_iter": r["gate_iter"], "E": r["E"], "converged": r["converged"],
           "hist": r["hist"], "lr_log": lr.log, "t_total": time.perf_counter() - t}
    print(f"DONE C{a.n} {a.lr}: E {r['E']:.10f} gate@{r['gate_iter']} iters {r['iters']} "
          f"conv={r['converged']} {out['t_total']:.0f}s", flush=True)
    if a.save_d:
        np.save(a.save_d, r["d"])
    if a.at:  # this LR's energy at another SCF's density (fixed-density error)
        while not a.at.exists():  # written by a concurrent run
            time.sleep(10)
        time.sleep(2)
        d2 = np.load(a.at)
        w, u = sl.eigh(s.s @ d2 @ s.s, s.s)
        c2 = u[:, w > 1.0] * np.sqrt(w[w > 1.0] / 2)
        lr.prev = None
        out["E_at"] = energy(s, lr, d2, c2)[0]
        print(f"  E at {a.at.name}: {out['E_at']:.10f}", flush=True)
    if a.probe:
        out["probe"] = probe(s, lr, r["d"], r["c_occ"])
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
