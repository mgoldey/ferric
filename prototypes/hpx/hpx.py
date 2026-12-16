"""HPX driver: ‖Z_k‖² = ‖C'ᵀ M_k C'‖² on k-point sets, cached per system, plus exact references.

  hpx.py exact NAME [--link]          E_K,LR exact (jk erf, Schwarz 1e-13), optional LinK timing
  hpx.py lattice NAME P [--kmax 3.0]  half-space lattice G = 2πn/P, |G| <= kmax -> .cache/lat_NAME_P.npz
  hpx.py sphere NAME NRAD SMAX [--kcap 3.6]   Gauss–Hermite × Lebedev rule -> .cache/sph_...npz

Energies are evaluated afterwards from the cached ‖Z‖² by analyze.py (any kernel on the same set).
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

import ferric
import kernel
import pw
import systems

CACHE = Path(__file__).with_name(".cache")
OMEGA = kernel.OMEGA


def setup(name):
    mol = systems.molecule(name)
    bs = systems.basis()
    D = systems.density(name)
    nocc = sum(mol.atomic_numbers()) // 2
    Cp = pw.factor_density(D, nocc)
    assert np.abs(Cp @ Cp.T - D).max() < 1e-10
    return mol, bs, D, Cp


def exact(name, link=False, thresh=1e-13):
    p = CACHE / f"exact_{name}.json"
    rec = json.loads(p.read_text()) if p.exists() else {}
    mol, bs, D, _ = setup(name)
    ints = ferric.AoIntegrals(mol, bs)
    if "E" not in rec:
        t = time.perf_counter()
        _, K = ints.jk(D, "erf", OMEGA, thresh)
        rec.update(E=-0.25 * float(np.sum(D * np.asarray(K))), t_jk=time.perf_counter() - t,
                   thresh=thresh, nao=int(D.shape[0]), nocc=int(sum(mol.atomic_numbers()) // 2))
    if link and "t_link" not in rec:
        t = time.perf_counter()
        K, st = ints.link_k(D, "erf", OMEGA, 1e-11, screening="csb")
        rec.update(t_link=time.perf_counter() - t, E_link=-0.25 * float(np.sum(D * np.asarray(K))),
                   link_quartets=int(st["quartets"]))
    rec["threads"] = 2
    p.write_text(json.dumps(rec))
    print(name, rec, flush=True)
    return rec


def run_set(name, kvecs, out: Path, extra: dict, lattice_n=None, Pc=None):
    mol, bs, D, Cp = setup(name)
    t = time.perf_counter()
    P = pw.PlaneWaveAO(mol, bs)
    S = np.asarray(ferric.AoIntegrals(mol, bs).overlap())
    m0err = float(np.abs(P.M([0, 0, 0]).real - S).max())
    Cq = P.B @ Cp
    t_setup = time.perf_counter() - t
    t = time.perf_counter()
    if lattice_n is not None:
        zz = P.zz_lattice(lattice_n, Pc, Cq,
                          log=lambda c: print(f"  {c}/{len(kvecs)} {time.perf_counter()-t:.0f}s",
                                              flush=True))
    else:
        zz = np.empty(len(kvecs))
        chunk = 200
        for s in range(0, len(kvecs), chunk):
            zz[s:s + chunk] = P.zz(kvecs[s:s + chunk], Cq)
            np.savez(out, kvecs=kvecs[: s + chunk], zz=zz[: s + chunk], partial=True, **extra)
    dt = time.perf_counter() - t
    meta = dict(name=name, nk=len(kvecs), nq=P.nq, nao=P.nao, nocc=Cp.shape[1], t_setup=t_setup,
                t_k=dt, t_per_k=dt / max(1, len(kvecs)), M0_minus_S=m0err, fit_resid=P.fit_resid,
                rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    np.savez(out, kvecs=kvecs, zz=zz, partial=False, meta=json.dumps(meta), **extra)
    print(json.dumps(meta), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("name")
    ap.add_argument("args", nargs="*", type=float)
    ap.add_argument("--kmax", type=float, default=3.0)
    ap.add_argument("--kcap", type=float, default=3.6)
    ap.add_argument("--link", action="store_true")
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    if a.cmd == "exact":
        exact(a.name, a.link)
    elif a.cmd == "lattice":
        Pc = a.args[0]
        n, g, mult = kernel.lattice(Pc, a.kmax)
        kv = 2 * np.pi / Pc * n
        run_set(a.name, kv, CACHE / f"lat_{a.name}_{Pc:g}.npz",
                dict(P=Pc, n=n, g=g, mult=mult, kmax=a.kmax), lattice_n=n, Pc=Pc)
    elif a.cmd == "sphere":
        nrad, smax = int(a.args[0]), a.args[1]
        kv, w = kernel.spherical(nrad, smax, a.kcap)
        run_set(a.name, kv, CACHE / f"sph_{a.name}_{nrad}_{smax:g}.npz",
                dict(w=w, nrad=nrad, smax=smax, kcap=a.kcap))


if __name__ == "__main__":
    main()
