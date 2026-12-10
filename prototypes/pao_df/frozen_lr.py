"""Can the full-exchange builds be replaced by a frozen long-range exchange?

Converge HF with short-range (erfc) exchange, then build the long-range part
K_lr = K - K_sr ONCE at that density and freeze it:

    F(P) = h + J(P) - 1/2 [K_sr(P) + K_lr(P0)]
    E(P) = E_{h,J,K_sr}(P) - 1/2 Tr[P K_lr(P0)] + 1/4 Tr[P0 K_lr(P0)]

E is the full HF energy with K_lr linearised about P0, so its error is
-1/4 Tr[dP K_lr(dP)], second order in the density change, and every SCF
iteration after the first build needs only J and short-range K.  `rounds`
rebuilds K_lr at the new density.  Compared with the dual-basis score after
b full builds (dual_operator.py), at equal count of long-range builds.
"""

from __future__ import annotations

import argparse

import ferric
import numpy as np

import json

from dual_operator import Ham, LeanJK
from min_aug import CACHE, ELEMENTS, _shell, load_basis
from pao_df import ANGSTROM_TO_BOHR, MOLECULES, System


def smooth_aux(name: str, amax: float, lmax: int) -> ferric.BasisSet:
    """`name` keeping only shells with l <= lmax whose most diffuse exponent is
    <= amax: the long-range erf kernel filters out tight fitting functions."""
    b = ferric.BasisSet.bundled(name)
    el = {str(z): {"electron_shells": [_shell(l, e, c) for l, _p, e, c in b.shells(z)
                                       if l <= lmax and min(e) <= amax]} for z in ELEMENTS}
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{name}_a{amax}_l{lmax}.json"
    path.write_text(json.dumps({"name": path.stem, "elements": el}))
    return ferric.BasisSet.from_bse_json(str(path))


def scf_frozen(ham: Ham, c, k_lr0, p0, iters=60, size=8):
    s, x = ham.sys.s, ham.x
    fs, errs = [], []
    e = None
    for _ in range(iters):
        p = 2.0 * c @ c.T
        k = ham.sr.k_occ(np.sqrt(2.0) * c) + k_lr0
        f = ham.sys.h + ham.full.j(p) - 0.5 * k
        e = (0.5 * float(np.sum(p * (ham.sys.h + f))) + ham.e_nuc
             - 0.25 * float(np.sum((p - p0) * k_lr0)))
        err = x.T @ (f @ p @ s - s @ p @ f) @ x
        fs, errs = (fs + [f])[-size:], (errs + [err])[-size:]
        n = len(fs)
        b = -np.ones((n + 1, n + 1))
        b[n, n] = 0.0
        b[:n, :n] = [[np.sum(ei * ej) for ej in errs] for ei in errs]
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0
        coef = np.linalg.solve(b, rhs)[:n]
        c_new = ham.aufbau(sum(w * fi for w, fi in zip(coef, fs)))
        if np.abs(c_new @ c_new.T - c @ c.T).max() < 1e-9:
            return c_new, e
        c = c_new
    return c, e


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="aug-cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8])
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--lean", action="store_true")
    ap.add_argument("--lr-aux", nargs="*", default=[],
                    help="AMAX:LMAX truncated aux sets for K_lr = K_erf (one column each)")
    a = ap.parse_args()
    bs, jk = load_basis(a.basis), ferric.BasisSet.bundled(a.jk_aux)
    print(f"{a.basis}, omega {a.omega}/A; errors in mEh per carbon vs full HF")
    print(f"{'n':>3}{'SR only':>10}" + "".join(f"{'LR x' + str(r + 1):>10}{'DB b=' + str(r + 1):>10}"
                                         for r in range(a.rounds)))
    for n in a.sizes:
        sys = System(ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{n}.xyz")), bs, jk)
        ham = Ham(sys, jk, a.omega, lean=a.lean)
        c0 = ham.aufbau(sys.h)
        c_ref, _ = ham.scf(c0, short=False, builds=80, converge=True)
        e_ref = ham.fock(c_ref, short=False)[1]
        c_sr, _ = ham.scf(c0, short=True, builds=100)
        e_sr_full = ham.fock(c_sr, short=False)[1]  # full energy at the SR density
        _, db = ham.scf(c_sr, short=False, builds=a.rounds)
        row = f"{n:>3}{(e_sr_full - e_ref) * 1e3 / n:>10.4f}"
        c = c_sr
        for r in range(a.rounds):
            p0 = 2.0 * c @ c.T
            cs = np.sqrt(2.0) * c
            k_lr0 = ham.full.k_occ(cs) - ham.sr.k_occ(cs)
            c, e = scf_frozen(ham, c, k_lr0, p0)
            row += f"{(e - e_ref) * 1e3 / n:>10.4f}{(db[r][1] - e_ref) * 1e3 / n:>10.4f}"
        print(row, flush=True)
        for spec in a.lr_aux:  # cheap K_lr: erf exchange in a truncated aux basis
            amax, lmax = spec.split(":")
            aux = smooth_aux(a.jk_aux, float(amax), int(lmax))
            lr = LeanJK(sys.ints, aux, "erf", a.omega / ANGSTROM_TO_BOHR)
            c, row = c_sr, f"    aux {spec:>7} naux {sys.ints.n_aux(aux):>5}/{sys.ints.n_aux(jk):>5}:"
            for r in range(a.rounds):
                p0 = 2.0 * c @ c.T
                k_lr0 = lr.k_occ(np.sqrt(2.0) * c)
                c, e = scf_frozen(ham, c, k_lr0, p0)
                row += f"{(e - e_ref) * 1e3 / n:>10.4f}"
            print(row, flush=True)


if __name__ == "__main__":
    main()
