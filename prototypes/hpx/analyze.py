"""Energies from cached ‖Z_k‖² sets (hpx.py) for each kernel, against the exact reference.

E = -(1/4P³) Σ_G mult·ṽ_P(G)·‖Z_G‖²  (lattice),   E = -(1/4(2π)³) Σ w ‖Z‖²  (spherical)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import kernel

CACHE = Path(__file__).with_name(".cache")


def exact(name):
    return json.loads((CACHE / f"exact_{name}.json").read_text())


def lattice_energy(name, P, vhat_fn, kmax):
    f = np.load(CACHE / f"lat_{name}_{P:g}.npz")
    assert not f["partial"]
    g, mult, zz = f["g"], f["mult"], f["zz"]
    sel = g <= kmax + 1e-12
    ug, inv = np.unique(np.round(g[sel], 12), return_inverse=True)
    vh = vhat_fn(ug)[inv]
    e = -(mult[sel] * vh * zz[sel]).sum() / (4 * P**3)
    neg = (vh < 0).sum()
    # E from negative-weight terms only (the part that breaks -K NSD)
    eneg = -(mult[sel] * np.minimum(vh, 0) * zz[sel]).sum() / (4 * P**3)
    return e, int(sel.sum()), int(neg), eneg


def sphere_energy(name, nrad, smax):
    f = np.load(CACHE / f"sph_{name}_{nrad}_{smax:g}.npz")
    return -(f["w"] * f["zz"]).sum() / (4 * (2 * np.pi) ** 3), len(f["zz"])


def f_complete(p):
    return not bool(np.load(p)["partial"])


def per_unit(name):
    n = int(name[1:])
    return n if name.startswith("W") else n  # per water / per carbon (CH2 unit)


def main():
    import sys
    if sys.argv[1] == "summary":
        summary(sys.argv[2:])
        return
    name = sys.argv[1]
    ex = exact(name)["E"]
    for p in sorted(CACHE.glob(f"lat_{name}_*.npz")):
        P = float(p.stem.split("_")[-1])
        if not f_complete(p):
            continue
        for tau in ((2.0, 2.5, 3.0) if "--window" in sys.argv else ()):
            l = P / 2 - tau
            for km in (2.0, 2.5, 3.0):
                e, nk, neg, eneg = lattice_energy(name, P, lambda k: kernel.vhat_window(k, l, tau), km)
                print(f"{name} P={P:g} window l={l:.1f} tau={tau} kmax={km}: Nk={nk} "
                      f"dE={1e6*(e-ex):+.4f} uEh  negG={neg} E_negw={1e6*eneg:+.3f} uEh")
        for dR in (-4, -2, 0, 2):
            R = P / 2 + dR
            for km in (2.0, 2.5, 3.0):
                e, nk, neg, _ = lattice_energy(name, P, lambda k: kernel.vhat_sag(k, R), km)
                print(f"{name} P={P:g} sag R={R:g} kmax={km}: Nk={nk} dE={1e6*(e-ex):+.4f} uEh")
    for p in sorted(CACHE.glob(f"sph_{name}_*.npz")):
        if not f_complete(p):
            continue
        _, _, nrad, smax = p.stem.split("_")
        e, nk = sphere_energy(name, int(nrad), float(smax))
        print(f"{name} sphere nrad={nrad} smax={smax}: Nk={nk} dE={1e6*(e-ex):+.4f} uEh")


def summary(names, out="results_hpx.jsonl"):
    """All energies as jsonl: sag lattice rows and spherical rows, error per unit."""
    rows = []
    for name in names:
        ex = exact(name)
        unit = int(name[1:])
        for p in sorted(CACHE.glob(f"lat_{name}_*.npz")):
            if not f_complete(p):
                continue
            P = float(p.stem.split("_")[-1])
            for dR in (-2, 0, 2):
                R = P / 2 + dR
                for km in (2.0, 2.5, 3.0):
                    e, nk, _, _ = lattice_energy(name, P, lambda k: kernel.vhat_sag(k, R), km)
                    rows.append(dict(name=name, kernel="sag", P=P, R=R, kmax=km, nk_half=nk,
                                     nk_real=2 * nk - 1, E=e, E_exact=ex["E"],
                                     dE_uEh=1e6 * (e - ex["E"]),
                                     dE_per_unit_uEh=1e6 * (e - ex["E"]) / unit))
            for tau in (2.5,):
                l = P / 2 - tau
                for km in (2.0, 3.0):
                    e, nk, neg, eneg = lattice_energy(
                        name, P, lambda k: kernel.vhat_window(k, l, tau), km)
                    rows.append(dict(name=name, kernel="window", P=P, l=l, tau=tau, kmax=km,
                                     nk_half=nk, n_negative_weights=neg, E=e,
                                     dE_uEh=1e6 * (e - ex["E"]), E_negative_weights_uEh=1e6 * eneg))
        for p in sorted(CACHE.glob(f"sph_{name}_*.npz")):
            if not f_complete(p):
                continue
            _, _, nrad, smax = p.stem.split("_")
            e, nk = sphere_energy(name, int(nrad), float(smax))
            rows.append(dict(name=name, kernel="sphere", nrad=int(nrad), smax=float(smax),
                             nk_half=nk, E=e, dE_uEh=1e6 * (e - ex["E"]),
                             dE_per_unit_uEh=1e6 * (e - ex["E"]) / unit))
    with open(CACHE.parent / out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


if __name__ == "__main__":
    main()
