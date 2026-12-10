"""Minimally augmented bases built from ferric's bundled ones.

ferric bundles neither, so they are derived here by their definitions and
loaded through BasisSet.from_bse_json:

  ma-def2-svp   def2-SVP + one diffuse s and one diffuse p on every non-H
                atom, exponents 1/3 of the smallest s / p exponent in
                def2-SVP (Zheng, Xu, Truhlar 2011).
  jun-cc-pvdz   aug-cc-pVDZ without the diffuse functions on H/He and
                without the highest-l diffuse shell (d) on heavier atoms
                (Papajak, Truhlar 2011; for DZ jun = heavy-atom s,p only).
  aug-roundtrip aug-cc-pVDZ written and read back: a check of the writer.

load_basis(name) returns one of these or a bundled basis.
"""

from __future__ import annotations

import json
from pathlib import Path

import ferric

CACHE = Path(__file__).with_name(".min_aug_cache")
ELEMENTS = (1, 6, 7, 8)


def _shell(l: int, exps, coefs) -> dict:
    return {
        "function_type": "gto_spherical",
        "angular_momentum": [l],
        "exponents": [repr(float(e)) for e in exps],
        "coefficients": [[repr(float(c)) for c in coefs]],
    }


def _shells(bs: ferric.BasisSet, z: int) -> list[dict]:
    return [_shell(l, e, c) for l, _pure, e, c in bs.shells(z)]


def _diffuse(bs: ferric.BasisSet, z: int) -> list[int]:
    """Indices of the uncontracted shells that are the outermost of their l."""
    sh = bs.shells(z)
    out = []
    for l in {s[0] for s in sh}:
        idx = [i for i, s in enumerate(sh) if s[0] == l]
        low = min(idx, key=lambda i: min(sh[i][2]))
        if len(sh[low][2]) == 1 and len(idx) > 1:
            out.append(low)
    return out


def build(name: str) -> dict:
    """`ma-def2-svp@f` uses exponents f times the smallest (default f = 1/3)."""
    factor = 1.0 / 3.0
    if name.startswith("ma-def2-svp@"):
        name, factor = "ma-def2-svp", float(name.split("@", 1)[1])
    if name == "ma-def2-svp":
        b = ferric.BasisSet.bundled("def2-svp")
        el = {}
        for z in ELEMENTS:
            shells = _shells(b, z)
            if z > 2:
                for l in (0, 1):
                    amin = min(min(s[2]) for s in b.shells(z) if s[0] == l)
                    shells.append(_shell(l, [amin * factor], [1.0]))
            el[str(z)] = {"electron_shells": shells}
    elif name == "jun-cc-pvdz":
        b = ferric.BasisSet.bundled("aug-cc-pvdz")
        el = {}
        for z in ELEMENTS:
            sh = b.shells(z)
            drop = set(_diffuse(b, z))
            if z > 2:  # keep the diffuse s and p, drop the diffuse d
                drop = {i for i in drop if sh[i][0] == max(s[0] for s in sh)}
            el[str(z)] = {
                "electron_shells": [_shell(l, e, c) for i, (l, _p, e, c) in enumerate(sh)
                                    if i not in drop]
            }
    elif name == "aug-roundtrip":
        b = ferric.BasisSet.bundled("aug-cc-pvdz")
        el = {str(z): {"electron_shells": _shells(b, z)} for z in ELEMENTS}
    else:
        raise KeyError(name)
    return {"name": name, "elements": el}


def load_basis(name: str) -> ferric.BasisSet:
    try:
        data = build(name.lower())
    except KeyError:
        return ferric.BasisSet.bundled(name)
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"{name.lower().replace('@', '_')}.json"
    p.write_text(json.dumps(data, indent=1))
    return ferric.BasisSet.from_bse_json(str(p))


if __name__ == "__main__":
    import numpy as np

    from pao_df import MOLECULES

    for mol_name in ["water.xyz", "alkane_8.xyz", "alkane_16.xyz"]:
        mol = ferric.Molecule.from_xyz(str(MOLECULES / mol_name))
        print(mol_name)
        for b in ["cc-pvdz", "def2-svp", "ma-def2-svp", "jun-cc-pvdz", "def2-svpd",
                  "aug-cc-pvdz", "aug-roundtrip"]:
            ints = ferric.AoIntegrals(mol, load_basis(b))
            w = np.linalg.eigvalsh(ints.overlap())
            print(f"  {b:14} nao {ints.nao:5d}  min eig(S) {w[0]:.2e}  "
                  f"cond {w[-1] / w[0]:.1e}")
