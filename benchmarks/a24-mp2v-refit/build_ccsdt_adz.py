#!/usr/bin/env python3
"""Build reference/ccsdt_adz.json (Addendum G) from the Burns 2014 SI archive.

Source: Burns, Marshall, Sherrill, JCTC 10, 49 (2014), SI file
ct400149j_si_002 (electronic_energies.tar). Each file there holds Hartree
energies per system: Dimer, MonomerA, MonomerB.

CCSD(T)/aug-cc-pVDZ interaction energy = (SCFtot + CCSDTcorl) of
dimer - monomer A - monomer B, for CP and unCP monomers. A24 only: the
archive has no S22 SCFtot at aDZ, and Addendum G scores S22 against CBS.

Usage: build_ccsdt_adz.py <path to electronic_energies.tar> [--out reference/ccsdt_adz.json]
"""

import argparse
import json
import tarfile
from pathlib import Path

K = 627.509474  # same constant as harness.py


def table(tf, name):
    text = tf.extractfile(f"electronic_energies/{name}").read().decode()
    out = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) == 4 and not line.startswith("#"):
            out[int(p[0].split("-")[1])] = [float(x) for x in p[1:]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tar")
    ap.add_argument("--out", default=str(Path(__file__).parent / "reference/ccsdt_adz.json"))
    a = ap.parse_args()
    with tarfile.open(a.tar) as tf:
        raw = {
            (kind, cp): table(tf, f"A24-{kind}-{cp}-adz")
            for kind in ("SCFtot", "CCSDTcorl", "MP2corl")
            for cp in ("CP", "unCP")
        }
    systems = {}
    for i in range(1, 25):
        rec = {}
        for cp, key in (("CP", "cp"), ("unCP", "noncp")):
            scf, cc, mp2 = (raw[(k, cp)][i] for k in ("SCFtot", "CCSDTcorl", "MP2corl"))
            d = lambda e: (e[0] - e[1] - e[2]) * K  # noqa: E731
            rec[key] = {
                "ccsdt": (d(scf) + d(cc)),
                "hf": d(scf),
                "ccsdt_corl": d(cc),
                "mp2_corl": d(mp2),
            }
        systems[str(i)] = rec
    out = {
        "meta": {
            "set": "a24",
            "level": "CCSD(T)/aug-cc-pVDZ, frozen core (Ar: [Ne] core)",
            "units": "kcal/mol",
            "conversion": K,
            "source": "Burns, Marshall, Sherrill, JCTC 10, 49 (2014), SI ct400149j_si_002 "
            "(electronic_energies.tar): A24-{SCFtot,CCSDTcorl,MP2corl}-{CP,unCP}-adz",
            "provenance": "PROVENANCE_ccsdt_adz.md",
        },
        "systems": systems,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out}: {len(systems)} systems")


if __name__ == "__main__":
    main()
