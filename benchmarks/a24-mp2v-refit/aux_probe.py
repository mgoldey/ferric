#!/usr/bin/env python3
"""RI-aux noise probe on CP interaction energies (replaces the stalled
canonical-vs-RI water probe in benchmarks/a24-subset/README.md).

Instead of an O(N^5) canonical reference, compare the CP interaction energy
with the production aux (aug-cc-pvtz-rifit) against a larger aux
(aug-cc-pvqz-rifit) on the SAME orbitals basis (aug-cc-pVTZ). If the aux is
converged, the difference bounds the RI-fit error on dE_int directly (after the
dimer/monomer cancellation the canonical H2 probe could not see).

Reports, per system, dE_int differences for: RI-MP2[Coulomb], attMP2 and
MP2-V (published linked arm), in kcal/mol.

Usage: aux_probe.py --systems 2,8 [--big aug-cc-pvqz-rifit] --out results/aux_probe.json
"""

import argparse
import json
import time
from pathlib import Path

import harness as H

K = H.K


def run(ferric, atoms, aux_name, arm, bs):
    mol = ferric.Molecule.from_xyz_string(H.xyz_text(atoms), 0, 1)
    t0 = time.time()
    r = ferric.run_mp2_v_scan(
        mol,
        ferric.BasisSet.bundled("aug-cc-pvtz"),
        ferric.BasisSet.bundled(aux_name),
        [arm],
        bs,
        frozen_core=H.n_frozen_core(atoms),
        nlc_grid=(50, 50),
        include_coulomb_mp2=True,
    )
    a = r["arms"][0]
    return {
        "hf": r["rhf_energy"],
        "mp2c": r["mp2_coulomb_corr"],
        "att": a["att_mp2_corr"],
        "mp2v": a["att_mp2_corr"] + a["vv10_e_nl"][0],  # one b -> one E_nl
        "seconds": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", required=True)
    ap.add_argument("--small", default="aug-cc-pvtz-rifit")
    ap.add_argument("--big", default="aug-cc-pvqz-rifit")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ferric

    sets = H.load_sets()["a24"]["systems"]
    arm, bs = (1.00, None), [11.0]
    out = {"meta": {"small": a.small, "big": a.big, "arm": arm, "b": bs}, "systems": {}}
    for i in [int(x) for x in a.systems.split(",")]:
        frs = H.fragments(sets[str(i)])
        rec = {}
        for aux in (a.small, a.big):
            e = {t: run(ferric, frs[t], aux, arm, bs) for t in ("dimer", "mA_cp", "mB_cp")}
            rec[aux] = {
                k: (e["dimer"][k] - e["mA_cp"][k] - e["mB_cp"][k]) * K
                for k in ("hf", "mp2c", "att", "mp2v")
                if e["dimer"][k] is not None
            }
            rec[aux]["seconds"] = sum(v["seconds"] for v in e.values())
        rec["delta_kcal"] = {
            k: rec[a.small][k] - rec[a.big][k] for k in rec[a.small] if k != "seconds"
        }
        out["systems"][str(i)] = rec
        print(i, json.dumps(rec["delta_kcal"]), flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
