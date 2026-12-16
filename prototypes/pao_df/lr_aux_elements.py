"""Does the exponent <= 1 long-range fit cut hold beyond C and H?

Same set-up as lr_aux_scf.py (wB97X/def2-SVP, exact SR exchange by LinK+CSB,
LR exchange fitted with df_k_aux), over small molecules covering N, O, F, Si,
P, S, Cl, Ge and Br. Rows: SCF energy change vs the full def2-universal-jkfit,
per molecule and per heavy atom, and the fraction of fit functions kept.
"""

from __future__ import annotations

import argparse
import time

import ferric

from lr_aux import AUX, ROOT, XC, trimmed

MOLS = ["water", "nh3", "hf", "co2", "so2", "h2s", "hcl", "ph3", "sih4", "sif4",
        "ccl4", "cs2", "geh4", "hbr", "ch3br", "br2", "benzene", "sulfamethoxazole"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mols", nargs="+", default=MOLS)
    ap.add_argument("--cuts", type=float, nargs="+", default=[1.0, 0.6])
    ap.add_argument("--basis", default="def2-svp")
    args = ap.parse_args()
    bs = ferric.BasisSet.bundled(args.basis)
    hdr = "".join(f" {'dE<=' + str(c):>11} {'frac':>5}" for c in args.cuts)
    print(f"{'molecule':>17} {'atoms':>5} {'heavy':>5} {'E full (Eh)':>17}{hdr}   (dE in uEh)")
    for name in args.mols:
        mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/{name}.xyz"))
        zs = list(mol.atomic_numbers())
        heavy = sum(z > 1 for z in zs)
        n_full = ferric.BasisSet.bundled(AUX).n_functions(mol)
        t0 = time.perf_counter()
        run = lambda aux: ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link",  # noqa: E731
                                         screening="csb", df_k_aux=aux).energy
        e0 = run(AUX)
        cols = ""
        for c in args.cuts:
            b, n = trimmed(mol, c, 9)
            cols += f" {(run(b) - e0) * 1e6:>11.2f} {n / n_full:>5.2f}"
        print(f"{name:>17} {len(zs):>5} {heavy:>5} {e0:>17.9f}{cols}"
              f"   [{time.perf_counter() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
