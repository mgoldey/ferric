"""Long-range fitting basis chosen by the erf kernel (atomic pivoted Cholesky).

Instead of a hand-picked exponent cut, each element's def2-universal-jkfit
shells are ranked by a pivoted Cholesky decomposition of that atom's erf
metric (P|erf(w r)/r|Q): a shell is kept while some function in it still has
a residual diagonal above tol * (largest diagonal). Functions the long-range
kernel cannot tell apart (tight functions of one l on one atom) become
linearly dependent under erf and are dropped by the decomposition itself;
one tolerance, no per-element choice. (Atomic Cholesky aux selection in the
spirit of Aquilante & Lindh's aCD, applied to the erf operator.)

Test: wB97X/def2-SVP SCF, exact SR exchange (LinK+CSB), LR exchange fitted
with the selected basis vs the full one.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time

import numpy as np

import ferric

from lr_aux import AUX, OMEGA, ROOT, XC

SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S", 17: "Cl",
       32: "Ge", 35: "Br"}


def atom_shells(z: int, tol: float) -> list[int]:
    """Indices into BasisSet.bundled(AUX).shells(z) kept by the pivoted Cholesky."""
    mol = ferric.Molecule.from_xyz_string(f"1\n\n{SYM[z]} 0 0 0\n", multiplicity=1 + z % 2)
    aux = ferric.BasisSet.bundled(AUX)
    v = ferric.compute_metric_2c(mol, aux, aux, operator="erf", omega=OMEGA)
    off = ferric.AoIntegrals(mol, aux).shell_offsets()
    assert len(off) - 1 == len(aux.shells(z)), "shell order mismatch"
    shell_of = np.repeat(np.arange(len(off) - 1), np.diff(off))
    n = v.shape[0]
    r = np.zeros((n, 0))
    diag = np.diag(v).copy()
    cut = tol * diag.max()
    kept: list[int] = []
    while True:
        resid = diag - np.sum(r * r, axis=1)
        resid[np.isin(shell_of, kept)] = -1.0
        p = int(np.argmax(resid))
        if resid[p] < cut:
            break
        s = int(shell_of[p])
        kept.append(s)
        for q in range(off[s], off[s + 1]):  # add the shell's functions one by one
            dq = diag[q] - r[q] @ r[q]
            if dq <= cut * 1e-6:
                continue
            col = (v[:, q] - r @ r[q]) / np.sqrt(dq)
            r = np.hstack([r, col[:, None]])
    return sorted(kept)


def selected_basis(zs: set[int], tol: float) -> ferric.BasisSet:
    full = ferric.BasisSet.bundled(AUX)
    elements = {}
    for z in sorted(zs):
        sh = full.shells(z)
        elements[str(z)] = {"electron_shells": [
            {"function_type": "gto_spherical" if pure or l < 2 else "gto_cartesian",
             "angular_momentum": [l], "exponents": [repr(e) for e in ex],
             "coefficients": [[repr(c) for c in co]]}
            for i, (l, pure, ex, co) in enumerate(sh) if i in set(atom_shells(z, tol))]}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"name": f"erfcd-{tol:g}", "elements": elements}, fh)
    return ferric.BasisSet.from_bse_json(fh.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mols", nargs="+", default=["alkane_4", "water", "hcl", "nh3", "hf",
                                                   "h2s", "sif4", "ch3br", "sulfamethoxazole"])
    ap.add_argument("--tols", type=float, nargs="+", default=[1e-4, 1e-5, 1e-6])
    ap.add_argument("--show", action="store_true", help="print kept shells per element")
    args = ap.parse_args()
    if args.show:
        full = ferric.BasisSet.bundled(AUX)
        for z in (1, 6, 8, 17):
            sh = full.shells(z)
            for tol in args.tols:
                k = atom_shells(z, tol)
                fn = sum(2 * sh[i][0] + 1 for i in k)
                print(f"{SYM[z]:>2} tol {tol:g}: {len(k)}/{len(sh)} shells, {fn}/"
                      f"{sum(2 * l + 1 for l, *_ in sh)} fns, max kept exp "
                      f"{max(max(sh[i][2]) for i in k):.3g}")
        return
    bs = ferric.BasisSet.bundled("def2-svp")
    print(f"{'molecule':>17} {'E full (Eh)':>17}" +
          "".join(f" {'dE@' + format(t, 'g'):>10} {'frac':>5}" for t in args.tols) + "  (uEh)")
    for name in args.mols:
        mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/{name}.xyz"))
        zs = set(mol.atomic_numbers())
        n_full = ferric.BasisSet.bundled(AUX).n_functions(mol)
        t0 = time.perf_counter()
        run = lambda aux: ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link",  # noqa: E731
                                         screening="csb", df_k_aux=aux).energy
        e0 = run(AUX)
        cols = ""
        for tol in args.tols:
            b = selected_basis(zs, tol)
            cols += f" {(run(b) - e0) * 1e6:>10.2f} {b.n_functions(mol) / n_full:>5.2f}"
        print(f"{name:>17} {e0:>17.9f}{cols}  [{time.perf_counter() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
