# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "ferric[rdkit]",
# ]
# ///
"""Re-rank RDKit ETKDG/MMFF94 conformers with ferric DFT single points.

RDKit embeds an ensemble (ETKDGv3, fixed seed) and relaxes it with MMFF94;
each conformer then goes to ferric through ``ferric.rdkit.from_rdkit`` (the
float64 coordinate hand-off from the ``ferric.rdkit`` module, no XYZ text round
trip) and gets a ``ferric.run_dft`` single point. The table prints both
relative energies, sorted by the DFT one, plus the Spearman rank correlation
between the two orderings (MMFF values within 0.001 kcal/mol count as tied),
which is the number that says whether the force-field ranking survives.
Conformers MMFF94 calls identical can still differ in DFT energy: their
heavy atoms coincide while methyl and hydroxyl hydrogens do not.

Run (from a checkout with the wheel installed, or via uv):

    python examples/integrations/rdkit_rerank.py
    python examples/integrations/rdkit_rerank.py --smiles "CCCCO" --n-confs 6 \\
        --basis def2-svp --functional pbe0

Defaults: aspirin, 10 conformers, B3LYP/def2-SVP. Energies in kcal/mol
relative to each method's minimum.
"""

from __future__ import annotations

import argparse
import time

import ferric
import ferric.rdkit as fr
import numpy as np
from ferric.units import HARTREE_TO_KCAL_MOL
from rdkit import Chem
from rdkit.Chem import AllChem


def embed(
    smiles: str, n_confs: int, seed: int
) -> tuple[Chem.Mol, list[tuple[int, float]]]:
    """ETKDGv3 ensemble relaxed with MMFF94: [(conformer id, MMFF kcal/mol)]."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise SystemExit(f"RDKit could not parse {smiles!r}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    if not cids:
        raise SystemExit(f"RDKit could not embed {smiles!r}")
    results = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    pairs = zip(cids, results, strict=True)
    kept = [(cid, e) for cid, (not_conv, e) in pairs if not_conv == 0]
    return mol, kept


def _ranks(x: list[float], tol: float = 1e-3) -> np.ndarray:
    """Average ranks; values within ``tol`` kcal/mol count as tied."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] - x[order[i]] < tol:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation with ties averaged (NaN if one side is constant)."""
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0.0 or rb.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--smiles", default="CC(=O)Oc1ccccc1C(=O)O", help="default: aspirin"
    )
    ap.add_argument("--n-confs", type=int, default=10, help="conformers to embed")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--functional", default="b3lyp")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    mol, confs = embed(args.smiles, args.n_confs, args.seed)
    t_ff = time.perf_counter() - t0
    basis = ferric.BasisSet.bundled(args.basis)

    records: list[tuple[int, float, float]] = []
    t_qm = 0.0
    for cid, e_mmff in confs:
        fmol = fr.from_rdkit(mol, conf_id=cid)
        t1 = time.perf_counter()
        res = ferric.run_dft(fmol, basis, functional=args.functional)
        t_qm += time.perf_counter() - t1
        if not res.converged:
            print(f"conformer {cid}: SCF did not converge, skipped")
            continue
        records.append((cid, float(e_mmff), float(res.energy)))

    if not records:
        raise SystemExit("no conformer converged")
    min_ff = min(r[1] for r in records)
    min_qm = min(r[2] for r in records)
    label = f"{args.functional.upper()}/{args.basis}"
    print(f"{mol.GetNumAtoms()} atoms, {len(records)} conformers, {label}")
    w = max(10, len(label) + 3)
    print(f"{'conf':>4} | {'dE MMFF94':>10} | {'dE ' + label:>{w}}")
    print("-" * (22 + w))
    for cid, e_ff, e_qm in sorted(records, key=lambda r: r[2]):
        print(
            f"{cid:>4} | {e_ff - min_ff:>10.2f} | "
            f"{(e_qm - min_qm) * HARTREE_TO_KCAL_MOL:>{w}.2f}"
        )
    if len(records) > 2:
        rho = spearman(
            [r[1] for r in records],
            [r[2] * HARTREE_TO_KCAL_MOL for r in records],
        )
        print(f"Spearman rho (MMFF94 vs {label}): {rho:+.2f}")
    print(
        f"Wall clock: RDKit {t_ff:.1f} s, ferric {t_qm:.1f} s "
        f"({t_qm / len(confs):.1f} s per conformer)"
    )


if __name__ == "__main__":
    main()
