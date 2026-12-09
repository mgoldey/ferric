"""Two-electron systems: weights (CCSD, DCSD) vs FCI, and the null space from physical H2/HeH+/He."""

import numpy as np, sys
import ferric
from ferric import Molecule
import lcc, systems
from lcc import solve, residuals, NC, W_CCSD, W_DCSD


def mol2(kind, R):
    if kind == "H2":
        return Molecule.from_arrays(
            ["H", "H"], [[0, 0, 0], [0, 0, R]], units="angstrom"
        )
    if kind == "HeH+":
        return Molecule.from_arrays(
            ["He", "H"], [[0, 0, 0], [0, 0, R]], units="angstrom", charge=1
        )
    return Molecule.from_arrays(["He"], [[0, 0, 0]], units="angstrom")


if __name__ == "__main__":
    cases = (
        [("H2", R) for R in (0.5, 0.74, 1.2, 2.0, 3.5, 6.0)]
        + [("HeH+", R) for R in (0.8, 1.5, 3.0)]
        + [("He", 0.0)]
    )
    rows, rhs = [], []
    print(f"{'sys':8s}{'R':>5s} {'FCI':>14s} {'CCSD-FCI':>12s} {'DCSD-FCI':>12s}")
    for kind, R in cases:
        for bsn in ("6-31g", "6-31g**"):
            m = mol2(kind, R)
            s = systems.build(m, bsn)
            H = systems.ham_from(s)
            ef, _ = systems.fci_corr(m, bsn, 0, s["nact"])
            a = solve(H, W_CCSD, tol=1e-11)
            b = solve(H, W_DCSD, tol=1e-11)
            print(
                f"{kind + '/' + bsn:14s}{R:5.2f} {ef:14.9f} {a['e'] - ef:12.2e} {b['e'] - ef:12.2e}"
                f"  conv {a['converged']},{b['converged']}"
            )
            e, R1, R2, Q = residuals(H, a["t1"], a["t2"], np.zeros(NC), None, True)
            rows.append(np.stack([q.ravel() for q in Q], 1))
            rhs.append(-R2.ravel())
    A = np.vstack(rows)
    bb = np.concatenate(rhs)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    print("physical-2e singular values:", S)
    w = np.linalg.lstsq(A, bb, rcond=1e-10)[0]
    print(
        "resid of lstsq",
        np.linalg.norm(A @ w - bb),
        " |A ones - b| =",
        np.linalg.norm(A @ np.ones(NC) - bb),
        " |A dcsd - b| =",
        np.linalg.norm(A @ W_DCSD - bb),
    )
