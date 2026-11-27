"""cDFT electron-transfer couplings on molecular dimers (HAB11), validation tier.

Two anchors for `run_cdft` + `cdft_coupling` beyond He2+:

1. INDEPENDENT IMPLEMENTATION. The ethylene dimer cation at d = 4.00 A,
   PBE50 / def2-SVP, exact J/K: ferric's |H_ab|, diabat energies and multipliers
   against a from-scratch Becke-cDFT + Wu-Van Voorhis code on PySCF
   (`scripts/validation/gen_cdft_hab11.py`, which shares only the definitions:
   the Becke partition with ferric's Bragg-Slater table, the integer fragment
   targets and the WVV formula). The two codes use different quadrature
   grids (ferric: weight operator on 99 x 302, XC on 75 x 110; PySCF: grid
   level 5), so the bar is a grid-level one, not a kernel-level one.

2. PUBLISHED HIGH-LEVEL REFERENCE. Hole-transfer couplings of cofacial
   homodimer cations against the HAB11 MRCI+Q / NEVPT2 values (Kubas et al.,
   J. Chem. Phys. 140, 104105 (2014)), PBE50 (`HYB_GGA_XC_PBE50`, 50 % HF
   exchange, the paper's recommended functional) / 6-31+G*, RI-J and RI-K on
   def2-universal-jkfit. The monomer geometries are re-optimized (B3LYP /
   def2-TZVP), not the paper's, so the comparison is method + geometry.
   Each point is pinned twice: to ferric's own measured value (a regression
   bar) and to the reference (an accuracy bar, at the spread the full 40-point
   set shows; see site/src/reference/validation.md, "cDFT-ET coupling on
   molecular dimers").

Formula sensitivity: the reference JSON also records the coupling the same
PySCF determinants give under three wrong formulas: no -lambda <a|W|b> terms
(8039 meV) and E in place of F = E + lambda N (7788 meV) lie far outside the
bar; no symmetric orthogonalization (251.0 meV) does not, because |S_ab| = 0.03.

Run:
    OPENBLAS_NUM_THREADS=1 uv run --no-sync pytest -m validation \\
        crates/ferric-python/tests/test_validation_cdft_hab11.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ferric = pytest.importorskip("ferric", reason="needs the compiled extension")

ROOT = Path(__file__).resolve().parents[3]
MOL = ROOT / "testdata" / "molecules" / "validation" / "hab11"
REF = ROOT / "testdata" / "reference" / "validation" / "cdft_hab11"
HA2MEV = 27211.386245988
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16}

# --- bars vs the PySCF implementation (measured; see the PR) ---
# ferric (W 99x302, XC 75x110) vs PySCF (grid level 5): |H_ab| 248.30 vs 251.22 meV
# (1.2 %), diabat E 1.6e-4 Ha, lambda -0.6124 vs -0.5681. Not grid error: PySCF moves
# 0.006 % from level 3 to 7, ferric 0.06 % to 150x590 (lambda -0.6121), and the two weight
# operators agree there to 1.2e-5 in the spectrum of S^-1 W. N(lambda) is nearly flat
# at the root (dN/dlambda ~ 0.035 e/Ha), so the two constrained solvers (ferric: Newton
# on lambda around full SCF solves; PySCF reference: lambda re-solved every iteration)
# stop at slightly different constrained states; PySCF's is 1.1e-4 Ha lower at 150x590.
# The bars cover that with ~1.5x margin; they are far below the formula mutants
# (7.8e3 and 8.0e3 meV) but do NOT resolve the symmetric-orthogonalization step
# (251.0 vs 251.2 meV at |S_ab| = 0.03).
TOL_PYSCF_HAB_REL = 0.02  # |H_ab| ferric vs PySCF, relative
TOL_PYSCF_E = 3e-4  # diabat energy, Ha
TOL_PYSCF_LAMBDA = 0.07  # Ha / electron
TOL_PIN_REL = 2e-3  # ferric vs its own pinned value, relative
# (system, d, pinned ferric |H_ab| meV, accuracy bar vs reference, relative).
# Pinned values: ferric 62b971c1, measured on the 40-point run (see the PR); their
# errors vs the reference are -0.2 %, -0.0 % and -6.0 %. The set's largest error is
# -18.9 % (acetylene, 5.0 A; PBE50 decays slightly too fast at long range), so the
# per-point bar is 10 % here, not a set-wide promise.
PBE50_POINTS = [
    ("ethylene", 3.5, 518.331584605437, 0.10),
    ("furan", 4.0, 214.8290278444579, 0.10),
    ("thiophene", 5.0, 51.118651689820084, 0.10),
]


def _pair(system: str, d: float, basis: str, functional: str, **kw):
    path = MOL / f"{system}_d{d:.2f}.xyz"
    text = path.read_text()
    syms = [ln.split()[0] for ln in text.splitlines()[2:] if ln.strip()]
    n = len(syms) // 2
    za = float(sum(Z[s] for s in syms[:n]))
    zb = float(sum(Z[s] for s in syms[n:]))
    mol = ferric.Molecule.from_xyz_string(text, 1, 2)
    bs = ferric.BasisSet.bundled(basis)
    common = dict(
        functional=functional, guess="sad", scf_max_iter=300, max_outer=80, **kw
    )
    a = ferric.run_cdft(mol, bs, [ferric.CdftConstraint(list(range(n)), za)], **common)
    b = ferric.run_cdft(
        mol, bs, [ferric.CdftConstraint(list(range(n, 2 * n)), zb)], **common
    )
    return a, b, ferric.cdft_coupling(a, b)


@pytest.mark.validation
def test_ethylene_dimer_matches_independent_pyscf_cdft():
    ref = json.loads((REF / "ethylene_d4.00_def2-svp.json").read_text())
    a, b, c = _pair("ethylene", 4.0, "def2-svp", "HYB_GGA_XC_PBE50")
    assert a.converged and b.converged
    hab = abs(c.h_ab) * HA2MEV
    assert abs(hab - ref["abs_h_ab_meV"]) / ref["abs_h_ab_meV"] < TOL_PYSCF_HAB_REL
    assert abs(c.e_a - ref["state_a"]["E"]) < TOL_PYSCF_E
    assert abs(c.e_b - ref["state_b"]["E"]) < TOL_PYSCF_E
    assert abs(a.lambdas[0] - ref["state_a"]["lambda"]) < TOL_PYSCF_LAMBDA
    assert abs(b.lambdas[0] - ref["state_b"]["lambda"]) < TOL_PYSCF_LAMBDA


@pytest.mark.validation
@pytest.mark.parametrize("system,d,pinned,bar", PBE50_POINTS)
def test_hab11_pbe50_against_reference(system, d, pinned, bar):
    lit = json.loads((REF / "hab11_reference.json").read_text())
    ref = lit["systems"][system]["hab_meV"][lit["distances_A"].index(d)]
    _, _, c = _pair(
        system,
        d,
        "6-31+g*",
        "HYB_GGA_XC_PBE50",
        df_j_aux="def2-universal-jkfit",
        df_k_aux="def2-universal-jkfit",
    )
    hab = abs(c.h_ab) * HA2MEV
    assert abs(hab - pinned) / pinned < TOL_PIN_REL
    assert abs(hab - ref) / ref < bar
