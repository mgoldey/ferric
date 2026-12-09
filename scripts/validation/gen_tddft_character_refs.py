#!/usr/bin/env python3
"""PySCF references for the state character of ferric's TDA / TDDFT roots:
transition dipole vectors and dominant i -> a pairs.

Output: testdata/reference/validation/tddft_character/<mol>_6-31g.json, read by
crates/ferric-tddft/tests/validation_tddft_character.rs.

The reference SCF and the dense A, B are those of gen_tddft_embedded_refs.py
(vacuum: RI-JK def2-universal-jkfit SCF, response (pq|rs) by ferric's RI over
cc-pvdz-ri, flat (75, 110) grid), so ferric's roots match them to 2e-5 eV.
The dense amplitudes are handed to PySCF's own TDA / TDDFT object
(`td.xy`, in PySCF's normalization: X.X - Y.Y = 1/2 per spin-adapted root on
RHF, 1 on UHF) and `td.transition_dipole()` gives the reference dipoles: the
thing under test is ferric's contraction <0|r|n> = sqrt2 sum (X+Y)_ia <i|r|a>
(RHF) or sum_sigma sum (X+Y)_ia,sigma <i|r|a>_sigma (UHF), against PySCF's
`_contract_multipole`. The dominant pairs are the three largest
X_ia^2 - Y_ia^2 above 0.1 of the same amplitudes; the stored weight sum over
all pairs is 1 by construction (checked here).

Usage (from the repo root; about a minute):
    OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/validation/gen_tddft_character_refs.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from pyscf import __version__ as PYSCF_VERSION
from pyscf import tdscf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_tddft_embedded_refs import run_scf  # noqa: E402
from gen_tddft_open_shell_refs import full_ab  # noqa: E402
from gen_tddft_open_shell_refs import make_mol as make_open_shell_mol  # noqa: E402
from gen_tddft_refs import HARTREE2EV, MOLDIR, ROOT, make_mol, read_xyz  # noqa: E402
from gen_tddft_rsh_refs import (  # noqa: E402
    BASIS,
    MAX_MEMORY_MB,
    RESPONSE_AUX,
    RiAo2mo,
    dense_casida_or_unstable,
    ri_factor_op,
    small_grid_blocks,
    with_ri,
)

OUTDIR = ROOT / "testdata" / "reference" / "validation" / "tddft_character"
NSTATES = 6
FUNCTIONALS = {
    "HF": None,
    "B3LYP": "HYB_GGA_XC_B3LYP",
    "HYB_GGA_XC_CAM_B3LYP": "HYB_GGA_XC_CAM_B3LYP",
}
MOLECULES = {"formaldehyde": ("h2co.xyz", 1), "nh2": ("nh2.xyz", 2)}


def pairs(w, spaces):
    """Top three (spin, i, a_abs, weight) with weight > 0.1."""
    out, off = [], 0
    for s, (nocc, nvir) in enumerate(spaces):
        for ia in range(nocc * nvir):
            if w[off + ia] > 0.1:
                spin = None if len(spaces) == 1 else ("alpha", "beta")[s]
                out.append([spin, ia // nvir, nocc + ia % nvir, float(w[off + ia])])
        off += nocc * nvir
    out.sort(key=lambda p: -p[3])
    return out[:3]


def solve(a, b, casida):
    """Lowest roots, X and Y columns with X.X - Y.Y = 1."""
    if not casida:
        w, x = np.linalg.eigh(0.5 * (a + a.T))
        return w[:NSTATES], x[:, :NSTATES], np.zeros_like(x[:, :NSTATES])
    n = a.shape[0]
    w, xpy, _ = dense_casida_or_unstable(a.reshape(n, 1, n, 1), b.reshape(n, 1, n, 1))
    w, xpy = w[:NSTATES], xpy[:, :NSTATES]
    xmy = (a + b) @ xpy / w[None, :]
    return w, 0.5 * (xpy + xmy), 0.5 * (xpy - xmy)


def run_case(key):
    fname, mult = MOLECULES[key]
    atoms = read_xyz(MOLDIR / fname)
    unrestricted = mult > 1
    mol = make_open_shell_mol(atoms, mult) if unrestricted else make_mol(atoms, BASIS)
    mol.max_memory = MAX_MEMORY_MB
    b_coul = ri_factor_op(mol, RESPONSE_AUX, 0.0)
    rec = {
        "molecule": key,
        "xyz": f"testdata/molecules/{fname}",
        "multiplicity": mult,
        "basis": BASIS,
        "response_aux": RESPONSE_AUX,
        "pyscf_version": PYSCF_VERSION,
        "generator": "scripts/validation/gen_tddft_character_refs.py",
        "cases": {},
    }
    for name, xc in FUNCTIONALS.items():
        mf, omega = run_scf(mol, xc, None, unrestricted)
        b_erf = {omega: ri_factor_op(mol, RESPONSE_AUX, omega)} if omega else {}
        ri = RiAo2mo(b_coul, b_erf)
        small_grid_blocks(mf)
        if unrestricted:
            na, nb = mol.nelec
            nmo = mf.mo_coeff[0].shape[1]
            spaces = [(na, nmo - na), (nb, nmo - nb)]
            a, b, _ = full_ab(*with_ri(tdscf.uhf, ri, lambda: tdscf.uhf.get_ab(mf)))
        else:
            nocc = int((mf.mo_occ > 0).sum())
            spaces = [(nocc, mf.mo_occ.size - nocc)]
            a4, b4 = with_ri(tdscf.rhf, ri, lambda: tdscf.rhf.get_ab(mf))
            n = a4.shape[0] * a4.shape[1]
            a, b = a4.reshape(n, n), b4.reshape(n, n)
        case = {}
        for method in ("tda", "casida"):
            w, x, y = solve(a, b, method == "casida")
            td = (
                mf.TDA() if method == "tda" else mf.TDHF() if xc is None else mf.TDDFT()
            )
            xy = []
            for k in range(len(w)):
                if unrestricted:
                    da = spaces[0][0] * spaces[0][1]
                    xs = tuple(
                        v.reshape(no, nv)
                        for v, (no, nv) in zip((x[:da, k], x[da:, k]), spaces)
                    )
                    ys = tuple(
                        v.reshape(no, nv)
                        for v, (no, nv) in zip((y[:da, k], y[da:, k]), spaces)
                    )
                    xy.append((xs, ys if method == "casida" else (0, 0)))
                else:
                    no, nv = spaces[0]
                    s = np.sqrt(0.5)
                    xy.append(
                        (
                            s * x[:, k].reshape(no, nv),
                            s * y[:, k].reshape(no, nv) if method == "casida" else 0,
                        )
                    )
            td.xy = xy
            td.e = w
            dip = td.transition_dipole()
            weights = (x * x - y * y).T
            sums = weights.sum(axis=1)
            assert np.allclose(sums, 1.0, atol=1e-10), sums
            # PySCF's oscillator strength from the same amplitudes: the
            # reference dipoles carry its convention.
            f = td.oscillator_strength(gauge="length")
            assert np.allclose(f, 2.0 / 3.0 * w * (dip**2).sum(axis=1), atol=1e-12)
            case[method] = {
                "omega_ev": [float(v * HARTREE2EV) for v in w],
                "transition_dipole": [[float(c) for c in d] for d in dip],
                "osc": [float(v) for v in f],
                "dominant_pairs": [pairs(weights[k], spaces) for k in range(len(w))],
                "weight_sum": [float(v) for v in sums],
            }
            print(
                f"  {key}/{name}/{method}: {case[method]['omega_ev'][:3]}",
                file=sys.stderr,
            )
        rec["cases"][name] = case
    return rec


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for key in MOLECULES:
        rec = run_case(key)
        path = OUTDIR / f"{key}_{BASIS}.json"
        path.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"wrote {path.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()
