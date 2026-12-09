#!/usr/bin/env python3
"""PySCF references for ferric's direct-RPA (Hartree-kernel) response.

Output: testdata/reference/validation/tddft_drpa/<mol>_<basis>.json, read by
crates/ferric-tddft/tests/validation_drpa.rs.

The direct RPA (dRPA, "TD-Hartree") response keeps only the orbital-energy
differences and the Coulomb term:

    A = delta_ij delta_ab (e_a - e_i) + 2 (ia|jb),    B = 2 (ia|jb)

(singlets; no exact exchange, no f_xc), on an HF or KS reference.

TWO INDEPENDENT REFERENCES per case, which must agree to 1e-9 Ha before
anything is written:

1. PySCF's own `pyscf.tdscf.rhf.get_ab` run on an RKS object whose functional
   is `0*LDA_X` (zero exchange fraction, zero f_xc), carrying the reference's
   orbitals. Nothing of the A/B assembly is ferric's or this script's.
2. A direct construction from RI factors (`hf_part_ab` with hyb = 0 of
   gen_tddft_refs.py).

Like gen_tddft_refs.py, the response (pq|rs) is built by the SAME
Coulomb-metric RI ferric uses (ao2mo.general replaced), so the comparison has
no RI residual; the exact-ERI numbers are stored for information.

Usage (repo root):
    OPENBLAS_NUM_THREADS=1 python scripts/validation/gen_drpa_refs.py [mol [basis]]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_tddft_refs as g
from pyscf import dft, tdscf

OUTDIR = g.ROOT / "testdata" / "reference" / "validation" / "tddft_drpa"
REFERENCES = {"HF": None, "PBE": "GGA_X_PBE,GGA_C_PBE"}


def zero_kernel_ks(mf):
    """An RKS object with a zero kernel and `mf`'s converged orbitals."""
    ks = dft.RKS(mf.mol)
    ks.xc = "0*LDA_X"
    ks.grids.atom_grid = g.MAIN_GRID
    ks.grids.prune = None
    ks.grids.radii_adjust = dft.radi.becke_atomic_radii_adjust
    ks.mo_coeff, ks.mo_occ, ks.mo_energy = mf.mo_coeff, mf.mo_occ, mf.mo_energy
    ks.converged = True
    return ks


def get_ab_ri_ks(ks, b_ao):
    real = tdscf.rhf.ao2mo
    tdscf.rhf.ao2mo = g.RiAo2mo(b_ao)
    try:
        return tdscf.rhf.get_ab(ks)
    finally:
        tdscf.rhf.ao2mo = real


def run_case(mol_key, basis):
    atoms = g.read_xyz(g.MOLDIR / g.MOLECULES[mol_key])
    mol = g.make_mol(atoms, basis)
    aux = g.BASES[basis]
    b_ao = g.ri_factor(mol, aux)
    rec = {
        "molecule": mol_key,
        "xyz": f"testdata/molecules/{g.MOLECULES[mol_key]}",
        "basis": basis,
        "response_aux": aux,
        "scf_jk_aux": g.SCF_JK_AUX,
        "grid": {
            "atom_grid": list(g.MAIN_GRID),
            "prune": None,
            "radii_adjust": "becke",
        },
        "nstates": g.NSTATES,
        "pyscf_version": g.PYSCF_VERSION,
        "generator": "scripts/validation/gen_drpa_refs.py",
        "note": "direct RPA: A = de + 2(ia|jb), B = 2(ia|jb); dense solves; response "
        "(pq|rs) by Coulomb-metric RI over response_aux",
        "cases": {},
    }
    for name, xc in REFERENCES.items():
        print(f"  {mol_key}/{basis}/{name}", file=sys.stderr)
        mf = g.run_scf(mol, xc)
        nocc = int((mf.mo_occ > 0).sum())
        nvir = mf.mo_occ.size - nocc
        a, b = get_ab_ri_ks(zero_kernel_ks(mf), b_ao)
        a2, b2 = g.hf_part_ab(mf, b_ao, 0.0)
        assert np.abs(a - a2).max() < 1e-9 and np.abs(b - b2).max() < 1e-9, (
            "PySCF zero-kernel A/B and the direct construction disagree"
        )
        w_tda, x_tda = g.dense_tda(a)
        w_cas, xpy = g.dense_casida(a, b)
        # information: exact 4-index ERIs
        ks = zero_kernel_ks(mf)
        a_ex, b_ex = tdscf.rhf.get_ab(ks)
        w_tda_ex, _ = g.dense_tda(a_ex)
        w_cas_ex, _ = g.dense_casida(a_ex, b_ex)
        # the full (exchange-bearing) problem, to show the reference tells them apart
        a_full, _ = g.get_ab_ri(mf, b_ao) if xc is None else (None, None)
        entry = {
            "xc_pyscf": xc,
            "e_scf": float(mf.e_tot),
            "nocc": nocc,
            "nvir": nvir,
            "tda": {
                **g.states(mf, w_tda, x_tda, nocc, nvir),
                "omega_ev_exact_eri": [
                    float(v * g.HARTREE2EV) for v in w_tda_ex[: g.NSTATES]
                ],
            },
            "casida": {
                **g.states(mf, w_cas, xpy, nocc, nvir),
                "omega_ev_exact_eri": [
                    float(v * g.HARTREE2EV) for v in w_cas_ex[: g.NSTATES]
                ],
            },
        }
        if a_full is not None:
            w_cis, _ = g.dense_tda(a_full)
            entry["cis_omega_ev"] = [
                float(v * g.HARTREE2EV) for v in w_cis[: g.NSTATES]
            ]
        rec["cases"][name] = entry
        print(
            f"    TDA {[round(v, 4) for v in entry['tda']['omega_ev'][:4]]}\n"
            f"    CAS {[round(v, 4) for v in entry['casida']['omega_ev'][:4]]}",
            file=sys.stderr,
        )
    return rec


def main(argv):
    mols = [argv[1]] if len(argv) > 1 else ["water", "formaldehyde"]
    bases = [argv[2]] if len(argv) > 2 else ["6-31g"]
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for m in mols:
        for b in bases:
            rec = run_case(m, b)
            path = OUTDIR / f"{m}_{b}.json"
            path.write_text(json.dumps(rec, indent=1) + "\n")
            print(f"wrote {path.relative_to(g.ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv)
