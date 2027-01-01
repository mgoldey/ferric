#!/usr/bin/env python3
"""Canonical closed-shell RI-CCD and RI-LCCD references from PySCF and Psi4.

Both use an exact (non density-fitted) RHF and the given RI auxiliary basis
for the correlation integrals, as ferric's run_ccd does, with no orbital
frozen. Both programs are given ferric's bundled orbital and auxiliary basis
data (their own 6-31G differs from it by 2e-5 in one carbon coefficient,
1.7e-8 Ha in butane). PySCF: DF-CCSD with t1 held at zero (CCD). Psi4: `ccd` and `lccd`
with cc_type df (DFOCC).

    pyscf-python gen_local_ccd_refs.py pyscf OUT.json
    psi4-python  gen_local_ccd_refs.py psi4  OUT.json

Each run adds its program's numbers to OUT.json (energies in Hartree).
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASES = [
    # (name, xyz, basis, aux)
    ("water", "testdata/molecules/water.xyz", "cc-pvdz", "cc-pvdz-ri"),
    ("methane", "testdata/molecules/methane.xyz", "cc-pvdz", "cc-pvdz-ri"),
    ("alkane_4", "testdata/molecules/alkane_4.xyz", "6-31g", "cc-pvdz-ri"),
]


def xyz_body(path):
    lines = (ROOT / path).read_text().strip().split("\n")
    n = int(lines[0])
    return "\n".join(lines[2 : 2 + n])


def shells(name, symbol):
    """[(l, [(exponent, coefficient), ...])] of ferric's bundled basis."""
    path = ROOT / "crates/ferric-core/src/basis/bundled" / f"{name}.json"
    z = {"H": "1", "C": "6", "O": "8"}[symbol]
    out = []
    for sh in json.loads(path.read_text())["elements"][z]["electron_shells"]:
        ls, cols = sh["angular_momentum"], sh["coefficients"]
        if len(ls) == 1:
            ls = ls * len(cols)
        ex = [float(x) for x in sh["exponents"]]
        for ang, col in zip(ls, cols):
            prim = [(e, float(c)) for e, c in zip(ex, col) if float(c) != 0.0]
            out.append((ang, prim))
    return sorted(out, key=lambda s: s[0])


def symbols(xyz):
    return sorted({line.split()[0] for line in xyz_body(xyz).split("\n")})


def pyscf_basis(name, xyz):
    return {
        el: [[ang] + [list(p) for p in prim] for ang, prim in shells(name, el)]
        for el in symbols(xyz)
    }


def psi4_basis(name, xyz):
    out = ["spherical", "****"]
    for el in symbols(xyz):
        out.append(f"{el} 0")
        for ang, prim in shells(name, el):
            out.append(f"{'SPDFGHI'[ang]} {len(prim)} 1.00")
            out += [f"  {e:.12E}  {c:.12E}" for e, c in prim]
        out.append("****")
    return "\n".join(out)


def run_pyscf(xyz, basis, aux):
    import numpy as np
    from pyscf import cc, gto, scf

    mol = gto.M(
        atom=xyz_body(xyz), basis=pyscf_basis(basis, xyz), unit="Angstrom", verbose=0
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    mycc = cc.CCSD(mf).density_fit(auxbasis=pyscf_basis(aux, xyz))
    mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle = 1e-11, 1e-9, 200
    update = mycc.update_amps

    def ccd_update(t1, t2, eris):
        _, t2new = update(np.zeros_like(t1), t2, eris)
        return np.zeros_like(t1), t2new

    mycc.update_amps = ccd_update
    eris = mycc.ao2mo()
    _, t1, t2 = mycc.init_amps(eris)
    mycc.kernel(t1=np.zeros_like(t1), t2=t2, eris=eris)
    assert mycc.converged
    import pyscf

    return {"version": pyscf.__version__, "e_rhf": mf.e_tot, "e_ccd": mycc.e_corr}


def run_psi4(xyz, basis, aux):
    import psi4

    psi4.core.set_output_file("/dev/null", False)
    psi4.set_num_threads(3)
    psi4.set_memory("2 GB")
    out = {"version": psi4.__version__}
    for method in ("ccd", "lccd"):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.geometry(
            xyz_body(xyz) + "\nsymmetry c1\nno_reorient\nno_com\nunits angstrom"
        )
        orb, ri = psi4_basis(basis, xyz), psi4_basis(aux, xyz)
        psi4.basis_helper(orb, name="ferric_orbital")
        psi4.basis_helper(ri, name="ferric_aux", key="DF_BASIS_CC", set_option=True)
        psi4.set_options(
            {
                "scf_type": "pk",
                "cc_type": "df",
                "freeze_core": "false",
                "qc_module": "occ",
                "e_convergence": 1e-10,
                "r_convergence": 1e-8,
                "cc_maxiter": 200,
                "d_convergence": 1e-10,
            }
        )
        psi4.energy(method)
        out["e_rhf"] = psi4.variable("SCF TOTAL ENERGY")
        out[f"e_{method}"] = psi4.variable(f"{method.upper()} CORRELATION ENERGY")
    return out


def main():
    program, out_path = sys.argv[1], pathlib.Path(sys.argv[2])
    run = {"pyscf": run_pyscf, "psi4": run_psi4}[program]
    data = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name, xyz, basis, aux in CASES:
        entry = data.setdefault(name, {"xyz": xyz, "basis": basis, "aux": aux})
        entry[program] = run(xyz, basis, aux)
        print(program, name, entry[program], flush=True)
        out_path.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
