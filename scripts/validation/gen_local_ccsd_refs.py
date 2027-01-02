#!/usr/bin/env python3
"""Canonical closed-shell CCSD and linearized CCSD references.

Linearized CCSD keeps the terms of the CCSD equations of order 0 and 1 in
(t1, t2); it is CEPA(0). No orbital is frozen, RHF is not density fitted, and
both programs read ferric's bundled basis data, as in gen_local_ccd_refs.py.

    pyscf-python gen_local_ccsd_refs.py pyscf OUT.json
        RI-CCSD and RI-LCCSD. PySCF has no LCCSD: its own amplitude update is a
        polynomial of degree 4 in the amplitudes, and five evaluations give the
        part of order 0 and 1 to rounding.
    psi4-python gen_local_ccsd_refs.py psi4 OUT.json
        `ccsd` and `cepa(0)` (fnocc) with conventional integrals.
    pyscf-python gen_local_ccsd_refs.py prototype OUT.json
        the equations of cc_local_ccsd_sympy.py on factors of the conventional
        integrals, in orbitals turned at random inside the occupied and the
        virtual space, to compare with the psi4 numbers.

Each run adds its program's numbers to OUT.json (energies in Hartree).
"""

import json
import pathlib
import sys

from gen_local_ccd_refs import CASES, psi4_basis, pyscf_basis, xyz_body

CONVENTIONAL = ("water", "methane")


def pyscf_reference(xyz, basis):
    from pyscf import gto, scf

    mol = gto.M(
        atom=xyz_body(xyz), basis=pyscf_basis(basis, xyz), unit="Angstrom", verbose=0
    )
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mol, mf


def run_pyscf(xyz, basis, aux):
    import numpy as np
    import pyscf
    from pyscf import cc

    _, mf = pyscf_reference(xyz, basis)
    mycc = cc.CCSD(mf).density_fit(auxbasis=pyscf_basis(aux, xyz))
    mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle = 1e-11, 1e-9, 200
    eris = mycc.ao2mo()
    mycc.kernel(eris=eris)
    assert mycc.converged
    out = {"version": pyscf.__version__, "e_rhf": mf.e_tot, "e_ccsd": mycc.e_corr}
    update = mycc.update_amps

    def linear_update(t1, t2, eris):
        at = {x: update(x * t1, x * t2, eris) for x in (-2, -1, 0, 1, 2)}
        return tuple(
            at[0][k] + 2 / 3 * (at[1][k] - at[-1][k]) - 1 / 12 * (at[2][k] - at[-2][k])
            for k in (0, 1)
        )

    mycc.update_amps = linear_update
    _, t1, t2 = mycc.init_amps(eris)
    _, t1, t2 = mycc.kernel(t1=t1, t2=t2, eris=eris)
    assert mycc.converged
    out["e_lccsd"] = mycc.energy(np.zeros_like(t1), t2, eris)
    return out


def run_psi4(xyz, basis, _aux):
    import psi4

    psi4.core.set_output_file("/dev/null", False)
    psi4.set_num_threads(3)
    psi4.set_memory("2 GB")
    out = {"version": psi4.__version__}
    for method, key in (("ccsd", "CCSD"), ("cepa(0)", "CEPA(0)")):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.geometry(
            xyz_body(xyz) + "\nsymmetry c1\nno_reorient\nno_com\nunits angstrom"
        )
        psi4.basis_helper(psi4_basis(basis, xyz), name="ferric_orbital")
        psi4.set_options(
            {
                "scf_type": "pk",
                "mp2_type": "conv",
                "cc_type": "conv",
                "ci_type": "conv",
                "qc_module": "fnocc",
                "freeze_core": "false",
                "e_convergence": 1e-10,
                "r_convergence": 1e-8,
                "d_convergence": 1e-10,
                "maxiter": 200,
            }
        )
        psi4.energy(method)
        name = {"ccsd": "e_ccsd", "cepa(0)": "e_lccsd"}[method]
        out[name] = psi4.variable(f"{key} CORRELATION ENERGY")
        out["e_rhf"] = psi4.variable("SCF TOTAL ENERGY")
    return out


def run_prototype(xyz, basis, _aux):
    from types import SimpleNamespace

    import numpy as np

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from local_ccd_proto import swapv
    from local_ccsd_proto import METHODS, solve

    mol, mf = pyscf_reference(xyz, basis)
    nao, no = mol.nao, mol.nelectron // 2
    nv = nao - no
    g = mol.intor("int2e").reshape(nao**2, nao**2)
    lam, vec = np.linalg.eigh(0.5 * (g + g.T))
    b_ao = (vec * np.sqrt(np.clip(lam, 0.0, None))).T.reshape(-1, nao, nao)
    b_ao = b_ao[lam > 1e-14]
    rng = np.random.default_rng(3)
    turn = [np.linalg.qr(rng.normal(size=(n, n)))[0] for n in (no, nv)]
    c = mf.mo_coeff @ np.block(
        [[turn[0], np.zeros((no, nv))], [np.zeros((nv, no)), turn[1]]]
    )
    f = c.T @ mf.get_fock() @ c
    b = np.einsum("Pmn,mp,nq->Ppq", b_ao, c, c, optimize=True)
    s = SimpleNamespace(no=no, nv=nv, foo=f[:no, :no], fvv=f[no:, no:])
    s.boo, s.bov, s.bvv = b[:, :no, :no], b[:, :no, no:], b[:, no:, no:]
    flat = s.bov.reshape(len(b), -1)
    s.V = flat.T @ flat
    s.Vx = swapv(s.V, no, nv)
    s.eo, s.uo = np.linalg.eigh(s.foo)
    s.ev, s.uv = np.linalg.eigh(s.fvv)
    return {f"e_{m}": solve(s, 0.0, m, tol=1e-10)["e_corr"] for m in METHODS}


def main():
    program, out_path = sys.argv[1], pathlib.Path(sys.argv[2])
    run = {"pyscf": run_pyscf, "psi4": run_psi4, "prototype": run_prototype}[program]
    data = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name, xyz, basis, aux in CASES:
        if program != "pyscf" and name not in CONVENTIONAL:
            continue
        entry = data.setdefault(name, {"xyz": xyz, "basis": basis, "aux": aux})
        entry[program] = run(xyz, basis, aux)
        print(program, name, entry[program], flush=True)
        out_path.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
