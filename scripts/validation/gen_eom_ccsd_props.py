"""References for the EOM-CCSD singlet transition properties
(ferric-cc/src/eom_ccsd_props.rs).

Consumer: crates/ferric-cc/tests/eom_ccsd_props.rs.
Output:   testdata/reference/validation/eom_ccsd_props/<system>_<basis>.json

Like-for-like density fitting as gen_cc.py: exact-integral PySCF RHF with
ferric's bundled orbital basis and geometry, then every correlation integral
from one DF factorization with ferric's bundled auxiliary basis.

* Two correlated electrons (H2, HeH+, LiH with 1s frozen): full CI in the
  active space on the same integrals (`pyscf.fci`, `trans_rdm1`). CCSD is exact
  there, so ferric's omega and f must equal these.
* Many electrons (H2O, LiH): PySCF has no EOM-EE transition moments (its
  `cc.eom_rccsd` has no left or transition-density routine for EE), so the
  moments come from `BruteForce` of the prototype
  `scripts/prototypes/eom_ccsd_props_proto.py`: H-bar, Lambda, left and right
  vectors and the moments from FCI-space operators, sharing no intermediate or
  formula with ferric.
* Ground-state dipole: PySCF `solve_lambda` + `make_rdm1` (all electrons), and a
  finite-field derivative of the CCSD energy at fixed orbitals.

Degenerate roots are grouped; each group stores the excitation energy, its size
and, per Cartesian component, sum_k <0~|x|k><k~|x|0>.

Run (about five minutes on a loaded machine):
    uv run --no-sync python scripts/validation/gen_eom_ccsd_props.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))

import common  # noqa: E402
import gen_cc  # noqa: E402

ROW = "eom_ccsd_props"
AUX = "cc-pvdz-ri"
NROOTS = 5
# system, basis, charge, frozen orbitals
CASES = [
    ("h2", "cc-pvdz", 0, 0),
    ("heh", "cc-pvdz", 1, 0),
    ("lih", "6-31g", 0, 1),
    ("lih", "6-31g", 0, 0),
    ("h2o", "sto-3g", 0, 0),
    ("h2o", "6-31g", 0, 0),
]
# Systems whose determinant space is too large for the excited-state oracle:
# ground-state dipole only.
GROUND_ONLY = {("h2o", "6-31g")}
FD_STEP = 2e-4


def build(system, basis_name, charge, frozen):
    import numpy as np
    from pyscf import gto, scf

    import eom_ccsd_props_proto as proto

    xyz = common.MOL_DIR / f"{system}.xyz"
    symbols, coords = common.read_xyz(xyz)
    mol = common.build_pyscf_mol(xyz, basis_name, charge=charge)
    common.check_basis_like_for_like(mol, basis_name, symbols)
    aux_basis, aux_cart = common.pyscf_basis(AUX, symbols)
    assert not aux_cart
    auxmol = gto.M(
        atom=common.pyscf_atom_bohr(symbols, coords),
        unit="Bohr",
        basis=aux_basis,
        charge=charge,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.conv_tol = gen_cc.SCF_CONV_TOL
    mf.conv_tol_grad = gen_cc.SCF_CONV_TOL_GRAD
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged
    b_ao, _, _ = gen_cc.df_factor(mol, auxmol)
    eri, _ = gen_cc.mo_eri(b_ao, mf.mo_coeff[:, frozen:])
    case = proto.Case.__new__(proto.Case).setup(mol, mf, np.asarray(eri), frozen)
    return case, xyz, symbols, coords


def groups_from_fci(case):
    """(omega, degeneracy, per-component sum) of the singlet full-CI states."""
    import numpy as np
    from pyscf.fci import direct_spin1, spin_op

    import eom_ccsd_props_proto as proto

    norb, ne = case.no + case.nv, (case.no, case.no)
    e, c = direct_spin1.kernel(
        case.h1, case.eri, norb, ne, nroots=40, tol=1e-14, max_space=100
    )
    singlets = [
        k
        for k in range(1, len(e))
        if abs(spin_op.spin_square(c[k], norb, ne)[0]) < 1e-6
    ]
    w = np.array([e[k] - e[0] for k in singlets])
    out = []
    for cl in proto.clusters(w, NROOTS):
        s = np.zeros(3)
        for k in cl:
            tdm = direct_spin1.trans_rdm1(c[0], c[singlets[k]], norb, ne)
            s += np.array([np.sum(tdm * d) ** 2 for d in case.dip])
        out.append((w[cl[0]], len(cl), s))
    return out


def groups_from_brute_force(case):
    """The same from operators in the determinant space."""
    import numpy as np

    import eom_ccsd_props_proto as proto

    bf = proto.BruteForce(case.h1, case.eri, case.no, case.t1, case.t2)
    a, eta, _, omega = bf.solve()
    assert np.abs(omega).max() < 1e-8
    lam = np.linalg.solve(a.T, -eta)
    w, r, left = proto.eigen(a)
    out = []
    for cl in proto.clusters(w, NROOTS):
        s = np.zeros(3)
        for k in cl:
            for x, d in enumerate(case.dip):
                m0k, mk0 = bf.moments(d, lam, r[:, k], left[:, k])
                s[x] += m0k * mk0
        out.append((w[cl[0]], len(cl), s))
    return out


def ground_dipole(case):
    """(nuclear - electronic) from PySCF's Lambda density, checked against a
    finite field."""
    import numpy as np

    no = case.no
    case.mycc.solve_lambda(eris=case.eris)
    rdm = case.mycc.make_rdm1(with_frozen=False)
    electronic = np.array([np.sum(rdm * d) for d in case.dip])
    base = np.diag(case.e)
    deriv = []
    for d in case.dip:
        es = []
        for s in (-2, -1, 1, 2):
            mycc, _ = case.run_cc(base + s * FD_STEP * d)
            es.append(2 * s * FD_STEP * np.trace(d[:no, :no]) + mycc.e_corr)
        deriv.append((es[0] - 8 * es[1] + 8 * es[2] - es[3]) / (12 * FD_STEP))
    diff = float(np.max(np.abs(electronic - deriv)))
    assert diff < 1e-7, diff
    return case.nuclear_dipole() - case.core_dip - electronic, diff


def run_case(system, basis_name, charge, frozen):
    case, xyz, symbols, coords = build(system, basis_name, charge, frozen)
    two_electrons = case.no == 1
    mu, fd = ground_dipole(case)
    payload = {
        "system": system,
        "basis": basis_name,
        "aux_basis": AUX,
        "charge": charge,
        "frozen_core": frozen,
        "ccsd": {"e_corr": float(case.mycc.e_corr)},
        "ground_state_dipole": [float(x) for x in mu],
        "ground_state_dipole_finite_field_error": fd,
        "moment_source": None,
        "groups": [],
    }
    if (system, basis_name) not in GROUND_ONLY:
        payload["moment_source"] = "full CI" if two_electrons else "determinant space"
        groups = (groups_from_fci if two_electrons else groups_from_brute_force)(case)
        payload["groups"] = [
            {
                "omega": float(w),
                "degeneracy": deg,
                "moment_products": [float(x) for x in s],
                "oscillator_strength": float(2.0 / 3.0 * w * s.sum()),
            }
            for w, deg, s in groups
        ]
    payload["provenance"] = common.provenance(
        code="PySCF + numpy",
        version=__import__("pyscf").__version__,
        keywords={
            "reference": "scf.RHF, exact 4-index J/K",
            "correlation_integrals": "DF, B = L^-1 (P|mn) as gen_cc.py",
            "fock": "diag(RHF mo_energy)",
            "moments": payload["moment_source"],
            "dipole": "cc.CCSD solve_lambda + make_rdm1, finite field",
        },
        basis_name=basis_name,
        xyz_path=xyz,
        coords_bohr=coords,
        symbols=symbols,
        aux=AUX,
        frozen_core=frozen,
        scf_conv=gen_cc.SCF_CONV_TOL,
        generator="scripts/validation/gen_eom_ccsd_props.py",
    )
    return payload


def main() -> int:
    for system, basis_name, charge, frozen in CASES:
        payload = run_case(system, basis_name, charge, frozen)
        name = f"{system}_fc{frozen}" if frozen else system
        path = common.write_reference(ROW, name, basis_name, payload)
        print(
            f"{name}/{basis_name}: mu={payload['ground_state_dipole']} "
            f"f={[round(g['oscillator_strength'], 6) for g in payload['groups']]}",
            flush=True,
        )
        print("wrote", path.relative_to(common.ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
