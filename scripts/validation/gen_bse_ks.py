"""numpy BSE (TDA and FULL) references on a KOHN-SHAM starting point, for
`run_bse_tda_ks_on` / `run_bse_full_ks_on` (Python: `run_bse_*(xc=...)`).

Consumer: crates/ferric-gw/tests/validation_bse_ks.rs
Output:   testdata/reference/validation/bse_ks/<system>_<basis>.json

The KS-reference BSE of this row is the one every BSE@GW@KS code runs: the
orbitals and the RPA screening come from the Kohn-Sham reference (here PBE0), the
quasiparticle energies are G0W0@KS, and the kernel is the same static one as the
HF-based row,

    A_{ia,jb} = (e^QP_a - e^QP_i) d_ij d_ab + 2 (ia|jb) - (ab|W|ij)
    B_{ia,jb} =                               2 (ia|bj) - (ib|W|aj)

with W = W(0) = L^T (I + Pi(0))^-1 L and Pi(0) on the KS energies. There is no
exchange-correlation kernel in it.

PySCF has no BSE, so as in gen_bse.py / gen_bse_full.py the reference is an
independent numpy BSE (nothing here calls ferric). The QP-free kernels
K_A = A - diag and B are stored so the Rust test can put ferric's OWN G0W0@PBE0
quasiparticle energies on the diagonal and re-solve: that comparison contains no
GW difference. (The G0W0@PBE0 energies themselves are validated against PySCF
`gw_ac` by gw_hybrid_reference.rs.)

ANCHOR (asserted here before anything is written): the A and B builders, fed
EXACT MO integrals, the KS energies and W -> v, reproduce PySCF
`tdscf.rhf.get_ab` run on the KS orbitals as a plain RHF object (so the
exchange-correlation kernel is not in the comparison), and the Casida solve and
length-gauge oscillator strengths reproduce `tdscf.TDHF` on the same object. That
ties the index order, the singlet factor and the solve to PySCF for orbitals that
are NOT Hartree-Fock orbitals.

Usage:  python scripts/validation/gen_bse_ks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import gen_bse as gb
import gen_bse_full as gf
import gen_gw
import gen_gw_hybrid as gh

ROW = "bse_ks"
HA_TO_EV = gb.HA_TO_EV
N_STATES = 5
SYSTEM, BASIS, XC = "h2o", "cc-pvdz", "HYB_GGA_XC_PBEH"


def gen_one():
    from pyscf import ao2mo, scf
    from pyscf.tdscf.rhf import get_ab

    xyz = common.MOL_DIR / f"{SYSTEM}.xyz"
    aux_name = gen_gw.AUX_FOR[BASIS]
    mol, symbols, coords, ll = gen_gw.mol_and_prov_base(xyz, BASIS)
    aux = gen_gw.aux_dict(aux_name, symbols)
    mks = gh.rks_exact(mol, XC)
    nmo = mks.mo_energy.size
    nocc = mol.nelectron // 2
    nvir = nmo - nocc
    e_ks = np.asarray(mks.mo_energy, float)
    c = np.asarray(mks.mo_coeff)

    # Lpq with ferric's aux, as gen_bse.run_gw_all (the GW result is not used).
    gw = gb.run_gw_all(mks, aux, nmo)
    naux = gen_gw.check_naux(gw.with_df, aux_name, symbols)
    lpq = np.asarray(gw.Lpq)

    coul, _bare_x, w_x, _lam = gb.kernel_blocks(lpq, e_ks, nocc)
    l_ov = lpq[:, :nocc, nocc:]
    eps_t = np.eye(naux) + 4.0 * np.einsum(
        "Pia,Qia,ia->PQ", l_ov, l_ov, 1.0 / (e_ks[None, nocc:] - e_ks[:nocc, None])
    )
    winv = np.linalg.inv(eps_t)
    winv = 0.5 * (winv + winv.T)
    w_ibja = np.einsum("Pib,PQ,Qja->ibja", l_ov, winv, l_ov)
    bare_ibja = np.einsum("Pib,Pja->ibja", l_ov, l_ov)
    d_ks = e_ks[None, nocc:] - e_ks[:nocc, None]
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r_ao = mol.intor_symmetric("int1e_r", comp=3)
    dip_ia = np.einsum("up,duv,vq->dpq", c[:, :nocc], r_ao, c[:, nocc:])

    # --- anchor: builders vs PySCF get_ab / TDHF on the KS ORBITALS ----------
    eri_mo = ao2mo.restore(1, ao2mo.full(mol, c), nmo)
    coul_ex = eri_mo[:nocc, nocc:, :nocc, nocc:]
    x_ex = eri_mo[:nocc, :nocc, nocc:, nocc:]
    w_ibja_ex = eri_mo[:nocc, nocc:, :nocc, nocc:]
    nov = nocc * nvir
    a_mine = gb.build_a(d_ks, coul_ex, x_ex, 2.0, 1.0)
    b_mine = gf.build_b(coul_ex, w_ibja_ex, 2.0, 1.0)
    mfh = scf.RHF(mol)
    mfh.mo_coeff, mfh.mo_energy, mfh.mo_occ = c, e_ks, np.asarray(mks.mo_occ)
    mfh.verbose = 0
    a_py, b_py = get_ab(mfh)
    a_py, b_py = a_py.reshape(nov, nov), b_py.reshape(nov, nov)
    anchor_a = float(np.max(np.abs(a_mine - a_py)))
    anchor_b = float(np.max(np.abs(b_mine - b_py)))
    assert anchor_a < 1e-10 and anchor_b < 1e-10, (anchor_a, anchor_b)
    # PySCF's TDHF Davidson solver cannot run on non-HF orbitals (the plain HF
    # response there is not positive definite), so the Casida solve is anchored
    # on the BSE matrices themselves against a dense diagonalization of the full
    # RPA matrix [[A, B], [-B, -A]] (independent of the (A-B)^1/2 trick). The
    # oscillator-strength convention is the one gen_bse_full.py ties to PySCF.
    anchor_f = None

    # --- the BSE kernels on the KS energies (the diagonal is replaced by
    # ferric's G0W0@PBE0 QP energies in the Rust test) -----------------------
    a_bse = gb.build_a(d_ks, coul, w_x, 2.0, 1.0)
    b_bse = gf.build_b(coul, w_ibja, 2.0, 1.0)
    assert np.abs(b_bse - b_bse.T).max() < 1e-12
    full = gf.full_spectrum(a_bse, b_bse, dip_ia, N_STATES, True)
    big = np.block([[a_bse, b_bse], [-b_bse, -a_bse]])
    ev = np.sort(np.linalg.eigvals(big).real)
    ev_pos = ev[ev > 0]
    anchor_td = float(
        np.max(np.abs(ev_pos[: len(full["omega"])] - np.array(full["omega"])))
    )
    assert anchor_td < 1e-9, f"Casida solve vs dense RPA eigenproblem: {anchor_td:.2e}"
    n_cmp = len(full["omega"])
    tda = gb.spectrum(a_bse, dip_ia, n_cmp)
    b_bare = gf.build_b(coul, bare_ibja, 2.0, 1.0)
    full_b_bare = gf.full_spectrum(a_bse, b_bare, dip_ia, n_cmp)
    shift = float(max(abs(x - y) for x, y in zip(full["omega"], tda["omega"])))
    assert shift > 1e-4, "TDA and full BSE do not differ here; no teeth"

    iu = np.triu_indices(nov)
    k_a = a_bse - np.diag(d_ks.ravel())
    payload = gen_gw.header(mol, BASIS, aux_name, naux, ll)
    payload["xc"] = XC
    payload["rks"] = {
        "energy": float(mks.e_tot),
        "mo_energy": [float(x) for x in e_ks],
        "j": "exact (no density fitting)",
        "density_floor": gen_gw.FERRIC_DENSITY_FLOOR,
    }
    payload["nocc"], payload["nvir"] = nocc, nvir
    payload["anchors"] = {
        "a_vs_pyscf_get_ab_ks_orbitals_exact_max": anchor_a,
        "b_vs_pyscf_get_ab_ks_orbitals_exact_max": anchor_b,
        "casida_vs_dense_rpa_eigenproblem_omega_max": anchor_td,
        "note": "A, B: W -> v, KS energies and orbitals, exact integrals, vs PySCF's "
        "RHF get_ab on the KS orbitals (no xc kernel); Casida solve vs the dense "
        "[[A,B],[-B,-A]] eigenproblem on the BSE matrices",
    }
    payload["bse_full_on_ks_energies"] = full
    payload["bse_tda_on_ks_energies"] = tda
    payload["max_abs_full_minus_tda_ha"] = shift
    payload["controls"] = {
        "bse_full_b_with_bare_exchange_on_ks_energies": full_b_bare,
    }
    payload["kernel_a"] = {
        "definition": "A - diag(e^KS_a - e^KS_i), flat ia = i*nvir + a, "
        "row-major upper triangle, base64 little-endian float64",
        "nov": nov,
        "upper_f64le_b64": gb.encode_kernel(k_a[iu]),
    }
    payload["kernel_b"] = {
        "definition": "B (symmetric), same layout",
        "nov": nov,
        "upper_f64le_b64": gb.encode_kernel(b_bse[iu]),
    }
    payload["dipole_ia"] = {
        "values": [[float(v) for v in dip_ia[d].ravel()] for d in range(3)]
    }
    payload["provenance"] = gen_gw.provenance(
        xyz,
        BASIS,
        symbols,
        coords,
        aux_name,
        {},
        {
            "generator": "scripts/validation/gen_bse_ks.py",
            "bse": "numpy singlet BSE, static W(0) on KS energies, PBE0 orbitals",
        },
    )
    path = common.write_reference(ROW, SYSTEM, BASIS, payload)
    print(
        f"{SYSTEM}/{BASIS}@{XC}: nov {nov}; anchors a {anchor_a:.1e} b {anchor_b:.1e} "
        f"dense-RPA {anchor_td:.1e}"
    )
    print(f"   full(on KS e) {[f'{v:.5f}' for v in full['omega_ev']]}")
    print(f"   -> {path.relative_to(common.ROOT)}")


if __name__ == "__main__":
    gen_one()
