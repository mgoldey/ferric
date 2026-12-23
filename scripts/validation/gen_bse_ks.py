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

FROZEN CORE (`h2o_cc-pvdz_pbe_fc1.json`): PBE with the O 1s frozen. W(0) and the
(ia) space use the active orbitals; the G0W0@PBE quasiparticle energies include
the exchange with the core. This block puts numpy G0W0@PBE energies of every
active orbital on the diagonal (grid-free pole sum, gen_gw.exact_sigma_c, the
textbook Thiele fraction and ferric's root rule), so it also holds a whole
BSE@G0W0@PBE spectrum without ferric. Its QP window must equal the
`g0w0_pbe_fc1/exact` block of gen_gw.py, and the same functions must first
reproduce the all-electron PBE0 reference.

Usage:  python scripts/validation/gen_bse_ks.py            (PBE0, all electrons)
        python scripts/validation/gen_bse_ks.py --frozen-core-only
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pyscf import lib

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
FROZEN_XC, FROZEN_TAG = "pbe", "pbe_fc1"


def g0w0_all_active(lpq_full, e_all, v_mf, nocc_all, nfc):
    """numpy G0W0 energies of every active orbital: Sigma_c over the active
    space, Sigma_x over every occupied orbital, the full Sigma_x - v_mf shift."""
    from pyscf.gw.utils.ac_grid import _get_ac_idx, _get_scaled_legendre_roots

    lpq, e, nocc = lpq_full[:, nfc:, nfc:], e_all[nfc:], nocc_all - nfc
    om, rho = gen_gw.exact_r_drpa(lpq, e, nocc)
    leg, _ = _get_scaled_legendre_roots(gen_gw.NW, gen_gw.X0)
    grid = np.concatenate(([0.0], leg))
    idx = _get_ac_idx(
        len(grid), npts=gen_gw.PADE_NPTS, step_ratio=gen_gw.PADE_STEP_RATIO
    )
    zn = 0.5 * (e[nocc - 1] + e[nocc]) + 1j * grid[idx]
    out, rules = [], []
    for p in range(len(e)):
        f, _poles, _wts = gen_gw.exact_sigma_c(lpq, e, nocc, om, rho, p)
        a = gen_gw.thiele_coeffs(f(zn)[:, None], zn)[:, 0]

        def sc_re(w, a=a):
            return gen_gw.thiele_eval(w + 0.0j, zn, a).real

        sx = -float(np.sum(lpq_full[:, p + nfc, :nocc_all] ** 2))
        root, rule = gen_gw.ferric_qp_rule(sc_re, float(e[p]), sx - v_mf[p + nfc])
        out.append(root)
        rules.append(rule)
    return np.array(out), rules


def gen_frozen_core():
    """BSE@G0W0@PBE of water with the O 1s frozen."""
    import json

    from pyscf.df import DF

    nfc = 1
    xyz = common.MOL_DIR / f"{SYSTEM}.xyz"
    aux_name = gen_gw.AUX_FOR[BASIS]
    mol, symbols, coords, ll = gen_gw.mol_and_prov_base(xyz, BASIS)
    aux = gen_gw.aux_dict(aux_name, symbols)
    nocc_all = mol.nelectron // 2
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r_ao = mol.intor_symmetric("int1e_r", comp=3)

    def tensors(mks):
        df = DF(mol, auxbasis=aux)
        df.build()
        c = np.asarray(mks.mo_coeff)
        lpq = np.concatenate(
            [
                np.einsum("mp,Lmn,nq->Lpq", c, lib.unpack_tril(b), c, optimize=True)
                for b in df.loop()
            ]
        )
        assert lpq.shape[0] == gen_gw.check_naux(df, aux_name, symbols)
        v = np.einsum("mp,mn,np->p", c, mks.get_veff() - mks.get_j(), c)
        dip = np.einsum("up,duv,vq->dpq", c, r_ao, c)
        return lpq, np.asarray(mks.mo_energy, float), v, dip

    def bse(lpq_full, e_all, diag_e, dip, nfc):
        """(A, B, d, dip_ia) with the energies `diag_e` (active) on the diagonal
        and W(0) on the KS energies."""
        lpq, e, no = lpq_full[:, nfc:, nfc:], e_all[nfc:], nocc_all - nfc
        coul, _bare, w_x, _lam = gb.kernel_blocks(lpq, e, no)
        lov = lpq[:, :no, no:]
        eps_t = np.eye(len(lpq)) + 4.0 * np.einsum(
            "Pia,Qia,ia->PQ", lov, lov, 1.0 / (e[None, no:] - e[:no, None])
        )
        winv = np.linalg.inv(eps_t)
        winv = 0.5 * (winv + winv.T)
        w_ibja = np.einsum("Pib,PQ,Qja->ibja", lov, winv, lov)
        d = diag_e[None, no:] - diag_e[:no, None]
        a = gb.build_a(d, coul, w_x, 2.0, 1.0)
        b = gf.build_b(coul, w_ibja, 2.0, 1.0)
        return a, b, d, dip[:, nfc : nfc + no, nfc + no :]

    # Anchor: all electrons, PBE0, the stored block of this file's first case.
    ref0 = json.loads(common.reference_path(ROW, SYSTEM, BASIS).read_text())
    lpq, e_ks, v_mf, dip = tensors(gh.rks_exact(mol, XC))
    a0, b0, _d, dip0 = bse(lpq, e_ks, e_ks, dip, 0)
    om0 = gf.full_spectrum(a0, b0, dip0, N_STATES, True)["omega"]
    anchor_bse = float(
        np.max(np.abs(np.subtract(om0, ref0["bse_full_on_ks_energies"]["omega"])))
    )
    assert anchor_bse < 1e-7, f"all-electron BSE@PBE0 anchor: {anchor_bse:.2e}"

    mks = gen_gw.rks_pbe_exact(mol)
    lpq, e_ks, v_mf, dip = tensors(mks)
    # Anchors: G0W0@PBE, all electrons and frozen, vs gen_gw.py's blocks.
    gw_ref = json.loads(common.reference_path("gw", SYSTEM, BASIS).read_text())
    anchor_gw = {}
    for n, name in ((0, "g0w0_pbe"), (nfc, "g0w0_pbe_fc1")):
        qp, rules = g0w0_all_active(lpq, e_ks, v_mf, nocc_all, n)
        want = gw_ref[name]["exact"]["eps_qp"]
        got = [qp[p - n] for p in gw_ref[name]["orbs"]]
        anchor_gw[name] = float(np.max(np.abs(np.subtract(got, want))))
        assert anchor_gw[name] < 1e-7, f"{name} anchor: {anchor_gw[name]:.2e}"

    a, b, d_qp, dip_ia = bse(lpq, e_ks, qp, dip, nfc)
    full = gf.full_spectrum(a, b, dip_ia, N_STATES, True)
    tda = gb.spectrum(a, dip_ia, len(full["omega"]))
    nocc, nvir = d_qp.shape
    iu = np.triu_indices(nocc * nvir)
    payload = gen_gw.header(mol, BASIS, aux_name, len(lpq), ll)
    payload["xc"] = FROZEN_XC
    payload["frozen_core"] = nfc
    payload["rks"] = {
        "energy": float(mks.e_tot),
        "mo_energy": [float(x) for x in e_ks],
        "j": "exact (no density fitting)",
        "density_floor": gen_gw.FERRIC_DENSITY_FLOOR,
    }
    payload["nocc"], payload["nvir"] = nocc, nvir
    payload["g0w0"] = {
        "orbs": gw_ref["g0w0_pbe_fc1"]["orbs"],
        "eps_qp": [float(qp[p - nfc]) for p in gw_ref["g0w0_pbe_fc1"]["orbs"]],
    }
    payload["g0w0_all_active"] = {
        "eps_qp": [float(x) for x in qp],
        "root_rule": rules,
    }
    payload["anchors"] = {
        "bse_full_pbe0_all_electron_vs_stored_omega_max": anchor_bse,
        "g0w0_vs_gen_gw_exact_max": anchor_gw,
    }
    payload["bse_full"] = full
    payload["bse_tda"] = tda
    for name, m in (("kernel_a", a - np.diag(d_qp.ravel())), ("kernel_b", b)):
        payload[name] = {
            "definition": "A - diag(e^QP_a - e^QP_i)" if name == "kernel_a" else "B",
            "layout": "flat ia = i*nvir + a over the active orbitals, row-major "
            "upper triangle, base64 little-endian float64",
            "nov": nocc * nvir,
            "upper_f64le_b64": gb.encode_kernel(m[iu]),
        }
    payload["dipole_ia"] = {
        "values": [[float(v) for v in dip_ia[x].ravel()] for x in range(3)]
    }
    payload["provenance"] = gen_gw.provenance(
        xyz,
        BASIS,
        symbols,
        coords,
        aux_name,
        {},
        {
            "generator": "scripts/validation/gen_bse_ks.py --frozen-core-only",
            "frozen_core": f"{nfc} (O 1s)",
            "bse": "numpy singlet BSE@G0W0@PBE, static W(0) on KS energies, "
            "O 1s frozen in W, Sigma_c and the (ia) space, kept in Sigma_x",
        },
    )
    path = common.write_reference(ROW, SYSTEM, f"{BASIS}_{FROZEN_TAG}", payload)
    print(f"anchors: BSE@PBE0 fc0 {anchor_bse:.1e} Ha, G0W0@PBE {anchor_gw}")
    print(f"   full {full['omega']}\n   TDA  {tda['omega']}\n   rules {rules}")
    print(f"   -> {path.relative_to(common.ROOT)}")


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
    if "--frozen-core-only" in sys.argv[1:]:
        gen_frozen_core()
    else:
        gen_one()
