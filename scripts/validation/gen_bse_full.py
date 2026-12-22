"""numpy FULL (non-Tamm-Dancoff) BSE references for `run_bse_full`.

Consumer: crates/ferric-gw/tests/validation_bse_full.rs
Output:   testdata/reference/validation/bse_full/<system>_<basis>.json

PySCF has no BSE. As for the BSE-TDA row (scripts/validation/gen_bse.py, whose
conventions and QP recipe are reused here, nothing in it calls ferric) the
reference is an independent numpy BSE built from PySCF ingredients: exact
integral RHF, `gw_ac`'s density-fitted Lpq with ferric's aux, and the exact
dRPA pole-sum Sigma_c for the G0W0@HF quasiparticle energies.

The full singlet BSE on G0W0@HF quasiparticles, static screening:

    A_{ia,jb} = (e^QP_a - e^QP_i) d_ij d_ab + 2 (ia|jb) - (ab|W|ij)
    B_{ia,jb} =                               2 (ia|bj) - (ib|W|aj)
    (A-B)^1/2 (A+B) (A-B)^1/2 Z = Omega^2 Z,    (X+Y) = (A-B)^1/2 Z / sqrt(Omega)

with W = W(0) = L^T (I + Pi(0))^-1 L, Pi(0) on the HF energies.

Both kernels K_A = A - diag, K_B = B are stored (upper triangle, base64
float64) so the Rust test can put ferric's OWN QP energies on the diagonal
and re-solve: that comparison contains no GW difference.

ANCHOR (asserted here, before anything is written): the same A/B builders fed
EXACT MO integrals, HF energies and W -> v reproduce PySCF `tdscf.rhf.get_ab`
(A and B) to 1e-10, and the Casida solve + length-gauge oscillator strengths
reproduce `tdscf.TDHF` (PySCF's full TDHF/RPA) to 1e-8 Ha (energies) and 1e-6
(oscillator strengths, dimensionless). That ties the B
index order, the singlet factor and the (A-B)^1/2 solve to PySCF independently
of ferric.

FROZEN CORE (block `frozen` = n > 0, file <system>_<basis>_fc<n>.json)
----------------------------------------------------------------------
The n lowest occupied orbitals are absent from every sum: Pi(0) and the dRPA
poles (W), the intermediate states of Sigma_c, and the (ia) window. That is
PySCF `gw_ac`'s `frozen = n` and ferric's GwConfig/PdepRpaConfig.frozen_core.
The SCF stays all-electron, and at an HF reference the static shift is exactly
zero, so the core's bare exchange stays in the orbital energies. Arrays are
active-indexed: index 0 is orbital n; `qp.eps_mf_all` keeps every SCF energy.
Checked before a frozen-core file is written, besides the anchor above:
  * the same code at frozen = 0 reproduces the stored all-electron reference;
  * the QP energies of HOMO-2..LUMO+2 equal PySCF `gw_ac(frozen=n)` (the
    `g0w0_hf_fc<n>` block of the gw reference);
  * the A/B anchor runs `get_ab(frozen=n)` and `TDHF(frozen=n)`;
  * the all-electron spectrum is missed (the core does something).

Usage:  python scripts/validation/gen_bse_full.py [system ...]
        python scripts/validation/gen_bse_full.py --frozen-core-only
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import gen_bse as gb
import gen_gw

ROW = "bse_full"
HA_TO_EV = gb.HA_TO_EV
N_STATES = 5
SYSTEMS = {
    "h2o": ("h2o.xyz", ("cc-pvdz", "aug-cc-pvdz")),
    "nh3": ("nh3.xyz", ("cc-pvdz",)),
}
# (system, basis, frozen core orbitals)
FROZEN = [("h2o", "cc-pvdz", 1)]
# The all-electron re-run against the stored file: Omega on each run's own QP
# energies, which move by <= 1.1e-7 Ha between runs (Pade conditioning).
REPRODUCE_TOL = 5e-7
# PySCF's plain 100-point Sigma_c against the exact pole sum (<= 1.6e-7 Ha at
# @HF inside the window, validation_gw.rs).
QP_WINDOW_TOL = 5e-7


def build_b(coul_iajb, w_ibja, c_coul, c_exch):
    """B[ia,jb] = c_coul (ia|jb) - c_exch (ib|W|ja); `w_ibja` is [i,b,j,a]."""
    nocc, nvir = coul_iajb.shape[0], coul_iajb.shape[1]
    n = nocc * nvir
    x = w_ibja.transpose(0, 3, 2, 1).reshape(n, n)  # -> [i,a,j,b]
    return c_coul * coul_iajb.reshape(n, n) - c_exch * x


def casida(a, b):
    """Omega, (X+Y) normalised to |X|^2 - |Y|^2 = 1 (PySCF convention)."""
    amb, apb = 0.5 * ((a - b) + (a - b).T), 0.5 * ((a + b) + (a + b).T)
    lam, u = np.linalg.eigh(amb)
    assert lam.min() > 0, f"(A-B) not positive definite: {lam.min():.3e}"
    s = (u * np.sqrt(lam)) @ u.T
    w2, z = np.linalg.eigh(s @ apb @ s)
    assert w2.min() > 0, f"Casida instability: Omega^2 = {w2.min():.3e}"
    w = np.sqrt(w2)
    return w, (s @ z) / np.sqrt(w)[None, :]


def full_spectrum(a, b, dip_ia, n_want, check_gap=False):
    w, xpy = casida(a, b)
    groups, _next_gap = gb.degenerate_groups(w, n_want)
    n = sum(len(g) for g in groups)
    mu = np.sqrt(2.0) * np.einsum(
        "dia,ian->nd", dip_ia, xpy.reshape(*dip_ia.shape[1:], -1)
    )
    f = (2.0 / 3.0) * w * np.sum(mu**2, axis=1)
    out = {
        "omega": [float(v) for v in w[:n]],
        "omega_ev": [float(v * HA_TO_EV) for v in w[:n]],
        "osc_strength": [float(v) for v in f[:n]],
        "groups": groups,
        "group_osc_strength": [float(sum(f[k] for k in g)) for g in groups],
    }
    firsts = [g[0] for g in groups] + ([n] if n < len(w) else [])
    lasts = [g[-1] for g in groups]
    out["min_gap_between_groups"] = min(
        float(w[firsts[k + 1]] - w[lasts[k]]) for k in range(len(firsts) - 1)
    )
    if check_gap:
        assert out["min_gap_between_groups"] > gb.MIN_GROUP_GAP
    return out


def check_frozen(system, basis_name, frozen, payload, all_electron):
    """The frozen-core checks of the module docstring; returns their record."""
    stored = json.loads(common.reference_path(ROW, system, basis_name).read_text())
    repro = 0.0
    for block in ("bse_full", "bse_tda"):
        got, want = all_electron[block]["omega"], stored[block]["omega"]
        assert len(got) == len(want)
        repro = max(repro, max(abs(x - y) for x, y in zip(got, want)))
    assert repro < REPRODUCE_TOL, f"frozen = 0 misses the stored reference: {repro:.2e}"

    gw_path = common.reference_path("gw", system, basis_name)
    blk = json.loads(gw_path.read_text())[f"g0w0_hf_fc{frozen}"]
    assert blk["frozen"] == frozen
    eps_qp = payload["qp"]["eps_qp"]
    d_qp = max(abs(eps_qp[p - frozen] - q) for p, q in zip(blk["orbs"], blk["eps_qp"]))
    assert d_qp < QP_WINDOW_TOL, f"QP energies vs PySCF gw_ac frozen: {d_qp:.2e}"

    effect = {}
    for block in ("bse_full", "bse_tda"):
        fc, ae = payload[block]["omega"], all_electron[block]["omega"]
        effect[block] = [float(x - y) for x, y in zip(fc, ae)]
        assert max(abs(v) for v in effect[block]) > 10 * REPRODUCE_TOL, (
            f"{block}: freezing the core changes nothing; the reference has no teeth"
        )
    return {
        "all_electron_rerun_vs_stored_max": repro,
        "qp_window_vs_pyscf_gw_ac_frozen_max": d_qp,
        "omega_frozen_minus_all_electron": effect,
    }


def gen_one(system, basis_name):
    write(system, basis_name, compute(system, basis_name))


def gen_frozen(system, basis_name, frozen):
    all_electron = compute(system, basis_name)
    payload = compute(system, basis_name, frozen)
    payload["frozen_core_checks"] = check_frozen(
        system, basis_name, frozen, payload, all_electron
    )
    print(f"   frozen-core checks {payload['frozen_core_checks']}")
    write(system, f"{basis_name}_fc{frozen}", payload)


def write(system, name, payload):
    path = common.write_reference(ROW, system, name, payload)
    print(f"   -> {path.relative_to(common.ROOT)}")


def compute(system, basis_name, frozen=0):
    from pyscf import ao2mo, tdscf
    from pyscf.tdscf.rhf import get_ab

    xyz_rel, _ = SYSTEMS[system]
    xyz = common.MOL_DIR / xyz_rel
    aux_name = gen_gw.AUX_FOR[basis_name]
    mol, symbols, coords, ll = gen_gw.mol_and_prov_base(xyz, basis_name)
    aux = gen_gw.aux_dict(aux_name, symbols)
    mf, stable = gen_gw.rhf_exact(mol)
    # Everything below is active-indexed: orbital p is mean-field orbital
    # p + frozen. The SCF itself is all-electron.
    e_all = np.asarray(mf.mo_energy, float)
    nmo = e_all.size - frozen
    nocc = mol.nelectron // 2 - frozen
    nvir = nmo - nocc
    assert nocc > 0
    e_hf = e_all[frozen:]
    c = np.asarray(mf.mo_coeff)[:, frozen:]

    # --- G0W0@HF QP energies, exactly as gen_bse.py ------------------------
    gw = gb.run_gw_all(mf, aux, e_all.size)
    naux = gen_gw.check_naux(gw.with_df, aux_name, symbols)
    zn, _coef_plain, _fn_plain, _idx = gb.sigma_nodes(gw, mf)
    lpq = np.asarray(gw.Lpq)[:, frozen:, frozen:]
    fn = gb.exact_nodes(lpq, e_hf, nocc, zn)
    coef = gen_gw.thiele_coeffs(fn, zn)
    qp = [gb.ferric_qp_exact(zn, coef[:, p], float(e_hf[p])) for p in range(nmo)]
    eps_qp = np.array([q[0] for q in qp])
    assert np.all(np.isfinite(eps_qp))

    # --- kernels ------------------------------------------------------------
    coul, _bare_x, w_x, _lam = gb.kernel_blocks(lpq, e_hf, nocc)
    l_ov = lpq[:, :nocc, nocc:]
    eps_t = np.eye(naux) + 4.0 * np.einsum(
        "Pia,Qia,ia->PQ", l_ov, l_ov, 1.0 / (e_hf[None, nocc:] - e_hf[:nocc, None])
    )
    winv = np.linalg.inv(eps_t)
    winv = 0.5 * (winv + winv.T)
    w_ibja = np.einsum("Pib,PQ,Qja->ibja", l_ov, winv, l_ov)  # (ib|W|ja)
    bare_ibja = np.einsum("Pib,Pja->ibja", l_ov, l_ov)  # (ib|ja)
    d_hf = e_hf[None, nocc:] - e_hf[:nocc, None]
    d_qp = eps_qp[None, nocc:] - eps_qp[:nocc, None]
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r_ao = mol.intor_symmetric("int1e_r", comp=3)
    dip_ia = np.einsum("up,duv,vq->dpq", c[:, :nocc], r_ao, c[:, nocc:])

    # --- anchor: builders vs PySCF get_ab / TDHF, exact integrals, W -> v ---
    eri_mo = ao2mo.restore(1, ao2mo.full(mol, c), nmo)
    coul_ex = eri_mo[:nocc, nocc:, :nocc, nocc:]
    x_ex = eri_mo[:nocc, :nocc, nocc:, nocc:]
    w_ibja_ex = eri_mo[:nocc, nocc:, :nocc, nocc:].transpose(0, 1, 2, 3)  # (ib|ja)
    nov = nocc * nvir
    a_mine = gb.build_a(d_hf, coul_ex, x_ex, 2.0, 1.0)
    b_mine = build_b(coul_ex, w_ibja_ex, 2.0, 1.0)
    a_py, b_py = get_ab(mf, frozen=frozen or None)
    a_py, b_py = a_py.reshape(nov, nov), b_py.reshape(nov, nov)
    anchor_a = float(np.max(np.abs(a_mine - a_py)))
    anchor_b = float(np.max(np.abs(b_mine - b_py)))
    assert anchor_a < 1e-10 and anchor_b < 1e-10, (anchor_a, anchor_b)
    td = tdscf.TDHF(mf, frozen=frozen or None)
    td.nstates = N_STATES + 3
    td.conv_tol = 1e-9
    td.verbose = 0
    td.kernel()
    ref = full_spectrum(a_mine, b_mine, dip_ia, N_STATES)
    n_chk = min(len(ref["omega"]), len(td.e))
    anchor_td = float(np.max(np.abs(td.e[:n_chk] - np.array(ref["omega"][:n_chk]))))
    assert anchor_td < 1e-8, f"Casida solve vs tdscf.TDHF: {anchor_td:.2e}"
    f_td = np.asarray(td.oscillator_strength(gauge="length"))
    anchor_f = float(
        np.max(np.abs(f_td[:n_chk] - np.array(ref["osc_strength"][:n_chk])))
    )
    assert anchor_f < 1e-6, f"oscillator strengths vs tdscf.TDHF: {anchor_f:.2e}"

    # --- the BSE ------------------------------------------------------------
    a_bse = gb.build_a(d_qp, coul, w_x, 2.0, 1.0)
    b_bse = build_b(coul, w_ibja, 2.0, 1.0)
    assert np.abs(b_bse - b_bse.T).max() < 1e-12
    full = full_spectrum(a_bse, b_bse, dip_ia, N_STATES, True)
    n_cmp = len(full["omega"])
    tda = gb.spectrum(a_bse, dip_ia, n_cmp)
    # negative controls: B with W -> v (wrong screening in B), and B = 0
    b_bare = build_b(coul, bare_ibja, 2.0, 1.0)
    full_b_bare = full_spectrum(a_bse, b_bare, dip_ia, n_cmp)
    shift = float(max(abs(x - y) for x, y in zip(full["omega"], tda["omega"])))
    assert shift > 1e-4, (
        "TDA and full BSE do not differ here; the reference has no teeth"
    )

    iu = np.triu_indices(nov)
    k_a = a_bse - np.diag(d_qp.ravel())
    payload = gen_gw.header(mol, basis_name, aux_name, naux, ll)
    payload["rhf"] = {
        "energy": float(mf.e_tot),
        "internal_stable": stable,
        "mo_energy": [float(x) for x in e_all],
    }
    payload["frozen"] = frozen
    payload["nocc"], payload["nvir"] = nocc, nvir
    payload["qp"] = {
        "eps_mf": [float(x) for x in e_hf],
        "eps_mf_all": [float(x) for x in e_all],
        "eps_qp": [float(x) for x in eps_qp],
        "recipe": "as scripts/validation/gen_bse.py (exact dRPA pole-sum Sigma_c, "
        "ferric's Thiele + Newton QP rule)",
    }
    payload["anchors"] = {
        "a_vs_pyscf_get_ab_exact_max": anchor_a,
        "b_vs_pyscf_get_ab_exact_max": anchor_b,
        "casida_vs_tdscf_tdhf_omega_max": anchor_td,
        "casida_vs_tdscf_tdhf_osc_max": anchor_f,
        "note": "W -> v, HF energies, exact integrals",
    }
    payload["bse_full"] = full
    payload["bse_tda"] = tda
    payload["max_abs_full_minus_tda_ha"] = shift
    payload["controls"] = {
        "bse_full_b_with_bare_exchange": full_b_bare,
        "max_diff_full_vs_b_bare": max(
            abs(x - y) for x, y in zip(full["omega"], full_b_bare["omega"])
        ),
    }
    payload["kernel_a"] = {
        "definition": "A - diag(e^QP_a - e^QP_i), flat ia = i*nvir + a, "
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
        basis_name,
        symbols,
        coords,
        aux_name,
        {"rhf_internal_stable": stable},
        {
            "generator": "scripts/validation/gen_bse_full.py",
            "bse": "numpy full singlet BSE, static W(0), G0W0@HF QP energies",
            "bse_frozen_core": frozen,
        },
    )
    print(
        f"{system}/{basis_name} fc{frozen}: nov {nov}; anchors a {anchor_a:.1e} b {anchor_b:.1e} "
        f"TDHF {anchor_td:.1e} f {anchor_f:.1e}"
    )
    print(f"   full {[f'{v:.5f}' for v in full['omega_ev']]}")
    print(
        f"   TDA  {[f'{v * HA_TO_EV:.5f}' for v in tda['omega']]}  (|full-TDA|max {shift:.2e} Ha)"
    )
    return payload


def main(argv):
    if argv == ["--frozen-core-only"]:
        for case in FROZEN:
            gen_frozen(*case)
        return
    want = set(argv) or set(SYSTEMS)
    for s, (_, bases) in SYSTEMS.items():
        if s in want:
            for b in bases:
                gen_one(s, b)
    for case in FROZEN:
        if case[0] in want:
            gen_frozen(*case)


if __name__ == "__main__":
    main(sys.argv[1:])
