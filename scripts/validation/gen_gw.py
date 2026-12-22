"""PySCF references for the VALIDATION.md GW rows (validation tier W3).

Consumer: crates/ferric-gw/tests/validation_gw.rs.
Output:   testdata/reference/validation/gw/<system>_<basis>.json

Rows covered: "G0W0" (closed shell, @HF and @PBE), "G0W0@HF+ECP",
"U-G0W0" (@UHF, and @UKS/PBE in block `u_g0w0_uks_pbe` -- see the comment
above `UKS_CASES`), "COHSEX/evGW0/evGW".

WHAT FERRIC COMPUTES (read from crates/ferric-gw/src/{sigma,cohsex,u_sigma}.rs,
not from a doc) AND HOW THIS SCRIPT MATCHES IT
------------------------------------------------------------------------------
ferric builds W from a PDEP eigenbasis of the static dielectric. At
`trunc_thresh = 0` with the default Lanczos eigensolver that basis is the FULL
naux-dimensional RI space (one dense eigh of I + Pi(0)), and Sigma_c contracts
the FULL per-frequency inverse-dielectric matrix in it, so W is the ordinary
RI screened interaction and is basis-rotation invariant. PySCF `gw_ac` builds
the same object in the Cholesky-RI basis. What is left to match:

  * W frequency integral: ferric Gauss-Legendre on [0,inf) via
    w = u0 (1+x)/(1-x), `n_points`, u0 = 0.5; PySCF `_get_scaled_legendre_roots
    (nw, x0=0.5)` -- the same map. Both run at NW = 100 (PySCF's default).
  * Pade support: ferric samples Sigma_c(ef + i w) on [0] + GL(100, u0=0.5)
    (a fixed 101-point grid, independent of n_points), selects 18 nodes with
    PySCF's `_get_ac_idx` (step_ratio 2/3, idx_start 1) and fits Thiele.
    PySCF samples on [0] + its W grid, CUT at `ac_iw_cutoff` (default 5.0 Ha),
    then selects with `_get_ac_idx`. With NW = 100 the grids coincide, and
    `ac_iw_cutoff = None` removes the cut, so the 18 nodes are identical.
    The Thiele COEFFICIENTS are then identical too (same recursion), but the
    EVALUATION is not.
  * PYSCF DEFECT (PySCF 2.13.1, pyscf/gw/utils/ac_grid.py,
    `pade_thiele_ndarray`, called by `PadeAC.ac_eval`): it seeds
    `X = coeff[-1] * (freqs - zn[-2])` and then loops idx = ncoeff-1 ... 1 with
    `X = coeff[idx] * (freqs - zn[idx-1]) / (1 + X)`. The first pass (idx =
    ncoeff-1) applies coeff[-1] a second time, so the innermost level is
    1 + a_{N-1}(z - z_{N-2}) / (1 + a_{N-1}(z - z_{N-2})) instead of
    1 + a_{N-1}(z - z_{N-2}). The resulting fraction does not interpolate the
    data it was fitted to (measured: up to 1.8e-3 Ha off at the 18 nodes,
    H2O/cc-pVDZ). ferric's pade.rs `PadeCF::eval` is the standard Thiele
    fraction a_0 / (1 + a_1(z - z_0) / (1 + ... a_{N-1}(z - z_{N-2}))), which
    reproduces its nodes to 1e-16. Same Sigma_c(ef + i w), same nodes, same
    coefficients: the two evaluations differ in Sigma_c(eps_qp) by <=1.2e-7 Ha
    at @HF (H2O/cc-pVDZ) but by up to 7.14e-3 Ha at @PBE (H2O/cc-pVDZ HOMO-2;
    N2/cc-pVDZ LUMO+2 1.4e-5), where the KS roots sit further from ef.
    THEREFORE every @PBE reference (`g0w0_pbe`, and the ferric-matched @PBE
    sensitivity variants) uses the standard Thiele fraction, re-implemented in
    numpy (`thiele_coeffs` / `thiele_eval` / `textbook_continuation`) on
    PySCF's own Sigma_c(ef + i w); PySCF's numbers are kept as `*_pyscf_pade`.
    The @HF / ECP / open-shell / ev blocks keep PySCF's evaluation (below
    every bar there). Sigma_c(ef + i w) at the 18 nodes is stored under `ac`
    (every @PBE block, and @HF H2O/N2 cc-pVDZ) for an imaginary-axis comparison
    with NO continuation in it -- the like-for-like check of Sigma_c itself.
  * Fermi level: mid-gap of the mean-field spectrum on both sides (closed
    shell). OPEN SHELL DIFFERS: ferric uses a PER-SPIN mid-gap
    (u_sigma.rs: fermi_level(eps_act_sigma, n_occ_act_sigma)) while PySCF
    `ugw_ac` uses ONE ef = (max HOMO + min LUMO)/2. Sigma_c(z) is analytic,
    but the Pade continuation of it depends on the support line, so the two
    conventions give different numbers. The matched reference runs `ugw_ac`
    twice with ef overridden to ef_alpha and ef_beta and keeps the matching
    spin; the PySCF-native (common-ef) numbers are recorded as a diagnostic.
  * QP equation: full (not linearized) root of
        w - eps_mf - (Sigma_x - v_mf) - Re Sigma_c^Pade(w) = 0
    on both sides. PySCF's scipy secant (tol 1e-6) is re-solved here with a
    tight Newton (tol 1e-12) on the Pade (PySCF's own object, or the
    textbook fraction for @PBE); both are recorded.
  * Sigma_x: ferric's Sigma_x is density-fitted with the GW aux
    (cohsex.rs sigma_x_diag: -sum_{P,i} B^P_{mi}^2 over EVERY occupied orbital,
    a frozen core included: it is frozen in W and Sigma_c only).
    For an HF reference ferric applies no static shift, and PySCF's
    vk - v_mf is identically 0 for an exact-integral HF (recorded). For a KS
    reference the static shift Sigma_x - v_xc matters, so @PBE runs PySCF
    with `vhf_df = True` (vk from the same Lpq), matching ferric.
  * SCF: exact 4-index integrals on both sides (ferric: HF default; PBE with
    `df_j_aux: Some("")`). PBE grid (75,110) unpruned, Becke partition with
    Becke-1988 radii adjustment -- ferric's default, the KS-DFT row's recipe.
  * Basis and aux: ferric's bundled JSON for BOTH (common.py), AO and aux
    counts checked against ferric's parser.
  * XC density floor: ferric zeroes v_xc where rho <= its semilocal floor
    (1e-14, ferric-dft vxc.rs `DensityFloor::SEMILOCAL`); the @PBE reference
    applies the same floor (FERRIC_DENSITY_FLOOR). The unfloored MO-energy
    shift is recorded as `density_floor_mo_energy_shift_max`.
  * Frozen core: none, except the `*_fc1` blocks (PySCF frozen=1; ferric
    GwConfig.frozen_core = PdepRpaConfig.frozen_core = 1). PySCF `gw_ac` with
    `vhf_df = False` builds vk = mf.get_veff() - mf.get_j() from the WHOLE
    density, core included, like its v_mf; W and Sigma_c use the active
    orbitals. With `vhf_df = True` it sums the ACTIVE occupieds only (gw_ac.py
    kernel: `Lpq[:, :, :nocc]` of the frozen Lpq) while v_mf stays that of the
    whole density, so a KS shift there lacks the core exchange. The frozen
    blocks therefore run PySCF with `vhf_df = False`, and take ferric's
    density-fitted Sigma_x from the unfrozen Lpq (`full_lpq`).

evGW0 / evGW: PySCF 2.13 has neither. They are built here by iterating PySCF's
own `gw_ac.get_sigma` (which takes separate G and W orbital energies,
`mo_energy` / `mo_energy_w`) exactly as ferric iterates: Jacobi updates of the
QP window only (orbitals outside the window keep their mean-field energy), ef
and eps_mf held at the mean-field values, Pade + full QP root each sweep,
W frozen at the mean-field spectrum (evGW0) or rebuilt from the updated one
(evGW), converged to 1e-7 Ha (the change floors at ~1e-8 Ha: Pade refit noise).

COHSEX: static, closed form, numpy on PySCF's Lpq:
    dSigma_SEX(m) = - sum_i  [L^T ((I - Pi(0))^-1 - I) L]_{mi,mi}
    Sigma_COH(m)  = + 1/2 sum_p [ ... ]_{mp,mp}
    eps_qp = eps_mf + dSigma_SEX + Sigma_COH      (HF reference)
which is cohsex.rs's formula with w_alpha = 1/lambda_alpha - 1 in the full-rank
static eigenbasis.

COHSEX@PBE (block `cohsex_pbe`, the COHSEX_CASES that are also PBE_CASES): the
same numpy on the Lpq and Pi(0) of the `g0w0_pbe` block's RKS/PBE orbitals
(exact J, ferric's XC density floor), plus the static KS shift
    eps_qp = eps_mf + dSigma_SEX + Sigma_COH + (Sigma_x - v_xc)
with Sigma_x = PySCF `vk` under `vhf_df = True` (from the same Lpq, ferric's
DF Sigma_x) and v_xc = PySCF `gw.vxc` (mf.get_veff - J in the MO basis, the
floored PBE potential). The unshifted value is kept as `eps_qp_no_shift`.

DIAGNOSTICS written alongside (not asserted by the Rust test; they explain the
old loose bars):
  * h2o/cc-pvdz `diagnostics.pbe_recipe_sensitivity`: G0W0@PBE HOMO under
    PySCF's native settings (iw cutoff 5, exact Sigma_x, nw 16/20), and
    `diagnostics.hf_quadrature_sensitivity`: G0W0@HF HOMO with a 16/20/40-point
    W integral (the Pade grid kept at 101 points, as ferric does).
  * open-shell cc-pvdz `diagnostics.old_recipe`: the recipe of
    scripts/gw100/pyscf_u_g0w0.py (DF-UHF with the cc-pvdz-ri aux, common ef).

Run (light; about a minute per system):
    scripts/validation/run_slot.sh --light -- \\
        uv run --no-sync python scripts/validation/gen_gw.py [system ...]
Only the U-G0W0@UKS/PBE block, leaving every other block untouched:
    ... gen_gw.py --uks-only [oh ch3 nh2]
Only the grid-free `exact` sub-block of the U-G0W0@UHF rows:
    ... gen_gw.py --uhf-exact-only [oh ch3 nh2 o2 ch2_triplet]
Only the frozen-core blocks (G0W0@HF's Sigma_x, G0W0@PBE, COHSEX@PBE of h2o;
U-G0W0 and U-COHSEX @UKS/PBE of oh), leaving every other block untouched:
    ... gen_gw.py --frozen-core-only [h2o oh]
Only the COHSEX@PBE block, leaving every other block untouched:
    ... gen_gw.py --cohsex-ks-only [h2o n2]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

ROW = "gw"
NW = 100
X0 = 0.5
PADE_NPTS = 18
PADE_STEP_RATIO = 2.0 / 3.0
CONV_TOL = 1e-11
CONV_TOL_GRAD = 1e-8
QP_TOL = 1e-12
EV_TOL = 1e-7  # the sweep-to-sweep change floors at ~1e-8 Ha (Pade refit noise)
EV_MAXIT = 80
MAIN_GRID = (75, 110)

AUX_FOR = {
    "cc-pvdz": "cc-pvdz-ri",
    "aug-cc-pvdz": "aug-cc-pvdz-rifit",
    "aug-cc-pvdz-pp": "def2-tzvp-rifit",
}

# system -> (xyz relative to MOL_DIR, bases); all neutral singlets
CLOSED = {
    "h2o": ("h2o.xyz", ("cc-pvdz", "aug-cc-pvdz")),
    "nh3": ("nh3.xyz", ("cc-pvdz", "aug-cc-pvdz")),
    "n2": ("n2.xyz", ("cc-pvdz", "aug-cc-pvdz")),
}
# Extra closed-shell blocks, by (system, basis).
PBE_CASES = {("h2o", "cc-pvdz"), ("h2o", "aug-cc-pvdz"), ("n2", "cc-pvdz")}
COHSEX_CASES = {("h2o", "cc-pvdz"), ("n2", "cc-pvdz")}
EV_CASES = {("h2o", "cc-pvdz")}
FC_CASES = {("h2o", "cc-pvdz")}
# @HF blocks that also store Sigma_c(ef + i w) at the 18 Pade nodes (the
# imaginary-axis check in validation_gw.rs; every @PBE block stores them).
HF_AC_NODE_CASES = {("h2o", "cc-pvdz"), ("n2", "cc-pvdz")}

ECP = {
    "i2": "ecp/i2.xyz",
    "xe": "ecp/xe.xyz",
    "ag2": "ecp/ag2.xyz",
}
ECP_BASIS = "aug-cc-pvdz-pp"

OPEN = {  # system -> (xyz, multiplicity, bases)
    "oh": ("oh.xyz", 2, ("cc-pvdz", "aug-cc-pvdz")),
    "ch3": ("ch3.xyz", 2, ("cc-pvdz", "aug-cc-pvdz")),
    "nh2": ("nh2.xyz", 2, ("cc-pvdz", "aug-cc-pvdz")),
    "o2": ("o2.xyz", 3, ("aug-cc-pvdz",)),
    "ch2_triplet": ("ch2_triplet.xyz", 3, ("aug-cc-pvdz",)),
}


def _np():
    import numpy as np

    return np


def aux_dict(aux_name, symbols):
    aux, cart = common.pyscf_basis(aux_name, symbols)
    if cart:
        raise ValueError(f"{aux_name}: Cartesian l>=2 aux shells cannot be matched")
    return aux


def check_naux(with_df, aux_name, symbols):
    naux = int(with_df.get_naoaux())
    want = common.ferric_nao(aux_name, symbols)
    assert naux == want, f"{aux_name}: PySCF naux {naux} != ferric {want}"
    return naux


def window(nocc_max, nmo):
    """ferric's default QP range: HOMO-2 .. LUMO+2 (lib.rs default_qp_range)."""
    return list(range(max(0, nocc_max - 3), min(nocc_max + 3, nmo)))


def rhf_exact(mol):
    from pyscf import scf

    mf = scf.RHF(mol)
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = 500
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, "RHF did not converge"
    stable = common._stability_status(mf)[1] if hasattr(mf, "stability") else None
    return mf, bool(stable)


# ferric zeroes v_xc at grid points with rho <= 1e-14 for LDA/GGA/hybrid/RSH
# (ferric-dft vxc.rs `DensityFloor::SEMILOCAL`; libxc's own PBE_X threshold is
# 1e-15, PBE_C 1e-12). The reference applies the same floor; the unfloored
# shift is recorded per block.
FERRIC_DENSITY_FLOOR = 1e-14


def _apply_density_floor(mf, floor):
    ni = mf._numint
    orig = ni.eval_xc_eff

    def floored(
        xc_code, rho, deriv=1, omega=None, xctype=None, verbose=None, spin=None
    ):
        exc, vxc, fxc, kxc = orig(xc_code, rho, deriv, omega, xctype, verbose, spin)
        mask = (rho[0] if rho.ndim > 1 else rho) <= floor
        exc = exc.copy()
        exc[mask] = 0.0
        vxc = vxc.copy()
        vxc[..., mask] = 0.0
        return exc, vxc, fxc, kxc

    ni.eval_xc_eff = floored


def rks_pbe_exact(mol, density_floor=FERRIC_DENSITY_FLOOR):
    from pyscf import dft

    mf = dft.RKS(mol, xc="PBE,PBE")
    if density_floor is not None:
        _apply_density_floor(mf, density_floor)
    mf.grids.atom_grid = MAIN_GRID
    mf.grids.prune = None
    mf.grids.radii_adjust = dft.radi.becke_atomic_radii_adjust
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = 500
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, "RKS/PBE did not converge"
    return mf


def _refine(f, x0):
    from scipy.optimize import newton

    return float(newton(f, x0, tol=QP_TOL, maxiter=200))


def thiele_coeffs(fn, zn):
    """Thiele reciprocal differences, written out here (independent of PySCF's
    `thiele_ndarray`): g_1 = f; g_p(z_k) = (g_{p-1}(z_{p-1}) - g_{p-1}(z_k)) /
    ((z_k - z_{p-1}) g_{p-1}(z_k)); a_p = g_p(z_p). fn: (npts, norb)."""
    np = _np()
    g = np.array(fn, dtype=complex)
    zn = np.asarray(zn, dtype=complex)
    for p in range(1, len(zn)):
        g[p:] = (g[p - 1] - g[p:]) / ((zn[p:, None] - zn[p - 1]) * g[p:])
    return g


def thiele_eval(w, zn, a):
    """Textbook Thiele continued fraction (ferric pade.rs PadeCF::eval):
        C(z) = a_0 / (1 + a_1 (z - z_0) / (1 + ... a_{N-1} (z - z_{N-2}) / 1))
    evaluated bottom-up. It interpolates its data EXACTLY at every node.

    PySCF 2.13 `ac_grid.pade_thiele_ndarray` evaluates a DIFFERENT fraction:
    it seeds X = a_{N-1}(z - z_{N-2}) and then runs its loop from idx = N-1
    again, so the innermost level is 1 + a_{N-1}(z-z_{N-2}) / (1 + a_{N-1}
    (z-z_{N-2})) -- a_{N-1} enters twice. That fraction does NOT pass through
    its own data (measured: up to 1.8e-3 Ha off at the 18 nodes, H2O/cc-pVDZ),
    and far from ef on the real axis it moves Sigma_c by up to 7.1e-3 Ha
    (H2O @PBE, HOMO-2). Same coefficients, same nodes, different evaluation."""
    acc = 1.0 + 0.0j
    for p in range(len(a) - 1, 0, -1):
        acc = 1.0 + a[p] * (w - zn[p - 1]) / acc
    return a[0] / acc


def _qp_roots_in_window(f, e0, half=1.0, n=20001):
    """Sign changes of the QP function on e0 +/- half that are not poles
    (|f| small on both sides): the number of QP solutions in that window."""
    np = _np()
    ws = np.linspace(e0 - half, e0 + half, n)
    fv = np.array([f(w) for w in ws])
    ix = np.where(np.sign(fv[:-1]) != np.sign(fv[1:]))[0]
    return [float(ws[i]) for i in ix if abs(fv[i]) < 0.5 and abs(fv[i + 1]) < 0.5]


def full_lpq(gw, mo_coeff, active):
    """The RI tensor over EVERY MO, in the metric gauge of `gw.Lpq`; its active
    block must be `active` (the frozen run's own tensor)."""
    np = _np()
    from pyscf import lib

    c = np.asarray(mo_coeff)
    lpq = np.concatenate(
        [
            np.einsum(
                "mp,Lmn,nq->Lpq", c, lib.unpack_tril(np.asarray(b)), c, optimize=True
            )
            for b in gw.with_df.loop()
        ]
    )
    nfc = lpq.shape[1] - active.shape[1]
    d = float(np.max(np.abs(lpq[:, nfc:, nfc:] - active)))
    assert d < 1e-11, f"unfrozen Lpq differs from GWAC's on the active block: {d:.2e}"
    return lpq


def textbook_continuation(gw, mf, orbs_frz, orbs):
    """ferric's continuation, re-implemented in numpy on PySCF's Sigma_c(iw).

    Sigma_c(ef + i w) comes from PySCF's own `gw_ac.get_sigma` on the grid
    GWAC.kernel used ([0] + gw.freqs, same cut); the 18 nodes from
    `_get_ac_idx` (== ferric sigma::pade_node_indices, pinned by a ferric unit
    test); coefficients from `thiele_coeffs` above (cross-checked against
    PySCF's fitted coefficients, so the data and the recursion are the same);
    evaluation with the textbook fraction `thiele_eval`; full QP root.
    Returns (per-orbital eps_qp, sigma_c_at_qp, diagnostics dict)."""
    np = _np()
    from pyscf.gw.gw_ac import _mo_energy_without_core, get_sigma
    from pyscf.gw.utils.ac_grid import _get_ac_idx, _get_scaled_legendre_roots

    qf, qw = _get_scaled_legendre_roots(gw.nw, X0)
    eval_f = np.concatenate(([0.0], gw.freqs))
    e_frz = np.asarray(
        _mo_energy_without_core(gw, np.asarray(mf.mo_energy)), dtype=float
    )
    sig, omega = get_sigma(
        gw,
        orbs_frz,
        gw.Lpq,
        qf,
        qw,
        gw.ef,
        e_frz,
        iw_cutoff=gw.ac_iw_cutoff,
        eval_freqs=eval_f,
    )
    assert np.allclose(omega, gw.acobj.omega, rtol=0, atol=1e-14), (
        "AC grid differs from GWAC's"
    )
    idx = _get_ac_idx(
        len(omega), npts=gw.ac_pade_npts, step_ratio=gw.ac_pade_step_ratio
    )
    zn = omega[idx]
    fn = sig[:, idx].T  # (npts, norb)
    a = thiele_coeffs(fn, zn)
    coeff_rel = float(
        np.max(np.abs(a - gw.acobj.coeff) / np.maximum(np.abs(a), 1e-300))
    )
    assert coeff_rel < 1e-8, (
        f"Thiele coefficients differ from PySCF's: rel {coeff_rel:.2e}"
    )
    interp_tb = float(
        max(
            abs(thiele_eval(z, zn, a[:, i]) - fn[k, i])
            for i in range(len(orbs))
            for k, z in enumerate(zn)
        )
    )
    interp_py = float(
        max(
            abs(gw.acobj[i].ac_eval(z) - fn[k, i])
            for i in range(len(orbs))
            for k, z in enumerate(zn)
        )
    )
    eqp, sc, resid, nroots = [], [], [], []
    for ip, (pf, pa) in enumerate(zip(orbs_frz, orbs)):
        shift = float(gw.vk[pf, pf] - gw.vxc[pf, pf])
        e0 = float(mf.mo_energy[pa])
        ai = a[:, ip]

        def f(w, ai=ai, e0=e0, shift=shift):
            return w - e0 - (thiele_eval(w + 0.0j, zn, ai).real + shift)

        root = _refine(f, float(gw.mo_energy[pa]))
        eqp.append(root)
        sc.append(float(thiele_eval(root + 0.0j, zn, ai).real))
        resid.append(abs(f(root)))
        nroots.append(len(_qp_roots_in_window(f, e0)))
    diag = {
        "continuation": "textbook Thiele continued fraction (ferric pade.rs), "
        "numpy re-implementation on PySCF's Sigma_c(ef+iw); see gen_gw.thiele_eval",
        "ac_nodes_omega": [float(x) for x in zn.imag],
        "ac_nodes_index": [int(i) for i in idx],
        "sigma_c_iw_nodes_re": [
            [float(x) for x in fn[:, i].real] for i in range(len(orbs))
        ],
        "sigma_c_iw_nodes_im": [
            [float(x) for x in fn[:, i].imag] for i in range(len(orbs))
        ],
        "thiele_coeff_max_rel_vs_pyscf": coeff_rel,
        "node_interp_err_textbook": interp_tb,
        "node_interp_err_pyscf_eval": interp_py,
        "qp_roots_within_1ha_of_eps_mf": nroots,
        "qp_residual_max": float(max(resid)),
    }
    return eqp, sc, diag


def run_gwac(
    mf,
    aux,
    orbs,
    frozen=None,
    vhf_df=False,
    nw=NW,
    iw_cutoff=None,
    nw2=None,
    continuation="pyscf",
):
    """PySCF gw_ac with ferric-matched settings; returns (gw, block dict).

    `nw2` sets the Pade sampling grid separately from the W integral (PySCF's
    `nw2`); ferric always samples on [0] + GL(100), so a W integral with
    nw != 100 is emulated as (nw, nw2=100).

    `continuation`: "pyscf" evaluates the Pade with PySCF's own
    `pade_thiele_ndarray`; "textbook" with ferric's fraction (`thiele_eval`),
    keeping PySCF's numbers under *_pyscf_pade. Used for every @PBE block,
    where the two evaluations differ by up to 7e-3 Ha; at @HF they agree to
    <=1.2e-7 Ha (measured, H2O/cc-pVDZ), so the @HF blocks keep "pyscf"."""
    np = _np()
    from pyscf.gw.gw_ac import GWAC

    gw = GWAC(mf, frozen=frozen, auxbasis=aux)
    gw.nw = nw
    if nw2 is not None:
        gw.nw2 = nw2
    gw.ac_iw_cutoff = iw_cutoff
    gw.ac_pade_npts = PADE_NPTS
    gw.ac_pade_step_ratio = PADE_STEP_RATIO
    gw.vhf_df = vhf_df
    gw.orbs = list(orbs)
    gw.verbose = 0
    gw.kernel()
    nocc_act = gw.nocc
    lpq = gw.Lpq
    if frozen:
        assert not vhf_df, "PySCF's vhf_df=True leaves the frozen core out of vk"
        lpq_x = full_lpq(gw, mf.mo_coeff, lpq)
    else:
        lpq_x = lpq
    nocc_x = mf.mol.nelectron // 2
    eqp, eqp_native, sc, sx_df, sx_ref, vmf, resid = [], [], [], [], [], [], []
    sx_act = []
    for ip, (pf, pa) in enumerate(zip(gw.orbs_frz, gw.orbs)):
        shift = float(gw.vk[pf, pf] - gw.vxc[pf, pf])
        e0 = float(mf.mo_energy[pa])
        ac = gw.acobj[ip]

        def f(w, ac=ac, e0=e0, shift=shift):
            return w - e0 - (ac.ac_eval(w).real + shift)

        root = _refine(f, float(gw.mo_energy[pa]))
        eqp.append(root)
        eqp_native.append(float(gw.mo_energy[pa]))
        sc.append(float(ac.ac_eval(root).real))
        resid.append(abs(f(root)))
        sx_df.append(float(-np.sum(lpq_x[:, pa, :nocc_x] ** 2)))
        sx_act.append(float(-np.sum(lpq[:, pf, :nocc_act] ** 2)))
        sx_ref.append(float(gw.vk[pf, pf]))
        vmf.append(float(gw.vxc[pf, pf]))
    extra = {}
    if continuation == "textbook":
        eqp_tb, sc_tb, diag = textbook_continuation(
            gw, mf, list(gw.orbs_frz), list(gw.orbs)
        )
        extra = {
            "eps_qp_pyscf_pade": eqp,
            "sigma_c_at_qp_pyscf_pade": sc,
            "ac": diag,
        }
        eqp, sc = eqp_tb, sc_tb
        resid = [diag["qp_residual_max"]]
    else:
        assert continuation == "pyscf", continuation
    block = {
        "orbs": [int(p) for p in gw.orbs],
        "frozen": 0 if frozen is None else int(frozen),
        "ef": float(gw.ef),
        "eps_mf": [float(mf.mo_energy[p]) for p in gw.orbs],
        "eps_qp": eqp,
        "eps_qp_pyscf_secant": eqp_native,
        "sigma_c_at_qp": sc,
        "sigma_x_df": sx_df,
        "sigma_x_used": sx_ref,
        "v_mf": vmf,
        "qp_residual_max": float(max(resid)),
        "static_shift_max_abs": float(max(abs(a - b) for a, b in zip(sx_ref, vmf))),
        "settings": {
            "nw": nw,
            "nw2": nw2,
            "x0": X0,
            "ac": "pade",
            "ac_pade_npts": PADE_NPTS,
            "ac_pade_step_ratio": PADE_STEP_RATIO,
            "ac_iw_cutoff": iw_cutoff,
            "vhf_df": vhf_df,
            "qpe": f"full QP root, scipy newton, tol {QP_TOL}",
            "pade_evaluation": (
                "textbook Thiele fraction (ferric pade.rs)"
                if continuation == "textbook"
                else "PySCF pade_thiele_ndarray"
            ),
        },
    }
    block.update(extra)
    if frozen:
        # Sigma_x without the core: not a self-energy, kept as the control.
        block["sigma_x_df_active_only"] = sx_act
    return gw, block


def ev_loop(gw, mf, update_w):
    """evGW0 (update_w False) / evGW (True), iterated the way ferric does."""
    np = _np()
    from pyscf.gw.gw_ac import get_sigma
    from pyscf.gw.utils.ac_grid import PadeAC, _get_scaled_legendre_roots

    qf, qw = _get_scaled_legendre_roots(NW, X0)
    eval_f = np.concatenate(([0.0], qf))
    orbs_frz = list(gw.orbs_frz)
    nfc = len(mf.mo_energy) - gw.Lpq.shape[1]
    e_mf_act = np.asarray(mf.mo_energy[nfc:], dtype=float)
    eqp = e_mf_act[orbs_frz].copy()
    history = []
    converged = False
    for it in range(EV_MAXIT):
        eprop = e_mf_act.copy()
        eprop[orbs_frz] = eqp
        sig, omega = get_sigma(
            gw,
            orbs_frz,
            gw.Lpq,
            qf,
            qw,
            gw.ef,
            eprop,
            iw_cutoff=None,
            eval_freqs=eval_f,
            mo_energy_w=(eprop if update_w else e_mf_act),
        )
        ac = PadeAC(npts=PADE_NPTS, step_ratio=PADE_STEP_RATIO)
        ac.ac_fit(sig, omega, axis=-1)
        new = []
        for i, p in enumerate(orbs_frz):
            e0 = float(e_mf_act[p])

            def f(w, i=i, e0=e0):
                return w - e0 - ac[i].ac_eval(w).real

            new.append(_refine(f, e0))
        new = np.asarray(new)
        dev = float(np.max(np.abs(new - eqp)))
        eqp = new
        history.append(dev)
        if dev < EV_TOL and (it > 0 or not update_w):
            converged = True
            break
    assert converged, f"ev loop (update_w={update_w}) did not converge: {history}"
    return {
        "orbs": [int(p) + nfc for p in orbs_frz],
        "eps_mf": [float(e_mf_act[p]) for p in orbs_frz],
        "eps_qp": [float(x) for x in eqp],
        "iterations": len(history),
        "max_dev_history": history,
        "ev_tol": EV_TOL,
        "w_updated": update_w,
    }


def cohsex_block(gw, mf, orbs, ks_shift=False):
    """Closed-shell COHSEX in numpy. `ks_shift`: add Sigma_x - v_xc (PySCF's
    `gw.vk - gw.vxc`; run `gw` with `vhf_df = True` so vk is the DF Sigma_x)."""
    np = _np()
    from pyscf.gw.gw_ac import get_rho_response

    lpq = gw.Lpq
    nocc = gw.nocc
    e_all = np.asarray(mf.mo_energy, dtype=float)
    nfc = len(e_all) - lpq.shape[1]
    e = e_all[nfc:]
    pi0 = get_rho_response(0.0, e, np.ascontiguousarray(lpq[:, :nocc, nocc:]))
    naux = pi0.shape[0]
    wp = np.linalg.inv(np.eye(naux) - pi0) - np.eye(naux)
    out_sex, out_coh, eqp = [], [], []
    for m in [p - nfc for p in orbs]:
        lm = lpq[:, m, :]  # (naux, nmo)
        wl = wp @ lm
        diag = np.einsum("Pn,Pn->n", lm, wl)
        dsex = -float(np.sum(diag[:nocc]))
        coh = 0.5 * float(np.sum(diag))
        out_sex.append(dsex)
        out_coh.append(coh)
        eqp.append(float(e[m]) + dsex + coh)
    block = {
        "orbs": list(orbs),
        "eps_mf": [float(e_all[m]) for m in orbs],
        "delta_sigma_sex": out_sex,
        "sigma_coh": out_coh,
        "eps_qp": eqp,
    }
    if ks_shift:
        lpq_x = full_lpq(gw, mf.mo_coeff, lpq) if nfc else lpq
        sx = [float(-np.sum(lpq_x[:, m, : nocc + nfc] ** 2)) for m in orbs]
        if nfc == 0:
            assert gw.vhf_df is True, "the KS shift needs the DF Sigma_x"
            sx_py = [float(gw.vk[m, m]) for m in orbs]
            assert max(abs(a - b) for a, b in zip(sx, sx_py)) < 1e-12, (
                "vk is not the DF Sigma_x"
            )
            sx = sx_py
        vxc = [float(gw.vxc[m - nfc, m - nfc]) for m in orbs]
        shift = [a - b for a, b in zip(sx, vxc)]
        block.update(
            {
                "eps_qp_no_shift": eqp,
                "eps_qp": [q + d for q, d in zip(eqp, shift)],
                "sigma_x_df": sx,
                "v_mf": vxc,
                "static_shift": shift,
            }
        )
    return block


def cohsex_pbe_block(gw_pbe, mks, orbs):
    """COHSEX@PBE on the `g0w0_pbe` block's RKS orbitals and DF integrals."""
    block = cohsex_block(gw_pbe, mks, orbs, ks_shift=True)
    block["rks_energy"] = float(mks.e_tot)
    block["xc"] = "PBE"
    block["j"] = "exact (no density fitting)"
    block["density_floor"] = FERRIC_DENSITY_FLOOR
    return block


def gen_cohsex_ks_only(system):
    """Add/refresh ONLY the `cohsex_pbe` block of an existing JSON, leaving
    every other block byte-for-byte as it was."""
    import json

    xyz_rel, bases = CLOSED[system]
    xyz = common.MOL_DIR / xyz_rel
    for basis_name in bases:
        key = (system, basis_name)
        if key not in COHSEX_CASES or key not in PBE_CASES:
            continue
        path = common.reference_path(ROW, system, basis_name)
        payload = json.loads(path.read_text())
        aux_name = AUX_FOR[basis_name]
        mol, symbols, _coords, _ll = mol_and_prov_base(xyz, basis_name)
        assert payload["nao"] == mol.nao_nr() and payload["aux"] == aux_name
        aux = aux_dict(aux_name, symbols)
        orbs = payload["g0w0_pbe"]["orbs"]
        mks = rks_pbe_exact(mol)
        # Same SCF state as the committed g0w0_pbe block.
        d_e = abs(mks.e_tot - payload["g0w0_pbe"]["rks_energy"])
        assert d_e < 1e-9, f"RKS/PBE energy moved by {d_e:.2e} Ha"
        gw_pbe, _ = run_gwac(mks, aux, orbs, vhf_df=True, continuation="textbook")
        blk = cohsex_pbe_block(gw_pbe, mks, orbs)
        payload["cohsex_pbe"] = blk
        prov = payload.pop("provenance")
        blocks = prov.setdefault("blocks", [])
        if "cohsex_pbe" not in blocks:
            blocks.append("cohsex_pbe")
        prov["cohsex_pbe_generated"] = {
            "git_head": common.git_head(),
            "mode": "gen_gw.py --cohsex-ks-only (other blocks untouched)",
        }
        payload["provenance"] = prov
        common.write_reference(ROW, system, basis_name, payload)
        ha = 27.211386245988
        for p, sh in zip(orbs, blk["static_shift"]):
            print(f"{system}/{basis_name} COHSEX@PBE MO {p}: shift {sh * ha:+.4f} eV")


def mol_and_prov_base(xyz, basis_name, charge=0, mult=1, ecp_json=None):
    symbols, coords = common.read_xyz(xyz)
    mol = common.build_pyscf_mol(
        xyz, basis_name, charge=charge, multiplicity=mult, ecp_json=ecp_json
    )
    ll = common.check_basis_like_for_like(mol, basis_name, symbols)
    if ecp_json is not None:
        ll.update(common.check_ecp_like_for_like(mol, ecp_json, symbols))
    return mol, symbols, coords, ll


def provenance(xyz, basis_name, symbols, coords, aux, stability, extra, ecp_json=None):
    import numpy
    import pyscf
    import scipy

    return common.provenance(
        code="PySCF",
        version=pyscf.__version__,
        keywords={
            "gw": "pyscf.gw.gw_ac.GWAC / pyscf.gw.ugw_ac.UGWAC",
            "nw": NW,
            "x0": X0,
            "ac_iw_cutoff": None,
            "ac_pade_npts": PADE_NPTS,
            "ac_pade_step_ratio": PADE_STEP_RATIO,
            "qp_root_tol": QP_TOL,
            "ev_tol": EV_TOL,
            "scf": "exact 4-index ERIs, conv_tol 1e-11, conv_tol_grad 1e-8",
            "pbe_grid": f"{MAIN_GRID} unpruned, Becke partition, Becke-1988 radii adjust",
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        },
        basis_name=basis_name,
        xyz_path=xyz,
        coords_bohr=coords,
        symbols=symbols,
        grid=list(MAIN_GRID),
        aux=aux,
        frozen_core="none unless the block says frozen > 0",
        scf_conv={"conv_tol": CONV_TOL, "conv_tol_grad": CONV_TOL_GRAD},
        stability=stability,
        ecp_json=ecp_json,
        generator="scripts/validation/gen_gw.py",
        extra=extra,
    )


def header(mol, basis_name, aux_name, naux, ll):
    return {
        "basis": basis_name,
        "aux": aux_name,
        "charge": int(mol.charge),
        "multiplicity": int(mol.spin + 1),
        "nao": int(mol.nao_nr()),
        "naux": naux,
        "nelectron": int(mol.nelectron),
        "nuclear_repulsion": float(mol.energy_nuc()),
        "like_for_like": ll,
    }


def gen_closed(system):
    xyz_rel, bases = CLOSED[system]
    xyz = common.MOL_DIR / xyz_rel
    for basis_name in bases:
        aux_name = AUX_FOR[basis_name]
        mol, symbols, coords, ll = mol_and_prov_base(xyz, basis_name)
        aux = aux_dict(aux_name, symbols)
        mf, stable = rhf_exact(mol)
        nocc = mol.nelectron // 2
        orbs = window(nocc, mol.nao_nr())
        gw, g_hf = run_gwac(mf, aux, orbs)
        naux = check_naux(gw.with_df, aux_name, symbols)
        payload = header(mol, basis_name, aux_name, naux, ll)
        payload["rhf"] = {
            "energy": float(mf.e_tot),
            "internal_stable": stable,
            "mo_energy": [float(x) for x in mf.mo_energy],
        }
        key = (system, basis_name)
        if key in HF_AC_NODE_CASES:
            # Nodes only: eps_qp / sigma_c_at_qp of this block keep PySCF's
            # evaluation (<=1.2e-7 Ha from the textbook one at @HF).
            _, _, g_hf["ac"] = textbook_continuation(
                gw, mf, list(gw.orbs_frz), list(gw.orbs)
            )
        payload["g0w0_hf"] = g_hf
        if key in FC_CASES:
            _, payload["g0w0_hf_fc1"] = run_gwac(mf, aux, orbs, frozen=1)
        if key in COHSEX_CASES:
            payload["cohsex_hf"] = cohsex_block(gw, mf, orbs)
        if key in EV_CASES:
            payload["evgw0_hf"] = ev_loop(gw, mf, update_w=False)
            payload["evgw_hf"] = ev_loop(gw, mf, update_w=True)
        if key in PBE_CASES:
            mks = rks_pbe_exact(mol)
            gw_pbe, g_pbe = run_gwac(
                mks, aux, orbs, vhf_df=True, continuation="textbook"
            )
            g_pbe["rks_energy"] = float(mks.e_tot)
            g_pbe["xc"] = "PBE"
            g_pbe["j"] = "exact (no density fitting)"
            g_pbe["density_floor"] = FERRIC_DENSITY_FLOOR
            raw = rks_pbe_exact(mol, density_floor=None)
            g_pbe["density_floor_mo_energy_shift_max"] = float(
                max(abs(mks.mo_energy[i] - raw.mo_energy[i]) for i in orbs)
            )
            payload["g0w0_pbe"] = g_pbe
            if key in COHSEX_CASES:
                payload["cohsex_pbe"] = cohsex_pbe_block(gw_pbe, mks, orbs)
            if key == ("h2o", "cc-pvdz"):
                payload["diagnostics"] = {
                    "pbe_recipe_sensitivity": pbe_sensitivity(
                        mol, mks, aux, orbs, nocc
                    ),
                    "hf_quadrature_sensitivity": {
                        f"nw_{n}": _nw_variant(mf, aux, orbs, n, vhf_df=False)[
                            orbs.index(nocc - 1)
                        ]
                        * 27.211386245988
                        for n in (16, 20, 40)
                    },
                }
        payload["provenance"] = provenance(
            xyz,
            basis_name,
            symbols,
            coords,
            aux_name,
            {"rhf_internal_stable": stable},
            {"blocks": [k for k in payload if k not in ("like_for_like",)]},
        )
        path = common.write_reference(ROW, system, basis_name, payload)
        homo = orbs.index(nocc - 1)
        print(
            f"{system}/{basis_name}: HOMO G0W0@HF {g_hf['eps_qp'][homo] * 27.211386245988:.6f} eV"
            f" resid {g_hf['qp_residual_max']:.1e} -> {path.relative_to(common.ROOT)}"
        )


def pbe_sensitivity(mol, mks, aux, orbs, nocc):
    """G0W0@PBE HOMO under PySCF-native knobs, one at a time (diagnostic)."""
    ha = 27.211386245988
    homo = orbs.index(nocc - 1)
    out = {}
    for label, kw in [
        ("matched", {"vhf_df": True}),
        ("exact_sigma_x", {"vhf_df": False}),
        ("iw_cutoff_5", {"vhf_df": True, "iw_cutoff": 5.0}),
        ("nw_16", {"vhf_df": True, "nw": 16}),
        ("nw_20", {"vhf_df": True, "nw": 20}),
        ("pade_npts_16", {"vhf_df": True, "npts": 16}),
        (
            "pyscf_defaults",
            {"vhf_df": False, "iw_cutoff": 5.0, "continuation": "pyscf"},
        ),
    ]:
        # Every variant but pyscf_defaults evaluates the Pade the way ferric
        # does (textbook Thiele); pyscf_defaults is PySCF end to end.
        kw.setdefault("continuation", "textbook")
        if "npts" in kw:
            out[label] = _npts_variant(mks, aux, orbs, kw["npts"])[homo] * ha
            continue
        if "nw" in kw and kw["nw"] != NW:
            # ferric keeps a 101-point Pade grid whatever n_points is; emulate
            # with nw2 so only the W integral changes.
            out[label] = (
                _nw_variant(mks, aux, orbs, kw["nw"], continuation=kw["continuation"])[
                    homo
                ]
                * ha
            )
            continue
        _, b = run_gwac(mks, aux, orbs, **kw)
        out[label] = b["eps_qp"][homo] * ha
    out["units"] = "eV, HOMO QP energy"
    out["pade_evaluation"] = "textbook Thiele (ferric) for all but pyscf_defaults"
    return out


def _npts_variant(mf, aux, orbs, npts):
    """QP energies with a different number of Pade nodes (ferric GwConfig.pade_npts),
    textbook Thiele evaluation (ferric's)."""
    from pyscf.gw.gw_ac import GWAC

    gw = GWAC(mf, auxbasis=aux)
    gw.nw = NW
    gw.ac_iw_cutoff = None
    gw.ac_pade_npts = npts
    gw.ac_pade_step_ratio = PADE_STEP_RATIO
    gw.vhf_df = True
    gw.orbs = list(orbs)
    gw.verbose = 0
    gw.kernel()
    eqp, _, _ = textbook_continuation(gw, mf, list(gw.orbs_frz), list(gw.orbs))
    return eqp


def _nw_variant(mf, aux, orbs, nw, vhf_df=True, continuation="pyscf"):
    """QP energies with an nw-point W integral and ferric's fixed 101-point
    Pade grid (nw2 = 100), refined like the main blocks."""
    _, b = run_gwac(
        mf, aux, orbs, vhf_df=vhf_df, nw=nw, nw2=NW, continuation=continuation
    )
    return b["eps_qp"]


def gen_ecp(system):
    xyz = common.MOL_DIR / ECP[system]
    basis_name = ECP_BASIS
    ecp_json = common.basis_json_path(basis_name)
    aux_name = AUX_FOR[basis_name]
    mol, symbols, coords, ll = mol_and_prov_base(xyz, basis_name, ecp_json=ecp_json)
    aux = aux_dict(aux_name, symbols)
    mf, stable = rhf_exact(mol)
    nocc = mol.nelectron // 2
    assert mf.mo_energy[nocc - 1] < 0, f"{system}: unbound HOMO, unphysical RHF"
    orbs = window(nocc, mol.nao_nr())
    gw, g_hf = run_gwac(mf, aux, orbs)
    naux = check_naux(gw.with_df, aux_name, symbols)
    payload = header(mol, basis_name, aux_name, naux, ll)
    payload["rhf"] = {
        "energy": float(mf.e_tot),
        "internal_stable": stable,
        "mo_energy": [float(x) for x in mf.mo_energy],
    }
    payload["g0w0_hf"] = g_hf
    payload["provenance"] = provenance(
        xyz,
        basis_name,
        symbols,
        coords,
        aux_name,
        {"rhf_internal_stable": stable},
        {"blocks": ["rhf", "g0w0_hf"]},
        ecp_json=ecp_json,
    )
    path = common.write_reference(ROW, system, basis_name, payload)
    homo = orbs.index(nocc - 1)
    print(
        f"{system}/{basis_name}: HOMO G0W0@HF {g_hf['eps_qp'][homo] * 27.211386245988:.6f} eV"
        f" -> {path.relative_to(common.ROOT)}"
    )


def run_ugwac(mf, aux, orbs, ef_override=None, nw=NW, frozen=None):
    from pyscf.gw.ugw_ac import UGWAC

    class _UGWAC(UGWAC):
        def get_ef(self, mo_energy=None):
            if ef_override is None:
                return UGWAC.get_ef(self, mo_energy)
            return ef_override

    gw = _UGWAC(mf, frozen=frozen, auxbasis=aux)
    gw.nw = nw
    gw.ac_iw_cutoff = None
    gw.ac_pade_npts = PADE_NPTS
    gw.ac_pade_step_ratio = PADE_STEP_RATIO
    gw.orbs = list(orbs)
    gw.verbose = 0
    gw.kernel()
    return gw


def u_spin_block(mf, gw, s, orbs):
    """Refined QP roots of spin `s` from a UGWAC run."""
    np = _np()
    eqp, eqp_native, sc, resid, sx_df = [], [], [], [], []
    nocc_s = gw.nocc[s]
    for ip, p in enumerate(gw.orbs_frz):
        shift = float(gw.vk[s, p, p] - gw.vxc[s, p, p])
        e0 = float(mf.mo_energy[s][p])
        ac = gw.acobj[s, ip]

        def f(w, ac=ac, e0=e0, shift=shift):
            return w - e0 - (ac.ac_eval(w).real + shift)

        root = _refine(f, float(gw.mo_energy[s][p]))
        eqp.append(root)
        eqp_native.append(float(gw.mo_energy[s][p]))
        sc.append(float(ac.ac_eval(root).real))
        resid.append(abs(f(root)))
        sx_df.append(float(-np.sum(gw.Lpq[s][:, p, :nocc_s] ** 2)))
    return {
        "ef": float(gw.ef),
        "eps_mf": [float(mf.mo_energy[s][p]) for p in orbs],
        "eps_qp": eqp,
        "eps_qp_pyscf_secant": eqp_native,
        "sigma_c_at_qp": sc,
        "sigma_x_df": sx_df,
        "qp_residual_max": float(max(resid)),
        "static_shift_max_abs": float(
            max(abs(gw.vk[s, p, p] - gw.vxc[s, p, p]) for p in gw.orbs_frz)
        ),
    }


# ---------------------------------------------------------------------------
# U-G0W0@UKS/PBE (block `u_g0w0_uks_pbe`, OH/CH3/NH2 cc-pVDZ)
# ---------------------------------------------------------------------------
#
# WHAT FERRIC DOES: the CLI (`method.kind = "gw"`, multiplicity > 1,
# `[rpa] xc`) and the Python `run_u_gw(xc=...)` solve a UKS reference, build
# the per-spin v_xc diagonal with `ferric_gw::vxc_mo::vxc_diagonal_mo`, and
# pass it to `ferric_gw::run_u_gw(.., Some((v_xc_a, v_xc_b)))`, whose per-spin
# QP solve carries Sigma_x - v_xc INSIDE the QP equation
# (crates/ferric-gw/src/u_sigma.rs `qp_per_spin_g0w0` ->
# `solve_qp_for_mo(.., ef, shift)`), as the closed-shell `run_gw(.., Some(vxc))`
# does.
#
# This block stores BOTH:
#   * `eps_qp` / `sigma_c_at_qp`: the textbook G0W0@KS -- the full root of
#         w - eps_ks - (Sigma_x^DF - v_xc) - Re Sigma_c(w) = 0
#     (PySCF ugw_ac's own QP equation). This is the physics reference ferric's
#     U-G0W0@UKS is compared against.
#   * `eps_qp_posthoc` / `sigma_c_at_qp_posthoc`: the post-hoc recipe on the
#     same Sigma_c -- root w0 of w - eps_ks - Re Sigma_c(w) = 0, then
#     eps = w0 + (Sigma_x^DF - v_xc). Kept as a negative control: it differs
#     from the textbook root by 0.38-0.96 eV here, so a ferric result that
#     lands on it means the shift is not reaching the QP equation.
#   `posthoc_minus_textbook_max` records the size of the difference.
#
# Matched recipe (the closed-shell @PBE block's, per spin):
#   * UKS/PBE, EXACT J (no density fitting), (75,110) unpruned Becke grid
#     (OH: (99,590), see UKS_GRID below; the block records it as `grid`),
#     Becke-1988 radii, stability-followed from 3 guesses (common.run_open_shell).
#   * ferric's XC density floor, SPIN-POLARIZED form (ferric-dft vxc.rs
#     `semilocal_vxc_polarized_scratch`): V^sigma is zeroed where
#     rho_sigma <= 1e-10; the energy density is NOT floored there.
#   * per-spin mid-gap ef (ferric u_sigma.rs), one UGWAC run per spin with ef
#     overridden, as the U-G0W0@UHF block does.
#   * Sigma_x: DF with the GW aux, -sum_{P,i} L_{P,pi}^2 from UGWAC's own Lpq.
#     NOT `vhf_df = True`: PYSCF DEFECT (PySCF 2.13.1, pyscf/gw/ugw_ac.py
#     `kernel`, the `if gw.vhf_df is True` branch) builds
#     vk = einsum('Lpi,Liq->pq', ...) WITHOUT the minus sign that gw_ac.py's
#     closed-shell branch has (`vk = -einsum(...)`), i.e. +|Sigma_x|. UGWAC is
#     therefore run with its default exact vk (used only by PySCF's own QP
#     solve, recorded as `eps_qp_pyscf_exact_sx`), and the QP equations above
#     are solved here with the DF Sigma_x.
#   * Pade: textbook Thiele fraction (`thiele_eval`) on PySCF's Sigma_c(ef+iw)
#     at the 18 `_get_ac_idx` nodes, coefficients cross-checked against
#     UGWAC's fit (`thiele_coeffs`).
#
# Sub-block `exact` per spin (2026-11-08): PySCF's Sigma_c(ef+iw) above is NOT
# converged in nw for these radicals -- the per-spin mid-gap ef sits within
# 0.015 Ha of two beta states (OH), so the kernel a/(a^2 + w'^2) has a ridge of
# that width at w' = w, which the nw = 100 Gauss-Legendre W grid does not
# resolve (worst node error 0.11 Ha at nw = 100, 0.02 Ha at 400, against the
# pole sum; the QP energies move by up to ~2 eV with nw). ferric integrates the
# kernel exactly against the interpolated W (sigma.rs sigma_c_at_z_product),
# so its reference is grid-free: `exact_u_drpa` (Casida on the same Lpq) ->
# exact pole-sum Sigma_c at the same 18 nodes -> the same textbook Thiele ->
# the same QP start (`eps_qp`, `eps_qp_posthoc`), plus the exact real-axis
# roots with their weights Z (`real_axis_top_roots`) as a diagnostic of what
# the continuation itself costs.

UKS_CASES = {("oh", "cc-pvdz"), ("ch3", "cc-pvdz"), ("nh2", "cc-pvdz")}

# PBE grid of the `u_g0w0_uks_pbe` block, per system (recorded in the block as
# `grid`; the Rust test runs ferric on it). MAIN_GRID except where the open
# shell has a degenerate hole: OH 2Pi's beta hole can sit at any angle in its
# pi pair, and on (75,110) the energy vs that angle ripples with the angular
# grid (stationary states 1.4e-6 Ha apart, stable ones 4.9e-7, beta orbital
# energies 5.4e-6), so which ripple minimum a run lands in decides the row. On
# (99,590) the ripple is below the row's bars (ferric, 10 hole orientations,
# 2026-11-09: E spread 1.4e-10 Ha, orbital-energy spread 1.9e-9 Ha;
# scripts/queue/out/oh-grid-2026-11-09/). (99,302) is not: 6.3e-9 / 1.8e-7.
UKS_GRID = {"oh": (99, 590)}


def _apply_density_floor_polarized(mf, floor):
    """ferric's spin-polarized XC floor: V^sigma = 0 where rho_sigma <= floor
    (vxc.rs semilocal_vxc_polarized_scratch / xc_batch.rs), energy unfloored."""
    ni = mf._numint
    orig = ni.eval_xc_eff

    def floored(
        xc_code, rho, deriv=1, omega=None, xctype=None, verbose=None, spin=None
    ):
        exc, vxc, fxc, kxc = orig(xc_code, rho, deriv, omega, xctype, verbose, spin)
        if spin == 1 or (hasattr(rho, "ndim") and rho.ndim == 3):
            vxc = vxc.copy()
            for s in range(2):
                rs = rho[s][0] if rho[s].ndim > 1 else rho[s]
                vxc[s][..., rs <= floor] = 0.0
        return exc, vxc, fxc, kxc

    ni.eval_xc_eff = floored


def uks_pbe_factory(density_floor=FERRIC_DENSITY_FLOOR, grid=MAIN_GRID):
    from pyscf import dft

    def factory(mol):
        mf = dft.UKS(mol, xc="PBE,PBE")
        if density_floor is not None:
            _apply_density_floor_polarized(mf, density_floor)
        mf.grids.atom_grid = grid
        mf.grids.prune = None
        mf.grids.radii_adjust = dft.radi.becke_atomic_radii_adjust
        return mf

    return factory


def ferric_qp_start(sc_re, e0, shift):
    """ferric's QP root search (sigma.rs `solve_qp_for_mo`) on a real-axis
    Sigma_c: linearized start with a 4-point FD slope (h = 0.05, Z clamped to
    [0, 1.5]), then <= 30 undamped Newton steps with the same FD slope, stop
    at |step| < 1e-7. Used as the START of the tight Newton, so that when the
    QP equation has several roots (it does for some core-like states here) the
    reference picks the root ferric's solver selects."""
    h = 0.05

    def d(x):
        return (
            -sc_re(x + 2 * h) + 8 * sc_re(x + h) - 8 * sc_re(x - h) + sc_re(x - 2 * h)
        ) / (12 * h)

    z = min(max(1.0 / (1.0 - d(e0)), 0.0), 1.5)
    x = e0 + z * (sc_re(e0) + shift)
    for _ in range(30):
        fp = 1.0 - d(x)
        if abs(fp) < 1e-3:
            break
        step = -(x - e0 - shift - sc_re(x)) / fp
        x += step
        if abs(step) < 1e-7:
            break
    return x


def exact_u_drpa(Lpq, mo_energy, nocc):
    """Unrestricted direct RPA (spin-summed chi, Coulomb kernel) by Casida on
    the RI Lpq: C = D^2 + 2 D^1/2 K D^1/2, (X+Y) = D^1/2 Z / sqrt(Omega).
    Returns (Omega (ns,), rho (naux, ns)), rho = sum_ia L_ia (X+Y)_ia. No
    frequency grid anywhere: the reference for the W frequency integral."""
    np = _np()
    blocks, dvec = [], []
    for s in range(2):
        no = nocc[s]
        e = np.asarray(mo_energy[s])
        L = Lpq[s][:, :no, no:]
        blocks.append(L.reshape(L.shape[0], -1))
        dvec.append((e[no:][None, :] - e[:no][:, None]).ravel())
    Lia = np.concatenate(blocks, axis=1)
    D = np.concatenate(dvec)
    assert D.min() > 0, "non-positive orbital gap in a spin channel"
    sd = np.sqrt(D)
    C = np.diag(D * D) + 2.0 * (sd[:, None] * (Lia.T @ Lia) * sd[None, :])
    w2, Z = np.linalg.eigh(C)
    assert w2.min() > 0, "U-dRPA instability"
    om = np.sqrt(w2)
    return om, Lia @ (sd[:, None] * Z / np.sqrt(om)[None, :])


def exact_sigma_c(Lpq_s, e_s, nocc_s, om, rho, p):
    """Sigma_c,pp(z) of spin s as the exact G0W0 pole sum: occupied n at
    e_n - Omega, virtual n at e_n + Omega, residues (L_pn . rho)^2.
    Returns (f(z) for complex array z, pole positions, residues)."""
    np = _np()
    w = (Lpq_s[:, p, :].T @ rho) ** 2
    e = np.asarray(e_s)
    occ = np.arange(len(e)) < nocc_s
    poles = np.where(occ[:, None], e[:, None] - om[None, :], e[:, None] + om[None, :])

    def f(z):
        z = np.asarray(z, dtype=complex)
        return np.sum(
            w[None] / (z.reshape(-1, 1, 1) - poles[None]), axis=(1, 2)
        ).reshape(z.shape)

    return f, poles.ravel(), w.ravel()


def exact_real_axis_roots(f, poles, wts, e0, shift, half=1.0):
    """Every root of w - e0 - shift - Re Sigma_c(w) on (e0+shift) +/- half
    (one per inter-pole interval, the exact Sigma_c is monotone between its
    poles), with its weight Z = 1/(1 - Sigma_c'), sorted by Z descending."""
    np = _np()
    from scipy.optimize import brentq

    lo, hi = e0 + shift - half, e0 + shift + half
    pin = np.sort(poles[(poles > lo) & (poles < hi)])
    edges = np.concatenate(([lo], pin, [hi]))
    poles_all = poles

    def g(x):
        return x - e0 - shift - float(f(np.array([x]))[0].real)

    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        a, b = a + 1e-10, b - 1e-10
        if b > a and np.sign(g(a)) != np.sign(g(b)):
            x = brentq(g, a, b, xtol=1e-13)
            dsig = -float(np.sum(wts / (x - poles_all) ** 2))
            out.append((float(x), 1.0 / (1.0 - dsig)))
    out.sort(key=lambda t: -t[1])
    return out


def ferric_qp_rule(sc_re, e0, shift):
    """ferric's full QP root rule (sigma.rs `solve_qp_for_mo_with`): the
    Newton of `ferric_qp_start`; if it does not meet |step| < 1e-7 within 30
    steps (or hits |f'| < 1e-3), the root of LARGEST weight Z in (0, 1] among
    all roots within e0 + shift +/- 1 Ha (`qp_root_by_weight`: 4001 samples,
    |f| < 0.5 on both sides of a sign change, bisection, Z from a 4-point FD
    slope with h = 1e-5). Returns (root, rule) with rule "newton" (then
    refined to QP_TOL) or "max_weight"."""
    np = _np()
    h = 0.05

    def d(x, hh=h):
        return (
            -sc_re(x + 2 * hh)
            + 8 * sc_re(x + hh)
            - 8 * sc_re(x - hh)
            + sc_re(x - 2 * hh)
        ) / (12 * hh)

    z = min(max(1.0 / (1.0 - d(e0)), 0.0), 1.5)
    x = e0 + z * (sc_re(e0) + shift)
    for _ in range(30):
        fp = 1.0 - d(x)
        if abs(fp) < 1e-3:
            break
        step = -(x - e0 - shift - sc_re(x)) / fp
        x += step
        if abs(step) < 1e-7:
            return _refine(lambda w: w - e0 - shift - sc_re(w), x), "newton"

    def f(w):
        return w - e0 - shift - sc_re(w)

    c = e0 + shift
    xs = np.linspace(c - 1.0, c + 1.0, 4001)
    fv = np.array([f(w) for w in xs])
    best = None
    for i in range(len(xs) - 1):
        a, b, fa, fb = xs[i], xs[i + 1], fv[i], fv[i + 1]
        if np.sign(fa) != np.sign(fb) and abs(fa) < 0.5 and abs(fb) < 0.5:
            for _ in range(40):
                m = 0.5 * (a + b)
                fm = f(m)
                if np.sign(fm) == np.sign(fa):
                    a, fa = m, fm
                else:
                    b = m
                if b - a < 1e-12:
                    break
            r = 0.5 * (a + b)
            zz = 1.0 / (1.0 - d(r, 1e-5))
            if 0.0 < zz <= 1.0 and (best is None or zz > best[1]):
                best = (r, zz)
    if best is None:
        return float("nan"), "none"
    return float(best[0]), "max_weight"


def u_textbook_spin(gw, mf, s, orbs, exact_rpa=None):
    """Spin `s` of a UGWAC run (ef already overridden to that spin's mid-gap):
    PySCF's Sigma_c(ef + iw) at the Pade nodes, textbook Thiele, and the two QP
    equations of the block comment (shift inside vs the post-hoc recipe)."""
    np = _np()
    from pyscf.gw.ugw_ac import _mo_energy_without_core, get_sigma
    from pyscf.gw.utils.ac_grid import _get_ac_idx, _get_scaled_legendre_roots

    qf, qw = _get_scaled_legendre_roots(gw.nw, X0)
    eval_f = np.concatenate(([0.0], gw.freqs))
    e_frz = np.asarray(
        _mo_energy_without_core(gw, np.asarray(mf.mo_energy)), dtype=float
    )
    orbs_frz = list(gw.orbs_frz)
    sig, omega = get_sigma(
        gw,
        orbs_frz,
        gw.Lpq,
        qf,
        qw,
        gw.ef,
        e_frz,
        iw_cutoff=gw.ac_iw_cutoff,
        eval_freqs=eval_f,
    )
    assert np.allclose(omega, gw.acobj.omega, rtol=0, atol=1e-14), (
        "AC grid differs from UGWAC's"
    )
    idx = _get_ac_idx(
        len(omega), npts=gw.ac_pade_npts, step_ratio=gw.ac_pade_step_ratio
    )
    zn = omega[idx]
    fn = sig[s][:, idx].T  # (npts, norb)
    a = thiele_coeffs(fn, zn)
    coeff_py = np.asarray(gw.acobj.coeff)[:, s, :]
    coeff_rel = float(np.max(np.abs(a - coeff_py) / np.maximum(np.abs(a), 1e-300)))
    assert coeff_rel < 1e-8, (
        f"Thiele coefficients differ from PySCF's: rel {coeff_rel:.2e}"
    )
    interp = float(
        max(
            abs(thiele_eval(z, zn, a[:, i]) - fn[k, i])
            for i in range(len(orbs))
            for k, z in enumerate(zn)
        )
    )
    nocc_s = gw.nocc[s]
    nfc = len(mf.mo_energy[s]) - gw.Lpq[s].shape[1]
    lpq_x = full_lpq(gw, mf.mo_coeff[s], gw.Lpq[s]) if nfc else gw.Lpq[s]
    out = {
        "ef": float(gw.ef),
        "eps_mf": [],
        "v_xc": [],
        "sigma_x_df": [],
        "sigma_x_exact": [],
        "eps_qp": [],
        "sigma_c_at_qp": [],
        "eps_qp_posthoc": [],
        "sigma_c_at_qp_posthoc": [],
        "eps_qp_pyscf_exact_sx": [],
    }
    resid, nroots, nroots_ph = [], [], []
    for ip, p in enumerate(orbs_frz):
        pa = orbs[ip]
        e0 = float(mf.mo_energy[s][pa])
        sx = float(-np.sum(lpq_x[:, pa, : nocc_s + nfc] ** 2))
        vxc = float(gw.vxc[s, p, p])
        shift = sx - vxc
        ai = a[:, ip]

        def f(w, ai=ai, e0=e0, shift=shift):
            return w - e0 - (thiele_eval(w + 0.0j, zn, ai).real + shift)

        def g(w, ai=ai, e0=e0):
            return w - e0 - thiele_eval(w + 0.0j, zn, ai).real

        def sc_re(w, ai=ai):
            return thiele_eval(w + 0.0j, zn, ai).real

        root = _refine(f, ferric_qp_start(sc_re, e0, shift))
        w0 = _refine(g, ferric_qp_start(sc_re, e0, 0.0))
        out["eps_mf"].append(e0)
        out["v_xc"].append(vxc)
        out["sigma_x_df"].append(sx)
        out["sigma_x_exact"].append(float(gw.vk[s, p, p]))
        out["eps_qp"].append(root)
        out["sigma_c_at_qp"].append(float(thiele_eval(root + 0.0j, zn, ai).real))
        out["eps_qp_posthoc"].append(w0 + shift)
        out["sigma_c_at_qp_posthoc"].append(float(thiele_eval(w0 + 0.0j, zn, ai).real))
        out["eps_qp_pyscf_exact_sx"].append(float(gw.mo_energy[s][pa]))
        resid.append(max(abs(f(root)), abs(g(w0))))
        nroots.append(len(_qp_roots_in_window(f, e0 + shift)))
        nroots_ph.append(len(_qp_roots_in_window(g, e0)))
    out["posthoc_minus_textbook_max"] = float(
        max(abs(x - y) for x, y in zip(out["eps_qp_posthoc"], out["eps_qp"]))
    )
    out["qp_residual_max"] = float(max(resid))
    out["ac"] = {
        "continuation": "textbook Thiele continued fraction (ferric pade.rs), numpy on "
        "PySCF ugw_ac Sigma_c(ef+iw); see gen_gw.thiele_eval",
        "ac_nodes_omega": [float(x) for x in zn.imag],
        "ac_nodes_index": [int(i) for i in idx],
        "sigma_c_iw_nodes_re": [
            [float(x) for x in fn[:, i].real] for i in range(len(orbs))
        ],
        "sigma_c_iw_nodes_im": [
            [float(x) for x in fn[:, i].imag] for i in range(len(orbs))
        ],
        "thiele_coeff_max_rel_vs_pyscf": coeff_rel,
        "node_interp_err_textbook": interp,
        "qp_roots_within_1ha_textbook": nroots,
        "qp_roots_within_1ha_posthoc": nroots_ph,
        "root_selection": "tight Newton started from an emulation of ferric's "
        "solve_qp_for_mo search (ferric_qp_start)",
    }
    if exact_rpa is not None:
        out["exact"] = u_exact_spin(gw, mf, s, orbs, zn, exact_rpa, out)
    return out


def u_exact_spin(gw, mf, s, orbs, zn, exact_rpa, tb):
    """The grid-free reference of spin `s` (block comment above UKS_CASES):
    Sigma_c(ef + iw) at the Pade nodes from the exact pole sum, the QP root of
    the textbook Thiele fraction through THOSE values (ferric's start, tight
    Newton), and the exact real-axis roots with their weights."""
    np = _np()
    om, rho = exact_rpa
    nocc_s = gw.nocc[s]
    nfc = len(mf.mo_energy[s]) - gw.Lpq[s].shape[1]
    e_s = np.asarray(mf.mo_energy[s])[nfc:]
    blk = {
        "construction": "U-dRPA Casida on UGWAC's Lpq (exact_u_drpa), pole-sum "
        "Sigma_c; no frequency grid",
        "omega_lowest": [float(x) for x in om[:6]],
        "sigma_c_iw_nodes_re": [],
        "sigma_c_iw_nodes_im": [],
        "eps_qp": [],
        "eps_qp_posthoc": [],
        "root_rule": [],
        "qp_roots_within_1ha": [],
        "real_axis_top_roots": [],
        "pyscf_nw100_minus_exact_nodes_max": [],
    }
    if nfc:
        blk["eps_qp_active_only_exchange"] = []
    for ip, p in enumerate([q - nfc for q in orbs]):
        f, poles, wts = exact_sigma_c(gw.Lpq[s], e_s, nocc_s, om, rho, p)
        fn = f(zn)
        a = thiele_coeffs(fn[:, None], zn)[:, 0]
        e0 = tb["eps_mf"][ip]
        shift = tb["sigma_x_df"][ip] - tb["v_xc"][ip]

        def sc_re(w, a=a):
            return thiele_eval(w + 0.0j, zn, a).real

        def fq(w, e0=e0, shift=shift, sc_re=sc_re):
            return w - e0 - shift - sc_re(w)

        def gq(w, e0=e0, sc_re=sc_re):
            return w - e0 - sc_re(w)

        root, rule = ferric_qp_rule(sc_re, e0, shift)
        w0, _rule0 = ferric_qp_rule(sc_re, e0, 0.0)
        if nfc:
            sx_act = float(-np.sum(gw.Lpq[s][:, p, :nocc_s] ** 2))
            blk["eps_qp_active_only_exchange"].append(
                ferric_qp_rule(sc_re, e0, sx_act - tb["v_xc"][ip])[0]
            )
        blk.setdefault("root_rule", []).append(rule)
        blk["sigma_c_iw_nodes_re"].append([float(x) for x in fn.real])
        blk["sigma_c_iw_nodes_im"].append([float(x) for x in fn.imag])
        blk["eps_qp"].append(root)
        blk["eps_qp_posthoc"].append(w0 + shift)
        blk["qp_roots_within_1ha"].append(len(_qp_roots_in_window(fq, e0 + shift)))
        blk["real_axis_top_roots"].append(
            [list(t) for t in exact_real_axis_roots(f, poles, wts, e0, shift)[:3]]
        )
        py = np.array(tb["ac"]["sigma_c_iw_nodes_re"][ip]) + 1j * np.array(
            tb["ac"]["sigma_c_iw_nodes_im"][ip]
        )
        blk["pyscf_nw100_minus_exact_nodes_max"].append(float(np.max(np.abs(py - fn))))
    return blk


def u_g0w0_uks_pbe_block(mol, aux, orbs, grid=MAIN_GRID):
    uks, mf = common.run_open_shell(
        mol,
        "uks",
        conv_tol=CONV_TOL,
        conv_tol_grad=CONV_TOL_GRAD,
        mf_factory=uks_pbe_factory(grid=grid),
        return_mf=True,
    )
    na, nb = mol.nelec
    ea, eb = mf.mo_energy
    ef = (0.5 * (ea[na - 1] + ea[na]), 0.5 * (eb[nb - 1] + eb[nb]))
    spins = {}
    exact = None
    for s, name in ((0, "alpha"), (1, "beta")):
        gw = run_ugwac(mf, aux, orbs, ef_override=float(ef[s]))
        if exact is None:
            exact = exact_u_drpa(gw.Lpq, mf.mo_energy, (na, nb))
        spins[name] = u_textbook_spin(gw, mf, s, orbs, exact_rpa=exact)
    # The unfloored UKS, for the record only (how much the floor moves eps_mf).
    # Diagnostic: its failure to converge is recorded, not fatal (OH/cc-pVDZ
    # unfloored does not reach conv_tol from any guess, measured 2026-09-25).
    try:
        raw = common.run_open_shell(
            mol,
            "uks",
            conv_tol=CONV_TOL,
            conv_tol_grad=CONV_TOL_GRAD,
            mf_factory=uks_pbe_factory(density_floor=None, grid=grid),
            return_mf=True,
        )[1]
        shift_max = float(
            max(
                abs(mf.mo_energy[s][p] - raw.mo_energy[s][p])
                for s in range(2)
                for p in orbs
            )
        )
    except RuntimeError as e:
        shift_max = f"not measured: unfloored UKS did not converge ({str(e)[:160]})"
    return {
        "orbs": orbs,
        "xc": "PBE",
        "grid": list(grid),
        "j": "exact (no density fitting)",
        "density_floor": FERRIC_DENSITY_FLOOR,
        "density_floor_form": "spin-polarized: V^sigma zeroed where rho_sigma <= floor",
        "density_floor_mo_energy_shift_max": shift_max,
        "ef_convention": "per-spin mid-gap, as ferric u_sigma.rs",
        "uks": uks,
        "alpha": spins["alpha"],
        "beta": spins["beta"],
        "pyscf_defect_vhf_df_sign": (
            "pyscf/gw/ugw_ac.py kernel: vhf_df=True builds vk = +einsum(Lpi,Liq) "
            "(gw_ac.py has -einsum); not used here"
        ),
    }


def u_cohsex_numpy(lpq, energies, nocc, orbs, nfc, shifts):
    """U-COHSEX (u_cohsex.rs) in numpy on per-spin ACTIVE tensors: W(0) from
    I + sum_s 2 L D^-1 L^T, dSEX over the active occupied, COH over every active
    orbital of the spin, plus the static `shifts[s]` (Sigma_x - v_xc)."""
    np = _np()
    naux = lpq[0].shape[0]
    eps = np.eye(naux)
    for s in range(2):
        e, no = energies[s], nocc[s]
        lov = lpq[s][:, :no, no:].reshape(naux, -1)
        d = (e[None, no:] - e[:no, None]).ravel()
        eps += 2.0 * (lov / d) @ lov.T
    wp = np.linalg.inv(eps) - np.eye(naux)
    out = {}
    for s, name in ((0, "alpha"), (1, "beta")):
        sc = []
        for m in [p - nfc for p in orbs]:
            lm = lpq[s][:, m, :]
            diag = np.einsum("Pn,Pn->n", lm, wp @ lm)
            sc.append(float(-np.sum(diag[: nocc[s]]) + 0.5 * np.sum(diag)))
        e_mf = [float(energies[s][p - nfc]) for p in orbs]
        out[name] = {
            "sigma_c": sc,
            "static_shift": [float(x) for x in shifts[s]],
            "eps_qp": [a + b + c for a, b, c in zip(e_mf, sc, shifts[s])],
        }
    return out


def u_frozen_uks_blocks(mol, aux, stored, grid, frozen):
    """U-G0W0 and U-COHSEX @UKS/PBE with a frozen core, on the state of the
    stored all-electron block, whose grid-free QP energies the same functions
    must reproduce at frozen core 0 first."""
    np = _np()
    orbs = stored["orbs"]
    uks, mf = common.run_open_shell(
        mol,
        "uks",
        conv_tol=CONV_TOL,
        conv_tol_grad=CONV_TOL_GRAD,
        mf_factory=uks_pbe_factory(grid=grid),
        return_mf=True,
    )
    d_e = abs(uks["energy"] - stored["uks"]["energy"])
    assert d_e < 1e-9, f"UKS/PBE energy moved by {d_e:.2e} Ha"
    na, nb = mol.nelec
    e = [np.asarray(x, float) for x in mf.mo_energy]
    ef = [0.5 * (e[0][na - 1] + e[0][na]), 0.5 * (e[1][nb - 1] + e[1][nb])]
    spins, anchor, lpq = {}, 0.0, None
    for nfc in (0, frozen):
        exact = None
        for s, name in ((0, "alpha"), (1, "beta")):
            gw = run_ugwac(mf, aux, orbs, ef_override=float(ef[s]), frozen=nfc or None)
            if exact is None:
                exact = exact_u_drpa(gw.Lpq, [x[nfc:] for x in e], (na - nfc, nb - nfc))
            blk = u_textbook_spin(gw, mf, s, orbs, exact_rpa=exact)
            if nfc == 0:
                want = stored[name]["exact"]["eps_qp"]
                got = blk["exact"]["eps_qp"]
                anchor = max(anchor, max(abs(a - b) for a, b in zip(got, want)))
            else:
                spins[name] = blk
            lpq = gw.Lpq
    print(f"  frozen core 0 vs the stored exact block: {anchor:.1e} Ha")
    assert anchor < 1e-7, f"frozen core 0 misses the stored block by {anchor:.2e}"
    shifts = [
        [a - b for a, b in zip(spins[n]["sigma_x_df"], spins[n]["v_xc"])]
        for n in ("alpha", "beta")
    ]
    cohsex = u_cohsex_numpy(
        lpq, [x[frozen:] for x in e], (na - frozen, nb - frozen), orbs, frozen, shifts
    )
    head = {
        "orbs": orbs,
        "frozen": frozen,
        "xc": "PBE",
        "grid": list(grid),
        "uks_energy": float(uks["energy"]),
        "frozen_core_0_vs_stored_exact_max": float(anchor),
        "exchange": "Sigma_x over every occupied orbital of the spin (full_lpq); "
        "chi0, W and Sigma_c over the active orbitals",
    }
    return {**head, **spins}, {**head, **cohsex}


def _print_defect(label, orbs, right, wrong):
    ha = 27.211386245988
    for p, a, b in zip(orbs, right, wrong):
        print(
            f"{label} MO {p}: {a:+.8f} Ha; core exchange left out {(b - a) * ha:+.4f} eV"
        )


def closed_frozen_ks_blocks(mol, mks, aux, stored, frozen):
    """(G0W0, COHSEX) at `mks` with a frozen core. The all-electron grid-free
    block `stored` must come out of the same functions first."""
    orbs = stored["orbs"]
    d_e = abs(mks.e_tot - stored["rks_energy"])
    assert d_e < 1e-9, f"RKS energy moved by {d_e:.2e} Ha"
    gw0, blk0 = run_gwac(mks, aux, orbs, vhf_df=True, continuation="textbook")
    again = closed_exact_block(gw0, mks, blk0, True)["eps_qp"]
    anchor = max(abs(a - b) for a, b in zip(again, stored["exact"]["eps_qp"]))
    print(f"  frozen core 0 vs the stored exact block: {anchor:.1e} Ha")
    assert anchor < 1e-7, f"frozen core 0 misses the stored block by {anchor:.2e}"
    # U-COHSEX numpy at alpha = beta is the closed-shell COHSEX.
    e = _np().asarray(mks.mo_energy, float)
    no = mol.nelectron // 2
    zero = [0.0] * len(orbs)
    u = u_cohsex_numpy([gw0.Lpq] * 2, [e, e], (no, no), orbs, 0, [zero, zero])
    c0 = cohsex_block(gw0, mks, orbs)["eps_qp"]
    assert max(abs(a - b) for a, b in zip(u["alpha"]["eps_qp"], c0)) < 1e-10

    gw, blk = run_gwac(mks, aux, orbs, frozen=frozen, continuation="textbook")
    blk["exact"] = closed_exact_block(gw, mks, blk, True)
    d_py = blk["exact"]["pyscf_nw100_eps_qp_minus_exact_max"]
    print(f"  PySCF gw_ac(frozen={frozen}) vs the pole sum, same shift: {d_py:.1e} Ha")
    blk["rks_energy"] = float(mks.e_tot)
    blk["xc"] = mks.xc
    blk["j"] = "exact (no density fitting)"
    blk["density_floor"] = FERRIC_DENSITY_FLOOR
    blk["frozen_core_0_vs_stored_exact_max"] = float(anchor)
    cohsex = cohsex_block(gw, mks, orbs, ks_shift=True)
    cohsex.update(frozen=frozen, xc=mks.xc, rks_energy=float(mks.e_tot))
    return blk, cohsex


def gen_frozen_core_only(system):
    """Add/refresh ONLY the frozen-core blocks of `system`/cc-pVDZ."""
    import json

    basis_name, frozen = "cc-pvdz", 1
    xyz_rel, mult = (
        (OPEN[system][0], OPEN[system][1]) if system in OPEN else (CLOSED[system][0], 1)
    )
    path = common.reference_path(ROW, system, basis_name)
    payload = json.loads(path.read_text())
    aux_name = AUX_FOR[basis_name]
    mol, symbols, _c, _ll = mol_and_prov_base(
        common.MOL_DIR / xyz_rel, basis_name, mult=mult
    )
    assert payload["nao"] == mol.nao_nr() and payload["aux"] == aux_name
    aux = aux_dict(aux_name, symbols)
    if system in OPEN:
        grid = UKS_GRID.get(system, MAIN_GRID)
        g, c = u_frozen_uks_blocks(mol, aux, payload["u_g0w0_uks_pbe"], grid, frozen)
        new = {"u_g0w0_uks_pbe_fc1": g, "u_cohsex_uks_pbe_fc1": c}
        for s in ("alpha", "beta"):
            x = g[s]["exact"]
            _print_defect(
                f"{system} U-G0W0@UKS/PBE fc1 {s}",
                g["orbs"],
                x["eps_qp"],
                x["eps_qp_active_only_exchange"],
            )
    else:
        mf, _ = rhf_exact(mol)
        assert abs(mf.e_tot - payload["rhf"]["energy"]) < 1e-9, "RHF state"
        old = payload["g0w0_hf_fc1"]
        gw, _blk = run_gwac(mf, aux, old["orbs"], frozen=frozen)
        lpq_x = full_lpq(gw, mf.mo_coeff, gw.Lpq)
        hf = dict(old)
        # QP energies stay as stored: at @HF no shift enters. Only what
        # `sigma_x_df` means changes (it was the active-only sum).
        hf["sigma_x_df_active_only"] = _blk["sigma_x_df_active_only"]
        hf["sigma_x_df"] = [
            float(-(lpq_x[:, p, : mol.nelectron // 2] ** 2).sum()) for p in old["orbs"]
        ]
        g, c = closed_frozen_ks_blocks(
            mol, rks_pbe_exact(mol), aux, payload["g0w0_pbe"], frozen
        )
        new = {"g0w0_hf_fc1": hf, "g0w0_pbe_fc1": g, "cohsex_pbe_fc1": c}
        x = g["exact"]
        _print_defect(
            f"{system} G0W0@PBE fc1",
            g["orbs"],
            x["eps_qp"],
            x["eps_qp_active_only_exchange"],
        )
    prov = payload.pop("provenance")
    payload.update(new)
    blocks = prov.setdefault("blocks", [])
    blocks.extend(k for k in new if k not in blocks)
    prov["frozen_core_generated"] = {
        "git_head": common.git_head(),
        "mode": "gen_gw.py --frozen-core-only (other blocks untouched)",
    }
    payload["provenance"] = prov
    common.write_reference(ROW, system, basis_name, payload)


def gen_open_uks_only(system):
    """Add/refresh ONLY the `u_g0w0_uks_pbe` block of an existing JSON, leaving
    every other block byte-for-byte as it was."""
    import json

    xyz_rel, mult, bases = OPEN[system]
    xyz = common.MOL_DIR / xyz_rel
    for basis_name in bases:
        if (system, basis_name) not in UKS_CASES:
            continue
        path = common.reference_path(ROW, system, basis_name)
        payload = json.loads(path.read_text())
        aux_name = AUX_FOR[basis_name]
        mol, symbols, _coords, _ll = mol_and_prov_base(xyz, basis_name, mult=mult)
        assert payload["nao"] == mol.nao_nr() and payload["aux"] == aux_name
        aux = aux_dict(aux_name, symbols)
        orbs = payload["u_g0w0_uhf"]["orbs"]
        payload["u_g0w0_uks_pbe"] = u_g0w0_uks_pbe_block(
            mol, aux, orbs, grid=UKS_GRID.get(system, MAIN_GRID)
        )
        prov = payload.pop("provenance")
        blocks = prov.setdefault("blocks", [])
        if "u_g0w0_uks_pbe" not in blocks:
            blocks.append("u_g0w0_uks_pbe")
        prov["u_g0w0_uks_pbe_generated"] = {
            "git_head": common.git_head(),
            "mode": "gen_gw.py --uks-only (other blocks untouched)",
        }
        payload["provenance"] = prov
        common.write_reference(ROW, system, basis_name, payload)
        _print_uks(system, basis_name, payload)


def gen_uhf_exact_only(system):
    """Add `u_g0w0_uhf/{alpha,beta}/exact` to every basis of an open-shell
    system: the grid-free reference (block comment above UKS_CASES) for the
    U-G0W0@UHF row -- exact U-dRPA pole-sum Sigma_c at the 18 Pade nodes,
    textbook Thiele, ferric's root rule (`ferric_qp_rule`), no static shift.
    The UHF is re-solved and must reproduce the stored energy to 1e-8 Ha (the
    same state); every other block stays byte-for-byte."""
    import json

    np = _np()
    from pyscf.gw.utils.ac_grid import _get_ac_idx

    xyz_rel, mult, bases = OPEN[system]
    xyz = common.MOL_DIR / xyz_rel
    for basis_name in bases:
        path = common.reference_path(ROW, system, basis_name)
        payload = json.loads(path.read_text())
        aux_name = AUX_FOR[basis_name]
        mol, symbols, _c, _ll = mol_and_prov_base(xyz, basis_name, mult=mult)
        aux = aux_dict(aux_name, symbols)
        _u, mf = common.run_open_shell(
            mol, "uhf", conv_tol=CONV_TOL, conv_tol_grad=CONV_TOL_GRAD, return_mf=True
        )
        e_ref = payload["uhf"]["energy"]
        assert abs(mf.e_tot - e_ref) < 1e-8, (
            f"{system}/{basis_name}: UHF {mf.e_tot:.10f} is not the stored state {e_ref:.10f}"
        )
        blk = payload["u_g0w0_uhf"]
        orbs = blk["orbs"]
        na, nb = mol.nelec
        ea, eb = mf.mo_energy
        efs = (0.5 * (ea[na - 1] + ea[na]), 0.5 * (eb[nb - 1] + eb[nb]))
        exact = None
        for s, name in ((0, "alpha"), (1, "beta")):
            gw = run_ugwac(mf, aux, orbs, ef_override=float(efs[s]))
            if exact is None:
                exact = exact_u_drpa(gw.Lpq, mf.mo_energy, (na, nb))
            om, rho = exact
            eval_f = np.concatenate(([0.0], gw.freqs))
            idx = _get_ac_idx(len(eval_f), npts=PADE_NPTS, step_ratio=PADE_STEP_RATIO)
            zn = efs[s] + 1j * eval_f[idx]
            out = {
                "construction": "U-dRPA Casida pole sum at the Pade nodes, textbook "
                "Thiele, ferric_qp_rule, no static shift (gen_gw.gen_uhf_exact_only)",
                "eps_qp": [],
                "sigma_c_at_qp": [],
                "root_rule": [],
                "pyscf_nw100_eps_qp_minus_exact_max": 0.0,
            }
            e_s = np.asarray(mf.mo_energy[s])
            for ip, p in enumerate(orbs):
                f, _poles, _w = exact_sigma_c(gw.Lpq[s], e_s, (na, nb)[s], om, rho, p)
                a = thiele_coeffs(f(zn)[:, None], zn)[:, 0]

                def sc_re(w, a=a):
                    return thiele_eval(w + 0.0j, zn, a).real

                root, rule = ferric_qp_rule(sc_re, float(e_s[p]), 0.0)
                out["eps_qp"].append(root)
                out["sigma_c_at_qp"].append(float(sc_re(root)))
                out["root_rule"].append(rule)
            out["pyscf_nw100_eps_qp_minus_exact_max"] = float(
                max(abs(x - y) for x, y in zip(out["eps_qp"], blk[name]["eps_qp"]))
            )
            blk[name]["exact"] = out
            print(
                f"{system}/{basis_name} UHF {name}: exact eps_qp "
                f"{[round(v * 27.211386245988, 4) for v in out['eps_qp']]} eV, "
                f"|PySCF nw100 - exact| max "
                f"{out['pyscf_nw100_eps_qp_minus_exact_max'] * 27211.386245988:.3f} meV, "
                f"rule {out['root_rule']}",
                flush=True,
            )
        prov = payload.pop("provenance")
        prov["u_g0w0_uhf_exact_generated"] = {
            "git_head": common.git_head(),
            "mode": "gen_gw.py --uhf-exact-only (other blocks untouched)",
        }
        payload["provenance"] = prov
        common.write_reference(ROW, system, basis_name, payload)


def exact_r_drpa(Lpq, mo_energy, nocc):
    """Closed-shell (singlet) direct RPA by Casida on the RI Lpq:
    C = D^2 + 4 D^1/2 K D^1/2, rho = sqrt(2) L_ia (X+Y). Equal to
    `exact_u_drpa` on the spin-duplicated problem (asserted by
    `closed_exact_block`); the triplet half carries no Coulomb residue."""
    np = _np()
    e = np.asarray(mo_energy)
    lia = Lpq[:, :nocc, nocc:].reshape(Lpq.shape[0], -1)
    d = (e[nocc:][None, :] - e[:nocc][:, None]).ravel()
    assert d.min() > 0, "non-positive orbital gap"
    sd = np.sqrt(d)
    w2, z = np.linalg.eigh(
        np.diag(d * d) + 4.0 * (sd[:, None] * (lia.T @ lia) * sd[None, :])
    )
    assert w2.min() > 0, "dRPA instability"
    om = np.sqrt(w2)
    return om, np.sqrt(2.0) * (lia @ (sd[:, None] * z / np.sqrt(om)[None, :]))


def closed_exact_block(gw, mf, blk, ks):
    """The grid-free reference of one closed-shell G0W0 block: Sigma_c(ef + iw)
    at the 18 Pade nodes from the exact dRPA pole sum (no W frequency grid),
    textbook Thiele through those values, ferric's root rule (`ferric_qp_rule`).
    Static shift Sigma_x(DF) - v_xc for a KS block (as ferric), 0 at @HF (ferric
    passes no v_xc there). Also stores the exact real-axis roots (largest Z
    first), which measure the analytic continuation itself."""
    np = _np()
    from pyscf.gw.utils.ac_grid import _get_ac_idx, _get_scaled_legendre_roots

    lpq = np.asarray(gw.Lpq)
    # The active orbitals; `nfc` maps an absolute MO index to them.
    nfc = len(mf.mo_energy) - lpq.shape[1]
    assert nfc == blk.get("frozen", 0), "Lpq and block disagree on the frozen core"
    e = np.asarray(mf.mo_energy, dtype=float)[nfc:]
    nocc = int(gw.nocc)
    om, rho = exact_r_drpa(lpq, e, nocc)
    # Anchor: the closed-shell Casida equals the spin-duplicated U Casida.
    om_u, rho_u = exact_u_drpa(np.array([lpq, lpq]), [e, e], (nocc, nocc))
    # The stored block's ef (the z at which the plain nodes were sampled),
    # after checking the re-solved SCF is the same state.
    ef_now = 0.5 * (e[nocc - 1] + e[nocc])
    ef = float(blk["ef"])
    assert abs(ef_now - ef) < 1e-8, f"ef {ef_now} vs stored {ef}"
    zz = ef + 1j * np.array([0.0, 0.3, 2.0])
    p0 = blk["orbs"][0] - nfc
    d_anchor = float(
        np.max(
            np.abs(
                exact_sigma_c(lpq, e, nocc, om, rho, p0)[0](zz)
                - exact_sigma_c(lpq, e, nocc, om_u, rho_u, p0)[0](zz)
            )
        )
    )
    assert d_anchor < 1e-10, f"closed vs U Casida: {d_anchor:.2e} Ha"
    leg, _ = _get_scaled_legendre_roots(NW, X0)
    eval_f = np.concatenate(([0.0], leg))
    idx = _get_ac_idx(len(eval_f), npts=PADE_NPTS, step_ratio=PADE_STEP_RATIO)
    zn = ef + 1j * eval_f[idx]
    out = {
        "construction": "closed-shell dRPA Casida pole sum on GWAC's Lpq "
        "(exact_r_drpa), Sigma_c at the 18 Pade nodes, textbook Thiele, "
        "ferric_qp_rule; no W frequency grid (gen_gw.py --closed-exact-only)",
        "static_shift": "sigma_x_df - v_mf" if ks else "0 (HF)",
        "closed_vs_u_casida_anchor": d_anchor,
        "omega_lowest": [float(x) for x in om[:6]],
        "sigma_c_iw_nodes_re": [],
        "sigma_c_iw_nodes_im": [],
        "eps_qp": [],
        "sigma_c_at_qp": [],
        "root_rule": [],
        "real_axis_top_roots": [],
    }
    controls = {"sigma_x_used": [], "sigma_x_df_active_only": []}
    for ip, p in enumerate([q - nfc for q in blk["orbs"]]):
        f, poles, wts = exact_sigma_c(lpq, e, nocc, om, rho, p)
        fn = f(zn)
        a = thiele_coeffs(fn[:, None], zn)[:, 0]
        shift = blk["sigma_x_df"][ip] - blk["v_mf"][ip] if ks else 0.0

        def sc_re(w, a=a):
            return thiele_eval(w + 0.0j, zn, a).real

        root, rule = ferric_qp_rule(sc_re, float(e[p]), shift)
        if ks and nfc:
            for sx_name, roots in controls.items():
                sh = blk[sx_name][ip] - blk["v_mf"][ip]
                roots.append(ferric_qp_rule(sc_re, float(e[p]), sh)[0])
        out["sigma_c_iw_nodes_re"].append([float(x) for x in fn.real])
        out["sigma_c_iw_nodes_im"].append([float(x) for x in fn.imag])
        out["eps_qp"].append(root)
        out["sigma_c_at_qp"].append(float(sc_re(root)))
        out["root_rule"].append(rule)
        out["real_axis_top_roots"].append(
            [
                list(t)
                for t in exact_real_axis_roots(f, poles, wts, float(e[p]), shift)[:3]
            ]
        )
    if ks and nfc:
        # PySCF's own frozen run has the exact (not the fitted) exchange in its
        # shift: compare it with the pole-sum root at that same shift.
        out["eps_qp_exact_exchange"] = controls["sigma_x_used"]
        # The defect: core exchange missing from Sigma_x, present in v_mf.
        out["eps_qp_active_only_exchange"] = controls["sigma_x_df_active_only"]
    like = out.get("eps_qp_exact_exchange", out["eps_qp"])
    out["pyscf_nw100_eps_qp_minus_exact_max"] = float(
        max(abs(x - y) for x, y in zip(like, blk["eps_qp"]))
    )
    return out


def gen_closed_exact_only(system):
    """Add `g0w0_hf/exact` and (where present) `g0w0_pbe/exact` to every basis
    of a closed-shell system (`closed_exact_block`). The SCF is re-solved and
    must reproduce the stored energy to 1e-9 Ha; every other block stays
    byte-for-byte."""
    import json

    xyz_rel, bases = CLOSED[system]
    xyz = common.MOL_DIR / xyz_rel
    ha_mev = 27211.386245988
    for basis_name in bases:
        path = common.reference_path(ROW, system, basis_name)
        payload = json.loads(path.read_text())
        aux_name = AUX_FOR[basis_name]
        mol, symbols, _c, _ll = mol_and_prov_base(xyz, basis_name)
        aux = aux_dict(aux_name, symbols)
        mf, _ = rhf_exact(mol)
        assert abs(mf.e_tot - payload["rhf"]["energy"]) < 1e-9, "RHF state"
        blocks = [("g0w0_hf", mf, False)]
        if "g0w0_pbe" in payload:
            mks = rks_pbe_exact(mol)
            assert abs(mks.e_tot - payload["g0w0_pbe"]["rks_energy"]) < 1e-9, (
                "RKS state"
            )
            blocks.append(("g0w0_pbe", mks, True))
        for name, m, ks in blocks:
            blk = payload[name]
            gw, _ = run_gwac(m, aux, blk["orbs"], vhf_df=ks, nw=20, nw2=NW)
            blk["exact"] = closed_exact_block(gw, m, blk, ks)
            x = blk["exact"]
            print(
                f"{system}/{basis_name} {name}: exact eps_qp "
                f"{[round(v * 27.211386245988, 4) for v in x['eps_qp']]} eV, "
                f"|PySCF nw100 - exact| max "
                f"{x['pyscf_nw100_eps_qp_minus_exact_max'] * ha_mev:.3f} meV, "
                f"rule {x['root_rule']}",
                flush=True,
            )
        prov = payload.pop("provenance")
        prov["g0w0_closed_exact_generated"] = {
            "git_head": common.git_head(),
            "mode": "gen_gw.py --closed-exact-only (other blocks untouched)",
        }
        payload["provenance"] = prov
        common.write_reference(ROW, system, basis_name, payload)


def gen_ecp_exact_only(system):
    """`gen_closed_exact_only` for an ECP row: adds `g0w0_hf/exact` only."""
    import json

    xyz = common.MOL_DIR / ECP[system]
    basis_name = ECP_BASIS
    ecp_json = common.basis_json_path(basis_name)
    path = common.reference_path(ROW, system, basis_name)
    payload = json.loads(path.read_text())
    mol, symbols, _c, _ll = mol_and_prov_base(xyz, basis_name, ecp_json=ecp_json)
    aux = aux_dict(AUX_FOR[basis_name], symbols)
    mf, _ = rhf_exact(mol)
    assert abs(mf.e_tot - payload["rhf"]["energy"]) < 1e-9, "RHF state"
    blk = payload["g0w0_hf"]
    gw, _ = run_gwac(mf, aux, blk["orbs"], nw=20, nw2=NW)
    blk["exact"] = closed_exact_block(gw, mf, blk, False)
    x = blk["exact"]
    print(
        f"{system}/{basis_name} g0w0_hf: exact eps_qp "
        f"{[round(v * 27.211386245988, 4) for v in x['eps_qp']]} eV, |PySCF nw100 - exact| max "
        f"{x['pyscf_nw100_eps_qp_minus_exact_max'] * 27211.386245988:.3f} meV, "
        f"rule {x['root_rule']}",
        flush=True,
    )
    prov = payload.pop("provenance")
    prov["g0w0_closed_exact_generated"] = {
        "git_head": common.git_head(),
        "mode": "gen_gw.py --closed-exact-only (other blocks untouched)",
    }
    payload["provenance"] = prov
    common.write_reference(ROW, system, basis_name, payload)


def _print_uks(system, basis_name, payload):
    ha = 27.211386245988
    blk = payload["u_g0w0_uks_pbe"]
    for spin in ("alpha", "beta"):
        b = blk[spin]
        print(
            f"{system}/{basis_name} UKS {spin}: E_UKS {blk['uks']['energy']:.10f} "
            f"max|posthoc - textbook| {b['posthoc_minus_textbook_max'] * ha * 1e3:.1f} meV "
            f"resid {b['qp_residual_max']:.1e} roots {b['ac']['qp_roots_within_1ha_textbook']}",
            flush=True,
        )
        if "exact" in b:
            x = b["exact"]
            print(
                f"  exact: eps_qp {[round(v * ha, 4) for v in x['eps_qp']]} eV, "
                f"nw100-vs-exact node err max "
                f"{max(x['pyscf_nw100_minus_exact_nodes_max']):.2e} Ha, "
                f"roots {x['qp_roots_within_1ha']} rule {x['root_rule']}",
                flush=True,
            )


def gen_open(system):
    xyz_rel, mult, bases = OPEN[system]
    xyz = common.MOL_DIR / xyz_rel
    for basis_name in bases:
        aux_name = AUX_FOR[basis_name]
        mol, symbols, coords, ll = mol_and_prov_base(xyz, basis_name, mult=mult)
        aux = aux_dict(aux_name, symbols)
        uhf, mf = common.run_open_shell(
            mol,
            "uhf",
            conv_tol=CONV_TOL,
            conv_tol_grad=CONV_TOL_GRAD,
            return_mf=True,
        )
        na, nb = mol.nelec
        orbs = window(max(na, nb), mol.nao_nr())
        ea, eb = mf.mo_energy
        ef_a = 0.5 * (ea[na - 1] + ea[na])
        ef_b = 0.5 * (eb[nb - 1] + eb[nb])
        gw_a = run_ugwac(mf, aux, orbs, ef_override=float(ef_a))
        gw_b = run_ugwac(mf, aux, orbs, ef_override=float(ef_b))
        gw_n = run_ugwac(mf, aux, orbs)
        naux = check_naux(gw_a.with_df, aux_name, symbols)
        payload = header(mol, basis_name, aux_name, naux, ll)
        payload["uhf"] = uhf
        payload["u_g0w0_uhf"] = {
            "orbs": orbs,
            "ef_convention": "per-spin mid-gap, as ferric u_sigma.rs",
            "alpha": u_spin_block(mf, gw_a, 0, orbs),
            "beta": u_spin_block(mf, gw_b, 1, orbs),
        }
        payload["diagnostics"] = {
            "pyscf_native_common_ef": {
                "ef": float(gw_n.ef),
                "alpha_eps_qp": u_spin_block(mf, gw_n, 0, orbs)["eps_qp"],
                "beta_eps_qp": u_spin_block(mf, gw_n, 1, orbs)["eps_qp"],
            }
        }
        if basis_name == "cc-pvdz":
            payload["diagnostics"]["old_recipe"] = old_u_recipe(mol, aux, orbs)
        blocks = ["uhf", "u_g0w0_uhf", "diagnostics"]
        if (system, basis_name) in UKS_CASES:
            payload["u_g0w0_uks_pbe"] = u_g0w0_uks_pbe_block(
                mol, aux, orbs, grid=UKS_GRID.get(system, MAIN_GRID)
            )
            blocks.append("u_g0w0_uks_pbe")
        payload["provenance"] = provenance(
            xyz,
            basis_name,
            symbols,
            coords,
            aux_name,
            {"uhf": uhf["stability"]},
            {"blocks": blocks},
        )
        path = common.write_reference(ROW, system, basis_name, payload)
        ha = 27.211386245988
        blk = payload["u_g0w0_uhf"]
        print(
            f"{system}/{basis_name}: E_UHF {uhf['energy']:.10f}  "
            f"a-HOMO {blk['alpha']['eps_qp'][orbs.index(na - 1)] * ha:.5f} "
            f"b-HOMO {blk['beta']['eps_qp'][orbs.index(nb - 1)] * ha:.5f} eV"
            f" -> {path.relative_to(common.ROOT)}"
        )
        if "u_g0w0_uks_pbe" in payload:
            _print_uks(system, basis_name, payload)


def old_u_recipe(mol, aux, orbs):
    """scripts/gw100/pyscf_u_g0w0.py's recipe: DF-UHF with the GW aux, common ef."""
    from pyscf import scf

    ha = 27.211386245988
    mf = scf.UHF(mol).density_fit(auxbasis=aux)
    mf.conv_tol = CONV_TOL
    mf.verbose = 0
    mf.kernel()
    gw = run_ugwac(mf, aux, orbs)
    na, nb = mol.nelec
    return {
        "e_uhf_df": float(mf.e_tot),
        "alpha_homo_qp_ev": float(gw.mo_energy[0][na - 1] * ha),
        "beta_homo_qp_ev": float(gw.mo_energy[1][nb - 1] * ha),
        "alpha_homo_mf_ev": float(mf.mo_energy[0][na - 1] * ha),
        "beta_homo_mf_ev": float(mf.mo_energy[1][nb - 1] * ha),
        "note": "DF-UHF with an MP2-fitting aux + exact Sigma_x makes vk - v_mf != 0 "
        "(a static shift ferric does not have); ef is PySCF's common one",
    }


def main(argv):
    if "--cohsex-ks-only" in argv:
        rest = [a for a in argv if a != "--cohsex-ks-only"]
        for s in rest or sorted({sys_ for sys_, _ in COHSEX_CASES & PBE_CASES}):
            gen_cohsex_ks_only(s)
        return
    if "--frozen-core-only" in argv:
        rest = [a for a in argv if a != "--frozen-core-only"]
        for s in rest or ["h2o", "oh"]:
            gen_frozen_core_only(s)
        return
    if "--uks-only" in argv:
        # Add/refresh only the U-G0W0@UKS/PBE block in the existing JSONs.
        rest = [a for a in argv if a != "--uks-only"]
        for s in rest or sorted({sys_ for sys_, _ in UKS_CASES}):
            gen_open_uks_only(s)
        return
    if "--closed-exact-only" in argv:
        # Add only the grid-free `exact` sub-blocks of the closed-shell G0W0 rows.
        rest = [a for a in argv if a != "--closed-exact-only"]
        for s in rest or sorted(CLOSED) + sorted(ECP):
            if s in ECP:
                gen_ecp_exact_only(s)
            else:
                gen_closed_exact_only(s)
        return
    if "--uhf-exact-only" in argv:
        # Add only the grid-free `exact` sub-block of the U-G0W0@UHF rows.
        rest = [a for a in argv if a != "--uhf-exact-only"]
        for s in rest or sorted(OPEN):
            gen_uhf_exact_only(s)
        return
    want = set(argv) or (set(CLOSED) | set(ECP) | set(OPEN))
    for s in CLOSED:
        if s in want:
            gen_closed(s)
    for s in ECP:
        if s in want:
            gen_ecp(s)
    for s in OPEN:
        if s in want:
            gen_open(s)
    unknown = want - set(CLOSED) - set(ECP) - set(OPEN)
    if unknown:
        raise SystemExit(f"unknown systems: {sorted(unknown)}")


if __name__ == "__main__":
    main(sys.argv[1:])
