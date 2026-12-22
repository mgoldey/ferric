//! VALIDATION tier — VALIDATION.md rows "G0W0", "G0W0@HF+ECP", "U-G0W0" and
//! "COHSEX/evGW₀/evGW".
//!
//! Runs only in the weekly `validation` CI job (and on demand):
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo nextest run -p ferric-gw --release \
//!     --test validation_gw --run-ignored only -E 'binary(/^validation_/)'
//! ```
//!
//! # What is compared
//!
//! ferric quasiparticle energies for a window HOMO−2 … LUMO+2 (ferric's default
//! QP range; six states per spin) against PySCF 2.13 `gw_ac` / `ugw_ac`, fed
//! ferric's OWN bundled orbital JSON, RI-aux JSON, ECP and Bohr geometry
//! (`scripts/validation/common.py`):
//!
//! | test | systems / basis (aux) | reference |
//! |---|---|---|
//! | G0W0@HF | H2O, NH3, N2 / cc-pVDZ (cc-pvdz-ri), aug-cc-pVDZ (aug-cc-pvdz-rifit) | the grid-free dRPA pole sum at the Padé nodes (sub-block `exact`), and `gw_ac` itself |
//! | G0W0@PBE | H2O / cc-pVDZ, aug-cc-pVDZ; N2 / cc-pVDZ | the grid-free `exact` sub-block (`gw_ac`'s Σx(DF) − v_xc, `vhf_df = True`); `gw_ac`'s own QP energies are a must-miss control |
//! | G0W0@HF, frozen core 1 | H2O / cc-pVDZ | `gw_ac`, `frozen = 1` |
//! | G0W0@PBE and COHSEX@PBE, frozen core 1 | H2O / cc-pVDZ | the grid-free `exact` sub-block of `g0w0_pbe_fc1`; numpy (`cohsex_pbe_fc1`) |
//! | U-G0W0@UKS/PBE and U-COHSEX@UKS/PBE, frozen core 1 | OH / cc-pVDZ | the grid-free `exact` sub-block of `u_g0w0_uks_pbe_fc1`; numpy (`u_cohsex_uks_pbe_fc1`) |
//! | G0W0@HF + ECP | I2, Xe, Ag2 / aug-cc-pVDZ-PP (def2-tzvp-rifit) | the grid-free `exact` sub-block, same inline ECP |
//! | U-G0W0@UHF | OH, CH3, NH2 / cc-pVDZ, aug-cc-pVDZ; O2 (³Σg⁻), CH2 (³B1) / aug-cc-pVDZ | `ugw_ac` on a stability-checked UHF |
//! | U-G0W0@UKS/PBE | OH, CH3, NH2 / cc-pVDZ | `ugw_ac` Σc(iω) on a stability-checked exact-J UKS/PBE (the plain integral), and the grid-free U-dRPA pole sum at the same Padé nodes, textbook Thiele, ferric's root rule, Σx − v_xc inside the QP equation (block `u_g0w0_uks_pbe`, sub-block `exact`) |
//! | COHSEX@HF | H2O, N2 / cc-pVDZ | numpy on PySCF's Lpq and Π(0) |
//! | COHSEX@PBE | H2O, N2 / cc-pVDZ | same numpy on the `g0w0_pbe` RKS orbitals + PySCF Σx(DF) − v_xc (`vhf_df = True`, ferric's density floor) |
//! | evGW₀@HF, evGW@HF | H2O / cc-pVDZ | PySCF `gw_ac.get_sigma` iterated as ferric iterates |
//!
//! PySCF has no evGW; the generator iterates PySCF's own `get_sigma` (it takes
//! separate G and W orbital energies) with ferric's update rule: Jacobi
//! updates of the QP window only, ef and ε_mf held at the mean-field values, W
//! frozen (evGW₀) or rebuilt (evGW).
//!
//! References: `scripts/validation/gen_gw.py` →
//! `testdata/reference/validation/gw/<system>_<basis>.json`.
//!
//! # The like-for-like recipe (read from the code)
//!
//! * W: `trunc_thresh = 0` with the Lanczos eigensolver is the full-rank
//!   dielectric eigenbasis (one dense eigh of I + Π(0)), and `sigma_c_at_z`
//!   contracts the FULL inverse-dielectric matrix in it, so ferric's W is the
//!   ordinary RI W that PySCF builds in the Cholesky basis.
//! * W frequency integral: Gauss–Legendre, ω = u₀(1+x)/(1−x), u₀ = 0.5,
//!   100 points on both sides (`N_QUAD`; PySCF `nw = 100`).
//! * Padé: ferric samples Σc(ef + iω) on [0] + GL(100, u₀ = 0.5), picks 18
//!   nodes with PySCF's `_get_ac_idx` (step ratio 2/3) and fits Thiele. PySCF
//!   does the same on its W grid, but cuts it at `ac_iw_cutoff` (5 Ha by
//!   default); the generator sets the cut to `None`, so the nodes coincide,
//!   and so do the Thiele coefficients (same recursion; the generator asserts
//!   it). The EVALUATION of the fraction does not.
//! * PySCF DEFECT (PySCF 2.13.1, `pyscf/gw/utils/ac_grid.py`,
//!   `pade_thiele_ndarray`, reached through `PadeAC.ac_eval`): it seeds
//!   `X = coeff[-1] * (freqs - zn[-2])` and then loops `idx = ncoeff-1 … 1`
//!   with `X = coeff[idx] * (freqs - zn[idx-1]) / (1 + X)`. The first pass
//!   applies `coeff[-1]` a second time, so the innermost level is
//!   1 + a_{N−1}(z−z_{N−2})/(1 + a_{N−1}(z−z_{N−2})) instead of
//!   1 + a_{N−1}(z−z_{N−2}), and the fraction does not interpolate the data it
//!   was fitted to (up to 1.8e-3 Ha off at the nodes, H2O/cc-pVDZ). ferric's
//!   `pade.rs` `PadeCF::eval` is the standard Thiele fraction
//!   a₀/(1 + a₁(z−z₀)/(1 + … a_{N−1}(z−z_{N−2}))), which reproduces its nodes
//!   to 1e-16. MEASURED effect on Σc(ε_qp) with the same Σc(iω) and the same
//!   coefficients: @HF ≤1.2e-7 Ha (H2O/cc-pVDZ), so the @HF, ECP, U-G0W0 and
//!   ev references keep PySCF's evaluation; @PBE up to 7.14e-3 Ha
//!   (H2O/cc-pVDZ HOMO−2; 1.1e-6 at HOMO−1/HOMO, 1.16e-5 at LUMO+2; N2 LUMO+2
//!   1.4e-5), because the KS roots sit further from ef. THEREFORE every
//!   `g0w0_pbe` reference uses the standard Thiele fraction, re-implemented in
//!   numpy on PySCF's own Σc(ef + iω) (`gen_gw.py` `textbook_continuation`);
//!   PySCF's numbers are kept as `eps_qp_pyscf_pade` /
//!   `sigma_c_at_qp_pyscf_pade`.
//! * Imaginary axis, no continuation: Σc(ef + iω) at the 18 Padé nodes is
//!   stored under `g0w0_pbe/ac` (and `g0w0_hf/ac` for H2O and N2 cc-pVDZ), and
//!   `sigma_c_imag_axis_*` compares ferric's `sigma::sigma_c_at_z` there
//!   directly — the like-for-like check of Σc itself, independent of how
//!   either code continues it (`TOL_SIGMA_C_IW`).
//! * QP equation: the full root of ω − ε_mf − (Σx − v_xc) − ReΣc(ω) = 0 on
//!   both sides (PySCF's secant answer is re-solved at 1e-12 on the Padé —
//!   PySCF's object for @HF, the textbook fraction for @PBE). On PySCF's
//!   Σc(iω), ferric's own Newton (linearized start, 4-point FD slope, h = 0.05)
//!   lands on the reference root to ≤9e-10 Ha for every H2O @PBE state.
//! * Σx is density-fitted with the GW aux in ferric; the @PBE reference uses
//!   `vhf_df = True` so the static shift Σx − v_xc is the same object. For an
//!   HF reference ferric applies no shift and PySCF's vk − v_mf is 0 (the
//!   generator records it at ≤1e-13 Ha).
//! * SCF: exact 4-index integrals on both sides (PBE: `df_j_aux = Some("")`;
//!   grid (75,110) unpruned Becke, ferric's default; OH's UKS/PBE block is
//!   on (99,590), see `uks_grid`).
//! * Open shell: ferric uses a PER-SPIN mid-gap Fermi level (u_sigma.rs)
//!   where `ugw_ac` uses one common ef; the generator runs `ugw_ac` once per
//!   spin with ef overridden. MEASURED: the two conventions differ by ≤4 µeV
//!   on every system here, so the choice cannot hide a defect at these bars.
//!
//! # Physics hypothesis vs artifact hypothesis (per the Experimental Protocol)
//!
//! * If ferric's GW is right: with every discretization matched, the only
//!   differences left are the integral engines (libint2 vs libcint), SCF
//!   convergence and the eigensolver, so QP energies agree at the µeV level
//!   (Padé extrapolation amplifies Σc(iω) noise, so not at 1e-10).
//! * If W is wrong (a factor in Π, a missing spin channel, the diagonal-only
//!   W̃ defect that once over-screened the virtuals by 1 eV): Σc moves by
//!   tens to hundreds of meV. The virtual states in the window see this first.
//! * If the analytic continuation differs (node selection, ef, the Padé grid):
//!   the @PBE states move most, because the small KS gap puts ε_HOMO far from
//!   ef. Measured sensitivities (H2O/cc-pVDZ @PBE HOMO, textbook evaluation):
//!   16 instead of 18 Padé nodes 0.97 meV; PySCF's default 5 Ha cut 0.51 meV;
//!   exact instead of DF Σx 1.14 meV; a 16-point W integral 34 meV (at @HF
//!   only 10 µeV); PySCF's evaluation of the same fraction 0.03 meV on the
//!   HOMO but 194 meV on HOMO−2.
//! * If the static shift is misapplied at a KS reference (post-hoc instead of
//!   inside the QP equation — the 0.76 eV defect class): @PBE misses by
//!   ≫ 0.1 eV while @HF passes.
//! * If the frozen core leaks into W or Σ: the frozen-core case misses its
//!   reference by the measured core effect (2.7 meV on the H2O HOMO).
//! * If the core is frozen in Σx as well, while v_xc is that of the whole
//!   density: @HF passes (no shift) and the frozen-core KS cases miss by the
//!   exchange with the core, 0.16–1.19 eV (the `eps_qp_active_only_exchange`
//!   entries, asserted as must-miss controls).
//! * If the HARNESS is wrong (geometry, basis, aux, ECP core count, a
//!   mislabelled file): E_nuc, the AO and aux counts, the SCF energy or the
//!   Σx anchor fails before any QP energy is compared.
//!
//! # Exactness anchors (checked before any QP energy)
//!
//! 1. SCF: energy and mean-field orbital energies equal PySCF's.
//! 2. Σx: ferric's DF exchange diagonal equals −Σ_{P,i} L_{P,mi}² from PySCF's
//!    Lpq with the same aux — an independent construction of the B tensor. The
//!    sum runs over every occupied orbital, a frozen core included.
//! 3. QP residual: ferric's returned ε_qp, Σc(ε_qp) and shift satisfy the QP
//!    equation, and every Newton solve reports convergence.
//!
//! # TOLERANCES
//!
//! Each bar is 3–25× the worst |d| measured over every orbital in the window
//! and every system (`validation_gw`, 2026-09-25):
//!
//! | quantity | measured max \|d\| (Ha) | bar |
//! |---|---:|---:|
//! | QP energies, closed shell @HF, vs the grid-free `exact` block | 1.2e-8 (vs PySCF nw = 100: 1.6e-7) | `TOL_QP` 1e-6 |
//! | QP energies, @PBE, vs the grid-free `exact` block | 1.8e-8 (N2 MO 9) | `TOL_QP_PBE` 1e-6 |
//! | QP energies, ECP, vs the grid-free `exact` block | 8.0e-10 (Xe); PySCF nw = 100 is 2.1e-5 off on Ag2 HOMO−1 | `TOL_QP_ECP` 2e-5 |
//! | QP energies, U-G0W0@UHF vs the grid-free `exact` block | 1.2e-5 (OH/cc-pVDZ β LUMO+2, an ill-conditioned continuation); others ≤ 3.8e-8 | `TOL_QP_U` 3e-5 |
//! | COHSEX | 9.4e-10 | `TOL_COHSEX` 1e-8 |
//! | COHSEX@PBE | 1.19e-9 | `TOL_COHSEX_KS` 1e-8 |
//! | evGW₀ / evGW | 5.7e-7 | `TOL_EV` 5e-6 |
//! | Σx (DF) | 4.9e-9 | `TOL_SX` 3e-8 |
//! | Σx (DF), ECP | 4.6e-6 | `TOL_SX_ECP` 2e-5 |
//! | Σc(ef + iω) at the Padé nodes (no continuation), plain quadrature vs PySCF | 8.6e-11 | `TOL_SIGMA_C_IW` 1e-9 |
//! | closed shell: product-rule Σc(ef + iω) vs the exact pole sum | 6.6e-11 (H2O @PBE); the plain sum at the same 100 points misses by 3.1e-3–9.6e-3 | `TOL_SIGMA_C_IW_EXACT` 1e-8 |
//! | U-G0W0@UKS: plain-quadrature Σc(ef_σ + iω) vs PySCF at the Padé nodes | 8.7e-9 (OH β); CH3 3.0e-11 | `TOL_SIGMA_C_IW_UKS` 1e-7 |
//! | U-G0W0@UKS: product-rule Σc(ef_σ + iω) vs the exact pole sum | 4.4e-10 (CH3 β) | `TOL_SIGMA_C_IW_UKS_EXACT` 1e-8 |
//! | U-G0W0@UKS: v_xc diagonal | 7.1e-10 | `TOL_VXC_UKS` 1e-8 |
//! | U-G0W0@UKS: QP energies vs the `exact` reference (every orbital) | 2.7e-8 (OH α) | `TOL_QP_UKS` 3e-7 |
//! | SCF energy | 4.7e-11 (ECP: 5.1e-8, Ag2) | `TOL_E_SCF` 1e-9, `TOL_E_SCF_ECP` 2.5e-7 |
//! | ε_mf | 3.6e-9 | `TOL_EPS_MF` 3e-8 |
//! | ε_mf, ECP | 2.9e-6 | `TOL_EPS_MF_ECP` 1e-5 |
//!
//! Mutation: evaluating the Padé continuation the way PySCF's
//! `pade_thiele_ndarray` does (last coefficient applied twice) fails both
//! @PBE tests, by 7.14e-3 Ha (H2O MO 2) and 1.4e-5 Ha (N2 MO 9).
//!
//! # NEGATIVE CONTROLS (asserted in the tests)
//!
//! * Basis: ferric's QP energies at basis A miss basis B's reference.
//! * Starting point: ferric G0W0@PBE misses the @HF reference.
//! * W quadrature: ferric @PBE with a 16-point W integral must MISS the
//!   100-point `exact` reference (H2O/cc-pVDZ: 76 meV). This proves
//!   `n_points` reaches W. (ferric's closed shell integrates the Σc kernel exactly, as
//!   the open shell does, so it does not reproduce PySCF's 16-point plain
//!   sum.)
//! * Plain quadrature: ferric @PBE must MISS PySCF's nw = 100 QP energies
//!   (H2O/cc-pVDZ: 102 meV on HOMO−2), and the plain Σc(iω) at 100 points
//!   must miss the exact pole sum by 10× its bar, so the closed-shell
//!   reference resolves the quadrature defect the product rule removes
//!   (wiki/notes/gw-deep-states-2026-11-09).
//! * Frozen core: ferric at frozen core 1 matches the frozen-core reference
//!   and misses the all-electron one.
//! * Spin: ferric's α HOMO misses the reference β HOMO.
//! * Self-consistency: evGW₀ misses G0W0 and evGW; COHSEX misses G0W0.
//! * COHSEX@PBE: ferric with `vxc_diag = None` (the static shift dropped)
//!   matches the unshifted numpy value and misses the shifted reference by
//!   0.269 Ha (H2O) / 0.254 Ha (N2); @PBE misses the @HF COHSEX reference.
//!
//! * U-G0W0@UKS: the result must miss the @UHF reference (measured 0.80–1.79
//!   eV apart) and the post-hoc-shift emulation (0.38–0.96 eV apart), so the
//!   bar resolves both the starting point and where Σx − v_xc enters.
//!
//! MUTATIONS to run once and record here: (A) `STEP_RATIO` in
//! `sigma::solve_qp_for_mo` from 2/3 to 5/6 — every @PBE case must fail;
//! (B) drop the α or β Π in `run_u_pdep_rpa` — every U-G0W0 case must fail;
//! (C) in `run_evgw0`, update `eps_prop` for all states instead of the window —
//! the evGW₀ case must fail or this file must say it cannot see that choice;
//! (D) in `ferric_gw::vxc_mo::vxc_diagonal_mo`, return `(diag_b, diag_a)`
//! (spins swapped) — every `u_g0w0_uks_pbe_*_sigma_c` case must fail on the
//! v_xc anchor (the α and β v_xc diagonals differ by up to 0.12–0.14 Ha
//! in these radicals, and by ≥ 7.8e-4 Ha on every window state);
//! (E) in `u_sigma.rs` `qp_per_spin_g0w0`, pass `0.0` instead of `shift` to
//! `solve_qp_for_mo` (Σx − v_xc dropped from the QP equation) — every
//! `u_g0w0_uks_pbe_*_qp` case must fail (the shifted-residual check in
//! `u_g0w0_uks_pbe_*_sigma_c` too). The cheap non-ignored twin is
//! `u_gw_ks_shift.rs::g0w0_ks_shift_enters_the_qp_equation`.
//! Outcome of (E), 2026-09-25: all six `u_g0w0_uks_pbe_*` tests fail.
//! (F) COHSEX@PBE, 2026-10-02, each fails `cohsex_pbe_h2o_n2_vs_numpy` (and
//! `cohsex_ks_shift.rs`): v_xc sign flipped in `cohsex.rs` (misses by 1.45 Ha),
//! Σx added without v_xc (0.73 Ha), shift on occupied MOs only (0.26 Ha on
//! LUMO+2), and the `GwMethod::Cohsex` dispatch passing `None` (0.27 Ha).
//!
//! # Provenance of older numbers
//!
//! `h2o_g0w0_cohsex.rs` compares H2O/cc-pVDZ G0W0@HF against 11.97 eV,
//! attributed to MOLGW (van Setten et al. 2015). That value is unreproduced:
//! no MOLGW input, basis or settings for it exist in the repository, and the
//! GW100 paper, as far as we can tell, reports G0W0@PBE with def2 bases, not
//! an HF-started cc-pVDZ value. The PySCF reference on the same geometry,
//! basis and aux is 12.160022 eV (`h2o_cc-pvdz.json`), which reproduces the
//! 12.160 eV PySCF number `h2o_g0w0_cohsex.rs` also quotes. This file does
//! not use 11.97 eV.

use std::path::{Path, PathBuf};

use ferric_core::basis::{self, BasisSet};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_dft::grid::AtomicGridConfig;
use ferric_gw::vxc_mo::{vxc_diagonal_mo_on_grids, JkRoute};
use ferric_gw::{run_gw, run_u_gw, GwConfig, GwMethod, GwResult, QpContinuation, UGwResult};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{Eigensolver, PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::ladder::{default_ladder_from, solve_rhf_ladder};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::stability::StabilityVerdict;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ferric_testkit::reference::num_ctx;
use num_complex::Complex64;
use serde_json::Value;

const ROW_DIR: &str = "testdata/reference/validation/gw";
const MOL_DIR: &str = "testdata/molecules/validation";
const HA_TO_EV: f64 = 27.211_386_245_988;
/// W frequency points; PySCF `nw` in the generator.
const N_QUAD: usize = 100;

// Measured floors (worst |d| over every orbital in the window, all systems).
// Closed-shell G0W0@HF: 1.2e-8 Ha vs the grid-free `exact` block (H2O/cc-pVDZ
// MO 7); 1.6e-7 Ha vs PySCF's nw = 100 plain quadrature, which this file also
// requires at @HF.
const TOL_QP: f64 = 1e-6;
// U-G0W0@UHF: 7.0e-6 Ha on OH/cc-pVDZ β MO 7 (OH's π hole is MARGINAL: the
// lowest orbital-Hessian eigenvalue is zero). Every other open-shell case,
// OH/aug-cc-pVDZ included, is ≤ 8.7e-7.
const TOL_QP_U: f64 = 3e-5;
// G0W0@PBE: 1.8e-8 Ha (N2/cc-pVDZ MO 9) vs the grid-free `exact` block, built
// on PySCF's RKS with ferric's XC density floor and the textbook Thiele
// continuation (see gen_gw.py).
const TOL_QP_PBE: f64 = 1e-6;
// ECP: 8.0e-10 Ha vs the grid-free `exact` block (Xe); the bar is the old
// PySCF-comparison bar (2.5e-6 Ha on I2, from the ε_mf offset below).
const TOL_QP_ECP: f64 = 2e-5;
// COHSEX is closed form (no Padé, no quadrature): 9.4e-10 Ha.
const TOL_COHSEX: f64 = 1e-8;
// COHSEX@PBE (closed form + the static Σx − v_xc): 1.19e-9 Ha (H2O/cc-pVDZ;
// N2 4.4e-11), the RKS ε_mf / v_xc floor.
const TOL_COHSEX_KS: f64 = 1e-8;
// evGW₀/evGW: 5.7e-7 Ha (evGW, H2O MO 7); PySCF's iteration stops at 1e-7 Ha
// per sweep and ferric's at `EV_CONV`.
const TOL_EV: f64 = 5e-6;
// Σx (DF exchange diagonal, same aux): 4.9e-9 Ha (CH2 triplet).
const TOL_SX: f64 = 3e-8;
// SCF energy: 4.7e-11 Ha all-electron (H2O/aug-cc-pVDZ PBE); 5.1e-8 Ha with
// ECPs (Ag2), the libecpint-vs-PySCF ECP integral offset.
const TOL_E_SCF: f64 = 1e-9;
const TOL_E_SCF_ECP: f64 = 2.5e-7;
// ε_mf: 3.6e-9 Ha (CH3/aug-cc-pVDZ). Degenerate pairs are compared index by
// index, which this floor already includes.
const TOL_EPS_MF: f64 = 3e-8;
/// ECP systems (basis names ending in -pp): the mean-field orbital energies
/// and Σx inherit the ECP SCF difference between libecpint and PySCF (the ECP
/// row measured ~1e-8 Ha in the energy; orbital energies are first order).
/// Measured: ε_mf 2.9e-6 (I2), Σx 4.6e-6 (Ag2).
const TOL_EPS_MF_ECP: f64 = 1e-5;
const TOL_SX_ECP: f64 = 2e-5;
/// Newton step tolerance in `solve_qp_for_mo` is 1e-7 Ha.
const TOL_RESID: f64 = 1e-6;
// Σc(ef + iω) at the 18 Padé nodes, no continuation, same z on both sides:
// 8.6e-11 Ha (H2O/cc-pVDZ @PBE). PySCF against itself moves these by 1.7e-9 Ha
// when its PBE SCF restarts from another guess at the same thresholds.
const TOL_SIGMA_C_IW: f64 = 1e-9;
// Closed shell: product-rule Σc(ef + iω) vs the exact dRPA pole sum at the
// Padé nodes (block `exact`): 6.6e-11 Ha (H2O/cc-pVDZ @PBE).
const TOL_SIGMA_C_IW_EXACT: f64 = 1e-8;
const TOL_ENUC: f64 = 1e-9;
/// A reference ferric must MISS is missed by at least this multiple of the bar.
const MUST_MISS_FACTOR: f64 = 10.0;
/// The frozen-core effect is small: the reference blocks differ by at most
/// 1.07e-4 Ha over the window (107 x `TOL_QP`); this control asks for 5x.
const FC_MISS_FACTOR: f64 = 5.0;
/// ferric's evGW/evGW₀ outer-loop threshold (Ha).
const EV_CONV: f64 = 1e-7;

// ---------------------------------------------------------------------------
// Reference plumbing
// ---------------------------------------------------------------------------

/// Workspace root, found by walking up from the CWD (nextest sets the CWD to
/// the package dir); `CARGO_MANIFEST_DIR` is only a fallback because it is
/// baked in at compile time and is wrong inside a nextest archive.
fn workspace_root() -> PathBuf {
    let looks_like_root = |p: &Path| {
        p.join("Cargo.toml").is_file() && p.join("testdata").is_dir() && p.join("crates").is_dir()
    };
    if let Ok(cwd) = std::env::current_dir() {
        let mut here: Option<&Path> = Some(cwd.as_path());
        while let Some(p) = here {
            if looks_like_root(p) {
                return p.to_path_buf();
            }
            here = p.parent();
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("ferric-gw manifest dir should be <root>/crates/ferric-gw")
        .to_path_buf()
}

/// Load a reference JSON. Missing or unparsable is a HARD failure.
fn reference(system: &str, basis_name: &str) -> Value {
    let path = workspace_root()
        .join(ROW_DIR)
        .join(format!("{system}_{basis_name}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "missing validation reference {} ({e}); regenerate with \
             scripts/validation/gen_gw.py — a missing reference is a failure, never a skip",
            path.display()
        )
    });
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: bad JSON: {e}", path.display()))
}

fn vec_f64(v: &Value, ptr: &str, ctx: &str) -> Vec<f64> {
    v.pointer(ptr)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{ctx}: reference field {ptr} missing or not an array"))
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

fn vec_usize(v: &Value, ptr: &str, ctx: &str) -> Vec<usize> {
    v.pointer(ptr)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{ctx}: reference field {ptr} missing or not an array"))
        .iter()
        .map(|x| x.as_u64().expect("index") as usize)
        .collect()
}

/// The reference QP window as a contiguous range (ferric's `qp_mos` type).
fn window(orbs: &[usize], ctx: &str) -> std::ops::Range<usize> {
    assert!(!orbs.is_empty(), "{ctx}: empty QP window");
    for w in orbs.windows(2) {
        assert_eq!(
            w[1],
            w[0] + 1,
            "{ctx}: QP window {orbs:?} is not contiguous"
        );
    }
    orbs[0]..orbs[orbs.len() - 1] + 1
}

fn check_close(ctx: &str, what: &str, got: f64, want: f64, tol: f64) {
    let d = (got - want).abs();
    eprintln!(
        "{ctx}: {what:<28} ferric {got:+.10} ref {want:+.10} |d| {d:.2e} ({:.4} meV)",
        d * HA_TO_EV * 1e3
    );
    assert!(
        d < tol,
        "{ctx}: {what}: ferric {got:.10} vs reference {want:.10} (|d| {d:.2e} Ha, {:.4} meV) \
         exceeds {tol:.1e} Ha",
        d * HA_TO_EV * 1e3
    );
}

/// Print every state's difference FIRST (the whole window is the measurement
/// the bars are set from), then assert the worst one.
fn check_vec(ctx: &str, what: &str, orbs: &[usize], got: &[f64], want: &[f64], tol: f64) -> f64 {
    assert_eq!(got.len(), want.len(), "{ctx}: {what} length");
    assert_eq!(got.len(), orbs.len(), "{ctx}: {what} vs window length");
    let mut worst = (0.0_f64, 0usize, 0.0_f64, 0.0_f64);
    for ((&p, &g), &w) in orbs.iter().zip(got).zip(want) {
        let d = (g - w).abs();
        assert!(
            d.is_finite(),
            "{ctx}: {what}[{p}] is not finite: ferric {g} ref {w}"
        );
        eprintln!(
            "{ctx}: {:<28} ferric {g:+.10} ref {w:+.10} |d| {d:.2e} ({:.4} meV)",
            format!("{what}[{p}]"),
            d * HA_TO_EV * 1e3
        );
        if d > worst.0 {
            worst = (d, p, g, w);
        }
    }
    let (d, p, g, w) = worst;
    eprintln!(
        "{ctx}: {what} WORST |d| {d:.3e} Ha ({:.4} meV) at MO {p}",
        d * HA_TO_EV * 1e3
    );
    assert!(
        d < tol,
        "{ctx}: {what}[{p}]: ferric {g:.10} vs reference {w:.10} (|d| {d:.2e} Ha, {:.4} meV) \
         exceeds {tol:.1e} Ha",
        d * HA_TO_EV * 1e3
    );
    d
}

/// max_p |got_p − want_p| must exceed `factor × tol`: the comparison responds
/// to the thing the control changes.
fn assert_misses(ctx: &str, what: &str, got: &[f64], want: &[f64], tol: f64, factor: f64) {
    let d = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "{ctx}: control {what}: max |d| {d:.3e} Ha ({:.3} meV), must exceed {:.1e}",
        d * HA_TO_EV * 1e3,
        factor * tol
    );
    assert!(
        d > factor * tol,
        "{ctx}: negative control '{what}' did not miss: max |d| {d:.3e} Ha <= {factor} x {tol:.1e} \
         — the comparison does not respond to what the control changes"
    );
}

// ---------------------------------------------------------------------------
// System setup
// ---------------------------------------------------------------------------

struct Sys {
    label: String,
    r: Value,
    mol: Molecule,
    obs_bs: BasisSet,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    bounds: SchwarzBounds,
    ctx: ParallelContext,
}

fn load_system(system: &str, xyz_rel: &str, basis_name: &str, ecp: bool) -> Sys {
    let r = reference(system, basis_name);
    let label = format!("{system}/{basis_name}");
    let charge = r["charge"].as_i64().expect("charge") as i32;
    let mult = r["multiplicity"].as_u64().expect("multiplicity") as usize;
    let xyz = workspace_root().join(MOL_DIR).join(xyz_rel);
    let mut mol = Molecule::load_xyz_with_charge(xyz.to_str().unwrap(), charge, mult)
        .unwrap_or_else(|e| panic!("{}: {e:?}", xyz.display()));
    let obs_bs = basis::bundled(basis_name).unwrap();
    if ecp {
        // apply_ecp BEFORE nelec() / nuclear_repulsion() (CLAUDE.md).
        mol.apply_ecp(&obs_bs);
    }
    // Geometry / ECP core like-for-like FIRST.
    check_close(
        &label,
        "E_nuc",
        mol.nuclear_repulsion(),
        num_ctx(&r, "/nuclear_repulsion", &label),
        TOL_ENUC,
    );
    assert_eq!(
        mol.nelec() as i64,
        r["nelectron"].as_i64().unwrap(),
        "{label}: electron count (ECP core?)"
    );
    let aux_name = r["aux"].as_str().expect("aux").to_string();
    let aux_bs = basis::bundled(&aux_name).unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
    assert_eq!(
        obs.nbasis() as i64,
        r["nao"].as_i64().unwrap(),
        "{label}: AO count differs from the reference's"
    );
    assert_eq!(
        dfbs.nbasis() as i64,
        r["naux"].as_i64().unwrap(),
        "{label}: aux count differs from the reference's"
    );
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    Sys {
        label,
        r,
        mol,
        obs_bs,
        obs,
        dfbs,
        bounds,
        ctx: ParallelContext::default(),
    }
}

fn rhf_config() -> RhfConfig {
    RhfConfig::default()
        .with_max_iter(400)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-10)
}

fn uhf_config() -> RhfConfig {
    RhfConfig::default()
        .with_max_iter(400)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-9)
        .with_stability(ferric_scf::options::Stability::Descend)
}

/// Closed-shell HF through the level-shift ladder (Ag2 needs it; for the
/// others rung 0 converges), then pinned to the reference state by energy.
fn rhf(sys: &Sys, tol_e: f64) -> ScfResult {
    let lr = solve_rhf_ladder(
        &sys.ctx,
        &sys.mol,
        &sys.obs,
        Operator::coulomb(),
        &sys.bounds,
        &default_ladder_from(&rhf_config()),
    )
    .unwrap_or_else(|e| panic!("{}: RHF ladder failed: {e:?}", sys.label));
    assert!(lr.converged, "{}: RHF did not converge", sys.label);
    let scf = lr.result;
    check_close(
        &sys.label,
        "E_RHF",
        scf.energy,
        num_ctx(&sys.r, "/rhf/energy", &sys.label),
        tol_e,
    );
    scf
}

/// UHF on the reference's stable state. First the stability-following
/// config (the UHF/ROHF row's), then the level-shift + MOM steering that
/// NH2/cc-pVDZ and OH/aug-cc-pVTZ are known to need; the state is accepted
/// only if its energy equals the stability-checked reference's.
fn uhf(sys: &Sys) -> ScfResult {
    let e_ref = num_ctx(&sys.r, "/uhf/energy", &sys.label);
    let steered = uhf_config().with_level_shift(0.5).with_mom_after_iter(5);
    let mut tried = Vec::new();
    for (name, cfg) in [("stability-descent", uhf_config()), ("ls0.5+MOM5", steered)] {
        let res = solve_uhf(&sys.ctx, &sys.mol, &sys.obs, &sys.bounds, &cfg)
            .unwrap_or_else(|e| panic!("{}: solve_uhf failed: {e:?}", sys.label));
        let d = (res.energy - e_ref).abs();
        tried.push(format!("{name}: E {:.10} |d| {d:.2e}", res.energy));
        if res.converged && d < TOL_E_SCF {
            eprintln!("{}: UHF state reached with {name}", sys.label);
            let st = res.stability.as_ref().unwrap_or_else(|| {
                panic!(
                    "{}: no stability analysis for the accepted UHF state",
                    sys.label
                )
            });
            // OH's degenerate pi hole gives an exact zero mode, which
            // ferric reports as MARGINAL (lambda_min ~1e-11); that is the
            // correct verdict. Unstable or indeterminate still fails.
            assert!(
                matches!(
                    st.verdict(),
                    StabilityVerdict::Stable | StabilityVerdict::Marginal
                ),
                "{}: ferric UHF state not stable: {}",
                sys.label,
                st.summary()
            );
            check_close(&sys.label, "E_UHF", res.energy, e_ref, TOL_E_SCF);
            return res;
        }
    }
    panic!(
        "{}: ferric did not reach the reference UHF state {e_ref:.10}: {tried:?}",
        sys.label
    );
}

fn pdep_cfg(n_quad: usize, frozen_core: usize) -> PdepRpaConfig {
    PdepRpaConfig {
        frozen_core,
        // Full rank: the dense Lanczos path keeps every dielectric mode.
        trunc_thresh: 0.0,
        eigensolver: Eigensolver::Lanczos,
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: n_quad,
            u0: 0.5,
        },
        need_inv_dielectric_freq: true,
        need_eigenvalues_freq: true,
        ..Default::default()
    }
}

fn gw_cfg(method: GwMethod, qp: std::ops::Range<usize>, frozen_core: usize) -> GwConfig {
    GwConfig {
        method,
        qp_mos: Some(qp),
        frozen_core,
        max_ev_iter: 60,
        ev_conv_thresh: EV_CONV,
        ..Default::default()
    }
}

fn run_closed(
    sys: &Sys,
    scf: &ScfResult,
    method: GwMethod,
    qp: std::ops::Range<usize>,
    n_quad: usize,
    frozen_core: usize,
    vxc: Option<&ndarray::Array1<f64>>,
) -> GwResult {
    run_closed_cont(
        sys,
        scf,
        (method, QpContinuation::Pade),
        qp,
        n_quad,
        frozen_core,
        vxc,
    )
}

/// [`run_closed`] with the real-axis continuation chosen.
fn run_closed_cont(
    sys: &Sys,
    scf: &ScfResult,
    (method, cont): (GwMethod, QpContinuation),
    qp: std::ops::Range<usize>,
    n_quad: usize,
    frozen_core: usize,
    vxc: Option<&ndarray::Array1<f64>>,
) -> GwResult {
    let res = run_gw(
        &sys.mol,
        &sys.obs,
        &sys.dfbs,
        Operator::coulomb(),
        scf,
        &pdep_cfg(n_quad, frozen_core),
        &gw_cfg(method, qp, frozen_core).with_qp_continuation(cont),
        vxc,
    )
    .unwrap_or_else(|e| panic!("{}: run_gw({method:?}) failed: {e:?}", sys.label));
    assert!(
        res.qp_converged.iter().all(|&c| c),
        "{}: {method:?} QP Newton did not converge: {:?}",
        sys.label,
        res.qp_converged
    );
    assert!(
        res.outer_converged,
        "{}: {method:?} outer loop not converged",
        sys.label
    );
    res
}

/// Exactness anchors + QP comparison for one closed-shell G0W0 block.
/// `vxc` is the absolute-MO v_xc diagonal for a KS reference. The QP
/// energies and Σc(ε_qp) are compared against `{block}{qp_sub}` (`""` for
/// PySCF's own numbers, `"/exact"` for the grid-free pole-sum reference).
fn check_g0w0_block(
    sys: &Sys,
    block: &str,
    qp_sub: &str,
    res: &GwResult,
    vxc: Option<&ndarray::Array1<f64>>,
    tol_qp: f64,
) -> f64 {
    let ctx = format!("{} {block}", sys.label);
    let orbs = vec_usize(&sys.r, &format!("/{block}/orbs"), &ctx);
    assert_eq!(res.mo_indices, orbs, "{ctx}: QP window");
    // Anchor 1: mean-field orbital energies.
    check_vec(
        &ctx,
        "eps_mf",
        &orbs,
        res.eps_mf.as_slice().unwrap(),
        &vec_f64(&sys.r, &format!("/{block}/eps_mf"), &ctx),
        if ctx.contains("-pp") {
            TOL_EPS_MF_ECP
        } else {
            TOL_EPS_MF
        },
    );
    // Anchor 2: DF exchange diagonal vs PySCF's Lpq with the same aux.
    check_vec(
        &ctx,
        "sigma_x(DF)",
        &orbs,
        res.sigma_x.as_slice().unwrap(),
        &vec_f64(&sys.r, &format!("/{block}/sigma_x_df"), &ctx),
        if ctx.contains("-pp") {
            TOL_SX_ECP
        } else {
            TOL_SX
        },
    );
    // Anchor 3: ferric's own QP equation is satisfied.
    for (k, &p) in orbs.iter().enumerate() {
        let shift = vxc.map(|v| res.sigma_x[k] - v[p]).unwrap_or(0.0);
        let resid = res.eps_qp[k] - res.eps_mf[k] - shift - res.sigma_c[k];
        assert!(
            resid.abs() < TOL_RESID,
            "{ctx}: QP residual {resid:.2e} Ha at MO {p} (ε_qp {:.10}, Σc {:.10}, shift {shift:.10})",
            res.eps_qp[k],
            res.sigma_c[k]
        );
    }
    // The headline comparison.
    check_vec(
        &ctx,
        "sigma_c(eps_qp)",
        &orbs,
        res.sigma_c.as_slice().unwrap(),
        &vec_f64(&sys.r, &format!("/{block}{qp_sub}/sigma_c_at_qp"), &ctx),
        tol_qp,
    );
    check_vec(
        &ctx,
        "eps_qp",
        &orbs,
        res.eps_qp.as_slice().unwrap(),
        &vec_f64(&sys.r, &format!("/{block}{qp_sub}/eps_qp"), &ctx),
        tol_qp,
    )
}

// ---------------------------------------------------------------------------
// Closed-shell G0W0@HF and @PBE
// ---------------------------------------------------------------------------

const CLOSED_BASES: [&str; 2] = ["cc-pvdz", "aug-cc-pvdz"];

/// G0W0@HF at both bases, then the cross-basis control.
fn g0w0_hf_row(system: &str) {
    let mut qp = Vec::new();
    for basis_name in CLOSED_BASES {
        let sys = load_system(system, &format!("{system}.xyz"), basis_name, false);
        let scf = rhf(&sys, TOL_E_SCF);
        let orbs = vec_usize(&sys.r, "/g0w0_hf/orbs", &sys.label);
        let res = run_closed(
            &sys,
            &scf,
            GwMethod::G0W0,
            window(&orbs, &sys.label),
            N_QUAD,
            0,
            None,
        );
        // The grid-free reference (product-rule Σc is what run_gw computes),
        // and PySCF's nw = 100 numbers, which at an HF start sit within the
        // same bar over this window (the ridge is 0.3 Ha wide here).
        let worst = check_g0w0_block(&sys, "g0w0_hf", "/exact", &res, None, TOL_QP);
        let worst_py = check_g0w0_block(&sys, "g0w0_hf", "", &res, None, TOL_QP);
        eprintln!(
            "{}: G0W0@HF worst |d| vs exact {:.3e} Ha ({:.4} meV), vs PySCF nw = 100 {:.3e} Ha",
            sys.label,
            worst,
            worst * HA_TO_EV * 1e3,
            worst_py
        );
        qp.push(res.eps_qp.to_vec());
    }
    // Control: each basis's ferric numbers miss the OTHER basis's reference.
    for (i, basis_name) in CLOSED_BASES.iter().enumerate() {
        let other = CLOSED_BASES[1 - i];
        let r_other = reference(system, other);
        assert_misses(
            &format!("{system}/{basis_name}"),
            &format!("vs the {other} reference"),
            &qp[i],
            &vec_f64(&r_other, "/g0w0_hf/eps_qp", system),
            TOL_QP,
            MUST_MISS_FACTOR,
        );
    }
}

#[test]
#[ignore = "validation: G0W0"]
fn g0w0_hf_h2o_vs_pyscf_gw_ac() {
    g0w0_hf_row("h2o");
}

#[test]
#[ignore = "validation: G0W0"]
fn g0w0_hf_nh3_vs_pyscf_gw_ac() {
    g0w0_hf_row("nh3");
}

#[test]
#[ignore = "validation: G0W0"]
fn g0w0_hf_n2_vs_pyscf_gw_ac() {
    g0w0_hf_row("n2");
}

/// V_xc on the SCF's grids: the flat (75,110) main grid the `*_pbe_config`
/// SCFs pin (the reference's) and the default (50,50) VV10 grid.
fn vxc_diagonal_mo(
    mol: &Molecule,
    bs: &BasisSet,
    xc: &str,
    scf: &ScfResult,
) -> Result<(ndarray::Array1<f64>, ndarray::Array1<f64>), FerricError> {
    vxc_diagonal_mo_on_grids(
        mol,
        bs,
        xc,
        scf,
        &AtomicGridConfig::default(),
        &AtomicGridConfig::default_nlc(),
        JkRoute::default(),
    )
}

fn pbe_config() -> RhfConfig {
    rhf_config()
        .with_xc("pbe")
        // Exact J, as the reference (an empty name is the explicit opt-out of
        // the RI-J auto-default in rhf.rs `resolve_aux`).
        .with_df_j_aux(ferric_scf::options::AuxBasis::Off)
        // KS densities floor above 1e-10 on the grid (KS-DFT row uses 1e-8).
        .with_density_conv(1e-10)
        // The references are PySCF on the flat (75,110) grid (gen_gw.py),
        // not the pruned KS default AtomicGridConfig::production().
        .with_dft_grid(AtomicGridConfig::default())
}

/// RKS/PBE and its v_xc diagonal, both checked against reference `block`.
fn rks_pbe(sys: &Sys, block: &str, ctx: &str) -> (ScfResult, ndarray::Array1<f64>) {
    let scf = solve_rhf(
        &sys.ctx,
        &sys.mol,
        &sys.obs,
        Operator::coulomb(),
        &sys.bounds,
        &pbe_config(),
    )
    .unwrap_or_else(|e| panic!("{ctx}: RKS failed: {e:?}"));
    assert!(scf.converged, "{ctx}: RKS did not converge");
    check_close(
        &ctx,
        "E_RKS",
        scf.energy,
        num_ctx(&sys.r, &format!("/{block}/rks_energy"), ctx),
        TOL_E_SCF,
    );
    let (vxc, _) = vxc_diagonal_mo(&sys.mol, &sys.obs_bs, "pbe", &scf)
        .unwrap_or_else(|e| panic!("{ctx}: vxc_diagonal_mo: {e:?}"));
    // The static shift ferric builds must be the reference's Σx(DF) − v_mf.
    let orbs = vec_usize(&sys.r, &format!("/{block}/orbs"), ctx);
    let v_mf_ref = vec_f64(&sys.r, &format!("/{block}/v_mf"), ctx);
    for (k, &p) in orbs.iter().enumerate() {
        check_close(ctx, &format!("v_xc[{p}]"), vxc[p], v_mf_ref[k], TOL_EPS_MF);
    }
    (scf, vxc)
}

fn g0w0_pbe_case(system: &str, basis_name: &str, quadrature_control: bool) {
    let sys = load_system(system, &format!("{system}.xyz"), basis_name, false);
    let ctx = format!("{} @PBE", sys.label);
    let (scf, vxc) = rks_pbe(&sys, "g0w0_pbe", &ctx);
    let orbs = vec_usize(&sys.r, "/g0w0_pbe/orbs", &ctx);
    let qp = window(&orbs, &ctx);
    let res = run_closed(
        &sys,
        &scf,
        GwMethod::G0W0,
        qp.clone(),
        N_QUAD,
        0,
        Some(&vxc),
    );
    // The headline: the grid-free reference (exact dRPA pole sum at the Padé
    // nodes, textbook Thiele, ferric's root rule). run_gw integrates the Σc
    // kernel exactly (`sigma::sigma_c_at_z_product`); PySCF's nw = 100 plain
    // quadrature is not converged for the states below the HOMO at @PBE.
    check_g0w0_block(&sys, "g0w0_pbe", "/exact", &res, Some(&vxc), TOL_QP_PBE);
    // Control: the starting point matters — @PBE misses the @HF reference.
    assert_misses(
        &ctx,
        "@PBE vs the @HF reference",
        res.eps_qp.as_slice().unwrap(),
        &vec_f64(&sys.r, "/g0w0_hf/eps_qp", &ctx),
        TOL_QP_PBE,
        MUST_MISS_FACTOR,
    );
    if quadrature_control {
        // Control: PySCF's nw = 100 plain-quadrature QP energies must be
        // MISSED (H2O/cc-pVDZ HOMO−2: 102 meV), so the bar resolves the
        // quadrature defect the product rule removes.
        assert_misses(
            &ctx,
            "PySCF nw = 100 (plain quadrature)",
            res.eps_qp.as_slice().unwrap(),
            &vec_f64(&sys.r, "/g0w0_pbe/eps_qp", &ctx),
            TOL_QP_PBE,
            MUST_MISS_FACTOR,
        );
        // Control: a 16-point W integral must MISS the reference, i.e.
        // `n_points` really reaches W.
        let res16 = run_closed(&sys, &scf, GwMethod::G0W0, qp, 16, 0, Some(&vxc));
        assert_misses(
            &ctx,
            "n_quad 16 vs the exact reference",
            res16.eps_qp.as_slice().unwrap(),
            &vec_f64(&sys.r, "/g0w0_pbe/exact/eps_qp", &ctx),
            TOL_QP_PBE,
            MUST_MISS_FACTOR,
        );
    }
}

#[test]
#[ignore = "validation: G0W0"]
fn g0w0_pbe_h2o_vs_pyscf_gw_ac() {
    g0w0_pbe_case("h2o", "cc-pvdz", true);
    g0w0_pbe_case("h2o", "aug-cc-pvdz", false);
}

#[test]
#[ignore = "validation: G0W0"]
fn g0w0_pbe_n2_vs_pyscf_gw_ac() {
    g0w0_pbe_case("n2", "cc-pvdz", false);
}

// ---------------------------------------------------------------------------
// Σc on the imaginary axis (no analytic continuation)
// ---------------------------------------------------------------------------

/// Nested `[[f64]]` from the reference JSON.
fn mat_f64(v: &Value, ptr: &str, ctx: &str) -> Vec<Vec<f64>> {
    v.pointer(ptr)
        .unwrap_or_else(|| panic!("{ctx}: missing {ptr}"))
        .as_array()
        .unwrap_or_else(|| panic!("{ctx}: {ptr} is not an array"))
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap_or_else(|| panic!("{ctx}: {ptr} row is not an array"))
                .iter()
                .map(|x| x.as_f64().expect("number"))
                .collect()
        })
        .collect()
}

/// ferric Σc(ef + iω) at the reference's 18 Padé nodes, one row per window
/// state, as (Re, Im). Rebuilds the projected tensor from the GwResult's own
/// PDEP result exactly as `run_gw` does (build_full_b → redress → project) and
/// calls `sigma::sigma_c_at_z` — no Padé anywhere. z uses the REFERENCE ef, so
/// both codes are evaluated at the same complex energies; ferric's own ef is
/// checked against it separately.
fn ferric_sigma_c_iw(
    sys: &Sys,
    scf: &ScfResult,
    res: &GwResult,
    block: &str,
    ctx: &str,
    product: bool,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let orbs = vec_usize(&sys.r, &format!("/{block}/orbs"), ctx);
    let omegas = vec_f64(&sys.r, &format!("/{block}/ac/ac_nodes_omega"), ctx);
    let node_idx = vec_usize(&sys.r, &format!("/{block}/ac/ac_nodes_index"), ctx);
    let ef_ref = num_ctx(&sys.r, &format!("/{block}/ef"), ctx);
    assert_eq!(res.mo_indices, orbs, "{ctx}: QP window");

    // The stored nodes are ferric's own AC grid: [0] + GL(100, u0 = 0.5)
    // sampled at `ac_nodes_index` (sigma::solve_qp_for_mo).
    let (leg, _) = ferric_rpa::quadrature::gauss_legendre_nodes(100, 0.5);
    for (&i, &w) in node_idx.iter().zip(&omegas) {
        let mine = if i == 0 { 0.0 } else { leg[i - 1] };
        assert!(
            (mine - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{ctx}: AC node {i}: ferric grid {mine:.15e} vs reference {w:.15e}"
        );
    }

    let mo_b = ferric_gw::mo_b::build_full_b(
        &sys.mol,
        &sys.obs,
        &sys.dfbs,
        Operator::coulomb(),
        scf,
        0,
        None,
    )
    .unwrap_or_else(|e| panic!("{ctx}: build_full_b: {e:?}"));
    let n_occ = mo_b.n_occ_act;
    let ef_ferric = 0.5 * (mo_b.eps_act[n_occ - 1] + mo_b.eps_act[n_occ]);
    check_close(ctx, "ef (mid-gap)", ef_ferric, ef_ref, TOL_EPS_MF);
    let (v_dressed, _) =
        ferric_gw::w_pdep::redress_with_check(&mo_b.v_inv_sqrt, &res.pdep.eigenpotentials)
            .unwrap_or_else(|e| panic!("{ctx}: redress: {e:?}"));
    let m_proj = ferric_gw::cohsex::project_b_into_pdep(&mo_b, &v_dressed, None)
        .unwrap_or_else(|e| panic!("{ctx}: project_b_into_pdep: {e:?}"));
    let inv = res
        .pdep
        .inv_dielectric_freq
        .as_ref()
        .expect("GW keeps inv_dielectric_freq");
    let pq = ferric_gw::sigma::ProductQuadrature::from_scaled_gauss_legendre(
        &res.pdep.quad_freqs,
        &res.pdep.quad_weights,
    )
    .expect("the validated W rule is scaled Gauss–Legendre");
    let mut re = Vec::with_capacity(orbs.len());
    let mut im = Vec::with_capacity(orbs.len());
    for &p in &orbs {
        let m_loc = p - mo_b.first_act;
        let vals: Vec<Complex64> = omegas
            .iter()
            .map(|&w| {
                let z = Complex64::new(ef_ref, w);
                if product {
                    ferric_gw::sigma::sigma_c_at_z_product(
                        m_loc,
                        z,
                        &m_proj,
                        inv,
                        &pq,
                        &mo_b.eps_act,
                    )
                } else {
                    ferric_gw::sigma::sigma_c_at_z(
                        m_loc,
                        z,
                        &m_proj,
                        inv,
                        &res.pdep.quad_weights,
                        &res.pdep.quad_freqs,
                        &mo_b.eps_act,
                    )
                }
            })
            .collect();
        re.push(vals.iter().map(|z| z.re).collect());
        im.push(vals.iter().map(|z| z.im).collect());
    }
    (re, im)
}

/// Worst |ferric − reference| over every state and node, Re and Im; prints
/// each state's worst node first.
fn sigma_c_iw_worst(
    ctx: &str,
    orbs: &[usize],
    got: &(Vec<Vec<f64>>, Vec<Vec<f64>>),
    want: &(Vec<Vec<f64>>, Vec<Vec<f64>>),
) -> f64 {
    let mut worst = 0.0_f64;
    for (k, &p) in orbs.iter().enumerate() {
        let mut w_state = 0.0_f64;
        for part in [(&got.0, &want.0), (&got.1, &want.1)] {
            assert_eq!(part.0[k].len(), part.1[k].len(), "{ctx}: node count");
            for (g, r) in part.0[k].iter().zip(&part.1[k]) {
                w_state = w_state.max((g - r).abs());
            }
        }
        eprintln!("{ctx}: Σc(ef+iω)[{p}] worst |d| over 18 nodes (Re, Im) {w_state:.2e} Ha");
        worst = worst.max(w_state);
    }
    worst
}

fn sigma_c_iw_case(system: &str, basis_name: &str, block: &str) {
    let sys = load_system(system, &format!("{system}.xyz"), basis_name, false);
    let ctx = format!("{} {block} Σc(iω)", sys.label);
    let (scf, vxc) = if block == "g0w0_pbe" {
        let scf = solve_rhf(
            &sys.ctx,
            &sys.mol,
            &sys.obs,
            Operator::coulomb(),
            &sys.bounds,
            &pbe_config(),
        )
        .unwrap_or_else(|e| panic!("{ctx}: RKS failed: {e:?}"));
        assert!(scf.converged, "{ctx}: RKS did not converge");
        let (vxc, _) = vxc_diagonal_mo(&sys.mol, &sys.obs_bs, "pbe", &scf)
            .unwrap_or_else(|e| panic!("{ctx}: vxc_diagonal_mo: {e:?}"));
        (scf, Some(vxc))
    } else {
        (rhf(&sys, TOL_E_SCF), None)
    };
    let orbs = vec_usize(&sys.r, &format!("/{block}/orbs"), &ctx);
    let res = run_closed(
        &sys,
        &scf,
        GwMethod::G0W0,
        window(&orbs, &ctx),
        N_QUAD,
        0,
        vxc.as_ref(),
    );
    let got = ferric_sigma_c_iw(&sys, &scf, &res, block, &ctx, false);
    let want = (
        mat_f64(&sys.r, &format!("/{block}/ac/sigma_c_iw_nodes_re"), &ctx),
        mat_f64(&sys.r, &format!("/{block}/ac/sigma_c_iw_nodes_im"), &ctx),
    );
    let worst = sigma_c_iw_worst(&ctx, &orbs, &got, &want);
    eprintln!(
        "{ctx}: worst |d| {worst:.3e} Ha ({:.6} meV)",
        worst * HA_TO_EV * 1e3
    );
    assert!(
        worst < TOL_SIGMA_C_IW,
        "{ctx}: Σc(ef + iω) differs from PySCF by {worst:.2e} Ha (bar {TOL_SIGMA_C_IW:.0e})"
    );
    // Control: the other starting point's stored nodes (same file, same
    // nodes) must be MISSED, so this comparison can resolve the reference.
    let other = if block == "g0w0_pbe" {
        "g0w0_hf"
    } else {
        "g0w0_pbe"
    };
    if sys.r.pointer(&format!("/{other}/ac")).is_some() {
        let want_other = (
            mat_f64(&sys.r, &format!("/{other}/ac/sigma_c_iw_nodes_re"), &ctx),
            mat_f64(&sys.r, &format!("/{other}/ac/sigma_c_iw_nodes_im"), &ctx),
        );
        let miss = sigma_c_iw_worst(&format!("{ctx} vs {other}"), &orbs, &got, &want_other);
        assert!(
            miss > MUST_MISS_FACTOR * TOL_SIGMA_C_IW,
            "{ctx}: control: ferric also matches the {other} nodes ({miss:.2e} Ha)"
        );
    }
    // The product rule run_gw uses is the grid-free pole sum (no W frequency
    // grid at all); the plain quadrature at the same 100 points misses it.
    let got_pr = ferric_sigma_c_iw(&sys, &scf, &res, block, &ctx, true);
    let want_ex = (
        mat_f64(&sys.r, &format!("/{block}/exact/sigma_c_iw_nodes_re"), &ctx),
        mat_f64(&sys.r, &format!("/{block}/exact/sigma_c_iw_nodes_im"), &ctx),
    );
    let worst_pr = sigma_c_iw_worst(&format!("{ctx} product vs exact"), &orbs, &got_pr, &want_ex);
    let worst_plain = sigma_c_iw_worst(&format!("{ctx} plain vs exact"), &orbs, &got, &want_ex);
    eprintln!(
        "{ctx}: product Σc(ef+iω) vs the exact pole sum {worst_pr:.3e} Ha; plain {worst_plain:.3e} Ha"
    );
    assert!(
        worst_pr < TOL_SIGMA_C_IW_EXACT,
        "{ctx}: product-rule Σc(ef + iω) differs from the exact pole sum by {worst_pr:.2e} Ha \
         (bar {TOL_SIGMA_C_IW_EXACT:.0e})"
    );
    assert!(
        worst_plain > MUST_MISS_FACTOR * TOL_SIGMA_C_IW_EXACT,
        "{ctx}: control: the plain quadrature also matches the exact pole sum ({worst_plain:.2e} Ha)"
    );
}

#[test]
#[ignore = "validation: G0W0"]
fn sigma_c_imag_axis_h2o_pbe_and_hf_vs_pyscf() {
    sigma_c_iw_case("h2o", "cc-pvdz", "g0w0_pbe");
    sigma_c_iw_case("h2o", "cc-pvdz", "g0w0_hf");
}

#[test]
#[ignore = "validation: G0W0"]
fn sigma_c_imag_axis_n2_pbe_vs_pyscf() {
    sigma_c_iw_case("n2", "cc-pvdz", "g0w0_pbe");
}

#[test]
#[ignore = "validation: G0W0"]
fn g0w0_hf_frozen_core_h2o_vs_pyscf_gw_ac() {
    let sys = load_system("h2o", "h2o.xyz", "cc-pvdz", false);
    let scf = rhf(&sys, TOL_E_SCF);
    let orbs = vec_usize(&sys.r, "/g0w0_hf_fc1/orbs", &sys.label);
    assert_eq!(
        sys.r["g0w0_hf_fc1"]["frozen"].as_u64(),
        Some(1),
        "{}: reference block is not frozen-core",
        sys.label
    );
    let res = run_closed(
        &sys,
        &scf,
        GwMethod::G0W0,
        window(&orbs, &sys.label),
        N_QUAD,
        1,
        None,
    );
    check_g0w0_block(&sys, "g0w0_hf_fc1", "", &res, None, TOL_QP);
    // Control: frozen-core ferric misses the all-electron reference.
    assert_misses(
        &sys.label,
        "frozen core 1 vs the all-electron reference",
        res.eps_qp.as_slice().unwrap(),
        &vec_f64(&sys.r, "/g0w0_hf/eps_qp", &sys.label),
        TOL_QP,
        FC_MISS_FACTOR,
    );
}

/// G0W0 and COHSEX on PBE orbitals with the O 1s frozen in W and Σc and kept
/// in Σx. The bars are the all-electron ones: freezing the core removes terms
/// from the sums on both sides and adds no approximation to the comparison.
#[test]
#[ignore = "validation: G0W0"]
fn gw_pbe_frozen_core_h2o_vs_pole_sum_and_numpy() {
    let sys = load_system("h2o", "h2o.xyz", "cc-pvdz", false);
    let ctx = format!("{} @PBE, frozen core 1", sys.label);
    let (scf, vxc) = rks_pbe(&sys, "g0w0_pbe_fc1", &ctx);
    let orbs = vec_usize(&sys.r, "/g0w0_pbe_fc1/orbs", &ctx);
    let run = |method| {
        let qp = window(&orbs, &ctx);
        run_closed(&sys, &scf, method, qp, N_QUAD, 1, Some(&vxc))
    };
    let g0w0 = run(GwMethod::G0W0);
    check_g0w0_block(
        &sys,
        "g0w0_pbe_fc1",
        "/exact",
        &g0w0,
        Some(&vxc),
        TOL_QP_PBE,
    );
    for (what, field) in [
        (
            "the core left out of Σx",
            "/g0w0_pbe_fc1/exact/eps_qp_active_only_exchange",
        ),
        ("the all-electron reference", "/g0w0_pbe/exact/eps_qp"),
    ] {
        assert_misses(
            &ctx,
            what,
            g0w0.eps_qp.as_slice().unwrap(),
            &vec_f64(&sys.r, field, &ctx),
            TOL_QP_PBE,
            MUST_MISS_FACTOR,
        );
    }
    let cohsex = run(GwMethod::Cohsex);
    check_vec(
        &ctx,
        "COHSEX eps_qp",
        &orbs,
        cohsex.eps_qp.as_slice().unwrap(),
        &vec_f64(&sys.r, "/cohsex_pbe_fc1/eps_qp", &ctx),
        TOL_COHSEX_KS,
    );
}

// ---------------------------------------------------------------------------
// ECP
// ---------------------------------------------------------------------------

const ECP_BASIS: &str = "aug-cc-pvdz-pp";

fn g0w0_ecp_case(system: &str) {
    let sys = load_system(system, &format!("ecp/{system}.xyz"), ECP_BASIS, true);
    let scf = rhf(&sys, TOL_E_SCF_ECP);
    let nocc = (sys.mol.nelec() as usize) / 2;
    assert!(
        scf.eps_r()[nocc - 1] < 0.0,
        "{}: unbound HOMO — unphysical RHF basin",
        sys.label
    );
    let orbs = vec_usize(&sys.r, "/g0w0_hf/orbs", &sys.label);
    let res = run_closed(
        &sys,
        &scf,
        GwMethod::G0W0,
        window(&orbs, &sys.label),
        N_QUAD,
        0,
        None,
    );
    // Against the grid-free reference: Ag2's HF gap is small enough (half-gap
    // 0.12 Ha) that PySCF's nw = 100 plain quadrature is 0.58 meV off it on
    // HOMO−1, which this bar resolves; I2 and Xe agree with PySCF too.
    check_g0w0_block(&sys, "g0w0_hf", "/exact", &res, None, TOL_QP_ECP);
    let d_py = res
        .eps_qp
        .iter()
        .zip(vec_f64(&sys.r, "/g0w0_hf/eps_qp", &sys.label))
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "{}: G0W0@HF vs PySCF nw = 100 (plain quadrature): max |d| {d_py:.3e} Ha ({:.4} meV)",
        sys.label,
        d_py * HA_TO_EV * 1e3
    );
}

#[test]
#[ignore = "validation: G0W0@HF+ECP"]
fn g0w0_hf_ecp_i2_vs_pyscf_gw_ac() {
    g0w0_ecp_case("i2");
}

#[test]
#[ignore = "validation: G0W0@HF+ECP"]
fn g0w0_hf_ecp_xe_vs_pyscf_gw_ac() {
    g0w0_ecp_case("xe");
}

#[test]
#[ignore = "validation: G0W0@HF+ECP"]
fn g0w0_hf_ecp_ag2_vs_pyscf_gw_ac() {
    g0w0_ecp_case("ag2");
}

// ---------------------------------------------------------------------------
// U-G0W0@UHF
// ---------------------------------------------------------------------------

fn check_u_spin(ctx: &str, r: &Value, spin: &str, orbs: &[usize], res: &UGwResult) -> Vec<f64> {
    let (eps_mf, eps_qp, sx, sc, conv) = if spin == "alpha" {
        (
            &res.eps_mf_a,
            &res.eps_qp_a,
            &res.sigma_x_a,
            &res.sigma_c_a,
            &res.qp_converged_a,
        )
    } else {
        (
            &res.eps_mf_b,
            &res.eps_qp_b,
            &res.sigma_x_b,
            &res.sigma_c_b,
            &res.qp_converged_b,
        )
    };
    let ctx = format!("{ctx} {spin}");
    assert!(conv.iter().all(|&c| c), "{ctx}: QP Newton not converged");
    let p = format!("/u_g0w0_uhf/{spin}");
    check_vec(
        &ctx,
        "eps_mf",
        orbs,
        eps_mf.as_slice().unwrap(),
        &vec_f64(r, &format!("{p}/eps_mf"), &ctx),
        TOL_EPS_MF,
    );
    check_vec(
        &ctx,
        "sigma_x(DF)",
        orbs,
        sx.as_slice().unwrap(),
        &vec_f64(r, &format!("{p}/sigma_x_df"), &ctx),
        TOL_SX,
    );
    for (k, &p) in orbs.iter().enumerate() {
        let resid = eps_qp[k] - eps_mf[k] - sc[k];
        assert!(
            resid.abs() < TOL_RESID,
            "{ctx}: QP residual {resid:.2e} Ha at MO {p}"
        );
    }
    // The grid-free reference (`exact`: U-dRPA pole sum at the Padé nodes,
    // gen_gw.py --uhf-exact-only), which is what run_u_gw's product-rule Σc
    // reproduces; PySCF's own nw = 100 plain quadrature is off by up to
    // ~1.5 meV here (OH/cc-pVDZ β LUMO+2), recorded in the JSON.
    let q = if r.pointer(&format!("{p}/exact")).is_some() {
        format!("{p}/exact")
    } else {
        p.clone()
    };
    check_vec(
        &ctx,
        "sigma_c(eps_qp)",
        orbs,
        sc.as_slice().unwrap(),
        &vec_f64(r, &format!("{q}/sigma_c_at_qp"), &ctx),
        TOL_QP_U,
    );
    check_vec(
        &ctx,
        "eps_qp",
        orbs,
        eps_qp.as_slice().unwrap(),
        &vec_f64(r, &format!("{q}/eps_qp"), &ctx),
        TOL_QP_U,
    );
    eps_qp.to_vec()
}

fn u_g0w0_case(system: &str, basis_name: &str) -> Vec<f64> {
    let sys = load_system(system, &format!("{system}.xyz"), basis_name, false);
    let scf = uhf(&sys);
    let orbs = vec_usize(&sys.r, "/u_g0w0_uhf/orbs", &sys.label);
    let res = run_u_gw(
        &sys.mol,
        &sys.obs,
        &sys.dfbs,
        Operator::coulomb(),
        &scf,
        &pdep_cfg(N_QUAD, 0),
        // The reference is a Thiele continuation (see the golden-test note
        // at `check_real_axis_roots`), so the Padé path is pinned. The default,
        // contour deformation (and "hybrid" for these states), moves OH/cc-pVDZ
        // β MO 6 / MO 7 (0.99 / 1.35 Ha from ε_F) by 7.0e-6 / 4.3e-4 Ha in Σc
        // (measured 2026-12-08).
        &gw_cfg(GwMethod::G0W0, window(&orbs, &sys.label), 0)
            .with_qp_continuation(QpContinuation::Pade),
        None,
    )
    .unwrap_or_else(|e| panic!("{}: run_u_gw failed: {e:?}", sys.label));
    assert_eq!(res.mo_indices, orbs, "{}: QP window", sys.label);
    let qa = check_u_spin(&sys.label, &sys.r, "alpha", &orbs, &res);
    check_u_spin(&sys.label, &sys.r, "beta", &orbs, &res);
    // Control: the α channel misses the β reference (spin channels are not
    // interchangeable in the comparison).
    assert_misses(
        &sys.label,
        "alpha QP vs the beta reference",
        &qa,
        &vec_f64(&sys.r, "/u_g0w0_uhf/beta/eps_qp", &sys.label),
        TOL_QP_U,
        MUST_MISS_FACTOR,
    );
    qa
}

fn u_g0w0_two_bases(system: &str) {
    let qa = [
        u_g0w0_case(system, "cc-pvdz"),
        u_g0w0_case(system, "aug-cc-pvdz"),
    ];
    for (i, basis_name) in CLOSED_BASES.iter().enumerate() {
        let other = CLOSED_BASES[1 - i];
        assert_misses(
            &format!("{system}/{basis_name}"),
            &format!("alpha QP vs the {other} reference"),
            &qa[i],
            &vec_f64(
                &reference(system, other),
                "/u_g0w0_uhf/alpha/eps_qp",
                system,
            ),
            TOL_QP_U,
            MUST_MISS_FACTOR,
        );
    }
}

#[test]
#[ignore = "validation: U-G0W0"]
fn u_g0w0_oh_vs_pyscf_ugw_ac() {
    u_g0w0_two_bases("oh");
}

#[test]
#[ignore = "validation: U-G0W0"]
fn u_g0w0_ch3_vs_pyscf_ugw_ac() {
    u_g0w0_two_bases("ch3");
}

#[test]
#[ignore = "validation: U-G0W0"]
fn u_g0w0_nh2_vs_pyscf_ugw_ac() {
    u_g0w0_two_bases("nh2");
}

#[test]
#[ignore = "validation: U-G0W0"]
fn u_g0w0_triplets_o2_ch2_vs_pyscf_ugw_ac() {
    u_g0w0_case("o2", "aug-cc-pvdz");
    u_g0w0_case("ch2_triplet", "aug-cc-pvdz");
}

// ---------------------------------------------------------------------------
// U-G0W0@UKS/PBE
// ---------------------------------------------------------------------------
//
// Reference block `u_g0w0_uks_pbe` (gen_gw.py, see the comment above its
// `UKS_CASES`): UKS/PBE with exact J, stability-followed, ferric's spin-
// polarized XC density floor, per-spin mid-gap ef, DF Σx with the GW aux,
// textbook Thiele continuation. It stores the textbook G0W0@KS root
// (`eps_qp`: Σx − v_xc INSIDE the QP equation, as PySCF `ugw_ac` solves it)
// AND the root of the post-hoc recipe (`eps_qp_posthoc`: root of the
// unshifted equation, Σx − v_xc added afterwards), plus Σc(ef_σ + iω) at the
// 18 Padé nodes. The post-hoc and textbook roots differ by 379–956 meV over
// the window (CH3 515/632, NH2 379/947, OH 671/956 meV, α/β), so the QP row
// resolves where the shift enters.
//
// ferric runs this exactly as the CLI (`method.kind = "gw"`, multiplicity
// > 1, `[rpa] xc`) and the Python `run_u_gw(xc=...)` do: per-spin
// `vxc_diagonal_mo`, then `run_u_gw(.., Some((&v_xc_α, &v_xc_β)))`, which puts
// the shift inside the per-spin QP solve (u_sigma.rs `qp_per_spin_g0w0`).
//
// `u_g0w0_uks_pbe_*_sigma_c` checks the pieces (SCF, v_xc, ε_mf, Σx, Σc on
// the imaginary axis, the SHIFTED QP residual of ferric's own solve);
// `u_g0w0_uks_pbe_*_qp` checks the QP energies against both roots.

/// U-G0W0@UKS: Σc(ef_σ + iω) at the Padé nodes. Measured 3.0e-11 (CH3) to
/// 8.7e-9 Ha on the (75,110) blocks; OH on its (99,590) block (2026-11-09):
/// 2.4e-8 Ha (β LUMO).
const TOL_SIGMA_C_IW_UKS: f64 = 1e-7;
/// U-G0W0@UKS: ferric's product-rule Σc(ef_σ + iω) (what `run_u_gw` uses)
/// vs the grid-free U-dRPA pole sum at the Padé nodes (block `exact`).
/// Measured ≤ 5.2e-10 Ha (OH β, (99,590) block; CH3 β 4.4e-10); the plain
/// quadrature at the same 100 points misses by 1.9e-3 (CH3) to 0.11 Ha (OH β).
const TOL_SIGMA_C_IW_UKS_EXACT: f64 = 1e-8;
/// U-G0W0@UKS QP energies vs the `exact` reference (ferric's root rule on
/// the continuation of the exact Σc), every orbital, multi-root ones
/// included. Measured ≤ 2.7e-8 Ha (OH α HOMO−2 on the former (75,110)
/// block; 1.5e-8 on its (99,590) block).
const TOL_QP_UKS: f64 = 3e-7;
/// v_xc diagonal (ferric `vxc_diagonal_mo` vs PySCF UGWAC `vxc`).
/// Measured ≤ 7.1e-10 Ha on the (75,110) blocks; OH on its (99,590)
/// block: 2.4e-9 Ha (β LUMO).
const TOL_VXC_UKS: f64 = 1e-8;

/// The flat (unpruned, uncut) PBE grid the `u_g0w0_uks_pbe` block was
/// generated on: the block's own `grid` (gen_gw.py `UKS_GRID`; OH is on
/// (99,590)), or, for blocks written before it was recorded, the file's
/// `provenance/grid` (75,110).
fn uks_grid(sys: &Sys) -> AtomicGridConfig {
    let g = sys
        .r
        .pointer("/u_g0w0_uks_pbe/grid")
        .or_else(|| sys.r.pointer("/provenance/grid"))
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{}: no UKS grid in the reference", sys.label));
    let n = |k: usize| g[k].as_u64().expect("grid entry") as usize;
    AtomicGridConfig {
        n_radial: n(0),
        n_angular: n(1),
        ..AtomicGridConfig::default()
    }
}

fn uks_pbe_config(grid: &AtomicGridConfig) -> RhfConfig {
    uhf_config()
        .with_xc("pbe")
        // Exact J, as the reference (an empty name is the explicit "no
        // density fitting"; solve_uhf's build_df_jk filters it to None). The
        // CLI's default for `gw` + `[rpa] xc` is RI-J/RI-K with the JK aux —
        // that choice is the fitting error, not what this row measures.
        .with_df_j_aux(ferric_scf::options::AuxBasis::Off)
        .with_df_k_aux(ferric_scf::options::AuxBasis::Off)
        // The references are PySCF on a flat grid ([`uks_grid`]), not the
        // pruned KS default AtomicGridConfig::production().
        .with_dft_grid(grid.clone())
}

/// UKS/PBE on the reference's stable state (same fallback as `uhf`).
///
/// The reference is the LOWEST stable state over three PySCF starts
/// (`common.run_open_shell`), so ferric runs three starts too and applies the
/// same rule ([`select_lowest_stable`]).
///
/// OH ²Π: the β hole can sit at any angle in its π pair. Physically every
/// angle is the same state; on a DFT grid the energy ripples with the angle.
/// MEASURED (ferric, cc-pVDZ, bond on z, 2026-11-09, 10 starts: the default
/// guess, the core Hamiltonian, and the default state's hole turned by
/// 0.1..π/4; scripts/queue/out/oh-grid-2026-11-09/): on (75,110) they end on
/// five stationary states spanning 1.38e-6 Ha (the three stable ones 4.93e-7,
/// β orbital energies 5.4e-6), so which ripple minimum a start reached
/// decided the row (issue #516, a5be0e8cd); on (99,302) 6.3e-9 Ha / 1.8e-7;
/// on (99,590) 1.4e-10 Ha / 1.9e-9, every state marginal (|λ_min| ≤ 2e-8).
/// OH's block is therefore generated and run on (99,590) ([`uks_grid`]):
/// the spread is 7x below `TOL_E_SCF` and 16x below `TOL_EPS_MF`, so any
/// start that converges is the reference state.
fn uks_pbe(sys: &Sys) -> ScfResult {
    let e_ref = num_ctx(&sys.r, "/u_g0w0_uks_pbe/uks/energy", &sys.label);
    let grid = uks_grid(sys);
    let steered = uks_pbe_config(&grid)
        .with_level_shift(0.5)
        .with_mom_after_iter(5);
    let hcore = uks_pbe_config(&grid).with_guess(ferric_scf::options::Guess::Core);
    let mut runs = Vec::new();
    for (name, cfg) in [
        ("stability-descent", uks_pbe_config(&grid)),
        ("ls0.5+MOM5", steered),
        ("hcore guess", hcore),
    ] {
        let res = solve_uhf(&sys.ctx, &sys.mol, &sys.obs, &sys.bounds, &cfg)
            .unwrap_or_else(|e| panic!("{}: UKS solve_uhf failed: {e:?}", sys.label));
        let stable = res.stability.as_ref().is_none_or(|st| {
            matches!(
                st.verdict(),
                StabilityVerdict::Stable | StabilityVerdict::Marginal
            )
        });
        runs.push((name, res, stable));
    }
    let candidates: Vec<(&str, f64, bool, bool)> = runs
        .iter()
        .map(|(n, r, st)| (*n, r.energy, r.converged, *st))
        .collect();
    let k = select_lowest_stable(&sys.label, "UKS/PBE", &candidates, e_ref, TOL_E_SCF);
    let res = runs.swap_remove(k).1;
    check_close(&sys.label, "E_UKS", res.energy, e_ref, TOL_E_SCF);
    res
}

/// The state selection `common.run_open_shell` applies to the reference, on
/// ferric's side: the LOWEST converged, internally stable start must be the
/// reference state (|E − e_ref| < `tol`), and no converged start may land
/// below `e_ref − tol` (that would mean the reference is not the lowest state
/// and the row compares two different states). `candidates` are
/// (name, energy, converged, stable); returns the index of the selected one.
fn select_lowest_stable(
    ctx: &str,
    what: &str,
    candidates: &[(&str, f64, bool, bool)],
    e_ref: f64,
    tol: f64,
) -> usize {
    let tried: Vec<String> = candidates
        .iter()
        .map(|(n, e, c, st)| {
            format!(
                "{n}: E {e:.10} |d| {:.2e} converged {c} stable {st}",
                (e - e_ref).abs()
            )
        })
        .collect();
    eprintln!("{ctx}: {what} starts: {tried:?}");
    for (n, e, c, _) in candidates {
        assert!(
            !(*c && *e < e_ref - tol),
            "{ctx}: {what} start {n} converged BELOW the reference state \
             ({e:.10} < {e_ref:.10} − {tol:.0e}); the reference is not the lowest: {tried:?}"
        );
    }
    let k = candidates
        .iter()
        .enumerate()
        .filter(|(_, (_, _, c, st))| *c && *st)
        .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
        .map(|(k, _)| k)
        .unwrap_or_else(|| panic!("{ctx}: no {what} start converged to a stable state: {tried:?}"));
    let (n, e, _, _) = candidates[k];
    assert!(
        (e - e_ref).abs() < tol,
        "{ctx}: ferric's lowest stable {what} state ({n}, {e:.10}) is not the reference \
         state {e_ref:.10}: {tried:?}"
    );
    eprintln!("{ctx}: {what} reference state = lowest stable start ({n})");
    k
}

/// ferric's open-shell G0W0@UKS exactly as the CLI's `run_gw` open-shell
/// branch runs it: v_xc per spin, then `run_u_gw(.., Some((&v_xc_α,
/// &v_xc_β)))` (shift inside the QP equation). KEEP IN STEP with
/// crates/ferric-cli/src/lib.rs `run_gw` and the Python `run_u_gw`. Returns
/// (the result, v_xc α, v_xc β).
fn u_gw_at_uks(
    sys: &Sys,
    scf: &ScfResult,
    orbs: &[usize],
) -> (UGwResult, ndarray::Array1<f64>, ndarray::Array1<f64>) {
    u_gw_at_uks_with(sys, scf, orbs, (GwMethod::G0W0, QpContinuation::Pade), 0)
}

/// [`u_gw_at_uks`] with the method, the real-axis continuation and the frozen
/// core chosen.
fn u_gw_at_uks_with(
    sys: &Sys,
    scf: &ScfResult,
    orbs: &[usize],
    (method, cont): (GwMethod, QpContinuation),
    frozen_core: usize,
) -> (UGwResult, ndarray::Array1<f64>, ndarray::Array1<f64>) {
    // V_xc on the SCF's own grid (the reference's: PySCF's gw.vxc uses mf's).
    let (va, vb) = vxc_diagonal_mo_on_grids(
        &sys.mol,
        &sys.obs_bs,
        "pbe",
        scf,
        &uks_grid(sys),
        &AtomicGridConfig::default_nlc(),
        JkRoute::default(),
    )
    .unwrap_or_else(|e| panic!("{}: vxc_diagonal_mo: {e:?}", sys.label));
    let res = run_u_gw(
        &sys.mol,
        &sys.obs,
        &sys.dfbs,
        Operator::coulomb(),
        scf,
        &pdep_cfg(N_QUAD, frozen_core),
        &gw_cfg(method, window(orbs, &sys.label), frozen_core).with_qp_continuation(cont),
        Some((&va, &vb)),
    )
    .unwrap_or_else(|e| panic!("{}: run_u_gw failed: {e:?}", sys.label));
    assert_eq!(res.mo_indices, orbs, "{}: QP window", sys.label);
    (res, va, vb)
}

/// ferric Σc(ef_σ + iω) at the reference's Padé nodes for one spin, from
/// the U-GW result's own PDEP (build_full_b_both_spins → redress with the α
/// metric, as run_u_gw does → project → Σc). No continuation. `product`
/// selects `sigma_c_at_z_product` (what `run_u_gw` uses) instead of the
/// plain-quadrature `sigma_c_at_z` (what PySCF's `get_sigma` computes).
fn ferric_u_sigma_c_iw(
    sys: &Sys,
    scf: &ScfResult,
    res: &UGwResult,
    spin: &str,
    ctx: &str,
    product: bool,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let pq = ferric_gw::sigma::ProductQuadrature::from_scaled_gauss_legendre(
        &res.pdep.quad_freqs,
        &res.pdep.quad_weights,
    )
    .expect("the validated W grid is scaled Gauss-Legendre");
    let p = format!("/u_g0w0_uks_pbe/{spin}");
    let orbs = vec_usize(&sys.r, "/u_g0w0_uks_pbe/orbs", ctx);
    let omegas = vec_f64(&sys.r, &format!("{p}/ac/ac_nodes_omega"), ctx);
    let node_idx = vec_usize(&sys.r, &format!("{p}/ac/ac_nodes_index"), ctx);
    let ef_ref = num_ctx(&sys.r, &format!("{p}/ef"), ctx);
    let (leg, _) = ferric_rpa::quadrature::gauss_legendre_nodes(100, 0.5);
    for (&i, &w) in node_idx.iter().zip(&omegas) {
        let mine = if i == 0 { 0.0 } else { leg[i - 1] };
        assert!(
            (mine - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{ctx}: AC node {i}: ferric grid {mine:.15e} vs reference {w:.15e}"
        );
    }
    let (mo_a, mo_b) = ferric_gw::mo_b::build_full_b_both_spins(
        &sys.mol,
        &sys.obs,
        &sys.dfbs,
        Operator::coulomb(),
        scf,
        0,
        None,
    )
    .unwrap_or_else(|e| panic!("{ctx}: build_full_b_both_spins: {e:?}"));
    let (v_dressed, _) =
        ferric_gw::w_pdep::redress_with_check(&mo_a.v_inv_sqrt, &res.pdep.eigenpotentials)
            .unwrap_or_else(|e| panic!("{ctx}: redress: {e:?}"));
    let mo_s = if spin == "alpha" { &mo_a } else { &mo_b };
    let n_occ = mo_s.n_occ_act;
    let ef_ferric = 0.5 * (mo_s.eps_act[n_occ - 1] + mo_s.eps_act[n_occ]);
    check_close(ctx, "ef (per-spin mid-gap)", ef_ferric, ef_ref, TOL_EPS_MF);
    let m_proj = ferric_gw::cohsex::project_b_into_pdep(mo_s, &v_dressed, None)
        .unwrap_or_else(|e| panic!("{ctx}: project_b_into_pdep: {e:?}"));
    let inv = res
        .pdep
        .inv_dielectric_freq
        .as_ref()
        .expect("GW keeps inv_dielectric_freq");
    let mut re = Vec::with_capacity(orbs.len());
    let mut im = Vec::with_capacity(orbs.len());
    for &p in &orbs {
        let m_loc = p - mo_s.first_act;
        let vals: Vec<Complex64> = omegas
            .iter()
            .map(|&w| {
                let z = Complex64::new(ef_ref, w);
                if product {
                    ferric_gw::sigma::sigma_c_at_z_product(
                        m_loc,
                        z,
                        &m_proj,
                        inv,
                        &pq,
                        &mo_s.eps_act,
                    )
                } else {
                    ferric_gw::sigma::sigma_c_at_z(
                        m_loc,
                        z,
                        &m_proj,
                        inv,
                        &res.pdep.quad_weights,
                        &res.pdep.quad_freqs,
                        &mo_s.eps_act,
                    )
                }
            })
            .collect();
        re.push(vals.iter().map(|z| z.re).collect());
        im.push(vals.iter().map(|z| z.im).collect());
    }
    (re, im)
}

/// Everything in U-G0W0@UKS that does not depend on where Σx − v_xc enters
/// the QP equation.
fn u_g0w0_uks_sigma_c_case(system: &str) {
    let sys = load_system(system, &format!("{system}.xyz"), "cc-pvdz", false);
    let ctx = format!("{} U-G0W0@UKS/PBE", sys.label);
    let scf = uks_pbe(&sys);
    let orbs = vec_usize(&sys.r, "/u_g0w0_uks_pbe/orbs", &ctx);
    let (res, va, vb) = u_gw_at_uks(&sys, &scf, &orbs);
    for (spin, eps_mf, sx, vxc, eps_qp, sc, conv) in [
        (
            "alpha",
            &res.eps_mf_a,
            &res.sigma_x_a,
            &va,
            &res.eps_qp_a,
            &res.sigma_c_a,
            &res.qp_converged_a,
        ),
        (
            "beta",
            &res.eps_mf_b,
            &res.sigma_x_b,
            &vb,
            &res.eps_qp_b,
            &res.sigma_c_b,
            &res.qp_converged_b,
        ),
    ] {
        let c = format!("{ctx} {spin}");
        let p = format!("/u_g0w0_uks_pbe/{spin}");
        // Every state has a root: Newton, or the largest-weight fallback.
        assert!(
            conv.iter().all(|&k| k),
            "{c}: a QP solve returned no root: {conv:?}"
        );
        check_vec(
            &c,
            "eps_mf",
            &orbs,
            eps_mf.as_slice().unwrap(),
            &vec_f64(&sys.r, &format!("{p}/eps_mf"), &c),
            TOL_EPS_MF,
        );
        let vxc_win: Vec<f64> = orbs.iter().map(|&q| vxc[q]).collect();
        check_vec(
            &c,
            "v_xc",
            &orbs,
            &vxc_win,
            &vec_f64(&sys.r, &format!("{p}/v_xc"), &c),
            TOL_VXC_UKS,
        );
        check_vec(
            &c,
            "sigma_x(DF)",
            &orbs,
            sx.as_slice().unwrap(),
            &vec_f64(&sys.r, &format!("{p}/sigma_x_df"), &c),
            TOL_SX,
        );
        // ferric's own QP equation, with Σx − v_xc INSIDE it, is satisfied
        // (Σc is reported at the root).
        for (k, &q) in orbs.iter().enumerate() {
            let resid = eps_qp[k] - eps_mf[k] - (sx[k] - vxc[q]) - sc[k];
            assert!(
                resid.abs() < TOL_RESID,
                "{c}: shifted QP residual {resid:.2e} Ha at MO {q}"
            );
        }
        // Σc on the imaginary axis, no continuation. (1) The plain quadrature
        // is PySCF's `get_sigma` integral: same numbers at nw = 100.
        let got = ferric_u_sigma_c_iw(&sys, &scf, &res, spin, &c, false);
        let want = (
            mat_f64(&sys.r, &format!("{p}/ac/sigma_c_iw_nodes_re"), &c),
            mat_f64(&sys.r, &format!("{p}/ac/sigma_c_iw_nodes_im"), &c),
        );
        let worst = sigma_c_iw_worst(&c, &orbs, &got, &want);
        eprintln!(
            "{c}: plain Σc(ef+iω) vs PySCF nw = 100: worst |d| {worst:.3e} Ha ({:.6} meV)",
            worst * HA_TO_EV * 1e3
        );
        assert!(
            worst < TOL_SIGMA_C_IW_UKS,
            "{c}: Σc(ef + iω) differs from PySCF by {worst:.2e} Ha (bar {TOL_SIGMA_C_IW_UKS:.0e})"
        );
        // (2) The product rule run_u_gw uses is the grid-free pole sum.
        let got_pr = ferric_u_sigma_c_iw(&sys, &scf, &res, spin, &c, true);
        let want_ex = (
            mat_f64(&sys.r, &format!("{p}/exact/sigma_c_iw_nodes_re"), &c),
            mat_f64(&sys.r, &format!("{p}/exact/sigma_c_iw_nodes_im"), &c),
        );
        let worst_pr = sigma_c_iw_worst(&c, &orbs, &got_pr, &want_ex);
        // Control: the plain quadrature at the same 100 points misses it.
        let worst_plain_ex = sigma_c_iw_worst(&c, &orbs, &got, &want_ex);
        eprintln!(
            "{c}: product Σc(ef+iω) vs the exact pole sum: worst |d| {worst_pr:.3e} Ha; \
             plain quadrature {worst_plain_ex:.3e} Ha"
        );
        assert!(
            worst_pr < TOL_SIGMA_C_IW_UKS_EXACT,
            "{c}: product-rule Σc(ef + iω) differs from the exact pole sum by {worst_pr:.2e} Ha \
             (bar {TOL_SIGMA_C_IW_UKS_EXACT:.0e})"
        );
    }
}

/// The headline U-G0W0@UKS QP energies vs the textbook reference (Σx − v_xc
/// inside the QP equation); the failure message says whether ferric matched
/// the post-hoc recipe instead.
fn u_g0w0_uks_qp_case(system: &str) {
    let sys = load_system(system, &format!("{system}.xyz"), "cc-pvdz", false);
    let ctx = format!("{} U-G0W0@UKS/PBE", sys.label);
    let scf = uks_pbe(&sys);
    let orbs = vec_usize(&sys.r, "/u_g0w0_uks_pbe/orbs", &ctx);
    let (res, _va, _vb) = u_gw_at_uks(&sys, &scf, &orbs);
    for (spin, eps_qp) in [("alpha", &res.eps_qp_a), ("beta", &res.eps_qp_b)] {
        let c = format!("{ctx} {spin}");
        let p = format!("/u_g0w0_uks_pbe/{spin}");
        // Every orbital, multi-root ones included: the reference applies
        // ferric's own root rule (Newton, else largest weight) to the
        // continuation of the EXACT Σc(ef + iω) (gen_gw.py `ferric_qp_rule`).
        let got = eps_qp.as_slice().unwrap();
        let orbs = orbs.clone();
        let textbook = vec_f64(&sys.r, &format!("{p}/exact/eps_qp"), &c);
        let posthoc = vec_f64(&sys.r, &format!("{p}/exact/eps_qp_posthoc"), &c);
        let pick = |v: &[f64]| v.to_vec();
        let max_d = |want: &[f64]| {
            got.iter()
                .zip(want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0_f64, f64::max)
        };
        let (d_tb, d_ph) = (max_d(textbook.as_slice()), max_d(posthoc.as_slice()));
        eprintln!(
            "{c}: max |d| vs textbook (shift inside) {:.4} meV, vs post-hoc emulation {:.4} meV",
            d_tb * HA_TO_EV * 1e3,
            d_ph * HA_TO_EV * 1e3
        );
        assert!(
            d_tb < TOL_QP_UKS,
            "{c}: U-G0W0@UKS QP energies miss the textbook reference by {:.1} meV (post-hoc \
             recipe: {:.4} meV away). If the post-hoc number is ~0, Σx − v_xc is not reaching \
             the QP equation (u_sigma.rs qp_per_spin_g0w0 `shift`).",
            d_tb * HA_TO_EV * 1e3,
            d_ph * HA_TO_EV * 1e3
        );
        check_vec(&c, "eps_qp", &orbs, got, &textbook, TOL_QP_UKS);
        // Control: where the shift goes is resolvable (post-hoc ≠ textbook).
        assert_misses(
            &c,
            "eps_qp vs the post-hoc-shift emulation",
            got,
            &posthoc,
            TOL_QP_UKS,
            MUST_MISS_FACTOR,
        );
        // Control: the starting point matters — @UKS misses the @UHF reference.
        assert_misses(
            &c,
            "@UKS vs the @UHF reference",
            got,
            &pick(&vec_f64(&sys.r, &format!("/u_g0w0_uhf/{spin}/eps_qp"), &c)),
            TOL_QP_UKS,
            MUST_MISS_FACTOR,
        );
        // Control: the W frequency integral matters — ferric misses PySCF's
        // plain nw = 100 quadrature (the reference of the earlier row).
        let pyscf_nw100 = vec_f64(&sys.r, &format!("{p}/eps_qp"), &c);
        let d_old = got
            .iter()
            .zip(&pyscf_nw100)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "{c}: max |d| vs PySCF ugw_ac nw = 100 (plain quadrature) {:.3} meV",
            d_old * HA_TO_EV * 1e3
        );
        assert!(
            d_old > MUST_MISS_FACTOR * TOL_QP_UKS,
            "{c}: ferric agrees with PySCF's unconverged nw = 100 quadrature to {d_old:.2e} Ha; \
             the product rule is not reaching the QP solve"
        );
    }
}

/// U-G0W0 and U-COHSEX on UKS/PBE orbitals of OH with the O 1s of each spin
/// frozen in W and Σc and kept in that spin's Σx. The bars are the
/// all-electron ones (see `gw_pbe_frozen_core_h2o_vs_pole_sum_and_numpy`);
/// U-COHSEX is closed form, so its bar is that of the orbital energies.
#[test]
#[ignore = "validation: U-G0W0"]
fn u_gw_uks_pbe_frozen_core_oh_vs_pole_sum_and_numpy() {
    let sys = load_system("oh", "oh.xyz", "cc-pvdz", false);
    let ctx = format!("{} U-GW@UKS/PBE, frozen core 1", sys.label);
    let scf = uks_pbe(&sys);
    let orbs = vec_usize(&sys.r, "/u_g0w0_uks_pbe_fc1/orbs", &ctx);
    let run = |method| u_gw_at_uks_with(&sys, &scf, &orbs, (method, QpContinuation::Pade), 1).0;
    let (g0w0, cohsex) = (run(GwMethod::G0W0), run(GwMethod::Cohsex));
    for (spin, sx, qp, qp_cohsex) in [
        ("alpha", &g0w0.sigma_x_a, &g0w0.eps_qp_a, &cohsex.eps_qp_a),
        ("beta", &g0w0.sigma_x_b, &g0w0.eps_qp_b, &cohsex.eps_qp_b),
    ] {
        let c = format!("{ctx} {spin}");
        let r = |field: &str| vec_f64(&sys.r, &format!("/{field}"), &c);
        let block = format!("u_g0w0_uks_pbe_fc1/{spin}");
        let check = |what: &str, got: &ndarray::Array1<f64>, want: &[f64], tol: f64| {
            check_vec(&c, what, &orbs, got.as_slice().unwrap(), want, tol);
        };
        check(
            "sigma_x(DF)",
            sx,
            &r(&format!("{block}/sigma_x_df")),
            TOL_SX,
        );
        check(
            "eps_qp",
            qp,
            &r(&format!("{block}/exact/eps_qp")),
            TOL_QP_UKS,
        );
        check(
            "U-COHSEX eps_qp",
            qp_cohsex,
            &r(&format!("u_cohsex_uks_pbe_fc1/{spin}/eps_qp")),
            TOL_EPS_MF,
        );
        assert_misses(
            &c,
            "the core left out of Σx",
            qp.as_slice().unwrap(),
            &r(&format!("{block}/exact/eps_qp_active_only_exchange")),
            TOL_QP_UKS,
            MUST_MISS_FACTOR,
        );
    }
}

#[test]
#[ignore = "validation: U-G0W0"]
fn u_g0w0_uks_pbe_oh_sigma_c_vs_pyscf_ugw_ac() {
    u_g0w0_uks_sigma_c_case("oh");
}

#[test]
#[ignore = "validation: U-G0W0"]
fn u_g0w0_uks_pbe_ch3_sigma_c_vs_pyscf_ugw_ac() {
    u_g0w0_uks_sigma_c_case("ch3");
}

#[test]
#[ignore = "validation: U-G0W0"]
fn u_g0w0_uks_pbe_nh2_sigma_c_vs_pyscf_ugw_ac() {
    u_g0w0_uks_sigma_c_case("nh2");
}

#[test]
#[ignore = "validation: U-G0W0"]
fn u_g0w0_uks_pbe_oh_qp_vs_pyscf_ugw_ac() {
    u_g0w0_uks_qp_case("oh");
}

#[test]
#[ignore = "validation: U-G0W0"]
fn u_g0w0_uks_pbe_ch3_qp_vs_pyscf_ugw_ac() {
    u_g0w0_uks_qp_case("ch3");
}

#[test]
#[ignore = "validation: U-G0W0"]
fn u_g0w0_uks_pbe_nh2_qp_vs_pyscf_ugw_ac() {
    u_g0w0_uks_qp_case("nh2");
}

// ---------------------------------------------------------------------------
// qp_continuation: the default contour, and hybrid, vs the exact real-axis roots
// ---------------------------------------------------------------------------
//
// `{block}/exact/real_axis_top_roots` (gen_gw.py `exact_real_axis_roots`):
// per orbital, the three largest-weight roots `[ε, Z]` of the QP equation
// with the EXACT pole-sum Σc on the real axis, no continuation. Contour
// deformation evaluates Σc on the real axis, so for every state whose top
// root has Z > 1/2 (the quasiparticle, unique by the sum rule) ferric's
// `contour` QP energy must be that root, at the bar of the block's Padé
// comparison (whose budget, SCF + W quadrature + the continuation of the
// exact Σc, contains contour's).
//
// The golden tests above run `qp_continuation = "pade"`: their references
// (PySCF `gw_ac` and the `exact` block's textbook Thiele) are Padé
// continuations. The default, `"contour"`, is held here to the exact roots
// instead (the contour run below IS the default, `QpContinuation::default()`).
// `"hybrid"` is checked against both: each of its states must carry the bits
// of the Padé run or of the contour run, and every state farther than
// 0.6 Ha from ε_F must be a contour state. The table prints, per state, the
// golden's own value (Padé), the hybrid value, the default (contour) value
// and the exact root.

/// The hybrid window of the specification (book equation `gw-cd-gate`).
const SPEC_WINDOW_HA: f64 = 0.6;

/// One block's QP energies under the three continuations.
struct Conts<'a> {
    pade: &'a [f64],
    hybrid: &'a [f64],
    contour: &'a [f64],
}

/// Compare contour (asserted against the exact roots), hybrid (asserted:
/// Padé or contour bits, contour outside the window) and Padé (reported)
/// QP energies of one block. `eps_mf` and `ef` locate each state. Returns
/// (worst contour |d|, worst Padé |d| inside the window, worst Padé |d|
/// outside).
fn check_real_axis_roots(
    ctx: &str,
    (r, exact_ptr): (&Value, &str),
    orbs: &[usize],
    (eps_mf, ef): (&[f64], f64),
    q: Conts<'_>,
    tol: f64,
) -> (f64, f64, f64) {
    let roots = r
        .pointer(&format!("{exact_ptr}/real_axis_top_roots"))
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{ctx}: {exact_ptr}/real_axis_top_roots missing"));
    assert_eq!(roots.len(), orbs.len(), "{ctx}: one root list per orbital");
    let (mut wc, mut wp_in, mut wp_out, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    eprintln!(
        "{ctx}: MO   d(eF)   golden (pade)     hybrid            default (contour) exact root   \
         hybrid route"
    );
    for (k, &p) in orbs.iter().enumerate() {
        let dist = (eps_mf[k] - ef).abs();
        let inside = dist <= SPEC_WINDOW_HA;
        let (pd, hy, cd) = (q.pade[k], q.hybrid[k], q.contour[k]);
        let as_pade = hy.to_bits() == pd.to_bits();
        let as_cd = hy.to_bits() == cd.to_bits();
        assert!(
            as_pade || as_cd,
            "{ctx}: MO {p}: hybrid {hy:.10} is neither the Pade {pd:.10} nor the contour {cd:.10}"
        );
        assert!(
            inside || as_cd,
            "{ctx}: MO {p} ({dist:.2} Ha from eps_F): hybrid did not use contour deformation"
        );
        let route = if as_pade && !as_cd { "pade" } else { "contour" };
        let top = &roots[k][0];
        let (root, z) = (top[0].as_f64().unwrap(), top[1].as_f64().unwrap());
        eprintln!(
            "{ctx}: {p:3} {dist:7.3}  {pd:16.10}  {hy:16.10}  {cd:16.10}  {root:14.10} (Z {z:.2})  \
             {route}  default moved {:+.2e}",
            cd - pd
        );
        if z <= 0.5 {
            eprintln!("{ctx}: MO {p} has no root of weight > 1/2 (top Z {z:.3}); not compared");
            continue;
        }
        let (dc, dp) = (cd - root, pd - root);
        assert!(
            dc.abs() < tol,
            "{ctx}: MO {p}: contour QP {cd:.10} misses the exact real-axis root {root:.10} by \
             {dc:.2e} Ha (> {tol:.1e})"
        );
        wc = wc.max(dc.abs());
        if inside {
            wp_in = wp_in.max(dp.abs());
        } else {
            wp_out = wp_out.max(dp.abs());
        }
        n += 1;
    }
    assert!(n > 0, "{ctx}: no state compared");
    eprintln!(
        "{ctx}: {n} states: worst contour |d| {wc:.3e} Ha; Pade |d| inside {SPEC_WINDOW_HA} Ha \
         {wp_in:.3e}, outside {wp_out:.3e}"
    );
    (wc, wp_in, wp_out)
}

/// Mid-gap ε_F of an orbital-energy list with `n_occ` occupied.
fn mid_gap(eps: &[f64], n_occ: usize) -> f64 {
    0.5 * (eps[n_occ - 1] + eps[n_occ])
}

/// One closed-shell block (`g0w0_hf` or `g0w0_pbe`), all three
/// continuations. Returns (worst contour, worst Padé inside, worst Padé
/// outside) |d| to the exact roots.
fn contour_roots_closed(
    sys: &Sys,
    scf: &ScfResult,
    block: &str,
    vxc: Option<&ndarray::Array1<f64>>,
    tol: f64,
) -> (f64, f64, f64) {
    let ctx = format!("{} {block}", sys.label);
    let orbs = vec_usize(&sys.r, &format!("/{block}/orbs"), &ctx);
    let qp = window(&orbs, &ctx);
    let run = |cont| run_closed_cont(sys, scf, (GwMethod::G0W0, cont), qp.clone(), N_QUAD, 0, vxc);
    let (c, pd, hy) = (
        run(QpContinuation::default()),
        run(QpContinuation::Pade),
        run(QpContinuation::Hybrid),
    );
    // The contour run satisfies its own QP equation.
    for (k, &p) in orbs.iter().enumerate() {
        let shift = vxc.map(|v| c.sigma_x[k] - v[p]).unwrap_or(0.0);
        let resid = c.eps_qp[k] - c.eps_mf[k] - shift - c.sigma_c[k];
        assert!(
            resid.abs() < TOL_RESID,
            "{ctx} contour: QP residual {resid:.2e} Ha at MO {p}"
        );
    }
    let n_occ = (sys.mol.nelec() as usize) / 2;
    check_real_axis_roots(
        &ctx,
        (&sys.r, &format!("/{block}/exact")),
        &orbs,
        (c.eps_mf.as_slice().unwrap(), mid_gap(scf.eps_r(), n_occ)),
        Conts {
            pade: pd.eps_qp.as_slice().unwrap(),
            hybrid: hy.eps_qp.as_slice().unwrap(),
            contour: c.eps_qp.as_slice().unwrap(),
        },
        tol,
    )
}

#[test]
#[ignore = "validation: G0W0 contour"]
fn g0w0_hf_contour_vs_exact_real_axis_roots() {
    for system in ["h2o", "nh3", "n2"] {
        for basis_name in CLOSED_BASES {
            let sys = load_system(system, &format!("{system}.xyz"), basis_name, false);
            let scf = rhf(&sys, TOL_E_SCF);
            contour_roots_closed(&sys, &scf, "g0w0_hf", None, TOL_QP);
        }
    }
    for system in ["i2", "xe", "ag2"] {
        let sys = load_system(system, &format!("ecp/{system}.xyz"), ECP_BASIS, true);
        let scf = rhf(&sys, TOL_E_SCF_ECP);
        contour_roots_closed(&sys, &scf, "g0w0_hf", None, TOL_QP_ECP);
    }
}

#[test]
#[ignore = "validation: G0W0 contour"]
fn g0w0_pbe_contour_vs_exact_real_axis_roots() {
    for (system, basis_name) in [
        ("h2o", "cc-pvdz"),
        ("h2o", "aug-cc-pvdz"),
        ("n2", "cc-pvdz"),
    ] {
        let sys = load_system(system, &format!("{system}.xyz"), basis_name, false);
        let scf = solve_rhf(
            &sys.ctx,
            &sys.mol,
            &sys.obs,
            Operator::coulomb(),
            &sys.bounds,
            &pbe_config(),
        )
        .unwrap_or_else(|e| panic!("{}: RKS failed: {e:?}", sys.label));
        assert!(scf.converged, "{}: RKS did not converge", sys.label);
        let (vxc, _) = vxc_diagonal_mo(&sys.mol, &sys.obs_bs, "pbe", &scf)
            .unwrap_or_else(|e| panic!("{}: vxc_diagonal_mo: {e:?}", sys.label));
        let (wc, wp_in, wp_out) =
            contour_roots_closed(&sys, &scf, "g0w0_pbe", Some(&vxc), TOL_QP_PBE);
        // Control: at a KS start the Padé continuation of the same Σc misses
        // the real-axis roots by far more than the bar (H2O/cc-pVDZ), so this
        // comparison resolves what contour removes.
        if (system, basis_name) == ("h2o", "cc-pvdz") {
            let wp = wp_in.max(wp_out);
            assert!(
                wp > MUST_MISS_FACTOR * TOL_QP_PBE && wc < TOL_QP_PBE,
                "{}: Padé worst {wp:.2e} / contour worst {wc:.2e}: the control does not \
                 resolve the continuation error",
                sys.label
            );
        }
    }
}

#[test]
#[ignore = "validation: U-G0W0 contour"]
fn u_g0w0_uks_pbe_contour_vs_exact_real_axis_roots() {
    for system in ["oh", "ch3", "nh2"] {
        let sys = load_system(system, &format!("{system}.xyz"), "cc-pvdz", false);
        let scf = uks_pbe(&sys);
        let orbs = vec_usize(&sys.r, "/u_g0w0_uks_pbe/orbs", &sys.label);
        let (c, _, _) = u_gw_at_uks_with(
            &sys,
            &scf,
            &orbs,
            (GwMethod::G0W0, QpContinuation::default()),
            0,
        );
        let (pd, _, _) =
            u_gw_at_uks_with(&sys, &scf, &orbs, (GwMethod::G0W0, QpContinuation::Pade), 0);
        let (hy, _, _) = u_gw_at_uks_with(
            &sys,
            &scf,
            &orbs,
            (GwMethod::G0W0, QpContinuation::Hybrid),
            0,
        );
        let nelec = sys.mol.nelec() as usize;
        let n_a = (nelec + sys.mol.multiplicity - 1) / 2;
        let n_b = nelec - n_a;
        let eps_b = scf.eps_beta.as_ref().expect("UKS result is unrestricted");
        for (spin, ec, ep, eh, mf, ef) in [
            (
                "alpha",
                &c.eps_qp_a,
                &pd.eps_qp_a,
                &hy.eps_qp_a,
                &c.eps_mf_a,
                mid_gap(&scf.eps_alpha, n_a),
            ),
            (
                "beta",
                &c.eps_qp_b,
                &pd.eps_qp_b,
                &hy.eps_qp_b,
                &c.eps_mf_b,
                mid_gap(eps_b, n_b),
            ),
        ] {
            check_real_axis_roots(
                &format!("{} U-G0W0@UKS {spin}", sys.label),
                (&sys.r, &format!("/u_g0w0_uks_pbe/{spin}/exact")),
                &orbs,
                (mf.as_slice().unwrap(), ef),
                Conts {
                    pade: ep.as_slice().unwrap(),
                    hybrid: eh.as_slice().unwrap(),
                    contour: ec.as_slice().unwrap(),
                },
                TOL_QP_UKS,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// COHSEX, evGW₀, evGW
// ---------------------------------------------------------------------------

fn cohsex_case(system: &str) {
    let sys = load_system(system, &format!("{system}.xyz"), "cc-pvdz", false);
    let scf = rhf(&sys, TOL_E_SCF);
    let orbs = vec_usize(&sys.r, "/cohsex_hf/orbs", &sys.label);
    let res = run_closed(
        &sys,
        &scf,
        GwMethod::Cohsex,
        window(&orbs, &sys.label),
        N_QUAD,
        0,
        None,
    );
    let ctx = format!("{} COHSEX", sys.label);
    // COHSEX's "sigma_c" is ΔΣ_SEX + Σ_COH (cohsex.rs).
    let dsex = vec_f64(&sys.r, "/cohsex_hf/delta_sigma_sex", &ctx);
    let coh = vec_f64(&sys.r, "/cohsex_hf/sigma_coh", &ctx);
    let sc_ref: Vec<f64> = dsex.iter().zip(&coh).map(|(a, b)| a + b).collect();
    check_vec(
        &ctx,
        "dSEX+COH",
        &orbs,
        res.sigma_c.as_slice().unwrap(),
        &sc_ref,
        TOL_COHSEX,
    );
    check_vec(
        &ctx,
        "eps_qp",
        &orbs,
        res.eps_qp.as_slice().unwrap(),
        &vec_f64(&sys.r, "/cohsex_hf/eps_qp", &ctx),
        TOL_COHSEX,
    );
    assert_misses(
        &ctx,
        "COHSEX vs the G0W0 reference",
        res.eps_qp.as_slice().unwrap(),
        &vec_f64(&sys.r, "/g0w0_hf/eps_qp", &ctx),
        TOL_COHSEX,
        MUST_MISS_FACTOR,
    );
}

#[test]
#[ignore = "validation: COHSEX/evGW0/evGW"]
fn cohsex_hf_h2o_n2_vs_numpy() {
    cohsex_case("h2o");
    cohsex_case("n2");
}

/// COHSEX@PBE: the same closed form on the `g0w0_pbe` RKS orbitals plus the
/// static KS shift Σx − v_xc (`cohsex_pbe` block). The headline compares
/// ε_qp; the anchors before it pin the pieces (E_RKS, v_xc, Σx(DF), Σc), so a
/// miss names the term. The control re-runs ferric WITHOUT `vxc_diag` (the
/// shift dropped, i.e. the pre-fix closed-shell COHSEX): it must reproduce the
/// unshifted numpy value and MISS the shifted reference.
fn cohsex_ks_case(system: &str) {
    let sys = load_system(system, &format!("{system}.xyz"), "cc-pvdz", false);
    let ctx = format!("{} COHSEX@PBE", sys.label);
    let (scf, vxc) = rks_pbe(&sys, "cohsex_pbe", &ctx);
    let orbs = vec_usize(&sys.r, "/cohsex_pbe/orbs", &ctx);
    let res = run_closed(
        &sys,
        &scf,
        GwMethod::Cohsex,
        window(&orbs, &ctx),
        N_QUAD,
        0,
        Some(&vxc),
    );
    assert_eq!(res.mo_indices, orbs, "{ctx}: QP window");
    check_vec(
        &ctx,
        "eps_mf",
        &orbs,
        res.eps_mf.as_slice().unwrap(),
        &vec_f64(&sys.r, "/cohsex_pbe/eps_mf", &ctx),
        TOL_EPS_MF,
    );
    check_vec(
        &ctx,
        "sigma_x(DF)",
        &orbs,
        res.sigma_x.as_slice().unwrap(),
        &vec_f64(&sys.r, "/cohsex_pbe/sigma_x_df", &ctx),
        TOL_SX,
    );
    let dsex = vec_f64(&sys.r, "/cohsex_pbe/delta_sigma_sex", &ctx);
    let coh = vec_f64(&sys.r, "/cohsex_pbe/sigma_coh", &ctx);
    let sc_ref: Vec<f64> = dsex.iter().zip(&coh).map(|(a, b)| a + b).collect();
    check_vec(
        &ctx,
        "dSEX+COH",
        &orbs,
        res.sigma_c.as_slice().unwrap(),
        &sc_ref,
        TOL_COHSEX_KS,
    );
    let want = vec_f64(&sys.r, "/cohsex_pbe/eps_qp", &ctx);
    let worst = check_vec(
        &ctx,
        "eps_qp",
        &orbs,
        res.eps_qp.as_slice().unwrap(),
        &want,
        TOL_COHSEX_KS,
    );
    eprintln!(
        "{ctx}: worst |d| {worst:.3e} Ha ({:.4} meV)",
        worst * HA_TO_EV * 1e3
    );
    // Record the size of the shift on HOMO and LUMO.
    let nocc = (sys.mol.nelec() as usize) / 2;
    for (name, p) in [("HOMO", nocc - 1), ("LUMO", nocc)] {
        let k = orbs
            .iter()
            .position(|&q| q == p)
            .expect("frontier MO in window");
        eprintln!(
            "{ctx}: {name} (MO {p}) Σx − v_xc = {:+.6} Ha = {:+.4} eV",
            res.sigma_x[k] - vxc[p],
            (res.sigma_x[k] - vxc[p]) * HA_TO_EV
        );
    }
    // Negative control: the shift dropped (vxc_diag = None, the pre-fix
    // closed-shell COHSEX) reproduces the UNshifted numpy value and misses the
    // shifted reference.
    let dropped = run_closed(
        &sys,
        &scf,
        GwMethod::Cohsex,
        window(&orbs, &ctx),
        N_QUAD,
        0,
        None,
    );
    check_vec(
        &ctx,
        "eps_qp, shift dropped",
        &orbs,
        dropped.eps_qp.as_slice().unwrap(),
        &vec_f64(&sys.r, "/cohsex_pbe/eps_qp_no_shift", &ctx),
        TOL_COHSEX_KS,
    );
    assert_misses(
        &ctx,
        "shift dropped vs the COHSEX@PBE reference",
        dropped.eps_qp.as_slice().unwrap(),
        &want,
        TOL_COHSEX_KS,
        MUST_MISS_FACTOR,
    );
    // Control: the starting point matters — @PBE misses the @HF reference.
    assert_misses(
        &ctx,
        "@PBE vs the COHSEX@HF reference",
        res.eps_qp.as_slice().unwrap(),
        &vec_f64(&sys.r, "/cohsex_hf/eps_qp", &ctx),
        TOL_COHSEX_KS,
        MUST_MISS_FACTOR,
    );
}

#[test]
#[ignore = "validation: COHSEX/evGW0/evGW"]
fn cohsex_pbe_h2o_n2_vs_numpy() {
    cohsex_ks_case("h2o");
    cohsex_ks_case("n2");
}

#[test]
#[ignore = "validation: COHSEX/evGW0/evGW"]
fn evgw0_evgw_hf_h2o_vs_iterated_pyscf() {
    let sys = load_system("h2o", "h2o.xyz", "cc-pvdz", false);
    let scf = rhf(&sys, TOL_E_SCF);
    let mut got = Vec::new();
    for (method, block) in [(GwMethod::EvGw0, "evgw0_hf"), (GwMethod::EvGw, "evgw_hf")] {
        let ctx = format!("{} {block}", sys.label);
        let orbs = vec_usize(&sys.r, &format!("/{block}/orbs"), &ctx);
        let res = run_closed(&sys, &scf, method, window(&orbs, &ctx), N_QUAD, 0, None);
        eprintln!(
            "{ctx}: ferric {} outer iterations (reference {})",
            res.n_ev_iter, sys.r[block]["iterations"]
        );
        check_vec(
            &ctx,
            "eps_mf",
            &orbs,
            res.eps_mf.as_slice().unwrap(),
            &vec_f64(&sys.r, &format!("/{block}/eps_mf"), &ctx),
            TOL_EPS_MF,
        );
        check_vec(
            &ctx,
            "eps_qp",
            &orbs,
            res.eps_qp.as_slice().unwrap(),
            &vec_f64(&sys.r, &format!("/{block}/eps_qp"), &ctx),
            TOL_EV,
        );
        got.push(res.eps_qp.to_vec());
    }
    let ctx = &sys.label;
    // Controls: evGW₀ is not G0W0 (G really iterated) and not evGW (W really
    // frozen); evGW is not evGW₀ (W really rebuilt).
    assert_misses(
        ctx,
        "evGW0 vs the G0W0 reference",
        &got[0],
        &vec_f64(&sys.r, "/g0w0_hf/eps_qp", ctx),
        TOL_EV,
        MUST_MISS_FACTOR,
    );
    assert_misses(
        ctx,
        "evGW0 vs the evGW reference",
        &got[0],
        &vec_f64(&sys.r, "/evgw_hf/eps_qp", ctx),
        TOL_EV,
        MUST_MISS_FACTOR,
    );
    assert_misses(
        ctx,
        "evGW vs the evGW0 reference",
        &got[1],
        &vec_f64(&sys.r, "/evgw0_hf/eps_qp", ctx),
        TOL_EV,
        MUST_MISS_FACTOR,
    );
}
