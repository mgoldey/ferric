//! Analytic nuclear forces of the k-point closed-shell KS-DFT energy
//! ([`crate::kdft::solve_krks`]) for LDA, GGA, meta-GGA (SCAN, r2SCAN)
//! and GLOBAL HYBRID functionals (exact-exchange fraction `a`,
//! `0 ≤ a ≤ 1`), dense-AFT and RS-GDF J/K, and range-separated hybrids on
//! dense-AFT J/K.
//!
//! # Energy (per cell; [`crate::kdft`] conventions)
//!
//! ```text
//! E = (1/N_k) Σ_k Re tr[(h(k) + ½ J(k) − (a/4) K(k)) D(k)] + E_xc^rem[D] + E_nn
//! E_xc = Σ_g w_g ε(ρ_g, σ_g),     ρ_g   = (1/N_k) Σ_k Σ_μν D(k)_μν φ^k_μ(r_g) φ^k_ν(r_g)*
//!                                 ∇ρ_g  = (1/N_k) Σ_k 2 Re Σ_μν D(k)_μν ∇φ^k_μ φ^k_ν*
//! φ^k_μ(r) = Σ_L e^{ik·L} χ_μ(r − R_A − L)        (μ on atom A)
//! ```
//!
//! `ε = ρ ε_xc`, `σ = |∇ρ|²`, `V_xc(k)_μν = ∂E_xc/∂D(k)_νμ`-equivalent as in
//! [`crate::kdft::KPeriodicXc`]. `E_xc^rem` is libxc's functional for the
//! hybrid's SEMILOCAL REMAINDER (PBE0: `0.75 E_x^PBE + E_c^PBE`); the force
//! resolves the same [`XcDef`] as the energy, so `V_xc` is the remainder's
//! potential and the Fock guard refuses any other functional.
//!
//! # Global hybrids: the exchange fraction `a`
//!
//! `K(k)` is the energy's injected exchange, Madelung shift included
//! (`K = K_AFT + v_M S D S`, `v_M` the mesh constant for `exxdiv = ewald`, 0
//! for `none`); [`crate::kscf::solve_krks_injected`] scales the whole of it by
//! `a`. At fixed `D` the nuclear derivative is therefore the HF derivative
//! with the exchange-bearing pieces multiplied by `a` and the Coulomb pieces
//! untouched (`assemble(.., exch_scale = a)`):
//!
//! * the dense-AFT K derivative walks: the exchange coefficients `c_s → a c_s`
//!   (`J` keeps its coefficient);
//! * the RS-GDF fit, shared by `J` and `K`: its gradient is bilinear in the
//!   fitted objects and the density terms. `J` enters through the total
//!   density (`ρ_P = Σ_k D_k·B_P`, `crate::rsgdf::kpoint::kderiv`'s
//!   `coulomb_q0`), `K` through `Σ_s c_s D_s(k') J3^H D_s(k)` in `H(q)` and
//!   `Z`. Only the `c_s` multiply: `a` scales the exchange part of `H` (so of
//!   the metric weight `Wm = U (Lo ∘ U^H H U) U^H`) and of `Z` (so of the
//!   fitted 3-centre weights, the SR bins and the LR line), never the
//!   Coulomb `ρ ρ^H` / `c` pieces, never the Löwdin metric `f(J2)` itself
//!   (it depends on the fit, not on `a`). The fit is the SAME for every `a`
//!   (it does not know `a`), so the lindep cut and the rebuild check are
//!   `a`-independent;
//! * the Madelung M-term `−v_M Σ_s D_s S D_s` in the overlap weight, from the
//!   energy's `−(a v_M/2)(1/N_k) Σ_s Σ_k tr[D_s S D_s S]`: `v_M → a v_M`;
//! * the energy-weighted Pulay term `W = Σ_s D_s F_s D_s`, `F = h + J −
//!   (a/2) K + V_xc^rem` (K with the shift).
//!
//! The force at fixed `D` is AFFINE in `a` (checked in
//! `tests/pbc_kxcgrad_hybrid.rs`, residual ≤ 1e-15 dense, ≤ 1.3e-13 RS-GDF).
//! That check catches ONLY `a`-nonlinear defects (`a` applied twice); a `J`
//! scaled by `a`, an unscaled piece, a `2a` spin factor or an unscaled
//! Madelung are all still affine. What pins the scaling instead: the
//! `a = 1` HF anchor (blind to every `a`-scaling defect except a spin
//! factor), the Gamma hybrid gradient at 1×1×1 per part (dense AND RS-GDF,
//! `gamma_rks_gradient{,_rsgdf}`, which scale `J` and `K` independently), the
//! Gamma supercell identity on the non-TRIM 1×1×3 mesh (dense), central FD of
//! the energy, and the production-wired mutants of the test file.
//!
//! ## exxdiv
//!
//! At a FIXED density the force does not depend on `exxdiv`: the shift
//! `−(a v_M/2) S D S` in `F` enters the Pulay weight `D F D` as
//! `−(a v_M/2) D S D S D = −a v_M D S D` (using `D S D = 2 D` for the
//! idempotent closed-shell density), which cancels the M-term
//! `−a v_M D S D` exactly, as for HF (`kpoint_rhf_gradient` is
//! exxdiv-independent). The SCFs run with `none` and `ewald` reached the same
//! density here and gave the same force (2e-15 dense, 3e-13 RS-GDF), each
//! equal to the FD of its OWN energy. That the DENSITIES coincide is not
//! guaranteed in general: the shift moves occupied levels down by `a v_M`
//! only, so with aufbau across k the two fixed points coincide when the gap
//! exceeds `a v_M`; a small-gap cell can converge to different densities,
//! and each force is still the exact derivative of its own energy.
//!
//! The force still needs the SCF's `exxdiv` to REBUILD `K` for the Fock guard
//! ([`KRksGradConfig::exxdiv`]; required for a hybrid, ignored for a pure
//! functional). Unlike the HF force's guard (which fits the `S D S` group out
//! and accepts any exxdiv), this guard demands an exact match, so a wrong
//! exxdiv is a refusal, not a silent pass.
//!
//! # Range-separated hybrids
//!
//! A CAM functional (HSE06, CAM-B3LYP force-tested; wB97X accepted, not
//! exercised by a force test) puts its exchange fractions
//! INSIDE the dense-AFT exchange kernel ([`crate::rsh`]):
//! `v(K) = 4π/K² f(K)`, `f(K) = c_sr + (c_lr − c_sr) e^{−K²/4ω²}`, and the
//! `exxdiv = ewald` shift is the mixed constant `c_sr v_M + (c_lr − c_sr)
//! v_M^{LR}(ω)`; the SCF scales that K by 1. `f` depends on `|K|` only, not
//! on the atoms (the cell is fixed), so the nuclear derivative is the
//! global-hybrid one with `a = 1`, the exchange walks weighted by `f(K)`
//! (`J` keeps the bare kernel) and the M-term carrying the SCF's mixed
//! constant (the same cancellation as above makes the force independent of
//! it). The semilocal remainder is libxc's for the CAM functional, as in the
//! energy. On RS-GDF J/K (`KRsGdf::build_rsh`) the closed-shell assembly
//! takes the plain fit's exchange pieces scaled by `c_sr` plus the attenuated
//! fit's derivative scaled by `c_lr − c_sr` ([`crate::kgrad`] scope).
//! Covered: closed shell on dense AFT and RS-GDF (the stress likewise,
//! [`crate::kxcstress`]) and the open-shell UKS and ROKS forces
//! ([`crate::kuxcgrad::kpoint_uks_gradient`],
//! [`crate::kuxcgrad::kpoint_roks_gradient`], `K_σ = K[D_σ]` per spin with the
//! same kernel and constant) and stresses ([`crate::kuxcstress`]) on dense
//! AFT and RS-GDF.
//!
//! # What is new relative to the k-point HF force ([`crate::kgrad`])
//!
//! For `a = 0` the whole HF derivative is reused with the exchange absent
//! (the K walks, the fitted-exchange weights and the M-term vanish; the
//! Coulomb parts are unchanged), and the energy-weighted Pulay term is built
//! from the Fock matrix INCLUDING `V_xc(k)`. The only new derivative terms
//! are those of `E_xc` at fixed density matrix (identical for hybrids, with
//! the remainder functional):
//!
//! ```text
//! dE_xc/dR_{A,j} =  X1 (AO motion)  +  X3 (grid-point motion)  +  X4 (weight response)
//! ```
//!
//! # X1: AO derivative at fixed grid
//!
//! Bloch phases `e^{ik·L}` do not depend on the atoms, so an atom moves only
//! the shell centre inside each image: `∂φ^k_μ/∂R_{A,j} = −∂_jφ^k_μ` for
//! `μ ∈ A`, with `∂_jφ^k_μ = Σ_L e^{ik·L} ∂_jχ_μ(r − R_A − L)` (at FIXED
//! fractional `k` the phases are also strain/displacement invariant). With
//! `p^k_μ = Σ_ν D(k)_μν φ^k_ν*` and `m^{k,i}_μ = Σ_ν D(k)_μν (∂_iφ^k_ν)*`
//! (Hermitian `D`, so the `ν ∈ A` terms are the complex conjugates of the
//! `μ ∈ A` ones):
//!
//! ```text
//! dρ/dR_{A,j}     = −(2/N_k) Σ_k Re Σ_{μ∈A} ∂_jφ^k_μ p^k_μ
//! d∇_iρ/dR_{A,j}  = −(2/N_k) Σ_k Re Σ_{μ∈A} [∂_i∂_jφ^k_μ p^k_μ + ∂_jφ^k_μ m^{k,i}_μ]
//! a_{g,A,j} = w_g [ v_ρ dρ/dR_{A,j} + Σ_i c_i d∇_iρ/dR_{A,j} ],   c = 2 v_σ ∇ρ
//! ```
//!
//! It is the Gamma term of [`crate::grad`] with the Bloch AOs complex, `Re`
//! taken after the contraction and a `1/N_k`; GGA needs the AO Hessian
//! (`∂_i∂_jφ`), which is NOT cached (the energy cache holds `φ, ∇φ`), so it is
//! recomputed chunk by chunk (`LatticeAoHess::eval_bloch`) with
//! all k inside the chunk. The kernel gates (`ρ` above the functional's `DensityFloor`) are the
//! energy's.
//!
//! # Meta-GGA: the tau term
//!
//! The energy's kinetic-energy density ([`crate::kdft`]) is
//!
//! ```text
//! τ_g = (1/N_k) Σ_k ½ Σ_i Re Σ_μν D(k)_μν ∂_iφ^k_μ (∂_iφ^k_ν)*,      E_xc = Σ_g w_g ε(ρ_g, σ_g, τ_g)
//! V^τ(k)_μν = Σ_g ½ w_g v_τ(g) Σ_i (∂_iφ^k_μ)* ∂_iφ^k_ν              (added to V_xc(k))
//! ```
//!
//! with `v_τ = ∂ε/∂τ` from libxc (gated like the other kernel pieces by
//! `ρ` above the `DensityFloor`). The force reuses everything above unchanged
//! (`ρ`/`σ` terms, X3, X4, the Fock guard with `V_xc` now including `V^τ`) and
//! adds one AO-derivative term. An atom move shifts `φ_μ → φ_μ(r − R_A)` for
//! `μ ∈ A`, hence `∂_iφ_μ` moves by `−∂_j∂_iφ_μ` (the AO Hessian, already
//! evaluated for GGA; no third derivatives). With
//! `m^{k,i}_μ = Σ_ν D(k)_μν (∂_iφ^k_ν)*` the `μ ∈ A` and `ν ∈ A` variations of
//! the double sum are complex conjugates (Hermitian `D`), so
//!
//! ```text
//! dτ/dR_{A,j} = (1/N_k) · ½ · 2 Re Σ_{μ∈A,i} (−∂_j∂_iφ^k_μ) m^{k,i}_μ
//!             = −(1/N_k) Σ_k Re Σ_{μ∈A,i} ∂_j∂_iφ^k_μ m^{k,i}_μ        (the ½ cancels the doubling)
//! a^τ_{g,A,j} = w_g v_τ(g) dτ/dR_{A,j}
//! ```
//!
//! i.e. the density-like prefactor `−2` of the `ρ` term becomes `−1`
//! (`TauDoubled` re-adds the `½` and doubles the term). `a^τ` joins `a` in
//! X1; the point-motion term X3 subtracts `Σ_A a` over ALL parts of the
//! integrand, tau included, which is the molecular `tau_spatial_grad`
//! (grid-point response of τ) by translation invariance, so no separate
//! `∂τ/∂r` evaluation exists here; X4 is `ε_g dw_g/dR` with `ε = ρ ε_xc`
//! evaluated with τ, unchanged. The GGA `σ` contraction is independent of the
//! tau term (both use `m^i`; the force keeps them as separate sums).
//!
//! The Gamma-point meta-GGA force and stress are THIS code on the 1x1x1 mesh
//! ([`crate::gamma_mgga`]), so they are not an independent oracle; the force
//! anchors are the fixed-`D` central difference of the XC energy (no SCF
//! noise), FD of the SCF energy, and the explicit supercell identity on a
//! non-TRIM mesh (`tests/pbc_kxcgrad_mgga.rs`).
//! SCAN, r2SCAN and TPSS are validated end to end for the closed shell
//! (TPSS: FD of the TPSS SCF energy and the 1x1x1 = Gamma-route anchor, plus
//! the fixed-`D` finite difference on its raw components `MGGA_X_TPSS` /
//! `MGGA_C_TPSS`) and, since #492, for the k-point UKS and ROKS on either J/K
//! (`tests/pbc_kopen_tpss.rs`, `tests/validation_pbc_kopen_derivs.rs`) and,
//! routed through the 1x1x1 mesh, for the Gamma-point UKS / ROKS TPSS (dense-AFT
//! J: `tests/pbc_gamma_open_mgga_derivs.rs`) and the Gamma RKS TPSS on the
//! RS-GDF J (`tests/pbc_gamma_mgga_rsgdf_derivs.rs`). Hybrid
//! meta-GGAs: the global hybrids SCAN0 and TPSSh (issues #492, #731) compose the
//! tau terms with the unchanged `a * K` derivative of a global hybrid (`F = h +
//! J - (a/2) K + V_xc`, the Fock guard as for PBE0), closed shell on either J/K,
//! anchored by FD of the SCF energy and of the strained SCF energy (dense-AFT:
//! `tests/pbc_kxcgrad_mgga_hybrid.rs`; RS-GDF, with the K-derivative and tau
//! mutants: `tests/pbc_kxcgrad_mgga_hybrid_rsgdf.rs`,
//! `tests/pbc_kxcstress_mgga_hybrid_rsgdf.rs`; Gamma through [`crate::gamma_mgga`],
//! `tests/pbc_gamma_mgga_hybrid_derivs.rs`,
//! `tests/pbc_gamma_mgga_hybrid_rsgdf_derivs.rs`). The range-separated
//! meta-GGA LC-TMLYP composes the same tau terms with the attenuated exchange
//! derivative, closed shell on either J/K (`tests/pbc_krsh_mgga_derivs.rs`,
//! `tests/pbc_gamma_rsh_mgga_derivs.rs`, #731). The open-shell hybrid
//! derivatives, and every other hybrid meta-GGA (M06-2X, r2SCAN0: closed-shell
//! ENERGIES only, [`is_validated_hybrid_mgga_energy_only`]), are refused
//! ([`check_deriv_functional`]).
//!
//! Limits of the checks. The H2 fixtures have `α ≈ 0` (single-orbital
//! regions) and never reach SCAN's `α ≈ 1` switching region. The null-tau hook
//! multiplies every tau term by `v_τ = 0`, so it checks plumbing only. The k
//! SCF has no virtual level shift (the molecular code applies 0.5 to
//! meta-GGAs automatically), so SCAN on a real solid may not converge; the
//! force then refuses the unconverged result with a typed error.
//!
//! # X3, X4: the atom-centred grid
//!
//! A grid point is rigidly attached to its home atom `H`: it moves with it.
//! Holding `D` fixed, the integrand at a moving point changes by the point
//! motion, which is exactly minus the sum of the AO-motion terms over all atoms
//! (translating atoms and point together leaves `φ(r)` unchanged):
//!
//! ```text
//! X3:  dE/dR_{H(g),j} −= Σ_A a_{g,A,j}
//! X4:  dE/dR_{A,j}    += Σ_g ε_g · d w_g/dR_{A,j}        (SSF partition response,
//!                         [`crate::dft::build_response_grid`], k-INDEPENDENT)
//! ```
//!
//! The grid, its weights and `dw/dR` do not depend on `k` at all, so X4 uses
//! the Gamma `build_response_grid` verbatim (`ε_g = ρ_g ε_xc,g` from the k
//! density) and X3 is the Gamma recipe re-implemented here on complex AOs. On a
//! uniform grid ([`crate::dft::PeriodicGrid::uniform`]) the points are fixed in
//! space and the weights are constants: X3 and X4 are absent by construction
//! (and must be: an XC force that kept them would be wrong), only X1 remains.
//!
//! # Fock guard
//!
//! The Pulay term needs `F(k) = h + J − (a/2) K + V_xc`. The entry rebuilds it
//! from the density and compares with the SCF's stored (non-extrapolated)
//! Fock against [`crate::kgrad::FOCK_CONSISTENCY_BAR`], with NO Madelung-shift
//! allowance (the shift is rebuilt from [`KRksGradConfig::exxdiv`]). A result
//! from another functional (other `a` or other remainder), grid, J/K route or
//! `exxdiv` does not match (measured 3.9e-2 .. 6.2e-1 against the 1e-8 bar).
//!
//! # Memory
//!
//! The Bloch AO cache of the energy is `npts·nbf·N_k·16 B` per plane and is
//! never retained here. The derivative pass holds, per concurrently live
//! chunk, `13·nbf·N_k·chunk` complex values (`φ`, `∇φ`, `∇∇φ` for every k) plus
//! six `nbf·chunk` complex work planes (`D·conj(φ)` and its gradient
//! counterparts) and a partial `V_xc` (`2 N_k nbf²`); the chunk
//! shrinks with `N_k·nbf`, the number of concurrent chunks shrinks with the
//! remaining budget, and the pass is pre-flighted on a `crate::budget::Ledger`
//! (a typed error when not even one chunk fits). The `ResponseGrid` weight
//! derivatives (`npts·natoms·24 B`) are reserved too; the transient of the XC
//! pass is released before the HF assembly reserves its own arrays. A
//! meta-GGA adds NOTHING to that per-chunk charge: its Hessian moments
//! `m^{k,i}` are the GGA work planes already counted (the Hessian `∇∇φ` is
//! among the 13 planes) and the tau part of `a` is accumulated into the same
//! `a[g, A, j]` plane as the other terms. Only the `TauNoPoint` test mutant
//! keeps a separate `np·natoms·3` real tau plane (and charges it).
//!
//! # Scope
//!
//! LDA, GGA, meta-GGA and global hybrids (`0 ≤ a ≤ 1`: PBE0, B3LYP; dense AFT,
//! unsplit RS-GDF, and range-split RS-GDF for the non-meta functionals and the
//! pure SCAN / r2SCAN / TPSS; a hybrid meta-GGA on a range-split build is refused by
//! [`crate::rsgdf::split_gate::check_range_split_deriv`], which this entry runs
//! itself), and range-separated hybrids on dense-AFT and RS-GDF J/K (above).
//! VV10 and double hybrids are refused with typed errors;
//! the open-shell k-point KS (`solve_kuks`, `solve_kroks`) forces are in
//! [`crate::kuxcgrad`].
//!
//! A scalar periodic ECP needs nothing KS-specific: it is a one-electron term,
//! differentiated inside the HF assembly on the total density, and the Fock
//! guard rebuilds `F` from `hk.h ⊃ V_ECP`. The KS and ROHF forces and stress on
//! ECP cells are anchored against FD of the energy for every route
//! (`tests/validation_kks_ecp_derivs.rs`).
//!
//! # Cost and budget notes
//!
//! * `jk_build` computes a full `K` and discards it for a pure functional (an
//!   `O(N_k²)` waste on the dense AFT path); only `J` is used. For a hybrid the
//!   Fock-guard matrices `D, J, K, F, V_xc` (`5 · N_k n² · 16 B`) are resident
//!   next to the assembly's arrays and are charged to the ledger after the XC
//!   pass; the K derivative walks themselves are charged inside `assemble`
//!   (`(R + 4) n²` complex per pair-FT chunk column on the dense path, the
//!   fit's `Z`/`H` blocks on RS-GDF), exactly as for HF.
//! * The weight derivatives take `npts·natoms·24 B` (about 2 GB for 64 atoms at
//!   (75, 302)); they are reserved, so an oversize system is a typed error, not
//!   an out-of-memory kill.
//! * The resident J/K objects (dense kernels or `KRsGdf`) belong to the caller
//!   and are not charged by the force's ledger; wiring KS into the retained-state
//!   optimizer path will need a `solve_krks_keep` and charging them through the
//!   retained-state derivative budget.

use crate::budget::{bytes_of, Ledger};
use crate::dense_aft::ExxDiv;
use crate::dft::{
    build_response_grid, BlochAoHess, BlochPhase, LatticeAoHess, PeriodicDftError, PeriodicGrid,
    PeriodicGridConfig, DEFAULT_AO_THRESHOLD,
};
use crate::grad::ao_atoms;
use crate::hcore::kpoint::PeriodicHcoreK;
use crate::hcore::PeriodicHcoreConfig;
use crate::kgrad::{
    assemble, check_fock, check_inputs, check_inputs_rsh, jk_build, open_ledger, KGradConfig,
    KGradJk, KGradient, KSpins,
};
use crate::kpts::KPointMesh;
use crate::kscf::KScfResult;
use crate::lattice::Cell;
use crate::rsh::{resolve_periodic_functional_rsh, RshParams};
use ferric_core::FerricError;
use ferric_dft::density_on_grid::DensityGrid;
use ferric_dft::grid::GridPoint;
use ferric_dft::libxc::{FunctionalFamily, XcDef};
use ferric_dft::vxc::{above_density_floor, closed_kernel};
use ferric_integrals::basis_bridge::PreparedBasis;
use ndarray::{Array1, Array2, Array3, Axis};
use num_complex::Complex64 as C64;
use rayon::prelude::*;

/// Remedy text of the KS force's Fock guard.
///
/// Stricter than the HF force's guard on purpose: the HF guard fits the
/// `S D S` (Madelung-shift) group out of the comparison, so any `exxdiv`
/// passes; this one rebuilds `K` with [`KRksGradConfig::exxdiv`] and demands
/// an exact match, so the exxdiv given must be the one the SCF ran (a wrong
/// one is the commonest refusal of a hybrid force). A pure functional has no
/// `K`, so the setting is irrelevant there.
pub(crate) const KS_REMEDY: &str = "the functional, grid, AO threshold and J/K route must be the SCF's own (a different functional gives a different V_xc), and for a hybrid KRksGradConfig::exxdiv must be the exxdiv the SCF ran";

/// Upper bound on points per derivative chunk (the Gamma `XC_GRAD_CHUNK`).
pub(crate) const MAX_CHUNK: usize = 128;
/// Lower bound on points per derivative chunk.
pub(crate) const MIN_CHUNK: usize = 8;
/// Target bytes of AO planes per live chunk (shrinks the chunk with `N_k·nbf`).
pub(crate) const CHUNK_TARGET_BYTES: usize = 64 << 20;
/// Complex AO planes per k and point held by a chunk: `φ`, `∇φ` (3), `∇∇φ` (9).
pub(crate) const AO_PLANES: usize = 13;

/// The grid the energy integrated on, rebuilt for the derivative.
#[derive(Debug, Clone)]
pub enum KXcGrid {
    /// The atom-centred SSF grid of [`PeriodicGrid::build`] (point motion and
    /// weight response included). The SAME config the energy used.
    Atom(PeriodicGridConfig),
    /// [`PeriodicGrid::uniform`] with these mesh counts (points fixed in space,
    /// constant weights: no X3/X4 terms).
    Uniform([usize; 3]),
}

impl Default for KXcGrid {
    fn default() -> Self {
        Self::Atom(PeriodicGridConfig::default())
    }
}

/// Deliberate defects for the mutation tests (`tests/pbc_kxcgrad.rs`). Never
/// set in production.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KXcMutation {
    /// Drop the AO-motion term X1 (and with it X3, which is built from it).
    NoAo,
    /// Drop the grid-point motion X3.
    NoPointMotion,
    /// Drop the weight response X4.
    NoWeightDeriv,
    /// Drop the GGA part of the AO derivative (`c_i` terms).
    NoGga,
    /// Keep the GGA `∂_jφ m^i` term but drop the Hessian term `∂_i∂_jφ p`.
    NoHessian,
    /// Force-side AOs without the Bloch phase (the density keeps its own).
    NoPhase,
    /// Force-side AOs with `e^{−ik·L}` (identity on TRIM-only meshes).
    ConjPhase,
    /// `−1` instead of `−2` in the AO-derivative prefactor (a spin-factor slip).
    WrongFactor,
    /// Missing `1/N_k` in the AO-derivative term.
    NoInvNk,
    /// The Pulay term built from a Fock matrix WITHOUT `V_xc` (the guard is
    /// skipped for this defect: it would refuse it).
    PulayNoVxc,
    /// Hybrid: a WRONG semilocal part. The XC terms (X1/X3/X4) AND the `V_xc`
    /// in the Pulay Fock both use the pure parent (PBE for PBE0, BLYP for
    /// B3LYP; any other hybrid is an error) instead of the hybrid's
    /// remainder: the wrong-remainder defect ALONE. Only the Fock guard is
    /// skipped (it would refuse it); nothing else is dropped.
    WrongRemainder,
    /// The Fock guard skipped, nothing else changed (isolates the effect of
    /// the guard-skip used by `PulayNoVxc` / `WrongRemainder`; must be 0).
    GuardSkippedOnly,
    /// Meta-GGA: drop the tau AO-derivative term (and with it the tau part of
    /// the point-motion term X3, which is built from it).
    TauNoAo,
    /// Meta-GGA: the tau AO-derivative prefactor `−2` instead of `−1`
    /// (the `½` of `τ`'s definition re-added against the `μ↔ν` doubling).
    TauDoubled,
    /// Meta-GGA: keep the tau AO term but leave it out of the point-motion
    /// term X3 (the grid point moves with its home atom for every part of the
    /// integrand, tau included).
    TauNoPoint,
    /// Meta-GGA: `V^τ` missing from the Fock of the Pulay term, the Fock
    /// guard left ON (the guard must refuse it).
    TauNoVxc,
    /// Meta-GGA: as [`Self::TauNoVxc`] with the guard skipped, to measure what
    /// the defect does to the force.
    TauNoVxcUnguarded,
    /// NULL-TAU HOOK: take the meta-GGA code path (tau, `V^τ`, the tau force
    /// term) for a functional with no tau dependence (`v_τ ≡ 0`). Must
    /// reproduce the GGA force exactly.
    ForceTauPath,
}

/// Settings of [`kpoint_rks_gradient`].
#[derive(Debug, Clone)]
pub struct KRksGradConfig {
    /// The HF-part settings (budget, nucleus exponent, HF mutation).
    pub grad: KGradConfig,
    /// The grid of the energy.
    pub grid: KXcGrid,
    /// AO truncation of the energy ([`crate::dft::PeriodicXcConfig::ao_threshold`]).
    pub ao_threshold: f64,
    /// Cap on concurrently live derivative chunks (`None` = the thread count,
    /// further limited by the remaining budget). The result does not depend on it.
    pub max_live_chunks: Option<usize>,
    /// The exchange-divergence treatment of the SCF (`solve_krks`'s
    /// `krhf.exxdiv`). Needed only by a global hybrid (the exact exchange feels
    /// the Madelung shift, and the Fock guard rebuilds `K` with it); a pure
    /// functional ignores it. `None` with a hybrid is a typed error: the
    /// force cannot guess what the SCF ran.
    pub exxdiv: Option<ExxDiv>,
    /// TEST ONLY: a deliberate XC-force defect.
    #[doc(hidden)]
    pub mutation: Option<KXcMutation>,
}

impl Default for KRksGradConfig {
    fn default() -> Self {
        Self {
            grad: KGradConfig::default(),
            grid: KXcGrid::default(),
            ao_threshold: DEFAULT_AO_THRESHOLD,
            max_live_chunks: None,
            exxdiv: None,
            mutation: None,
        }
    }
}

/// Output of [`kpoint_rks_gradient`].
#[derive(Debug, Clone)]
pub struct KRksGradient {
    /// `dE/dR_A` per cell atom (`natoms × 3`, Hartree/Bohr per cell): HF part
    /// plus XC.
    pub grad: Array2<f64>,
    /// The k-point HF machinery's result with exchange fraction 0 (its `grad`
    /// is the non-XC part; per-term breakdown in `hf.parts`).
    pub hf: KGradient,
    /// XC AO-motion term X1 (before the point-motion X3 is subtracted).
    pub xc_ao: Array2<f64>,
    /// XC grid-point motion X3 (zero on a uniform grid).
    pub xc_point: Array2<f64>,
    /// XC weight response X4 (zero on a uniform grid).
    pub xc_weight: Array2<f64>,
    /// `E_xc` at the SCF density.
    pub e_xc: f64,
    /// `∫ρ` at the SCF density (the grid error against `N_e`).
    pub electrons_on_grid: f64,
    /// Grid points.
    pub n_grid_points: usize,
    /// Points per derivative chunk (shrinks with `N_k · nbf`).
    pub chunk_points: usize,
    /// Chunks evaluated concurrently (bounded by the remaining budget).
    pub live_chunks: usize,
}

/// What an XC response returns (internal: lets tests inject a null XC).
pub(crate) struct XcOut {
    pub(crate) e_xc: f64,
    pub(crate) electrons: f64,
    /// `V_xc(k)`, Hermitian.
    pub(crate) v: Vec<Array2<C64>>,
    pub(crate) ao: Array2<f64>,
    pub(crate) point: Array2<f64>,
    pub(crate) weight: Array2<f64>,
    pub(crate) npts: usize,
    pub(crate) chunk_points: usize,
    pub(crate) live_chunks: usize,
}

/// The XC energy functional's value, potential and fixed-`D` force terms.
pub(crate) trait KXcResponse {
    /// Everything the force needs from the XC energy at density `d`; `ledger`
    /// is the caller's budget (a transient clone is used inside).
    fn evaluate(&self, d: &[Array2<C64>], ledger: &Ledger) -> Result<XcOut, FerricError>;
}

/// The zero XC (`E_xc = 0`, `V_xc = 0`, no force): the exactness anchor
/// against the exchange-free HF machinery.
pub(crate) struct NullXc;

impl KXcResponse for NullXc {
    fn evaluate(&self, d: &[Array2<C64>], _ledger: &Ledger) -> Result<XcOut, FerricError> {
        let n = d[0].nrows();
        Ok(XcOut {
            e_xc: 0.0,
            electrons: 0.0,
            v: d.iter().map(|_| Array2::zeros((n, n))).collect(),
            ao: Array2::zeros((0, 3)),
            point: Array2::zeros((0, 3)),
            weight: Array2::zeros((0, 3)),
            npts: 0,
            chunk_points: 0,
            live_chunks: 0,
        })
    }
}

/// The real XC on the energy's grid.
struct GridXc<'a> {
    cell: &'a Cell,
    prep: &'a PreparedBasis,
    xc: XcDef,
    gga: bool,
    /// Meta-GGA: tau, `V^τ` and the tau force term are evaluated.
    mgga: bool,
    kpts: Vec<[f64; 3]>,
    aoat: Vec<usize>,
    grid: &'a KXcGrid,
    ao_threshold: f64,
    max_live_chunks: Option<usize>,
    mutation: Option<KXcMutation>,
}

/// `ρ`, `∇ρ`, `σ` of one chunk (the arithmetic of `KPeriodicXc::chunk_density`).
pub(crate) fn chunk_density(
    d: &[Array2<C64>],
    chi: &[Array2<C64>],
    dchi: &[Array3<C64>],
    gga: bool,
) -> DensityGrid {
    let nk = d.len();
    let nbf = d[0].nrows();
    let np = chi[0].ncols();
    let inv_nk = 1.0 / nk as f64;
    let mut rho = Array1::<f64>::zeros(np);
    let mut grad = Array2::<f64>::zeros((3, np));
    for k in 0..nk {
        let p = d[k].dot(&conj(&chi[k]));
        for g in 0..np {
            let mut r = C64::new(0.0, 0.0);
            for mu in 0..nbf {
                r += chi[k][(mu, g)] * p[(mu, g)];
            }
            rho[g] += inv_nk * r.re;
            if gga {
                for ax in 0..3 {
                    let mut gr = C64::new(0.0, 0.0);
                    for mu in 0..nbf {
                        gr += dchi[k][(ax, mu, g)] * p[(mu, g)];
                    }
                    grad[(ax, g)] += inv_nk * 2.0 * gr.re;
                }
            }
        }
    }
    let sigma = (0..np)
        .map(|g| grad[(0, g)].powi(2) + grad[(1, g)].powi(2) + grad[(2, g)].powi(2))
        .collect();
    DensityGrid { rho, grad, sigma }
}

/// `V_xc(k)` of one chunk from the Bloch AOs, the point weights, the gated
/// `v_ρ` (`vr`) and the gated GGA vector `c = 2 v_σ ∇ρ` (the arithmetic of
/// `KPeriodicXc::build`; shared by the force and the stress).
pub(crate) fn chunk_vxc(
    chi: &[Array2<C64>],
    dchi: &[Array3<C64>],
    w: &[f64],
    vr: &[f64],
    c: &Array2<f64>,
    gga: bool,
) -> Vec<Array2<C64>> {
    let nk = chi.len();
    let np = w.len();
    let a: Vec<f64> = (0..np).map(|g| w[g] * vr[g]).collect();
    let mut v: Vec<Array2<C64>> = Vec::with_capacity(nk);
    for k in 0..nk {
        let scale = |fac: &[f64]| {
            let mut m = conj(&chi[k]);
            for g in 0..np {
                m.column_mut(g).mapv_inplace(|z| z * fac[g]);
            }
            m
        };
        let mut vk = scale(&a).dot(&chi[k].t());
        if gga {
            for ax in 0..3 {
                let f: Vec<f64> = (0..np).map(|g| w[g] * c[(ax, g)]).collect();
                let d_ax = dchi[k].index_axis(Axis(0), ax);
                let m = scale(&f).dot(&d_ax.t());
                let mh = conj(&m).t().to_owned();
                vk += &m;
                vk += &mh;
            }
        }
        v.push(vk);
    }
    v
}

/// Kinetic-energy density of one chunk (the arithmetic of
/// `KPeriodicXc::chunk_tau`): `τ = (1/N_k) Σ_k ½ Σ_ax Re Σ_μν D(k)_μν ∂_axφ_μ (∂_axφ_ν)*`.
pub(crate) fn chunk_tau(d: &[Array2<C64>], dchi: &[Array3<C64>]) -> Array1<f64> {
    let nk = d.len();
    let nbf = d[0].nrows();
    let np = dchi[0].shape()[2];
    let w = 0.5 / nk as f64;
    let mut tau = Array1::<f64>::zeros(np);
    for k in 0..nk {
        for ax in 0..3 {
            let d_ax = dchi[k].index_axis(Axis(0), ax).to_owned();
            let p = d[k].dot(&conj(&d_ax));
            for g in 0..np {
                let mut t = C64::new(0.0, 0.0);
                for mu in 0..nbf {
                    t += d_ax[(mu, g)] * p[(mu, g)];
                }
                tau[g] += w * t.re;
            }
        }
    }
    tau
}

/// Adds `V^τ(k)_μν = Σ_g ½ w_g v_τ(g) Σ_ax (∂_axφ_μ)* ∂_axφ_ν` to `v(k)` (the
/// arithmetic of `KPeriodicXc::build`; `vt` is the gated `v_τ`). Separate from
/// [`chunk_vxc`], which carries no tau; the closed-shell stress shares both
/// this and [`chunk_tau`].
pub(crate) fn add_vtau(v: &mut [Array2<C64>], dchi: &[Array3<C64>], w: &[f64], vt: &[f64]) {
    let np = w.len();
    for (k, vk) in v.iter_mut().enumerate() {
        for ax in 0..3 {
            let d_ax = dchi[k].index_axis(Axis(0), ax).to_owned();
            let mut m = conj(&d_ax);
            for g in 0..np {
                m.column_mut(g).mapv_inplace(|z| z * (0.5 * w[g] * vt[g]));
            }
            *vk += &m.dot(&d_ax.t());
        }
    }
}

pub(crate) fn conj(m: &Array2<C64>) -> Array2<C64> {
    m.mapv(|z| z.conj())
}

/// One chunk's contributions.
struct Chunk {
    e: f64,
    ne: f64,
    v: Vec<Array2<C64>>,
    ao: Array2<f64>,
    point: Array2<f64>,
    weight: Array2<f64>,
}

impl KXcResponse for GridXc<'_> {
    fn evaluate(&self, d: &[Array2<C64>], ledger: &Ledger) -> Result<XcOut, FerricError> {
        let mut led = ledger.clone();
        let natoms = self.cell.positions().len();
        let nbf = self.prep.nbasis();
        let nk = d.len();
        let mutation = self.mutation;
        // --- Grid (and, for the atom grid, the weight derivatives).
        let (points, dweight): (Vec<GridPoint>, Option<Vec<[f64; 3]>>) = match self.grid {
            KXcGrid::Atom(cfg) => {
                let rg = build_response_grid(self.cell, cfg, &mut led)?;
                (rg.points, Some(rg.dweight))
            }
            KXcGrid::Uniform(n) => (
                PeriodicGrid::uniform(self.cell, *n)?.points().to_vec(),
                None,
            ),
        };
        let ev = LatticeAoHess::new(
            self.cell,
            self.prep.basis_set(),
            &points,
            self.ao_threshold,
            &led,
        )?;
        if ev.nbf() != nbf || self.aoat.len() != nbf {
            return Err(FerricError::General(format!(
                "k-point XC force: lattice AO count {} != prepared basis {nbf}",
                ev.nbf()
            )));
        }
        // --- Chunking and the memory pre-flight.
        let tau_plane = self.mgga && mutation == Some(KXcMutation::TauNoPoint);
        let per_point = |np: usize| -> usize {
            bytes_of((nk * nbf * np) as u64, 16 * AO_PLANES)
                .saturating_add(bytes_of((nbf * np) as u64, 16 * 6))
                .saturating_add(bytes_of((np * natoms * 3) as u64, 8))
                // The tau part of `a[g, A, j]`, kept apart ONLY for the
                // `TauNoPoint` mutant; production meta-GGA charges nothing here.
                .saturating_add(if tau_plane {
                    bytes_of((np * natoms * 3) as u64, 8)
                } else {
                    0
                })
        };
        let fixed = bytes_of((nk * nbf * nbf) as u64, 16 * 2);
        let mut chunk_points = MAX_CHUNK;
        while chunk_points > MIN_CHUNK && per_point(chunk_points) > CHUNK_TARGET_BYTES {
            chunk_points /= 2;
        }
        let per_chunk = per_point(chunk_points).saturating_add(fixed);
        // One chunk must fit; more run concurrently while the budget allows.
        led.check(
            &format!(
                "k-point XC force AO/Hessian chunk ({chunk_points} points, nbf = {nbf}, N_k = {nk})"
            ),
            per_chunk,
        )?;
        let par = rayon::current_num_threads()
            .max(1)
            .min(self.max_live_chunks.unwrap_or(usize::MAX).max(1))
            .min((led.remaining() / per_chunk.max(1)).max(1));
        led.reserve(
            &format!("k-point XC force chunks ({par} x {chunk_points} points)"),
            per_chunk.saturating_mul(par),
        )?;
        let chunks = LatticeAoHess::chunks(&points, chunk_points);
        let inv_nk = 1.0 / nk as f64;
        let use_gga = self.gga && mutation != Some(KXcMutation::NoGga);
        let alt_phase = match mutation {
            Some(KXcMutation::NoPhase) => Some(BlochPhase::None),
            Some(KXcMutation::ConjPhase) => Some(BlochPhase::Conj),
            _ => None,
        };

        let run = |idx: &Vec<usize>| -> Result<Chunk, FerricError> {
            let pts: Vec<GridPoint> = idx.iter().map(|&i| points[i]).collect();
            let xyz: Vec<[f64; 3]> = pts.iter().map(|g| g.xyz).collect();
            let np = pts.len();
            let bl: BlochAoHess = ev.eval_bloch(&xyz, &self.kpts, BlochPhase::True, self.gga)?;
            let dens = chunk_density(d, &bl.chi, &bl.dchi, self.gga);
            let tau = self.mgga.then(|| chunk_tau(d, &bl.dchi));
            let kern = closed_kernel(&dens, tau.as_ref(), &self.xc);
            let live = |g: usize| above_density_floor(dens.rho[g], kern.floor);
            let mut e = 0.0;
            let mut ne = 0.0;
            for g in 0..np {
                e += pts[g].weight * dens.rho[g] * kern.exc[g];
                ne += pts[g].weight * dens.rho[g];
            }
            // Gated kernel vectors (the energy's gates).
            let vr: Vec<f64> = (0..np)
                .map(|g| if live(g) { kern.vrho[g] } else { 0.0 })
                .collect();
            let c = Array2::from_shape_fn((3, np), |(i, g)| {
                if self.gga && live(g) {
                    2.0 * kern.vsigma[g] * dens.grad[(i, g)]
                } else {
                    0.0
                }
            });
            // v_tau, gated like the energy's V^tau (ρ above the `DensityFloor`).
            let vt: Vec<f64> = (0..np)
                .map(|g| {
                    if self.mgga && live(g) {
                        kern.vtau[g]
                    } else {
                        0.0
                    }
                })
                .collect();
            let tau_in_vxc = !matches!(
                mutation,
                Some(KXcMutation::TauNoVxc) | Some(KXcMutation::TauNoVxcUnguarded)
            );
            // --- V_xc(k) (the arithmetic of `KPeriodicXc::build`).
            let wts: Vec<f64> = pts.iter().map(|p| p.weight).collect();
            let mut v = chunk_vxc(&bl.chi, &bl.dchi, &wts, &vr, &c, self.gga);
            if self.mgga && tau_in_vxc {
                add_vtau(&mut v, &bl.dchi, &wts, &vt);
            }
            // --- Force: a[g, A, j] (module doc, X1).
            let alt: Option<BlochAoHess> = alt_phase
                .map(|ph| ev.eval_bloch(&xyz, &self.kpts, ph, self.gga))
                .transpose()?;
            let fb: &BlochAoHess = alt.as_ref().unwrap_or(&bl);
            let pref = if mutation == Some(KXcMutation::WrongFactor) {
                -1.0
            } else {
                -2.0
            };
            let kscale = if mutation == Some(KXcMutation::NoInvNk) {
                1.0
            } else {
                inv_nk
            };
            let mut a_pt = Array3::<f64>::zeros((np, natoms, 3));
            // The tau part of `a`, kept apart only for the `TauNoPoint` mutant
            // (empty, and uncharged, otherwise).
            let mut a_tau = Array3::<f64>::zeros((if tau_plane { np } else { 0 }, natoms, 3));
            let tau_term = self.mgga && !matches!(mutation, Some(KXcMutation::TauNoAo));
            // dτ/dR_{A,j} = −(1/N_k) Re Σ_{μ∈A,i} ∂_i∂_jφ_μ m^i_μ: the ½ of
            // τ cancels the μ↔ν doubling, so the prefactor is `pref/2`.
            let tau_pref = if mutation == Some(KXcMutation::TauDoubled) {
                pref
            } else {
                0.5 * pref
            };
            if mutation != Some(KXcMutation::NoAo) {
                for k in 0..nk {
                    let p = d[k].dot(&conj(&fb.chi[k]));
                    let md: Option<[Array2<C64>; 3]> = (use_gga || tau_term).then(|| {
                        std::array::from_fn(|i| {
                            d[k].dot(&conj(&fb.dchi[k].index_axis(Axis(0), i).to_owned()))
                        })
                    });
                    for g in 0..np {
                        let wg = pref * pts[g].weight * kscale;
                        let wt = tau_pref * pts[g].weight * kscale * vt[g];
                        for mu in 0..nbf {
                            let at = self.aoat[mu];
                            let pm = p[(mu, g)];
                            for j in 0..3 {
                                let dj = fb.dchi[k][(j, mu, g)];
                                let mut t = dj * pm * vr[g];
                                if let (Some(md), true) = (md.as_ref(), use_gga) {
                                    for i in 0..3 {
                                        let mut inner = dj * md[i][(mu, g)];
                                        if mutation != Some(KXcMutation::NoHessian) {
                                            inner += fb.ddchi[k][(j, i, mu, g)] * pm;
                                        }
                                        t += inner * c[(i, g)];
                                    }
                                }
                                a_pt[(g, at, j)] += wg * t.re;
                                if let (Some(md), true) = (md.as_ref(), tau_term) {
                                    let mut tt = C64::new(0.0, 0.0);
                                    for i in 0..3 {
                                        tt += fb.ddchi[k][(j, i, mu, g)] * md[i][(mu, g)];
                                    }
                                    let val = wt * tt.re;
                                    a_pt[(g, at, j)] += val;
                                    if tau_plane {
                                        a_tau[(g, at, j)] += val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let mut ao = Array2::<f64>::zeros((natoms, 3));
            let mut point = Array2::<f64>::zeros((natoms, 3));
            let mut weight = Array2::<f64>::zeros((natoms, 3));
            for (g, &gi) in idx.iter().enumerate() {
                let home = pts[g].home_atom;
                let mut tot = [0.0_f64; 3];
                for at in 0..natoms {
                    for j in 0..3 {
                        let val = a_pt[(g, at, j)];
                        ao[(at, j)] += val;
                        tot[j] += val;
                        if tau_plane {
                            tot[j] -= a_tau[(g, at, j)];
                        }
                        if let Some(dw) = dweight.as_ref() {
                            let eps = dens.rho[g] * kern.exc[g];
                            weight[(at, j)] += eps * dw[gi * natoms + at][j];
                        }
                    }
                }
                if dweight.is_some() {
                    for j in 0..3 {
                        point[(home, j)] -= tot[j];
                    }
                }
            }
            Ok(Chunk {
                e,
                ne,
                v,
                ao,
                point,
                weight,
            })
        };

        // Concurrency-sized batches reduced in chunk order: memory is bounded by
        // `par` chunks and the sums do not depend on the thread count.
        let mut e_xc = 0.0;
        let mut electrons = 0.0;
        let mut v: Vec<Array2<C64>> = (0..nk).map(|_| Array2::zeros((nbf, nbf))).collect();
        let mut ao = Array2::<f64>::zeros((natoms, 3));
        let mut point = Array2::<f64>::zeros((natoms, 3));
        let mut weight = Array2::<f64>::zeros((natoms, 3));
        for batch in chunks.chunks(par) {
            let outs: Vec<Result<Chunk, FerricError>> = batch.par_iter().map(&run).collect();
            for out in outs {
                let c = out?;
                e_xc += c.e;
                electrons += c.ne;
                for (acc, x) in v.iter_mut().zip(&c.v) {
                    *acc += x;
                }
                ao += &c.ao;
                point += &c.point;
                weight += &c.weight;
            }
        }
        if !e_xc.is_finite()
            || v.iter().any(|m| m.iter().any(|z| !z.re.is_finite()))
            || ao
                .iter()
                .chain(point.iter())
                .chain(weight.iter())
                .any(|x| !x.is_finite())
        {
            return Err(FerricError::General(
                "k-point XC force: non-finite E_xc/V_xc/force".into(),
            ));
        }
        // Hermitise (as `KPeriodicXc::build`).
        for m in v.iter_mut() {
            let h = conj(m).t().to_owned();
            *m = (&*m + &h).mapv(|z| z * 0.5);
        }
        match mutation {
            Some(KXcMutation::NoPointMotion) => point.fill(0.0),
            Some(KXcMutation::NoWeightDeriv) => weight.fill(0.0),
            _ => {}
        }
        Ok(XcOut {
            e_xc,
            electrons,
            v,
            ao,
            point,
            weight,
            npts: points.len(),
            chunk_points,
            live_chunks: par,
        })
    }
}

/// Hermitian part.
pub(crate) fn hermitize(m: &Array2<C64>) -> Array2<C64> {
    let h = conj(m).t().to_owned();
    (m + &h).mapv(|z| z * 0.5)
}

/// The family-independent part of [`check_deriv_functional`], on a resolved
/// non-range-separated definition: no VV10, no mixing weights (double
/// hybrids), and every component an LDA, GGA or global-hybrid GGA.
fn force_covers(xc: &XcDef) -> bool {
    xc.vv10.is_none()
        && xc.weights.is_none()
        && xc.funcs.iter().all(|f| {
            matches!(
                f.family(),
                FunctionalFamily::Lda | FunctionalFamily::Gga | FunctionalFamily::HybridGga
            )
        })
}

/// The SCF a binding force / stress differentiates (the functional
/// allowlists of [`check_deriv_functional`] differ per family).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DerivSpin {
    /// Closed-shell RKS.
    Restricted,
    /// Open-shell UKS.
    Unrestricted,
    /// Restricted open-shell ROKS.
    RestrictedOpen,
}

impl DerivSpin {
    fn label(self) -> &'static str {
        match self {
            DerivSpin::Restricted => "RKS",
            DerivSpin::Unrestricted => "UKS",
            DerivSpin::RestrictedOpen => "ROKS",
        }
    }
}

/// Which analytic derivative a binding requests (the Gamma request gates of
/// [`crate::dft`] take a list of them). The k-point allowlist of
/// [`check_deriv_functional`] is the same for both. The Gamma ROKS gate
/// ([`crate::dft::check_gamma_roks_request`]) admits the validated
/// range-separated stress ([`crate::gamma_rsh::gamma_roks_rsh_stress`], either
/// J/K); the plain ROHF / ROKS stress on RS-GDF is routed through the 1x1x1
/// k-point stress ([`crate::gamma_mgga::gamma_roks_stress_jk`] /
/// [`crate::gamma_mgga::gamma_rohf_stress_jk`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Deriv {
    /// Nuclear gradient (`with_gradient`, `task = "optimize"`).
    Force,
    /// Strain derivative (`with_stress`, `[cell] stress = true`).
    Stress,
}

/// The explicit k-point Kohn-Sham force and stress allowlist of the Python and
/// CLI entry points, per SCF family and J/K (`rsgdf` = the RS-GDF fit, else
/// the dense-AFT oracle). Independent of what the ENERGY gate accepts, so
/// widening the energy path cannot silently enable a derivative. The force
/// and the stress share every list (the Gamma ROKS gate,
/// [`crate::dft::check_gamma_roks_request`], is where they differ).
///
/// * Every family: LDA, GGA and GLOBAL hybrid functionals (every component a
///   `Lda`, `Gga` or `HybridGga` libxc family, no VV10, no mixing weights such
///   as a double hybrid's), force and stress, on either J/K.
/// * Every family: the validated range-separated hybrids
///   ([`is_validated_rsh_deriv_k`]: every libxc range-separated GGA hybrid; HSE06,
///   CAM-B3LYP, wB97X, LRC-wPBE and wB97 are FD-tested), force and stress on
///   either J/K ([`kpoint_rks_gradient`],
///   [`crate::kxcstress::kpoint_rks_stress`],
///   [`crate::kuxcgrad::kpoint_uks_gradient`] /
///   [`crate::kuxcgrad::kpoint_roks_gradient`],
///   [`crate::kuxcstress::kpoint_uks_stress`] /
///   [`crate::kuxcstress::kpoint_roks_stress`]; RS-GDF through the attenuated
///   fit of `KRsGdf::build_rsh`).
/// * The pure meta-GGAs SCAN, r2SCAN and TPSS ([`is_validated_mgga_deriv`]),
///   RKS, UKS and ROKS, on either J/K ([`crate::kuxcgrad::kpoint_uks_gradient`],
///   [`crate::kuxcstress::kpoint_uks_stress`],
///   [`crate::kuxcgrad::kpoint_roks_gradient`],
///   [`crate::kuxcstress::kpoint_roks_stress`]). Open-shell TPSS (dense-AFT and
///   RS-GDF) and ROKS SCAN / r2SCAN on RS-GDF are validated against the
///   central FD of the SCF energy (`tests/pbc_kopen_tpss.rs`,
///   `tests/pbc_kroks_mgga_rsgdf.rs`, `tests/validation_pbc_kopen_derivs.rs`,
///   #492); UKS SCAN / r2SCAN on RS-GDF in
///   `validation_pbc_kuks_mgga_rsgdf.rs`. `rsgdf` therefore no longer narrows
///   the answer of a pure meta-GGA.
/// * RKS only: the global hybrid meta-GGAs SCAN0 and TPSSh on either J/K
///   ([`is_validated_hybrid_mgga`]; the hybrids' `a * K` derivative
///   composes with the tau terms, anchored in
///   `tests/pbc_kxcgrad_mgga_hybrid.rs`, and on RS-GDF in
///   `tests/pbc_kxcgrad_mgga_hybrid_rsgdf.rs` / `pbc_kxcstress_mgga_hybrid_rsgdf.rs`,
///   #731) and the range-separated meta-GGA LC-TMLYP
///   ([`is_validated_rsh_mgga`]: the attenuated-exchange derivative composes
///   with the tau terms, `tests/pbc_krsh_mgga_derivs.rs`, #731). Refused by name:
///   those hybrids on UKS / ROKS.
///
/// Refused by name: every other hybrid meta-GGA (M06-2X, r2SCAN0, ...: closed
/// shell ENERGIES only, [`is_validated_hybrid_mgga_energy_only`]), other
/// meta-GGAs and range-separated hybrids outside [`is_validated_rsh_deriv`]
/// (every other range-separated meta-GGA included).
pub fn check_deriv_functional(
    spin: DerivSpin,
    rsgdf: bool,
    functional: &str,
) -> Result<(), FerricError> {
    let err = |m: String| Err(FerricError::General(format!("{functional}: {m}")));
    let (xc, exx, rsh) = resolve_periodic_functional_rsh(functional)?;
    if rsh.is_some() {
        // Every libxc range-separated GGA hybrid ([`is_validated_rsh_deriv_k`]);
        // the range-separated meta-GGA LC-TMLYP on the closed-shell RKS, either J/K
        // (`tests/pbc_krsh_mgga_derivs.rs`, #731); its open-shell force and stress are
        // not anchored.
        if is_validated_rsh_deriv_k(functional) {
            return Ok(());
        }
        if is_validated_rsh_mgga(functional) {
            return match spin {
                DerivSpin::Restricted => Ok(()),
                _ => err(format!(
                    "the open-shell ({}) range-separated meta-GGA force and stress are not \
                     implemented (LC-TMLYP has a closed-shell force and stress and an \
                     open-shell energy only)",
                    spin.label()
                )),
            };
        }
        return err(
            "the range-separated hybrid force and stress cover the libxc range-separated GGA \
             hybrids and, closed shell, the range-separated meta-GGA LC-TMLYP only"
                .into(),
        );
    }
    if is_validated_hybrid_mgga(functional) {
        return match (spin, rsgdf) {
            // RKS: either J/K (the dense-AFT oracle, and the RS-GDF fit whose K derivative
            // composes with the tau terms: `tests/pbc_kxcgrad_mgga_hybrid_rsgdf.rs`).
            (DerivSpin::Restricted, _) => Ok(()),
            _ => err(format!(
                "the open-shell ({}) hybrid meta-GGA force and stress are not implemented \
                 (SCAN0 and TPSSh have an open-shell energy only)",
                spin.label()
            )),
        };
    }
    if is_validated_mgga_deriv(functional) {
        let pure = exx == 0.0
            && xc.vv10.is_none()
            && xc.weights.is_none()
            && xc
                .funcs
                .iter()
                .all(|f| matches!(f.family(), FunctionalFamily::MetaGga));
        return if pure {
            Ok(())
        } else {
            err(
                "the k-point meta-GGA force and stress cover the pure SCAN, r2SCAN and TPSS \
                 functionals only"
                    .into(),
            )
        };
    }
    if force_covers(&xc) {
        return Ok(());
    }
    err(format!(
        "the k-point {} force and stress cover {}",
        spin.label(),
        match spin {
            DerivSpin::Restricted => {
                "LDA, GGA, global-hybrid, SCAN / r2SCAN / TPSS, SCAN0 / TPSSh and \
                 range-separated hybrid functionals (LC-TMLYP included) only (no VV10, double \
                 hybrid or other meta-GGA)"
            }
            DerivSpin::Unrestricted | DerivSpin::RestrictedOpen => {
                "LDA, GGA, global-hybrid, SCAN / r2SCAN / TPSS and range-separated hybrid \
                 functionals only (no hybrid meta-GGA, VV10, double hybrid or other meta-GGA)"
            }
        }
    ))
}

/// The range-separated hybrids whose force and stress (RKS, UKS, ROKS) are
/// validated by NAME at the Gamma point (and the first two at the k-point since
/// #486 / #498; FD, equal-fraction and supercell anchors in
/// `tests/pbc_krsh_force.rs`, `pbc_krsh_stress.rs`, `pbc_kuks_rsh_force.rs`,
/// `pbc_kroks_rsh_force.rs`, `pbc_kuks_rsh_stress.rs`,
/// `validation_krsh_rsgdf_force.rs`, `validation_kuks_rsh_force.rs`): HSE06
/// and CAM-B3LYP. At the k-point the allowlist is wider
/// ([`is_validated_rsh_deriv_k`]); the Gamma-point route has only these two
/// validated (its anchors are the same FD / 1x1x1 rows), so other libxc CAM GGA
/// hybrids (wB97X, ...) run as an energy there.
pub fn is_validated_rsh_deriv(functional: &str) -> bool {
    ["HSE06", "HYB_GGA_XC_HSE06", "HYB_GGA_XC_CAM_B3LYP"]
        .iter()
        .any(|v| functional.eq_ignore_ascii_case(v))
}

/// The range-separated hybrids whose k-point force and stress (RKS, UKS, ROKS;
/// dense-AFT and RS-GDF J/K) are validated: EVERY libxc range-separated GGA
/// hybrid ([`crate::rsh::is_range_separated`]: no VV10, no meta-GGA, no double
/// hybrid). The force and stress are generic in `(c_sr, c_lr, omega)` plus a
/// libxc GGA kernel, and the central FD of the SCF energy was run on a
/// representative spread of those regimes: HSE06 (`c_lr = 0`), CAM-B3LYP
/// (`0 < c_sr < c_lr`), wB97X (`c_lr = 1`, `c_sr = 0.158`, `omega = 0.3`), and
/// LRC-wPBE / wB97 (`tests/validation_wb97x_derivs.rs`, #492).
pub fn is_validated_rsh_deriv_k(functional: &str) -> bool {
    is_validated_rsh_deriv(functional)
        || (crate::rsh::is_range_separated(functional) && !crate::dft::is_meta_gga_name(functional))
}

/// Refuse, by name, a range-separated derivative at the GAMMA point of a
/// functional outside [`is_validated_rsh_deriv`] (Python, CLI; the k-point gate
/// is [`is_validated_rsh_deriv_k`]).
pub fn check_validated_rsh_deriv(functional: &str) -> Result<(), FerricError> {
    if is_validated_rsh_deriv(functional) {
        return Ok(());
    }
    Err(FerricError::General(format!(
        "{functional}: the range-separated hybrid force and stress are validated for HSE06 / \
         CAM-B3LYP (HYB_GGA_XC_CAM_B3LYP) only; {functional} runs as an energy at the Gamma \
         point (the k-point force and stress, a 1x1x1 mesh included, cover every libxc \
         range-separated GGA hybrid)"
    )))
}

/// The functional gate the k-point KS derivative LIBRARY entries run
/// themselves, so a direct library caller cannot reach a hybrid meta-GGA
/// derivative the bindings refuse. Every entry's resolver accepts a hybrid
/// meta-GGA (its tau terms compose with the `a * K` exchange), but only SCAN0
/// and TPSSh (either J/K) and LC-TMLYP on the RKS have an anchor
/// (`tests/pbc_kxcgrad_mgga_hybrid.rs`, `tests/pbc_kxcgrad_mgga_hybrid_rsgdf.rs`,
/// `tests/pbc_krsh_mgga_derivs.rs`): SCAN0 / TPSSh / LC-TMLYP on UKS / ROKS,
/// and every other hybrid meta-GGA (M06-2X, r2SCAN0) are refused here by
/// [`check_deriv_functional`] with the actual J/K kind, the same call the
/// bindings make.
///
/// Scope, deliberately narrow: a functional that is NOT a hybrid meta-GGA keeps
/// its entry's own guards (the UKS / ROKS entries refuse every unvalidated
/// meta-GGA themselves; the RKS entries still take a raw pure `MGGA_*`
/// component, the documented unvalidated hook the XC-only FD tests
/// `tpss_components_xc_{force,stress}_matches_fd_of_exc` use). The Gamma routed
/// entries ([`crate::gamma_mgga`], [`crate::gamma_rsh`]) call these entries, so
/// they inherit the gate.
pub(crate) fn check_entry_functional(
    spin: DerivSpin,
    jk: &KGradJk<'_>,
    functional: &str,
) -> Result<(), FerricError> {
    let (xc, exx, rsh) = resolve_periodic_functional_rsh(functional)?;
    let meta = xc
        .funcs
        .iter()
        .any(|f| matches!(f.family(), FunctionalFamily::MetaGga));
    if meta && (exx > 0.0 || rsh.is_some()) {
        check_deriv_functional(spin, matches!(jk, KGradJk::RsGdf(_)), functional)?;
    }
    Ok(())
}

/// The k-point derivative request gate shared by the Python bindings and the
/// CLI (so the two cannot diverge), run before any integral is built:
/// [`check_deriv_functional`] with the request named in the caller's
/// vocabulary (`what`: `"with_stress"`, `"[cell] stress = true"`).
pub fn check_kpoint_deriv_functional(
    spin: DerivSpin,
    rsgdf: bool,
    functional: &str,
    what: &str,
) -> Result<(), String> {
    check_deriv_functional(spin, rsgdf, functional).map_err(|e| format!("{what}: {e}"))
}

/// SCAN and r2SCAN: the meta-GGAs whose Gamma-point open-shell energy and
/// k-point SCF, force and stress are validated end to end for BOTH closed and
/// open shell. TPSS joins them at the k-point open shell and the Gamma
/// open-shell energy ([`is_validated_mgga_open_shell`]).
pub fn is_validated_mgga(functional: &str) -> bool {
    functional.eq_ignore_ascii_case("SCAN") || functional.eq_ignore_ascii_case("r2SCAN")
}

/// The meta-GGAs whose closed-shell k-point and Gamma-point ENERGY is pinned
/// to PySCF: [`is_validated_mgga`] plus TPSS (the friendly name, i.e.
/// `MGGA_X_TPSS` + `MGGA_C_TPSS`). Open shell: [`is_validated_mgga_open_shell`]
/// (the same three since #492).
pub fn is_validated_mgga_energy(functional: &str) -> bool {
    is_validated_mgga(functional)
        || functional.eq_ignore_ascii_case("TPSS")
        || is_validated_hybrid_mgga(functional)
        || is_validated_hybrid_mgga_energy_only(functional)
}

/// The global hybrid meta-GGAs whose closed-shell periodic ENERGY is pinned to
/// PySCF but whose derivatives are NOT anchored (#731): M06-2X
/// (`HYB_MGGA_X_M06_2X` + `MGGA_C_M06_2X`, a = 0.54) and r2SCAN0
/// (`HYB_MGGA_XC_R2SCAN0`, a = 0.25), Gamma RKS and k-point RKS
/// (`tests/pbc_mgga_hybrid_more.rs`, the PySCF 2.15.1 rows of
/// `testdata/reference/pbc_h4_tri_sto3g_mgga_hybrid_more.json`). The exact
/// exchange is the unchanged global-hybrid K and the semilocal part the
/// functional's tau path, exactly as for SCAN0 / TPSSh
/// ([`is_validated_hybrid_mgga`]). Their open-shell energies and every
/// force and stress stay refused ([`check_deriv_functional`]); they are
/// deliberately NOT in [`is_validated_open_mgga_energy`] or
/// [`is_validated_mgga_deriv`].
pub fn is_validated_hybrid_mgga_energy_only(functional: &str) -> bool {
    ["M06-2X", "M062X", "r2SCAN0"]
        .iter()
        .any(|f| functional.eq_ignore_ascii_case(f))
}

/// The global hybrid meta-GGAs whose periodic ENERGY is validated (#492):
/// SCAN0 (`HYB_MGGA_X_SCAN0` + `MGGA_C_SCAN`, a = 0.25) and TPSSh
/// (`HYB_MGGA_XC_TPSSH`, a = 0.10). The exact exchange is the unchanged
/// global-hybrid K (scaled by `a`, `exxdiv` as for PBE0), the semilocal part
/// is the meta-GGA's own `PeriodicXc` with tau; closed shell for both, open
/// shell too ([`is_validated_open_mgga_energy`]). Their CLOSED-shell
/// force and stress are validated too, on either J/K ([`is_validated_mgga_deriv`]
/// lists them; RS-GDF since #731); the open-shell ones stay refused.
pub fn is_validated_hybrid_mgga(functional: &str) -> bool {
    ["SCAN0", "TPSSh"]
        .iter()
        .any(|f| functional.eq_ignore_ascii_case(f))
}

/// The range-separated meta-GGAs whose closed-shell periodic ENERGY is
/// validated (#492): `HYB_MGGA_XC_LC_TMLYP` (libxc 7, one id for the
/// long-range-corrected tau-dependent exchange and its correlation,
/// omega 0.28, `c_sr = 0`, `c_lr = 1`, no VV10). The attenuated exchange is the
/// unchanged range-separated K (validated for HSE06 / CAM-B3LYP), the semilocal
/// part is the meta-GGA `PeriodicXc` / `KPeriodicXc` with tau. wB97M-V (the
/// other range-separated meta-GGA ferric resolves) needs VV10, which has no
/// periodic NLC grid, so it stays refused. The CLOSED-shell force and stress
/// are validated on either J/K (#731: FD of the SCF energy and strained SCF
/// energy, the range-separation and tau mutants,
/// `tests/pbc_krsh_mgga_derivs.rs`; Gamma through the routed 1x1x1 mesh,
/// `tests/pbc_gamma_rsh_mgga_derivs.rs`); the open-shell energy is validated
/// ([`is_validated_open_mgga_energy`]), its force and stress are not.
pub fn is_validated_rsh_mgga(functional: &str) -> bool {
    functional.eq_ignore_ascii_case("HYB_MGGA_XC_LC_TMLYP")
}

/// The meta-GGAs whose OPEN-shell periodic ENERGY (Gamma UKS / ROKS and the
/// k-point UKS / ROKS) is validated: [`is_validated_mgga_open_shell`] (SCAN,
/// r2SCAN, TPSS) plus the hybrids built on them: SCAN0, TPSSh (the global
/// `a * K` of the open-shell hybrid with the polarized tau term of SCAN / TPSS)
/// and the range-separated LC-TMLYP (the attenuated K of the open-shell
/// range-separated GGA hybrids with the polarized tau term). Their energies are
/// pinned to PySCF `pbc.dft.UKS` / `ROKS` / `KUKS` / `KROKS`
/// (`tests/pbc_mgga_hybrid_open.rs`, `tests/pbc_open_tpssh_lctmlyp.rs`); every
/// derivative stays refused ([`check_deriv_functional`]).
pub fn is_validated_open_mgga_energy(functional: &str) -> bool {
    is_validated_mgga_open_shell(functional)
        || is_validated_hybrid_mgga(functional)
        || is_validated_rsh_mgga(functional)
}

/// The meta-GGAs whose OPEN-SHELL (UKS, ROKS) k-point SCF, force and stress
/// (either J/K) and Gamma-point force and stress are validated:
/// [`is_validated_mgga`] plus TPSS (#492). The Gamma-point derivatives run on
/// either J ([`crate::gamma_mgga::gamma_uks_mgga_gradient`] and its twins on the
/// dense-AFT J, their `_jk` twins on the RS-GDF J: the 1x1x1 k-point derivative
/// on the Gamma SCF; [`crate::dft::check_gamma_open_mgga_jk`] refuses only the
/// SCAN0 hybrid on RS-GDF).
/// The open-shell hybrid meta-GGAs (SCAN0, TPSSh, LC-TMLYP) are NOT here: they
/// have an open-shell ENERGY ([`is_validated_open_mgga_energy`]) and no
/// derivative.
pub fn is_validated_mgga_open_shell(functional: &str) -> bool {
    is_validated_mgga(functional) || functional.eq_ignore_ascii_case("TPSS")
}

/// The meta-GGAs whose force and stress are validated: SCAN, r2SCAN and TPSS
/// at the k-point RKS, UKS and ROKS and at the Gamma point (routed through the
/// 1x1x1 mesh, [`crate::gamma_mgga`]), plus, closed shell on either J/K, the
/// SCAN0 / TPSSh global hybrids
/// (`tests/pbc_kxcgrad_mgga.rs`, `tests/pbc_kxcstress_mgga.rs`,
/// `tests/pbc_gamma_mgga_derivs.rs`, `tests/pbc_kopen_tpss.rs`,
/// `tests/pbc_kxcgrad_mgga_hybrid.rs`, and on RS-GDF
/// `tests/pbc_kxcgrad_mgga_hybrid_rsgdf.rs`). Listed on its own so the derivative
/// allowlist cannot widen with the energy one; the open-shell narrowing of the
/// hybrids is [`check_deriv_functional`]'s.
pub fn is_validated_mgga_deriv(functional: &str) -> bool {
    ["SCAN", "r2SCAN", "TPSS", "SCAN0", "TPSSh"]
        .iter()
        .any(|f| functional.eq_ignore_ascii_case(f))
}

/// Resolve the functional and its global exact-exchange fraction `a` of a
/// force or stress; meta-GGA passes (the RKS, UKS and ROKS derivatives supply
/// the tau terms; the open-shell ones narrow it to SCAN / r2SCAN in
/// `crate::kuxcgrad::resolve_open_shell`). Range-separated hybrids, VV10 and
/// double hybrids are refused here.
pub(crate) fn resolve_global_mgga(functional: &str) -> Result<(XcDef, f64), FerricError> {
    let (xc, exx, rsh) = resolve_global_or_rsh(functional)?;
    if rsh.is_some() {
        return Err(PeriodicDftError::Unsupported {
            feature: "range-separated hybrid force at k",
            reason: format!(
                "{functional}: the attenuated-exchange derivative covers the RKS, UKS and ROKS \
                 force and stress (dense-AFT or RS-GDF J/K) only (kpoint_rks_gradient, \
                 kpoint_rks_stress, kpoint_uks_gradient, kpoint_uks_stress, \
                 kpoint_roks_gradient, kpoint_roks_stress); not this route"
            ),
        }
        .into());
    }
    Ok((xc, exx))
}

/// [`resolve_global_mgga`] that also accepts a range-separated hybrid (the
/// closed-shell RKS force): `(XcDef, global fraction, Some(RshParams))`, the
/// global fraction `0` for a CAM functional (its exchange lives in the kernel).
pub(crate) fn resolve_global_or_rsh(
    functional: &str,
) -> Result<(XcDef, f64, Option<RshParams>), FerricError> {
    let (xc, exx, rsh) = resolve_periodic_functional_rsh(functional)?;
    if !(0.0..=1.0).contains(&exx) {
        return Err(FerricError::General(format!(
            "{functional}: exact-exchange fraction {exx} outside [0, 1]"
        )));
    }
    Ok((xc, exx, rsh))
}

/// k-point closed-shell RKS nuclear gradient (module doc) of a converged
/// [`crate::kdft::solve_krks`] result for an LDA, GGA, meta-GGA or global-hybrid
/// `functional` (a hybrid also needs [`KRksGradConfig::exxdiv`]).
///
/// * `hcore_cfg`, `hk`, `jk` — the config/output of the hcore and the J source
///   the SCF used (dense AFT or RS-GDF), as for [`crate::kgrad::kpoint_rhf_gradient`]
///   (including the SR column-rotation setting of the energy).
/// * `scf` — `KRksResult::scf`.
/// * `cfg.grid`/`cfg.ao_threshold` — the grid and AO truncation of the energy.
///
/// A range-separated hybrid (HSE06, CAM-B3LYP, wB97X, LRC-wPBE and wB97
/// force-tested, `tests/validation_wb97x_derivs.rs`; module doc
/// "Range-separated hybrids") needs the dense-AFT or RS-GDF J/K built with the
/// functional's [`RshParams`] (as [`crate::kdft::solve_krks`] builds them);
/// its exact exchange enters with fraction 1 (the fractions are inside the
/// kernel) and the Madelung shift is the mixed constant.
///
/// Refuses (typed errors) J/K whose range separation is not the functional's, VV10/double hybrids, a hybrid without `cfg.exxdiv`, and an SCF whose Fock the rebuilt
/// `h + J − (a/2) K + V_xc` does not reproduce.
///
/// The meta-GGA force is validated for SCAN / r2SCAN / TPSS
/// ([`is_validated_mgga_deriv`]). This library entry also accepts other pure
/// meta-GGAs (e.g. raw `MGGA_*` component names) UNVALIDATED; the Python and
/// CLI bindings gate them out with [`check_deriv_functional`]. A hybrid meta-GGA on a
/// range-split RS-GDF build is refused here too, by the same gate the bindings
/// run ([`crate::rsgdf::split_gate::check_range_split_deriv`]): a split
/// hybrid meta-GGA derivative has no anchor (the pure ones are FD-anchored,
/// `tests/pbc_kmgga_split.rs`).
#[allow(clippy::too_many_arguments)]
pub fn kpoint_rks_gradient(
    cell: &Cell,
    prep: &PreparedBasis,
    mesh: &KPointMesh,
    hcore_cfg: &PeriodicHcoreConfig,
    hk: &PeriodicHcoreK,
    jk: KGradJk<'_>,
    scf: &KScfResult,
    functional: &str,
    cfg: &KRksGradConfig,
) -> Result<KRksGradient, FerricError> {
    crate::rsgdf::split_gate::check_library_split(
        crate::rsgdf::split_gate::SplitDerivRoute::Rks,
        functional,
        jk.range_split(),
        false,
    )?;
    check_entry_functional(DerivSpin::Restricted, &jk, functional)?;
    let (mut xc, exx, rsh) = resolve_global_or_rsh(functional)?;
    // A range-separated K carries its fractions inside the kernel: scale 1.
    let exch = if rsh.is_some() { 1.0 } else { exx };
    if cfg.mutation == Some(KXcMutation::WrongRemainder) {
        // TEST ONLY: the pure parent in place of the hybrid's remainder.
        let parent = match functional.to_ascii_uppercase().as_str() {
            "PBE0" => "PBE",
            "B3LYP" => "BLYP",
            other => {
                return Err(FerricError::General(format!(
                    "WrongRemainder mutant: no pure parent registered for {other}"
                )))
            }
        };
        xc = ferric_dft::libxc::xc_def_from_name(parent)
            .map_err(|e| FerricError::General(format!("{functional}: pure parent: {e:?}")))?;
    }
    let gga = xc
        .funcs
        .iter()
        .any(|f| !matches!(f.family(), FunctionalFamily::Lda));
    if cfg.mutation == Some(KXcMutation::ForceTauPath) && !gga {
        return Err(FerricError::General(
            "ForceTauPath mutant: needs a GGA functional (the AO Hessian is evaluated only for GGA)"
                .into(),
        ));
    }
    let mgga = cfg.mutation == Some(KXcMutation::ForceTauPath)
        || xc
            .funcs
            .iter()
            .any(|f| matches!(f.family(), FunctionalFamily::MetaGga));
    let resp = GridXc {
        cell,
        prep,
        xc,
        gga,
        mgga,
        kpts: mesh.kpts().to_vec(),
        aoat: ao_atoms(prep),
        grid: &cfg.grid,
        ao_threshold: cfg.ao_threshold,
        max_live_chunks: cfg.max_live_chunks,
        mutation: cfg.mutation,
    };
    rks_gradient_with(
        "kpoint_rks_gradient",
        cell,
        prep,
        mesh,
        hcore_cfg,
        hk,
        jk,
        scf,
        &resp,
        exch,
        rsh,
        cfg,
    )
}

/// TEST/DIAGNOSTIC: the KS machinery with a zero XC (`E_xc = 0`, `V_xc = 0`)
/// and exact-exchange fraction `exch` on an SCF run by `solve_krks_injected`
/// with a zero XC builder and the same `exch`. With `exch = 0` it is the
/// Hartree-only anchor against [`kpoint_hartree_gradient`]; with `exch = 1`
/// it is k-point HF ([`crate::kgrad::kpoint_rhf_gradient`]). A hybrid
/// (`exch != 0`) needs `cfg.exxdiv`. `exch` outside `[0, 1]` (or NaN) is a
/// typed error.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn kpoint_null_xc_gradient(
    cell: &Cell,
    prep: &PreparedBasis,
    mesh: &KPointMesh,
    hcore_cfg: &PeriodicHcoreConfig,
    hk: &PeriodicHcoreK,
    jk: KGradJk<'_>,
    scf: &KScfResult,
    exch: f64,
    cfg: &KRksGradConfig,
) -> Result<KRksGradient, FerricError> {
    kpoint_null_xc_gradient_rsh(cell, prep, mesh, hcore_cfg, hk, jk, scf, exch, None, cfg)
}

/// TEST/DIAGNOSTIC: [`kpoint_null_xc_gradient`] on dense kernels that carry
/// the range separation `rsh` (any `ω`, `c_sr`, `c_lr`, not only a named
/// functional's), with the exchange scale `exch` (1 for a range-separated K)
/// and, under `exxdiv = ewald`, the mixed Madelung constant of `rsh`. The
/// anchor entry for `c_sr = c_lr = c` (the global hybrid with fraction `c`).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn kpoint_null_xc_gradient_rsh(
    cell: &Cell,
    prep: &PreparedBasis,
    mesh: &KPointMesh,
    hcore_cfg: &PeriodicHcoreConfig,
    hk: &PeriodicHcoreK,
    jk: KGradJk<'_>,
    scf: &KScfResult,
    exch: f64,
    rsh: Option<RshParams>,
    cfg: &KRksGradConfig,
) -> Result<KRksGradient, FerricError> {
    rks_gradient_with(
        "kpoint_null_xc_gradient",
        cell,
        prep,
        mesh,
        hcore_cfg,
        hk,
        jk,
        scf,
        &NullXc,
        exch,
        rsh,
        cfg,
    )
}

/// The Madelung shift `v_M` the SCF's K carried (0 for a pure functional:
/// no K): the mesh constant under `exxdiv = ewald`, or for a range-separated
/// K (`rsh`) the mixed constant of [`crate::rsh`]; 0 under `none`. A hybrid
/// (`exch != 0`) without `exxdiv` is a typed error. Shared by the closed- and
/// open-shell forces.
pub(crate) fn hybrid_madelung(
    who: &str,
    cell: &Cell,
    mesh: &KPointMesh,
    exch: f64,
    exxdiv: Option<ExxDiv>,
    rsh: Option<RshParams>,
) -> Result<f64, FerricError> {
    if exch == 0.0 {
        return Ok(0.0);
    }
    let exxdiv = exxdiv.ok_or_else(|| {
        FerricError::General(format!(
            "{who}: a hybrid functional (exact exchange {exch}) needs \
             KRksGradConfig::exxdiv, the treatment the SCF ran (its K carries the \
             Madelung shift)"
        ))
    })?;
    Ok(match (exxdiv, rsh) {
        (ExxDiv::None, _) => 0.0,
        (ExxDiv::Ewald, None) => mesh.madelung(cell)?,
        // The mixed constant of the range-separated K (crate::rsh).
        (ExxDiv::Ewald, Some(r)) => {
            r.madelung(&Cell::new(cell.mol().clone(), mesh.supercell_lattice())?)?
        }
    })
}

/// The shared body: XC response, Fock guard, exchange-free HF assembly.
#[allow(clippy::too_many_arguments)]
fn rks_gradient_with(
    who: &str,
    cell: &Cell,
    prep: &PreparedBasis,
    mesh: &KPointMesh,
    hcore_cfg: &PeriodicHcoreConfig,
    hk: &PeriodicHcoreK,
    jk: KGradJk<'_>,
    scf: &KScfResult,
    xc: &dyn KXcResponse,
    exch: f64,
    rsh: Option<RshParams>,
    cfg: &KRksGradConfig,
) -> Result<KRksGradient, FerricError> {
    check_inputs_rsh(
        who,
        cell,
        prep,
        mesh,
        hcore_cfg,
        hk,
        &jk,
        &[&scf.densities[..]],
        scf.converged,
        &scf.kpts,
        rsh,
    )?;
    if !(0.0..=1.0).contains(&exch) {
        return Err(FerricError::General(format!(
            "{who}: exact-exchange fraction {exch} outside [0, 1]"
        )));
    }
    let natoms = cell.positions().len();
    let nk = mesh.nk();
    let vm = hybrid_madelung(who, cell, mesh, exch, cfg.exxdiv, rsh)?;
    let mut ledger = open_ledger(cell, prep, mesh, &cfg.grad, false)?;
    let d = scf.densities.clone();
    let mut xo = xc.evaluate(&d, &ledger)?;
    if xo.ao.nrows() == 0 {
        xo.ao = Array2::zeros((natoms, 3));
        xo.point = Array2::zeros((natoms, 3));
        xo.weight = Array2::zeros((natoms, 3));
    }
    // Peak of the guard stage, beyond `open_ledger`'s own arrays: D (kept by
    // `KSpins` through `assemble`), J, K, F and V_xc, each N_k n² complex. J
    // and K are dropped once F is built, so the charge (held to the end of
    // `assemble`) is conservative for the assembly itself. The XC chunk
    // transient was already released with its ledger clone.
    ledger.reserve(
        &format!(
            "k KS force Fock-guard matrices D, J, K, F, V_xc (n = {}, N_k = {nk})",
            prep.nbasis()
        ),
        bytes_of((nk * prep.nbasis() * prep.nbasis()) as u64, 16 * 5),
    )?;
    // F = h + J - (a/2) K + V_xc; the stored Fock of the SCF must agree. K
    // carries the Madelung shift and is scaled as a whole (the energy's
    // convention); a = 0 contributes exactly nothing.
    let (j, kmat) = jk_build(&jk, vm, &d)?;
    let with_vxc = cfg.mutation != Some(KXcMutation::PulayNoVxc);
    let guard = with_vxc
        && cfg.mutation != Some(KXcMutation::TauNoVxcUnguarded)
        && cfg.mutation != Some(KXcMutation::WrongRemainder)
        && cfg.mutation != Some(KXcMutation::GuardSkippedOnly);
    let f: Vec<Array2<C64>> = (0..nk)
        .map(|q| {
            let mut base = &hk.h[q] + &j[q];
            if exch != 0.0 {
                base.scaled_add(C64::new(-0.5 * exch, 0.0), &kmat[q]);
            }
            let base = hermitize(&base);
            if with_vxc {
                hermitize(&(&base + &xo.v[q]))
            } else {
                base
            }
        })
        .collect();
    drop((j, kmat));
    let mismatch = if guard {
        check_fock(who, "fock", &f, &scf.fock, KS_REMEDY)?
    } else {
        0.0
    };
    let mut hf = assemble(
        cell,
        prep,
        mesh,
        hcore_cfg,
        hk,
        &jk,
        KSpins::Restricted { d, f },
        vm,
        exch,
        &cfg.grad,
        &mut ledger,
    )?;
    hf.fock_mismatch = mismatch;
    let grad = &(&(&hf.grad + &xo.ao) + &xo.point) + &xo.weight;
    if grad.iter().any(|v| !v.is_finite()) {
        return Err(FerricError::General(format!("{who}: non-finite force")));
    }
    Ok(KRksGradient {
        grad,
        hf,
        xc_ao: xo.ao,
        xc_point: xo.point,
        xc_weight: xo.weight,
        e_xc: xo.e_xc,
        electrons_on_grid: xo.electrons,
        n_grid_points: xo.npts,
        chunk_points: xo.chunk_points,
        live_chunks: xo.live_chunks,
    })
}

/// TEST/DIAGNOSTIC: the exchange-free HF machinery on a Hartree-only SCF
/// (`F = h + J`), the independent twin of [`kpoint_null_xc_gradient`] (it
/// shares `assemble` but none of the XC plumbing or the KS Fock guard).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn kpoint_hartree_gradient(
    cell: &Cell,
    prep: &PreparedBasis,
    mesh: &KPointMesh,
    hcore_cfg: &PeriodicHcoreConfig,
    hk: &PeriodicHcoreK,
    jk: KGradJk<'_>,
    scf: &KScfResult,
    cfg: &KGradConfig,
) -> Result<KGradient, FerricError> {
    let who = "kpoint_hartree_gradient";
    check_inputs(
        who,
        cell,
        prep,
        mesh,
        hcore_cfg,
        hk,
        &jk,
        &[&scf.densities[..]],
        scf.converged,
        &scf.kpts,
    )?;
    let mut ledger = open_ledger(cell, prep, mesh, cfg, false)?;
    let d = scf.densities.clone();
    let (j, _k) = jk_build(&jk, 0.0, &d)?;
    let f: Vec<Array2<C64>> = (0..mesh.nk())
        .map(|q| hermitize(&(&hk.h[q] + &j[q])))
        .collect();
    let mismatch = check_fock(who, "fock", &f, &scf.fock, KS_REMEDY)?;
    let mut out = assemble(
        cell,
        prep,
        mesh,
        hcore_cfg,
        hk,
        &jk,
        KSpins::Restricted { d, f },
        0.0,
        0.0,
        cfg,
        &mut ledger,
    )?;
    out.fock_mismatch = mismatch;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The derivative resolver accepts SCAN / r2SCAN (the RKS, UKS and,
    /// since #492, ROKS force and stress all carry the tau terms).
    #[test]
    fn resolve_global_mgga_accepts_meta_gga() {
        for name in ["SCAN", "R2SCAN"] {
            let (xc, exx) = resolve_global_mgga(name).expect("meta-GGA accepted");
            assert_eq!(exx, 0.0);
            assert!(xc
                .funcs
                .iter()
                .any(|f| matches!(f.family(), FunctionalFamily::MetaGga)));
        }
        assert!(resolve_global_mgga("PBE").is_ok());
    }
}

#[cfg(test)]
mod force_allowlist_tests {
    use super::{check_deriv_functional, force_covers, Deriv, DerivSpin};
    use ferric_dft::libxc::xc_def_from_name;

    /// The resolver already refuses most unsupported names before the
    /// predicate runs, so each clause is pinned directly on a hand-built
    /// definition: removing the `weights` or `vv10` clause fails here.
    #[test]
    fn each_clause_of_the_force_allowlist_rejects_its_own_case() {
        let pbe0 = xc_def_from_name("PBE0").unwrap();
        assert!(force_covers(&pbe0));
        let mut weighted = xc_def_from_name("PBE0").unwrap();
        let n = weighted.funcs.len();
        weighted.weights = Some(vec![1.0; n]);
        assert!(!force_covers(&weighted), "mixing weights");
        let vv10 = xc_def_from_name("wB97X-V").unwrap();
        assert!(vv10.vv10.is_some());
        assert!(!force_covers(&vv10), "VV10 (and its meta/RSH family)");
        let mut nlc = xc_def_from_name("PBE").unwrap();
        nlc.vv10 = xc_def_from_name("wB97X-V").unwrap().vv10;
        assert!(!force_covers(&nlc), "VV10 alone");
        assert!(
            !force_covers(&xc_def_from_name("SCAN").unwrap()),
            "meta-GGA"
        );
    }

    /// The full (family x J/K x functional) acceptance table of the binding
    /// derivative gate (force and stress share it): every validated route
    /// accepted, every other refused. Mutation-tested: refusing a
    /// range-separated hybrid outside HSE06 / CAM-B3LYP at the k-point (the
    /// pre-#492 allowlist), or restoring the open-shell TPSS or the ROKS
    /// RS-GDF meta-GGA refusals, each fail a row below.
    #[test]
    fn derivative_gate_accepts_exactly_the_validated_routes() {
        use DerivSpin::{Restricted as R, RestrictedOpen as O, Unrestricted as U};
        let cam = "HYB_GGA_XC_CAM_B3LYP";
        let wb = "HYB_GGA_XC_WB97X";
        let mut ok: Vec<(DerivSpin, bool, &str)> = vec![
            (R, false, "PBE0"),
            (R, true, "PBE0"),
            (U, true, "PBE"),
            (O, true, "B3LYP"),
        ];
        for spin in [R, U, O] {
            for g in [false, true] {
                for f in ["SCAN", "r2SCAN", "R2SCAN", "TPSS"] {
                    ok.push((spin, g, f));
                }
                // Every libxc range-separated GGA hybrid at the k-point
                // (HSE06, CAM-B3LYP, wB97X, LRC-wPBE, wB97 are FD-tested).
                for f in ["HSE06", cam, wb, "HYB_GGA_XC_LRC_WPBE", "HYB_GGA_XC_WB97"] {
                    ok.push((spin, g, f));
                }
            }
        }
        for &(s, g, f) in &ok {
            check_deriv_functional(s, g, f).unwrap_or_else(|e| panic!("{s:?} {g} {f}: {e}"));
        }
        // Refused by name: VV10 range-separated hybrids, double hybrids,
        // raw meta-GGA components and hybrid meta-GGAs, on every route.
        for spin in [R, U, O] {
            for g in [false, true] {
                for f in [
                    "wB97X-V",
                    "wB97X-L-V",
                    "B2PLYP",
                    "MGGA_X_TPSS",
                    "M06-2X",
                    "r2SCAN0",
                ] {
                    assert!(
                        check_deriv_functional(spin, g, f).is_err(),
                        "{spin:?} {g} {f} must not pass the derivative allowlist"
                    );
                }
            }
        }
        // The range-separated meta-GGA LC-TMLYP: closed shell on either J/K
        // (#731), refused by name open shell.
        for g in [false, true] {
            check_deriv_functional(R, g, "HYB_MGGA_XC_LC_TMLYP").unwrap();
            for spin in [U, O] {
                let e = check_deriv_functional(spin, g, "HYB_MGGA_XC_LC_TMLYP")
                    .expect_err("open-shell LC-TMLYP derivative")
                    .to_string();
                assert!(
                    e.contains("range-separated meta-GGA force and stress"),
                    "{e}"
                );
            }
        }
        // The SCAN0 / TPSSh global hybrids: closed shell on either J/K
        // (#731); every open-shell route is refused by name, and the
        // open-shell derivative allowlist does not admit them.
        for f in ["SCAN0", "TPSSh"] {
            check_deriv_functional(R, false, f).unwrap();
            check_deriv_functional(R, true, f).unwrap();
            for (spin, g) in [(U, false), (U, true), (O, false), (O, true)] {
                let e = check_deriv_functional(spin, g, f)
                    .expect_err("hybrid meta-GGA derivative outside closed-shell dense")
                    .to_string();
                assert!(e.contains("hybrid meta-GGA force and stress"), "{f}: {e}");
            }
            assert!(!super::is_validated_mgga_open_shell(f), "{f}");
        }
        // The Gamma-point allowlist is the narrower one: wB97X runs as an
        // energy there (the k-point rows above are its 1x1x1 equivalent).
        let e = super::check_validated_rsh_deriv(wb)
            .expect_err("wB97X at Gamma")
            .to_string();
        assert!(e.contains("validated for HSE06 / CAM-B3LYP"), "{e}");
        assert!(e.contains("energy at the Gamma point"), "{e}");
        super::check_validated_rsh_deriv("HSE06").unwrap();
        super::check_validated_rsh_deriv(cam).unwrap();
        assert!(super::is_validated_rsh_deriv_k(wb) && !super::is_validated_rsh_deriv(wb));
    }

    /// The Gamma-point open-shell request gates: the UKS and ROKS
    /// range-separated force and stress on either J/K for the validated
    /// functionals (HSE06, CAM-B3LYP; the ROKS stress is the 1x1x1 k-point
    /// stress on the SCF's own exchange since #492); wB97X is refused by name;
    /// energies (no derivative) always pass. Mutation-tested: dropping the
    /// validated check fails a row below.
    #[test]
    fn gamma_open_shell_gates_split_force_from_stress() {
        use crate::dft::{check_gamma_roks_request as roks, check_gamma_uks_request as uks};
        use Deriv::{Force as F, Stress as S};
        let cam = "HYB_GGA_XC_CAM_B3LYP";
        for f in ["HSE06", cam] {
            for d in [&[][..], &[F], &[S], &[F, S]] {
                uks(f, d).unwrap_or_else(|e| panic!("{f} {d:?}: {e}"));
            }
            // The ROKS force and stress (the 1x1x1 k-point ROKS stress on the
            // SCF's own exchange, `gamma_rsh::gamma_roks_rsh_stress`, #492).
            for d in [&[][..], &[F], &[S], &[F, S]] {
                roks(f, d).unwrap_or_else(|e| panic!("ROKS {f} {d:?}: {e}"));
            }
        }
        for d in [&[F][..], &[S]] {
            let e = uks("HYB_GGA_XC_WB97X", d).expect_err("wB97X").to_string();
            assert!(e.contains("validated for HSE06 / CAM-B3LYP"), "{e}");
        }
        let e = roks("HYB_GGA_XC_WB97X", &[F])
            .expect_err("wB97X")
            .to_string();
        assert!(e.contains("validated for HSE06 / CAM-B3LYP"), "{e}");
        // Non-RSH names keep their own gates: PBE0 passes; the pure SCAN /
        // r2SCAN / TPSS pass with an energy, a force and a stress on both
        // routes (#498, #492: the routed 1x1x1 derivative, anchored in
        // tests/pbc_gamma_open_mgga_derivs.rs); any other meta-GGA (a raw
        // component name) is refused by name, energy included.
        uks("PBE0", &[F, S]).unwrap();
        roks("PBE0", &[F, S]).unwrap();
        for f in ["SCAN", "r2SCAN", "TPSS"] {
            for d in [&[][..], &[F][..], &[S]] {
                uks(f, d).unwrap_or_else(|e| panic!("UKS {f} {d:?}: {e}"));
                roks(f, d).unwrap_or_else(|e| panic!("ROKS {f} {d:?}: {e}"));
            }
        }
        for (route, e) in [
            ("UKS", uks("MGGA_X_TPSS", &[])),
            ("ROKS", roks("MGGA_X_TPSS", &[])),
        ] {
            let e = e.expect_err("raw TPSS").to_string();
            assert!(
                e.contains(&format!(
                    "MGGA_X_TPSS: unsupported at the Gamma-point {route}"
                )),
                "{route}: {e}"
            );
        }
    }
}
