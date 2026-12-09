//! Two-electron derivative of the k-point RS-GDF energy for the k-point
//! forces ([`crate::kgrad`]) — the Rust port of
//! `reference/pbc/pbc_kgrad_gdf.py` (FINDINGS "Iteration 21 (Python, k-point
//! RHF/UHF forces)", item 6).
//!
//! # What is differentiated
//!
//! Per momentum-transfer class q and `k' ` (`k = k' − q`), with `J3`, `J2(q)`
//! EXACTLY as [`super::KRsGdf::build`] forms them (the same private helpers,
//! every q class built explicitly — the energy's time-reversal fill is
//! anchored to that at 5.8e-15):
//!
//! ```text
//! E_2e = Σ_q tr[f(J2(q)) H(q)],   f = U diag(1/s kept, 0 dropped) U^H
//! H(q) = ½ ρ ρ^H [q = 0] − (1/2N_k²) Σ_{k'} Σ_s tr[J3_P D_s(k') J3_Q^H D_s(k)]
//! ρ_P  = (1/N_k) Σ_k tr[J3^{kk}_P D(k)]
//! dE_2e = Re Σ_q Σ_{k'} Σ_P tr[dJ3_P Z^{k'}_P] + Re Σ_q tr[Wm(q) dJ2(q)]
//! Z^{k'}_P = −(1/N_k²) Σ_Q conj(f)_PQ T^{k'}_Q + [q = 0] conj(c_P) D(k')/N_k,
//!            T_Q = Σ_s D_s(k') J3_Q^H D_s(k),  c = f ρ
//!            (q = 0: Z → ½(Z + Z^H) in (l, m), the derivative of the energy's
//!            J3 Hermitisation)
//! Wm(q) = U (Lo ∘ U^H H U) U^H     (complex Daleckii–Krein; Lo kept–kept
//!          −f_i f_j, kept–dropped (f_i − f_j)/(s_i − s_j), dropped–dropped 0 —
//!          the FULL Loewner form, so an active lindep cut at any q is handled)
//! ```
//!
//! # Derivative integrals
//!
//! * SR `J3`: q- and k-independent 3-centre erfc derivatives, walked ONCE
//!   (the energy's pair images and screen) and contracted with the
//!   phase-folded `Re Zbin[r_L, r_T] = Re Σ_q Σ_{k'} e^{ik'·t_{r_L}}
//!   e^{−iq·t_{r_T}} Z^{k'}` (the energy's phases on the same residue bins).
//! * SR `J2`: the 2-centre erfc derivative walk, weight
//!   `Re Σ_q e^{iq·t_r} Wm(q)ᵀ` per aux-image residue; `d/dQ = −d/dP`.
//! * LR per q on the FULL `{G + q}` set (the energy's half sets at TRIM q are
//!   the same sum): orbital centres through the residue-resolved pair-FT
//!   derivative ([`crate::pair_ft::residues::pair_ft_deriv_residues_chunked`],
//!   ket `−iK p − Qb`), aux centres `d conj(X_P)/dC = +iK conj(X_P)`, metric
//!   `d conj(X_P)/dC_P = +iK conj(X_P)`, `dX_Q/dC_Q = −iK X_Q`.
//! * G = 0 (q = 0 only): `J3 −= c0 q_P S(k)` enters through `dS` as
//!   `M_g0(k) = −c0 Σ_P q_P Z^k_P`, returned per k for the caller's
//!   phase-weighted overlap-derivative pass (NO `1/N_k`: `Z` carries it).
//!
//! # Range split
//!
//! A build with [`crate::rsgdf::RsGdfConfig::range_split`] is differentiated
//! along the same partition (FINDINGS "Iteration 26", k-point part; `split`'s
//! `ksplit`): the SR derivative walks follow the kept calls / compact pairs
//! (ordered-parallel, no separate serial oracle), the full-pair LR pass takes
//! the weight `conj(v_LR X + v_SR X_s)` at `|K| = |G + q|`, a NEW smooth-pair
//! residue pass the weight `conj(v_SR X_c)`, the metric the three split J2
//! terms, and `M_g0 = −c0 Σ_P q^c_P Z_P` enters through `d(S − S_ss)`: the
//! caller subtracts the image-resolved smooth-overlap derivative
//! ([`KFitGrad::smooth_g0`]). `Wm(q)` is Hermitised before use (exact:
//! `Re tr[Wm dJ2h] = Re tr[½(Wm + Wm^H) dJ2]` for the Hermitised metric;
//! the `v_SR`-weighted terms amplify its roundoff asymmetry, FINDINGS (e)).
//!
//! # Strain
//!
//! [`kpoint_fit_strain`] runs the SAME per-q passes (rebuilt `J2(q)`, `J3`,
//! `Z`, `Wm`, the phase bins `Zbin`, `Wmbin`) and contracts them with the
//! strain derivative instead of the nuclear one, at fixed `Z`, `Wm`. k-points
//! sit at FIXED fractional coordinates, so every Bloch / aux-image phase is
//! strain-invariant and the bins are reused unchanged:
//!
//! * SR: the ordered-parallel strain walks of [`crate::rsgdf::strain`]
//!   ([`sr3_strain_with`], [`sr2_strain_with`]) with the bin of each `(L, T)`
//!   / `T`: `∂_A,x (A − C′)_z + ∂_B′,x (B′ − C′)_z` per triplet.
//! * LR per q on `K = G + q`: `(1/Ω) Σ_K [dv φ + v dφ]` with `φ3 = Re Σ_r
//!   p_r · Zr conj(X)`, `φ2 = Re Σ conj(X) Wmᵀ X`, `dv = v′(K²)(−2 K_a K_b)`,
//!   the residue pair-FT strain kernel for `dp_r` and
//!   [`crate::rsgdf::strain::aux_ft_strain_shells`] for `dX`; `−δ E` of both
//!   LR energies.
//! * G = 0: `−δ E_g0` with `E_g0 = Re Σ_k tr[S(k) M_g0(k)]` (`c0 ∝ 1/Ω`),
//!   the `J3` overlap part through the caller's `dS` pass, and `+δ c0 qᵀ
//!   Wm(0) q` for `J2` (constant under atom motion).
//!
//! A range-split build runs the split twins of the same passes
//! (`split::kstrain`: the moved-aux and smooth-pair LR strain at `|K| =
//! |G + q|`, the plan's kept-call SR strain walks) with the kept `(q_c, S −
//! S_ss)` G = 0 inputs; the caller subtracts the smooth-overlap virial
//! ([`KFitGrad::smooth_g0`]).
//!
//! # Column rotation
//!
//! When the energy build ran the rotated SR 3-centre walk
//! ([`super::KRsGdfStats::sr_rotated_columns`] > 0) the derivative differentiates
//! THAT energy: the rebuilt SR `J3` bins are the rotated walk's back-transformed
//! bins (so `Z`, `Wm` and the Fock rebuild see the energy's own `B`), and the
//! SR 3-centre derivative / strain walks run on the rotated orbital shells (and
//! the split plan's rotated pieces) against the forward-transformed bins
//! `Zbin'[r_L, r_T][mn] = Σ_{μν} T_μm T_νn Zbin[r_L, r_T][μν]` (`T` is real,
//! geometry- and k-independent, so it acts on each residue bin separately and
//! commutes with the phase folding). The metric, LR and G = 0 pieces stay on
//! the parent basis. The config must say what the build ran: a rotated build
//! over an `Off` config, an explicit `On` over an unrotated build of a basis
//! that rotates, a different rotated-column count and a rotation mutant are
//! typed errors. A basis with nothing to rotate is the unrotated code bit for
//! bit.
//!
//! # Attenuated fit
//!
//! [`FitMode::Attenuated`] differentiates the range-separated build's
//! attenuated fit of `erf(ωr)/r` (`klr`'s `build_attenuated`): the same per-q
//! passes with the Stage at `ω` and the K set `|K| <= 2ω√ln(1/ε)`, and
//! nothing else. It has no SR bins or walks, no column rotation, no range
//! split, no `c0` G = 0 terms (`M_g0 = 0`, no `qᵀ Wm q` volume term) and no
//! Coulomb part (the attenuated fit carries exchange only); at q = 0 `Z` is
//! still Hermitised (the energy's `J3` Hermitisation). A q class the build
//! left empty (no K vector inside the cut, or every metric eigenvalue under
//! lindep with negligible kernel weights, `klr`'s `fit_block`) contributes
//! exactly zero and is skipped. The rebuilt `B` is checked against the
//! attenuated fit as for the plain one, so a derivative staged at another `ω`
//! or cut is refused.
//!
//! # Conditioning
//!
//! `f(J2)` is never formed as a matrix. Kept metric eigenvalues just above
//! lindep (`s_min` ~ 1e-10) make `U diag(f) U^H` carry `1/s_min` in every
//! entry, and its rounding (`ε/s_min`) then leaks into the well-conditioned
//! directions of `Z` and `c`; forming `H` in the aux basis and rotating it
//! afterwards loses `ε‖H‖` to cancellation in the near-null rows, which the
//! Loewner factor `f_i f_j` amplifies by `1/s_min²`. Both make the force
//! roundoff-limited while the energy (built from `B = s^{-1/2} U^H J3`) is
//! not (#512). So `J3` and `T` are rotated into the eigenbasis first, `U^H H
//! U` is accumulated there, `Z = ((T U) ∘ f) U^H` and `c = U (f ∘ U^H ρ)`:
//! the same function, with the near-null error confined to the near-null
//! directions, where `dJ` is small. It costs 4 instead of 2 `n² naux²` GEMMs
//! per `(q, k')` (TRI2 fixed-density fit force: 1.64 vs 1.63 s plain, within
//! run-to-run noise). The Gamma-point path (`rsgdf::deriv`)
//! already has this form (`W = U s^{-1/2}`). Prototype
//! `prototypes/pbc/kgrad_conditioning.py` (exact-integral s-only model): the
//! error against the exact-arithmetic gradient falls from 1.0e-5 to 8.5e-10
//! at `s_min` 9e-11, the floor set by rounding the integrals themselves.
//!
//! # No exchange
//!
//! With no exchange terms (`exch` empty: a functional with no exact
//! exchange, or a range-separated build whose full-Coulomb fit carries none)
//! only the q = 0 class of the plain fit carries anything: `H(q)`, `Z(q)`
//! and hence `Wm(q)` and every SR / LR / strain contraction of a q ≠ 0 class
//! are built from the exchange term alone (the Coulomb `ρ ρ^H`, `c`, `M_g0`
//! and `qᵀ Wm q` terms are q = 0 only). The plain fit then runs the q = 0
//! class alone, which also accepts a [`super::KRsGdf::build_coulomb_only`]
//! build. The force and strain are bit-identical to the every-class loop (a
//! skipped class only added zeros; `tests/pbc_kderiv_no_exchange.rs`,
//! against the [`KFitMutation::all_q`] oracle). The build's per-q records
//! supply the skipped classes' dropped counts; their `‖B‖` and kept-count
//! checks are not run (a Coulomb-only build has no such classes).
//!
//! # Scope
//!
//! Aux centres must be the cell's atoms (no `aux_jac`); the energy build must
//! be the production one (`G0Handling::Consistent`, no mutation other than
//! `NoTimeReversal`, range split `Production` only). The rebuilt per-q `B` is checked against the given
//! [`super::KRsGdf`] (kept counts per q and `‖B(k,k')‖_F` to 1e-8 relative):
//! a force for a different build is refused, not returned.

use super::{
    aux_charges, g0_inputs, hermitize_pairs, lr_accumulate_q_any, lr_kvectors, sr_bins_rotated,
    subtract_g0_three_index, KPairWalk, KRsGdf, KRsGdfConfig, KRsGdfMutation,
};
use crate::budget::{bytes_of, Ledger};
use crate::hcore::{gvector_list_bytes, G_CHUNK_BYTES};
use crate::kpts::{lattice_coords, unit_root, KPointMesh};
use crate::kscf::eigh_herm;
use crate::lattice::Cell;
use crate::ordered::window_budget;
use crate::pair_ft::residues::{
    pair_ft_deriv_residues_chunked, pair_ft_strain_residues_chunked, residue_coords, residue_index,
};
use crate::pair_ft::{PairFtStrainTerms, DEFAULT_PAIR_FT_THRESH};
use crate::rsgdf::deriv::{sr2_force, sr3_force, Y3};
use crate::rsgdf::split::SplitPlan;
use crate::rsgdf::strain::{aux_ft_strain_shells, sr2_strain_with, sr3_strain_with};
use crate::rsgdf::{
    aux_ft_shells, check_obs_on_cell, dot3, gshells, pair_image_radius, require_pure_aux,
    sr3_rotation, subtract_g0, G0Handling, LatticeWalker, RsGdfConfig, SplitG0, Sr3Rotation, Stage,
    ENGINE_PRECISION,
};
use crate::sr_rotation::{ColumnRotationMutant, DerivRotMutant, RotatedBasis};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::operator::Operator;
use ndarray::{Array1, Array2, Array3};
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::f64::consts::PI;

/// TEST-ONLY defects of the column-rotated derivative walks at k (module doc,
/// "Column rotation"); all off in production.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct KRotDefect {
    /// A defect of the forward transform `Tᵀ W T` (fit bins and, through
    /// the callers, the hcore weights).
    pub(crate) deriv: DerivRotMutant,
    /// Fit: the weight's AO pair read transposed (`W[νμ]`).
    pub(crate) swap_pair: bool,
    /// Fit: the transformed bins assigned to the reversed residue order.
    pub(crate) fit_wrong_residue: bool,
    /// The derivative walks run UNROTATED although the energy ran rotated
    /// (the pre-rotation behaviour; fit and, through the callers, hcore).
    pub(crate) off: bool,
    /// The hcore SR derivative walk alone runs unrotated (the fit stays
    /// rotated).
    pub(crate) hcore_off: bool,
}

/// The column-rotation test defects a k-point force / stress mutation enum
/// can request (mapped to a [`KRotDefect`] by [`KRotKind::defect`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KRotKind {
    /// No `T` in the forward transform (rotated walk, unrotated weights).
    DropT,
    /// `T` where `Tᵀ` belongs.
    UseT,
    /// Only the first AO index transformed.
    OneSided,
    /// Off-diagonal `T_ks` with the wrong sign.
    FlipSign,
    /// Fit weights read with the AO pair transposed.
    SwapPair,
    /// Fit bins assigned to the reversed residue order.
    FitWrongResidue,
    /// hcore weights assigned to the reversed residue order.
    HcoreWrongResidue,
    /// Derivative walks unrotated although the energy rotated.
    Off,
    /// Only the hcore SR derivative walk unrotated.
    HcoreOff,
}

impl KRotKind {
    /// The [`KRotDefect`] of an optional kind (all off for `None`).
    pub(crate) fn defect(k: Option<Self>) -> KRotDefect {
        let mut d = KRotDefect::default();
        match k {
            Some(Self::DropT) => d.deriv = DerivRotMutant::DropT,
            Some(Self::UseT) => d.deriv = DerivRotMutant::UseT,
            Some(Self::OneSided) => d.deriv = DerivRotMutant::OneSided,
            Some(Self::FlipSign) => d.deriv = DerivRotMutant::FlipSign,
            Some(Self::SwapPair) => d.swap_pair = true,
            Some(Self::FitWrongResidue) => d.fit_wrong_residue = true,
            Some(Self::Off) => {
                d.off = true;
                d.hcore_off = true;
            }
            Some(Self::HcoreOff) => d.hcore_off = true,
            Some(Self::HcoreWrongResidue) | None => {}
        }
        d
    }
}

/// The hcore SR walk's per-residue weights `w[r]` forward-transformed onto
/// the rotated shells, `Tᵀ w[r] T` (`None` without a rotation, or under the
/// [`KRotDefect::off`] defect, when the caller walks the parent shells).
/// `wrong_residue` is the `HcoreWrongResidue` defect.
pub(crate) fn rotate_hcore_weights(
    rot: Option<&RotatedBasis>,
    defect: KRotDefect,
    wrong_residue: bool,
    w: &[Array2<f64>],
) -> Option<Vec<Array2<f64>>> {
    let r = rot.filter(|_| !defect.hcore_off)?;
    let tr = r.ao_transpose(defect.deriv);
    let mut out: Vec<Array2<f64>> = w.par_iter().map(|m| tr.matrix(m)).collect();
    if wrong_residue {
        out.reverse();
    }
    Some(out)
}

/// TEST-ONLY defects of the fitted derivative (set by
/// [`crate::kgrad::KGradMutation`]).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct KFitMutation {
    /// Column-rotation defects.
    pub(crate) rot: KRotDefect,
    /// `e^{+iq·T}` on the SR aux images of `dJ3` (the energy has `e^{−iq·T}`).
    pub(crate) aux_phase: bool,
    /// Drop `Σ Wm dJ2` (SR and LR).
    pub(crate) no_metric: bool,
    /// Drop the `J3` G = 0 term `M_g0`.
    pub(crate) no_g0: bool,
    /// NOT a defect: the frozen serial SR derivative walks (bit-identity
    /// oracle of the ordered-parallel ones; unsplit builds only).
    pub(crate) serial_sr: bool,
    /// Range split: the moved blocks' derivative weights with the Gamma
    /// kernel `v_SR(|K − q|)` (the energy rebuild keeps `v_SR(|K|)`).
    pub(crate) split_gamma_kernel: bool,
    /// Range split: `M_g0` with every aux charge `q` instead of `q_c` (the
    /// caller also drops the smooth-overlap derivative: the unsplit G = 0
    /// term).
    pub(crate) split_full_g0: bool,
    /// Strain only: the LR `K` set built as `G − q` instead of `G + q`.
    pub(crate) lr_wrong_q: bool,
    /// Strain only: the kept-dropped entries of the Loewner matrix zeroed
    /// (they vanish for an exact null vector but not for a near-dependent
    /// dropped mode).
    pub(crate) no_loewner_kd: bool,
    /// Strain only, UHF: the fitted exchange `Z` built from `D_α J3^H D_β +
    /// D_β J3^H D_α` instead of each spin with itself.
    pub(crate) cross_spin: bool,
    /// Hybrid scale defect: the Coulomb pieces of the fit gradient (the
    /// `ρ ρ^H` part of `H`, the `c` part of `Z`, hence `M_g0`) multiplied by
    /// this factor (production: `None`).
    pub(crate) coulomb_scale: Option<f64>,
    /// Attenuated mode only: the plain fit's `J3` G = 0 term kept in the
    /// derivative (`M_g0 = −c0(ω) Σ_P q_P Z_P`; the attenuated energy has no
    /// `c0`).
    pub(crate) keep_c0: bool,
    /// NOT a defect: every q class of the plain fit runs even with no
    /// exchange terms (the loop before the q ≠ 0 skip, module doc "No
    /// exchange"; the skip's bit-identity oracle, full builds only).
    pub(crate) all_q: bool,
}

/// Which fit a derivative differentiates (module doc, "Attenuated fit").
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum FitMode {
    /// The plain full-Coulomb RS-GDF fit ([`super::KRsGdf::build`]).
    Coulomb,
    /// The attenuated fit of `erf(ωr)/r` at `omega` with the Gaussian cut
    /// `gcut` the build used.
    Attenuated { omega: f64, gcut: f64 },
}

/// `3 × 3` strain tensor.
pub(in crate::rsgdf) type Mat3 = [[f64; 3]; 3];

/// Which terms of the fitted strain are included (production sets every
/// field; the k stress mutation seams clear one each).
#[derive(Debug, Clone, Copy)]
pub(crate) struct KFitStrainTerms {
    /// Pair-FT parts (basis centres, G shape).
    pub(crate) pair: PairFtStrainTerms,
    /// The G-shape strain of the kernel `v(K)` and of the aux FT.
    pub(crate) g_shape: bool,
    /// The `−δ E_LR` volume terms of both LR parts.
    pub(crate) volume: bool,
    /// Image translations in the SR pair vectors.
    pub(crate) images: bool,
    /// Aux-FT strain in `J3` / in `J2`.
    pub(crate) aux_ft3: bool,
    pub(crate) aux_ft2: bool,
    /// Range split: the SR kernel-weight strain `dv_SR(|K|)/dε` of the moved
    /// blocks (`false`: the `SplitNoSrKernelStrain` mutant).
    pub(crate) sr_kernel: bool,
    /// Range split: the smooth-pair `dP̄_ss` / `dX_c` strain terms (`false`:
    /// the `SplitNoSmoothPair` mutant).
    pub(crate) smooth_pair: bool,
    /// Range split: the G = 0 volume terms with the KEPT `(q_c, S − S_ss)`
    /// (`false`: the full `(q, S)`, the `SplitFullG0` mutant).
    pub(crate) kept_g0: bool,
    /// Range split: the sign of the SR kernel slope flipped (the
    /// `SplitFlipSrSlope` mutant).
    pub(crate) flip_slope: bool,
    /// Range split: the smooth-pair energy in the `−δ E_LR` volume term
    /// (`false`: the `SplitNoSmoothVolume` mutant).
    pub(crate) smooth_volume: bool,
}

/// The fitted two-electron strain pieces (each `dE/dε`, Hartree per cell, at
/// FIXED `Z` / `Wm`).
pub(crate) struct KFitStrain {
    pub(crate) j3_sr: Mat3,
    pub(crate) j3_lr: Mat3,
    pub(crate) j2_sr: Mat3,
    pub(crate) j2_lr: Mat3,
    /// `−δ E_g0`, `E_g0 = Re Σ_k tr[S(k) M_g0(k)]` the `J3` G = 0 energy.
    pub(crate) j3_g0_volume: Mat3,
    /// `+δ c0 qᵀ Wm(0) q`.
    pub(crate) j2_g0_volume: Mat3,
}

/// The LR strain accumulators over the q classes.
#[derive(Default)]
pub(in crate::rsgdf) struct LrStrainAcc {
    pub(in crate::rsgdf) s3: Mat3,
    pub(in crate::rsgdf) s2: Mat3,
    pub(in crate::rsgdf) e3: f64,
    pub(in crate::rsgdf) e2: f64,
}

/// The fitted two-electron force pieces. Orbital parts per cell atom; aux
/// parts per aux FUNCTION (`naux × 3`, folded by the caller).
pub(crate) struct KFitGrad {
    pub(crate) orb_sr: Array2<f64>,
    pub(crate) orb_lr: Array2<f64>,
    pub(crate) aux_sr: Array2<f64>,
    pub(crate) aux_lr: Array2<f64>,
    pub(crate) metric_sr: Array2<f64>,
    pub(crate) metric_lr: Array2<f64>,
    /// `M_g0(k)` per mesh point, `(n, n)` in the `tr[dS M]` layout.
    pub(crate) mg0: Vec<Array2<C64>>,
    /// Largest number of metric eigenvalues dropped at any q.
    pub(crate) n_dropped_max: usize,
    /// max relative `|‖B_rebuilt‖_F − ‖B_given‖_F|` over (k, k').
    pub(crate) b_norm_mismatch: f64,
    pub(crate) n_sr3: usize,
    pub(crate) n_sr2: usize,
    /// Orbital columns the SR 3-centre derivative walk ACTUALLY ran rotated
    /// (0 = the unrotated walk); the callers check it against the build's.
    pub(crate) rotated_columns: usize,
    pub(crate) n_chunks: usize,
    pub(crate) n_k_lr: usize,
    /// Range split: the smooth-piece overlap over the build's pair images,
    /// whose derivative the caller contracts with the phase-folded `M_g0`
    /// and SUBTRACTS (`J3 −= c0 (S − S_ss) q_c`); `None` unsplit.
    pub(crate) smooth_g0: Option<SplitG0>,
    /// Strain mode only ([`kpoint_fit_strain`]): the strain pieces (the force
    /// fields above are then zero).
    pub(crate) strain: Option<KFitStrain>,
}

/// The LR (K ≠ 0) force accumulators of the k-point fit derivative: per
/// parent AO (orbital centres), per aux function (J3 aux centres) and the
/// metric.
pub(in crate::rsgdf) struct KLrForce {
    pub(in crate::rsgdf) orb_ao: Vec<[f64; 3]>,
    pub(in crate::rsgdf) aux: Array2<f64>,
    pub(in crate::rsgdf) metric: Array2<f64>,
}

impl KLrForce {
    /// All-zero accumulators for `n` parent AOs and `naux` aux functions.
    fn zeros(n: usize, naux: usize) -> Self {
        Self {
            orb_ao: vec![[0.0; 3]; n],
            aux: Array2::zeros((naux, 3)),
            metric: Array2::zeros((naux, 3)),
        }
    }

    /// Orbital centres at column `gi`, `K = kvec` (range-split passes): per
    /// residue `r`, `yv = Z_r · wcv` (`wcv` = the conjugated per-aux weight),
    /// bra `Qb`, ket `−iK p − Qb`; the pair basis's AO `m` is parent AO
    /// `ao_map[m]` (`None`: the parent basis). Returns
    /// `aZ_P = Σ_r Σ_ml Z_r[ml, P] p_r[ml]` for the aux term.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::rsgdf) fn add_orbital(
        &mut self,
        zr: &[Array2<C64>],
        p: &[Array3<C64>],
        qd: &[[Array3<C64>; 3]],
        gi: usize,
        kvec: &[f64; 3],
        wcv: &Array1<C64>,
        ao_map: Option<&[usize]>,
    ) -> Array1<C64> {
        let nb = p[0].dim().0;
        let zero = C64::new(0.0, 0.0);
        let mut az = Array1::<C64>::zeros(wcv.len());
        let parent = |m: usize| ao_map.map_or(m, |a| a[m]);
        for (r, zrr) in zr.iter().enumerate() {
            let yv = zrr.dot(wcv);
            let pr = &p[r];
            let pv = Array1::from_shape_fn(nb * nb, |ml| pr[[ml / nb, ml % nb, gi]]);
            az += &zrr.t().dot(&pv);
            for m in 0..nb {
                for l in 0..nb {
                    let wv = yv[m * nb + l];
                    if wv == zero {
                        continue;
                    }
                    let pz = pr[[m, l, gi]];
                    let (pm, pl) = (parent(m), parent(l));
                    for xx in 0..3 {
                        let qb = qd[r][xx][[m, l, gi]];
                        self.orb_ao[pm][xx] += (qb * wv).re;
                        let qk = C64::new(0.0, -kvec[xx]) * pz - qb;
                        self.orb_ao[pl][xx] += (qk * wv).re;
                    }
                }
            }
        }
        az
    }

    /// Aux centres of `J3` (range-split passes): `Re[wcv_P · iK · aZ_P]`.
    pub(in crate::rsgdf) fn add_aux(
        &mut self,
        wcv: &Array1<C64>,
        az: &Array1<C64>,
        kvec: &[f64; 3],
    ) {
        for pp in 0..wcv.len() {
            for xx in 0..3 {
                let ik = C64::new(0.0, kvec[xx]);
                self.aux[(pp, xx)] += (wcv[pp] * ik * az[pp]).re;
            }
        }
    }
}

/// Row-major `(n, n)` view of column `p` of a `(n², naux)` J3/Z block.
fn column_matrix(x: &Array2<C64>, p: usize, n: usize) -> Array2<C64> {
    Array2::from_shape_fn((n, n), |(m, l)| x[(m * n + l, p)])
}

/// Loewner (Daleckii–Krein) matrix of `f(s) = 1/s` (kept) / 0 (dropped).
fn loewner(s: &[f64], keep: &[bool], zero_kd: bool) -> (Vec<f64>, Array2<f64>) {
    let na = s.len();
    let f: Vec<f64> = (0..na)
        .map(|i| if keep[i] { 1.0 / s[i] } else { 0.0 })
        .collect();
    let lo = Array2::from_shape_fn((na, na), |(i, j)| {
        if keep[i] && keep[j] {
            -f[i] * f[j]
        } else {
            let ds = s[i] - s[j];
            if zero_kd || ds.abs() < 1e-300 {
                0.0
            } else {
                (f[i] - f[j]) / ds
            }
        }
    });
    (f, lo)
}

/// Conjugate transpose.
fn herm(m: &Array2<C64>) -> Array2<C64> {
    m.t().mapv(|z| z.conj())
}

/// The k-point RS-GDF two-electron force pieces (module doc). `d_total[k]`
/// is `D(k)` (both spins); `exch` the exchange terms `Σ_s D_s X D_s =
/// Σ_(c, D) c·D X D` per k (restricted `[(½, D)]`, unrestricted
/// `[(1, D_α), (1, D_β)]`). `s_k` must be the `S(k)` the build used.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kpoint_fit_gradient(
    gdf: &KRsGdf,
    cfg: &KRsGdfConfig,
    cell: &Cell,
    obs: &PreparedBasis,
    aux: &PreparedBasis,
    mesh: &KPointMesh,
    s_k: &[Array2<C64>],
    d_total: &[Array2<C64>],
    exch: &[(f64, &[Array2<C64>])],
    (mode, mutation): (FitMode, KFitMutation),
    ledger: &mut Ledger,
) -> Result<KFitGrad, FerricError> {
    kpoint_fit_core(
        gdf,
        cfg,
        (cell, obs, aux, mesh),
        s_k,
        (d_total, exch),
        (mode, mutation),
        None,
        ledger,
    )
}

/// The k-point RS-GDF STRAIN pieces (module doc, "Strain"): the same per-q
/// passes as [`kpoint_fit_gradient`] (same rebuilt fit, same `Z`, `Wm`, phase
/// bins) with the derivative walks replaced by their strain twins (range
/// split included).
#[allow(clippy::too_many_arguments)]
pub(crate) fn kpoint_fit_strain(
    gdf: &KRsGdf,
    cfg: &KRsGdfConfig,
    cell: &Cell,
    obs: &PreparedBasis,
    aux: &PreparedBasis,
    mesh: &KPointMesh,
    s_k: &[Array2<C64>],
    d_total: &[Array2<C64>],
    exch: &[(f64, &[Array2<C64>])],
    (mode, mutation): (FitMode, KFitMutation),
    terms: KFitStrainTerms,
    ledger: &mut Ledger,
) -> Result<KFitGrad, FerricError> {
    kpoint_fit_core(
        gdf,
        cfg,
        (cell, obs, aux, mesh),
        s_k,
        (d_total, exch),
        (mode, mutation),
        Some(terms),
        ledger,
    )
}

/// The geometry of a fit derivative: cell, orbital and aux bases, mesh.
type FitGeom<'a> = (
    &'a Cell,
    &'a PreparedBasis,
    &'a PreparedBasis,
    &'a KPointMesh,
);

#[allow(clippy::too_many_arguments)]
fn kpoint_fit_core(
    gdf: &KRsGdf,
    cfg: &KRsGdfConfig,
    (cell, obs, aux, mesh): FitGeom<'_>,
    s_k: &[Array2<C64>],
    (d_total, exch): (&[Array2<C64>], &[(f64, &[Array2<C64>])]),
    (mode, mutation): (FitMode, KFitMutation),
    strain: Option<KFitStrainTerms>,
    ledger: &mut Ledger,
) -> Result<KFitGrad, FerricError> {
    let who = if strain.is_some() {
        "k-point RS-GDF stress"
    } else {
        "k-point RS-GDF forces"
    };
    let g = &cfg.gdf;
    check_fit_inputs(gdf, cfg, cell, obs, aux, mesh, s_k, d_total, exch)?;
    if let FitMode::Attenuated { omega, gcut } = mode {
        let geom = (cell, obs, aux, mesh);
        return attenuated_fit_core(
            gdf,
            g,
            geom,
            (s_k, d_total, exch),
            (omega, gcut),
            (mutation, strain),
            ledger,
        );
    }
    // The config / build rotation consistency is checked BEFORE any pass.
    let rotation = fit_rotation(gdf, g, (cell, obs, aux), mutation.rot.off, who)?;
    let n = obs.nbasis();
    let n2 = n * n;
    let naux = aux.nbasis();
    let nk = mesh.nk();
    let st = Stage {
        cell,
        obs,
        aux,
        obs_sh: gshells(obs, "k-point RS-GDF orbital basis")?,
        aux_sh: gshells(aux, "k-point RS-GDF aux basis")?,
        omega: g.omega,
        thresh: g.precision,
        sr_screen: g.sr_screen,
        walker: LatticeWalker::new(cell),
    };
    let mod_l = mesh.residue_moduli();
    let mod_t = mesh.n();
    let rl = mod_l[0] * mod_l[1] * mod_l[2];
    let rt = mod_t[0] * mod_t[1] * mod_t[2];
    let sat = |xs: &[usize]| xs.iter().fold(1u64, |a, &x| a.saturating_mul(x as u64));

    ledger.reserve(
        &format!("{who}: SR residue bins (R_L = {rl}, R_T = {rt}, naux = {naux}, nao = {n})"),
        bytes_of(
            sat(&[rt, naux, naux]).saturating_add(sat(&[rl, rt, n2, naux])),
            8,
        ),
    )?;
    ledger.reserve(
        &format!("{who}: phase-folded derivative weights Zbin + Wm bins"),
        bytes_of(
            sat(&[rl, rt, n2, naux]).saturating_add(sat(&[rt, naux, naux])),
            8,
        ),
    )?;
    // `2 n² naux` for the rotated `T U` and `J3 conj(U)` is a conservative
    // upper bound: the live set per k' is still two n² × naux arrays at a time.
    // Cost: 4 instead of 2 n² naux² GEMMs per (q, k') (module doc "Conditioning").
    ledger.reserve(
        &format!(
            "{who}: per-q working set (J3, T, Z per k' (N_k = {nk}), rotated T and J3, R_L \
             residue folds, metric)"
        ),
        bytes_of(
            sat(&[3, nk, n2, naux])
                .saturating_add(sat(&[2, n2, naux]))
                .saturating_add(sat(&[2, rl, n2, naux]))
                .saturating_add(sat(&[8, naux, naux])),
            16,
        ),
    )?;
    let rpair = pair_image_radius(&st, g.precision);
    ledger.reserve(
        &format!("{who}: pair-image list (r_pair = {rpair:.2} Bohr)"),
        bytes_of(cell.translation_count_bound(rpair)?, 24),
    )?;
    let images = cell.translations(rpair)?;
    let plan = SplitPlan::for_kpoint(&st, g, &images, (rl, nk), ledger)?;
    let gcut = 2.0 * g.omega * (1.0 / g.precision).ln().sqrt();
    let qmax = (0..nk)
        .map(|iq| {
            let q = mesh.q_class(iq).0;
            dot3(&q, &q).sqrt()
        })
        .fold(0.0_f64, f64::max);
    ledger.reserve(
        &format!("{who}: LR K list (|K| <= {gcut:.3}, |q| <= {qmax:.3})"),
        gvector_list_bytes(cell, gcut + qmax)?.saturating_mul(3),
    )?;

    // --- The energy's SR bins (same walk, same order; the kept calls of a
    // range split) and G = 0 inputs.
    let ((j2res, j3res, _, _), _) = sr_bins_rotated(
        (&st, plan.as_ref(), rotation.as_ref(), cfg.mutation),
        &images,
        (mod_l, mod_t),
        ledger,
        KPairWalk::S2(None),
    )?;
    let (qv, s_kept) = g0_inputs(&st, plan.as_ref(), &images, mesh, s_k)?;
    // M_g0's charges: the build's (q_c with a split), or every aux charge
    // under the SplitFullG0 mutant.
    let q_g0 = if mutation.split_full_g0 {
        aux_charges(&st)
    } else {
        qv.clone()
    };
    let phk: Vec<Vec<C64>> = (0..nk)
        .map(|k| {
            (0..rl)
                .map(|r| mesh.phase(k, residue_coords(r, mod_l)))
                .collect()
        })
        .collect();
    let ctx = FitCtx {
        st: &st,
        gdf,
        g,
        mesh,
        plan: plan.as_ref(),
        j2res: &j2res,
        j3res: &j3res,
        qv: &qv,
        q_g0: &q_g0,
        s_g0: s_kept.as_deref().unwrap_or(s_k),
        s_full: s_k,
        phk: &phk,
        d_total,
        exch,
        mutation,
        strain,
        gcut,
        c0: PI / (g.omega * g.omega * cell.volume()),
        mode: FitMode::Coulomb,
    };
    let mut acc = FitAcc {
        zbin: (0..rl * rt).map(|_| Array2::zeros((n2, naux))).collect(),
        wmbin: (0..rt).map(|_| Array2::zeros((naux, naux))).collect(),
        lr: KLrForce::zeros(n, naux),
        lr_strain: LrStrainAcc::default(),
        qwq: 0.0,
        mg0: (0..nk).map(|_| Array2::zeros((n, n))).collect(),
        n_dropped_max: 0,
        b_norm_mismatch: 0.0,
        n_chunks: 0,
        n_k_lr: 0,
    };
    // No exchange: only the q = 0 class carries anything (module doc "No
    // exchange"); the skipped classes' dropped counts come from the build.
    if mutation.all_q && gdf.is_coulomb_only() {
        return Err(FerricError::General(format!(
            "{who}: the every-class oracle needs the full KRsGdf::build"
        )));
    }
    let q0_only = exch.is_empty() && !mutation.all_q;
    for iq in 0..nk {
        if q0_only && mesh.q_class(iq).1 != [0, 0, 0] {
            if let Some(rec) = build_q_record(gdf, iq) {
                acc.n_dropped_max = acc.n_dropped_max.max(rec.n_dropped);
            }
            continue;
        }
        q_class_pass(&ctx, iq, ledger, &mut acc)?;
    }

    // --- SR 3-centre derivative walk against the phase-folded Re Zbin, and
    // the SR metric derivative walk against Re Σ_q e^{iq·t_r} Wm(q)ᵀ:
    // ordered-parallel, BIT-IDENTICAL to the frozen serial walks.
    let natoms = cell.positions().len();
    // Column rotation: the SR 3-centre derivative walk runs on the rotated
    // shells (and the plan's rotated pieces) against `Tᵀ Zbin T`; the metric,
    // LR and G = 0 pieces stay on the parent basis.
    let rot_stage = match &rotation {
        None => None,
        Some(r) => {
            let st_rot = st.with_bases(&r.obs.prep, r.aux_prep(st.aux))?;
            let plan_rot = plan.as_ref().map(|p| p.sr3_plan_on(&st_rot)).transpose()?;
            let tr = r.obs.ao_transpose(mutation.rot.deriv);
            let swap = mutation.rot.swap_pair;
            // Memory: `acc.zbin` is reserved up front; the in-place transform
            // holds ONE extra bin (n² × naux reals) per rayon thread at a
            // time, a transient bounded by threads × bin size.
            acc.zbin
                .par_iter_mut()
                .for_each(|b| *b = tr.pair_rows(b, n, swap));
            if mutation.rot.fit_wrong_residue {
                acc.zbin.reverse();
            }
            Some((st_rot, plan_rot))
        }
    };
    // What the SR 3-centre derivative walk will actually run (checked by the
    // callers against the energy build's count).
    let walked_columns = rot_stage
        .as_ref()
        .and(rotation.as_ref())
        .map_or(0, |r| r.obs.n_rotated_columns);
    let sr3 = match &rot_stage {
        Some((s, p)) => (s, p.as_ref()),
        None => (&st, plan.as_ref()),
    };
    let bins = KSrBins {
        recip: cell.reciprocal(),
        mod_l,
        mod_t,
        zbin: &acc.zbin,
        wmbin: &acc.wmbin,
    };
    let budget = window_budget(ledger.remaining());
    if let Some(terms) = strain {
        let fs = finish_strain(&ctx, &acc, &bins, sr3, &images, terms, budget)?;
        let zeros = || Array2::<f64>::zeros((natoms, 3));
        let zaux = || Array2::<f64>::zeros((naux, 3));
        return Ok(KFitGrad {
            orb_sr: zeros(),
            orb_lr: zeros(),
            aux_sr: zaux(),
            aux_lr: zaux(),
            metric_sr: zaux(),
            metric_lr: zaux(),
            mg0: acc.mg0,
            n_dropped_max: acc.n_dropped_max,
            b_norm_mismatch: acc.b_norm_mismatch,
            n_sr3: fs.1,
            n_sr2: fs.2,
            rotated_columns: walked_columns,
            n_chunks: acc.n_chunks,
            n_k_lr: acc.n_k_lr,
            smooth_g0: plan.map(|p| p.into_split_g0(naux, images)),
            strain: Some(fs.0),
        });
    }
    let ((orb_sr, aux_sr, n_sr3), (metric_sr, n_sr2)) = k_sr_force_parts(
        (&st, plan.as_ref()),
        sr3,
        &images,
        &bins,
        natoms,
        budget,
        mutation,
    )?;

    let aoat = crate::grad::ao_atoms(obs);
    let mut orb_lr = Array2::<f64>::zeros((natoms, 3));
    for (mu, gv) in acc.lr.orb_ao.iter().enumerate() {
        for x in 0..3 {
            orb_lr[(aoat[mu], x)] += gv[x];
        }
    }
    let (aux_lr, metric_lr) = (acc.lr.aux, acc.lr.metric);
    let all = [&orb_sr, &orb_lr, &aux_sr, &aux_lr, &metric_sr, &metric_lr];
    if all.iter().any(|a| a.iter().any(|v| !v.is_finite()))
        || acc
            .mg0
            .iter()
            .any(|m| m.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()))
    {
        return Err(FerricError::General(format!(
            "{who}: non-finite derivative contraction"
        )));
    }
    Ok(KFitGrad {
        orb_sr,
        orb_lr,
        aux_sr,
        aux_lr,
        metric_sr,
        metric_lr,
        mg0: acc.mg0,
        n_dropped_max: acc.n_dropped_max,
        b_norm_mismatch: acc.b_norm_mismatch,
        n_sr3,
        n_sr2,
        rotated_columns: walked_columns,
        n_chunks: acc.n_chunks,
        n_k_lr: acc.n_k_lr,
        smooth_g0: plan.map(|p| p.into_split_g0(naux, images)),
        strain: None,
    })
}

/// [`kpoint_fit_core`] for [`FitMode::Attenuated`] (module doc, "Attenuated
/// fit"): the per-q LR and metric passes at `ω` on `|K| <= gcut`, nothing
/// else.
#[allow(clippy::too_many_arguments)]
fn attenuated_fit_core(
    gdf: &KRsGdf,
    g: &RsGdfConfig,
    (cell, obs, aux, mesh): FitGeom<'_>,
    (s_k, d_total, exch): (&[Array2<C64>], &[Array2<C64>], &[(f64, &[Array2<C64>])]),
    (omega, gcut): (f64, f64),
    (mutation, strain): (KFitMutation, Option<KFitStrainTerms>),
    ledger: &mut Ledger,
) -> Result<KFitGrad, FerricError> {
    let who = "k-point RS-GDF attenuated-fit derivative";
    if !(omega > 0.0 && omega.is_finite() && gcut > 0.0 && gcut.is_finite()) {
        return Err(FerricError::General(format!(
            "{who}: omega {omega} and the Gaussian cut {gcut} must be finite and > 0"
        )));
    }
    let (n, naux, nk) = (obs.nbasis(), aux.nbasis(), mesh.nk());
    let n2 = n * n;
    let st = Stage {
        cell,
        obs,
        aux,
        obs_sh: gshells(obs, "k-point RS-GDF orbital basis")?,
        aux_sh: gshells(aux, "k-point RS-GDF aux basis")?,
        omega,
        thresh: g.precision,
        sr_screen: g.sr_screen,
        walker: LatticeWalker::new(cell),
    };
    let mod_l = mesh.residue_moduli();
    let rl = mod_l[0] * mod_l[1] * mod_l[2];
    let sat = |xs: &[usize]| xs.iter().fold(1u64, |a, &x| a.saturating_mul(x as u64));
    // `2 n² naux` for the rotated `T U` and `J3 conj(U)` is a conservative
    // upper bound: the live set per k' is still two n² × naux arrays at a time.
    // Cost: 4 instead of 2 n² naux² GEMMs per (q, k') (module doc "Conditioning").
    ledger.reserve(
        &format!(
            "{who}: per-q working set (J3, T, Z per k' (N_k = {nk}), rotated T and J3, R_L = {rl} \
             folds)"
        ),
        bytes_of(
            sat(&[3, nk, n2, naux])
                .saturating_add(sat(&[2, n2, naux]))
                .saturating_add(sat(&[2, rl, n2, naux]))
                .saturating_add(sat(&[8, naux, naux])),
            16,
        ),
    )?;
    let qmax = (0..nk)
        .map(|iq| {
            let q = mesh.q_class(iq).0;
            dot3(&q, &q).sqrt()
        })
        .fold(0.0_f64, f64::max);
    ledger.reserve(
        &format!("{who}: K list (|K| <= {gcut:.3}, |q| <= {qmax:.3})"),
        gvector_list_bytes(cell, gcut + qmax)?.saturating_mul(3),
    )?;
    // The attenuated energy has no c0; the KeepC0 test defect puts the plain
    // fit's G = 0 term (at ω) back into the derivative.
    let (q_g0, c0) = if mutation.keep_c0 {
        (aux_charges(&st), PI / (omega * omega * cell.volume()))
    } else {
        (Vec::new(), 0.0)
    };
    let phk: Vec<Vec<C64>> = (0..nk)
        .map(|k| {
            (0..rl)
                .map(|r| mesh.phase(k, residue_coords(r, mod_l)))
                .collect()
        })
        .collect();
    let ctx = FitCtx {
        st: &st,
        gdf,
        g,
        mesh,
        plan: None,
        j2res: &[],
        j3res: &[],
        qv: &[],
        q_g0: &q_g0,
        s_g0: s_k,
        s_full: s_k,
        phk: &phk,
        d_total,
        exch,
        mutation,
        strain,
        gcut,
        c0,
        mode: FitMode::Attenuated { omega, gcut },
    };
    let mut acc = FitAcc {
        zbin: Vec::new(),
        wmbin: Vec::new(),
        lr: KLrForce::zeros(n, naux),
        lr_strain: LrStrainAcc::default(),
        qwq: 0.0,
        mg0: (0..nk).map(|_| Array2::zeros((n, n))).collect(),
        n_dropped_max: 0,
        b_norm_mismatch: 0.0,
        n_chunks: 0,
        n_k_lr: 0,
    };
    for iq in 0..nk {
        q_class_pass(&ctx, iq, ledger, &mut acc)?;
    }
    let natoms = cell.positions().len();
    let strain_out = match strain {
        Some(terms) => {
            let bins = KSrBins {
                recip: cell.reciprocal(),
                mod_l,
                mod_t: mesh.n(),
                zbin: &[],
                wmbin: &[],
            };
            let budget = window_budget(ledger.remaining());
            Some(finish_strain(&ctx, &acc, &bins, (&st, None), &[], terms, budget)?.0)
        }
        None => None,
    };
    let aoat = crate::grad::ao_atoms(obs);
    let mut orb_lr = Array2::<f64>::zeros((natoms, 3));
    for (mu, gv) in acc.lr.orb_ao.iter().enumerate() {
        for x in 0..3 {
            orb_lr[(aoat[mu], x)] += gv[x];
        }
    }
    let (aux_lr, metric_lr) = (acc.lr.aux, acc.lr.metric);
    if [&orb_lr, &aux_lr, &metric_lr]
        .iter()
        .any(|a| a.iter().any(|v| !v.is_finite()))
    {
        return Err(FerricError::General(format!(
            "{who}: non-finite derivative contraction"
        )));
    }
    let zaux = || Array2::<f64>::zeros((naux, 3));
    Ok(KFitGrad {
        orb_sr: Array2::zeros((natoms, 3)),
        orb_lr,
        aux_sr: zaux(),
        aux_lr,
        metric_sr: zaux(),
        metric_lr,
        mg0: acc.mg0,
        n_dropped_max: acc.n_dropped_max,
        b_norm_mismatch: acc.b_norm_mismatch,
        n_sr3: 0,
        n_sr2: 0,
        rotated_columns: 0,
        n_chunks: acc.n_chunks,
        n_k_lr: acc.n_k_lr,
        smooth_g0: None,
        strain: strain_out,
    })
}

/// The column rotation the fit derivative differentiates (module doc,
/// "Column rotation"): the one `gdf`'s energy walk ran
/// (`stats().sr_rotated_columns`). `Ok(None)` for an unrotated build. Typed
/// refusals: a rotated build whose config asks for no rotation, a rotation
/// mutant (a deliberately wrong energy has no derivative), a basis that
/// rotates another number of columns than the build, and an explicit `On`
/// over an unrotated build of a basis that does rotate. `off` is the TEST
/// defect [`KRotDefect::off`].
fn fit_rotation(
    gdf: &KRsGdf,
    g: &RsGdfConfig,
    (cell, obs, aux): (&Cell, &PreparedBasis, &PreparedBasis),
    off: bool,
    who: &str,
) -> Result<Option<Sr3Rotation>, FerricError> {
    let built = gdf.stats().sr_rotated_columns;
    let want = g.sr_column_rotation.resolve_supported();
    if let Some(r) = want {
        if r.mutant != ColumnRotationMutant::Production {
            return Err(FerricError::General(format!(
                "{who}: the RS-GDF config carries the column-rotation mutant {:?}; forces/stress \
                 exist only for ColumnRotationMutant::Production",
                r.mutant
            )));
        }
    }
    if built == 0 {
        if g.sr_column_rotation.is_explicit_on() && sr3_rotation(cell, obs, aux, g)?.is_some() {
            return Err(FerricError::General(format!(
                "{who}: sr_column_rotation was requested explicitly, but the build's SR walk \
                 ran unrotated (rebuild it with the same config)"
            )));
        }
        return Ok(None);
    }
    if want.is_none() {
        return Err(FerricError::General(format!(
            "{who}: the build's SR walk rotated {built} columns but the config's \
             sr_column_rotation is Off; pass the config the build used"
        )));
    }
    match sr3_rotation(cell, obs, aux, g)? {
        Some(r) if r.obs.n_rotated_columns == built => Ok(if off { None } else { Some(r) }),
        other => Err(FerricError::General(format!(
            "{who}: the build's SR walk rotated {built} columns but this basis rotates {} \
             (another basis or cell than the build's)",
            other.map_or(0, |r| r.obs.n_rotated_columns)
        ))),
    }
}

/// The input checks of [`kpoint_fit_gradient`].
#[allow(clippy::too_many_arguments)]
fn check_fit_inputs(
    gdf: &KRsGdf,
    cfg: &KRsGdfConfig,
    cell: &Cell,
    obs: &PreparedBasis,
    aux: &PreparedBasis,
    mesh: &KPointMesh,
    s_k: &[Array2<C64>],
    d_total: &[Array2<C64>],
    exch: &[(f64, &[Array2<C64>])],
) -> Result<(), FerricError> {
    let who = "k-point RS-GDF fit";
    let g = &cfg.gdf;
    g.validate()?;
    match cfg.mutation {
        None | Some(KRsGdfMutation::NoTimeReversal) => {}
        Some(m) => {
            return Err(FerricError::General(format!(
                "{who}: the KRsGdf config carries the energy mutant {m:?}; forces differentiate \
                 the production energy only"
            )))
        }
    }
    if g.g0 != G0Handling::Consistent {
        return Err(FerricError::General(format!(
            "{who}: G = 0 handling {:?} is a negative-control mutant; forces need Consistent",
            g.g0
        )));
    }
    require_pure_aux(aux, who)?;
    check_obs_on_cell(cell, obs)?;
    let n = obs.nbasis();
    let naux = aux.nbasis();
    let nk = mesh.nk();
    if gdf.is_coulomb_only() && !exch.is_empty() {
        return Err(FerricError::General(format!(
            "{who}: the KRsGdf was built Coulomb-only (q = 0 class only) but the derivative has \
             {} exchange term(s); exchange needs KRsGdf::build",
            exch.len()
        )));
    }
    let n_q_records = if gdf.is_coulomb_only() { 1 } else { nk };
    if gdf.nk() != nk
        || gdf.stats().naux != naux
        || gdf.stats().per_q.len() != n_q_records
        || s_k.len() != nk
        || d_total.len() != nk
        || s_k.iter().chain(d_total).any(|x| x.dim() != (n, n))
        || exch.iter().any(|(_, d)| d.len() != nk)
    {
        return Err(FerricError::General(format!(
            "{who}: inconsistent inputs (nao {n}, naux {naux} vs build {}, N_k {nk} vs build {})",
            gdf.stats().naux,
            gdf.nk()
        )));
    }
    Ok(())
}

/// The loop invariants of the per-q passes of [`kpoint_fit_gradient`].
struct FitCtx<'a> {
    st: &'a Stage<'a>,
    gdf: &'a KRsGdf,
    g: &'a RsGdfConfig,
    mesh: &'a KPointMesh,
    plan: Option<&'a SplitPlan>,
    j2res: &'a [Array2<f64>],
    j3res: &'a [Array2<f64>],
    /// The build's G = 0 charges (q, or q_c with a split).
    qv: &'a [f64],
    /// `M_g0`'s charges (`qv`, or every aux charge under a mutant).
    q_g0: &'a [f64],
    /// The build's G = 0 overlaps (`S(k)`, or `S(k) − S_ss(k)`).
    s_g0: &'a [Array2<C64>],
    /// The full `S(k)` (the `SplitFullG0` stress mutant's volume term).
    s_full: &'a [Array2<C64>],
    phk: &'a [Vec<C64>],
    d_total: &'a [Array2<C64>],
    exch: &'a [(f64, &'a [Array2<C64>])],
    mutation: KFitMutation,
    strain: Option<KFitStrainTerms>,
    gcut: f64,
    c0: f64,
    mode: FitMode,
}

/// What the per-q passes accumulate.
struct FitAcc {
    zbin: Vec<Array2<f64>>,
    wmbin: Vec<Array2<f64>>,
    lr: KLrForce,
    lr_strain: LrStrainAcc,
    /// `Re q^T Wm(0) q` of the q = 0 class (the J2 G = 0 volume term).
    qwq: f64,
    mg0: Vec<Array2<C64>>,
    n_dropped_max: usize,
    b_norm_mismatch: f64,
    n_chunks: usize,
    n_k_lr: usize,
}

/// `e^{+iq·t_r}` for aux-image residue `r` (`q = Σ m_i/N_i b_i`).
fn q_phase(mod_t: [usize; 3], mq: [i64; 3], r: usize) -> C64 {
    let dq: i64 = mod_t.iter().product::<usize>() as i64;
    let c = residue_coords(r, mod_t);
    let mut t = 0i64;
    for i in 0..3 {
        t += mq[i] * c[i] * (dq / mod_t[i] as i64);
    }
    unit_root(t, dq)
}

/// The build's record of q class `iq` (a Coulomb-only build records q = 0
/// alone).
fn build_q_record(gdf: &KRsGdf, iq: usize) -> Option<&super::KRsGdfQStats> {
    gdf.stats().per_q.iter().find(|r| r.iq == iq)
}

/// `J2(q)` and the per-residue `J3` accumulators exactly as the build forms
/// them, and `J3(k'−q, k')` for every `k'` (G = 0 and Hermitisation at
/// q = 0). Returns `(J2 Hermitised, J3 per k', chunks)`.
fn rebuild_q(
    ctx: &FitCtx<'_>,
    iq: usize,
    php: &[C64],
    ledger: &Ledger,
) -> Result<(Array2<C64>, Vec<Array2<C64>>, usize), FerricError> {
    let (st, mesh, g) = (ctx.st, ctx.mesh, ctx.g);
    let n = st.obs.nbasis();
    let (n2, naux) = (n * n, st.aux.nbasis());
    let (rl, rt) = (ctx.phk[0].len(), php.len());
    let (q, mq) = mesh.q_class(iq);
    let trim = mesh.q_minus(iq) == iq;
    let is_q0 = mq == [0, 0, 0];
    let coulomb = ctx.mode == FitMode::Coulomb;
    let mut j2 = Array2::<C64>::zeros((naux, naux));
    for (bin, ph) in ctx.j2res.iter().zip(php) {
        j2.zip_mut_with(bin, |z, &x| *z += *ph * x);
    }
    // SR residue bins: the plain fit only (the attenuated fit has none).
    let mut acc: Vec<Array2<C64>> = (0..rl)
        .map(|r_l| {
            let mut a = Array2::<C64>::zeros((n2, naux));
            if coulomb {
                for (r_t, ph) in php.iter().enumerate() {
                    let ph = ph.conj();
                    a.zip_mut_with(&ctx.j3res[r_l * rt + r_t], |z, &x| *z += ph * x);
                }
            }
            a
        })
        .collect();
    let (kv, half) = lr_kvectors(st.cell, mesh, iq, trim, ctx.gcut)?;
    let chunk_budget = ledger.remaining().min(G_CHUNK_BYTES);
    let n_chunks = lr_accumulate_q_any(
        st,
        ctx.plan,
        (&kv, half, q),
        mesh.residue_moduli(),
        &mut j2,
        &mut acc,
        chunk_budget,
        false,
    )?;
    drop(kv);
    if is_q0 && coulomb {
        let mut re = j2.mapv(|z| z.re);
        let mut no_j3 = Array2::<f64>::zeros((0, naux));
        subtract_g0(&mut re, &mut no_j3, &[], ctx.qv, ctx.c0, g.g0);
        j2.zip_mut_with(&re, |z, &x| z.re = x);
    }
    let j2h = (&j2 + &herm(&j2)).mapv(|z| z * 0.5);
    let mut j3: Vec<Array2<C64>> = Vec::with_capacity(mesh.nk());
    for (j, ph_j) in ctx.phk.iter().enumerate() {
        let mut x = Array2::<C64>::zeros((n2, naux));
        for (a, ph) in acc.iter().zip(ph_j) {
            x.zip_mut_with(a, |z, &y| *z += *ph * y);
        }
        if is_q0 {
            if coulomb {
                subtract_g0_three_index(&mut x, &ctx.s_g0[j], ctx.qv, ctx.c0, g.g0);
            }
            hermitize_pairs(&mut x, n);
        }
        j3.push(x);
    }
    Ok((j2h, j3, n_chunks))
}

/// The largest relative `‖B‖_F` mismatch of the rebuilt fit against the
/// given build over the q class (rotation-invariant norm).
fn b_mismatch(
    gdf: &KRsGdf,
    j3: &[Array2<C64>],
    (u, s, keep): (&Array2<C64>, &[f64], &[bool]),
    kof: &[usize],
) -> f64 {
    let naux = u.nrows();
    let nkeep = keep.iter().filter(|&&b| b).count();
    let mut w = Array2::<C64>::zeros((naux, nkeep));
    let mut c = 0usize;
    for (k, &kp) in keep.iter().enumerate() {
        if !kp {
            continue;
        }
        let fct = 1.0 / s[k].sqrt();
        for r in 0..naux {
            w[(r, c)] = u[(r, k)].conj() * fct;
        }
        c += 1;
    }
    let mut worst = 0.0_f64;
    for (j, x) in j3.iter().enumerate() {
        let mine = x.dot(&w).iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let given = gdf
            .block(kof[j], j)
            .iter()
            .map(|z| z.norm_sqr())
            .sum::<f64>()
            .sqrt();
        worst = worst.max((mine - given).abs() / given.max(1e-300));
    }
    worst
}

/// `Σ_s c_s D_s(k') J3^H D_s(k)` of one `(k', k)` pair (the `T` weight of the
/// fitted exchange); the `cross_spin` test mutant pairs the two spins.
fn exch_pair_term(ctx: &FitCtx<'_>, j: usize, k: usize, jqh: &Array2<C64>) -> Array2<C64> {
    let n = jqh.nrows();
    let mut t = Array2::<C64>::zeros((n, n));
    if ctx.mutation.cross_spin && ctx.exch.len() == 2 {
        let ((c0, a), (c1, b)) = (ctx.exch[0], ctx.exch[1]);
        t.scaled_add(C64::new(c0, 0.0), &a[j].dot(jqh).dot(&b[k]));
        t.scaled_add(C64::new(c1, 0.0), &b[j].dot(jqh).dot(&a[k]));
        return t;
    }
    for (cf, ds) in ctx.exch {
        t.scaled_add(C64::new(*cf, 0.0), &ds[j].dot(jqh).dot(&ds[k]));
    }
    t
}

/// The metric eigenbasis of one q class: `U` (columns = eigenvectors), `U^H`
/// and `f` (`1/s` kept, 0 dropped). `f(J2) = U diag(f) U^H` is APPLIED in
/// this basis and never formed (module doc "Conditioning").
struct MetricEig<'a> {
    u: &'a Array2<C64>,
    uh: Array2<C64>,
    f: &'a [f64],
}

impl MetricEig<'_> {
    /// `x f(J2) = ((x U) ∘ f) U^H` from the ALREADY ROTATED `xu = x U`.
    fn apply_rotated(&self, mut xu: Array2<C64>) -> Array2<C64> {
        for (col, fv) in xu.columns_mut().into_iter().zip(self.f) {
            let fv = *fv;
            for z in col {
                *z *= fv;
            }
        }
        xu.dot(&self.uh)
    }
}

/// `U^H H(q) U` (exchange part, in the metric eigenbasis) and `Z^{k'}` for
/// every `k'` (module doc). Both `J3` and `T` are rotated BEFORE they are
/// multiplied, so the near-null columns carry `ε‖J3‖` absolute error rather
/// than `ε‖H‖` (module doc "Conditioning").
fn exchange_h_and_z(
    ctx: &FitCtx<'_>,
    j3: &[Array2<C64>],
    kof: &[usize],
    me: &MetricEig<'_>,
) -> (Array2<C64>, Vec<Array2<C64>>) {
    let n = ctx.st.obs.nbasis();
    let naux = ctx.st.aux.nbasis();
    let nk = ctx.mesh.nk();
    let inv_nk = 1.0 / nk as f64;
    let inv_nk2 = inv_nk * inv_nk;
    let uc = me.u.mapv(|z| z.conj());
    let mut ht = Array2::<C64>::zeros((naux, naux));
    let mut zt: Vec<Array2<C64>> = Vec::with_capacity(nk);
    for j in 0..nk {
        let k = kof[j];
        let mut tt = Array2::<C64>::zeros((n * n, naux));
        for p in 0..naux {
            let jqh = herm(&column_matrix(&j3[j], p, n));
            let t = exch_pair_term(ctx, j, k, &jqh);
            for m in 0..n {
                for l in 0..n {
                    tt[(m * n + l, p)] = t[(l, m)];
                }
            }
        }
        // U^H H U += −(1/2N_k²) (J3 conj U)ᵀ (Tt U) ; Z = −(1/N_k²) ((Tt U) ∘ f) U^H
        let ttu = tt.dot(me.u);
        drop(tt);
        let h_j = j3[j].dot(&uc).t().dot(&ttu);
        ht.scaled_add(C64::new(-0.5 * inv_nk2, 0.0), &h_j);
        let mut z = me.apply_rotated(ttu);
        z.mapv_inplace(|v| v * (-inv_nk2));
        zt.push(z);
    }
    (ht, zt)
}

/// The q = 0 terms: the Coulomb parts of `H` and `Z` (plain fit only), the
/// Hermitisation of `Z`, and `M_g0(k) = −c0 Σ_P q_P Z^k_P` (unless the `no_g0`
/// mutant; none for the attenuated fit, whose `c0` is 0).
fn coulomb_q0(
    ctx: &FitCtx<'_>,
    j3: &[Array2<C64>],
    me: &MetricEig<'_>,
    ht: &mut Array2<C64>,
    zt: &mut [Array2<C64>],
    mg0: &mut [Array2<C64>],
) {
    if ctx.mode == FitMode::Coulomb {
        coulomb_density_q0(ctx, j3, me, ht, zt);
    }
    let n = ctx.st.obs.nbasis();
    let zero = C64::new(0.0, 0.0);
    for (j, z) in zt.iter_mut().enumerate() {
        hermitize_pairs(z, n);
        if !ctx.mutation.no_g0 && ctx.c0 != 0.0 {
            let mg = &mut mg0[j];
            for m in 0..n {
                for l in 0..n {
                    let mut a = zero;
                    for (p, qp) in ctx.q_g0.iter().enumerate() {
                        a += z[(m * n + l, p)] * *qp;
                    }
                    mg[(l, m)] += a * (-ctx.c0);
                }
            }
        }
    }
}

/// The q = 0 Coulomb parts of `U^H H U` (`½ ρ̃ ρ̃^H`, `ρ̃ = U^H ρ`) and `Z`
/// (`conj(c_P) D/N_k`, `c = U (f ∘ ρ̃)`) of the plain fit.
fn coulomb_density_q0(
    ctx: &FitCtx<'_>,
    j3: &[Array2<C64>],
    me: &MetricEig<'_>,
    ht: &mut Array2<C64>,
    zt: &mut [Array2<C64>],
) {
    let n = ctx.st.obs.nbasis();
    let naux = ctx.st.aux.nbasis();
    let inv_nk = 1.0 / ctx.mesh.nk() as f64;
    let mut rho = Array1::<C64>::zeros(naux);
    for (j, x) in j3.iter().enumerate() {
        let d = &ctx.d_total[j];
        let v = Array1::from_shape_fn(n * n, |mn| d[(mn % n, mn / n)]);
        rho += &x.t().dot(&v);
    }
    rho.mapv_inplace(|z| z * inv_nk);
    let rho_t = me.uh.dot(&rho);
    let frho = Array1::from_shape_fn(naux, |i| rho_t[i] * me.f[i]);
    let mut cvec = me.u.dot(&frho);
    let js = ctx.mutation.coulomb_scale.unwrap_or(1.0);
    cvec.mapv_inplace(|z| z * js);
    for p in 0..naux {
        for qq in 0..naux {
            ht[(p, qq)] += rho_t[p] * rho_t[qq].conj() * (0.5 * js);
        }
    }
    for (j, z) in zt.iter_mut().enumerate() {
        let d = &ctx.d_total[j];
        for m in 0..n {
            for l in 0..n {
                let dv = d[(l, m)] * inv_nk;
                for p in 0..naux {
                    z[(m * n + l, p)] += cvec[p].conj() * dv;
                }
            }
        }
    }
}

/// One q class of [`kpoint_fit_gradient`]: rebuild, check against the given
/// build, `H`/`Z`/`Wm`, the SR bin folds and the LR derivative on the full
/// `{G + q}` set.
fn q_class_pass(
    ctx: &FitCtx<'_>,
    iq: usize,
    ledger: &Ledger,
    acc: &mut FitAcc,
) -> Result<(), FerricError> {
    let who = "k-point RS-GDF fit";
    let (st, mesh, g) = (ctx.st, ctx.mesh, ctx.g);
    let naux = st.aux.nbasis();
    let n2 = st.obs.nbasis() * st.obs.nbasis();
    let nk = mesh.nk();
    let mod_t = mesh.n();
    let (q, mq) = mesh.q_class(iq);
    let is_q0 = mq == [0, 0, 0];
    let php: Vec<C64> = (0..php_len(mod_t)).map(|r| q_phase(mod_t, mq, r)).collect();

    // --- J2(q), J3(k'−q, k'): exactly the build's.
    let (j2h, j3, ch) = rebuild_q(ctx, iq, &php, ledger)?;
    acc.n_chunks += ch;
    let (evals, u) = eigh_herm(&j2h)
        .map_err(|e| FerricError::Lapack(format!("{who}: metric eigh at q class {iq}: {e}")))?;
    drop(j2h);
    let s: Vec<f64> = evals.to_vec();
    let keep: Vec<bool> = s.iter().map(|&x| x > g.lindep).collect();
    let nkeep = keep.iter().filter(|&&b| b).count();
    let kept_build = build_q_record(ctx.gdf, iq)
        .ok_or_else(|| {
            FerricError::General(format!(
                "{who}: the given KRsGdf has no record of q class {iq}"
            ))
        })?
        .naux_kept;
    if nkeep == 0 {
        // The attenuated build keeps a class with no K vector in the cut, or
        // with every eigenvalue under lindep and negligible kernel weights,
        // as zero-row B (klr `fit_block`): its energy is exactly 0, so is its
        // derivative.
        if ctx.mode != FitMode::Coulomb && kept_build == 0 {
            return Ok(());
        }
        return Err(FerricError::General(format!(
            "{who}: every metric eigenvalue at q class {iq} is <= lindep {:e}",
            g.lindep
        )));
    }
    acc.n_dropped_max = acc.n_dropped_max.max(naux - nkeep);
    if kept_build != nkeep {
        return Err(FerricError::General(format!(
            "{who}: q class {iq} keeps {nkeep} metric eigenvectors here but {kept_build} in the \
             given KRsGdf; pass the config the build used"
        )));
    }
    let kof: Vec<usize> = (0..nk).map(|j| mesh.k_minus_q(j, mq)).collect();

    // --- B check against the given build.
    let mism = b_mismatch(ctx.gdf, &j3, (&u, &s, &keep), &kof);
    acc.b_norm_mismatch = acc.b_norm_mismatch.max(mism);
    if acc.b_norm_mismatch > 1e-8 {
        return Err(FerricError::General(format!(
            "{who}: the rebuilt fit differs from the given KRsGdf (relative ‖B‖ mismatch \
             {:.2e} at q class {iq}); pass the config and S(k) the build used",
            acc.b_norm_mismatch
        )));
    }

    // --- f(J2), T, H, Z.
    let (f, lo) = loewner(&s, &keep, ctx.mutation.no_loewner_kd);
    let me = MetricEig {
        u: &u,
        uh: herm(&u),
        f: &f,
    };
    // `ht` = U^H H U, accumulated in the eigenbasis (module doc "Conditioning").
    let (mut ht, mut zt) = exchange_h_and_z(ctx, &j3, &kof, &me);
    if is_q0 {
        coulomb_q0(ctx, &j3, &me, &mut ht, &mut zt, &mut acc.mg0);
    }
    drop(j3);

    // --- Metric weight Wm = U (Lo ∘ U^H H U) U^H, Hermitised (module doc).
    let wm = if ctx.mutation.no_metric {
        Array2::<C64>::zeros((naux, naux))
    } else {
        let b = Array2::from_shape_fn((naux, naux), |(i, j)| ht[(i, j)] * lo[(i, j)]);
        let w = u.dot(&b).dot(&me.uh);
        (&w + &herm(&w)).mapv(|z| z * 0.5)
    };
    drop(ht);

    // --- Residue folds: Zr[r_L] = Σ_k' e^{ik'·t_rL} Z^{k'}; SR bins.
    let rl = ctx.phk[0].len();
    let mut zr: Vec<Array2<C64>> = (0..rl).map(|_| Array2::zeros((n2, naux))).collect();
    for (j, z) in zt.iter().enumerate() {
        for (r_l, a) in zr.iter_mut().enumerate() {
            let ph = ctx.phk[j][r_l];
            a.zip_mut_with(z, |x, &y| *x += ph * y);
        }
    }
    drop(zt);
    if ctx.mode == FitMode::Coulomb {
        fold_sr_bins(ctx, &zr, &php, &wm, acc);
    }

    if is_q0 {
        acc.qwq += qwq_of(ctx.q_g0, &wm);
    }

    // --- LR on the FULL {G + q} set.
    let kfull = lr_full_set(ctx, q)?;
    acc.n_k_lr += kfull.len();
    let chunk_budget = ledger.remaining().min(G_CHUNK_BYTES);
    acc.n_chunks += k_lr_q(ctx, &kfull, q, (&zr, &wm), chunk_budget, acc)?;
    Ok(())
}

/// The SR derivative weights of one q class (plain fit): `Zbin[r_L, r_T] +=
/// Re e^{−iq·t_rT} Zr[r_L]` and `Wmbin[r_T] += Re e^{iq·t_rT} Wmᵀ`.
fn fold_sr_bins(
    ctx: &FitCtx<'_>,
    zr: &[Array2<C64>],
    php: &[C64],
    wm: &Array2<C64>,
    acc: &mut FitAcc,
) {
    let naux = ctx.st.aux.nbasis();
    let rt = php.len();
    for (r_l, a) in zr.iter().enumerate() {
        for (r_t, pt) in php.iter().enumerate() {
            let ph = if ctx.mutation.aux_phase {
                *pt
            } else {
                pt.conj()
            };
            acc.zbin[r_l * rt + r_t].zip_mut_with(a, |x, &y| *x += (ph * y).re);
        }
    }
    for (r_t, pt) in php.iter().enumerate() {
        let bin = &mut acc.wmbin[r_t];
        for p in 0..naux {
            for qq in 0..naux {
                bin[(p, qq)] += (*pt * wm[(qq, p)]).re;
            }
        }
    }
}

/// `Re qᵀ Wm q` (the J2 G = 0 volume term's contraction).
fn qwq_of(qv: &[f64], wm: &Array2<C64>) -> f64 {
    let mut t = 0.0_f64;
    for (p, qp) in qv.iter().enumerate() {
        for (qq, qr) in qv.iter().enumerate() {
            t += qp * wm[(qq, p)].re * qr;
        }
    }
    t
}

/// The full LR `K = G + q` set of one q class (`K ≠ 0`, `|K| <= gcut`; the
/// `FitLrWrongQ` test mutant builds `G − q`).
fn lr_full_set(ctx: &FitCtx<'_>, q: [f64; 3]) -> Result<Vec<[f64; 3]>, FerricError> {
    let qn = dot3(&q, &q).sqrt();
    let g2cut = ctx.gcut * ctx.gcut;
    let sg = if ctx.mutation.lr_wrong_q { -1.0 } else { 1.0 };
    Ok(ctx
        .st
        .cell
        .gvectors(ctx.gcut + qn)?
        .into_iter()
        .map(|gv| [gv[0] + sg * q[0], gv[1] + sg * q[1], gv[2] + sg * q[2]])
        .filter(|k| {
            let k2 = dot3(k, k);
            k2 > 0.0 && k2 <= g2cut
        })
        .collect())
}

/// One q class's LR pass: the force accumulators, or (strain mode) the strain
/// ones. Returns the chunk count.
fn k_lr_q(
    ctx: &FitCtx<'_>,
    kfull: &[[f64; 3]],
    q: [f64; 3],
    (zr, wm): (&[Array2<C64>], &Array2<C64>),
    chunk_budget: usize,
    acc: &mut FitAcc,
) -> Result<usize, FerricError> {
    match ctx.strain {
        Some(t) => k_lr_strain_q(
            ctx,
            kfull,
            q,
            (zr, wm),
            chunk_budget,
            &t,
            &mut acc.lr_strain,
        ),
        None => k_lr_force_q(ctx, kfull, q, zr, wm, chunk_budget, &mut acc.lr),
    }
}

/// The LR STRAIN passes of one q class: the unsplit pass when no aux primitive
/// moved, else the split full-pair pass; plus the split's smooth-pair pass
/// (the strain twin of [`k_lr_force_q`]). Returns the chunk count.
fn k_lr_strain_q(
    ctx: &FitCtx<'_>,
    kfull: &[[f64; 3]],
    q: [f64; 3],
    (zr, wm): (&[Array2<C64>], &Array2<C64>),
    chunk_budget: usize,
    terms: &KFitStrainTerms,
    out: &mut LrStrainAcc,
) -> Result<usize, FerricError> {
    let moduli = ctx.mesh.residue_moduli();
    let mut n_chunks = match ctx.plan.filter(|p| p.moves_aux()) {
        Some(p) => p.k_lr_strain_moved(
            ctx.st,
            kfull,
            (q, moduli),
            (zr, wm),
            chunk_budget,
            terms,
            out,
        )?,
        None => k_lr_strain_unsplit(ctx, kfull, zr, wm, chunk_budget, terms, out)?,
    };
    if let Some(p) = ctx.plan {
        n_chunks +=
            p.k_lr_strain_smooth(ctx.st, kfull, (q, moduli), zr, chunk_budget, terms, out)?;
    }
    Ok(n_chunks)
}

/// `R_T` of the aux-image residues.
fn php_len(mod_t: [usize; 3]) -> usize {
    mod_t[0] * mod_t[1] * mod_t[2]
}

/// The LR force passes of one q class: the unsplit pass when no aux
/// primitive moved, else the split full-pair pass; plus the split's
/// smooth-pair pass. Returns the chunk count.
fn k_lr_force_q(
    ctx: &FitCtx<'_>,
    kfull: &[[f64; 3]],
    q: [f64; 3],
    zr: &[Array2<C64>],
    wm: &Array2<C64>,
    chunk_budget: usize,
    out: &mut KLrForce,
) -> Result<usize, FerricError> {
    let (st, m) = (ctx.st, ctx.mutation);
    let moduli = ctx.mesh.residue_moduli();
    let gk = m.split_gamma_kernel;
    let mut n_chunks = match ctx.plan.filter(|p| p.moves_aux()) {
        Some(p) => p.k_lr_force_moved(
            st,
            kfull,
            q,
            moduli,
            zr,
            wm,
            chunk_budget,
            (gk, m.no_metric),
            out,
        )?,
        None => k_lr_force_unsplit(st, kfull, moduli, zr, wm, chunk_budget, m.no_metric, out)?,
    };
    if let Some(p) = ctx.plan {
        n_chunks += p.k_lr_force_smooth(st, kfull, q, moduli, zr, chunk_budget, gk, out)?;
    }
    Ok(n_chunks)
}

/// The unsplit LR force pass of one q class (Iteration 21b): orbital
/// centres through the residue pair-FT derivative with weight
/// `conj(X) v_LR`, aux centres `+iK conj(X)`, metric `(X, X)`.
#[allow(clippy::too_many_arguments)]
fn k_lr_force_unsplit(
    st: &Stage<'_>,
    kfull: &[[f64; 3]],
    mod_l: [usize; 3],
    zr: &[Array2<C64>],
    wm: &Array2<C64>,
    chunk_budget: usize,
    no_metric: bool,
    out: &mut KLrForce,
) -> Result<usize, FerricError> {
    let (cell, obs) = (st.cell, st.obs);
    let n = obs.nbasis();
    let n2 = n * n;
    let naux = st.aux.nbasis();
    let vol = cell.volume();
    let omega = st.omega;
    let pair_thresh = (0.01 * st.thresh).min(DEFAULT_PAIR_FT_THRESH);
    let zero = C64::new(0.0, 0.0);
    let wmt = wm.t().to_owned();
    let aux_sh = &st.aux_sh;
    let (orb_ao, aux_lr, metric_lr) = (&mut out.orb_ao, &mut out.aux, &mut out.metric);
    // Per K: X, conj(X) v, the n² weight vector per residue, aZ.
    let extra_per_g = naux
        .saturating_mul(16 * 6)
        .saturating_add(n2.saturating_mul(16 * 2));
    pair_ft_deriv_residues_chunked(
        cell,
        obs,
        kfull,
        mod_l,
        pair_thresh,
        chunk_budget,
        extra_per_g,
        |_k0, ks, p, qd| {
            let x = aux_ft_shells(aux_sh, naux, ks);
            for (gi, kvec) in ks.iter().enumerate() {
                let k2 = dot3(kvec, kvec);
                let vlr = 4.0 * PI / k2 * (-k2 / (4.0 * omega * omega)).exp() / vol;
                let xg: Array1<C64> = x.column(gi).to_owned();
                let xcv: Array1<C64> = xg.mapv(|z| z.conj() * vlr);
                let mut az = Array1::<C64>::zeros(naux);
                for (r, zrr) in zr.iter().enumerate() {
                    // Yt_r[l, m] at index (m·n + l).
                    let yv = zrr.dot(&xcv);
                    let pr = &p[r];
                    let pv = Array1::from_shape_fn(n2, |ml| pr[[ml / n, ml % n, gi]]);
                    az += &zrr.t().dot(&pv);
                    for m in 0..n {
                        for l in 0..n {
                            let wv = yv[m * n + l];
                            if wv == zero {
                                continue;
                            }
                            let pz = pr[[m, l, gi]];
                            for xx in 0..3 {
                                let qb = qd[r][xx][[m, l, gi]];
                                orb_ao[m][xx] += (qb * wv).re;
                                let qk = C64::new(0.0, -kvec[xx]) * pz - qb;
                                orb_ao[l][xx] += (qk * wv).re;
                            }
                        }
                    }
                }
                let wx = wmt.dot(&xg); // (Wmᵀ X)_P
                let wcx = wm.dot(&xg.mapv(|z| z.conj())); // (Wm conj X)_Q
                for pp in 0..naux {
                    let xc = xg[pp].conj();
                    for xx in 0..3 {
                        let ik = C64::new(0.0, kvec[xx]);
                        aux_lr[(pp, xx)] += (xc * ik * az[pp] * vlr).re;
                        if !no_metric {
                            metric_lr[(pp, xx)] += (xc * ik * wx[pp] * vlr).re;
                            metric_lr[(pp, xx)] += (xg[pp] * (-ik) * wcx[pp] * vlr).re;
                        }
                    }
                }
            }
            Ok(())
        },
    )
}

/// The SR strain walks, the LR strain accumulators, and the G = 0 volume
/// terms of [`kpoint_fit_strain`]: `(strain pieces, n_sr3, n_sr2)`.
fn finish_strain(
    ctx: &FitCtx<'_>,
    acc: &FitAcc,
    bins: &KSrBins<'_>,
    (st3, plan3): (&Stage<'_>, Option<&SplitPlan>),
    images: &[[f64; 3]],
    terms: KFitStrainTerms,
    budget: usize,
) -> Result<(KFitStrain, usize, usize), FerricError> {
    let ((j3_sr, n_sr3), (j2_sr, n_sr2)) = if ctx.mode == FitMode::Coulomb {
        sr_strain_walks(ctx, bins, (st3, plan3), images, terms, budget)?
    } else {
        // The attenuated fit has no SR part.
        (([[0.0; 3]; 3], 0), ([[0.0; 3]; 3], 0))
    };
    let (mut j3_lr, mut j2_lr) = (acc.lr_strain.s3, acc.lr_strain.s2);
    if terms.volume {
        for a in 0..3 {
            j3_lr[a][a] -= acc.lr_strain.e3;
            j2_lr[a][a] -= acc.lr_strain.e2;
        }
    }
    // J3 G = 0 energy E_g0 = Re Σ_k tr[S(k) M_g0(k)] (linear in c0 ∝ 1/Ω).
    let mut e_g0 = 0.0_f64;
    let s_vol = if terms.kept_g0 { ctx.s_g0 } else { ctx.s_full };
    for (s, m) in s_vol.iter().zip(&acc.mg0) {
        for (a, row) in s.rows().into_iter().enumerate() {
            for (b, z) in row.iter().enumerate() {
                e_g0 += (*z * m[(b, a)]).re;
            }
        }
    }
    let diag = |x: f64| [[x, 0.0, 0.0], [0.0, x, 0.0], [0.0, 0.0, x]];
    let fs = KFitStrain {
        j3_sr,
        j3_lr,
        j2_sr,
        j2_lr,
        j3_g0_volume: diag(-e_g0),
        j2_g0_volume: diag(ctx.c0 * acc.qwq),
    };
    let all = [&fs.j3_sr, &fs.j3_lr, &fs.j2_sr, &fs.j2_lr];
    if all
        .iter()
        .any(|m| m.iter().flatten().any(|v| !v.is_finite()))
    {
        return Err(FerricError::General(
            "k-point RS-GDF stress: non-finite strain contraction".into(),
        ));
    }
    Ok((fs, n_sr3, n_sr2))
}

/// The SR strain walks of the plain fit: `((J3 SR, triplets), (J2 SR, pairs))`.
#[allow(clippy::type_complexity)]
fn sr_strain_walks(
    ctx: &FitCtx<'_>,
    bins: &KSrBins<'_>,
    (st3, plan3): (&Stage<'_>, Option<&SplitPlan>),
    images: &[[f64; 3]],
    terms: KFitStrainTerms,
    budget: usize,
) -> Result<((Mat3, usize), (Mat3, usize)), FerricError> {
    let imgs = if terms.images { 1.0 } else { 0.0 };
    let z = |l: [f64; 3], t: [f64; 3]| Y3::PairMajor(bins.z(l, t));
    let sr3 = match plan3 {
        Some(p) => p.sr3_strain_with(st3, images, imgs, budget, z)?,
        None => sr3_strain_with(st3, images, imgs, budget, z)?,
    };
    let sr2 = match (ctx.mutation.no_metric, ctx.plan) {
        (true, _) => ([[0.0; 3]; 3], 0),
        (false, Some(p)) => p.sr2_strain_with(ctx.st, imgs, budget, |t| bins.wm(t))?,
        (false, None) => sr2_strain_with(ctx.st, imgs, budget, |t| bins.wm(t))?,
    };
    Ok((sr3, sr2))
}

/// Per-K strain contraction of the `J3` LR term at FIXED `Z`:
/// `φ3 = Re Σ_r Σ_ml p_r[ml] Σ_P Zr[r][ml, P] conj(X_P)` and its nine pair-FT
/// strain derivatives `Re Σ dp_r[ab][ml] yv_r[ml]`; also `az_P = Σ_r Σ_ml
/// Zr[r][ml, P] p_r[ml]` for the aux-FT strain.
pub(in crate::rsgdf) fn j3_strain_at_k(
    zr: &[Array2<C64>],
    p: &[Array3<C64>],
    dp: &[[Array3<C64>; 9]],
    gi: usize,
    xc: &Array1<C64>,
) -> (f64, [f64; 9], Array1<C64>) {
    let n = p[0].dim().0;
    let n2 = n * n;
    let mut az = Array1::<C64>::zeros(xc.len());
    let mut phi = 0.0_f64;
    let mut dphi = [0.0_f64; 9];
    for (r, zrr) in zr.iter().enumerate() {
        let yv = zrr.dot(xc);
        let pr = &p[r];
        let pv = Array1::from_shape_fn(n2, |ml| pr[[ml / n, ml % n, gi]]);
        az += &zrr.t().dot(&pv);
        for ml in 0..n2 {
            phi += (pv[ml] * yv[ml]).re;
            for (k, d) in dphi.iter_mut().enumerate() {
                *d += (dp[r][k][[ml / n, ml % n, gi]] * yv[ml]).re;
            }
        }
    }
    (phi, dphi, az)
}

/// The unsplit LR STRAIN pass of one q class: per `K = G + q` (full set),
/// `(1/Ω)[dv φ + v dφ]` for `J3` (`φ3`, [`j3_strain_at_k`]) and `J2`
/// (`φ2 = Re Σ conj(X_P) (Wmᵀ X)_P`), with the aux-FT strain
/// ([`aux_ft_strain_shells`]; phase-invariant, G shape only) and the
/// residue pair-FT strain kernel. Accumulates the LR energies `E3 = (1/Ω) Σ v
/// φ3`, `E2` for the caller's `−δ E` volume terms. Returns the chunk count.
#[allow(clippy::too_many_arguments)]
fn k_lr_strain_unsplit(
    ctx: &FitCtx<'_>,
    kfull: &[[f64; 3]],
    zr: &[Array2<C64>],
    wm: &Array2<C64>,
    chunk_budget: usize,
    terms: &KFitStrainTerms,
    out: &mut LrStrainAcc,
) -> Result<usize, FerricError> {
    let st = ctx.st;
    let (cell, obs) = (st.cell, st.obs);
    let n2 = obs.nbasis() * obs.nbasis();
    let naux = st.aux.nbasis();
    let fac = 1.0 / cell.volume();
    let omega = st.omega;
    let pair_thresh = (0.01 * st.thresh).min(DEFAULT_PAIR_FT_THRESH);
    let wmt = wm.t().to_owned();
    // Per K: X, dX (10 × 16 naux), the weight vectors (6 × 16 naux, 2 × 16 n²).
    let extra_per_g = naux
        .saturating_mul(16 * 16)
        .saturating_add(n2.saturating_mul(16 * 2));
    pair_ft_strain_residues_chunked(
        cell,
        obs,
        kfull,
        ctx.mesh.residue_moduli(),
        pair_thresh,
        chunk_budget,
        extra_per_g,
        terms.pair,
        |_k0, ks, p, dp| {
            let (x, dx) = aux_ft_strain_shells(&st.aux_sh, naux, ks, terms.g_shape);
            for (gi, kvec) in ks.iter().enumerate() {
                let k2 = dot3(kvec, kvec);
                let v = 4.0 * PI / k2 * (-k2 / (4.0 * omega * omega)).exp();
                let dvdk2 = -v * (1.0 / k2 + 1.0 / (4.0 * omega * omega));
                let xg: Array1<C64> = x.column(gi).to_owned();
                let xc = xg.mapv(|z| z.conj());
                let (phi3, dphi3, az) = j3_strain_at_k(zr, p, dp, gi, &xc);
                let wx = wmt.dot(&xg);
                let wcx = wm.dot(&xc);
                let phi2: f64 = (0..naux).map(|pp| (xc[pp] * wx[pp]).re).sum();
                out.e3 += fac * v * phi3;
                out.e2 += fac * v * phi2;
                for a in 0..3 {
                    for b in 0..3 {
                        let kk = 3 * a + b;
                        let dv = if terms.g_shape {
                            dvdk2 * (-2.0 * kvec[a] * kvec[b])
                        } else {
                            0.0
                        };
                        let (mut d3, mut d2) = (dphi3[kk], 0.0_f64);
                        for pp in 0..naux {
                            let dz = dx[[kk, pp, gi]];
                            if terms.aux_ft3 {
                                d3 += (az[pp] * dz.conj()).re;
                            }
                            if terms.aux_ft2 {
                                d2 += (dz.conj() * wx[pp]).re + (dz * wcx[pp]).re;
                            }
                        }
                        out.s3[a][b] += fac * (dv * phi3 + v * d3);
                        out.s2[a][b] += fac * (dv * phi2 + v * d2);
                    }
                }
            }
            Ok(())
        },
    )
}

/// The SR derivative walks: the split's kept calls / compact pairs with a
/// plan (ordered-parallel only), else the unsplit ordered-parallel walks or
/// (`serial_sr`) their frozen serial oracles.
#[allow(clippy::type_complexity)]
fn k_sr_force_parts(
    (st, plan): (&Stage<'_>, Option<&SplitPlan>),
    (st3, plan3): (&Stage<'_>, Option<&SplitPlan>),
    images: &[[f64; 3]],
    bins: &KSrBins<'_>,
    natoms: usize,
    budget: usize,
    mutation: KFitMutation,
) -> Result<((Array2<f64>, Array2<f64>, usize), (Array2<f64>, usize)), FerricError> {
    let naux = st.aux.nbasis();
    let z = |l: [f64; 3], t: [f64; 3]| Y3::PairMajor(bins.z(l, t));
    let sr3 = match (plan3, mutation.serial_sr) {
        (Some(p), _) => p.sr3_force_with(st3, images, natoms, budget, z)?,
        (None, true) => k_sr3_force_serial(st3, images, bins, natoms)?,
        (None, false) => sr3_force(st3, images, natoms, budget, z)?,
    };
    let sr2 = match (plan, mutation.no_metric, mutation.serial_sr) {
        (_, true, _) => (Array2::<f64>::zeros((naux, 3)), 0),
        (Some(p), false, _) => p.sr2_force_with(st, budget, |t| bins.wm(t))?,
        (None, false, true) => k_sr2_force_serial(st, bins)?,
        (None, false, false) => sr2_force(st, budget, |t| bins.wm(t))?,
    };
    Ok((sr3, sr2))
}

/// The phase-folded SR derivative weights of [`kpoint_fit_gradient`]:
/// `zbin[r_L R_T + r_T]` `(n², naux)` and `wmbin[r_T]` `(naux, naux)`,
/// binned by the residues of `L` (mod `mod_l`) and `T` (mod `mod_t`).
struct KSrBins<'a> {
    recip: [[f64; 3]; 3],
    mod_l: [usize; 3],
    mod_t: [usize; 3],
    zbin: &'a [Array2<f64>],
    wmbin: &'a [Array2<f64>],
}

impl<'a> KSrBins<'a> {
    /// Number of `T` residue bins (`∏ mod_t`).
    fn rt(&self) -> usize {
        self.mod_t.iter().product()
    }

    /// The `Z` bin of pair image `L`, aux image `T`.
    fn z(&self, l: [f64; 3], t: [f64; 3]) -> &'a Array2<f64> {
        &self.zbin[residue_index(lattice_coords(&self.recip, &l), self.mod_l) * self.rt()
            + residue_index(lattice_coords(&self.recip, &t), self.mod_t)]
    }

    /// The `Wm` bin of aux image `T`.
    fn wm(&self, t: [f64; 3]) -> &'a Array2<f64> {
        &self.wmbin[residue_index(lattice_coords(&self.recip, &t), self.mod_t)]
    }
}

/// FROZEN pre-parallel serial k-point SR 3-centre force walk (the
/// bit-identity oracle of [`sr3_force`]; do not "improve").
fn k_sr3_force_serial(
    st: &Stage<'_>,
    images: &[[f64; 3]],
    kb: &KSrBins<'_>,
    natoms: usize,
) -> Result<(Array2<f64>, Array2<f64>, usize), FerricError> {
    let (obs, aux) = (st.obs, st.aux);
    let (n, naux) = (obs.nbasis(), aux.nbasis());
    let (b, mod_l, mod_t, rt, zbin) = (kb.recip, kb.mod_l, kb.mod_t, kb.rt(), kb.zbin);
    let sh2at = obs.shell_to_atom().to_vec();
    let mut orb_sr = Array2::<f64>::zeros((natoms, 3));
    let mut aux_sr = Array2::<f64>::zeros((naux, 3));
    let mut eng3 = Engine::new_3center_deriv(Operator::erfc(st.omega), obs, aux, ENGINE_PRECISION)?;
    let n_sr3 = st.sr_three_index_walk(images, |i1, i2, ip, l, t| {
        let blk = match eng3.compute_eri3_deriv_shifted(obs, aux, ip, i1, i2, [t, [0.0; 3], l])? {
            Some(bk) => bk,
            None => return Ok(()),
        };
        let bin = &zbin[residue_index(lattice_coords(&b, &l), mod_l) * rt
            + residue_index(lattice_coords(&b, &t), mod_t)];
        let (a, bs, pa) = (&st.obs_sh[i1], &st.obs_sh[i2], &st.aux_sh[ip]);
        let nb = pa.nfun * a.nfun * bs.nfun;
        let mut ga = [0.0_f64; 3];
        let mut gb = [0.0_f64; 3];
        for pp in 0..pa.nfun {
            let prow = pa.off + pp;
            let mut gpx = [0.0_f64; 3];
            for i in 0..a.nfun {
                let r0 = (a.off + i) * n + bs.off;
                for j in 0..bs.nfun {
                    let yv = bin[(r0 + j, prow)];
                    if yv == 0.0 {
                        continue;
                    }
                    let idx = (pp * a.nfun + i) * bs.nfun + j;
                    for x in 0..3 {
                        gpx[x] += yv * blk[x * nb + idx];
                        ga[x] += yv * blk[(3 + x) * nb + idx];
                        gb[x] += yv * blk[(6 + x) * nb + idx];
                    }
                }
            }
            for x in 0..3 {
                aux_sr[(prow, x)] += gpx[x];
            }
        }
        for x in 0..3 {
            orb_sr[(sh2at[i1], x)] += ga[x];
            orb_sr[(sh2at[i2], x)] += gb[x];
        }
        Ok(())
    })?;
    Ok((orb_sr, aux_sr, n_sr3))
}

/// FROZEN pre-parallel serial k-point SR metric force walk (the
/// bit-identity oracle of [`sr2_force`]; do not "improve").
fn k_sr2_force_serial(
    st: &Stage<'_>,
    kb: &KSrBins<'_>,
) -> Result<(Array2<f64>, usize), FerricError> {
    let aux = st.aux;
    let (b, mod_t, wmbin) = (kb.recip, kb.mod_t, kb.wmbin);
    let mut metric_sr = Array2::<f64>::zeros((aux.nbasis(), 3));
    let mut eng2 = Engine::new_2center_deriv(Operator::erfc(st.omega), aux, ENGINE_PRECISION)?;
    let n_sr2 = st.sr_metric_walk(|ip, iq, t| {
        let blk = match eng2.compute_eri2_deriv_shifted(aux, ip, iq, t)? {
            Some(bk) => bk,
            None => return Ok(()),
        };
        let bin = &wmbin[residue_index(lattice_coords(&b, &t), mod_t)];
        let (p, q) = (&st.aux_sh[ip], &st.aux_sh[iq]);
        let nb = p.nfun * q.nfun;
        for i in 0..p.nfun {
            for j in 0..q.nfun {
                let wv = bin[(p.off + i, q.off + j)];
                if wv == 0.0 {
                    continue;
                }
                for x in 0..3 {
                    let v = wv * blk[x * nb + i * q.nfun + j];
                    metric_sr[(p.off + i, x)] += v;
                    metric_sr[(q.off + j, x)] -= v;
                }
            }
        }
        Ok(())
    })?;
    Ok((metric_sr, n_sr2))
}
