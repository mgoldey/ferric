//! Harmonic vibrational frequencies from numerical differentiation of
//! **analytic** nuclear gradients, and (RHF and UHF with exact J/K only) from
//! the analytic Hessian.
//!
//! [`harmonic_frequencies`] builds the Hessian by central-differencing the
//! analytic gradient with respect to each of the 3N nuclear coordinates:
//!
//! ```text
//! H[a, b] = ( g_a(x_b + delta) - g_a(x_b - delta) ) / (2 * delta)
//! ```
//!
//! That is `6N` gradient evaluations (each a full SCF plus a gradient), the
//! same displacement pattern `ferric_mp2::gradient::rimp2_gradient_fd` uses
//! one derivative order lower. Differentiating an analytic gradient once is
//! numerically far better conditioned than differencing energies twice: the
//! error is `O(delta^2)` truncation plus `O(eps_scf / delta)` noise, rather
//! than `O(eps_scf / delta^2)`.
//!
//! [`harmonic_frequencies_analytic`] instead calls
//! [`crate::hessian::rhf_hessian`] (one SCF, no displacements) and shares steps
//! 3-5 of the pipeline below; [`harmonic_frequencies_analytic_uhf`] and
//! [`harmonic_frequencies_analytic_rohf`] do the
//! same with [`crate::hessian::uhf_hessian`] and [`crate::hessian::rohf_hessian`].
//! They cover closed-shell RHF, UHF (any multiplicity) and ROHF with exact
//! four-centre J/K or with RI-J and/or RI-K and refuse
//! everything else (ROKS and every other KS reference included) with a typed
//! error, so the finite-difference path stays the general one. The refusals
//! that need only the configuration fire before the SCF (`*_hessian_preflight`);
//! those that need the molecule or the fitting basis (ECP shells above f, metric
//! conditioning, RI-K memory) fire in the matching `analytic_*_hessian_available`
//! probe, which [`harmonic_frequencies`] consults first, and otherwise after the
//! SCF.
//!
//! [`harmonic_frequencies_with_scf_correction`]
//! is the finite-difference path on the surface `E_SCF + E_corr` for a
//! correction (dispersion) evaluated from the converged SCF at every displaced
//! geometry, on every reference (RHF/RKS, UHF/UKS, ROHF/ROKS); it never uses
//! the analytic Hessian, so the SCF and the correction parts of its Hessian
//! come from one construction. It is the route of a density-dependent
//! correction (MBD@rsSCS).
//! [`harmonic_frequencies_with_geometric_correction`]
//! serves a correction that depends on the geometry only and carries its own
//! analytic Hessian (D3(BJ)): wherever [`harmonic_frequencies`] would use an
//! analytic SCF Hessian, it adds the correction's Hessian to it; otherwise it
//! is the finite-difference path above.
//!
//! **Analytic gradients only.** There is deliberately no finite-difference-of-
//! finite-difference fallback. A method without an analytic gradient produces a
//! clean typed error naming the method rather than a silently noisy number.
//!
//! All three references have an analytic KS gradient, verified against
//! [`crate::ks_gradient`] rather than assumed:
//!
//! | reference | HF gradient | KS gradient (`xc` set) |
//! |---|---|---|
//! | [`FrequencyReference::Rhf`]  | `rhf_gradient`  | `ks_gradient_closed` |
//! | [`FrequencyReference::Uhf`]  | `uhf_gradient`  | `ks_gradient_uks` |
//! | [`FrequencyReference::Rohf`] | `rohf_gradient` | `ks_gradient_roks` |
//!
//! meta-GGA is implemented for **all three** (τ-dependent terms in
//! `xc_gradient_closed_mgga_from_density` and its polarized sibling), so
//! RKS/UKS/ROKS SCAN frequencies work. Older notes in this repo describe
//! meta-GGA gradients — and open-shell KS gradients generally — as
//! unimplemented; that is stale. Each `ks_gradient_*` raises its own named
//! error for a combination it genuinely cannot handle, and frequencies inherit
//! it rather than falling back to differencing energies.
//!
//! # Pipeline
//!
//! 1. Central-difference the analytic gradient into `H[3N, 3N]` (Cartesian,
//!    Hartree / Bohr^2).
//! 2. Symmetrize `H <- (H + H^T)/2`. The two mixed partials are equal in exact
//!    arithmetic; their difference is a useful noise diagnostic, reported as
//!    [`FrequencyResult::asymmetry`].
//! 3. Mass-weight `H_ij <- H_ij / sqrt(m_i m_j)`, with masses in electron
//!    masses so eigenvalues come out in atomic units.
//! 4. **Project out translations and rotations** (6 modes, or 5 if linear)
//!    before diagonalizing. See [`projection`](self#projection) below.
//! 5. Diagonalize with [`ferric_core::linalg::eigh_dc`] and convert
//!    eigenvalues to wavenumbers.
//!
//! # Projection
//!
//! Skipping step 4 is the classic silent failure: the six zero-frequency modes
//! come out as small nonzero numbers of arbitrary sign, and — worse — they mix
//! into the genuine vibrations when the geometry is not exactly at a
//! stationary point. We build an orthonormal basis for the translation/
//! rotation subspace in *mass-weighted* coordinates and apply
//! `P = I - sum_k |t_k><t_k|` on both sides of the Hessian, which drives those
//! modes to numerically exact zero eigenvalues and leaves the vibrational
//! block untouched.
//!
//! The translation vectors are `sqrt(m_A)` times a unit Cartesian direction on
//! every atom; the rotation vectors are `sqrt(m_A) * (u_k x (R_A - R_com))`
//! about the principal axes of inertia `u_k`. For a linear molecule the
//! moment about the molecular axis vanishes, that rotation is dropped and the
//! subspace has rank 5. [`crate::frequencies::detect_linear`] and the rank use
//! the same criterion on the same moments.
//!
//! # SCF warm start
//!
//! With [`FrequencyConfig::scf_warm_start`] (OPT-IN, default off) every displaced SCF
//! of a finite-difference Hessian starts from the converged orbitals of the
//! UNDISPLACED reference geometry, Löwdin re-orthonormalized in the displaced
//! overlap ([`crate::warm_start`]). It is anchored, not chained: displacement
//! `k` never starts from displacement `k - 1`, so the guess is always one
//! `delta` from its geometry and no SCF residual is carried along the
//! stencil. The fallbacks (cold guess, cold retry of a failed warm SCF) are
//! those of the geometry optimizer.
//!
//! A warm start changes WHERE each SCF stops within its convergence window,
//! and the stencil amplifies that. Each converged exit has a density residual
//! `|δD|_F <= n * density_conv` (`dp_rms < density_conv` over `n²`
//! elements). The analytic gradient is first order in the density (unlike the
//! energy, it is not stationary in the orbitals), so a gradient component
//! moves by at most `K * |δD|_F`, `K` the gradient's density sensitivity.
//! Warm and cold exits are independent, so they differ by at most
//! `2 K n density_conv`, and the central difference `(g(+δ) - g(-δ)) / 2δ`
//! turns that into a Hessian difference of at most
//!
//! ```text
//! |H_warm - H_cold|_max  <=  2 K n density_conv / delta
//! ```
//!
//! (symmetrization does not increase it). At the defaults (`density_conv`
//! 1e-6, `delta` 5e-3) that is `4e-4 K n` Hartree/Bohr². The unit test
//! `warm_fd_hessian_matches_cold_within_the_scf_noise_bound` measures `K` at
//! the reference geometry and asserts the bound on two molecules.
//!
//! MEASURED (that test, default thresholds): water/6-31G RHF
//! `|H_warm - H_cold|_max` 1.4e-4 against a bound of 1.2e-3 (`K` 0.235,
//! `n` 13), largest wavenumber change 0.05 cm^-1; NH3/STO-3G PBE 3.8e-6
//! against 4.3e-4, 0.05 cm^-1. The warm Hessian can be the NOISIER one:
//! its [`FrequencyResult::asymmetry`] was 1.4e-4 on water/6-31G against 7.4e-6
//! cold (NH3: 1.6e-5 against 1.4e-5). A cold SCF typically overshoots
//! `density_conv` on its last iteration, while a warm one starting a few
//! iterations from convergence stops closer to the threshold, so its exits
//! use more of the window the bound allows.
//!
//! That is why the knob is OFF by default. MEASURED (2026-11-07, propane
//! C3H8 at its unoptimized testdata geometry, RHF/def2-SVP, `delta` 5e-3, 67
//! SCF + gradient evaluations, release, 6 rayon threads; reference = cold FD at
//! `density_conv` 1e-10): cold at the default 1e-6 is 0.03 cm^-1 from the
//! reference (asymmetry 8.2e-6, 84.6 s); warm at 1e-6 is 9.4 cm^-1 off on the
//! soft imaginary torsion (-158.5 vs -167.9) and up to 2.2 cm^-1 on real modes
//! (asymmetry 1.8e-4, 57.8 s); warm at 1e-8 is 0.29 cm^-1 off (asymmetry
//! 8.1e-6, 76.5 s); cold at 1e-8 is 0.00 (100.8 s). At matched ACCURACY the
//! warm start saves ~10% at best, so it is opt-in: turn it on together with a
//! `density_conv` about 100x tighter than the cold run would use.
//!
//! # Mass convention
//!
//! Masses are the isotope-averaged IUPAC 2013 standard atomic weights from
//! [`ferric_core::elements::atomic_mass`]. NOTE that PySCF's
//! `Mole.atom_mass_list()` returns *integer isotope mass numbers* by default
//! (O -> 16, not 15.999); its `hessian.thermo.harmonic_analysis` internally
//! uses averaged masses. Comparing against PySCF requires matching this
//! choice — the discrepancy is ~0.4% in frequency, which is far larger than
//! the numerical error of this module and would otherwise look like a bug.

use ferric_core::elements::atomic_mass;
use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ndarray::{Array1, Array2};

use crate::result::ScfResult;
use crate::rhf::{solve_rhf, RhfConfig};
use crate::rohf::solve_rohf;
use crate::screening::SchwarzBounds;
use crate::uhf::solve_uhf;
use crate::warm_start::{
    solve_rhf_warm, solve_rohf_warm, solve_uhf_warm, ScfWarmStart, WarmStartRecord,
};

// Electron masses per unified atomic mass unit (u), CODATA 2018 (one
// definition, shared with molecular dynamics). Masses must be converted to
// electron masses (a.u.) before mass-weighting so the Hessian eigenvalues
// come out in atomic units of angular-frequency-squared.
use ferric_md::AMU_TO_ELECTRON_MASS;

/// Hartree-atomic-unit angular frequency expressed in wavenumbers (cm^-1).
///
/// omega_au -> nu_tilde = omega_au * E_h / (2 pi c hbar), evaluated with CODATA
/// 2018 constants: E_h = 4.359 744 722 21e-18 J, hbar = 1.054 571 817e-34 J s,
/// c = 2.997 924 58e10 cm/s. This equals PySCF's
/// `nist.HARTREE2J / nist.PLANCK / nist.LIGHT_SPEED_SI` route to within a
/// rounding of the last digit.
const AU_FREQ_TO_CM: f64 = 219_474.631_363_2;

/// Default displacement for the central difference, in Bohr.
///
/// 5e-3 Bohr balances `O(delta^2)` truncation against gradient noise. Tighter
/// displacements amplify SCF convergence error; looser ones bite into the
/// harmonic approximation of the numerical derivative itself.
pub const DEFAULT_DELTA: f64 = 5.0e-3;

/// Dimensionless threshold on the ratio of the smallest to the largest
/// principal moment of inertia below which a molecule is treated as linear.
const LINEARITY_THRESH: f64 = 1.0e-6;

/// Which SCF reference to differentiate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrequencyReference {
    /// Closed-shell RHF, or closed-shell KS-DFT when `RhfConfig::xc` is set.
    Rhf,
    /// Spin-unrestricted UHF, or UKS when `RhfConfig::xc` is set.
    Uhf,
    /// Restricted open-shell ROHF, or ROKS when `RhfConfig::xc` is set.
    Rohf,
}

/// How [`harmonic_frequencies`] obtains the Cartesian Hessian.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HessianMethod {
    /// The analytic RHF, UHF or ROHF Hessian ([`crate::hessian`]) when
    /// [`crate::hessian::analytic_hessian_available`] (RHF),
    /// [`crate::hessian::analytic_uhf_hessian_available`] (UHF) or
    /// [`crate::hessian::analytic_rohf_hessian_available`] (ROHF) accepts the
    /// system; for a closed-shell Kohn-Sham reference (`FrequencyReference::Rhf`
    /// with `RhfConfig::xc` set) the analytic moving-grid KS Hessian (the
    /// [`HessianMethod::AnalyticMovingGrid`] route) when
    /// [`crate::hessian::rks_moving_grid_hessian_available`] accepts the
    /// system, and for UKS (`FrequencyReference::Uhf` with `xc` set) the
    /// analytic moving-grid UKS Hessian when
    /// [`crate::hessian::uks_moving_grid_hessian_available`] accepts it, at
    /// every size (measured faster than finite differences from 3 atoms up);
    /// otherwise central differences of the analytic gradient (always for
    /// ROKS, meta-GGA, VV10, range-separated hybrids, external
    /// potentials, an ECP system with shells above f or on the libecpint
    /// backend, and every other configuration those predicates refuse). The
    /// size of the system does not enter for Kohn-Sham. The choice is made before the SCF; an error the chosen analytic path raises
    /// after it (a non-converged SCF included) is returned, never retried with
    /// finite differences, except that a failed UKS response solve (CPHF) runs
    /// the finite-difference route instead, with a warning.
    #[default]
    Auto,
    /// The analytic Hessian; an unsupported configuration is an error. It is
    /// the Hartree-Fock (RHF/UHF/ROHF) Hessian only: a Kohn-Sham `xc` is
    /// refused before the SCF, pointing a closed-shell or UKS request at
    /// [`HessianMethod::AnalyticMovingGrid`]. ROKS has no analytic Hessian;
    /// its frequencies are central differences of the analytic gradient under
    /// `Auto` or `FiniteDifference`.
    Analytic,
    /// Central differences of the analytic gradient (`6N` gradients). For
    /// Kohn-Sham on the default grid it is good to about 1e-7 Ha/Bohr² at a
    /// step of 5e-4 Bohr (the SSF weights and the weight cut limit it); a
    /// larger step adds its `O(delta^2)` truncation, 6e-6 at 4e-3 on NH2.
    FiniteDifference,
    /// OPT-IN: the analytic Hessian of Kohn-Sham on the production (moving)
    /// grid, Becke weight response included: the surface the KS gradient
    /// differentiates, so it agrees with `FiniteDifference` to the
    /// finite-difference error. `FrequencyReference::Rhf` with
    /// `RhfConfig::xc` set runs [`crate::hessian::rks_moving_grid_hessian`];
    /// `FrequencyReference::Uhf` with `xc` set runs
    /// [`crate::hessian::uks_moving_grid_hessian`]. Both cover LDA/GGA, pure
    /// or global hybrid, with exact or RI-J / RI-K. Everything else is
    /// refused with a typed error before the SCF
    /// ([`crate::hessian::rks_moving_grid_hessian_available`],
    /// [`crate::hessian::uks_moving_grid_hessian_available`]): Hartree-Fock,
    /// ROKS, meta-GGA, VV10, range-separated hybrids and external
    /// potentials (an ECP is supported, within the limits of the Hartree-Fock
    /// ECP Hessian: shells up to f, the default quadrature backend). `Auto` selects it for every RKS and UKS system the
    /// matching predicate accepts; `Analytic` never does (it stays the
    /// Hartree-Fock analytic Hessian).
    AnalyticMovingGrid,
}

impl HessianMethod {
    /// Strict parse of a config string: `auto`, `analytic`,
    /// `analytic-moving-grid`, or `fd` / `finite-difference`. Anything else is
    /// an error.
    pub fn parse_config_str(s: &str) -> Result<Self, FerricError> {
        match s {
            "auto" => Ok(Self::Auto),
            "analytic" => Ok(Self::Analytic),
            "analytic-moving-grid" => Ok(Self::AnalyticMovingGrid),
            "fd" | "finite-difference" => Ok(Self::FiniteDifference),
            other => Err(FerricError::General(format!(
                "unknown Hessian method {other:?}: expected \"auto\", \"analytic\", \
                 \"analytic-moving-grid\" or \"fd\""
            ))),
        }
    }
}

/// Which construction produced a [`FrequencyResult`]'s Hessian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HessianSource {
    /// The analytic RHF, UHF or ROHF Hessian.
    Analytic,
    /// Central differences of the analytic gradient.
    FiniteDifference,
    /// The analytic RKS or UKS Hessian on the moving grid
    /// ([`HessianMethod::AnalyticMovingGrid`]).
    AnalyticMovingGrid,
}

impl HessianSource {
    /// `"analytic"`, `"finite-difference"` or `"analytic-moving-grid"`.
    pub fn label(&self) -> &'static str {
        match self {
            HessianSource::Analytic => "analytic",
            HessianSource::FiniteDifference => "finite-difference",
            HessianSource::AnalyticMovingGrid => "analytic-moving-grid",
        }
    }
}

/// Configuration for a frequency calculation.
#[derive(Debug, Clone)]
pub struct FrequencyConfig {
    /// Central-difference displacement in Bohr. See [`DEFAULT_DELTA`]. Unused
    /// when the Hessian is analytic.
    pub delta: f64,
    /// Which SCF reference to use.
    pub reference: FrequencyReference,
    /// Analytic Hessian or finite differences. See [`HessianMethod`].
    pub hessian: HessianMethod,
    /// Finite-difference Hessians: start every displaced SCF from the
    /// converged orbitals of the UNDISPLACED reference geometry
    /// ([`crate::warm_start::ScfWarmStart::anchored`]), not from MINAO.
    /// Each displacement starts from the reference, never from the previous
    /// displacement, so SCF residuals do not accumulate along the stencil.
    /// The warm and cold Hessians differ only at the SCF convergence level,
    /// amplified by the stencil's `1/delta` (see the module docs, "SCF warm
    /// start"). Default `false` (OPT-IN): at equal `density_conv` the warm
    /// Hessian is measurably noisier than the cold one (module docs); unused
    /// by the analytic Hessians (one SCF).
    pub scf_warm_start: bool,
    /// Finite-difference Hessians: keep every completed displaced gradient in
    /// this resume file and reuse the stored ones
    /// ([`crate::geom_restart`]). The identity adds the reference geometry
    /// and `delta`, so another step size is refused. Each stored row is the
    /// gradient a fresh run computes at that displacement (the reference SCF,
    /// and with it a warm start's anchor, is solved again on every run), so a
    /// resumed Hessian is bit-identical to an uninterrupted one. `None` (the
    /// default) writes nothing; unused by the analytic Hessians.
    pub fd_resume: Option<crate::geom_restart::ResumeSpec>,
}

impl Default for FrequencyConfig {
    fn default() -> Self {
        Self {
            delta: DEFAULT_DELTA,
            reference: FrequencyReference::Rhf,
            hessian: HessianMethod::Auto,
            scf_warm_start: false,
            fd_resume: None,
        }
    }
}

/// Result of a harmonic frequency calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct FrequencyResult {
    /// Vibrational wavenumbers in cm^-1, ascending. Length `3N - 6`
    /// (`3N - 5` if linear). A negative entry denotes an **imaginary**
    /// frequency (a mode with a negative force constant), reported as a
    /// negative number by the usual convention.
    pub frequencies: Vec<f64>,
    /// Wavenumbers of the projected-out translation/rotation modes, in cm^-1.
    /// These should be numerically zero; they are retained as a diagnostic.
    pub trans_rot_frequencies: Vec<f64>,
    /// Normal-mode displacement vectors in *Cartesian* coordinates, one row
    /// per mode, `3N` entries each: the unit eigenvectors of the
    /// mass-weighted Hessian (masses in electron masses) divided back through
    /// by `sqrt(m)`, so `sum_i m_i x_i^2 = 1` with `m` in electron masses and
    /// each row is `dR/dQ` for the mass-weighted normal coordinate `Q`
    /// ([`crate::infrared`] contracts dipole derivatives with them as is).
    pub normal_modes: Array2<f64>,
    /// Whether the molecule was detected as linear (so `3N - 5` modes).
    pub is_linear: bool,
    /// The symmetrized mass-weighted Hessian actually diagonalized, in atomic
    /// units.
    pub mass_weighted_hessian: Array2<f64>,
    /// Cartesian Hessian before mass-weighting, Hartree/Bohr^2, symmetrized.
    pub cartesian_hessian: Array2<f64>,
    /// Largest `|H_ij - H_ji|` in the raw Cartesian Hessian before
    /// symmetrization, Hartree/Bohr^2. This is a direct measure of the
    /// numerical noise floor: it is zero in exact arithmetic, so a large value
    /// means the displacement or the SCF convergence is badly chosen.
    pub asymmetry: f64,
    /// Number of analytic gradient evaluations performed (`6N`; 0 for an
    /// analytic Hessian).
    pub n_gradient_evaluations: usize,
    /// Which construction produced the Hessian.
    pub hessian_source: HessianSource,
    /// Electronic energy at the *undisplaced* input geometry. From
    /// [`harmonic_frequencies_with_scf_correction`] this INCLUDES the
    /// correction ([`Self::correction_energy`]).
    pub energy: f64,
    /// The energy correction (e.g. dispersion) at the undisplaced geometry,
    /// Hartree, already included in [`Self::energy`]. Zero from every entry
    /// point except [`harmonic_frequencies_with_scf_correction`].
    pub correction_energy: f64,
    /// Per-SCF warm-start records of a finite-difference Hessian, reference
    /// geometry first, then the displacements in stencil order (empty for an
    /// analytic Hessian and for [`harmonic_frequencies_from_gradient`]).
    pub scf_warm_start: Vec<WarmStartRecord>,
    /// The RI-K exchange metric's conditioning and the analytic Hessian's
    /// conditioning error bound, when an analytic route with fitted exchange
    /// produced the Hessian through [`harmonic_frequencies`] (`None`
    /// otherwise). Recorded in the frequency certificate.
    pub rik_metric: Option<crate::hessian_df_k::RikConditioning>,
    /// The SCF at the undisplaced geometry the Hessian was built on, with
    /// the config it was solved with. Every route of [`harmonic_frequencies`]
    /// solves it anyway; a caller that certifies the reference point reads it
    /// here instead of solving it again. `None` for a result that did not
    /// come from an SCF ([`harmonic_frequencies_from_gradient`],
    /// [`frequencies_from_cartesian_hessian`]).
    pub reference_scf: Option<std::sync::Arc<ReferenceScf>>,
}

/// The reference-geometry SCF of a frequency run and the config that solved
/// it ([`FrequencyResult::reference_scf`]).
#[derive(Debug, Clone)]
pub struct ReferenceScf {
    /// The converged SCF at the undisplaced geometry.
    pub scf: ScfResult,
    /// The config it was solved with: the frequency task's
    /// ([`RhfConfig::for_geometry_task`]), after
    /// [`crate::gradient::gradient_task_config`] on the finite-difference
    /// routes, without any raw-tensor hand-off.
    pub config: RhfConfig,
}

impl FrequencyResult {
    /// `self` carrying `scf`, solved at the undisplaced geometry with `config`,
    /// as its [`reference_scf`](Self::reference_scf).
    fn with_reference_scf(mut self, scf: ScfResult, config: &RhfConfig) -> Self {
        self.reference_scf = Some(std::sync::Arc::new(ReferenceScf {
            scf,
            config: config.clone(),
        }));
        self
    }

    /// Zero-point vibrational energy in Hartree, `0.5 * sum(h nu)`.
    ///
    /// Imaginary modes (negative entries) are skipped — a ZPE is only
    /// physically meaningful at a true minimum, and including an imaginary
    /// mode would silently produce a complex or wrong number.
    pub fn zero_point_energy(&self) -> f64 {
        0.5 * self
            .frequencies
            .iter()
            .filter(|f| **f > 0.0)
            .map(|f| f / AU_FREQ_TO_CM)
            .sum::<f64>()
    }

    /// Number of imaginary (negative) frequencies. Zero at a minimum, one at a
    /// first-order saddle point.
    pub fn n_imaginary(&self) -> usize {
        self.frequencies.iter().filter(|f| **f < 0.0).count()
    }
}

/// Compute harmonic vibrational frequencies.
///
/// With `freq_config.hessian` = [`HessianMethod::Auto`] (the default) the
/// Hessian is analytic for an RHF or UHF system the analytic path supports
/// ([`crate::hessian::analytic_hessian_available`],
/// [`crate::hessian::analytic_uhf_hessian_available`]): one SCF plus CPHF. Every
/// other case central-differences the analytic nuclear gradient, performing
/// `6N` SCF-plus-gradient evaluations, except an RKS or UKS system the
/// analytic moving-grid KS Hessian supports, which `Auto` sends to
/// [`harmonic_frequencies_ks_moving_grid`] or
/// [`harmonic_frequencies_uks_moving_grid`] (one SCF plus CPKS; their errors
/// are returned). `FrequencyResult::hessian_source`
/// says which ran. [`HessianMethod::AnalyticMovingGrid`] runs
/// [`harmonic_frequencies_ks_moving_grid`] and returns its errors.
/// The input geometry should be a
/// converged stationary point; nothing here verifies that, and frequencies at
/// a non-stationary geometry are not physically meaningful (the residual
/// gradient contaminates the projection).
///
/// Returns a typed error if the requested method has no analytic gradient
/// (meta-GGA), naming the method.
pub fn harmonic_frequencies(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
    freq_config: &FrequencyConfig,
) -> Result<FrequencyResult, FerricError> {
    crate::x2c::refuse_relativistic(
        scf_config.relativistic,
        "harmonic frequencies (analytic Hessian or finite differences of the gradient)",
    )?;
    let scf_config = &scf_config.for_geometry_task();
    let natoms = mol.atoms.len();
    if natoms < 2 {
        return Err(FerricError::General(format!(
            "harmonic frequencies require at least 2 atoms, got {natoms}"
        )));
    }
    if let Some(res) = analytic_route(ctx, mol, basis_name, op, scf_config, freq_config)? {
        note_unused_fd_resume(freq_config);
        return Ok(res);
    }
    if !(freq_config.delta.is_finite() && freq_config.delta > 0.0) {
        return Err(FerricError::General(format!(
            "frequency displacement delta must be finite and positive, got {}",
            freq_config.delta
        )));
    }

    // Fail fast on a missing mass before spending 6N SCF evaluations.
    let masses = atom_masses(mol)?;
    // And on a resume file of another calculation.
    let mut rows = open_fd_rows(freq_config.fd_resume.as_ref(), mol, freq_config.delta)?;

    // Energy at the undisplaced geometry, and an early check that the method
    // combination actually produces a gradient at all.
    // The reference SCF is the anchor every displaced SCF warm-starts from.
    let mut warm = ScfWarmStart::anchored(freq_config.scf_warm_start);
    let reference = freq_config.reference;
    let (energy, _, reference_scf) =
        energy_gradient_and_result(ctx, mol, basis_name, op, scf_config, reference, &mut warm)?;

    let mut res = fd_hessian_frequencies(
        mol,
        &masses,
        freq_config.delta,
        energy,
        rows.as_mut(),
        |m| {
            energy_gradient_and_result(ctx, m, basis_name, op, scf_config, reference, &mut warm)
                .map(|(_, g, _)| g)
        },
    )?
    .with_reference_scf(
        reference_scf,
        &crate::gradient::gradient_task_config(scf_config),
    );
    attach_warm_start(&mut res, warm);
    Ok(res)
}

/// A corrected surface point: the corrected energy, the correction, the
/// corrected gradient and the SCF they were built on.
type CorrectedPoint = (f64, f64, Array2<f64>, ScfResult);

/// Print the warm-start summary of a finite-difference Hessian (nothing when
/// it is off) and keep its records on the result.
fn attach_warm_start(res: &mut FrequencyResult, warm: ScfWarmStart) {
    if let Some(line) = warm.summary() {
        println!("{line}");
    }
    res.scf_warm_start = warm.records().to_vec();
}

/// Why an analytic Hessian cannot serve a corrected surface, or `None` for
/// the finite-difference methods.
fn analytic_with_correction_refusal(method: HessianMethod) -> Option<&'static str> {
    match method {
        HessianMethod::Analytic => Some(
            "harmonic frequencies with an SCF energy correction: hessian = \"analytic\" is \
             not available. The analytic SCF Hessian has no correction term, and adding a \
             finite-difference correction Hessian to it would mix two constructions; use \
             \"auto\" or \"fd\" (central differences of the corrected analytic gradient).",
        ),
        HessianMethod::AnalyticMovingGrid => Some(
            "harmonic frequencies with an SCF energy correction: hessian = \
             \"analytic-moving-grid\" is not available. The analytic moving-grid Kohn-Sham \
             Hessian has no correction term; use \"auto\" or \"fd\" (central differences of the \
             corrected analytic gradient).",
        ),
        HessianMethod::Auto | HessianMethod::FiniteDifference => None,
    }
}

/// The configuration checks of [`harmonic_frequencies_with_scf_correction`]
/// that need no SCF: no analytic Hessian, a finite positive displacement.
/// Public so a caller can run them before any expensive setup of its
/// correction (e.g. MBD@rsSCS's free-atom SCFs).
pub fn check_scf_correction_config(freq_config: &FrequencyConfig) -> Result<(), FerricError> {
    if let Some(why) = analytic_with_correction_refusal(freq_config.hessian) {
        return Err(FerricError::General(why.to_string()));
    }
    if !(freq_config.delta.is_finite() && freq_config.delta > 0.0) {
        return Err(FerricError::General(format!(
            "frequency displacement delta must be finite and positive, got {}",
            freq_config.delta
        )));
    }
    Ok(())
}

/// Harmonic frequencies on the surface `E_SCF + E_corr`, where the correction
/// is evaluated from the CONVERGED SCF at every geometry.
///
/// The SCF is the one `freq_config.reference` selects, exactly as in
/// [`harmonic_frequencies`]: RHF/RKS, UHF/UKS ([`solve_uhf`]) or ROHF/ROKS
/// ([`solve_rohf`]), KS whenever `scf_config.xc` is set. The closure receives
/// that reference's [`ScfResult`] (its `spin` says which), so a
/// density-dependent correction such as MBD@rsSCS can take the matching spin
/// densities and Z-vector. One finite-difference core serves all three
/// references; only the SCF + gradient at a geometry differs.
///
/// The frequency counterpart of
/// [`crate::optimize::optimize_geometry_with_scf_correction`] and its open-shell
/// siblings [`crate::optimize::optimize_geometry_uhf_with_scf_correction`] /
/// [`crate::optimize::optimize_geometry_rohf_with_scf_correction`], with the
/// same closure contract: `correction(mol, scf)` returns `(E_corr, Some(dE_corr/dR))`
/// at `mol`, given the SCF that converged there, or `(0.0, None)` for no
/// correction. It is how a dispersion model (D3(BJ), MBD@rsSCS) reaches the
/// Hessian without `ferric-scf` depending on any dispersion crate.
///
/// The Hessian is ALWAYS the central difference of the corrected analytic
/// gradient `g_SCF + g_corr`, both evaluated at each displaced geometry from
/// that geometry's own SCF. A correction that depends on the density (MBD@rsSCS
/// through its Hirshfeld volumes) is therefore differentiated on exactly the
/// surface its gradient describes, as long as that gradient is exact — this
/// function cannot check that, and a gradient missing its orbital-relaxation
/// term would give a Hessian of a different surface.
///
/// Refused with a typed error and before any SCF:
/// * `freq_config.hessian` = [`HessianMethod::Analytic`] — the analytic SCF
///   Hessian has no correction term, and adding a finite-difference correction
///   Hessian to it would mix two constructions on one surface. `Auto` runs
///   finite differences here.
///
/// The correction is called first at the undisplaced geometry, then at the
/// `+delta` and `-delta` displacement of each Cartesian coordinate in order
/// (atom-major, x/y/z). [`FrequencyResult::energy`] is the CORRECTED energy at
/// the undisplaced geometry and [`FrequencyResult::correction_energy`] the
/// correction part of it. With a closure that always returns `(0.0, None)`
/// the result is bit-identical to [`harmonic_frequencies`] run with
/// [`HessianMethod::FiniteDifference`] on the same reference.
pub fn harmonic_frequencies_with_scf_correction(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
    freq_config: &FrequencyConfig,
    mut correction: impl FnMut(&Molecule, &ScfResult) -> Result<(f64, Option<Array2<f64>>), FerricError>,
) -> Result<FrequencyResult, FerricError> {
    crate::x2c::refuse_relativistic(
        scf_config.relativistic,
        "harmonic frequencies (analytic Hessian or finite differences of the gradient)",
    )?;
    let scf_config = &scf_config.for_geometry_task();
    let natoms = mol.atoms.len();
    if natoms < 2 {
        return Err(FerricError::General(format!(
            "harmonic frequencies require at least 2 atoms, got {natoms}"
        )));
    }
    check_scf_correction_config(freq_config)?;
    let masses = atom_masses(mol)?;
    let mut rows = open_fd_rows(freq_config.fd_resume.as_ref(), mol, freq_config.delta)?;

    let mut warm = ScfWarmStart::anchored(freq_config.scf_warm_start);
    let mut corrected = |m: &Molecule| -> Result<CorrectedPoint, FerricError> {
        let (e, mut g, scf) = energy_gradient_and_result(
            ctx,
            m,
            basis_name,
            op,
            scf_config,
            freq_config.reference,
            &mut warm,
        )?;
        let (de, dg) = correction(m, &scf)?;
        if de != 0.0 || dg.is_some() {
            let dg = dg.ok_or_else(|| {
                FerricError::General(
                    "harmonic frequencies: the energy correction returned a value but no \
                     gradient, so the Hessian would be that of the UNCORRECTED surface while \
                     the energy is reported corrected"
                        .to_string(),
                )
            })?;
            if dg.shape() != g.shape() {
                return Err(FerricError::General(format!(
                    "harmonic frequencies: correction gradient is {:?} but the SCF gradient \
                     is {:?}",
                    dg.shape(),
                    g.shape()
                )));
            }
            g = g + dg;
        }
        Ok((e + de, de, g, scf))
    };

    let (energy, correction_energy, _, reference_scf) = corrected(mol)?;
    let mut res = fd_hessian_frequencies(
        mol,
        &masses,
        freq_config.delta,
        energy,
        rows.as_mut(),
        |m| corrected(m).map(|(_, _, g, _)| g),
    )?
    .with_reference_scf(
        reference_scf,
        &crate::gradient::gradient_task_config(scf_config),
    );
    res.correction_energy = correction_energy;
    attach_warm_start(&mut res, warm);
    Ok(res)
}

/// A correction that depends on the geometry only (no density), evaluated
/// with its exact analytic gradient and Hessian: what
/// [`harmonic_frequencies_with_geometric_correction`] adds to the SCF surface.
/// D3(BJ) is one (`ferric_d3::d3bj_hessian_for_molecule`); MBD@rsSCS is not
/// (its Hirshfeld volumes follow the density).
#[derive(Debug, Clone)]
pub struct GeometricCorrection {
    /// `E_corr`, Hartree.
    pub energy: f64,
    /// `dE_corr/dR`, `(natoms, 3)`, Hartree/Bohr.
    pub gradient: Array2<f64>,
    /// `d²E_corr/dR²`, `(3N, 3N)` with index `3·atom + xyz`, Hartree/Bohr².
    pub hessian: Array2<f64>,
}

/// Harmonic frequencies on `E_SCF + E_corr` for a GEOMETRY-ONLY correction
/// ([`GeometricCorrection`], e.g. D3(BJ)).
///
/// The SCF Hessian is chosen exactly as [`harmonic_frequencies`] chooses it
/// (`freq_config.hessian`, the same pre-SCF predicates). When that choice is
/// an analytic Hessian, the result is the analytic SCF Hessian plus
/// `correction(mol).hessian` at the undisplaced geometry: both are exact
/// second derivatives of their own terms, so the sum is the Hessian of the
/// corrected surface with no finite-difference error. When it is finite
/// differences, the run is [`harmonic_frequencies_with_scf_correction`] with
/// the correction's energy and gradient (the Hessian part unused).
///
/// `correction` is called first at the undisplaced geometry, before any SCF,
/// so its own refusals cost nothing. [`FrequencyResult::energy`] is the
/// corrected energy and [`FrequencyResult::correction_energy`] the correction;
/// `hessian_source` says which construction produced the SCF part.
pub fn harmonic_frequencies_with_geometric_correction(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
    freq_config: &FrequencyConfig,
    mut correction: impl FnMut(&Molecule) -> Result<GeometricCorrection, FerricError>,
) -> Result<FrequencyResult, FerricError> {
    crate::x2c::refuse_relativistic(
        scf_config.relativistic,
        "harmonic frequencies (analytic Hessian or finite differences of the gradient)",
    )?;
    let scf_config = &scf_config.for_geometry_task();
    require_two_atoms(mol)?;
    let at_reference = correction(mol)?;
    check_geometric_correction_shape(mol, &at_reference)?;
    if let Some(res) = analytic_route(ctx, mol, basis_name, op, scf_config, freq_config)? {
        note_unused_fd_resume(freq_config);
        return with_correction_hessian(mol, res, &at_reference);
    }
    harmonic_frequencies_with_scf_correction(
        ctx,
        mol,
        basis_name,
        op,
        scf_config,
        freq_config,
        |m, _| {
            let c = correction(m)?;
            Ok((c.energy, Some(c.gradient)))
        },
    )
}

fn check_geometric_correction_shape(
    mol: &Molecule,
    c: &GeometricCorrection,
) -> Result<(), FerricError> {
    let (n, n3) = (mol.atoms.len(), 3 * mol.atoms.len());
    if c.gradient.dim() != (n, 3) || c.hessian.dim() != (n3, n3) {
        return Err(FerricError::General(format!(
            "harmonic frequencies: correction gradient {:?} / Hessian {:?} for {n} atoms \
             (expected ({n}, 3) / ({n3}, {n3}))",
            c.gradient.dim(),
            c.hessian.dim()
        )));
    }
    Ok(())
}

/// The analytic-route result `res` with the correction's Hessian added to its
/// Cartesian Hessian (then mass-weighted, projected and diagonalized again)
/// and its energy to the reported energy. Everything describing the SCF part
/// (source, response asymmetry, metric conditioning, reference SCF) is kept.
fn with_correction_hessian(
    mol: &Molecule,
    res: FrequencyResult,
    c: &GeometricCorrection,
) -> Result<FrequencyResult, FerricError> {
    let masses = atom_masses(mol)?;
    let h = &res.cartesian_hessian + &c.hessian;
    let mut out = frequencies_from_cartesian_hessian(mol, &h, &masses)?;
    out.asymmetry = res.asymmetry;
    out.n_gradient_evaluations = res.n_gradient_evaluations;
    out.hessian_source = res.hessian_source;
    out.energy = res.energy + c.energy;
    out.correction_energy = c.energy;
    out.scf_warm_start = res.scf_warm_start;
    out.rik_metric = res.rik_metric;
    out.reference_scf = res.reference_scf;
    Ok(out)
}

/// Harmonic frequencies on an arbitrary surface supplied as a gradient closure.
///
/// `gradient_at(mol)` returns `dE/dR` in Hartree/Bohr (`[natoms, 3]`) at a
/// displaced geometry; `energy` is the energy at `mol` itself. The Hessian is
/// the central difference of that gradient (`6N` evaluations, displacement
/// `delta` in Bohr), followed by the same symmetrization, mass-weighting and
/// translation/rotation projection as [`harmonic_frequencies`]. It is how a
/// method outside `ferric-scf` (GFN-xTB in `ferric-xtb`) reuses the existing
/// machinery. Errors from the closure abort and are returned.
pub fn harmonic_frequencies_from_gradient(
    mol: &Molecule,
    delta: f64,
    energy: f64,
    gradient_at: impl FnMut(&Molecule) -> Result<Array2<f64>, FerricError>,
) -> Result<FrequencyResult, FerricError> {
    harmonic_frequencies_from_gradient_resumable(mol, delta, energy, None, gradient_at)
}

/// [`harmonic_frequencies_from_gradient`] with the stencil's completed rows
/// kept in (and reused from) the resume file `resume`
/// ([`FrequencyConfig::fd_resume`]); `None` is
/// [`harmonic_frequencies_from_gradient`]. The caller's identity must pin the
/// surface `gradient_at` evaluates; this adds the geometry and `delta`.
pub fn harmonic_frequencies_from_gradient_resumable(
    mol: &Molecule,
    delta: f64,
    energy: f64,
    resume: Option<&crate::geom_restart::ResumeSpec>,
    gradient_at: impl FnMut(&Molecule) -> Result<Array2<f64>, FerricError>,
) -> Result<FrequencyResult, FerricError> {
    let natoms = mol.atoms.len();
    if natoms < 2 {
        return Err(FerricError::General(format!(
            "harmonic frequencies require at least 2 atoms, got {natoms}"
        )));
    }
    if !(delta.is_finite() && delta > 0.0) {
        return Err(FerricError::General(format!(
            "frequency displacement delta must be finite and positive, got {delta}"
        )));
    }
    let masses = atom_masses(mol)?;
    let mut rows = open_fd_rows(resume, mol, delta)?;
    fd_hessian_frequencies(mol, &masses, delta, energy, rows.as_mut(), gradient_at)
}

/// The resume file of a finite-difference stencil, opened and checked
/// before any displaced gradient is computed.
fn open_fd_rows(
    resume: Option<&crate::geom_restart::ResumeSpec>,
    mol: &Molecule,
    delta: f64,
) -> Result<Option<crate::geom_restart::FdRows>, FerricError> {
    resume
        .map(|spec| crate::geom_restart::FdRows::open(spec, mol, delta))
        .transpose()
}

/// Say so when a resume file was asked for and an analytic Hessian ran.
fn note_unused_fd_resume(freq_config: &FrequencyConfig) {
    if let Some(spec) = &freq_config.fd_resume {
        println!(
            "note: the Hessian is analytic (one SCF), so the finite-difference resume \
             file {} was neither read nor written",
            spec.path.display()
        );
    }
}

/// Steps 1-5 of the finite-difference pipeline: central-difference
/// `gradient_at` over every Cartesian coordinate, symmetrize (recording the
/// asymmetry), and hand the Hessian to [`frequencies_from_cartesian_hessian`].
/// `energy` is the already-computed energy at the undisplaced geometry.
/// With `rows`, a stored displaced gradient is used instead of calling
/// `gradient_at`, and each computed one is appended there as soon as it
/// exists; `n_gradient_evaluations` counts the stencil's gradients either way.
fn fd_hessian_frequencies(
    mol: &Molecule,
    masses: &[f64],
    delta: f64,
    energy: f64,
    mut rows: Option<&mut crate::geom_restart::FdRows>,
    mut gradient_at: impl FnMut(&Molecule) -> Result<Array2<f64>, FerricError>,
) -> Result<FrequencyResult, FerricError> {
    let natoms = mol.atoms.len();
    let mut displaced = |b: usize, plus: bool, m: &Molecule| -> Result<Array2<f64>, FerricError> {
        if let Some(stored) = rows.as_deref().and_then(|r| r.get(b, plus)) {
            return Array2::from_shape_vec((natoms, 3), stored.to_vec())
                .map_err(|e| FerricError::General(format!("stored gradient row: {e}")));
        }
        let g = gradient_at(m)?;
        if let Some(r) = rows.as_deref_mut() {
            if g.dim() != (natoms, 3) {
                return Err(FerricError::General(format!(
                    "harmonic frequencies: the gradient is {:?} for {natoms} atoms",
                    g.dim()
                )));
            }
            r.append(b, plus, &g.iter().copied().collect::<Vec<_>>())?;
        }
        Ok(g)
    };
    let n_coord = 3 * mol.atoms.len();

    // --- Step 1: central-difference the analytic gradient -----------------
    // Column b of the Hessian is d(g)/d(x_b), so we displace coordinate b and
    // collect the whole 3N-vector gradient at each of the two displacements.
    let mut hess = Array2::<f64>::zeros((n_coord, n_coord));
    let mut n_evals = 0usize;

    for b in 0..n_coord {
        let atom = b / 3;
        let coord = b % 3;

        let mut mol_p = mol.clone();
        let mut mol_m = mol.clone();
        displace(&mut mol_p, atom, coord, delta);
        displace(&mut mol_m, atom, coord, -delta);

        let g_p = displaced(b, true, &mol_p)?;
        let g_m = displaced(b, false, &mol_m)?;
        n_evals += 2;

        for a in 0..n_coord {
            let (ai, ac) = (a / 3, a % 3);
            hess[(a, b)] = (g_p[(ai, ac)] - g_m[(ai, ac)]) / (2.0 * delta);
        }
    }

    // --- Step 2: symmetrize, recording the asymmetry as a noise probe -----
    let mut asymmetry: f64 = 0.0;
    for i in 0..n_coord {
        for j in (i + 1)..n_coord {
            asymmetry = asymmetry.max((hess[(i, j)] - hess[(j, i)]).abs());
        }
    }
    let cartesian_hessian = {
        let mut h = hess.clone();
        for i in 0..n_coord {
            for j in 0..n_coord {
                h[(i, j)] = 0.5 * (hess[(i, j)] + hess[(j, i)]);
            }
        }
        h
    };

    // --- Steps 3-5 --------------------------------------------------------
    let mut result = frequencies_from_cartesian_hessian(mol, &cartesian_hessian, masses)?;
    result.asymmetry = asymmetry;
    result.n_gradient_evaluations = n_evals;
    result.energy = energy;
    Ok(result)
}

/// The analytic routes of [`harmonic_frequencies`]: the explicit
/// moving-grid KS Hessian; for `Auto` on a closed-shell KS reference the
/// moving-grid KS Hessian where it applies ([`auto_moving_grid`]); else
/// [`analytic_if_selected`].
fn analytic_route(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
    freq_config: &FrequencyConfig,
) -> Result<Option<FrequencyResult>, FerricError> {
    let reference = freq_config.reference;
    match freq_config.hessian {
        HessianMethod::AnalyticMovingGrid if reference == FrequencyReference::Uhf => {
            harmonic_frequencies_uks_moving_grid(ctx, mol, basis_name, op, scf_config).map(Some)
        }
        HessianMethod::AnalyticMovingGrid => {
            harmonic_frequencies_ks_moving_grid(ctx, mol, basis_name, op, scf_config, reference)
                .map(Some)
        }
        HessianMethod::Auto if is_closed_shell_ks(scf_config, reference) => {
            auto_moving_grid(ctx, mol, basis_name, op, scf_config)
        }
        HessianMethod::Auto if is_uks(scf_config, reference) => {
            auto_uks_moving_grid(ctx, mol, basis_name, op, scf_config)
        }
        _ => analytic_if_selected(ctx, mol, basis_name, op, scf_config, freq_config),
    }
}

/// A closed-shell Kohn-Sham reference: the one `Auto` sends to the
/// closed-shell moving-grid KS Hessian. A UKS reference has its own route
/// ([`is_uks`]); ROKS and Hartree-Fock keep theirs.
fn is_closed_shell_ks(scf_config: &RhfConfig, reference: FrequencyReference) -> bool {
    reference == FrequencyReference::Rhf && scf_config.xc.is_some()
}

/// A UKS reference: `Auto` sends it to the analytic moving-grid UKS Hessian
/// where [`crate::hessian::uks_moving_grid_hessian_available`] accepts it.
fn is_uks(scf_config: &RhfConfig, reference: FrequencyReference) -> bool {
    reference == FrequencyReference::Uhf && scf_config.xc.is_some()
}

/// `Auto` for a UKS reference: the analytic moving-grid UKS Hessian when
/// [`crate::hessian::uks_moving_grid_hessian_available`] accepts the system
/// (the predicate the explicit [`HessianMethod::AnalyticMovingGrid`] route
/// refuses on), `None` (finite differences) otherwise; as for
/// [`auto_moving_grid`], an error after that decision is returned, EXCEPT a
/// failure of the coupled-perturbed response solve
/// ([`crate::hessian::is_response_failure`]), which runs the finite-difference
/// route instead with a warning. MEASURED (2026-11-08): OH / STO-3G PBE, a
/// ²Π radical whose β π hole can rotate about the bond at no energy cost (an
/// exact zero mode of the UKS orbital Hessian), meets `pᵀAp = −1.9e-10` in the
/// CPHF: the response of a singular orbital Hessian is not defined there,
/// while the finite-difference Hessian of the gradient is (one O-H stretch).
fn auto_uks_moving_grid(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
) -> Result<Option<FrequencyResult>, FerricError> {
    let Some(rik_metric) = auto_moving_grid_support(mol, basis_name, op, scf_config, true) else {
        return Ok(None);
    };
    match harmonic_frequencies_uks_moving_grid(ctx, mol, basis_name, op, scf_config) {
        Err(e) if crate::hessian::is_response_failure(&e) => {
            eprintln!(
                "warning: the analytic UKS Hessian's response solve failed ({e}); \
                 hessian = \"auto\" falls back to finite differences of the gradient"
            );
            Ok(None)
        }
        r => r.map(|res| Some(with_rik_metric(res, rik_metric))),
    }
}

/// The pre-SCF moving-grid check `Auto` consults (UKS when `open_shell`, else
/// RKS): `Some` with the exchange metric's conditioning when the system is
/// supported, `None` (finite differences) otherwise.
fn auto_moving_grid_support(
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
    open_shell: bool,
) -> Option<Option<crate::hessian_df_k::RikConditioning>> {
    let check = if open_shell {
        crate::hessian::uks_moving_grid_hessian_check
    } else {
        crate::hessian::rks_moving_grid_hessian_check
    };
    ferric_core::basis::bundled(basis_name)
        .and_then(|bs| PreparedBasis::new(mol, &bs))
        .and_then(|prep| check(mol, &prep, op, scf_config, crate::hessian::MetricGate::Auto))
        .map_err(|e| warn_if_libint_lacks_class(&e))
        .ok()
}

/// `res` with the exchange metric's conditioning recorded (it is decided by
/// the pre-SCF check, before the Hessian runs).
fn with_rik_metric(
    mut res: FrequencyResult,
    rik_metric: Option<crate::hessian_df_k::RikConditioning>,
) -> FrequencyResult {
    if res.rik_metric.is_none() {
        res.rik_metric = rik_metric;
    }
    res
}

/// A frequency run needs at least two atoms.
fn require_two_atoms(mol: &Molecule) -> Result<(), FerricError> {
    let natoms = mol.atoms.len();
    if natoms < 2 {
        return Err(FerricError::General(format!(
            "harmonic frequencies require at least 2 atoms, got {natoms}"
        )));
    }
    Ok(())
}

/// `freq` with the reference SCF it was built on and the exchange metric's
/// conditioning ([`with_rik_metric`]) recorded.
fn with_reference_and_metric(
    freq: FrequencyResult,
    scf: ScfResult,
    config: &RhfConfig,
    rik_metric: Option<crate::hessian_df_k::RikConditioning>,
) -> FrequencyResult {
    with_rik_metric(freq.with_reference_scf(scf, config), rik_metric)
}

/// `Auto` for a closed-shell KS reference: the analytic moving-grid KS
/// Hessian when [`crate::hessian::rks_moving_grid_hessian_available`] accepts
/// the system (the same predicate the explicit
/// [`HessianMethod::AnalyticMovingGrid`] route refuses on), `None` (finite
/// differences) otherwise. As for the Hartree-Fock routes, an error raised
/// after that decision (a non-converged SCF, the Fock-consistency check, the
/// response) is returned, never retried with finite differences: the
/// predicate covers every refusal that can be decided before the SCF, so a
/// later failure is a real defect or a real convergence problem.
fn auto_moving_grid(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
) -> Result<Option<FrequencyResult>, FerricError> {
    let Some(rik_metric) = auto_moving_grid_support(mol, basis_name, op, scf_config, false) else {
        return Ok(None);
    };
    let reference = FrequencyReference::Rhf;
    harmonic_frequencies_ks_moving_grid(ctx, mol, basis_name, op, scf_config, reference)
        .map(|res| Some(with_rik_metric(res, rik_metric)))
}

/// The analytic branch of [`harmonic_frequencies`]: `Some` when
/// `freq_config.hessian` selects it and the system is supported, `None` to
/// continue with finite differences, `Err` when `Analytic` was requested but
/// the system is not supported (or the analytic path itself fails).
fn analytic_if_selected(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
    freq_config: &FrequencyConfig,
) -> Result<Option<FrequencyResult>, FerricError> {
    if freq_config.hessian == HessianMethod::FiniteDifference {
        return Ok(None);
    }
    let gate = if freq_config.hessian == HessianMethod::Analytic {
        crate::hessian::MetricGate::Explicit
    } else {
        crate::hessian::MetricGate::Auto
    };
    let available = analytic_available(
        ctx,
        mol,
        basis_name,
        op,
        scf_config,
        freq_config.reference,
        gate,
    );
    match (available, freq_config.hessian) {
        (Ok(rik_metric), _) => match freq_config.reference {
            FrequencyReference::Uhf => {
                harmonic_frequencies_analytic_uhf(ctx, mol, basis_name, op, scf_config)
            }
            FrequencyReference::Rohf => {
                harmonic_frequencies_analytic_rohf(ctx, mol, basis_name, op, scf_config)
            }
            _ => harmonic_frequencies_analytic(ctx, mol, basis_name, op, scf_config),
        }
        .map(|res| Some(with_rik_metric(res, rik_metric))),
        (Err(e), HessianMethod::Analytic) => Err(e),
        (Err(e), _) => {
            warn_if_libint_lacks_class(&e);
            Ok(None)
        }
    }
}

/// `Auto`'s finite-difference fallback is silent for a refusal that follows
/// from the method or the system (an unsupported configuration), but a
/// libint2 that lacks an integral class the analytic Hessian needs
/// ([`ferric_integrals::capability::require_libint_class`], e.g. conda-forge
/// win-64 libint2 has no four-centre second derivatives) is a property of the
/// installation the user may not expect, so it is said once on stderr.
fn warn_if_libint_lacks_class(e: &FerricError) {
    if ferric_integrals::capability::is_libint_class_unavailable(e) {
        eprintln!(
            "warning: the analytic Hessian is unavailable with the linked libint2 ({e}); \
             hessian = \"auto\" falls back to finite differences of the gradient"
        );
    }
}

/// Collective: the check is agreed over `ctx` (every rank takes the same
/// route, [`crate::hessian::analytic_hessian_check`]).
fn analytic_available(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
    reference: FrequencyReference,
    gate: crate::hessian::MetricGate,
) -> Result<Option<crate::hessian_df_k::RikConditioning>, FerricError> {
    let bs = ferric_core::basis::bundled(basis_name)?;
    let prep = PreparedBasis::new(mol, &bs)?;
    crate::hessian::analytic_hessian_check(ctx, reference, mol, &prep, op, scf_config, gate)
}

/// Harmonic frequencies from the ANALYTIC RHF Hessian ([`crate::hessian`]).
///
/// One SCF at the input geometry, then [`crate::hessian::analytic_frequencies`]
/// (same mass-weighting, projection and diagonalization as
/// [`harmonic_frequencies`]). Supported for closed-shell RHF with exact
/// four-centre Coulomb J/K, or with RI-J and/or RI-K; a configuration the
/// preflight can decide ([`crate::hessian::rhf_hessian_preflight`]) is refused
/// BEFORE the SCF runs, while the checks that need the molecule or the SCF
/// result (ECP shells above f, the conditioning of the fitting metric, the SCF
/// route) fire in [`crate::hessian::analytic_hessian_available`] (which
/// [`harmonic_frequencies`] consults first) or after the SCF. A caller wanting
/// a general method should use [`harmonic_frequencies`].
/// `n_gradient_evaluations` is 0 and `asymmetry` is the analytic response
/// term's pre-symmetrization asymmetry.
pub fn harmonic_frequencies_analytic(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
) -> Result<FrequencyResult, FerricError> {
    let scf_config = &scf_config.for_geometry_task();
    let natoms = mol.atoms.len();
    if natoms < 2 {
        return Err(FerricError::General(format!(
            "harmonic frequencies require at least 2 atoms, got {natoms}"
        )));
    }
    crate::hessian::rhf_hessian_preflight(op, scf_config)?;
    atom_masses(mol)?;
    let bs = ferric_core::basis::bundled(basis_name)?;
    let prep = PreparedBasis::new(mol, &bs)?;
    let bounds = SchwarzBounds::compute(op, &prep)?;
    let res = solve_rhf(ctx, mol, &prep, op, &bounds, scf_config)?;
    crate::hessian::analytic_frequencies(ctx, mol, &prep, op, &bounds, &res, scf_config)
        .map(|f| f.with_reference_scf(res, scf_config))
}

/// Harmonic frequencies from the ANALYTIC UHF Hessian
/// ([`crate::hessian::uhf_hessian`]): [`harmonic_frequencies_analytic`] with
/// one [`solve_uhf`] (any multiplicity) in place of the RHF SCF. A
/// configuration the preflight can decide
/// ([`crate::hessian::uhf_hessian_preflight`]) is refused BEFORE the SCF runs;
/// the checks that need the molecule or the fitting basis (ECP shells above f,
/// the conditioning of the fitting metric, RI-K memory) fire in
/// [`crate::hessian::analytic_uhf_hessian_available`] (which
/// [`harmonic_frequencies`] consults first) or after the SCF. UHF states are not
/// checked for internal stability or for being the lowest state.
pub fn harmonic_frequencies_analytic_uhf(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
) -> Result<FrequencyResult, FerricError> {
    let scf_config = &scf_config.for_geometry_task();
    let natoms = mol.atoms.len();
    if natoms < 2 {
        return Err(FerricError::General(format!(
            "harmonic frequencies require at least 2 atoms, got {natoms}"
        )));
    }
    crate::hessian::uhf_hessian_preflight(op, scf_config)?;
    atom_masses(mol)?;
    let bs = ferric_core::basis::bundled(basis_name)?;
    let prep = PreparedBasis::new(mol, &bs)?;
    let bounds = SchwarzBounds::compute(op, &prep)?;
    let res = solve_uhf(ctx, mol, &prep, &bounds, scf_config)?;
    crate::hessian::analytic_frequencies_uhf(ctx, mol, &prep, op, &bounds, &res, scf_config)
        .map(|f| f.with_reference_scf(res, scf_config))
}

/// Harmonic frequencies from the ANALYTIC ROHF Hessian
/// ([`crate::hessian::rohf_hessian`]): [`harmonic_frequencies_analytic`] with
/// one [`solve_rohf`] in place of the RHF SCF. Any configuration the ROHF
/// Hessian does not support (ROKS and every other KS reference included) is
/// refused by [`crate::hessian::rohf_hessian_preflight`] BEFORE the SCF runs.
pub fn harmonic_frequencies_analytic_rohf(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
) -> Result<FrequencyResult, FerricError> {
    let scf_config = &scf_config.for_geometry_task();
    let natoms = mol.atoms.len();
    if natoms < 2 {
        return Err(FerricError::General(format!(
            "harmonic frequencies require at least 2 atoms, got {natoms}"
        )));
    }
    crate::hessian::rohf_hessian_preflight(op, scf_config)?;
    atom_masses(mol)?;
    let bs = ferric_core::basis::bundled(basis_name)?;
    let prep = PreparedBasis::new(mol, &bs)?;
    // Agreed over the ranks (the RI-K memory probe reads this rank's pool).
    crate::hessian::analytic_hessian_check(
        ctx,
        FrequencyReference::Rohf,
        mol,
        &prep,
        op,
        scf_config,
        crate::hessian::MetricGate::Auto,
    )?;
    let bounds = SchwarzBounds::compute(op, &prep)?;
    let res = solve_rohf(ctx, mol, &prep, op, &bounds, scf_config)?;
    crate::hessian::analytic_frequencies_rohf(ctx, mol, &prep, op, &bounds, &res, scf_config)
        .map(|f| f.with_reference_scf(res, scf_config))
}

/// Harmonic frequencies from the OPT-IN analytic moving-grid Kohn-Sham Hessian
/// ([`crate::hessian::rks_moving_grid_hessian`]), the route
/// [`HessianMethod::AnalyticMovingGrid`] takes: one closed-shell KS SCF
/// ([`solve_rhf`] with `scf_config.xc` set) and the analytic Hessian of the
/// surface the production KS gradient differentiates.
///
/// Refused with a typed error BEFORE the SCF: a reference other than
/// [`FrequencyReference::Rhf`] or [`FrequencyReference::Uhf`] (ROKS; a UKS
/// reference is handed to [`harmonic_frequencies_uks_moving_grid`]), and everything
/// [`crate::hessian::rks_moving_grid_hessian_available`] refuses (no `xc`,
/// meta-GGA, VV10, range-separated or double hybrids, external
/// potentials, and the closed-shell RHF Hessian's
/// configuration refusals: non-Coulomb operator, COSX, solvation, polarizable
/// embedding, fractional occupations, cDFT, MOM). The checks that need the
/// SCF (the recorded density-fitting route, Fock consistency) fire after it,
/// inside the Hessian. `hessian_source` is [`HessianSource::AnalyticMovingGrid`],
/// `n_gradient_evaluations` 0.
pub fn harmonic_frequencies_ks_moving_grid(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
    reference: FrequencyReference,
) -> Result<FrequencyResult, FerricError> {
    let scf_config = &scf_config.for_geometry_task();
    require_two_atoms(mol)?;
    if reference == FrequencyReference::Uhf {
        return harmonic_frequencies_uks_moving_grid(ctx, mol, basis_name, op, scf_config);
    }
    if reference != FrequencyReference::Rhf {
        return Err(FerricError::General(format!(
            "hessian = \"analytic-moving-grid\": the analytic moving-grid Kohn-Sham Hessian \
             supports RKS and UKS (LDA/GGA, pure or global hybrid), not an open-shell \
             ({reference:?}, i.e. ROKS) reference (not yet implemented; next unit: the ROKS \
             Roothaan-coupled response with the spin-polarized XC kernel); use \"fd\" or \"auto\""
        )));
    }
    let bs = ferric_core::basis::bundled(basis_name)?;
    let prep = PreparedBasis::new(mol, &bs)?;
    let rik_metric = crate::hessian::rks_moving_grid_hessian_check(
        mol,
        &prep,
        op,
        scf_config,
        crate::hessian::MetricGate::Explicit,
    )?;
    atom_masses(mol)?;
    let bounds = SchwarzBounds::compute(op, &prep)?;
    let res = solve_rhf(ctx, mol, &prep, op, &bounds, scf_config)?;
    let freq = crate::hessian::analytic_frequencies_ks_moving_grid(
        ctx, mol, &prep, op, &bounds, &res, scf_config,
    )?;
    Ok(with_reference_and_metric(freq, res, scf_config, rik_metric))
}

/// Harmonic frequencies from the analytic moving-grid UKS Hessian
/// ([`crate::hessian::uks_moving_grid_hessian`]): one UKS SCF
/// ([`solve_uhf`] with `scf_config.xc` set) and the analytic Hessian of the
/// surface the production UKS gradient differentiates. Refused BEFORE the SCF
/// with the typed errors of [`crate::hessian::uks_moving_grid_hessian_available`]
/// (no `xc`, meta-GGA, VV10, range-separated or double hybrids,
/// external potentials, the UHF Hessian's configuration refusals); the
/// recorded fitting route and the Fock consistency are checked after it.
/// `hessian_source` is [`HessianSource::AnalyticMovingGrid`].
pub fn harmonic_frequencies_uks_moving_grid(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    scf_config: &RhfConfig,
) -> Result<FrequencyResult, FerricError> {
    let scf_config = &scf_config.for_geometry_task();
    require_two_atoms(mol)?;
    let bs = ferric_core::basis::bundled(basis_name)?;
    let prep = PreparedBasis::new(mol, &bs)?;
    let rik_metric = crate::hessian::uks_moving_grid_hessian_check(
        mol,
        &prep,
        op,
        scf_config,
        crate::hessian::MetricGate::Explicit,
    )?;
    atom_masses(mol)?;
    let bounds = SchwarzBounds::compute(op, &prep)?;
    let res = solve_uhf(ctx, mol, &prep, &bounds, scf_config)?;
    let freq = crate::hessian::analytic_frequencies_uks_moving_grid(
        ctx, mol, &prep, op, &bounds, &res, scf_config,
    )?;
    Ok(with_reference_and_metric(freq, res, scf_config, rik_metric))
}

/// Mass-weight, project out translations/rotations, diagonalize, and convert to
/// wavenumbers.
///
/// Split out from [`harmonic_frequencies`] so the (cheap, purely linear-algebra)
/// half can be tested against an analytically-known Hessian without running any
/// SCF, and so a Hessian obtained some other way can be fed in.
pub fn frequencies_from_cartesian_hessian(
    mol: &Molecule,
    cartesian_hessian: &Array2<f64>,
    masses_amu: &[f64],
) -> Result<FrequencyResult, FerricError> {
    let natoms = mol.atoms.len();
    let n_coord = 3 * natoms;
    if cartesian_hessian.dim() != (n_coord, n_coord) {
        return Err(FerricError::General(format!(
            "cartesian Hessian must be {n_coord}x{n_coord} for {natoms} atoms, got {:?}",
            cartesian_hessian.dim()
        )));
    }
    if masses_amu.len() != natoms {
        return Err(FerricError::General(format!(
            "expected {natoms} masses, got {}",
            masses_amu.len()
        )));
    }

    // --- Step 3: mass-weight ---------------------------------------------
    // Masses in electron masses so eigenvalues land in atomic units.
    let mass_au: Vec<f64> = masses_amu
        .iter()
        .map(|m| m * AMU_TO_ELECTRON_MASS)
        .collect();
    for (i, m) in mass_au.iter().enumerate() {
        if !(m.is_finite() && *m > 0.0) {
            return Err(FerricError::General(format!(
                "atom {i} has non-positive mass {m}"
            )));
        }
    }
    // inv_sqrt_m[c] for Cartesian coordinate c (atom c/3).
    let inv_sqrt_m: Vec<f64> = (0..n_coord).map(|c| 1.0 / mass_au[c / 3].sqrt()).collect();

    let mut mw = Array2::<f64>::zeros((n_coord, n_coord));
    for i in 0..n_coord {
        for j in 0..n_coord {
            mw[(i, j)] = cartesian_hessian[(i, j)] * inv_sqrt_m[i] * inv_sqrt_m[j];
        }
    }

    // --- Step 4: project out translations and rotations -------------------
    let is_linear = detect_linear(mol, &mass_au);
    let tr_basis = translation_rotation_basis(mol, &mass_au)?;
    let n_tr = tr_basis.len();
    let expected_tr = if is_linear { 5 } else { 6 };
    if n_tr != expected_tr {
        return Err(FerricError::General(format!(
            "translation/rotation subspace has rank {n_tr}, expected {expected_tr} for a \
             {} molecule -- geometry may be degenerate (coincident atoms?)",
            if is_linear { "linear" } else { "nonlinear" }
        )));
    }

    // P H P with P = I - sum_k |t_k><t_k|. Applied as
    //   H' = H - T(T^T H) - (H T)T^T + T(T^T H T)T^T
    // but the direct form below is clearer at these sizes and O(n_tr * n^2).
    let mut proj = mw.clone();
    for t in &tr_basis {
        // H <- H - t (t^T H) - (H t) t^T + t (t^T H t) t^T
        let ht: Array1<f64> = proj.dot(t);
        let tht: f64 = t.dot(&ht);
        for i in 0..n_coord {
            for j in 0..n_coord {
                proj[(i, j)] -= t[i] * ht[j] + ht[i] * t[j] - t[i] * t[j] * tht;
            }
        }
    }
    // Re-symmetrize: the rank-1 sweeps above accumulate O(eps) asymmetry.
    for i in 0..n_coord {
        for j in (i + 1)..n_coord {
            let v = 0.5 * (proj[(i, j)] + proj[(j, i)]);
            proj[(i, j)] = v;
            proj[(j, i)] = v;
        }
    }

    // --- Step 5: diagonalize and convert ----------------------------------
    let (evals, evecs) = eigh_dc(&proj, Uplo::Lower)?;

    // The projected translation/rotation modes now have numerically zero
    // eigenvalues. Identify them by overlap with the known T/R subspace rather
    // than by "the n_tr smallest |eigenvalue|" -- at a transition state a
    // genuine imaginary mode can be smaller in magnitude than the numerical
    // zeros, and magnitude-sorting would misclassify it as a rotation.
    let mut is_tr = vec![false; n_coord];
    for k in 0..n_coord {
        let col = evecs.column(k);
        let overlap: f64 = tr_basis
            .iter()
            .map(|t| {
                let d: f64 = t.iter().zip(col.iter()).map(|(a, b)| a * b).sum();
                d * d
            })
            .sum();
        // A vector lying wholly in the T/R subspace has overlap 1; a genuine
        // vibration is orthogonal to it (overlap ~0). 0.5 is the natural split.
        is_tr[k] = overlap > 0.5;
    }
    let found_tr = is_tr.iter().filter(|b| **b).count();
    if found_tr != n_tr {
        return Err(FerricError::General(format!(
            "projection produced {found_tr} translation/rotation eigenvectors but the \
             subspace has rank {n_tr} -- projection is inconsistent"
        )));
    }

    let to_cm = |lambda: f64| -> f64 {
        // omega = sqrt(lambda); a negative force constant gives an imaginary
        // frequency, reported as a negative wavenumber by convention.
        let w = lambda.abs().sqrt() * AU_FREQ_TO_CM;
        if lambda < 0.0 {
            -w
        } else {
            w
        }
    };

    let mut frequencies = Vec::with_capacity(n_coord - n_tr);
    let mut trans_rot_frequencies = Vec::with_capacity(n_tr);
    let mut modes: Vec<f64> = Vec::with_capacity((n_coord - n_tr) * n_coord);
    for k in 0..n_coord {
        if is_tr[k] {
            trans_rot_frequencies.push(to_cm(evals[k]));
        } else {
            frequencies.push(to_cm(evals[k]));
            // Back-transform the mass-weighted eigenvector to Cartesian
            // displacements: q = M^{1/2} x  =>  x = M^{-1/2} q.
            for i in 0..n_coord {
                modes.push(evecs[(i, k)] * inv_sqrt_m[i]);
            }
        }
    }

    let n_vib = frequencies.len();
    let normal_modes = Array2::from_shape_vec((n_vib, n_coord), modes)
        .map_err(|e| FerricError::General(format!("normal-mode array shape error: {e}")))?;

    Ok(FrequencyResult {
        frequencies,
        trans_rot_frequencies,
        normal_modes,
        is_linear,
        mass_weighted_hessian: proj,
        cartesian_hessian: cartesian_hessian.clone(),
        asymmetry: 0.0,
        n_gradient_evaluations: 0,
        hessian_source: HessianSource::FiniteDifference,
        energy: 0.0,
        correction_energy: 0.0,
        scf_warm_start: Vec::new(),
        rik_metric: None,
        reference_scf: None,
    })
}

/// Isotope-averaged masses (u) for every atom, erroring on an unknown element.
pub fn atom_masses(mol: &Molecule) -> Result<Vec<f64>, FerricError> {
    mol.atoms
        .iter()
        .map(|a| {
            atomic_mass(a.z).ok_or_else(|| {
                FerricError::General(format!(
                    "no atomic mass available for {} (Z={}); the mass table covers Z=1..=54",
                    a.symbol, a.z
                ))
            })
        })
        .collect()
}

/// Center of mass, in Bohr.
fn center_of_mass(mol: &Molecule, mass_au: &[f64]) -> [f64; 3] {
    let total: f64 = mass_au.iter().sum();
    let mut com = [0.0; 3];
    for (a, m) in mol.atoms.iter().zip(mass_au.iter()) {
        com[0] += m * a.x;
        com[1] += m * a.y;
        com[2] += m * a.zpos;
    }
    for c in com.iter_mut() {
        *c /= total;
    }
    com
}

/// Detect linearity from the inertia tensor: a linear molecule has one zero
/// principal moment (the axis itself), a nonlinear one has three nonzero.
///
/// Uses a *relative* threshold so the test is scale-free — an absolute cutoff
/// would misclassify either very small or very extended molecules.
pub fn detect_linear(mol: &Molecule, mass_au: &[f64]) -> bool {
    if mol.atoms.len() < 3 {
        // Any 2-atom system is linear by construction.
        return true;
    }
    let Ok((moments, _)) = principal_axes(mol, mass_au) else {
        return false;
    };
    let max = largest_moment(&moments);
    max > 0.0 && is_axial_moment(moments[0], max)
}

/// Is `moment` the vanishing moment about the axis of a linear molecule, given
/// the largest principal moment `max`? The ONE linearity criterion: both
/// [`detect_linear`] and [`translation_rotation_basis`] use it.
fn is_axial_moment(moment: f64, max: f64) -> bool {
    moment.abs() < LINEARITY_THRESH * max
}

fn largest_moment(moments: &[f64]) -> f64 {
    moments.iter().fold(0.0f64, |acc, v| acc.max(v.abs()))
}

/// Principal moments of inertia (ascending) and axes (columns) about the
/// center of mass.
fn principal_axes(mol: &Molecule, mass_au: &[f64]) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    let com = center_of_mass(mol, mass_au);
    let mut inertia = Array2::<f64>::zeros((3, 3));
    for (a, m) in mol.atoms.iter().zip(mass_au.iter()) {
        let r = [a.x - com[0], a.y - com[1], a.zpos - com[2]];
        let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        for i in 0..3 {
            for j in 0..3 {
                inertia[(i, j)] += m * ((if i == j { r2 } else { 0.0 }) - r[i] * r[j]);
            }
        }
    }
    eigh_dc(&inertia, Uplo::Lower)
}

/// Orthonormal basis (in mass-weighted Cartesian coordinates) for the
/// translation + rotation subspace.
///
/// Translations: `t_k[3A + i] = sqrt(m_A) * delta_ik`.
/// Rotations:    `r_k[3A + .] = sqrt(m_A) * (u_k x (R_A - R_com))`, with `u_k`
/// the principal axes of inertia.
///
/// The squared norm of `r_k` is the `k`-th principal moment, so the axial
/// rotation of a linear molecule is the one whose moment vanishes, whatever
/// the molecule's orientation. It is dropped by the criterion `detect_linear`
/// uses. Rotations about the Cartesian axes do not have this property: for a
/// tilted, nearly linear molecule all three are large and only a combination
/// of them is small. The returned length is 6 for a nonlinear molecule and 5
/// for a linear one.
pub(crate) fn translation_rotation_basis(
    mol: &Molecule,
    mass_au: &[f64],
) -> Result<Vec<Array1<f64>>, FerricError> {
    let natoms = mol.atoms.len();
    let n_coord = 3 * natoms;
    let com = center_of_mass(mol, mass_au);
    let sqrt_m: Vec<f64> = mass_au.iter().map(|m| m.sqrt()).collect();

    let mut raw: Vec<Array1<f64>> = Vec::with_capacity(6);

    // Three translations.
    for k in 0..3 {
        let mut v = Array1::<f64>::zeros(n_coord);
        for a in 0..natoms {
            v[3 * a + k] = sqrt_m[a];
        }
        raw.push(v);
    }

    // Rotations about the principal axes: u_k x (R_A - R_com), mass-weighted.
    let (moments, axes) = principal_axes(mol, mass_au)?;
    let max_moment = largest_moment(&moments);
    for k in 0..3 {
        if is_axial_moment(moments[k], max_moment) {
            continue;
        }
        let u = axes.column(k);
        let mut v = Array1::<f64>::zeros(n_coord);
        for (a, atom) in mol.atoms.iter().enumerate() {
            let r = [atom.x - com[0], atom.y - com[1], atom.zpos - com[2]];
            let cross = [
                u[1] * r[2] - u[2] * r[1],
                u[2] * r[0] - u[0] * r[2],
                u[0] * r[1] - u[1] * r[0],
            ];
            for i in 0..3 {
                v[3 * a + i] = sqrt_m[a] * cross[i];
            }
        }
        raw.push(v);
    }

    // Modified Gram-Schmidt. The drop threshold is relative to the vector's
    // original norm so it is invariant to the overall mass/length scale.
    let mut basis: Vec<Array1<f64>> = Vec::with_capacity(6);
    for v in &raw {
        let mut w = v.clone();
        let norm0 = w.dot(&w).sqrt();
        if norm0 <= 0.0 {
            continue;
        }
        for b in basis.iter() {
            let proj = b.dot(&w);
            w = &w - &(b * proj);
        }
        let norm = w.dot(&w).sqrt();
        // Translations and principal rotations are already orthogonal, so this
        // only removes roundoff; a collapse means coincident atoms.
        if norm / norm0 > 1.0e-6 {
            basis.push(w / norm);
        }
    }
    Ok(basis)
}

fn displace(mol: &mut Molecule, atom: usize, coord: usize, d: f64) {
    match coord {
        0 => mol.atoms[atom].x += d,
        1 => mol.atoms[atom].y += d,
        _ => mol.atoms[atom].zpos += d,
    }
}

/// One SCF + its analytic gradient at a geometry, dispatched on the
/// reference, keeping the converged [`ScfResult`] (the correction closure of
/// [`harmonic_frequencies_with_scf_correction`] needs it; [`harmonic_frequencies`]
/// drops it).
///
/// All three references have an analytic KS gradient (`ks_gradient_closed` /
/// `ks_gradient_uks` / `ks_gradient_roks`); each raises its own named error for
/// a combination it cannot handle, and frequencies inherit it rather than
/// silently producing a noisy Hessian.
pub(crate) fn energy_gradient_and_result(
    ctx: &ParallelContext,
    mol: &Molecule,
    basis_name: &str,
    op: Operator,
    config: &RhfConfig,
    reference: FrequencyReference,
    warm: &mut ScfWarmStart,
) -> Result<(f64, Array2<f64>, ScfResult), FerricError> {
    use crate::rank_agree::{agree_ok, stage};
    // The set-up and the gradient are each rank's own (no collective; the
    // gradient walks charge this rank's pool), and the next displaced SCF is
    // a collective: both are agreed, so a rank where one failed does not
    // leave the others in that SCF.
    let setup = (|| {
        let bs = ferric_core::basis::bundled(basis_name)?;
        let prep = PreparedBasis::new(mol, &bs)?;
        let bounds = SchwarzBounds::compute(op, &prep)?;
        Ok((bs, prep, bounds))
    })();
    let (bs, prep, bounds) = agree_ok(ctx, setup, stage::GEOMETRY_SETUP)?;

    // Each arm differentiates the exchange the SCF actually built: exactly the
    // historical ks_gradient_* / *hf_gradient calls unless `k_builder = "cosx"`
    // is in effect (then the COSX derivative, or a refusal before the SCF where
    // no COSX gradient exists). A COSX final pass is energy-only: the gradient
    // differentiates the SCF-grid energy, so the geometry task runs without it.
    // Each arm installs a fresh raw-tensor hand-off: the SCF keeps its raw
    // RI-JK tensor for the gradient, which takes and drops it.
    match reference {
        FrequencyReference::Rhf => {
            crate::gradient::preflight_cosx_restricted(config)?;
            let config = &crate::raw_handoff::with_fresh_handoff(
                &crate::gradient::gradient_task_config(config),
            );
            let res = solve_rhf_warm(ctx, mol, &prep, op, &bounds, config, warm)?;
            // `solve_rhf` returns an unconverged SCF as `Ok`; a displaced
            // gradient from it would put noise straight into the Hessian.
            crate::optimize::require_converged(&res)?;
            let grad = crate::gradient::restricted_scf_gradient(
                mol, &prep, &bs, op, &bounds, config, &res,
            );
            let grad = agree_ok(ctx, grad, stage::SCF_GRADIENT)?;
            Ok((res.energy, grad, res))
        }
        FrequencyReference::Uhf => {
            crate::gradient::preflight_cosx_unrestricted(config)?;
            let config = &crate::raw_handoff::with_fresh_handoff(
                &crate::gradient::gradient_task_config(config),
            );
            let res = solve_uhf_warm(ctx, mol, &prep, &bounds, config, warm)?;
            let grad = crate::gradient::unrestricted_scf_gradient(
                mol, &prep, &bs, op, &bounds, config, &res,
            );
            let grad = agree_ok(ctx, grad, stage::SCF_GRADIENT)?;
            Ok((res.energy, grad, res))
        }
        FrequencyReference::Rohf => {
            crate::gradient::preflight_cosx_restricted_open(config)?;
            let config = &crate::raw_handoff::with_fresh_handoff(
                &crate::gradient::gradient_task_config(config),
            );
            let res = solve_rohf_warm(ctx, mol, &prep, op, &bounds, config, warm)?;
            let grad = crate::gradient::restricted_open_scf_gradient(
                mol, &prep, &bs, op, &bounds, config, &res,
            );
            let grad = agree_ok(ctx, grad, stage::SCF_GRADIENT)?;
            Ok((res.energy, grad, res))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water() -> Molecule {
        // Near-equilibrium RHF/cc-pVDZ water, the geometry the PySCF
        // reference below was generated at.
        Molecule::parse_xyz(
            "3\nwater\nO 0.000000 0.000000 0.117300\n\
             H 0.000000 0.757200 -0.469200\nH 0.000000 -0.757200 -0.469200\n",
            0,
            1,
        )
        .unwrap()
    }

    fn co2() -> Molecule {
        Molecule::load_xyz("../../testdata/molecules/co2.xyz").unwrap()
    }

    /// The gradient's density sensitivity `K` (Hartree/Bohr per unit
    /// `|δD|_F`) at `mol`, measured along the SCF's own convergence
    /// direction: the cold gradient of a loosely converged SCF
    /// (`density_conv` 1e-4) minus that of a tightly converged one (1e-10),
    /// over the Frobenius norm of their density difference. The gradient is
    /// first order in the density, so this ratio is the `K` of the module
    /// docs' bound, measured rather than assumed.
    fn gradient_density_sensitivity(
        mol: &Molecule,
        basis: &str,
        scf: &RhfConfig,
        reference: FrequencyReference,
    ) -> f64 {
        let ctx = ParallelContext::default();
        let at = |dc: f64| {
            let cfg = RhfConfig {
                density_conv: dc,
                ..scf.clone()
            };
            let mut cold = ScfWarmStart::new(false);
            energy_gradient_and_result(
                &ctx,
                mol,
                basis,
                Operator::coulomb(),
                &cfg,
                reference,
                &mut cold,
            )
            .unwrap()
        };
        let (_, g_loose, r_loose) = at(1e-4);
        let (_, g_tight, r_tight) = at(1e-10);
        let dg = (&g_loose - &g_tight)
            .mapv(f64::abs)
            .fold(0.0f64, |a, &b| a.max(b));
        let dd = (&r_loose.density_total - &r_tight.density_total)
            .mapv(|v| v * v)
            .sum()
            .sqrt();
        assert!(dd > 0.0, "loose and tight SCFs landed on the same density");
        dg / dd
    }

    /// Warm vs cold finite-difference Hessian on one system, against the
    /// module docs' bound `2 K n density_conv / delta`.
    fn warm_fd_hessian_matches_cold(mol: &Molecule, basis: &str, scf: RhfConfig) {
        let ctx = ParallelContext::default();
        let fc = |warm: bool| FrequencyConfig {
            hessian: HessianMethod::FiniteDifference,
            scf_warm_start: warm,
            ..Default::default()
        };
        let run = |warm: bool| {
            harmonic_frequencies(&ctx, mol, basis, Operator::coulomb(), &scf, &fc(warm)).unwrap()
        };
        let (rw, rc) = (run(true), run(false));
        let n = {
            let bs = ferric_core::basis::bundled(basis).unwrap();
            PreparedBasis::new(mol, &bs).unwrap().nbasis()
        };
        let k = gradient_density_sensitivity(mol, basis, &scf, FrequencyReference::Rhf);
        let delta = fc(true).delta;
        let bound = 2.0 * k * n as f64 * scf.density_conv / delta;
        let dh = (&rw.cartesian_hessian - &rc.cartesian_hessian)
            .mapv(f64::abs)
            .fold(0.0f64, |a, &b| a.max(b));
        let dnu = rw
            .frequencies
            .iter()
            .zip(&rc.frequencies)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        // SCF work, as (exact, density-fitted pre-stage) iteration counts.
        // Every displaced SCF of BOTH runs may start with the fitted
        // pre-stage (a cold one from MINAO, a warm one from the reference's
        // orbitals), and both then hand the exact stage the fitted fixed
        // point, so the warm start's saving can sit entirely in the fitted
        // column (measured: water/6-31G exact 76 vs 76).
        let it = |r: &FrequencyResult| {
            r.scf_warm_start.iter().fold((0usize, 0usize), |(e, d), x| {
                (e + x.iterations + x.wasted_iterations, d + x.df_iterations)
            })
        };
        let (wa, ca) = (it(&rw), it(&rc));
        eprintln!(
            "{basis}: |H_warm - H_cold|_max {dh:.2e} (bound {bound:.2e}, K {k:.3}, n {n}); \
             max |dnu| {dnu:.2e} cm-1; asymmetry warm {:.2e} cold {:.2e}; \
             SCF iterations (exact, fitted) warm {wa:?} cold {ca:?}",
            rw.asymmetry, rc.asymmetry,
        );
        // The warm start saves work: no more iterations of either kind and
        // strictly fewer in total. No exchange rate between a fitted and an
        // exact iteration is needed for that to mean less work.
        assert!(
            wa.0 <= ca.0 && wa.1 <= ca.1 && wa.0 + wa.1 < ca.0 + ca.1,
            "warm start saved no SCF work: (exact, fitted) warm {wa:?} cold {ca:?}"
        );
        assert!(dh <= bound, "|H_warm - H_cold| {dh:e} > bound {bound:e}");
        // Not a vacuum test: the warm run really started every displaced SCF
        // from the reference, and changed the Hessian (an identical Hessian
        // would mean the warm path was never taken).
        let n_disp = 6 * mol.atoms.len();
        assert_eq!(rw.scf_warm_start.len(), n_disp + 1);
        assert_eq!(
            rw.scf_warm_start[0].cold,
            Some(crate::warm_start::ColdReason::FirstGeometry)
        );
        assert!(
            rw.scf_warm_start[1..]
                .iter()
                .all(|r| r.cold.is_none() && !r.retried_cold),
            "{:?}",
            rw.scf_warm_start
        );
        assert!(rc
            .scf_warm_start
            .iter()
            .all(|r| r.cold == Some(crate::warm_start::ColdReason::Disabled)));
        assert!(dh > 0.0, "warm and cold Hessians are bit-identical");
    }

    #[test]
    fn warm_fd_hessian_matches_cold_within_the_scf_noise_bound() {
        // Two molecules, HF and KS: water/6-31G RHF, pyramidal NH3/STO-3G PBE.
        warm_fd_hessian_matches_cold(&water(), "6-31g", RhfConfig::default());
        let nh3 = Molecule::parse_xyz(
            "4\nNH3\nN 0 0 0.1120\nH 0 0.9377 -0.2613\nH 0.8121 -0.4689 -0.2613\n\
             H -0.8121 -0.4689 -0.2613\n",
            0,
            1,
        )
        .unwrap();
        let pbe = RhfConfig {
            xc: Some("PBE".to_string()),
            ..Default::default()
        };
        warm_fd_hessian_matches_cold(&nh3, "sto-3g", pbe);
    }

    /// Tolerance (cm^-1) for a projected-out translation/rotation mode built
    /// from a NOISELESS analytic Hessian.
    ///
    /// A frequency is `sqrt(eigenvalue)`, so the square root *amplifies*
    /// eigenvalue noise near zero: an eigenvalue at double-precision epsilon
    /// relative to the vibrational scale (~1e-4 a.u. for a 2000 cm^-1 mode)
    /// is ~1e-20, which maps to ~1e-4 cm^-1 rather than to zero. Asserting
    /// 1e-6 cm^-1 here would be asserting ~1e-24 on the eigenvalue, well below
    /// what f64 can represent at this scale. 1e-2 cm^-1 is still ~5 orders of
    /// magnitude below the softest chemically meaningful vibration.
    const ZERO_MODE_TOL_CM: f64 = 1.0e-2;

    /// Tolerance for zero modes coming out of a real SCF Hessian, where the
    /// noise floor is set by SCF convergence and the finite displacement
    /// rather than by machine epsilon.
    const ZERO_MODE_TOL_CM_SCF: f64 = 15.0;

    /// The finite-difference route differentiates SCF gradients at displaced
    /// geometries; an unconverged one (returned `Ok` by `solve_rhf`) must
    /// raise instead of entering the Hessian.
    #[test]
    fn fd_frequencies_raise_on_unconverged_scf() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 1.4\n", 0, 1).unwrap();
        let scf = RhfConfig {
            max_iter: 1,
            energy_conv: 1e-12,
            density_conv: 1e-12,
            ..Default::default()
        };
        let fc = FrequencyConfig {
            reference: FrequencyReference::Rhf,
            hessian: HessianMethod::FiniteDifference,
            ..Default::default()
        };
        let err = harmonic_frequencies(
            &ParallelContext::default(),
            &mol,
            "sto-3g",
            Operator::coulomb(),
            &scf,
            &fc,
        )
        .expect_err("a one-iteration SCF cannot converge");
        assert!(matches!(err, FerricError::ScfConvergence { .. }), "{err:?}");
    }

    // ---- projection unit tests (no SCF) ---------------------------------

    #[test]
    fn test_detect_linear() {
        let m = water();
        let mass = atom_masses(&m)
            .unwrap()
            .iter()
            .map(|x| x * AMU_TO_ELECTRON_MASS)
            .collect::<Vec<_>>();
        assert!(!detect_linear(&m, &mass), "water is bent, not linear");

        let c = co2();
        let cmass = atom_masses(&c)
            .unwrap()
            .iter()
            .map(|x| x * AMU_TO_ELECTRON_MASS)
            .collect::<Vec<_>>();
        assert!(detect_linear(&c, &cmass), "CO2 is linear");
    }

    /// A collinear molecule whose off-axis coordinates are roundoff (~1e-16),
    /// as an optimizer leaves CO2, must still give a rank-5 subspace. The
    /// axial rotation is then a vector of pure noise that the relative
    /// Gram-Schmidt test alone keeps (rank 6, "expected 5").
    #[test]
    fn test_tr_basis_rank_5_for_collinear_with_roundoff() {
        let mut c = co2();
        c.atoms[0].x += 7.1e-17;
        c.atoms[0].y -= 1.3e-16;
        c.atoms[1].y += 5.2e-17;
        c.atoms[2].x += 1.4e-16;
        let mass = atom_masses(&c)
            .unwrap()
            .iter()
            .map(|x| x * AMU_TO_ELECTRON_MASS)
            .collect::<Vec<_>>();
        assert!(detect_linear(&c, &mass));
        assert_eq!(translation_rotation_basis(&c, &mass).unwrap().len(), 5);
    }

    /// CO2 tilted off every Cartesian axis and bent by `bend` Bohr at the carbon.
    fn tilted_co2(bend: f64) -> Molecule {
        let mut m = co2();
        let n = 3.0_f64.sqrt();
        let (u, p) = (
            [1.0 / n; 3],
            [1.0 / 2.0_f64.sqrt(), -1.0 / 2.0_f64.sqrt(), 0.0],
        );
        for (atom, (along, off)) in m
            .atoms
            .iter_mut()
            .zip([(0.0, bend), (-2.2, 0.0), (2.2, 0.0)])
        {
            atom.x = along * u[0] + off * p[0];
            atom.y = along * u[1] + off * p[1];
            atom.zpos = along * u[2] + off * p[2];
        }
        m
    }

    /// A geometry from a force field or an optimizer is linear only to its
    /// convergence. `detect_linear` and the rank must agree at every bend, for
    /// a molecule that lies along no Cartesian axis.
    #[test]
    fn test_tr_rank_matches_detect_linear_for_tilted_near_linear() {
        for bend in [0.0, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 0.1] {
            let m = tilted_co2(bend);
            let mass: Vec<f64> = atom_masses(&m)
                .unwrap()
                .iter()
                .map(|x| x * AMU_TO_ELECTRON_MASS)
                .collect();
            let linear = detect_linear(&m, &mass);
            let rank = translation_rotation_basis(&m, &mass).unwrap().len();
            assert_eq!(rank, if linear { 5 } else { 6 }, "bend {bend} Bohr");
            if bend <= 1e-4 {
                assert!(linear, "bend {bend} Bohr is linear");
            }
            if bend >= 0.1 {
                assert!(!linear, "bend {bend} Bohr is bent");
            }
        }
    }

    #[test]
    fn test_tr_basis_rank_6_for_bent_5_for_linear() {
        // This is THE test for the projection: a nonlinear molecule must have
        // a rank-6 translation/rotation subspace, a linear one rank 5.
        let m = water();
        let mass: Vec<f64> = atom_masses(&m)
            .unwrap()
            .iter()
            .map(|x| x * AMU_TO_ELECTRON_MASS)
            .collect();
        let b = translation_rotation_basis(&m, &mass).unwrap();
        assert_eq!(b.len(), 6, "bent water must have 6 trans/rot modes");

        let c = co2();
        let cmass: Vec<f64> = atom_masses(&c)
            .unwrap()
            .iter()
            .map(|x| x * AMU_TO_ELECTRON_MASS)
            .collect();
        let cb = translation_rotation_basis(&c, &cmass).unwrap();
        assert_eq!(cb.len(), 5, "linear CO2 must have 5 trans/rot modes");

        // And the basis must actually be orthonormal.
        for (i, u) in b.iter().enumerate() {
            for (j, v) in b.iter().enumerate() {
                let d = u.dot(v);
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((d - want).abs() < 1e-12, "<{i}|{j}> = {d}, want {want}");
            }
        }
    }

    /// A Hessian built from a pairwise harmonic (spring) model is exactly
    /// translation- and rotation-invariant at a stationary geometry, so its
    /// mass-weighted spectrum must contain exactly 6 (or 5) zeros. This tests
    /// the projection machinery against a known-clean Hessian, with no SCF
    /// noise in the way.
    fn spring_hessian(mol: &Molecule, k: f64) -> Array2<f64> {
        let n = mol.atoms.len();
        let mut h = Array2::<f64>::zeros((3 * n, 3 * n));
        let pos = |a: usize| {
            let at = &mol.atoms[a];
            [at.x, at.y, at.zpos]
        };
        for a in 0..n {
            for b in 0..n {
                if a == b {
                    continue;
                }
                let (ra, rb) = (pos(a), pos(b));
                let d: Vec<f64> = (0..3).map(|i| ra[i] - rb[i]).collect();
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                // Bond-stretch Hessian block: k * (unit outer unit).
                for i in 0..3 {
                    for j in 0..3 {
                        let v = k * (d[i] / r) * (d[j] / r);
                        h[(3 * a + i, 3 * a + j)] += v;
                        h[(3 * a + i, 3 * b + j)] -= v;
                    }
                }
            }
        }
        h
    }

    #[test]
    fn test_projection_gives_exactly_six_zeros_water() {
        let m = water();
        let masses = atom_masses(&m).unwrap();
        let h = spring_hessian(&m, 0.5);
        let r = frequencies_from_cartesian_hessian(&m, &h, &masses).unwrap();
        assert!(!r.is_linear);
        assert_eq!(r.trans_rot_frequencies.len(), 6, "water needs 6 zero modes");
        assert_eq!(r.frequencies.len(), 3, "water has 3N-6 = 3 vibrations");
        for f in &r.trans_rot_frequencies {
            assert!(
                f.abs() < ZERO_MODE_TOL_CM,
                "projected trans/rot mode not zero: {f} cm^-1"
            );
        }
    }

    #[test]
    fn test_projection_gives_exactly_five_zeros_co2() {
        let m = co2();
        let masses = atom_masses(&m).unwrap();
        let h = spring_hessian(&m, 0.5);
        let r = frequencies_from_cartesian_hessian(&m, &h, &masses).unwrap();
        assert!(r.is_linear, "CO2 must be detected as linear");
        assert_eq!(
            r.trans_rot_frequencies.len(),
            5,
            "linear CO2 needs 5 zero modes"
        );
        assert_eq!(r.frequencies.len(), 4, "CO2 has 3N-5 = 4 vibrations");
        for f in &r.trans_rot_frequencies {
            assert!(
                f.abs() < ZERO_MODE_TOL_CM,
                "projected trans/rot mode not zero: {f} cm^-1"
            );
        }
    }

    /// Translating and rigidly rotating the molecule (and its Hessian) must
    /// leave the frequencies unchanged. This is the strong test of the
    /// projection: a projection built in the wrong frame (e.g. about the
    /// origin instead of the center of mass) passes the "6 zeros" test at a
    /// centered geometry and fails here.
    #[test]
    fn test_frequencies_invariant_to_translation_and_rotation() {
        let m = water();
        let masses = atom_masses(&m).unwrap();
        let h = spring_hessian(&m, 0.5);
        let base = frequencies_from_cartesian_hessian(&m, &h, &masses).unwrap();

        // Translate far from the origin.
        let mut t = m.clone();
        for a in t.atoms.iter_mut() {
            a.x += 3.7;
            a.y -= 1.9;
            a.zpos += 12.25;
        }
        let ht = spring_hessian(&t, 0.5);
        let rt = frequencies_from_cartesian_hessian(&t, &ht, &masses).unwrap();
        for (a, b) in base.frequencies.iter().zip(rt.frequencies.iter()) {
            assert!(
                (a - b).abs() < 1e-8,
                "translation changed a frequency: {a} vs {b}"
            );
        }
        assert_eq!(rt.trans_rot_frequencies.len(), 6);

        // Rigidly rotate by a generic angle about a generic axis.
        let (ca, sa) = (0.6f64, 0.8f64); // exact 3-4-5 rotation about z
        let (cb, sb) = (0.8f64, 0.6f64); // then about x
        let mut r = m.clone();
        for at in r.atoms.iter_mut() {
            let (x, y, z) = (at.x, at.y, at.zpos);
            let (x1, y1, z1) = (ca * x - sa * y, sa * x + ca * y, z);
            let (x2, y2, z2) = (x1, cb * y1 - sb * z1, sb * y1 + cb * z1);
            at.x = x2;
            at.y = y2;
            at.zpos = z2;
        }
        let hr = spring_hessian(&r, 0.5);
        let rr = frequencies_from_cartesian_hessian(&r, &hr, &masses).unwrap();
        for (a, b) in base.frequencies.iter().zip(rr.frequencies.iter()) {
            assert!(
                (a - b).abs() < 1e-8,
                "rotation changed a frequency: {a} vs {b}"
            );
        }
        assert_eq!(
            rr.trans_rot_frequencies.len(),
            6,
            "rotated water still needs 6 zeros"
        );
        for f in &rr.trans_rot_frequencies {
            assert!(
                f.abs() < ZERO_MODE_TOL_CM,
                "rotated trans/rot mode not zero: {f}"
            );
        }
    }

    #[test]
    fn test_mass_lookup_error_names_element() {
        // Z=92 (U) is outside the table; the error must name the element.
        let mut m = water();
        m.atoms[0].z = 92;
        m.atoms[0].symbol = "U".into();
        let e = atom_masses(&m).unwrap_err().to_string();
        assert!(e.contains("U"), "error should name the element: {e}");
        assert!(e.contains("92"), "error should name Z: {e}");
    }

    /// CLOSED-shell meta-GGA gradients ARE implemented (the tau terms landed in
    /// `xc_gradient_closed_mgga_from_density`), so a closed-shell SCAN
    /// frequency run must SUCCEED rather than error.
    ///
    /// This test exists because the obvious assumption -- "meta-GGA has no
    /// analytic gradient" -- is true only for the OPEN-shell paths. Asserting
    /// a rejection here would lock in a stale premise and would start failing
    /// the moment someone read the code.
    #[test]
    fn test_closed_shell_metagga_frequencies_are_supported() {
        let m = water();
        let cfg = RhfConfig {
            xc: Some("SCAN".into()),
            ..Default::default()
        };
        let fc = FrequencyConfig {
            reference: FrequencyReference::Rhf,
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let r = harmonic_frequencies(&ctx, &m, "sto-3g", Operator::coulomb(), &cfg, &fc)
            .expect("closed-shell meta-GGA gradients are implemented, so this must succeed");
        assert_eq!(r.frequencies.len(), 3);
        assert_eq!(r.trans_rot_frequencies.len(), 6);
        eprintln!("water/STO-3G SCAN freqs (cm^-1): {:?}", r.frequencies);
    }

    /// OPEN-shell meta-GGA gradients are NOT implemented -- `ks_gradient_uks`
    /// / `ks_gradient_roks` still reject them -- and in any case ferric has no
    /// UKS/ROKS analytic gradient at all, so the open-shell guard fires first
    /// and names the reference.
    #[test]
    /// Open-shell meta-GGA frequencies now RUN (they were previously rejected).
    ///
    /// `ks_gradient_uks`/`_roks` handle MetaGga, so the old rejection is gone.
    /// But `ks_gradient.rs`'s module doc records a **pre-existing
    /// spin-polarized SCAN SCF energy defect** (~2e-4 Ha on OH/STO-3G, versus
    /// 3e-8 for OH/PBE and ~1e-8 for closed-shell SCAN) that limits the
    /// open-shell meta-GGA gradient to ~5e-4 Ha/Bohr against PySCF.
    ///
    /// So this asserts the frequencies are PRODUCED and physically sane, and
    /// deliberately does NOT assert tight accuracy — quoting an open-shell
    /// SCAN frequency as validated would be exactly the silent-wrong pattern
    /// the guard used to prevent. Tighten this once the SCF defect is fixed.
    fn test_open_shell_metagga_frequencies_run_but_are_not_tightly_validated() {
        let m = water();
        let cfg = RhfConfig {
            xc: Some("SCAN".into()),
            energy_conv: 1e-7,
            density_conv: 1e-6,
            max_iter: 600,
            ..Default::default()
        };
        let fc = FrequencyConfig {
            reference: FrequencyReference::Rohf,
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let r = harmonic_frequencies(&ctx, &m, "sto-3g", Operator::coulomb(), &cfg, &fc)
            .expect("ROKS/SCAN frequencies should run now that MetaGga gradients are wired");
        assert_eq!(r.frequencies.len(), 3, "water has 3N-6 = 3 modes");
        for w in &r.frequencies {
            assert!(
                *w > 500.0 && *w < 6000.0,
                "SCAN water frequency {w} cm^-1 is outside any physical range"
            );
        }
    }

    #[test]
    /// UKS frequencies now RUN — this test previously asserted they were
    /// rejected, on a guard whose comment ("not implemented") was stale.
    fn test_uks_frequencies_run() {
        let m = water();
        let cfg = RhfConfig {
            xc: Some("PBE".into()),
            energy_conv: 1e-7,
            density_conv: 1e-6,
            max_iter: 600,
            ..Default::default()
        };
        let fc = FrequencyConfig {
            reference: FrequencyReference::Uhf,
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let r = harmonic_frequencies(&ctx, &m, "sto-3g", Operator::coulomb(), &cfg, &fc)
            .expect("UKS frequencies should run now that ks_gradient_uks is wired");
        assert_eq!(r.frequencies.len(), 3, "water has 3N-6 = 3 modes");
        assert!(
            r.asymmetry < 1e-3,
            "Hessian asymmetry {:.3e} above the FD noise floor",
            r.asymmetry
        );
    }

    // ---- end-to-end SCF tests -------------------------------------------

    /// Water / STO-3G RHF against PySCF `hessian.rhf` + `thermo`.
    ///
    /// PySCF reference (isotope-averaged masses, matching ferric's table):
    ///   1854.9 cm^-1 is NOT it -- see the literal values asserted below.
    #[test]
    fn test_water_sto3g_frequencies_vs_pyscf() {
        let m = water();
        let cfg = RhfConfig {
            energy_conv: 1e-11,
            ..Default::default()
        };
        // This test pins the finite-difference path (it counts 6N gradients); the
        // analytic Hessian has its own tests (rhf_hessian_fd.rs,
        // validation_rhf_hessian.rs).
        let fc = FrequencyConfig {
            hessian: HessianMethod::FiniteDifference,
            ..Default::default()
        };
        let ctx = ParallelContext::default();
        let r = harmonic_frequencies(&ctx, &m, "sto-3g", Operator::coulomb(), &cfg, &fc).unwrap();

        eprintln!("water/STO-3G freqs (cm^-1): {:?}", r.frequencies);
        eprintln!("  trans/rot: {:?}", r.trans_rot_frequencies);
        eprintln!(
            "  asymmetry: {:.3e} Ha/Bohr^2, {} gradient evals",
            r.asymmetry, r.n_gradient_evaluations
        );

        assert_eq!(r.n_gradient_evaluations, 6 * 3);
        assert_eq!(r.trans_rot_frequencies.len(), 6);
        assert_eq!(r.frequencies.len(), 3);

        // PySCF RHF/STO-3G, isotope_avg masses (generated locally 2026-07-26):
        //   [2043.1061, 4488.0531, 4790.2952]
        const PYSCF: [f64; 3] = [2043.1061, 4488.0531, 4790.2952];
        for (got, want) in r.frequencies.iter().zip(PYSCF.iter()) {
            assert!(
                (got - want).abs() < 1.0,
                "freq {got:.4} vs PySCF {want:.4} (diff {:.4} cm^-1)",
                got - want
            );
        }
    }

    /// Water / cc-pVDZ RHF against PySCF -- the headline external reference.
    #[test]
    fn test_water_ccpvdz_frequencies_vs_pyscf() {
        let m = water();
        let cfg = RhfConfig {
            energy_conv: 1e-11,
            ..Default::default()
        };
        let fc = FrequencyConfig::default();
        let ctx = ParallelContext::default();
        let r = harmonic_frequencies(&ctx, &m, "cc-pvdz", Operator::coulomb(), &cfg, &fc).unwrap();

        eprintln!("water/cc-pVDZ freqs (cm^-1): {:?}", r.frequencies);
        eprintln!("  trans/rot: {:?}", r.trans_rot_frequencies);
        eprintln!("  asymmetry: {:.3e} Ha/Bohr^2", r.asymmetry);
        eprintln!("  ZPE: {:.8} Ha", r.zero_point_energy());

        assert_eq!(r.trans_rot_frequencies.len(), 6);
        assert_eq!(r.frequencies.len(), 3);
        assert_eq!(
            r.n_imaginary(),
            0,
            "equilibrium water has no imaginary modes"
        );

        // PySCF RHF/cc-pVDZ, isotope_avg masses (generated locally 2026-07-26):
        //   [1804.2202, 3953.5732, 4050.4122]
        const PYSCF: [f64; 3] = [1804.2202, 3953.5732, 4050.4122];
        for (got, want) in r.frequencies.iter().zip(PYSCF.iter()) {
            assert!(
                (got - want).abs() < 2.0,
                "freq {got:.4} vs PySCF {want:.4} (diff {:.4} cm^-1)",
                got - want
            );
        }
    }

    /// CO2 / STO-3G: the linear case, end to end. Exactly 5 zero modes and
    /// 4 vibrations, with the bend doubly degenerate.
    #[test]
    fn test_co2_sto3g_linear_five_zero_modes() {
        let m = co2();
        let cfg = RhfConfig {
            energy_conv: 1e-11,
            ..Default::default()
        };
        let fc = FrequencyConfig::default();
        let ctx = ParallelContext::default();
        let r = harmonic_frequencies(&ctx, &m, "sto-3g", Operator::coulomb(), &cfg, &fc).unwrap();

        eprintln!("CO2/STO-3G freqs (cm^-1): {:?}", r.frequencies);
        eprintln!("  trans/rot: {:?}", r.trans_rot_frequencies);

        assert!(r.is_linear);
        assert_eq!(
            r.trans_rot_frequencies.len(),
            5,
            "linear molecule: 5 zero modes"
        );
        assert_eq!(r.frequencies.len(), 4, "CO2 has 3N-5 = 4 vibrations");
        for f in &r.trans_rot_frequencies {
            assert!(
                f.abs() < ZERO_MODE_TOL_CM_SCF,
                "SCF trans/rot mode not zero: {f} cm^-1"
            );
        }

        // PySCF RHF/STO-3G (generated locally 2026-07-26):
        //   [434.711, 434.711, 1561.3089, 2807.7276]
        const PYSCF: [f64; 4] = [434.711, 434.711, 1561.3089, 2807.7276];
        for (got, want) in r.frequencies.iter().zip(PYSCF.iter()) {
            assert!(
                (got - want).abs() < 5.0,
                "freq {got:.4} vs PySCF {want:.4} (diff {:.4} cm^-1)",
                got - want
            );
        }
        // The two bends are degenerate by symmetry.
        assert!(
            (r.frequencies[0] - r.frequencies[1]).abs() < 1.0,
            "CO2 bend should be doubly degenerate: {:?}",
            r.frequencies
        );
    }

    /// End-to-end rotation invariance, through the real SCF+gradient path.
    /// Rotating the molecule rotates every integral, so this exercises far
    /// more than the linear-algebra-only test above.
    #[test]
    fn test_water_frequencies_invariant_to_rigid_rotation_scf() {
        let m = water();
        let cfg = RhfConfig {
            energy_conv: 1e-11,
            ..Default::default()
        };
        let fc = FrequencyConfig::default();
        let ctx = ParallelContext::default();
        let base =
            harmonic_frequencies(&ctx, &m, "sto-3g", Operator::coulomb(), &cfg, &fc).unwrap();

        // Rotate (3-4-5 about z, then about x) and translate.
        let (ca, sa) = (0.6f64, 0.8f64);
        let (cb, sb) = (0.8f64, 0.6f64);
        let mut rot = m.clone();
        for at in rot.atoms.iter_mut() {
            let (x, y, z) = (at.x, at.y, at.zpos);
            let (x1, y1, z1) = (ca * x - sa * y, sa * x + ca * y, z);
            let (x2, y2, z2) = (x1, cb * y1 - sb * z1, sb * y1 + cb * z1);
            at.x = x2 + 2.5;
            at.y = y2 - 1.25;
            at.zpos = z2 + 0.75;
        }
        let r = harmonic_frequencies(&ctx, &rot, "sto-3g", Operator::coulomb(), &cfg, &fc).unwrap();

        eprintln!("water/STO-3G rotated freqs: {:?}", r.frequencies);
        assert_eq!(r.trans_rot_frequencies.len(), 6);
        for (a, b) in base.frequencies.iter().zip(r.frequencies.iter()) {
            assert!(
                (a - b).abs() < 0.5,
                "rigid rotation changed a frequency: {a:.4} vs {b:.4} cm^-1"
            );
        }
    }
}
