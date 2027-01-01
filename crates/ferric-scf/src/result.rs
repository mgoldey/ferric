//! Spin-aware SCF result container.

use ferric_integrals::operator::Operator;
use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Spin treatment of the SCF wavefunction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Spin {
    /// Closed-shell: α and β share one set of MOs.
    Restricted,
    /// Open-shell: α and β have independent MOs.
    Unrestricted,
    /// Roothaan open-shell: α and β share spatial MOs with constrained occupations.
    RestrictedOpen,
}

/// Why the SCF loop stopped. Distinguishes the one acceptable exit
/// (Converged) from failures the ladder should escalate past (Stalled,
/// Diverged, MaxIter, NotCertified).
///
/// A checkpoint stores it by variant name (`"Converged"`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScfExit {
    /// Standard convergence: energy + orbital gradient below thresholds.
    Converged,
    /// Gradient running-minimum stopped falling above the 1e-4 floor.
    Stalled,
    /// Energy climbed beyond divergence_tol for consecutive iterations.
    Diverged,
    /// Hit max_iter without any of the above.
    MaxIter,
    /// ROHF/ROKS only: the SCF converged, but the F6 swap witness showed a
    /// one-electron move to a LOWER state, and the restart budget ran out
    /// before a state survived the check. The result is that last converged
    /// state (self-consistent energy, MOs and densities), reported
    /// `converged = false` because it is known not to be the lowest state
    /// reachable by moving one electron. See `ferric_scf::rohf_occupation`.
    NotCertified,
}

/// [`ScfResult::xc`] of an SCF whose functional came through
/// `PeriodicInjection::xc` (an `XcBuilder` carries no name).
pub const INJECTED_XC: &str = "<injected XcBuilder>";

/// [`ScfResult::xc`] for an SCF run with `config_xc` (`RhfConfig::xc`) and,
/// on the injected path, `injected` = whether an `XcBuilder` was supplied.
pub(crate) fn xc_record(config_xc: Option<&str>, injected: bool) -> Option<String> {
    config_xc
        .map(str::to_string)
        .or_else(|| injected.then(|| INJECTED_XC.to_string()))
}

/// Converged self-consistent field solution: total energy, MO coefficients, orbital energies, and density matrices.
#[derive(Debug, Clone)]
#[must_use = "SCF result contains computed energies and orbitals"]
pub struct ScfResult {
    /// Reference type (RHF/RKS, UHF/UKS or ROHF/ROKS), which decides which
    /// of the optional β fields are populated.
    pub spin: Spin,
    /// Total energy in Hartree, nuclear repulsion included. With a COSX
    /// final-grid pass this is [`CosxFinalPass::e_final`](crate::cosx_k::CosxFinalPass::e_final).
    pub energy: f64,
    /// AO total density (D_α + D_β). For Restricted this equals 2·D_α.
    pub density_total: Array2<f64>,
    /// α-spin density. Always populated.
    pub density_alpha: Array2<f64>,
    /// β-spin density. Populated for Unrestricted/RestrictedOpen; None for Restricted.
    pub density_beta: Option<Array2<f64>>,
    /// α MO coefficients (or restricted MOs).
    pub mos_alpha: Array2<f64>,
    /// β MO coefficients. `None` for Restricted.
    pub mos_beta: Option<Array2<f64>>,
    /// α orbital energies (eigenvalues of the Fock matrix in the MO basis).
    pub eps_alpha: Vec<f64>,
    /// β orbital energies. `None` for Restricted.
    pub eps_beta: Option<Vec<f64>>,
    /// α AO Fock matrix at convergence.
    pub fock_alpha: Array2<f64>,
    /// β AO Fock matrix. `None` for Restricted.
    pub fock_beta: Option<Array2<f64>>,
    /// Whether the SCF loop converged within the requested thresholds.
    pub converged: bool,
    /// Detailed exit reason (converged, plateau, stalled, diverged, max_iter).
    pub exit: ScfExit,
    /// Number of SCF iterations performed.
    pub iterations: usize,
    /// Total number of 2-electron integral quartets evaluated.
    pub computed_quartets: usize,
    /// Converged Thole-damped polarizable-embedding induced dipoles
    /// (`(n_sites, 3)`, a.u.), when `RhfConfig.polarizable` was `Some`.
    /// `None` whenever polarizable embedding was not configured — every
    /// existing constructor of `ScfResult` must set this to `None` to stay
    /// bit-identical (see `polarizable_none_is_bit_identical_to_plain_scf`).
    pub induced_dipoles: Option<Array2<f64>>,
    /// Post-convergence internal stability verdict, when
    /// `RhfConfig::check_stability` was set AND the reference was analysable.
    ///
    /// Follows the crate's solver-honesty convention (`converged`,
    /// `GwResult::outer_converged`, `LanczosResult::converged`): the verdict
    /// and the evidence for trusting it travel together on the result.
    ///
    /// **`None` means NOT CHECKED — it does NOT mean stable.** Three distinct
    /// situations all produce `None`: the flag was off (the default); the
    /// reference was skipped as un-analysable (ROHF/ROKS, range-separated,
    /// meta-GGA — each printed with its reason); or the eigensolve itself
    /// errored (also printed). A verdict of "stable" is only ever
    /// `Some(r)` with `r.verdict() == StabilityVerdict::Stable`, and
    /// even then it means "stable against the rotations
    /// `r.kind` covers" — see [`crate::stability`].
    ///
    /// The analysed Hessian is that of the SCF's own Fock: on a density-fitted
    /// route the response J/K come from the same RI-J / DF-K (and the direct
    /// half of a mixed route from the same `DirectJ` / `DirectK`), so λ is the
    /// curvature of the fitted energy. It differs from the exact-integral
    /// curvature by the fitting error, measured 2e-6 to 5e-6 Ha (rel ~1e-5)
    /// on water and NH2 / cc-pVDZ, above the default 1e-6 noise floor, and
    /// that can move a verdict near zero: OH ²Π (an exact zero mode) is
    /// MARGINAL, as with exact integrals. See
    /// [`StabilityConfig::noise_floor`](crate::stability::StabilityConfig::noise_floor).
    ///
    /// Purely diagnostic: an instability never makes the SCF return `Err`.
    pub stability: Option<crate::stability::StabilityResult>,
    /// Post-convergence **EXTERNAL** stability verdict (RHF→UHF, the triplet
    /// channel), when `RhfConfig::check_stability` was set on an RHF/HF run.
    ///
    /// A separate field from [`stability`](Self::stability) because it is a
    /// separate OPERATOR answering a separate question, and the two verdicts
    /// routinely disagree — that disagreement is the diagnostic. Water /
    /// 6-31G at r(OH) = 2.0 Å is internally STABLE (+1.97e-2) and externally
    /// UNSTABLE (−3.07e-1): a caller reading only `stability` there concludes
    /// the solution is a minimum when it is a saddle.
    ///
    /// **`None` means NOT CHECKED, not stable.** It is `None` whenever the
    /// flag was off, the reference is not RHF (UHF-internal already spans the
    /// spin-broken space; ROHF is skipped entirely), the reference is KS (the
    /// triplet XC kernel does not exist — `StabilitySkip::TripletXcKernel`),
    /// or the eigensolve errored. Every skip prints its reason.
    ///
    /// Purely diagnostic, exactly like [`stability`](Self::stability).
    pub stability_external: Option<crate::stability::StabilityResult>,
    /// Which density-fitted (RI) Coulomb / exchange builders produced
    /// [`ScfResult::energy`], recorded by the solver that built them.
    ///
    /// `None` means every two-electron term of the energy used exact
    /// four-centre integrals (or the result was not produced by
    /// `solve_rhf`/`solve_uhf`/`solve_rohf`, e.g. a hand-built or transformed
    /// result). The analytic gradients (`rhf_gradient`, `uhf_gradient`,
    /// `rohf_gradient`, `ks_gradient_*`) read this field and differentiate the
    /// SAME approximate energy: without it they could only re-derive the
    /// solver's aux-basis resolution (the exact default, the `Some("")` opt-out,
    /// the consumption gates), and a re-derivation that drifts from the
    /// solver pairs an RI energy with an exact-integral gradient.
    pub df_jk: Option<DfJkRoute>,
    /// The exchange-correlation functional this SCF converged with:
    /// `RhfConfig::xc` as given (`None` = Hartree-Fock), or [`INJECTED_XC`]
    /// when the functional came through `PeriodicInjection::xc`. Stamped by
    /// `solve_rhf`/`solve_uhf`/`solve_rohf` (every entry point, KS and
    /// injected forms included) from the configuration they ran; a result
    /// built by hand says `None`.
    ///
    /// Read by the analytic Hartree-Fock Hessians (`rhf_hessian`,
    /// `uhf_hessian`, `rohf_hessian`), which refuse a `Some` result: their
    /// own KS refusal reads only the configuration passed alongside, so a
    /// Kohn-Sham result paired with an `xc = None` configuration would
    /// otherwise be differentiated as the Hartree-Fock energy at KS orbitals
    /// and return a wrong Hessian silently.
    pub xc: Option<String>,
    /// The XC grids this SCF's energy was integrated on (`RhfConfig::dft_grid`
    /// / `nlc_grid`, defaults filled in), stamped with [`Self::xc`] from the
    /// configuration that ran. `None` for Hartree-Fock, for a functional that
    /// came through `PeriodicInjection::xc` and for a result built by hand.
    ///
    /// Read by `ks_gradient_{closed,uks,roks}` and their `_with_exchange` /
    /// `_with_polarizable` forms, which so differentiate the energy the SCF
    /// converged and not that of another grid.
    pub xc_grids: Option<crate::ks_gradient::KsGradGrids>,
    /// ROHF/ROKS only: the converged SPIN Fock matrices `(F_α, F_β)` (AO
    /// basis, including XC and solvent terms). `fock_alpha` holds the Roothaan
    /// EFFECTIVE Fock for ROHF, whose diagonal blocks mix `F_α` and `F_β` by a
    /// canonicalization choice and whose closed–open block is `F_β`; the
    /// gradient's energy-weighted density `W = D_α F_α D_α + D_α F_β D_β`
    /// needs the spin Focks themselves. `None` for RHF/UHF and hand-built
    /// results.
    pub rohf_spin_focks: Option<(Array2<f64>, Array2<f64>)>,
    /// COSX final-grid pass (`CosxConfig::final_grid`): the exchange energy
    /// re-evaluated ONCE on the larger final grid at the converged density
    /// (non-self-consistent, ORCA/Psi4 style). When `Some`,
    /// [`ScfResult::energy`] is `e_final` and the SCF-grid energy is kept in
    /// `e_scf_grid`; the analytic gradients differentiate the SCF-grid energy
    /// (see `crate::cosx_k::CosxFinalPass`). `None` when no final pass ran.
    pub cosx_final: Option<crate::cosx_k::CosxFinalPass>,
    /// COSX grid schedule (`CosxConfig::schedule`): the grid each iteration's
    /// K was built on and the switch iteration. `None` when no schedule ran.
    pub cosx_schedule: Option<crate::cosx_schedule::CosxScheduleRecord>,
    /// The long-range exchange route of a closed-shell range-separated
    /// hybrid with `rsh_lr_exchange = "cosx"` or `rsh_lr_anchor` set: the
    /// builder, and the exact and cheap build counts ([`crate::rsh_lr`]).
    /// `None` on the default route and for every other run.
    pub rsh_lr: Option<crate::rsh_lr::RshLrRecord>,
    /// The convergence signals the gate judged at the FINAL SCF iteration and the thresholds
    /// they were judged against, so a failed (or barely passed) run is
    /// diagnosable without re-running under `FERRIC_SCF_TRACE`. Set by
    /// `solve_rhf` (converged and non-converged exits) and by `solve_uhf`'s
    /// converged and max-iteration results; `None` for hand-built results
    /// and for ROHF/ROKS, except one accepted at the fallback density
    /// threshold (`crate::density_target`). Purely a report: nothing reads it back, so
    /// energies and iteration counts are bit-identical with or without it.
    pub convergence: Option<ConvergenceReport>,
    /// The secondary-basis guess stage (`RhfConfig::guess_basis`): basis,
    /// projection, and the secondary SCF's iterations and energy. `None` when
    /// no secondary-basis guess ran.
    pub guess_basis: Option<crate::basis2::GuessBasisReport>,
    /// Precision provenance: which mixed-precision kernels this SCF ran and
    /// how (`ferric_core::gpu::provenance`). Set by `solve_rhf`/`solve_uhf`/
    /// `solve_rohf` and their KS-DFT forms from the per-kernel counters over
    /// the solve; `precision = f64` with no kernels for an all-f64 run (every
    /// default run) and for hand-built results. Purely a report: nothing reads
    /// it back, so energies are bit-identical with or without it.
    pub precision: ferric_core::gpu::provenance::PrecisionRecord,
    /// The relativistic core Hamiltonian this SCF converged with
    /// (`RhfConfig::relativistic`); `None` for the nonrelativistic one and for
    /// hand-built results. Read by the analytic gradients, Hessians, Z-vector
    /// response and the post-SCF paths that rebuild `h`, which refuse a
    /// relativistic reference ([`crate::x2c::refuse_relativistic`]).
    pub relativistic: Option<crate::x2c::Relativistic>,
    /// The implicit-solvent model this SCF was converged in
    /// (`RhfConfig::pcm`), `None` for a vacuum SCF.
    ///
    /// Linear-response TDDFT reads it to refuse a solvent response built on a
    /// reference converged in a different (or no) cavity: the orbitals and
    /// orbital energies would be inconsistent with the response kernel and the
    /// roots silently wrong. Every constructor of `ScfResult` that does not
    /// run a PCM SCF sets `None`.
    pub pcm: Option<ferric_pcm::PcmConfig>,
}

/// The convergence signals the gate judged at the final iteration, plus the thresholds in force
/// (see [`ScfResult::convergence`]). Magnitudes, as gated by
/// `rhf::scf_converged`: `dp_rms < density_conv`, `dp_max < density_max_conv`
/// when that is set, `de < energy_conv`. `err_max` (the DIIS commutator) is a diagnostic, never
/// a gate, EXCEPT under ADIIS/EDIIS: there a density-settled exit is refused
/// while `err_max` is above the energy-to-Pulay crossover and the run restarts
/// on plain Pulay DIIS (see [`DiisFallback`] and `rhf::veto_stalled_energy_diis`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvergenceReport {
    /// Iteration whose gate decision these signals are (the values the gate judged).
    pub iteration: usize,
    /// |E - E_prev| the gate judged at that iteration.
    pub de: f64,
    /// RMS density change the gate judged (at MaxIter it lags the returned density by one step).
    pub dp_rms: f64,
    /// Max-element density change.
    pub dp_max: f64,
    /// Max |FDS - SDF| (a diagnostic, except that under ADIIS/EDIIS it vetoes a
    /// density-settled exit above the crossover; see [`Self::diis_fallback`]).
    pub err_max: f64,
    /// `RhfConfig::energy_conv` in force.
    pub energy_conv: f64,
    /// `RhfConfig::density_conv` in force.
    pub density_conv: f64,
    /// `RhfConfig::density_max_conv` in force (`None`: `dp_max` not gated).
    pub density_max_conv: Option<f64>,
    /// Estimated noise floor of `de` for this system
    /// ([`crate::noise_floor::de_noise_floor`]), or `None` when it is not
    /// estimable: functionals, the LinK / COSX exchange builders, PCM / COSMO,
    /// polarizable embedding, non-default screening, or a non-finite energy
    /// (none of those noise sources was measured).
    /// Report only: nothing reads it back.
    pub de_noise_floor: Option<f64>,
    /// Set once the energy-based DIIS (ADIIS/EDIIS) was abandoned for plain
    /// Pulay DIIS because it stalled (#422); `None` otherwise (always `None`
    /// for Pulay, UHF and ROHF).
    pub diis_fallback: Option<DiisFallback>,
    /// Density-settled exits refused because the state was not stationary
    /// (RHF and UHF orbital-gradient veto, `rhf::GradientVeto`); `None` when
    /// it never fired (always `None` for ROHF, whose F6 guard is separate).
    pub gradient_vetoes: Option<GradientVetoes>,
    /// Density-settled exits refused because the occupied orbitals were not
    /// the lowest of their own Fock matrix (RHF and UHF, `rhf::AufbauVeto`);
    /// `None` when it never fired (always `None` for ROHF).
    pub non_aufbau_refusals: Option<NonAufbauRefusals>,
    /// First-order energy change of one plain Roothaan step from the
    /// converged density: `Tr[F[D] (D' - D)]` summed over spins, where `D'` is
    /// the aufbau density of the final `F[D]` (RHF: `D' = 2 C_occ C_occᵀ`).
    /// Aufbau minimizes `Tr[F D']` over idempotent `D'`, so it is `<= 0`, and
    /// it is zero (to rounding) only when `D` is the aufbau state of its own
    /// Fock matrix. A clearly negative value marks a non-stationary or
    /// non-aufbau exit (a stalled ADIIS/EDIIS extrapolation was -0.14 Ha on
    /// SO2/STO-3G). For HF the exact one-step change is this plus
    /// `½ Tr[ΔD G(ΔD)]`. Costs one diagonalization per spin, no Fock build.
    ///
    /// Set at a converged RHF/UHF exit; `None` otherwise, and under MOM,
    /// Fermi smearing, `fractional_occ` or an `irrep_nelec` request, in
    /// `RhfConfig` or as the argument of `solve_uhf_symmetric` (non-aufbau by
    /// design).
    /// Report only: nothing reads it back.
    pub one_step_energy_drop: Option<f64>,
}

/// `Tr[F (D' - D)]` for one spin channel: `occ * sum_{i<nocc} eps_i - Tr[F D]`,
/// with `eps` the eigenvalues of `F` (any order) and `occ` the orbital
/// occupation (2 for RHF, 1 per UHF spin). See
/// [`ConvergenceReport::one_step_energy_drop`].
pub(crate) fn roothaan_model_drop(
    eps: &[f64],
    nocc: usize,
    occ: f64,
    f: &ndarray::Array2<f64>,
    d: &ndarray::Array2<f64>,
) -> f64 {
    let mut e = eps.to_vec();
    e.sort_by(f64::total_cmp);
    occ * e[..nocc].iter().sum::<f64>() - (f * d).sum()
}

/// Floating-point rounding of [`roothaan_model_drop`] for one spin channel:
/// `n * eps_machine * sum_ij |F_ij D_ij|`.
///
/// The drop is the difference of two nearly equal sums, each of the size of
/// `sum_ij |F_ij D_ij|` (tens of Ha already for NH3), so at a stationary state
/// what is left is their rounding, of either sign. The eigenvalues carry the
/// backward error of the symmetric eigensolver, `O(n eps_machine |F|)`, and
/// the `n^2`-term trace accumulates about `sqrt(n^2) = n` units of rounding.
/// This is an estimate of that scale, not a worst-case bound. Callers that
/// compare a drop with [`stationarity_tol`] add it to the tolerance.
pub(crate) fn roothaan_drop_rounding(f: &ndarray::Array2<f64>, d: &ndarray::Array2<f64>) -> f64 {
    let magnitude: f64 = f.iter().zip(d).map(|(f, d)| (f * d).abs()).sum();
    f.nrows() as f64 * f64::EPSILON * magnitude
}

/// Slack for [`ConvergenceReport::one_step_energy_drop`]: the most negative
/// drop a stationary converged exit can show.
///
/// To second order in the occupied-virtual rotation `kappa` of a Roothaan
/// step, `|dE| <= span(e) * |kappa|_F^2` with `span(e)` the eigenvalue range
/// of `F`; at a converged exit `|kappa|_F <= n * density_conv`; the energy gate
/// adds `energy_conv`. Hence `tol = energy_conv + span * (n * density_conv)^2`.
/// Shared by the solvers and `tests/scf_variational_invariant.rs`. It has no
/// floating-point term: the solvers add `roothaan_drop_rounding`, which matters
/// at thresholds near rounding.
pub fn stationarity_tol(energy_conv: f64, density_conv: f64, nbasis: usize, span: f64) -> f64 {
    energy_conv + span * (nbasis as f64 * density_conv).powi(2)
}

/// Eigenvalue range `max - min` of a Fock spectrum (any order). The energy
/// given to padded orbitals of a linearly dependent basis
/// ([`PADDED_ORBITAL_ENERGY`](ferric_core::orbitals::PADDED_ORBITAL_ENERGY))
/// is not an eigenvalue and is left out: with it the range would be 1e6 Ha and
/// [`stationarity_tol`] about 1e5 times too loose.
pub fn eps_span(eps: &[f64]) -> f64 {
    let (lo, hi) = eps
        .iter()
        .filter(|&&e| e != ferric_core::orbitals::PADDED_ORBITAL_ENERGY)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &e| {
            (l.min(e), h.max(e))
        });
    if hi < lo {
        0.0
    } else {
        hi - lo
    }
}

std::thread_local! {
    static NON_STATIONARY_WARNINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Number of non-stationary-exit warnings emitted by SCF solves on the
/// calling thread (test hook; the warning itself goes to stderr).
pub fn non_stationary_warnings_on_this_thread() -> usize {
    NON_STATIONARY_WARNINGS.with(|c| c.get())
}

/// Warn (stderr + run log) when a converged exit's one-step energy drop is
/// below `-tol`: the exit is not a stationary point. Never changes
/// `converged`. Returns whether it fired.
#[doc(hidden)]
pub fn warn_if_non_stationary(label: &str, drop: f64, tol: f64, is_root: bool) -> bool {
    if !(drop < -tol) {
        return false;
    }
    NON_STATIONARY_WARNINGS.with(|c| c.set(c.get() + 1));
    if is_root {
        eprintln!(
            "warning: [scf] {label} reported converged but is not a stationary point: one \
             Roothaan step from the final density lowers the energy by {:.3e} Ha (first \
             order; tolerance {tol:.1e}). Re-run with a plain Pulay DIIS / tighter \
             thresholds before trusting this energy.",
            -drop
        );
        if let Some(rl) = crate::runlog::log() {
            rl.note(
                "non_stationary_exit",
                serde_json::json!({"one_step_energy_drop": drop, "tol": tol}),
            );
        }
    }
    true
}

/// Running record of the RHF/UHF orbital-gradient veto: how many ΔP/ΔE-settled
/// exits were refused because the orbital gradient in the kept orthonormal
/// basis exceeded the bound, and the most recent one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradientVetoes {
    /// Number of refused exits so far.
    pub count: usize,
    /// Iteration of the most recent refusal.
    pub last_iteration: usize,
    /// Orbital gradient (max |Xᵀ(FDS−SDF)X|) at the most recent refusal.
    pub last_orbital_gradient: f64,
    /// The bound it exceeded (`max(sqrt(density_conv), 1e-3)`).
    pub bound: f64,
}

/// Running record of the RHF/UHF non-aufbau veto: how many density-settled
/// exits were refused because filling the lowest orbitals of the final Fock
/// matrix lowers the energy to first order, and the most recent one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonAufbauRefusals {
    /// Number of refused exits so far.
    pub count: usize,
    /// Iteration of the most recent refusal.
    pub last_iteration: usize,
    /// First-order energy change (Ha, negative) of one aufbau step at the most
    /// recent refusal; defined as [`ConvergenceReport::one_step_energy_drop`].
    pub last_energy_drop: f64,
    /// The refusal was for a drop below `-tol`.
    pub tol: f64,
}

/// A record that ADIIS/EDIIS stalled and the run restarted on plain Pulay DIIS:
/// the density stopped moving while the commutator was still above the
/// energy-to-Pulay crossover, so the density-based gate was refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiisFallback {
    /// Iteration whose density-settled exit was refused.
    pub iteration: usize,
    /// Commutator max-norm at that iteration.
    pub err_max: f64,
    /// The bound it exceeded (`diis_switch_thresh`, or the fixed bound used
    /// for an infinite switch).
    pub bound: f64,
    /// `"ADIIS"` or `"EDIIS"`.
    pub flavor: &'static str,
}

impl ConvergenceReport {
    /// Names of the gate criteria this report does NOT satisfy, in gate order
    /// (`dp_rms`, `dp_max`, `dE`, then `err_max` when the ADIIS/EDIIS commutator
    /// veto refused THIS iteration's exit, `orbital_gradient` when the gradient
    /// veto did, `aufbau_occupation` when the non-aufbau veto did); empty when
    /// all are met. NaN signals count as unmet.
    pub fn unmet(&self) -> Vec<&'static str> {
        let mut u = Vec::new();
        if !(self.dp_rms < self.density_conv) {
            u.push("dp_rms");
        }
        if self.density_max_conv.is_some_and(|m| !(self.dp_max < m)) {
            u.push("dp_max");
        }
        if !(self.de < self.energy_conv) {
            u.push("dE");
        }
        if self
            .diis_fallback
            .is_some_and(|f| f.iteration == self.iteration)
        {
            u.push("err_max");
        }
        if self
            .gradient_vetoes
            .is_some_and(|v| v.last_iteration == self.iteration)
        {
            u.push("orbital_gradient");
        }
        if self
            .non_aufbau_refusals
            .is_some_and(|v| v.last_iteration == self.iteration)
        {
            u.push("aufbau_occupation");
        }
        u
    }

    /// What [`Self::describe`] says of the refused non-aufbau exits.
    fn non_aufbau_note(&self) -> String {
        match self.non_aufbau_refusals {
            Some(v) => format!(
                "; occupied orbitals not the lowest: density-settled exit refused {} time(s), \
                 last at iteration {} where filling the lowest changes the energy by {:.3e} Ha \
                 to first order (tolerance {:.1e})",
                v.count, v.last_iteration, v.last_energy_drop, v.tol
            ),
            None => String::new(),
        }
    }

    /// One-line human description: iteration, each signal against its
    /// threshold, and the unmet criteria.
    pub fn describe(&self) -> String {
        let unmet = self.unmet();
        let verdict = if unmet.is_empty() {
            "all criteria met".to_string()
        } else {
            format!("unmet: {}", unmet.join(", "))
        };
        let fallback_note = match self.diis_fallback {
            Some(f) => format!(
                "; {} stalled (density settled at iteration {} with err_max={:.3e} >= {:.1e}), \
                 restarted on Pulay DIIS",
                f.flavor, f.iteration, f.err_max, f.bound
            ),
            None => String::new(),
        };
        let veto_note = match self.gradient_vetoes {
            Some(v) => format!(
                "; not a stationary point: density-settled exit refused {} time(s), last at \
                 iteration {} with orbital gradient {:.3e} > {:.1e}",
                v.count, v.last_iteration, v.last_orbital_gradient, v.bound
            ),
            None => String::new(),
        };
        let floor_note = match self.de_noise_floor {
            // Only when dE is the SOLE unmet criterion: if a density criterion is
            // also unmet, the energy gate is not what stopped the run.
            Some(f)
                if unmet == ["dE"]
                    && crate::noise_floor::energy_conv_below_floor(self.energy_conv, f) =>
            {
                format!(
                    "; {}",
                    crate::noise_floor::floor_sentence(self.energy_conv, f)
                )
            }
            _ => String::new(),
        };
        let dp_max_need = match self.density_max_conv {
            Some(m) => format!("need < {m:.1e}"),
            None => "not gated".to_string(),
        };
        format!(
            "iteration {}: dp_rms={:.3e} (need < {:.1e}), dp_max={:.3e} ({}), \
             dE={:.3e} (need < {:.1e}), DIIS err_max={:.3e}; {}{}{}{}{}",
            self.iteration,
            self.dp_rms,
            self.density_conv,
            self.dp_max,
            dp_max_need,
            self.de,
            self.energy_conv,
            self.err_max,
            verdict,
            floor_note,
            fallback_note,
            veto_note,
            self.non_aufbau_note()
        )
    }
}

/// The density-fitted two-electron builders one SCF actually used.
///
/// Built only by the solvers, from the SAME effective aux names they passed to
/// `fock_assembly::build_df_jk` / `build_rsh_dfk_pair`, so the gradient cannot
/// resolve the route differently from the energy. See [`ScfResult::df_jk`].
#[derive(Debug, Clone, PartialEq)]
pub struct DfJkRoute {
    /// Auxiliary basis of the RI-J fit (`DfJ`, Cholesky-solved Coulomb-metric
    /// fit), or `None` for exact four-centre Coulomb.
    pub j_aux: Option<crate::FitBasis>,
    /// Auxiliary basis of the ω = 0 RI-K fit (`DfK`, HF / global-hybrid
    /// exchange), or `None` when that exchange was exact or not consumed.
    pub k_aux: Option<crate::FitBasis>,
    /// Range-separated exchange: the aux basis and ω of the SR (erfc) / LR
    /// (erf) `DfK` fitter pair. `None` for ω = 0 functionals.
    pub rsh_k: Option<(crate::FitBasis, f64)>,
    /// Operator of the RI-J and ω = 0 RI-K fits (the SCF's Coulomb operator).
    pub op: Operator,
    /// Resolved three-index memory budget of the SCF, reused to bound the
    /// gradient's transient three-index block (a quarter of it, at most
    /// `df_gradient::GRADIENT_3C_BLOCK_CAP_BYTES`).
    pub budget_bytes: usize,
    /// Precision the RI-J tensor was ACTUALLY stored at (after any f32
    /// fallback; f64 for Split-RI-J and when there is no RI-J). The analytic
    /// gradient and Hessian contract the same rounded integrals into the
    /// fitted density `d_P`, so they differentiate the energy this SCF
    /// computed.
    pub ri_j_precision: crate::df_j::RiJPrecision,
    /// `integral_thresh` of the shell-pair screen the RI-J energy was built
    /// under, on the parent shells: the gradient leaves out the pairs it drops,
    /// wherever it reads or recomputes the integrals. 0 when there is none to
    /// follow: no RI-J, the pair-major tensor (whose screen is on rotated
    /// shells and covers K too; its gradient is the unscreened one), or a
    /// checkpoint written before the field.
    pub j_pair_thresh: f64,
    /// Storage precision of the RI-K dressed tensor(s) (`[scf]
    /// ri_k_precision`) the SCF's exchange was ACTUALLY built from, after any
    /// fallback: the ω = 0 `DfK`, or the SR/LR pair of a range-separated
    /// functional; `F64` when K was not density-fitted. The DF Hessians'
    /// response `DfK` follows it. The analytic gradient does NOT read stored
    /// values: it recomputes the f64 integrals, so under `F32` it is the
    /// gradient of the f64 functional at the f32 SCF's density (the bound is in
    /// `crate::df_k`'s module docs).
    pub ri_k_precision: crate::df_k::RiKPrecision,
    /// Range-separated exchange with `rsh_sr_exchange = "link"`: the
    /// short-range (erfc) half was built EXACTLY and only the long-range
    /// (erf) half was fitted on `rsh_k`'s aux basis.
    pub rsh_sr_exact: bool,
}

impl DfJkRoute {
    /// Record the effective builders; returns `None` when nothing was fitted, so an
    /// all-exact SCF carries no route at all and its gradient takes the
    /// unchanged exact path.
    pub fn from_scf(
        j_aux: Option<&crate::FitBasis>,
        k_aux: Option<&crate::FitBasis>,
        rsh_k: Option<(&crate::FitBasis, f64)>,
        op: Operator,
        budget_bytes: usize,
        ri_j_precision: crate::df_j::RiJPrecision,
    ) -> Option<Self> {
        let route = DfJkRoute {
            j_aux: j_aux.cloned(),
            k_aux: k_aux.cloned(),
            rsh_k: rsh_k.map(|(s, w)| (s.clone(), w)),
            op,
            budget_bytes,
            ri_j_precision: if j_aux.is_some() {
                ri_j_precision
            } else {
                crate::df_j::RiJPrecision::F64
            },
            ri_k_precision: crate::df_k::RiKPrecision::F64,
            rsh_sr_exact: false,
            j_pair_thresh: 0.0,
        };
        route.is_active().then_some(route)
    }

    /// This route with the short-range half of a range-separated exchange
    /// marked exact ([`Self::rsh_sr_exact`]).
    pub fn with_rsh_sr_exact(mut self, exact: bool) -> Self {
        self.rsh_sr_exact = exact && self.rsh_k.is_some();
        self
    }

    /// This route with the RI-K storage precision the SCF actually used.
    pub fn with_ri_k_precision(mut self, precision: crate::df_k::RiKPrecision) -> Self {
        self.ri_k_precision = precision;
        self
    }

    /// This route with the RI-J pair screen of the SCF ([`Self::j_pair_thresh`]).
    pub fn with_j_pair_thresh(mut self, thresh: f64) -> Self {
        self.j_pair_thresh = thresh;
        self
    }

    /// Whether any two-electron term was density-fitted.
    pub fn is_active(&self) -> bool {
        self.j_aux.is_some() || self.k_aux.is_some() || self.rsh_k.is_some()
    }
}

impl ScfResult {
    /// `self`, or [`ferric_core::FerricError::ScfConvergence`] when it did not converge:
    /// the one rule every driver applies to a reference SCF.
    pub fn into_converged(self) -> Result<Self, ferric_core::FerricError> {
        if !self.converged {
            return Err(ferric_core::FerricError::ScfConvergence {
                iterations: self.iterations,
                last_energy: self.energy,
            });
        }
        Ok(self)
    }

    /// `self` without the padded orbitals: MO matrices and orbital energies
    /// hold only the MOs the SCF retained, so `mos_*().ncols()` and
    /// `eps_*().len()` are orbital counts. Borrowed (nothing copied) when no
    /// function was dropped. Every correlated method starts here, because the
    /// padding ([`ferric_core::orbitals::retained_mo_count`]) is not a set of
    /// orbitals: `F_mo = CᵀFC` gives it the energy 0, `eps` gives it 1e6, and
    /// both are wrong in a denominator or an energy range.
    pub fn retained(&self) -> Result<std::borrow::Cow<'_, Self>, ferric_core::FerricError> {
        use ferric_core::orbitals::{retained_mo_count, retained_mos};
        use std::borrow::Cow;
        let kept_a = retained_mo_count(&self.mos_alpha)?;
        let kept_b = self.mos_beta.as_ref().map(retained_mo_count).transpose()?;
        let full = |c: Option<&Array2<f64>>| c.map(Array2::ncols);
        if kept_a == self.mos_alpha.ncols() && kept_b == full(self.mos_beta.as_ref()) {
            return Ok(Cow::Borrowed(self));
        }
        let mut out = self.clone();
        out.mos_alpha = retained_mos(&self.mos_alpha)?.into_owned();
        out.eps_alpha.truncate(kept_a);
        if let (Some(c), Some(kept)) = (&self.mos_beta, kept_b) {
            out.mos_beta = Some(retained_mos(c)?.into_owned());
            if let Some(eps) = out.eps_beta.as_mut() {
                eps.truncate(kept);
            }
        }
        Ok(Cow::Owned(out))
    }

    /// The orbital spaces of this reference of `mol` with `frozen_core`
    /// uncorrelated orbitals per spin: one for a closed shell, two otherwise.
    /// The virtuals are the retained ones, whether or not `self` still carries
    /// the padding ([`Self::retained`]).
    ///
    /// The counts hold for any reference whose first orbitals are the occupied
    /// ones; [`crate::semicanonical::unrestricted_reference`] gives the
    /// orbitals and energies of each spin of a ROHF reference (a raw one has a
    /// single MO set, read for both spins here).
    pub fn orbital_spaces(
        &self,
        mol: &ferric_core::mol::Molecule,
        frozen_core: usize,
    ) -> Result<ferric_core::orbitals::OrbitalSpaces, ferric_core::FerricError> {
        use ferric_core::orbitals::{retained_mo_count, OrbitalSpaces};
        let kept_a = retained_mo_count(&self.mos_alpha)?;
        if matches!(self.spin, Spin::Restricted) {
            return OrbitalSpaces::restricted(mol, kept_a, frozen_core);
        }
        let kept_b = match &self.mos_beta {
            Some(c) => retained_mo_count(c)?,
            None => kept_a,
        };
        OrbitalSpaces::unrestricted(mol, [kept_a, kept_b], frozen_core)
    }

    /// The one space of [`Self::orbital_spaces`] for a closed-shell reference.
    ///
    /// # Errors
    ///
    /// Those of [`Self::orbital_spaces`], and an open-shell reference.
    pub fn closed_shell_space(
        &self,
        mol: &ferric_core::mol::Molecule,
        frozen_core: usize,
    ) -> Result<ferric_core::orbitals::OrbitalSpace, ferric_core::FerricError> {
        Ok(*self.orbital_spaces(mol, frozen_core)?.closed_shell()?)
    }

    /// Storage precision of the RI-K dressed tensor(s) this SCF's exchange was
    /// built from, or `None` when K was not density-fitted.
    pub fn ri_k_precision(&self) -> Option<crate::df_k::RiKPrecision> {
        self.df_jk
            .as_ref()
            .filter(|r| r.k_aux.is_some() || r.rsh_k.is_some())
            .map(|r| r.ri_k_precision)
    }

    /// Storage precision of the RI-J tensor this SCF's energy was built from,
    /// or `None` when J was not density-fitted (exact four-centre J).
    pub fn ri_j_precision(&self) -> Option<crate::df_j::RiJPrecision> {
        self.df_jk
            .as_ref()
            .filter(|r| r.j_aux.is_some())
            .map(|r| r.ri_j_precision)
    }

    /// Restricted accessor: panics if spin != Restricted.
    pub fn mos_r(&self) -> &Array2<f64> {
        assert!(
            matches!(self.spin, Spin::Restricted),
            "mos_r() called on non-restricted result"
        );
        &self.mos_alpha
    }
    /// Restricted orbital energies. Panics if spin != Restricted.
    pub fn eps_r(&self) -> &[f64] {
        assert!(
            matches!(self.spin, Spin::Restricted),
            "eps_r() called on non-restricted result"
        );
        &self.eps_alpha
    }
    /// Restricted Fock matrix. Panics if spin != Restricted.
    pub fn fock_r(&self) -> &Array2<f64> {
        assert!(
            matches!(self.spin, Spin::Restricted),
            "fock_r() called on non-restricted result"
        );
        &self.fock_alpha
    }
    /// Restricted density matrix (2·D_α). Panics if spin != Restricted.
    pub fn density_r(&self) -> &Array2<f64> {
        assert!(
            matches!(self.spin, Spin::Restricted),
            "density_r() called on non-restricted result"
        );
        &self.density_total
    }
    /// Spin-summed AO density D_α + D_β. Available for all spin types
    /// (equals 2·D_α for Restricted; D_α + D_β for U/RO). Use for properties
    /// like ESP, electric field, Löwdin/Hirshfeld charges that take a
    /// total-electron density.
    pub fn density_total(&self) -> &Array2<f64> {
        &self.density_total
    }
    /// Unrestricted/ROHF accessors. Panic if called on a Restricted result.
    /// α MO coefficients. Available for all spin types.
    pub fn mos_a(&self) -> &Array2<f64> {
        &self.mos_alpha
    }
    /// β MO coefficients. Panics if spin == Restricted.
    pub fn mos_b(&self) -> &Array2<f64> {
        self.mos_beta
            .as_ref()
            .expect("mos_b() called on Restricted result")
    }
    /// α orbital energies. Available for all spin types.
    pub fn eps_a(&self) -> &[f64] {
        &self.eps_alpha
    }
    /// β orbital energies. Panics if spin == Restricted.
    pub fn eps_b(&self) -> &[f64] {
        self.eps_beta
            .as_deref()
            .expect("eps_b() called on Restricted result")
    }
}

impl std::fmt::Display for ScfResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} energy: {:.10} Ha ({} iters, {:?})",
            self.spin, self.energy, self.iterations, self.exit
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scf_exit_variants_distinct() {
        assert_ne!(ScfExit::Converged, ScfExit::Stalled);
        assert_ne!(ScfExit::NotCertified, ScfExit::MaxIter);
        assert_ne!(ScfExit::Diverged, ScfExit::Converged);
    }
}

#[cfg(test)]
mod convergence_report_tests {
    use super::{ConvergenceReport, DiisFallback, NonAufbauRefusals};

    fn rep(de: f64, dp_rms: f64, dp_max: f64) -> ConvergenceReport {
        ConvergenceReport {
            iteration: 7,
            de,
            dp_rms,
            dp_max,
            err_max: 1e-5,
            energy_conv: 1e-10,
            density_conv: 1e-8,
            density_max_conv: Some(1e-7),
            de_noise_floor: None,
            diis_fallback: None,
            gradient_vetoes: None,
            non_aufbau_refusals: None,
            one_step_energy_drop: None,
        }
    }

    /// The criteria mirror `rhf::scf_converged` exactly: dp_rms < dc,
    /// dp_max < density_max_conv when set, dE < ec, each strict, reported in
    /// gate order.
    #[test]
    fn unmet_mirrors_the_gate_strictly_and_in_order() {
        assert!(rep(1e-11, 1e-9, 1e-8).unmet().is_empty());
        assert_eq!(rep(1e-11, 1e-8, 1e-8).unmet(), vec!["dp_rms"]); // equal is unmet
        assert_eq!(rep(1e-11, 1e-9, 1e-7).unmet(), vec!["dp_max"]);
        assert_eq!(rep(1e-10, 1e-9, 1e-8).unmet(), vec!["dE"]);
        assert_eq!(
            rep(1e-3, 1e-3, 1e-1).unmet(),
            vec!["dp_rms", "dp_max", "dE"]
        );
        // Agreement with the real gate on the same signals.
        let r = rep(1e-11, 4.7e-8, 3.8e-6);
        let sig = crate::rhf::ConvergenceSignals {
            de: r.de,
            dp_rms: r.dp_rms,
            dp_max: r.dp_max,
        };
        assert!(
            crate::rhf::scf_converged(sig, r.energy_conv, r.density_conv, r.density_max_conv)
                .is_none()
        );
        assert_eq!(r.unmet(), vec!["dp_rms", "dp_max"]);
    }

    /// Off (the default): dp_max is reported but never unmet, in the report
    /// and in the gate alike.
    #[test]
    fn an_unset_density_max_conv_leaves_dp_max_ungated() {
        let off = ConvergenceReport {
            density_max_conv: None,
            ..rep(1e-11, 1e-9, 1e-1)
        };
        assert!(off.unmet().is_empty());
        let sig = crate::rhf::ConvergenceSignals {
            de: off.de,
            dp_rms: off.dp_rms,
            dp_max: off.dp_max,
        };
        assert!(crate::rhf::scf_converged(sig, off.energy_conv, off.density_conv, None).is_some());
        assert!(off.describe().contains("not gated"), "{}", off.describe());
    }

    #[test]
    fn nan_signals_count_as_unmet() {
        assert_eq!(
            rep(f64::NAN, f64::NAN, f64::NAN).unmet(),
            vec!["dp_rms", "dp_max", "dE"]
        );
    }

    /// The exit report blames the noise floor only when the dE criterion is
    /// the unmet one AND energy_conv is below the estimated floor.
    #[test]
    fn describe_explains_an_unreachable_energy_gate_only_when_it_is_the_sole_unmet_criterion() {
        let with_floor = |de: f64, dp: f64, ec: f64, floor: Option<f64>| {
            ConvergenceReport {
                energy_conv: ec,
                de_noise_floor: floor,
                diis_fallback: None,
                gradient_vetoes: None,
                ..rep(de, dp, dp * 10.0)
            }
            .describe()
        };
        // dE unmet, energy_conv (1e-10) below the floor (3e-9): says so.
        let t = with_floor(2e-9, 1e-9, 1e-10, Some(3e-9));
        assert!(t.contains("unmet: dE"), "{t}");
        assert!(
            t.contains("energy_conv 1.0e-10 is below the estimated noise floor"),
            "{t}"
        );
        assert!(t.contains("3.0e-9"), "{t}");
        // dE unmet but energy_conv is comfortably above the floor: no blame.
        assert!(!with_floor(2e-3, 1e-9, 1e-6, Some(3e-9)).contains("noise floor"));
        // dE AND a density criterion unmet: the energy gate is not the cause.
        assert!(!with_floor(2e-9, 1e-6, 1e-10, Some(3e-9)).contains("noise floor"));
        // A non-finite floor makes no claim.
        assert!(!with_floor(2e-9, 1e-9, 1e-10, Some(f64::NAN)).contains("noise floor"));
        // Density is the unmet criterion (dE satisfied): no blame.
        assert!(!with_floor(1e-12, 1e-6, 1e-10, Some(3e-9)).contains("noise floor"));
        // Floor not estimable (functional / COSX runs): no claim.
        assert!(!with_floor(2e-9, 1e-9, 1e-10, None).contains("noise floor"));
    }

    #[test]
    fn describe_names_iteration_thresholds_and_unmet() {
        let t = rep(7.3e-11, 4.7e-8, 3.8e-6).describe();
        assert!(t.contains("iteration 7"), "{t}");
        assert!(t.contains("dp_rms=4.700e-8 (need < 1.0e-8)"), "{t}");
        assert!(t.contains("dE=7.300e-11 (need < 1.0e-10)"), "{t}");
        assert!(t.contains("unmet: dp_rms, dp_max"), "{t}");
        assert!(rep(1e-11, 1e-9, 1e-8)
            .describe()
            .contains("all criteria met"));
    }

    #[test]
    fn unmet_and_describe_name_the_commutator_when_the_veto_refused_this_exit() {
        let mut r = rep(1e-12, 1e-10, 1e-10);
        assert!(r.unmet().is_empty());
        r.diis_fallback = Some(DiisFallback {
            iteration: r.iteration,
            err_max: 0.5,
            bound: 0.1,
            flavor: "EDIIS",
        });
        assert_eq!(r.unmet(), vec!["err_max"]);
        let d = r.describe();
        assert!(
            d.contains("unmet: err_max") && d.contains("EDIIS stalled"),
            "{d}"
        );
        // A fallback at an EARLIER iteration is a note, not an unmet criterion.
        r.diis_fallback = Some(DiisFallback {
            iteration: r.iteration - 1,
            ..r.diis_fallback.unwrap()
        });
        assert!(r.unmet().is_empty());
        assert!(r.describe().contains("restarted on Pulay DIIS"));
    }

    #[test]
    fn unmet_and_describe_name_the_occupation_when_the_non_aufbau_veto_refused_this_exit() {
        let mut r = rep(1e-12, 1e-10, 1e-10);
        let refusal = NonAufbauRefusals {
            count: 2,
            last_iteration: r.iteration,
            last_energy_drop: -0.7,
            tol: 1e-6,
        };
        r.non_aufbau_refusals = Some(refusal);
        assert_eq!(r.unmet(), vec!["aufbau_occupation"]);
        let d = r.describe();
        assert!(!d.contains("all criteria met"), "{d}");
        assert!(
            d.contains("refused 2 time(s)") && d.contains("-7.000e-1 Ha") && d.contains("1.0e-6"),
            "{d}"
        );
        // A refusal at an EARLIER iteration is a note, not an unmet criterion.
        r.non_aufbau_refusals = Some(NonAufbauRefusals {
            last_iteration: r.iteration - 1,
            ..refusal
        });
        assert!(r.unmet().is_empty());
        assert!(r.describe().contains("occupied orbitals not the lowest"));
    }
}
