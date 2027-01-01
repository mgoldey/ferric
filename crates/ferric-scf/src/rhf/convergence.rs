//! When an RHF or UHF loop may stop: the convergence signals, the stall
//! detector, and the vetoes on an exit that is not stationary or not aufbau.

use super::config::RhfConfig;
use super::scf_trace;
use crate::diis::DiisDriver;
use crate::result::ScfExit;
use ferric_core::FerricError;
use ndarray::Array2;

/// Pure stall-detector arithmetic, extracted from the `solve_rhf` loop so it can
/// be unit-tested with synthetic `errmax_history` sequences instead of forcing a
/// real molecule to stall (slow/nondeterministic).
///
/// Returns `true` when the running minimum of `errmax_history` over the last
/// `window` entries has not dropped below 0.9x its value over the previous
/// `window` entries (gradient stopped falling — robust to oscillation, since a
/// wide-band limit cycle has net-zero running-min change), AND `current_err` is
/// still above the 1e-4 floor (below it the commutator can park on a fitting or
/// near-degeneracy floor while the density settles, and the density-change
/// stopping test, `scf_converged`, owns the regime). Returns `false` when `window == 0` (degenerate/no-op
/// config) or when there isn't yet `2*window` entries of history.
pub(crate) fn stall_detected(errmax_history: &[f64], window: usize, current_err: f64) -> bool {
    if window == 0 {
        return false;
    }
    if errmax_history.len() < 2 * window || current_err < 1e-4 {
        return false;
    }
    let n_hist = errmax_history.len();
    let recent_min = errmax_history[n_hist - window..]
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let prev_min = errmax_history[n_hist - 2 * window..n_hist - window]
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    recent_min >= 0.9 * prev_min
}

/// The settled convergence signals for one SCF iteration. All are magnitudes
/// (already `.abs()`/norm'd by the caller).
///
/// - `de`: |E − E_prev|, energy change.
/// - `dp_rms`: RMS of the density change ΔP = D_new − D_last, i.e.
///   `‖ΔP‖_F / sqrt(nao²)`.
/// - `dp_max`: max element of |ΔP|.
///
/// The DIIS commutator (FDS−SDF) is deliberately absent: it never decides
/// convergence on its own — see [`scf_converged`] for why. It vetoes an exit
/// far from stationarity (`GradientVeto`) and, in UKS, certifies a degenerate
/// orbital swap (`uhf::degenerate_swap_converged`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConvergenceSignals {
    pub de: f64,
    pub dp_rms: f64,
    pub dp_max: f64,
}

/// Decide SCF convergence from the settled signals. ferric's rule: the
/// **density change ΔP is the primary (tight) signal** and the energy change is
/// only a *loose* "not still descending" sanity bound. This is ferric's own
/// design, not ORCA's or PySCF's: ORCA's default (`ConvCheckMode 2`, "medium
/// rigor", ORCA 6.1 manual §SCF) checks the change in the total energy and in
/// the one-electron energy (`TolE` 1e-6 at Medium, 3e-7 at Strong), and PySCF
/// checks the energy change (`conv_tol`) and the orbital-gradient norm
/// (`conv_tol_grad`). Neither gates on ΔP first.
///
/// # Why ΔP, and why ΔE only loosely
///
/// Under RI-J/RI-JK the fitted Fock carries a self-consistency error that grows
/// with `naux`. This floors BOTH the commutator's max element AND the
/// iteration-to-iteration energy change — MEASURED at aug-cc-pVTZ (toluene,
/// RI-JK): `err_max` parks at ~1.26e-6 and `dE` oscillates at ~2e-5, neither
/// draining. Gating on *either* has the same naux-chasing pathology (a fixed
/// small tolerance is unreachable and the floor scales with the aux basis).
///
/// `dp_rms` is the ONE signal that drains cleanly at the RI fixed point: the
/// density stops moving (D_{n+1} = D_n to fitting precision) even while the
/// commutator and the energy still jitter on the noise floor. MEASURED same run:
/// `dp_rms` drains monotonically to ~1e-9 while `dE` sits at 2e-5. So ΔP is the
/// convergence criterion; ΔE is used only to reject a run that is *still
/// actively descending* (early iterations have `dE ≫` any noise floor).
///
/// # The gate
///
/// Converged ⟺ density settled **and** energy not actively descending:
/// - `dp_rms < density_conv`         (primary, tight — the real signal)
/// - `dp_max < density_max_conv`     (optional, off by default: ORCA's `TolMaxP`
///   companion, guarding a single still-moving element while the RMS looks
///   settled; NWChem and PySCF stop without it)
/// - `de   < energy_conv`            (LOOSE sanity bound, default 1e-3 — well
///   above the ~2e-5 DF energy floor, so it excludes a descending run without
///   demanding an unreachable tight ΔE)
///
/// The commutator (FDS−SDF) is *not* consulted by this function. Two vetoes
/// live at its call sites: under ADIIS/EDIIS, while the commutator is still
/// above `diis_switch_thresh`, a density-settled exit is refused and the run
/// restarts on plain Pulay DIIS (a stalled energy extrapolation, not a
/// converged SCF; #422); in RHF and UHF, an exit whose orbital gradient (in
/// the kept orthonormal basis) exceeds `max(sqrt(density_conv), 1e-3)` is
/// refused and DIIS is cleared (`GradientVeto`).
///
/// Returns `Some(ScfExit::Converged)` when met, else `None` (keep iterating).
/// The caller still owns divergence/stall/max-iter exits.
pub(crate) fn scf_converged(
    sig: ConvergenceSignals,
    energy_conv: f64,
    density_conv: f64,
    density_max_conv: Option<f64>,
) -> Option<crate::result::ScfExit> {
    let energy_not_descending = sig.de < energy_conv;
    if density_settled((sig.dp_rms, sig.dp_max), density_conv, density_max_conv)
        && energy_not_descending
    {
        Some(crate::result::ScfExit::Converged)
    } else {
        None
    }
}

/// The density half of [`scf_converged`]. ΔP is known before the iteration's
/// Fock build, so this also says whether the SCF can converge on that build
/// ([`crate::driver::ScfMonitor::may_converge`]).
pub(crate) fn density_settled(
    (dp_rms, dp_max): (f64, f64),
    density_conv: f64,
    density_max_conv: Option<f64>,
) -> bool {
    dp_rms < density_conv && density_max_conv.is_none_or(|m| dp_max < m)
}

/// ADIIS/EDIIS only (#422): a density that has stopped moving while the
/// commutator is still above the energy-to-Pulay crossover is a stalled energy
/// extrapolation, not a converged SCF. Refuse the exit and restart on plain
/// Pulay DIIS from a clean history (once: afterwards the driver is pure Pulay
/// and has no veto bound). Pure Pulay has no bound, so the default path is
/// untouched. Returns the exit to take and, when the veto fired, a record of it
/// for the report; the caller prints the one-time notice.
pub(super) fn veto_stalled_energy_diis(
    conv_exit: Option<ScfExit>,
    diis: &mut DiisDriver,
    err_max: f64,
    iter: usize,
    flavor: crate::diis::DiisFlavor,
) -> (Option<ScfExit>, Option<crate::result::DiisFallback>) {
    match (conv_exit, diis.commutator_veto_bound()) {
        (Some(ScfExit::Converged), Some(bound)) if err_max >= bound => {
            diis.fall_back_to_pulay();
            let fb = crate::result::DiisFallback {
                iteration: iter,
                err_max,
                bound,
                flavor: match flavor {
                    crate::diis::DiisFlavor::Adiis => "ADIIS",
                    _ => "EDIIS",
                },
            };
            (None, Some(fb))
        }
        (exit, _) => (exit, None),
    }
}

/// Whether the converged occupation is the aufbau state of the final Fock
/// matrix by construction: false under MOM, Fermi smearing, `fractional_occ`
/// and `irrep_nelec`, where `ConvergenceReport::one_step_energy_drop` is `None`.
/// The per-spin `irrep_nelec` of `solve_uhf_symmetric` is not in the config:
/// `UhfInputs::aufbau_by_design` adds it.
pub(crate) fn aufbau_by_design(config: &RhfConfig) -> bool {
    !config.mom_enabled()
        && !config.smearing_sigma.is_some_and(|s| s > 0.0)
        && !config.fractional_occ
        && config.irrep_nelec.is_none()
}

/// Lower limit of the orbital-gradient veto bound: ROHF F6's
/// `ACCEPT_MAX_ORBITAL_GRADIENT`, so the three solvers refuse the same states.
pub(crate) const VETO_MIN_ORBITAL_GRADIENT: f64 =
    crate::rohf_occupation::ACCEPT_MAX_ORBITAL_GRADIENT;

/// The orbital-gradient veto bound for a given `density_conv`:
/// `max(sqrt(density_conv), 1e-3)`.
pub(crate) fn gradient_veto_bound(density_conv: f64) -> f64 {
    density_conv.sqrt().max(VETO_MIN_ORBITAL_GRADIENT)
}

/// Max |Xᵀ G X|: an AO commutator `G = FDS − SDF` expressed in the kept
/// orthonormal basis of the canonical orthogonalizer `X` (n × m).
///
/// This, not the AO max-norm, is the orbital gradient the SCF can drive to
/// zero. When the lindep filter drops near-null overlap modes, the AO
/// commutator keeps a residual in the dropped subspace that no rotation of the
/// kept orbitals can remove. MEASURED on water/aug-cc-pVTZ with
/// `FERRIC_LINDEP_THRESH=1e-3`: AO `err_max` parks at 2.54e-4 at the converged
/// state (origin/main exits in 14 iterations at `density_conv` 1e-8), and
/// Na4/aug-cc-pVTZ parks at ~3e-5.
pub(crate) fn orthogonal_gradient_max(x: &Array2<f64>, g: &Array2<f64>) -> f64 {
    x.t()
        .dot(g)
        .dot(x)
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
}

/// Orbital-gradient veto on a ΔP/ΔE-accepted exit, shared by the RHF and UHF
/// loops — the closed/unrestricted counterpart of the ROHF gradient guard
/// (`rohf_occupation`, defect F6).
///
/// [`scf_converged`] reads ΔP and ΔE only. A DIIS extrapolation that stagnates
/// (ill-conditioned subspace) can reproduce the same density and energy on
/// every step without that density being a stationary point. MEASURED on OH
/// UKS-LDA/STO-3G: DIIS jumped to a non-aufbau state at −73.4899520144 with
/// `err_max` 0.136, the next extrapolation gave it ~0 weight, D froze, and the
/// ΔP gate accepted it, 0.586 Ha above the stationary ground state. Stretched
/// H2 RHF stagnates the same way at 0.096–0.156.
///
/// An exit is refused when the orbital gradient in the kept orthonormal basis
/// ([`orthogonal_gradient_max`]) exceeds [`gradient_veto_bound`]. The gradient
/// is evaluated only when the gate has accepted (`orbital_gradient` is lazy),
/// so an iteration that does not exit pays nothing and is bit-identical.
/// On a veto the caller clears its DIIS history (the next step is a fresh Fock
/// diagonalization) and continues; the refusal is counted in the convergence
/// report and a one-time notice is printed.
#[derive(Debug, Default)]
pub(crate) struct GradientVeto {
    warned: bool,
    record: Option<crate::result::GradientVetoes>,
}

impl GradientVeto {
    /// Returns the exit to take and whether the veto fired. `report` (this
    /// iteration's, already built) gets the updated record.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply(
        &mut self,
        conv_exit: Option<ScfExit>,
        orbital_gradient: impl FnOnce() -> f64,
        iter: usize,
        density_conv: f64,
        label: &str,
        announce: bool,
        report: &mut Option<crate::result::ConvergenceReport>,
    ) -> (Option<ScfExit>, bool) {
        if conv_exit != Some(ScfExit::Converged) {
            return (conv_exit, false);
        }
        let bound = gradient_veto_bound(density_conv);
        let g = orbital_gradient();
        if g <= bound {
            return (conv_exit, false);
        }
        let count = self.record.map_or(0, |r| r.count) + 1;
        self.record = Some(crate::result::GradientVetoes {
            count,
            last_iteration: iter,
            last_orbital_gradient: g,
            bound,
        });
        if let Some(rep) = report.as_mut() {
            rep.gradient_vetoes = self.record;
        }
        if announce && !self.warned {
            eprintln!(
                "{label}: density and energy have stopped changing at iteration {iter} but the \
                 orbital gradient is {g:.3e} (> {bound:.1e}) — not a stationary point \
                 (stagnated extrapolation). Clearing DIIS and continuing."
            );
            self.warned = true;
        }
        if scf_trace() {
            eprintln!("{label} iter={iter}: gradient veto #{count}, |g|={g:.3e} > {bound:.1e}");
        }
        (None, true)
    }

    /// The running record, for the next iteration's report.
    pub(crate) fn record(&self) -> Option<crate::result::GradientVetoes> {
        self.record
    }
}

#[cfg(test)]
std::thread_local! {
    /// Every `(drop, tol)` that [`AufbauVeto::apply`] compared on this thread.
    pub(super) static AUFBAU_CHECKS: std::cell::RefCell<Vec<(f64, f64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Non-aufbau veto on an accepted exit, shared by the RHF and UHF loops, and
/// the density-averaging step that leaves the state it refused.
///
/// [`GradientVeto`] cannot see a state whose orbital gradient is zero but whose
/// occupied orbitals are not the lowest of its own Fock matrix. MEASURED on
/// H2/STO-3G at 8-12 Angstrom: with both electrons on atom A, `F` puts atom B's
/// orbital lowest by ~0.7 Ha, and the overlap is too small for a gradient. Each
/// aufbau step moves the pair to the other atom (`dp_max` = 2); every DIIS entry
/// has a zero error, so the extrapolation is singular, freezes on one end and
/// the ΔP gate accepts it, 0.35 Ha above the symmetric solution.
///
/// The test is the first-order energy change of one aufbau step
/// ([`crate::result::roothaan_model_drop`]) against
/// [`crate::result::stationarity_tol`] plus
/// `crate::result::roothaan_drop_rounding`, the same pair the exit warning uses.
/// It costs one diagonalization per spin and runs only when the gate has
/// accepted; an exit that passes is bit-identical to one without the veto.
///
/// On a refusal the next density is the average of the current one and its
/// aufbau successor, the two ends of the flip. The model drop is the slope of
/// the energy along that line, so it leaves downhill. DIIS restarts on both
/// sides of the averaged density, whose Fock matrix belongs to neither end.
#[derive(Debug, Default)]
pub(crate) struct AufbauVeto {
    record: Option<crate::result::NonAufbauRefusals>,
    stage: AveragingStage,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum AveragingStage {
    /// No refusal pending: every step is the ordinary one.
    #[default]
    Idle,
    /// The next orbital update averages the densities.
    Average,
    /// The current density is the average; its Fock matrix starts a new history.
    LeaveAverage,
    /// The first aufbau density after it; the averaged entry is dropped.
    DropAverage,
}

impl AufbauVeto {
    /// Returns the exit to take. `drop_and_tol` is evaluated only on an
    /// accepted exit. `report` (this iteration's, already built) gets the
    /// updated record of a refusal.
    pub(crate) fn apply(
        &mut self,
        conv_exit: Option<ScfExit>,
        drop_and_tol: impl FnOnce() -> Result<(f64, f64), FerricError>,
        iter: usize,
        label: &str,
        announce: bool,
        report: &mut Option<crate::result::ConvergenceReport>,
    ) -> Result<Option<ScfExit>, FerricError> {
        if conv_exit != Some(ScfExit::Converged) {
            return Ok(conv_exit);
        }
        let (drop, tol) = drop_and_tol()?;
        #[cfg(test)]
        AUFBAU_CHECKS.with(|c| c.borrow_mut().push((drop, tol)));
        // Written so that a NaN drop is not a refusal: it is the energy gate's.
        if !(drop < -tol) {
            return Ok(conv_exit);
        }
        let count = self.record.map_or(0, |r| r.count) + 1;
        self.record = Some(crate::result::NonAufbauRefusals {
            count,
            last_iteration: iter,
            last_energy_drop: drop,
            tol,
        });
        if let Some(rep) = report.as_mut() {
            rep.non_aufbau_refusals = self.record;
        }
        self.stage = AveragingStage::Average;
        if announce && count == 1 {
            eprintln!(
                "{label}: density and energy have stopped changing at iteration {iter} but the \
                 occupied orbitals are not the lowest ones (filling those lowers the energy by \
                 {:.3e} Ha to first order) — not accepted as converged. Averaging the two \
                 densities and continuing.",
                -drop
            );
        }
        if scf_trace() {
            eprintln!(
                "{label} iter={iter}: non-aufbau veto #{count}, drop={drop:.3e} (tol {tol:.1e})"
            );
        }
        Ok(None)
    }

    /// Whether this iteration's orbital update must be the plain DIIS-loop step
    /// (no second-order step, no level shift): the averaging step itself, or
    /// the one that starts from the averaged, non-idempotent density.
    fn plain_step(&self) -> bool {
        matches!(
            self.stage,
            AveragingStage::Average | AveragingStage::LeaveAverage
        )
    }

    /// The running record, for the next iteration's report.
    pub(crate) fn record(&self) -> Option<crate::result::NonAufbauRefusals> {
        self.record
    }

    /// Whether the loop skips the second-order step this iteration (see
    /// `plain_step`). Skipping it is a hand-off to DIIS, so a TRAH step still
    /// waiting for its ρ is dropped with its undo state, as at any other
    /// hand-off ([`crate::driver::TrahLoop::arm`]): the averaged density is
    /// not the point that step led to, and its energy must not score it.
    pub(crate) fn skip_second_order<U>(&self, trah: &mut crate::driver::TrahLoop<U>) -> bool {
        let plain = self.plain_step();
        if plain {
            trah.arm(false);
        }
        plain
    }

    /// Advance to the next stage at an orbital update, calling `reset_diis`
    /// where the stage asks for it. Returns `(plain_step(), average the densities)`.
    pub(crate) fn begin_step(&mut self, reset_diis: impl FnOnce()) -> (bool, bool) {
        let plain = self.plain_step();
        let (next, restart, average) = match self.stage {
            AveragingStage::Idle => (AveragingStage::Idle, false, false),
            AveragingStage::Average => (AveragingStage::LeaveAverage, true, true),
            AveragingStage::LeaveAverage => (AveragingStage::DropAverage, true, false),
            AveragingStage::DropAverage => (AveragingStage::Idle, true, false),
        };
        self.stage = next;
        if restart {
            reset_diis();
        }
        (plain, average)
    }
}

/// RHF form of [`GradientVeto::apply`]: the gradient is `Xᵀ(FDS−SDF)X`, and a
/// veto clears the DIIS history. Applied under every DIIS flavour: under
/// ADIIS/EDIIS `veto_stalled_energy_diis` runs first, and its bound
/// (`diis_switch_thresh`, default 0.1) is looser than this one.
#[allow(clippy::too_many_arguments)]
pub(super) fn veto_nonstationary_rhf_exit(
    veto: &mut GradientVeto,
    conv_exit: Option<ScfExit>,
    diis: &mut DiisDriver,
    x: &Array2<f64>,
    err: &Array2<f64>,
    iter: usize,
    density_conv: f64,
    announce: bool,
    report: &mut Option<crate::result::ConvergenceReport>,
) -> Option<ScfExit> {
    let (exit, vetoed) = veto.apply(
        conv_exit,
        || orthogonal_gradient_max(x, err),
        iter,
        density_conv,
        "RHF",
        announce,
        report,
    );
    if vetoed {
        diis.reset();
    }
    exit
}

/// Record a fired veto: the visible notice, the trace line, the once-set
/// fallback state and the already-built report for this iteration.
pub(super) fn note_diis_fallback(
    fallback: Option<crate::result::DiisFallback>,
    iter: usize,
    is_root: bool,
    state: &mut Option<crate::result::DiisFallback>,
    last_report: &mut Option<crate::result::ConvergenceReport>,
) {
    let Some(fb) = fallback else { return };
    if scf_trace() {
        eprintln!("SCF iter={iter}: energy-DIIS veto (#422): {fb:?}");
    }
    announce_diis_fallback(&fb, is_root);
    *state = Some(fb);
    if let Some(rep) = last_report.as_mut() {
        rep.diis_fallback = *state;
    }
}

/// The one-time visible notice (stderr, and a run-log record) that the energy
/// variant of DIIS was abandoned. Rank 0 only.
fn announce_diis_fallback(fb: &crate::result::DiisFallback, is_root: bool) {
    if !is_root {
        return;
    }
    eprintln!(
        "warning: [scf] {} stalled: the density stopped changing at iteration {} while the \
         DIIS error was {:.2e} (>= {:.1e}); not accepted as converged, restarting on plain \
         Pulay DIIS",
        fb.flavor, fb.iteration, fb.err_max, fb.bound
    );
    if let Some(rl) = crate::runlog::log() {
        rl.note(
            "diis_fallback",
            serde_json::json!({
                "flavor": fb.flavor,
                "iteration": fb.iteration,
                "err_max": fb.err_max,
                "bound": fb.bound,
                "to": "pulay",
            }),
        );
    }
}
