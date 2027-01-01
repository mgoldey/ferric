//! The density threshold the exit gate of the three SCF solvers applies.
//!
//! The reference SCF of a correlated energy aims at
//! [`CORRELATED_REFERENCE_DENSITY_CONV`]. A user who did not name that
//! threshold must not lose the calculation to it: an SCF that spends all its
//! iterations (or stalls) with the density already below the plain SCF default
//! [`DEFAULT_SCF_DENSITY_CONV`] and the energy criterion met is accepted. It
//! prints a warning with the value it reached, and the certificate records it.
//! With a named threshold, missing it is an error.
//!
//! [`RhfConfig::density_conv_fallback`] carries the rule: `Some` only where
//! the threshold is a correlated default, cleared by every path that names one.

use crate::options::{CORRELATED_REFERENCE_DENSITY_CONV, DEFAULT_SCF_DENSITY_CONV};
use crate::result::{ConvergenceReport, ScfResult};
use crate::rhf::{ConvergenceSignals, RhfConfig};

impl RhfConfig {
    /// The default density threshold of a correlated reference, with its
    /// fallback.
    pub fn set_correlated_density_conv(&mut self) {
        self.density_conv = CORRELATED_REFERENCE_DENSITY_CONV;
        self.density_conv_fallback = Some(DEFAULT_SCF_DENSITY_CONV);
    }

    /// `named`, or the default of [`Self::set_correlated_density_conv`].
    pub fn set_reference_density_conv(&mut self, named: Option<f64>) {
        match named {
            Some(thresh) => self.set_density_conv(thresh),
            None => self.set_correlated_density_conv(),
        }
    }

    /// [`Self::set_density_conv`] when the caller names one; else no change.
    pub fn override_density_conv(&mut self, named: Option<f64>) {
        if let Some(thresh) = named {
            self.set_density_conv(thresh);
        }
    }

    /// A density threshold the caller names: missing it is an error.
    pub fn set_density_conv(&mut self, thresh: f64) {
        self.density_conv = thresh;
        self.density_conv_fallback = None;
    }
}

/// The threshold the gate applies; `last`: the solve ends with this iteration
/// if the gate does not accept it.
pub(crate) fn in_force(config: &RhfConfig, last: bool) -> f64 {
    match config.density_conv_fallback {
        Some(f) if last => f.max(config.density_conv),
        _ => config.density_conv,
    }
}

/// Does this iteration meet the fallback threshold of an unnamed
/// `density_conv`? `false` without a fallback.
pub(crate) fn fallback_met(config: &RhfConfig, sig: ConvergenceSignals) -> bool {
    config.density_conv_fallback.is_some_and(|f| {
        crate::rhf::scf_converged(sig, config.energy_conv, f, config.density_max_conv).is_some()
    })
}

/// After a converged exit: when only the fallback threshold accepted it, put
/// that threshold in `report` and print the warning. An exit on another ground
/// (the UHF degenerate swap, accepted on its gradient) is above both
/// thresholds and is left alone.
pub(crate) fn note_accepted(
    config: &RhfConfig,
    report: Option<&mut ConvergenceReport>,
    announce: bool,
) {
    let Some(f) = config.density_conv_fallback else {
        return;
    };
    let only_fallback = config.density_conv..f;
    let Some(r) = report.filter(|r| only_fallback.contains(&r.dp_rms)) else {
        return;
    };
    r.density_conv = f;
    if announce {
        eprintln!(
            "warning: the reference SCF ended at iteration {} with an RMS density change of \
             {:.1e}, above the default {:e} for a correlated calculation but below {:e}. The \
             calculation goes on with these orbitals. Raise the SCF max_iter to converge \
             further; name density_conv to make a missed threshold an error.",
            r.iteration, r.dp_rms, config.density_conv, r.density_conv
        );
    }
}

/// [`note_accepted`] for ROHF, whose results carry a report only then.
pub(crate) fn rohf_report(
    config: &RhfConfig,
    iteration: usize,
    sig: ConvergenceSignals,
    err_max: f64,
    announce: bool,
) -> Option<ConvergenceReport> {
    let mut report = ConvergenceReport {
        iteration,
        de: sig.de,
        dp_rms: sig.dp_rms,
        dp_max: sig.dp_max,
        err_max,
        energy_conv: config.energy_conv,
        density_conv: config.density_conv,
        density_max_conv: config.density_max_conv,
        de_noise_floor: None,
        diis_fallback: None,
        gradient_vetoes: None,
        non_aufbau_refusals: None,
        one_step_energy_drop: None,
    };
    note_accepted(config, Some(&mut report), announce);
    (report.density_conv > config.density_conv).then_some(report)
}

/// The report of a converged `result` that met only the fallback threshold of
/// `config`.
pub fn accepted_at_fallback(result: &ScfResult, config: &RhfConfig) -> Option<ConvergenceReport> {
    result
        .convergence
        .filter(|r| result.converged && r.density_conv > config.density_conv)
}

/// `density_conv` as a reference file records it for `result`: the threshold
/// it met, so a later run continues the SCF instead of reading it as tighter
/// than it is.
pub fn met_by(result: &ScfResult, config: &RhfConfig) -> f64 {
    accepted_at_fallback(result, config).map_or(config.density_conv, |r| r.density_conv)
}
