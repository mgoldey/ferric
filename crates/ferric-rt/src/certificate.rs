//! The certificate of a real-time run, shared by the CLI and the Python binding.

use crate::RtConfig;
use ferric_core::certificate::Certificate;

/// The grade of `rt-tddft` folded with the converged `reference`, and what the
/// propagation approximates: the integrator and its step.
pub fn rt_certificate(reference: &Certificate, rt: &RtConfig) -> Certificate {
    Certificate::for_post_scf("rt-tddft", reference)
        .with_approximation(
            "integrator",
            "second-order Magnus, self-consistent midpoint",
        )
        .with_approximation(
            "time-step",
            format!("dt = {} au, {} steps", rt.dt, rt.n_steps),
        )
        .with_approximation("exchange", "exact four-centre J and K")
}
