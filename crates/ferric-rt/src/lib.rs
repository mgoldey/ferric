//! Real-time electronic dynamics with fixed nuclei: closed-shell RT-TDHF and
//! RT-TDDFT (LDA, GGA, global hybrids) in a Gaussian basis.
//!
//! `i dC/dt = F[D(t), t] C` is integrated by the second-order Magnus method with
//! a self-consistent midpoint ([`Propagator`]). The propagator knows the physics
//! only through the [`Hamiltonian`] trait; [`MeanField`] is its one
//! implementation. [`run_rt`] is the entry point.
//!
//! Derivation: `book/src/19-tddft/09-real-time.md`; proof:
//! `scripts/rt_tddft_sympy.py`.

mod certificate;
mod cubes;
mod field;
mod hamiltonian;
mod propagate;
mod run;
mod spectrum;

pub use certificate::rt_certificate;
pub use cubes::DensityCubes;
pub use field::{ExternalField, Pulse, PulseSettings, DEFAULT_KICK_STRENGTH};
pub use hamiltonian::{check_functional, Evaluation, Hamiltonian, MeanField};
pub use propagate::{propagator_apply, Propagator, Step};
pub use run::{run_rt, run_rt_with_cubes, RtConfig, RtResult, RtSystem};
pub use spectrum::{
    check_spectrum_settings, default_damping, kick_spectrum, spectrum_peaks, uniform_omegas,
    SpectrumPoint, DEFAULT_N_OMEGA, DEFAULT_OMEGA_MAX,
};
