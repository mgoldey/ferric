//! Numerical quadrature utilities shared across ferric crates.
//!
//! Currently provides:
//! - [`minimax`] — minimax-Laplace quadrature for `1/x` on `[1, R]`, used by both
//!   Laplace-MP2 (in `ferric-mp2`) and Laplace-separable χ₀ for PDEP-RPA
//!   (in `ferric-rpa`).
//! - [`elliptic`]: the imaginary-frequency rule of the RPA energies, built on
//!   a known range of excitation energies, with a closed-form error bound.
//! - [`lebedev`] — Lebedev angular grids (re-exported by `ferric_dft::lebedev`).
//!
//! The range-free imaginary-frequency grids (Gauss-Legendre, MiniMax,
//! Chebyshev-Tan) live in `ferric_rpa::quadrature`, not in this crate.
//!
//! The minimax points/weights are extracted from the literature tables of
//! Takatsuka, Ten-no, Hackbusch (JCP 129, 044112, 2008) via the Helmich-Paris
//! `laplace-minimax` library.

// Reference quadrature tables are transcribed at full source precision on
// purpose; trimming to f64's last digit is lossy churn. Index loops over
// node/weight arrays read clearer with explicit indices.
#![allow(clippy::excessive_precision)]
#![allow(clippy::needless_range_loop)]

/// Elliptic midpoint rule on `[0, ∞)` for Lorentzians with poles in a known interval.
pub mod elliptic;

/// Minimax-Laplace quadrature for `1/x` on `[1, R]` (Takatsuka/Ten-no/Hackbusch tables).
pub mod minimax;

// Documented by its own inner `//!` docs, whose intra-doc links resolve in
// the module's scope only when no outer doc comment is attached here.
pub mod lebedev;

pub use elliptic::EllipticRule;
pub use minimax::{select_minimax_points, LaplaceQuadrature};
