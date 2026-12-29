#![allow(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]
//! Numerical quadrature utilities shared across ferric crates.
//!
//! Currently provides:
//! - [`minimax`] — minimax-Laplace quadrature for `1/x` on `[1, R]`, used by both
//!   Laplace-MP2 (in `ferric-mp2`) and Laplace-separable χ₀ for PDEP-RPA
//!   (in `ferric-rpa`).
//! - [`elliptic`]: the imaginary-frequency rule of the RPA energies, built on
//!   a known range of excitation energies, with a closed-form error bound.
//! - [`mod@gauss_legendre`]: the Gauss-Legendre rule on `[−1, 1]` and `[0, 1]`.
//! - [`frequency`]: imaginary-frequency grids that need no energies: mapped
//!   Gauss-Legendre and Chebyshev-Tan.
//! - [`lebedev`] — Lebedev angular grids (re-exported by `ferric_dft::lebedev`).
//!
//! `ferric_rpa::quadrature` chooses among the frequency rules for a reference.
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

// Documented by their own inner docs.
pub mod frequency;
pub mod gauss_legendre;

/// Minimax-Laplace quadrature for `1/x` on `[1, R]` (Takatsuka/Ten-no/Hackbusch tables).
pub mod minimax;

// Documented by its own inner `//!` docs, whose intra-doc links resolve in
// the module's scope only when no outer doc comment is attached here.
pub mod lebedev;

pub use elliptic::EllipticRule;
pub use gauss_legendre::{gauss_legendre, gauss_legendre_unit};
pub use minimax::{select_minimax_points, LaplaceQuadrature};
