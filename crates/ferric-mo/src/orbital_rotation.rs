//! The orbital rotation of the orbital-optimized MP2 drivers (`oo_rimp2`,
//! `u_oo_rimp2`) and the Boys Newton steps: the shared Cayley transform.
//!
//! ```text
//!   U(κ) = (I − κ/2)⁻¹ (I + κ/2) ≈ exp(κ)   (for antisymmetric κ)
//! ```
//!
//! The sign conventions that go with it are `g = +∂E/∂κ` and the descent step
//! `κ = −g/(gap + μ)`. The first-order rotation of the coefficients is
//! `C_new = C·U ≈ C·(I + κ)`, so moving κ opposite to the gradient of E
//! decreases E.
//!
//! The closed-shell driver once used the reversed form
//! `(I + κ/2)⁻¹(I − κ/2) = U(κ)ᵀ` with the opposite gradient sign. Its gradient
//! now adds the `+4·F_ai` Brillouin term and the `+2·resp` MP2 response,
//! `g = 4·F_ai + 2·resp`, as the unrestricted one does.

pub use ferric_core::orbital_rotation::cayley_rotation;
