//! Periodic effective core potentials (stage 2 "periodic ECP"; the Rust port
//! of `reference/pbc/pbc_ecp.py`, FINDINGS "Iteration 14").
//!
//! A periodic ECP is two things and only two:
//!
//! 1. **Z_eff wherever a nucleus is a Coulomb source.** [`Cell::nuclear_charges`]
//!    already returns `Atom::effective_z` (`Z − n_core_ecp`), so the Ewald
//!    `E_nn`, the SR/LR nuclear attraction and the structure factors follow
//!    `Molecule::apply_ecp` — PROVIDED the cell's molecule went through it.
//!    That call is the single point of failure and a bare Z is INVISIBLE to
//!    the k-mesh ≡ supercell anchor (both sides carry the same wrong charge;
//!    measured in the prototype), so [`check_ecp_applied`] is a hard,
//!    typed guard that `periodic_hcore` / `periodic_hcore_kpts` run first.
//! 2. **A short-range Bloch sum of ordinary molecular ECP integrals:**
//!
//! ```text
//! V_L[m, n] = Σ_{C, M} ⟨φ_m(r) | U_C(r − R_C − M) | φ_n(r − L)⟩
//! V_ECP(k)  = Σ_L e^{ik·L} V_L          (Gamma: Σ_L V_L)
//! ```
//!
//! over orbital images `L` and ECP-centre images `M`. Every radial term of
//! `U_C` is a Gaussian `r^{n−2} e^{−ζ r²}`, so nothing touches G = 0 or
//! the Madelung constant.
//!
//! # Kernel
//!
//! One `ferric_integrals::ecp::ecp_block_spherical` call per orbital image `L`
//! (the per-shell-pair kernel: ferric's quadrature by default, or libecpint's
//! `ECPIntegral::compute_shell_pair` behind `shim/ecp_shim.cc` when
//! `FERRIC_ECP_BACKEND=libecpint`): bra =
//! the home shells, ket = the home shells translated by `L`, ECP centres =
//! the images `R_C + M` that survive the screen for at least one shell pair,
//! and a per-(bra shell, ket shell, centre) mask carrying the screen. No
//! 4× "square supermolecule" waste and no C++-side screening: the
//! truncation below is the only one, and it is reported.
//!
//! # Screening (all derived from `precision`)
//!
//! For a triple (shell a at A, shell b at B + L, centre u at C + M; `R_A =
//! |A − C − M|`, `R_B = |B + L − C − M|`) every element of the block obeys
//! the RIGOROUS bound (FINDINGS "ECP screen: the antipodal triple")
//!
//! ```text
//! |⟨a|U_u|b⟩| <= P_a P_b Σ_k w_k √(π/p_k) e^{−K_k}
//! K_k = (α'β'(R_A − R_B)² + α'ζ'_k R_A² + β'ζ'_k R_B²) / p_k,  p_k = α' + β' + ζ'_k
//! keep the triple iff that bound >= precision
//! ```
//!
//! Derivation: in polar coordinates about the ECP centre every term,
//! semi-local `d r^{n−2} e^{−ζr²} Σ_m |lm⟩⟨lm|` AND local, is `∫ r^n e^{−ζr²}
//! (angular part) dr`; the angular part is bounded by `4π sup_Ω|φ_a(rΩ)|
//! sup_Ω|φ_b(rΩ)|` (Cauchy–Schwarz over `m` plus Bessel's inequality for the
//! projector; the plain sphere integral for the local term). On the sphere
//! `|rΩ − A| >= |r − R_A|`, and a libcint-normalised pure shell is at most
//! `κ_l Σ_i |c_i N_i| s^l e^{−α_i s²}` with `κ_l = √((2l+1)/4π)` (addition
//! theorem). Polynomials are absorbed as `s^l e^{−εαs²} <= (l/(2eεα))^{l/2}`
//! (`ε` = [`ECP_POLY_EPS`], applied only when `l > 0` resp. `n > 0`), leaving
//! a 1-D Gaussian in `r` whose integral over `r >= 0` is `<= e^{−K} √(π/p)`.
//! So `P = κ_l Σ_i |c_i N_i| Q_l(α_i)`, `α' = (1 − ε)α_min` (`α_min` for
//! `l = 0`), `w_k = 4π |d_k| Q_{n_k}(ζ_k)`, `ζ'_k` likewise. `K` is
//! increasing in every exponent, so the most diffuse primitive is
//! conservative.
//!
//! What the bound deliberately does NOT contain is `|A − B − L|`: after the
//! projector, the bra and ket only meet through the radius `r`, so a triple
//! with `A` and `B + L` on OPPOSITE sides of the centre (`R_A = R_B`,
//! `|A − B − L| = 2R`) decays like `e^{−K}`, not like the pair product
//! `e^{−μ(α,β)|A−B−L|²}`. The former screen used that pair term and dropped
//! exactly these antipodal triples (HI/LANL2DZ: exact 6.9e-10 vs its implied
//! 8e-13 — the 1.4e-9 precision floor).
//!
//! The bound is a SYMMETRIC function of `(R_A, R_B)`, so the transposed
//! triple (b at B, a at A − L, centre at C + M − L) is kept exactly when the
//! triple is: `V_{−L} = V_Lᵀ` holds by construction, and the residual
//! ([`PeriodicEcpImages::asymmetry`]) is reported. Since `K >= μ(α',ζ')R_A²`
//! (drop the `β'` term), the global radii `r_ecp = √(X_max/μ(α'_min,
//! ζ'_min))`, `X_max = ln(max_ab P_a P_b · max_u Σ_k w_k √(π/ζ'_k) /
//! precision)`, and `r_pair = 2 r_ecp` (both orbitals within `r_ecp` of one
//! centre) only enumerate candidates; per triple a one-exponential
//! pre-test (`ζ'_min`, `√(π/ζ'_k)`) runs before the term sum.
//!
//! The optional caps ([`PeriodicEcpConfig::ecp_radius_cap`],
//! [`PeriodicEcpConfig::pair_radius_cap`]) truncate the SAME symmetric
//! distances (`|A − C − M|`, `|B + L − C − M|` resp. `|A − B − L|`), so a
//! capped sum is a partial sum of the same numbers — the convergence study
//! of `tests/pbc_ecp.rs` (prototype: Gaussian decay, 8.8e-11 at 16 Bohr on
//! HI/LANL2DZ, not a plateau).
//!
//! # Memory
//!
//! The per-image blocks, the translation lists and the centre list are
//! reserved on the [`crate::budget`] ledger BEFORE they are allocated. The
//! blocks are reserved for the images the screen KEEPS (`n_kept × n² × 8`
//! bytes), counted by a screen-only pass first, not for every candidate
//! within `r_pair` (HI/LANL2DZ: `r_pair` 45.2 Bohr, 1685 candidate `L`; a
//! candidate-sized reservation refused runs whose stored blocks fit). The
//! force streams its images (`crate::ordered`) and stores no blocks.
//!
//! # Scope
//!
//! Scalar (spin-free) ECPs: energies (Gamma and k), the Gamma force term
//! ([`periodic_ecp_gradient`], FINDINGS "Iteration 22"; added to every Gamma
//! force by `crate::grad`), the Gamma strain term ([`periodic_ecp_strain`],
//! `crate::stress`) and both at k-points (`crate::kgrad`, `crate::kstress`,
//! module doc "k-points"). Ghost atoms carry no ECP (no nucleus), matching
//! the molecular `ecp_inputs_with_atoms`.
//!
//! # k-points (forces and stress)
//!
//! The k-point operator is the same image sum with a Bloch phase per orbital
//! image, `V_ECP(k) = ½(X + X^H)`, `X(k) = Σ_L e^{ik·L} V_L`, and the energy
//! is `E = (1/N_k) Σ_k tr[D(k) V_ECP(k)] = Σ_L Σ_μν W_L[μ,ν] V_L[μ,ν]` with
//! the REAL image weight
//!
//! ```text
//! W_L[μ, ν] = Re (1/N_k) Σ_k e^{ik·L} D(k)[ν, μ]          (Hermitian D, Hermitised V)
//! ```
//!
//! (`Re` because `tr[D ½(X + X^H)] = Re tr[D X]` for Hermitian `D`; it is the
//! SR attraction walk's weight `w_d[residue(L)]`, [`crate::kgrad`]). The
//! lattice-summed matrix therefore differentiates exactly as at Gamma, with
//! the density `D` replaced by an image-dependent `W_L`:
//!
//! * Forces: the Gamma triple derivatives (bra, ket image, ECP-centre image
//!   `−(bra + ket)`) contracted with `W_L` per orbital image `L`. The phases
//!   do not depend on the atoms, so no phase derivative appears.
//! * Stress: the same per-triple derivatives times the relative vectors
//!   (`∂_A (A − X) + ∂_{B′} (B′ − X)`), contracted with `W_L`. A k-point is
//!   held at fixed fractional coordinates, so `e^{ik·L}` (a function of the
//!   integer lattice coordinates of `L`) is strain-invariant and so is `W_L`:
//!   there is no k-strain term.
//! * The image sets are FROZEN integer indices exactly as at Gamma: one
//!   `EcpPlan` (orbital images `L`, ECP-centre images `M`, the screen) is
//!   shared by the energy, the force and the strain, and the plan is built
//!   from the unstrained cell. `L` enters `W_L` only through its residue
//!   modulo the mesh (`W_{L + M·T} = W_L` for a supercell translation `T`),
//!   so a capped or enlarged image list changes nothing but which `L`
//!   participate. The derivative keeps the energy's kept triples (`n_triples`
//!   is cross-checked against `PeriodicHcoreK::n_ecp_triples`).
//! * `W_{−L} = W_Lᵀ` and `V_{−L} = V_Lᵀ`, so the un-symmetrised sum and the
//!   Hermitised energy have the same derivative: for Hermitian `D` the
//!   Hermitisation drops out of `Re tr[D X]` exactly.
//!
//! # Forces
//!
//! Each kept triple `⟨μ_0|U_C(r − R_C − M)|ν_L⟩` depends on three centres
//! that all move with their atoms, in every image: the bra `R_A`, the ket
//! image `R_B + L` and the ECP image `R_C + M`. The force differentiates
//! exactly the energy's triples (one shared `EcpPlan` screen, the
//! "frozen image set" of the prototype), with the centre derivative
//! `−(∂_bra + ∂_ket)` per triple (translation invariance). The kernel is
//! `ferric_integrals::ecp::ecp_block_deriv_spherical` (quadrature by default;
//! with `FERRIC_ECP_BACKEND=libecpint`, libecpint's raised/lowered
//! VALUE-integral shell derivative). The libecpint path gives true partials
//! also for a shell on its own ECP centre, where libecpint's
//! `compute_shell_pair_derivative` would report `A = −B, C = 0`. Do not pin to PySCF 2.13's `ECPscalar_ipnuc`
//! (1.1e-7 off on off-centre elements) or `pbc.gto.ecp.ecp_int` (FINDINGS
//! Iterations 14 and 22).

use crate::budget::{bytes_of, Ledger};
use crate::kpts::{lattice_coords, KPointMesh};
use crate::lattice::Cell;
use crate::ordered::{ordered_units, window_budget, Stored};
use ferric_core::basis::BasisSet;
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::ecp::{
    ecp_block_deriv_spherical, ecp_block_spherical, gto_norm, EcpCenter, EcpGaussianShell,
};
use ndarray::Array2;
use num_complex::Complex64;
use std::collections::HashMap;
use std::fmt;

/// Default truncation target of the ECP lattice sum (Hartree: a triple is
/// dropped when its rigorous bound, module doc "Screening", is below it) —
/// `periodic_hcore`'s default.
pub const DEFAULT_ECP_PRECISION: f64 = 1e-14;

/// Share `ε` of a Gaussian's exponent spent on absorbing its polynomial
/// (`s^l e^{−εαs²} <= (l/(2eεα))^{l/2}`) in the screen's bound (module doc).
pub const ECP_POLY_EPS: f64 = 0.1;

/// Typed failure of the periodic-ECP consistency guard ([`check_ecp_applied`]).
#[derive(Debug, Clone, PartialEq)]
pub enum PeriodicEcpError {
    /// The basis carries an ECP for this atom's element but the atom's
    /// `n_core_ecp` does not match it: the molecule was not passed through
    /// `Molecule::apply_ecp(bs)` (bare Z in every Coulomb source — a charged
    /// cell for the electrons, and invisible to the k-mesh anchor).
    EcpNotApplied {
        /// Atom index in the cell's molecule.
        atom: usize,
        /// Atomic number.
        z: i32,
        /// `n_core` of the basis's ECP for this element.
        expected_n_core: i32,
        /// The atom's `n_core_ecp`.
        found_n_core: i32,
    },
    /// The atom carries `n_core_ecp != 0` but the basis has no ECP for its
    /// element (`apply_ecp` run with a DIFFERENT basis): Z_eff without the
    /// potential that justifies it.
    StaleEcpCore {
        /// Atom index in the cell's molecule.
        atom: usize,
        /// Atomic number.
        z: i32,
        /// The atom's `n_core_ecp`.
        found_n_core: i32,
    },
    /// A shell whose spherical dimension the ECP kernel cannot match to the
    /// `PreparedBasis` (Cartesian `l >= 2`: the kernel returns `2l+1`
    /// functions per shell, libint2 `(l+1)(l+2)/2`).
    UnsupportedShell {
        /// Shell index (PreparedBasis order).
        shell: usize,
        /// Angular momentum.
        l: i32,
        /// Functions the PreparedBasis has for it.
        prep_dim: usize,
    },
}

impl fmt::Display for PeriodicEcpError {
    /// Human-readable message naming the offending atom and the `apply_ecp` remedy.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EcpNotApplied {
                atom,
                z,
                expected_n_core,
                found_n_core,
            } => write!(
                f,
                "periodic ECP: atom {atom} (Z = {z}) has n_core_ecp = {found_n_core} but the basis \
                 carries an ECP with n_core = {expected_n_core}; call Molecule::apply_ecp(&bs) \
                 before building the Cell (a bare Z charges the cell and the k-mesh anchor cannot \
                 see it)"
            ),
            Self::StaleEcpCore {
                atom,
                z,
                found_n_core,
            } => write!(
                f,
                "periodic ECP: atom {atom} (Z = {z}) has n_core_ecp = {found_n_core} but the basis \
                 carries no ECP for Z = {z}; apply_ecp was run with a different basis"
            ),
            Self::UnsupportedShell { shell, l, prep_dim } => write!(
                f,
                "periodic ECP: shell {shell} (l = {l}) has {prep_dim} functions in the \
                 PreparedBasis but the ECP kernel returns {} (Cartesian l >= 2 is unsupported)",
                2 * l + 1
            ),
        }
    }
}

impl std::error::Error for PeriodicEcpError {}

impl From<PeriodicEcpError> for FerricError {
    /// Wrap as [`FerricError::Basis`] carrying the error's message.
    fn from(e: PeriodicEcpError) -> Self {
        FerricError::Basis(e.to_string())
    }
}

/// The guard: every non-ghost atom whose element has an ECP in `bs` must carry
/// exactly that ECP's `n_core` in `n_core_ecp`, and every other non-ghost atom
/// must carry 0. Ghost atoms are skipped (their effective charge is 0
/// whatever `n_core_ecp` says). Returns the FIRST offending atom.
pub fn check_ecp_applied(cell: &Cell, bs: &BasisSet) -> Result<(), PeriodicEcpError> {
    for (atom, a) in cell.mol().atoms.iter().enumerate() {
        if a.ghost {
            continue;
        }
        match bs.ecp_for_element(a.z) {
            Some(def) if a.n_core_ecp != def.n_core => {
                return Err(PeriodicEcpError::EcpNotApplied {
                    atom,
                    z: a.z,
                    expected_n_core: def.n_core,
                    found_n_core: a.n_core_ecp,
                })
            }
            None if a.n_core_ecp != 0 => {
                return Err(PeriodicEcpError::StaleEcpCore {
                    atom,
                    z: a.z,
                    found_n_core: a.n_core_ecp,
                })
            }
            _ => {}
        }
    }
    Ok(())
}

/// Test/diagnostic image-set mutations (FINDINGS Iteration 14 `_MUTANT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcpMutation {
    /// Only `M = 0` and `L = 0`: "called the molecular ECP routine on the
    /// cell basis". Hermitian and k-independent (so an SCF still runs); the
    /// k-mesh ≡ supercell anchor sees it, the box limit does not.
    MolecularOnly,
}

/// Settings for [`periodic_ecp_images`].
#[derive(Debug, Clone, Copy)]
pub struct PeriodicEcpConfig {
    /// Truncation target in `(0, 1)` (module doc).
    pub precision: f64,
    /// Optional cap (Bohr) on `|A − C − M|` and `|B + L − C − M|` (ECP-image
    /// range), applied on top of the derived screen. `None` in production.
    pub ecp_radius_cap: Option<f64>,
    /// Optional cap (Bohr) on `|A − B − L|` (orbital-image range). `None` in
    /// production.
    pub pair_radius_cap: Option<f64>,
    /// Memory budget (bytes); `None` = ferric's unified budget.
    pub budget_bytes: Option<usize>,
    #[doc(hidden)]
    pub mutation: Option<EcpMutation>,
}

impl PeriodicEcpConfig {
    /// Production settings at the given precision (no caps, no mutation).
    pub fn with_precision(precision: f64) -> Self {
        Self {
            precision,
            ecp_radius_cap: None,
            pair_radius_cap: None,
            budget_bytes: None,
            mutation: None,
        }
    }

    /// Reject a `precision` outside `(0, 1)` and a non-finite or negative radius cap.
    fn validate(&self) -> Result<(), FerricError> {
        if !(f64::MIN_POSITIVE..1.0).contains(&self.precision) {
            return Err(FerricError::General(format!(
                "periodic ECP: precision must lie in (0, 1), got {}",
                self.precision
            )));
        }
        for (name, cap) in [
            ("ecp_radius_cap", self.ecp_radius_cap),
            ("pair_radius_cap", self.pair_radius_cap),
        ] {
            if let Some(c) = cap {
                if !(c >= 0.0) || !c.is_finite() {
                    return Err(FerricError::General(format!(
                        "periodic ECP: {name} must be finite and >= 0, got {c}"
                    )));
                }
            }
        }
        Ok(())
    }
}

impl Default for PeriodicEcpConfig {
    /// [`PeriodicEcpConfig::with_precision`] at [`DEFAULT_ECP_PRECISION`].
    fn default() -> Self {
        Self::with_precision(DEFAULT_ECP_PRECISION)
    }
}

/// Per-orbital-image ECP blocks `V_L` (module doc) and the screen's counts.
#[derive(Debug, Clone)]
pub struct PeriodicEcpImages {
    /// AO dimension `n` of every block.
    pub nbasis: usize,
    /// Orbital images `L` (Bohr) with at least one kept triple.
    pub images: Vec<[f64; 3]>,
    /// `V_L`, `(nbasis, nbasis)` in PreparedBasis AO order, same order as
    /// `images`.
    pub blocks: Vec<Array2<f64>>,
    /// Kept (shell, shell, centre-image) triples.
    pub n_triples: usize,
    /// Distinct ECP-centre images used.
    pub n_ecp_images: usize,
    /// `ferric_ecp_block` calls (one per kept `L`).
    pub n_calls: usize,
    /// Derived ECP-image radius (before caps), Bohr.
    pub r_ecp: f64,
    /// Derived orbital-image radius (before caps), Bohr.
    pub r_pair: f64,
    /// `max_L max |V_L − V_{−L}ᵀ|` (a missing `−L` counts its whole block):
    /// the lattice sum's exact Hermiticity, before any symmetrisation.
    pub asymmetry: f64,
}

impl PeriodicEcpImages {
    /// Gamma-point `V_ECP = Σ_L V_L`, symmetrised (`½(V + Vᵀ)`; the residual
    /// is [`Self::asymmetry`]-sized).
    pub fn gamma(&self) -> Array2<f64> {
        let n = self.nbasis;
        let mut v = Array2::<f64>::zeros((n, n));
        for b in &self.blocks {
            v += b;
        }
        let vt = v.t().to_owned();
        (&v + &vt) * 0.5
    }

    /// `V_ECP(k) = Σ_L e^{ik·L} V_L` on every mesh point (mesh order),
    /// Hermitised (`½(X + X^H)`). The phases are `mesh.phase` (exact, as in
    /// `hcore::kpoint`), so `V(−k) = V(k)*` exactly.
    pub fn at_kpts(
        &self,
        cell: &Cell,
        mesh: &KPointMesh,
    ) -> Result<Vec<Array2<Complex64>>, FerricError> {
        let n = self.nbasis;
        let nk = mesh.nk();
        let b = cell.reciprocal();
        let mut out: Vec<Array2<Complex64>> = (0..nk)
            .map(|_| Array2::<Complex64>::zeros((n, n)))
            .collect();
        for (l, blk) in self.images.iter().zip(&self.blocks) {
            let nl = lattice_coords(&b, l);
            for (k, vk) in out.iter_mut().enumerate() {
                let ph = mesh.phase(k, nl);
                vk.zip_mut_with(blk, |z, &x| *z += ph * x);
            }
        }
        Ok(out
            .iter()
            .map(|m| Array2::from_shape_fn((n, n), |(i, j)| 0.5 * (m[(i, j)] + m[(j, i)].conj())))
            .collect())
    }
}

/// One ECP definition flattened for the shim, with its screen constants.
struct EcpTemplate {
    ams: Vec<i32>,
    ns: Vec<i32>,
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
    /// Screen terms `(w_k, ζ'_k)` (module doc "Screening").
    screen_terms: Vec<(f64, f64)>,
    /// `min_k ζ'_k`.
    zmin: f64,
    /// `ln Σ_k w_k √(π/ζ'_k)`: the pre-test's ECP factor.
    ln_wsum: f64,
}

/// `sup_{s>=0} s^n e^{−ε a s²} = (n/(2eεa))^{n/2}` (1 for `n = 0`).
#[inline]
fn poly_absorb(n: i32, a: f64) -> f64 {
    if n <= 0 {
        1.0
    } else {
        let nf = n as f64;
        (nf / (2.0 * std::f64::consts::E * ECP_POLY_EPS * a)).powf(0.5 * nf)
    }
}

/// The exponent left after [`poly_absorb`] (unchanged when there is no
/// polynomial).
#[inline]
fn shrunk(n: i32, a: f64) -> f64 {
    if n <= 0 {
        a
    } else {
        (1.0 - ECP_POLY_EPS) * a
    }
}

/// `K = min_r ζr² + α(r − R_A)² + β(r − R_B)²` (module doc).
#[inline]
fn radial_k(al: f64, be: f64, ze: f64, ra: f64, rb: f64) -> f64 {
    (al * be * (ra - rb) * (ra - rb) + al * ze * ra * ra + be * ze * rb * rb) / (al + be + ze)
}

/// Reduced exponent `x y / (x + y)` of two Gaussian exponents.
#[inline]
fn mu(x: f64, y: f64) -> f64 {
    x * y / (x + y)
}

/// Squared Euclidean distance (Bohr²) between two Cartesian points.
#[inline]
fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// One ECP-centre image `R_C + M` that survives the candidate filter.
#[derive(Debug, Clone, Copy)]
struct Site {
    /// Index into the plan's templates.
    tmpl: usize,
    /// `R_C + M` (Bohr).
    pos: [f64; 3],
    /// The cell atom `C` (whose motion moves this image).
    atom: usize,
    /// `M = 0`.
    home: bool,
}

/// The screen shared by the energy ([`periodic_ecp_images`]) and the force
/// ([`periodic_ecp_gradient`]): home shells, ECP templates, candidate
/// centre images and orbital images, and the per-(shell, shell, centre)
/// test. Both evaluators walk `l_list` and call [`EcpPlan::kept`] with the
/// same arguments, so the force differentiates EXACTLY the energy's partial
/// sum at this geometry (the "frozen image set" of FINDINGS Iteration 22).
struct EcpPlan {
    templates: Vec<EcpTemplate>,
    /// Home shells in PreparedBasis order, `gto_norm` folded.
    shells: Vec<EcpGaussianShell>,
    /// Cell atom of each home shell.
    shell_atom: Vec<usize>,
    /// `α'` of each home shell (module doc "Screening").
    ap: Vec<f64>,
    /// `ln P` of each home shell.
    ln_p: Vec<f64>,
    /// `ln precision`.
    ln_prec: f64,
    /// `max_u` of the templates' `ln_wsum`.
    ln_wsum_max: f64,
    /// `min_u` of the templates' `ζ'_min`.
    z_lo: f64,
    sites: Vec<Site>,
    l_list: Vec<[f64; 3]>,
    cap_ecp2: Option<f64>,
    cap_pair2: Option<f64>,
    r_ecp: f64,
    r_pair: f64,
    nbasis: usize,
}

impl EcpPlan {
    /// Validates, builds the templates / shells / candidate lists (reserving
    /// them and one image's screen mask on `ledger`). `Ok(None)` when no
    /// non-ghost atom has an ECP in the basis.
    fn build(
        cell: &Cell,
        prep: &PreparedBasis,
        cfg: &PeriodicEcpConfig,
        ledger: &mut Ledger,
    ) -> Result<Option<Self>, FerricError> {
        cfg.validate()?;
        let bs = prep.basis_set();
        check_ecp_applied(cell, bs)?;
        if bs.ecps.is_empty() {
            return Ok(None);
        }
        let pos = cell.positions();
        if prep.natoms() != pos.len() {
            return Err(FerricError::General(format!(
                "periodic ECP: PreparedBasis has {} atoms but the cell has {}",
                prep.natoms(),
                pos.len()
            )));
        }
        for (k, (a, p)) in prep.atoms().iter().zip(&pos).enumerate() {
            let d = dist2([a.x, a.y, a.z], *p).sqrt();
            if d > 1e-10 {
                return Err(FerricError::General(format!(
                    "periodic ECP: PreparedBasis atom {k} is {d:.3e} Bohr from the cell's \
                     atom {k}; build the PreparedBasis from cell.mol()"
                )));
            }
        }

        // --- ECP templates and home centres (non-ghost atoms only).
        let mut templates: Vec<EcpTemplate> = Vec::new();
        let mut tmpl_of_z: HashMap<i32, usize> = HashMap::new();
        let mut home_centres: Vec<(usize, usize, [f64; 3])> = Vec::new();
        for (atom, (a, p)) in cell.mol().atoms.iter().zip(&pos).enumerate() {
            if a.ghost {
                continue;
            }
            let Some(def) = bs.ecp_for_element(a.z) else {
                continue;
            };
            let it = match tmpl_of_z.get(&a.z) {
                Some(&i) => i,
                None => {
                    let (mut ams, mut ns, mut exponents, mut coefficients) =
                        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                    for ch in &def.shells {
                        for t in &ch.terms {
                            ams.push(ch.angular_momentum);
                            ns.push(t.r_exp);
                            exponents.push(t.gexp);
                            coefficients.push(t.coef);
                        }
                    }
                    if exponents.is_empty() || exponents.iter().any(|&z| !(z > 0.0)) {
                        return Err(FerricError::Basis(format!(
                            "periodic ECP: ECP for Z = {} is empty or has a non-positive exponent",
                            a.z
                        )));
                    }
                    if let Some(&n) = ns.iter().find(|&&n| n < 0) {
                        return Err(FerricError::Basis(format!(
                            "periodic ECP: ECP for Z = {} has a radial power r^{{n-2}} with n = {n} \
                             < 0 (r^n under the r² Jacobian is not integrable at the centre)",
                            a.z
                        )));
                    }
                    // Screen terms (module doc "Screening").
                    let screen_terms: Vec<(f64, f64)> = ns
                        .iter()
                        .zip(&exponents)
                        .zip(&coefficients)
                        .map(|((&n, &z), &d)| {
                            (
                                4.0 * std::f64::consts::PI * d.abs() * poly_absorb(n, z),
                                shrunk(n, z),
                            )
                        })
                        .collect();
                    let zmin = screen_terms
                        .iter()
                        .map(|t| t.1)
                        .fold(f64::INFINITY, f64::min);
                    let wsum: f64 = screen_terms
                        .iter()
                        .map(|&(w, z)| w * (std::f64::consts::PI / z).sqrt())
                        .sum();
                    templates.push(EcpTemplate {
                        ams,
                        ns,
                        exponents,
                        coefficients,
                        screen_terms,
                        zmin,
                        ln_wsum: wsum.max(f64::MIN_POSITIVE).ln(),
                    });
                    tmpl_of_z.insert(a.z, templates.len() - 1);
                    templates.len() - 1
                }
            };
            home_centres.push((it, atom, *p));
        }
        if home_centres.is_empty() {
            return Ok(None);
        }

        // --- Home shells in PreparedBasis order, gto_norm folded (the
        // molecular `oneelectron::ecp_potential` convention).
        let located = prep.located_shells();
        let dims = prep.shell_dims();
        let sh2at = prep.shell_to_atom();
        let mut shells: Vec<EcpGaussianShell> = Vec::with_capacity(located.len());
        let mut amin: Vec<f64> = Vec::with_capacity(located.len());
        for (s, sh) in located.iter().enumerate() {
            if sh.l < 0 || (2 * sh.l + 1) as usize != dims[s] {
                return Err(PeriodicEcpError::UnsupportedShell {
                    shell: s,
                    l: sh.l,
                    prep_dim: dims[s],
                }
                .into());
            }
            if sh.exponents.is_empty() || sh.exponents.iter().any(|&a| !(a > 0.0)) {
                return Err(FerricError::Basis(format!(
                    "periodic ECP: shell {s} is empty or has a non-positive exponent"
                )));
            }
            amin.push(sh.exponents.iter().copied().fold(f64::INFINITY, f64::min));
            shells.push(EcpGaussianShell {
                l: sh.l,
                center: sh.center,
                exponents: sh.exponents.to_vec(),
                coefficients: sh
                    .exponents
                    .iter()
                    .zip(sh.coefficients)
                    .map(|(&a, &c)| c * gto_norm(sh.l, a))
                    .collect(),
            });
        }
        let shell_atom: Vec<usize> = (0..shells.len()).map(|s| sh2at[s]).collect();
        let nsh = shells.len();

        // Per-shell screen factors (module doc "Screening"): alpha' and
        // ln P = ln(kappa_l sum_i |c_i N_i| Q_l(alpha_i)).
        let ap: Vec<f64> = shells
            .iter()
            .zip(&amin)
            .map(|(sh, &am)| shrunk(sh.l, am))
            .collect();
        let ln_p: Vec<f64> = shells
            .iter()
            .map(|sh| {
                let kappa = ((2 * sh.l + 1) as f64 / (4.0 * std::f64::consts::PI)).sqrt();
                let s: f64 = sh
                    .exponents
                    .iter()
                    .zip(&sh.coefficients)
                    .map(|(&a, c)| c.abs() * poly_absorb(sh.l, a))
                    .sum();
                (kappa * s).max(f64::MIN_POSITIVE).ln()
            })
            .collect();
        let ln_prec = cfg.precision.ln();
        let ln_wsum_max = templates
            .iter()
            .map(|t| t.ln_wsum)
            .fold(f64::NEG_INFINITY, f64::max);
        let lnp_max = ln_p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // --- Global candidate radii: K >= mu(alpha', zeta') R_A^2, and both
        // orbitals of a kept triple lie within r_ecp of its centre.
        let x_max = (2.0 * lnp_max + ln_wsum_max - ln_prec).max(0.0);
        let a_lo = ap.iter().copied().fold(f64::INFINITY, f64::min);
        let z_lo = templates
            .iter()
            .map(|t| t.zmin)
            .fold(f64::INFINITY, f64::min);
        let r_ecp = (x_max / mu(a_lo, z_lo)).sqrt();
        let r_pair = 2.0 * r_ecp;
        let molecular = cfg.mutation == Some(EcpMutation::MolecularOnly);
        let r_ecp_eff = cfg.ecp_radius_cap.map_or(r_ecp, |c| c.min(r_ecp));
        let r_pair_eff = cfg
            .pair_radius_cap
            .map_or(r_pair, |c| c.min(r_pair))
            .min(2.0 * r_ecp_eff);

        // --- Candidate ECP-centre images: C + M within r_ecp_eff of a home
        // atom.
        let (m_list, l_list) = if molecular {
            (vec![[0.0; 3]], vec![[0.0; 3]])
        } else {
            ledger.reserve(
                &format!("periodic ECP centre-image translations (r_ecp = {r_ecp_eff:.2} Bohr)"),
                bytes_of(cell.translation_count_bound(r_ecp_eff)?, 24),
            )?;
            let m_list = cell.translations(r_ecp_eff)?;
            ledger.reserve(
                &format!("periodic ECP orbital-image translations (r_pair = {r_pair_eff:.2} Bohr)"),
                bytes_of(cell.translation_count_bound(r_pair_eff)?, 24),
            )?;
            let l_list = cell.translations(r_pair_eff)?;
            (m_list, l_list)
        };
        ledger.reserve(
            "periodic ECP centre-image list",
            bytes_of((m_list.len() * home_centres.len()) as u64, 48),
        )?;
        let r2_ecp = r_ecp_eff * r_ecp_eff;
        let mut sites: Vec<Site> = Vec::new();
        for m in &m_list {
            let home = m.iter().all(|v| v.abs() < 1e-9);
            for &(it, atom, c) in &home_centres {
                let cm = [c[0] + m[0], c[1] + m[1], c[2] + m[2]];
                if molecular || pos.iter().any(|p| dist2(*p, cm) <= r2_ecp) {
                    sites.push(Site {
                        tmpl: it,
                        pos: cm,
                        atom,
                        home,
                    });
                }
            }
        }
        ledger.reserve(
            "periodic ECP screen mask (one image)",
            bytes_of((nsh * nsh * sites.len().max(1)) as u64, 1 + 8),
        )?;

        Ok(Some(Self {
            templates,
            shells,
            shell_atom,
            ap,
            ln_p,
            ln_prec,
            ln_wsum_max,
            z_lo,
            sites,
            l_list,
            cap_ecp2: cfg.ecp_radius_cap.map(|c| c * c),
            cap_pair2: cfg.pair_radius_cap.map(|c| c * c),
            r_ecp,
            r_pair,
            nbasis: prep.nbasis(),
        }))
    }

    /// The home shells translated by `l` (the ket of image `L`).
    fn ket_shells(&self, l: &[f64; 3]) -> Vec<EcpGaussianShell> {
        self.shells
            .iter()
            .map(|s| EcpGaussianShell {
                l: s.l,
                center: [s.center[0] + l[0], s.center[1] + l[1], s.center[2] + l[2]],
                exponents: s.exponents.clone(),
                coefficients: s.coefficients.clone(),
            })
            .collect()
    }

    /// Kept `(bra shell, ket shell, site)` triples of orbital image `ket`
    /// (module doc, "Screening"). Deterministic in its inputs: the energy and
    /// the force call it identically.
    fn kept(&self, ket: &[EcpGaussianShell]) -> Vec<(usize, usize, usize)> {
        let nsh = self.shells.len();
        let mut kept = Vec::new();
        for a in 0..nsh {
            let ra = self.shells[a].center;
            for b in 0..nsh {
                let rb = ket[b].center;
                let dab2 = dist2(ra, rb);
                if self.cap_pair2.is_some_and(|c| dab2 > c) {
                    continue;
                }
                let (al, be) = (self.ap[a], self.ap[b]);
                let ln_ab = self.ln_p[a] + self.ln_p[b] - self.ln_prec;
                // Pair pre-test: a kept centre is within sqrt(X/mu) of both.
                let x_pair = ln_ab + self.ln_wsum_max;
                if x_pair < 0.0 {
                    continue;
                }
                let reach =
                    (x_pair / mu(al, self.z_lo)).sqrt() + (x_pair / mu(be, self.z_lo)).sqrt();
                if dab2 > reach * reach {
                    continue;
                }
                // Keep iff sum_k w_k sqrt(pi/p_k) e^{-K_k} >= precision / (P_a P_b).
                let need = (-ln_ab).exp();
                for (u, site) in self.sites.iter().enumerate() {
                    let t = &self.templates[site.tmpl];
                    let dac2 = dist2(ra, site.pos);
                    let dbc2 = dist2(rb, site.pos);
                    if self.cap_ecp2.is_some_and(|c| dac2 > c || dbc2 > c) {
                        continue;
                    }
                    let x = ln_ab + t.ln_wsum;
                    if mu(al, t.zmin) * dac2 > x || mu(be, t.zmin) * dbc2 > x {
                        continue;
                    }
                    let (ra_c, rb_c) = (dac2.sqrt(), dbc2.sqrt());
                    if radial_k(al, be, t.zmin, ra_c, rb_c) > x {
                        continue;
                    }
                    let bound: f64 = t
                        .screen_terms
                        .iter()
                        .map(|&(w, z)| {
                            w * (std::f64::consts::PI / (al + be + z)).sqrt()
                                * (-radial_k(al, be, z, ra_c, rb_c)).exp()
                        })
                        .sum();
                    if bound >= need {
                        kept.push((a, b, u));
                    }
                }
            }
        }
        kept
    }

    /// Compact `kept` to the sites it uses: the shim's centre list, the
    /// site index of each local centre, and the `(a, b, local)` mask.
    fn compact(&self, kept: &[(usize, usize, usize)]) -> (Vec<EcpCenter>, Vec<usize>, Vec<u8>) {
        let nsh = self.shells.len();
        let mut local_of: HashMap<usize, usize> = HashMap::new();
        let mut centres: Vec<EcpCenter> = Vec::new();
        let mut site_of: Vec<usize> = Vec::new();
        for &(_, _, u) in kept {
            if let std::collections::hash_map::Entry::Vacant(e) = local_of.entry(u) {
                let site = self.sites[u];
                let t = &self.templates[site.tmpl];
                e.insert(centres.len());
                site_of.push(u);
                centres.push(EcpCenter {
                    center: site.pos,
                    ams: t.ams.clone(),
                    ns: t.ns.clone(),
                    exponents: t.exponents.clone(),
                    coefficients: t.coefficients.clone(),
                });
            }
        }
        let nu = centres.len();
        let mut mask = vec![0u8; nsh * nsh * nu];
        for &(a, b, u) in kept {
            mask[(a * nsh + b) * nu + local_of[&u]] = 1;
        }
        (centres, site_of, mask)
    }
}

/// Build the per-image blocks `V_L` for `cell` in the AO basis `prep` (built
/// from `cell.mol()`, carrying the ECP in `prep.basis_set()`).
///
/// Returns `Ok(None)` (and does no work) when no non-ghost atom of the cell
/// has an ECP in the basis. Runs [`check_ecp_applied`] first.
pub fn periodic_ecp_images(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
) -> Result<Option<PeriodicEcpImages>, FerricError> {
    let mut ledger = Ledger::new(crate::budget::resolve(cfg.budget_bytes));
    periodic_ecp_images_on(cell, prep, cfg, &mut ledger)
}

/// [`periodic_ecp_images`] reserving on the caller's ledger (the `hcore`
/// builders' own budget).
pub(crate) fn periodic_ecp_images_on(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
    ledger: &mut Ledger,
) -> Result<Option<PeriodicEcpImages>, FerricError> {
    Ok(images_reporting(cell, prep, cfg, ledger)?.map(|(images, _)| images))
}

/// What [`periodic_ecp_images`] reserved on its ledger (test-only
/// observability of the "Memory" contract in the module doc).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EcpImagesReservation {
    /// Candidate orbital images `L` (the plan's `l_list`, within `r_pair`).
    pub n_candidate_images: usize,
    /// Images with at least one kept triple (`= images.len()`).
    pub n_kept_images: usize,
    /// AO dimension `n`.
    pub nbasis: usize,
    /// Ledger bytes resident just before the per-image blocks were reserved
    /// (the plan's lists, the kept-image index list, and whatever the
    /// caller's ledger already held).
    pub resident_before_blocks: usize,
    /// The per-image-block reservation (`n_kept_images × n² × 8`).
    pub block_bytes: usize,
    /// Ledger bytes resident on return.
    pub resident_bytes: usize,
}

/// [`periodic_ecp_images`] plus its [`EcpImagesReservation`] (test only).
#[doc(hidden)]
pub fn periodic_ecp_images_reservation(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
) -> Result<Option<(PeriodicEcpImages, EcpImagesReservation)>, FerricError> {
    let mut ledger = Ledger::new(crate::budget::resolve(cfg.budget_bytes));
    images_reporting(cell, prep, cfg, &mut ledger)
}

/// The body of [`periodic_ecp_images_on`], reporting its reservations.
///
/// Two passes over the candidate images: the screen alone first (no
/// integrals) to find the images that keep a triple, then — after reserving
/// the blocks of exactly THOSE images — the blocks, re-screening only the
/// kept images. The screen is deterministic in its inputs, so the second
/// pass's triples, block order and accumulation are those of a single pass.
fn images_reporting(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
    ledger: &mut Ledger,
) -> Result<Option<(PeriodicEcpImages, EcpImagesReservation)>, FerricError> {
    let Some(plan) = EcpPlan::build(cell, prep, cfg, ledger)? else {
        return Ok(None);
    };
    let n = plan.nbasis;

    // --- Pass 1: the screen only. Indices of the candidate L that keep at
    // least one triple (at most one index per candidate).
    ledger.reserve(
        &format!(
            "periodic ECP kept-image index list ({} candidate L)",
            plan.l_list.len()
        ),
        bytes_of(plan.l_list.len() as u64, std::mem::size_of::<usize>()),
    )?;
    let kept_l: Vec<usize> = (0..plan.l_list.len())
        .filter(|&li| !plan.kept(&plan.ket_shells(&plan.l_list[li])).is_empty())
        .collect();

    // --- The resident blocks: one per KEPT image, not per candidate.
    let resident_before_blocks = ledger.resident();
    let block_bytes = bytes_of((kept_l.len() * n * n) as u64, 8);
    ledger.reserve(
        &format!(
            "periodic ECP per-image blocks ({} kept of {} candidate L × n² with n = {n})",
            kept_l.len(),
            plan.l_list.len()
        ),
        block_bytes,
    )?;

    // --- Pass 2: the blocks of the kept images, in candidate order.
    let mut images = Vec::with_capacity(kept_l.len());
    let mut blocks = Vec::with_capacity(kept_l.len());
    let mut n_triples = 0usize;
    let mut used_site = vec![false; plan.sites.len()];
    for &li in &kept_l {
        let l = &plan.l_list[li];
        let ket = plan.ket_shells(l);
        let kept = plan.kept(&ket);
        let (centres, site_of, mask) = plan.compact(&kept);
        for &u in &site_of {
            used_site[u] = true;
        }
        n_triples += kept.len();
        let flat = ecp_block_spherical(&plan.shells, &ket, &centres, Some(mask.as_slice()))?;
        if flat.len() != n * n {
            return Err(FerricError::Libint(format!(
                "periodic ECP: block has {} entries, expected {n}²",
                flat.len()
            )));
        }
        images.push(*l);
        blocks.push(
            Array2::from_shape_vec((n, n), flat)
                .map_err(|e| FerricError::General(format!("periodic ECP block shape: {e}")))?,
        );
    }
    let report = EcpImagesReservation {
        n_candidate_images: plan.l_list.len(),
        n_kept_images: images.len(),
        nbasis: n,
        resident_before_blocks,
        block_bytes,
        resident_bytes: ledger.resident(),
    };

    // --- Exact Hermiticity of the lattice sum: V_{-L} = V_Lᵀ.
    let b = cell.reciprocal();
    let idx: HashMap<[i64; 3], usize> = images
        .iter()
        .enumerate()
        .map(|(i, l)| (lattice_coords(&b, l), i))
        .collect();
    let mut asymmetry = 0.0_f64;
    for (i, l) in images.iter().enumerate() {
        let nl = lattice_coords(&b, l);
        let d = match idx.get(&[-nl[0], -nl[1], -nl[2]]) {
            Some(&j) => blocks[i]
                .iter()
                .zip(blocks[j].t().iter())
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs())),
            None => blocks[i].iter().fold(0.0_f64, |m, x| m.max(x.abs())),
        };
        asymmetry = asymmetry.max(d);
    }

    Ok(Some((
        PeriodicEcpImages {
            nbasis: n,
            n_calls: images.len(),
            images,
            blocks,
            n_triples,
            n_ecp_images: used_site.iter().filter(|&&u| u).count(),
            r_ecp: plan.r_ecp,
            r_pair: plan.r_pair,
            asymmetry,
        },
        report,
    )))
}

// ============================================================ weights

/// The density weight of orbital image `L` in the ECP derivative walks: the
/// walks contract `X_L[μ, ν]` (a derivative of `V_L`) with `W_L[μ, ν]`.
///
/// * `Gamma`: one matrix, `W_L = D` for every `L`.
/// * `Residue`: the k-point weight `W_L[μ, ν] = Re (1/N_k) Σ_k e^{ik·L} D(k)[ν, μ]`
///   (the k force's `w_d`, [`crate::kgrad`]), one real matrix per residue of
///   the mesh. The Bloch phase depends on `L` only through its integer
///   lattice coordinates modulo the mesh moduli, so the image list stays an
///   integer-frozen set and the walks themselves are unchanged.
#[derive(Clone, Copy)]
pub(crate) enum EcpWeights<'a> {
    /// `W_L = D` for every `L`.
    Gamma(&'a Array2<f64>),
    /// `W_L = w[residue(L)]`.
    Residue {
        /// Weights per residue (row-major residue order).
        w: &'a [Array2<f64>],
        /// Reciprocal lattice rows (to take `L`'s integer coordinates).
        recip: [[f64; 3]; 3],
        /// Residue moduli of the mesh.
        moduli: [usize; 3],
        /// Test only: index the residue of `−L` (the transposed weight).
        flip_l: bool,
    },
}

impl<'a> EcpWeights<'a> {
    fn dim(&self) -> (usize, usize) {
        match self {
            Self::Gamma(d) => d.dim(),
            Self::Residue { w, .. } => w[0].dim(),
        }
    }

    fn at(&self, l: &[f64; 3]) -> &'a Array2<f64> {
        match *self {
            Self::Gamma(d) => d,
            Self::Residue {
                w,
                ref recip,
                moduli,
                flip_l,
            } => {
                let mut nl = lattice_coords(recip, l);
                if flip_l {
                    nl = [-nl[0], -nl[1], -nl[2]];
                }
                &w[crate::pair_ft::residues::residue_index(nl, moduli)]
            }
        }
    }
}

// ============================================================ forces

/// Deliberate defects of the ECP force term (test only; FINDINGS
/// Iteration 22 `assemble_ecp_grad(mutant=...)`). Prototype magnitudes on
/// HI/LANL2DZ (6×6×7, full frozen set, SCF-FD anchor): `NoCentre` 3.1e-1,
/// `CentreSign` 6.3e-1 (ΣF sees both); `L0Only` 1.6e-2, `M0Only` 4.2e-3
/// (ΣF is BLIND to both: every kept triple is still translation invariant,
/// so only the FD anchor catches them).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcpGradMutation {
    /// Drop the ECP-centre derivative.
    NoCentre,
    /// Centre `= +(bra + ket)` instead of `−(bra + ket)`.
    CentreSign,
    /// Orbital image `L = 0` only in the derivative (the ket images treated
    /// as if they did not exist).
    L0Only,
    /// Home ECP image `M = 0` only in the derivative.
    M0Only,
    /// The centre derivative folded onto the NEXT cell atom (`(C + 1) mod
    /// natoms`) instead of the centre's own atom.
    CentreWrongAtom,
    /// NOT a defect: the FROZEN pre-parallel serial image loop instead of
    /// the ordered-parallel one ([`crate::ordered`]); the force must be
    /// BIT-IDENTICAL either way. Never list it as a must-fail mutant.
    SerialImages,
}

/// The periodic-ECP force term ([`periodic_ecp_gradient`]).
#[derive(Debug, Clone)]
pub struct PeriodicEcpGradient {
    /// `dE_ECP/dR_A`, `natoms × 3` (Hartree/Bohr, per cell); `= bra + ket +
    /// centre`.
    pub grad: Array2<f64>,
    /// Bra-shell motion, folded by the bra shell's atom.
    pub bra: Array2<f64>,
    /// Ket-image motion (every `L`), folded by the ket shell's atom.
    pub ket: Array2<f64>,
    /// ECP-image motion (every `M`), folded by the centre's cell atom.
    pub centre: Array2<f64>,
    /// Kept triples of the screen — the energy's count
    /// (`PeriodicHcore::n_ecp_triples` / [`PeriodicEcpImages::n_triples`]
    /// at the same geometry and config).
    pub n_triples: usize,
    /// Triples actually differentiated (`n_triples` unless a mutation drops
    /// some).
    pub n_triples_evaluated: usize,
    /// `ferric_ecp_block_deriv` calls (one per kept `L`).
    pub n_calls: usize,
}

/// The Gamma-point periodic-ECP force term (FINDINGS Iteration 22):
///
/// ```text
/// dE_ECP/dR_A = Σ_L Σ_{(C, M)} Σ_μν D_μν [ δ_{A,atom μ} ∂_{A_μ} + δ_{A,atom ν} ∂_{B_ν}
///                                         + δ_{A,C} ∂_C ] ⟨μ_0 | U_C(r − R_C − M) | ν_L⟩
/// ∂_C = −(∂_{A_μ} + ∂_{B_ν})     per (bra, centre image, ket image) triple
/// ```
///
/// The ket image `R_B + L` and the ECP image `R_C + M` move with their atoms
/// for EVERY `L`, `M`. The triples are EXACTLY the energy's
/// ([`periodic_ecp_images`] at the same `cfg`: both walk one `EcpPlan`),
/// so this is the exact derivative of the energy's partial sum at this
/// geometry; a finite difference of the energy additionally sees screen
/// flips (triples entering or leaving the set under the displacement), each
/// bounded by `cfg.precision` in the energy.
///
/// `d` is the TOTAL density (`D_α + D_β`; `E_ECP = Σ D V_ECP`, `V_ECP`
/// symmetrised, `D` symmetric). The per-triple derivatives come from
/// [`ecp_block_deriv_spherical`] — true partials also for shells on their
/// own ECP centre (see there). PySCF 2.13's `ECPscalar_ipnuc` is NOT a
/// reference for this (FINDINGS Iteration 22: 1.1e-7 off on an off-centre
/// H1s–H1s(L) element).
///
/// `Ok(None)` when no non-ghost atom has an ECP in the basis.
pub fn periodic_ecp_gradient(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
    d: &Array2<f64>,
) -> Result<Option<PeriodicEcpGradient>, FerricError> {
    periodic_ecp_gradient_with(cell, prep, cfg, d, None)
}

/// [`periodic_ecp_gradient`] with a test-only [`EcpGradMutation`].
#[doc(hidden)]
pub fn periodic_ecp_gradient_with(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
    d: &Array2<f64>,
    mutation: Option<EcpGradMutation>,
) -> Result<Option<PeriodicEcpGradient>, FerricError> {
    let mut ledger = Ledger::new(crate::budget::resolve(cfg.budget_bytes));
    periodic_ecp_gradient_on(cell, prep, cfg, d, mutation, &mut ledger)
}

/// [`periodic_ecp_gradient_with`] on the caller's ledger (the Gamma force
/// assembly's).
pub(crate) fn periodic_ecp_gradient_on(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
    d: &Array2<f64>,
    mutation: Option<EcpGradMutation>,
    ledger: &mut Ledger,
) -> Result<Option<PeriodicEcpGradient>, FerricError> {
    periodic_ecp_gradient_weighted(cell, prep, cfg, &EcpWeights::Gamma(d), mutation, ledger)
}

/// [`periodic_ecp_gradient_on`] with an image-dependent density weight
/// ([`EcpWeights`]): the k-point force's walk.
pub(crate) fn periodic_ecp_gradient_weighted(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
    d: &EcpWeights<'_>,
    mutation: Option<EcpGradMutation>,
    ledger: &mut Ledger,
) -> Result<Option<PeriodicEcpGradient>, FerricError> {
    let Some(plan) = EcpPlan::build(cell, prep, cfg, ledger)? else {
        return Ok(None);
    };
    let n = plan.nbasis;
    if d.dim() != (n, n) {
        return Err(FerricError::General(format!(
            "periodic ECP gradient: density is {:?}, expected ({n}, {n})",
            d.dim()
        )));
    }
    let natoms = cell.positions().len();
    // AO -> cell atom (PreparedBasis order; the block rows/columns follow
    // the same shells with 2l+1 functions each, checked in the plan).
    let offs = prep.shell_offsets();
    let dims = prep.shell_dims();
    let mut aoat = vec![0usize; n];
    for (s, &at) in plan.shell_atom.iter().enumerate() {
        for k in 0..dims[s] {
            aoat[offs[s] + k] = at;
        }
    }
    let nc: usize = plan
        .shells
        .iter()
        .map(|s| ((s.l + 1) * (s.l + 2) / 2) as usize)
        .sum();

    let mut acc = EcpGradAcc {
        g_bra: Array2::<f64>::zeros((natoms, 3)),
        g_ket: Array2::<f64>::zeros((natoms, 3)),
        g_cen: Array2::<f64>::zeros((natoms, 3)),
        n_triples: 0,
        n_eval: 0,
        n_calls: 0,
    };
    if mutation == Some(EcpGradMutation::SerialImages) {
        acc = ecp_gradient_serial(&plan, d, &aoat, nc, natoms, None, ledger)?;
    } else {
        let ledger_ro: &Ledger = ledger;
        deriv_width(natoms.min(plan.sites.len()), nc, n, ledger_ro).install(
            DERIV_WALK,
            || {
                ordered_units(
                    plan.l_list.len(),
                    window_budget(ledger_ro.remaining()),
                    24 * n * n,
                    |li| ecp_image_part(&plan, li, d, nc, mutation, ledger_ro),
                    |_, part: EcpImagePart| {
                        acc.add(&part, &aoat);
                        Ok(())
                    },
                )
            },
        )??;
    }
    let EcpGradAcc {
        g_bra,
        g_ket,
        g_cen,
        n_triples,
        n_eval,
        n_calls,
    } = acc;
    let grad = &(&g_bra + &g_ket) + &g_cen;
    Ok(Some(PeriodicEcpGradient {
        grad,
        bra: g_bra,
        ket: g_ket,
        centre: g_cen,
        n_triples,
        n_triples_evaluated: n_eval,
        n_calls,
    }))
}

/// Running sums of the periodic-ECP force term.
struct EcpGradAcc {
    g_bra: Array2<f64>,
    g_ket: Array2<f64>,
    g_cen: Array2<f64>,
    n_triples: usize,
    n_eval: usize,
    n_calls: usize,
}

/// One orbital image `L`'s force pieces, formed in parallel by
/// [`ecp_image_part`]: every scalar the serial loop adds into a shared row,
/// each computed exactly as the serial body computes it (products
/// `D_μν ∂_B V`, the from-zero bra row sums, the signed centre traces), in
/// the serial order. `ket` is `(3, n, n)`, `bra` `(3, n)`, `centre`
/// `(3, ng)` against `centre_atom` (empty for `NoCentre`).
struct EcpImagePart {
    n_triples: usize,
    n_eval: usize,
    called: bool,
    ket: Vec<f64>,
    bra: Vec<f64>,
    centre: Vec<f64>,
    centre_atom: Vec<usize>,
}

impl Stored for EcpImagePart {
    /// Heap plus inline bytes of the stored image part (the window budget).
    fn stored_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + 8 * (self.ket.len() + self.bra.len() + self.centre.len() + self.centre_atom.len())
    }
}

impl EcpGradAcc {
    /// The serial loop's accumulation of one image, in its exact per-row
    /// order: for each `x`, `μ`, `ν`: `g_ket[atom ν] += D ∂_B`; then
    /// `g_bra[atom μ] += Σ_ν D ∂_A`; then the centre traces per group.
    fn add(&mut self, part: &EcpImagePart, aoat: &[usize]) {
        self.n_triples += part.n_triples;
        self.n_eval += part.n_eval;
        if !part.called {
            return;
        }
        self.n_calls += 1;
        let n = aoat.len();
        let ng = part.centre_atom.len();
        for x in 0..3 {
            for mu in 0..n {
                let row = x * n * n + mu * n;
                for nu in 0..n {
                    self.g_ket[(aoat[nu], x)] += part.ket[row + nu];
                }
                self.g_bra[(aoat[mu], x)] += part.bra[x * n + mu];
            }
            for (g, &at) in part.centre_atom.iter().enumerate() {
                self.g_cen[(at, x)] += part.centre[x * ng + g];
            }
        }
    }
}

/// The PURE part of orbital image `plan.l_list[li]` (the serial loop body
/// up to its `+=`): screen, mutation filter, compaction, the derivative
/// block, and every addend. The transient derivative blocks of this
/// one image are checked; the walk admits as many images at once as fit
/// ([`deriv_width`]).
fn ecp_image_part(
    plan: &EcpPlan,
    li: usize,
    w: &EcpWeights<'_>,
    nc: usize,
    mutation: Option<EcpGradMutation>,
    ledger: &Ledger,
) -> Result<EcpImagePart, FerricError> {
    let n = plan.nbasis;
    let l = &plan.l_list[li];
    let d = w.at(l);
    let ket = plan.ket_shells(l);
    let kept = plan.kept(&ket);
    let mut part = EcpImagePart {
        n_triples: kept.len(),
        n_eval: 0,
        called: false,
        ket: Vec::new(),
        bra: Vec::new(),
        centre: Vec::new(),
        centre_atom: Vec::new(),
    };
    let l0 = l.iter().all(|v| v.abs() < 1e-9);
    let kept: Vec<(usize, usize, usize)> = match mutation {
        Some(EcpGradMutation::L0Only) if !l0 => Vec::new(),
        Some(EcpGradMutation::M0Only) => kept
            .into_iter()
            .filter(|&(_, _, u)| plan.sites[u].home)
            .collect(),
        _ => kept,
    };
    if kept.is_empty() {
        return Ok(part);
    }
    part.n_eval = kept.len();
    let (centres, site_of, mask) = plan.compact(&kept);
    let (groups, group_atom) = centre_groups(plan, &site_of);
    let ng = group_atom.len();
    ledger.check(
        &format!("periodic ECP derivative blocks for one image ({ng} centre atoms)"),
        deriv_block_bytes(ng, nc, n),
    )?;
    let blk = ecp_block_deriv_spherical(
        &plan.shells,
        &ket,
        &centres,
        Some(mask.as_slice()),
        &groups,
        ng,
    )?;
    if blk.nrow != n || blk.ncol != n {
        return Err(FerricError::Libint(format!(
            "periodic ECP gradient: derivative block is {}×{}, expected {n}×{n}",
            blk.nrow, blk.ncol
        )));
    }
    part.called = true;
    part.ket = vec![0.0; 3 * n * n];
    part.bra = vec![0.0; 3 * n];
    let no_centre = matches!(mutation, Some(EcpGradMutation::NoCentre));
    let sign = if matches!(mutation, Some(EcpGradMutation::CentreSign)) {
        -1.0
    } else {
        1.0
    };
    for x in 0..3 {
        let (bx, kx) = (&blk.bra[x], &blk.ket[x]);
        for mu in 0..n {
            let row = mu * n;
            let mut acc_b = 0.0;
            for nu in 0..n {
                let dmn = d[(mu, nu)];
                acc_b += dmn * bx[row + nu];
                part.ket[x * n * n + row + nu] = dmn * kx[row + nu];
            }
            part.bra[x * n + mu] = acc_b;
        }
        if no_centre {
            continue;
        }
        for cxg in blk.centre.iter().take(ng) {
            let cx = &cxg[x];
            let s: f64 = d.iter().zip(cx.iter()).map(|(a, b)| a * b).sum();
            part.centre.push(sign * s);
        }
    }
    if !no_centre {
        // `centre` was pushed x-major, group-minor: `[x · ng + g]`.
        part.centre_atom = group_atom;
        if mutation == Some(EcpGradMutation::CentreWrongAtom) {
            let na = plan.shell_atom.iter().max().map_or(1, |m| m + 1);
            for a in &mut part.centre_atom {
                *a = (*a + 1) % na;
            }
        }
    }
    Ok(part)
}

// ============================================================ strain

/// Deliberate defects of the ECP strain term (test only).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EcpStrainMutation {
    /// Drop the ECP-centre virial `Σ ∂_C X_C`.
    NoCentre,
    /// Weight the ket derivative by the home-cell position (drop `L`).
    NoKetImage,
    /// Centre virial with the wrong sign.
    CentreSign,
    /// The bra/ket virial with a unit vector `δ_ab` in place of the
    /// position (`out[x][x] += ∂_x` only): a force, not a strain.
    UnitPairVector,
}

/// The strain derivative of the periodic-ECP energy `Σ D V_ECP` at fixed `D`:
///
/// ```text
/// dE/dε_ab = Σ_triples Σ_μν D_μν [ ∂_{A,a} A_b + ∂_{B′,a} B′_b + ∂_{C,a} X_b ]
/// ```
///
/// with `A` the home bra shell, `B′ = R_B + L` the ket image and `X = R_C + M`
/// the ECP-centre image, over EXACTLY the energy's kept triples (the frozen
/// integer image set; the force term's screen, [`periodic_ecp_gradient`]).
/// Every triple's energy depends only on the relative vectors, so
/// `∂_A + ∂_{B′} + ∂_C = 0` (the engine's centre slot is `−(bra + ket)`) and
/// the sum is origin-free; it equals the per-triple relative-vector form
/// `∂_A (A − X)_b + ∂_{B′} (B′ − X)_b` of the Gaussian-nucleus SR virial.
/// Each kept centre image is its own derivative group (its `X` weights it).
///
/// Returns `([a][b], kept triples)`; `Ok(None)` without an ECP centre.
pub fn periodic_ecp_strain(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
    d: &Array2<f64>,
) -> Result<Option<([[f64; 3]; 3], usize)>, FerricError> {
    periodic_ecp_strain_with(cell, prep, cfg, d, None)
}

/// [`periodic_ecp_strain`] with a test-only [`EcpStrainMutation`].
#[doc(hidden)]
pub fn periodic_ecp_strain_with(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
    d: &Array2<f64>,
    mutation: Option<EcpStrainMutation>,
) -> Result<Option<([[f64; 3]; 3], usize)>, FerricError> {
    let mut ledger = Ledger::new(crate::budget::resolve(cfg.budget_bytes));
    periodic_ecp_strain_on(cell, prep, cfg, d, mutation, &mut ledger)
}

/// [`periodic_ecp_strain_with`] on the caller's ledger (the stress
/// assembly's).
pub(crate) fn periodic_ecp_strain_on(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
    d: &Array2<f64>,
    mutation: Option<EcpStrainMutation>,
    ledger: &mut Ledger,
) -> Result<Option<([[f64; 3]; 3], usize)>, FerricError> {
    periodic_ecp_strain_weighted(cell, prep, cfg, &EcpWeights::Gamma(d), mutation, ledger)
}

/// [`periodic_ecp_strain_on`] with an image-dependent density weight
/// ([`EcpWeights`]): the k-point stress's walk.
pub(crate) fn periodic_ecp_strain_weighted(
    cell: &Cell,
    prep: &PreparedBasis,
    cfg: &PeriodicEcpConfig,
    d: &EcpWeights<'_>,
    mutation: Option<EcpStrainMutation>,
    ledger: &mut Ledger,
) -> Result<Option<([[f64; 3]; 3], usize)>, FerricError> {
    let Some(plan) = EcpPlan::build(cell, prep, cfg, ledger)? else {
        return Ok(None);
    };
    let n = plan.nbasis;
    if d.dim() != (n, n) {
        return Err(FerricError::General(format!(
            "periodic ECP strain: density is {:?}, expected ({n}, {n})",
            d.dim()
        )));
    }
    let offs = prep.shell_offsets();
    let dims = prep.shell_dims();
    let mut aopos = vec![[0.0_f64; 3]; n];
    for (s, sh) in plan.shells.iter().enumerate() {
        for k in 0..dims[s] {
            aopos[offs[s] + k] = sh.center;
        }
    }
    let nc: usize = plan
        .shells
        .iter()
        .map(|s| ((s.l + 1) * (s.l + 2) / 2) as usize)
        .sum();
    let mut total = [[0.0_f64; 3]; 3];
    let mut n_triples = 0usize;
    let ledger_ro: &Ledger = ledger;
    deriv_width(plan.sites.len(), nc, n, ledger_ro).install(DERIV_WALK, || {
        ordered_units(
            plan.l_list.len(),
            window_budget(ledger_ro.remaining()),
            24 * n * n,
            |li| ecp_strain_image(&plan, li, d, &aopos, nc, mutation, ledger_ro),
            |_, part: StrainPart| {
                n_triples += part.n_triples;
                for a in 0..3 {
                    for b in 0..3 {
                        total[a][b] += part.virial[a][b];
                    }
                }
                Ok(())
            },
        )
    })??;
    Ok(Some((total, n_triples)))
}

/// One orbital image's strain virial and kept-triple count.
struct StrainPart {
    virial: [[f64; 3]; 3],
    n_triples: usize,
}

impl Stored for StrainPart {
    fn stored_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

/// One orbital image's strain virial (pure; see [`periodic_ecp_strain`]).
fn ecp_strain_image(
    plan: &EcpPlan,
    li: usize,
    w: &EcpWeights<'_>,
    aopos: &[[f64; 3]],
    nc: usize,
    mutation: Option<EcpStrainMutation>,
    ledger: &Ledger,
) -> Result<StrainPart, FerricError> {
    let n = plan.nbasis;
    let l = plan.l_list[li];
    let d = w.at(&l);
    let ket = plan.ket_shells(&l);
    let kept = plan.kept(&ket);
    let mut out = [[0.0_f64; 3]; 3];
    if kept.is_empty() {
        return Ok(StrainPart {
            virial: out,
            n_triples: 0,
        });
    }
    let (centres, site_of, mask) = plan.compact(&kept);
    let ng = site_of.len();
    let groups: Vec<usize> = (0..ng).collect();
    ledger.check(
        &format!("periodic ECP strain derivative blocks for one image ({ng} centre images)"),
        deriv_block_bytes(ng, nc, n),
    )?;
    let blk = ecp_block_deriv_spherical(
        &plan.shells,
        &ket,
        &centres,
        Some(mask.as_slice()),
        &groups,
        ng,
    )?;
    if blk.nrow != n || blk.ncol != n {
        return Err(FerricError::Libint(format!(
            "periodic ECP strain: derivative block is {}×{}, expected {n}×{n}",
            blk.nrow, blk.ncol
        )));
    }
    let lk = if mutation == Some(EcpStrainMutation::NoKetImage) {
        [0.0; 3]
    } else {
        l
    };
    let csign = match mutation {
        Some(EcpStrainMutation::CentreSign) => -1.0,
        _ => 1.0,
    };
    for x in 0..3 {
        let (bx, kx) = (&blk.bra[x], &blk.ket[x]);
        for mu in 0..n {
            let (a, row) = (aopos[mu], mu * n);
            for nu in 0..n {
                let dmn = d[(mu, nu)];
                let (wb, wk) = (dmn * bx[row + nu], dmn * kx[row + nu]);
                let bp = aopos[nu];
                if mutation == Some(EcpStrainMutation::UnitPairVector) {
                    out[x][x] += wb + wk;
                    continue;
                }
                for b in 0..3 {
                    out[x][b] += wb * a[b] + wk * (bp[b] + lk[b]);
                }
            }
        }
        if mutation == Some(EcpStrainMutation::NoCentre) {
            continue;
        }
        for (g, &u) in site_of.iter().enumerate() {
            let s: f64 = d
                .iter()
                .zip(blk.centre[g][x].iter())
                .map(|(a, b)| a * b)
                .sum();
            let xp = plan.sites[u].pos;
            for b in 0..3 {
                out[x][b] += csign * s * xp[b];
            }
        }
    }
    Ok(StrainPart {
        virial: out,
        n_triples: kept.len(),
    })
}

/// What [`WorkerWidth::run_width`] reports a collapse of, for the derivative
/// walks.
const DERIV_WALK: &str = "periodic ECP derivative walk";

/// Bytes of one image's derivative blocks: bra and ket (`3 + 3`) and `3` per
/// centre group, each over the `nc` Cartesian and the `n` spherical functions.
fn deriv_block_bytes(ng: usize, nc: usize, n: usize) -> usize {
    bytes_of(((6 + 3 * ng) * (nc * nc + n * n)) as u64, 8)
}

/// Images in flight in a derivative walk: as many as `ledger` has left for,
/// each with the blocks of at most `ng_max` centre groups, and at least one.
/// The walk applies images in order, so the width moves no bit; each image
/// checks its own blocks.
fn deriv_width(ng_max: usize, nc: usize, n: usize, ledger: &Ledger) -> WorkerWidth {
    WorkerWidth::beside(deriv_block_bytes(ng_max, nc, n), 0, ledger.remaining())
}

/// Local centre groups of one image: the distinct cell atoms among its
/// sites, in first-appearance order, and each local centre's group.
fn centre_groups(plan: &EcpPlan, site_of: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut group_of_atom: HashMap<usize, usize> = HashMap::new();
    let mut group_atom: Vec<usize> = Vec::new();
    let groups: Vec<usize> = site_of
        .iter()
        .map(|&u| {
            let at = plan.sites[u].atom;
            *group_of_atom.entry(at).or_insert_with(|| {
                group_atom.push(at);
                group_atom.len() - 1
            })
        })
        .collect();
    (groups, group_atom)
}

/// FROZEN pre-parallel serial image loop of [`periodic_ecp_gradient_on`]
/// (the bit-identity oracle of the ordered-parallel loop; do not
/// "improve").
#[allow(clippy::too_many_arguments)]
fn ecp_gradient_serial(
    plan: &EcpPlan,
    w: &EcpWeights<'_>,
    aoat: &[usize],
    nc: usize,
    natoms: usize,
    mutation: Option<EcpGradMutation>,
    ledger: &Ledger,
) -> Result<EcpGradAcc, FerricError> {
    let n = plan.nbasis;
    let mut g_bra = Array2::<f64>::zeros((natoms, 3));
    let mut g_ket = Array2::<f64>::zeros((natoms, 3));
    let mut g_cen = Array2::<f64>::zeros((natoms, 3));
    let (mut n_triples, mut n_eval, mut n_calls) = (0usize, 0usize, 0usize);
    for l in &plan.l_list {
        let d = w.at(l);
        let ket = plan.ket_shells(l);
        let kept = plan.kept(&ket);
        n_triples += kept.len();
        let l0 = l.iter().all(|v| v.abs() < 1e-9);
        let kept: Vec<(usize, usize, usize)> = match mutation {
            Some(EcpGradMutation::L0Only) if !l0 => Vec::new(),
            Some(EcpGradMutation::M0Only) => kept
                .into_iter()
                .filter(|&(_, _, u)| plan.sites[u].home)
                .collect(),
            _ => kept,
        };
        if kept.is_empty() {
            continue;
        }
        n_eval += kept.len();
        let (centres, site_of, mask) = plan.compact(&kept);
        // Local centre groups: the distinct cell atoms among this L's sites.
        let mut group_of_atom: HashMap<usize, usize> = HashMap::new();
        let mut group_atom: Vec<usize> = Vec::new();
        let groups: Vec<usize> = site_of
            .iter()
            .map(|&u| {
                let at = plan.sites[u].atom;
                *group_of_atom.entry(at).or_insert_with(|| {
                    group_atom.push(at);
                    group_atom.len() - 1
                })
            })
            .collect();
        let ng = group_atom.len();
        // Transient: Cartesian (shim) + spherical (wrapper) blocks, 3 bra +
        // 3 ket + 3 per group.
        ledger.check(
            &format!("periodic ECP derivative blocks for one image ({ng} centre atoms)"),
            bytes_of(((6 + 3 * ng) * (nc * nc + n * n)) as u64, 8),
        )?;
        let blk = ecp_block_deriv_spherical(
            &plan.shells,
            &ket,
            &centres,
            Some(mask.as_slice()),
            &groups,
            ng,
        )?;
        if blk.nrow != n || blk.ncol != n {
            return Err(FerricError::Libint(format!(
                "periodic ECP gradient: derivative block is {}×{}, expected {n}×{n}",
                blk.nrow, blk.ncol
            )));
        }
        n_calls += 1;
        for x in 0..3 {
            let (bx, kx) = (&blk.bra[x], &blk.ket[x]);
            for mu in 0..n {
                let am = aoat[mu];
                let row = mu * n;
                let mut acc_b = 0.0;
                for nu in 0..n {
                    let dmn = d[(mu, nu)];
                    acc_b += dmn * bx[row + nu];
                    g_ket[(aoat[nu], x)] += dmn * kx[row + nu];
                }
                g_bra[(am, x)] += acc_b;
            }
            if matches!(mutation, Some(EcpGradMutation::NoCentre)) {
                continue;
            }
            let sign = if matches!(mutation, Some(EcpGradMutation::CentreSign)) {
                -1.0
            } else {
                1.0
            };
            for (g, &at) in group_atom.iter().enumerate() {
                let cx = &blk.centre[g][x];
                let s: f64 = d.iter().zip(cx.iter()).map(|(a, b)| a * b).sum();
                g_cen[(at, x)] += sign * s;
            }
        }
    }
    Ok(EcpGradAcc {
        g_bra,
        g_ket,
        g_cen,
        n_triples,
        n_eval,
        n_calls,
    })
}
