//! RPA correlation energies with exchange: SOSEX, RPAx-I, RPAx-II, RPAX2 and
//! the Szabo-Ostlund variants SO1 and SO2, beside direct RPA.
//!
//! Every variant is one choice of two things: the response kernel that fixes
//! the ring amplitudes, and the interaction the amplitudes are contracted with
//! (Ángyán, Liu, Toulouse and Jansen, J. Chem. Theory Comput. 7, 3116 (2011);
//! Toulouse, Zhu, Savin, Jansen and Ángyán, J. Chem. Phys. 135, 084119
//! (2011)). The ring amplitudes `T` of a channel solve the Riccati equation
//!
//! ```text
//! B + A T + T A + T B T = 0,   A = Δ + A',
//! ```
//!
//! and `T = Y X⁻¹` from the eigenvectors of the linear-response problem with
//! the same `A` and `B`. Closed-shell integrals, `(pq|rs)` in chemists'
//! notation, with the singlet and triplet blocks of Toulouse et al. 2011:
//!
//! | Matrix | Singlet | Triplet |
//! |---|---|---|
//! | `K` | `2(ia\|jb)` | 0 |
//! | `A'` | `2(ia\|jb) − (ij\|ab)` | `−(ij\|ab)` |
//! | `B` | `2(ia\|jb) − (ib\|ja)` | `−(ib\|ja)` |
//!
//! | Variant | Amplitudes | Energy | Source |
//! |---|---|---|---|
//! | dRPA | `¹T_d` from (`K`, `K`) | `½ tr(¹K ¹T_d)` | Toulouse 2011 |
//! | SOSEX | `¹T_d` | `½ tr(¹B ¹T_d)` | Toulouse 2011 |
//! | RPAx-II | `¹T_x`, `³T_x` from (`A'`, `B`) | `¼ tr(¹B ¹T_x) + ¾ tr(³B ³T_x)` | Toulouse 2011 |
//! | SO1 | `¹T_x`, `³T_x` | `½ tr(¹B (¹T_x − ³T_x))` | Szabo-Ostlund 1977; Toulouse 2011 |
//! | SO2 | `¹T_x` | `½ tr(¹K ¹T_x)` | Szabo-Ostlund 1977; Toulouse 2011 |
//! | RPAX2 | `¹T` from (`¹B`, `¹B`) | `½ tr(¹K ¹T)` | Heßelmann, PRA 85, 012517 (2012); Mussard, Szalay, Ángyán, arXiv:1503.00277, eqs. 10-11 |
//! | RPAx-I | coupling-constant integral of the RPAx singlet response | `½ ∫₀¹ dα tr[(¹Q_α − 1) ¹K]` | Ángyán 2011 |
//!
//! RPAx-II is the McLachlan–Ball RPAx (TDHF-kernel) plasmon energy:
//! `½ tr(B T)` of a channel is its plasmon energy `½ (Σ Ω − tr A)`, so
//! RPAx-II `= ½ [E_pl(S) + 3 E_pl(T)]`. [`RingProblem::rpax`] /
//! [`run_rpax`] evaluate it in that form with its parts (each channel's
//! plasmon and second-order term, smallest `Ω²`); it is CLI
//! `method.kind = "rpax"`, derived in
//! `book/src/18-rpa/07-rpax-plasmon.md#rpax-plasmon`. Its second-order term
//! is MP2 with exchange; the weight-free `E_pl(S) + 3 E_pl(T)` would give
//! twice MP2.
//!
//! `tr(XY)` is `Σ X∘Y` here: every matrix is symmetric. `Q_α = (X+Y)(X+Y)ᵀ`
//! at coupling `α` is `(A−B)^½ M^{−½} (A−B)^½` with
//! `M = (A−B)^½ (A+B) (A−B)^½`.
//!
//! An unrestricted reference uses the spin-orbital form of the same
//! expressions: the spin-conserving excitations carry `K = (ia|jb)`,
//! `A' = (ia|jb) − δ_στ (ij|ab)` and `B = (ia|jb) − δ_στ (ib|ja)`; the
//! spin-flip excitations carry no `K` and enter RPAx-II only. On a closed-shell
//! reference the spin-orbital energies equal the spin-adapted ones (a test
//! checks every variant). SO1 has no unrestricted form and is reported as
//! unavailable there.
//!
//! The implementation is dense: each channel is an `n × n` problem with
//! `n = n_occ·n_vir` (doubled for the unrestricted spin-conserving block),
//! O(n³) = O(N⁶) time and O(n²) memory. It is a reference implementation for
//! molecules of up to a few hundred excitations per channel, not a production
//! route.
//!
//! A channel whose `A − B` or `A + B` has a negative eigenvalue has no real
//! ring solution (an RPA instability). The smallest eigenvalues of both are
//! reported for every channel, and each variant that needs an unstable
//! channel is reported as unavailable with the reason instead of an energy.
//! Eigenvalues within
//! [`ZERO_MODE_TOL`](crate::exchange_variants::ZERO_MODE_TOL) of zero are
//! zero modes of a symmetry-broken reference and give the `Ω → 0` limit,
//! with a note in the result; SO2 and SO1 are unavailable when `A − B` and
//! `A + B` of the channel they use have one together, because its amplitude
//! has no unique limit. dRPA and SOSEX use the channel with `A − B = Δ` and
//! `A + B = Δ + 2K`, which is stable whenever the orbital gaps are positive.

use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::shell_pairs::Triangle;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_mp2::metric_factor::{signed_split, MetricFactor};
use ferric_mp2::mo_factors::MoPair;
use ferric_scf::{PreparedAux, ScfResult, Spin};
use ndarray::{s, Array1, Array2, Axis, Zip};

/// One RPA correlation-energy variant. See the module table for definitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RpaVariant {
    /// Direct RPA (dRPA-I): ring diagrams without exchange.
    Drpa,
    /// dRPA plus second-order screened exchange (Grüneis et al. 2009, ring-CCD form).
    Sosex,
    /// RPA with exchange kernel, direct interaction, coupling-constant integrated.
    RpaxI,
    /// RPA with exchange kernel and antisymmetrized interaction (ring CCD, McLachlan-Ball).
    RpaxII,
    /// Heßelmann's RPAX2: exchange-including ring amplitudes, direct interaction.
    Rpax2,
    /// Szabo-Ostlund variant 1 (closed shell only).
    So1,
    /// Szabo-Ostlund variant 2.
    So2,
}

impl RpaVariant {
    /// Every variant, in the order results are reported.
    pub const ALL: [RpaVariant; 7] = [
        RpaVariant::Drpa,
        RpaVariant::Sosex,
        RpaVariant::RpaxI,
        RpaVariant::RpaxII,
        RpaVariant::Rpax2,
        RpaVariant::So1,
        RpaVariant::So2,
    ];

    /// The lower-case name used by the Python binding and in results.
    pub fn as_str(&self) -> &'static str {
        match self {
            RpaVariant::Drpa => "drpa",
            RpaVariant::Sosex => "sosex",
            RpaVariant::RpaxI => "rpax-i",
            RpaVariant::RpaxII => "rpax-ii",
            RpaVariant::Rpax2 => "rpax2",
            RpaVariant::So1 => "so1",
            RpaVariant::So2 => "so2",
        }
    }

    /// Parse a name: the [`RpaVariant::as_str`] spelling, case-insensitive,
    /// with `_` accepted for `-`.
    pub fn parse(name: &str) -> Result<Self, FerricError> {
        let key = name.trim().to_ascii_lowercase().replace('_', "-");
        RpaVariant::ALL
            .iter()
            .copied()
            .find(|v| v.as_str() == key)
            .ok_or_else(|| {
                let names: Vec<&str> = RpaVariant::ALL.iter().map(|v| v.as_str()).collect();
                FerricError::General(format!(
                    "unknown RPA variant {name:?}; expected one of {}",
                    names.join(", ")
                ))
            })
    }

    /// Whether the variant's second-order term is MP2 (`true`) or direct
    /// MP2 (`false`, dRPA only).
    pub fn second_order_is_mp2(&self) -> bool {
        !matches!(self, RpaVariant::Drpa)
    }
}

/// Options of [`run_rpa_variants`].
#[derive(Clone, Debug)]
pub struct RpaVariantsConfig {
    /// Variants to evaluate, reported in [`RpaVariant::ALL`] order.
    pub variants: Vec<RpaVariant>,
    /// Lowest occupied orbitals (per spin) left uncorrelated.
    pub frozen_core: usize,
    /// Gauss-Legendre points on the coupling constant for RPAx-I.
    pub coupling_points: usize,
    /// Byte budget for the dense matrices; `None` resolves the process budget.
    pub memory_budget_bytes: Option<usize>,
}

impl Default for RpaVariantsConfig {
    fn default() -> Self {
        Self {
            variants: RpaVariant::ALL.to_vec(),
            frozen_core: 0,
            coupling_points: DEFAULT_COUPLING_POINTS,
            memory_budget_bytes: None,
        }
    }
}

/// Default Gauss-Legendre order for the RPAx-I coupling-constant integral
/// (Ángyán et al. 2011 use 8).
pub const DEFAULT_COUPLING_POINTS: usize = 8;

/// Positive-definiteness margin of the coupling-constant (RPAx-I) problems,
/// which never sit at a symmetry point (`α < 1` on every node).
const STABILITY_TOL: f64 = 1e-10;

/// Eigenvalues of `A ∓ B` within this many Eh of zero count as zero modes,
/// not instabilities. A symmetry-broken reference has exact zero modes: an
/// open-shell UHF has the spin rotation in its spin-flip block, and an
/// orbitally degenerate one (OH ²Π, Ne⁺ ²P) a rotation among the degenerate
/// orbitals in its spin-conserving block. A converged SCF puts them within
/// about 1e-5 Eh of zero (OH/cc-pVDZ: +1.2e-5 and −2.0e-5), and so does the
/// error of a fitting basis (OH/STO-3G in cc-pvdz-ri: −2.4e-5); a real
/// instability, like stretched H2's triplet, is orders of magnitude deeper.
pub const ZERO_MODE_TOL: f64 = 1e-4;

/// The stability of one ring channel at full coupling.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelStability {
    /// `"singlet-direct"`, `"singlet-exchange"`, `"triplet-exchange"`,
    /// `"singlet-rpax2"`, or the unrestricted `"spin-conserving-*"` /
    /// `"spin-flip-exchange"`.
    pub channel: String,
    /// Number of excitations in the channel.
    pub dim: usize,
    /// Smallest eigenvalue of `A − B` (Eh).
    pub min_eig_a_minus_b: f64,
    /// Smallest eigenvalue of `A + B` (Eh).
    pub min_eig_a_plus_b: f64,
    /// Eigenvalues of `A − B` within [`ZERO_MODE_TOL`] of zero.
    pub zero_modes_a_minus_b: usize,
    /// Eigenvalues of `A + B` within [`ZERO_MODE_TOL`] of zero.
    pub zero_modes_a_plus_b: usize,
    /// The largest absolute value among those eigenvalues (Eh); 0 without any.
    pub max_abs_zero_mode: f64,
    /// Where both matrices have zero modes, the smallest cosine between their
    /// null spaces: 1 for one shared vector, less for the spin rotation of a
    /// spin-contaminated UHF.
    pub zero_mode_overlap: Option<f64>,
    /// Zero modes that `A − B` and `A + B` have together: pairs of null
    /// vectors that are not orthogonal. Such a mode adds no energy, but its
    /// part of the amplitudes `T` depends on how the zero is reached, so SO2
    /// and SO1, which are not functions of the spectrum, refuse it.
    pub paired_zero_modes: usize,
    /// The ring equations have a real solution: no eigenvalue of `A − B` or
    /// `A + B` below `−ZERO_MODE_TOL`.
    pub stable: bool,
    /// Smallest `Ω²`, the lowest eigenvalue of `P^½ Q P^½` with `P` the
    /// positive definite one of `A ∓ B` and `Q` the other (the spectrum of
    /// `(A − B)(A + B)`). Negative on an unstable channel whose `A − B` or
    /// `A + B` is still positive definite; `None` when neither is (no real
    /// `Ω²` problem exists) and on the coupling-constant (RPAx-I) solves.
    pub min_omega_sq: Option<f64>,
}

impl ChannelStability {
    /// Zero modes of `A − B` and `A + B` together.
    #[must_use]
    pub fn zero_modes(&self) -> usize {
        self.zero_modes_a_minus_b + self.zero_modes_a_plus_b
    }

    /// What was set to zero, for the run's output; `None` without zero modes.
    #[must_use]
    pub fn zero_mode_note(&self) -> Option<String> {
        if !self.stable || self.zero_modes() == 0 {
            return None;
        }
        let (m, p) = (self.zero_modes_a_minus_b, self.zero_modes_a_plus_b);
        let mut note = format!(
            "{} channel: {m} zero mode(s) of A-B and {p} of A+B (a symmetry-broken reference: spin \
             rotation of an open-shell UHF, or degenerate open-shell orbitals), largest |lambda| \
             {:.1e} Eh",
            self.channel, self.max_abs_zero_mode
        );
        if let Some(c) = self.zero_mode_overlap {
            note.push_str(&format!(", set to zero in both; overlap {c:.4}"));
            if m != p {
                note.push_str("; their numbers differ");
            }
        }
        Some(note)
    }
}

/// Why `variant`, which contracts the amplitudes of `channel` with something
/// other than that channel's own `B`, has no unique value: with `ε` added to
/// `A − B` and `κε` to `A + B`, a paired zero mode has
/// `T = (1 − √κ)/(1 + √κ)` for `ε → 0`, anything from −1 to 1. `½ tr(B T)` does
/// not see it, because it is the plasmon energy.
fn ambiguous_amplitudes(
    stability: &[ChannelStability],
    channel: &str,
    variant: RpaVariant,
) -> Option<String> {
    let c = stability.iter().find(|c| c.channel == channel)?;
    (c.stable && c.paired_zero_modes > 0).then(|| {
        format!(
            "{} has no unique value: A-B and A+B of the {channel} channel share {} zero mode(s) \
             (degenerate open-shell orbitals, or another broken symmetry), whose amplitude depends \
             on how the zero is reached; RPAx and RPAx-II do not depend on it",
            variant.as_str(),
            c.paired_zero_modes
        )
    })
}

/// The energy of one variant, or why it has none.
#[derive(Clone, Debug, PartialEq)]
pub enum VariantOutcome {
    /// Correlation energy (Eh).
    Energy(f64),
    /// No energy: the reason (an unstable channel, or a closed-shell-only variant).
    Unavailable(String),
}

impl VariantOutcome {
    /// The energy, if any.
    pub fn energy(&self) -> Option<f64> {
        match self {
            VariantOutcome::Energy(e) => Some(*e),
            VariantOutcome::Unavailable(_) => None,
        }
    }
}

/// Result of [`run_rpa_variants`] / [`RingProblem::energies`].
#[derive(Clone, Debug)]
pub struct RpaVariantsResult {
    /// Reference (SCF) total energy, Eh. `0` from [`RingProblem::energies`].
    pub reference_energy: f64,
    /// Second-order singles energy of a ROHF reference, Eh, to be added to any
    /// variant's energy ([`ferric_scf::singles::rohf_singles_energy`]); `None`
    /// for every other reference and from [`RingProblem::energies`].
    pub e_singles: Option<f64>,
    /// Whether the spin-orbital (unrestricted) form was used.
    pub unrestricted: bool,
    /// One entry per requested variant, in [`RpaVariant::ALL`] order.
    pub variants: Vec<(RpaVariant, VariantOutcome)>,
    /// Every channel solved, with its stability.
    pub stability: Vec<ChannelStability>,
    /// Largest `|B + A T + T A + T B T|` over the solved channels.
    pub max_riccati_residual: f64,
    /// Caveats on the energies, such as zero modes of a symmetry-broken
    /// reference.
    pub notes: Vec<String>,
    /// Second-order MP2 and direct-MP2 energies from the same integrals (Eh).
    pub mp2: f64,
    /// Direct MP2 (the second-order term of dRPA), Eh.
    pub direct_mp2: f64,
}

impl RpaVariantsResult {
    /// The correlation energy of `v`, if it was requested and is available.
    pub fn energy(&self, v: RpaVariant) -> Option<f64> {
        self.variants
            .iter()
            .find(|(k, _)| *k == v)
            .and_then(|(_, o)| o.energy())
    }
}

/// One excitation space: orbital-energy gaps and the coupling blocks.
#[derive(Clone, Debug)]
pub struct RingChannel {
    /// Label stem, e.g. `"singlet"` or `"spin-flip"`.
    pub name: &'static str,
    /// `ε_a − ε_i` per excitation.
    pub delta: Array1<f64>,
    /// The direct coupling `K`; `None` where it vanishes (triplet, spin flip).
    pub k: Option<Array2<f64>>,
    /// `A'`: the exchange-including coupling added to `Δ` in `A`.
    pub a_x: Array2<f64>,
    /// `B` with exchange.
    pub b_x: Array2<f64>,
    /// Weight of `tr(B T_x)` in RPAx-II (¼ singlet, ¾ triplet; ¼ per
    /// unrestricted block).
    pub rpax_ii_weight: f64,
}

/// The integrals of one reference in ring-channel form.
#[derive(Clone, Debug)]
pub struct RingProblem {
    /// Spin-orbital (unrestricted) form.
    pub unrestricted: bool,
    /// The channel that carries `K` (closed-shell singlet, or the
    /// unrestricted spin-conserving block).
    pub direct: RingChannel,
    /// The closed-shell triplet, or the unrestricted spin-flip block.
    pub exchange_only: RingChannel,
}

/// A solved ring channel.
struct RingSolution {
    t: Array2<f64>,
    residual: f64,
    stability: ChannelStability,
    /// `½ (Σ_n Ω_n − tr A)`: the channel's plasmon energy, from the same
    /// eigenvalues the amplitudes are built from (equal to `½ tr(B T)`).
    plasmon: f64,
}

/// Eigen-decomposition `(w, v)` of a symmetric matrix.
fn eigh(m: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    ferric_core::linalg::eigh_dc(m, ferric_core::linalg::Uplo::Upper)
}

/// `(P^½, P^−½)` from the eigen-decomposition of a positive-definite `P`.
fn sqrt_pair(w: &[f64], v: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
    let mut vs = v.clone();
    let mut vi = v.clone();
    for (k, &wk) in w.iter().enumerate() {
        let r = wk.sqrt();
        vs.column_mut(k).mapv_inplace(|x| x * r);
        vi.column_mut(k).mapv_inplace(|x| x / r);
    }
    (vs.dot(&v.t()), vi.dot(&v.t()))
}

fn min_eig(m: &Array2<f64>) -> Result<f64, FerricError> {
    let w = ferric_core::linalg::eigvalsh_dc(m, ferric_core::linalg::Uplo::Upper)?;
    Ok(w.iter().copied().fold(f64::INFINITY, f64::min))
}

fn with_diag(m: &Array2<f64>, d: &Array1<f64>) -> Array2<f64> {
    let mut out = m.clone();
    for (k, &x) in d.iter().enumerate() {
        out[(k, k)] += x;
    }
    out
}

fn dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    Zip::from(a).and(b).fold(0.0, |acc, &x, &y| acc + x * y)
}

/// Elements one dense channel solve ([`solve_ring`], or [`ac_q`], which holds
/// less) has on the heap at its peak: [`RING_SOLVE_MATRICES`] `n × n` matrices
/// and the vectors beside them: LAPACK's `6 n` and its `5 n` integers, the
/// eigenvalues, and the null vectors of [`solve_paired_zeros`].
fn ring_solve_elems(n: usize) -> usize {
    n.saturating_mul(n)
        .saturating_mul(RING_SOLVE_MATRICES)
        .saturating_add(n.saturating_mul(24))
        .saturating_add(256)
}

/// Refuse a dense channel of `n` excitations whose solve, beside `held` elements
/// of the caller, does not fit in `have` bytes.
fn charge(label: &str, n: usize, held: usize, have: usize) -> Result<(), FerricError> {
    let need = ring_solve_elems(n).saturating_add(held).saturating_mul(8);
    if need > have {
        return Err(FerricError::General(format!(
            "rpa variants: {label} needs {:.2} GB ({RING_SOLVE_MATRICES} dense {n}x{n} matrices \
             and the {:.2} GB already held) over the memory budget ({:.2} GB); this dense \
             reference route suits small molecules only",
            need as f64 / 1e9,
            (held as f64) * 8.0 / 1e9,
            have as f64 / 1e9
        )));
    }
    Ok(())
}

/// Solve one channel for `T = Y X⁻¹`. `Ok(Err(stability))` when unstable.
///
/// With `P = A − B` positive definite, `S = P^½` and `S (A+B) S = Z Ω² Zᵀ`,
/// the eigenvectors scaled by `√Ω` are `X = ½(S Z + S⁻¹ Z Ω)` and
/// `Y = ½(S Z − S⁻¹ Z Ω)`. `T = Y X⁻¹` does not depend on the column
/// scaling, and this one stays regular at `Ω = 0`, so zero modes of `A + B`
/// cost nothing. Zero modes of `A − B` are handled by solving with `−B`
/// (which swaps `A − B` and `A + B`) and returning `−T`; those of both by
/// [`solve_paired_zeros`]. Eigenvalues within [`ZERO_MODE_TOL`] of zero are
/// set to zero, so a channel with zero modes carries a Riccati residual of
/// the size of that noise.
///
/// Every matrix is dropped once it is used up: the peak, at the third
/// eigensolve, is [`ring_solve_elems`]. The caller charges it.
fn solve_ring(
    label: String,
    delta: &Array1<f64>,
    a_coup: &Array2<f64>,
    b: &Array2<f64>,
) -> Result<Result<RingSolution, ChannelStability>, FerricError> {
    let n = delta.len();
    let a = with_diag(a_coup, delta);
    let (w_m, v_m) = eigh(&(&a - b))?;
    let (w_p, v_p) = eigh(&(&a + b))?;
    let min_of = |w: &[f64]| w.iter().copied().fold(f64::INFINITY, f64::min);
    let zeros = |w: &[f64]| w.iter().filter(|x| x.abs() <= ZERO_MODE_TOL).count();
    let max_zero = [&w_m, &w_p]
        .into_iter()
        .flatten()
        .map(|x| x.abs())
        .filter(|&x| x <= ZERO_MODE_TOL)
        .fold(0.0, f64::max);
    let (min_m, min_p) = (min_of(&w_m), min_of(&w_p));
    let mut stability = ChannelStability {
        channel: label,
        dim: n,
        min_eig_a_minus_b: min_m,
        min_eig_a_plus_b: min_p,
        zero_modes_a_minus_b: zeros(&w_m),
        zero_modes_a_plus_b: zeros(&w_p),
        max_abs_zero_mode: max_zero,
        zero_mode_overlap: None,
        paired_zero_modes: 0,
        stable: false,
        min_omega_sq: None,
    };
    if min_m.min(min_p) < -ZERO_MODE_TOL {
        // Report how deep the instability is: the lowest Ω² of P^½ Q P^½
        // when one of A ∓ B is still positive definite.
        let lowest = |w_pd: &[f64], v_pd: &Array2<f64>, w_o: &[f64], v_o: &Array2<f64>| {
            let (s_half, _) = sqrt_pair(w_pd, v_pd);
            min_eig(&sandwich(&s_half, rebuild(w_o, v_o)))
        };
        stability.min_omega_sq = if min_m > STABILITY_TOL {
            Some(lowest(&w_m, &v_m, &w_p, &v_p)?)
        } else if min_p > STABILITY_TOL {
            Some(lowest(&w_p, &v_p, &w_m, &v_m)?)
        } else {
            None
        };
        return Ok(Err(stability));
    }
    if min_m.max(min_p) <= ZERO_MODE_TOL {
        return solve_paired_zeros(stability, a, b, (w_m, v_m), (w_p, v_p)).map(Ok);
    }
    // Factor whichever of A ∓ B is better conditioned; sign = −1 swaps them.
    // It is well clear of zero, and the other has its zero modes set to
    // exactly zero: they are exact for a converged symmetry-broken reference,
    // and SCF noise of δ in them would otherwise move the energy by O(√δ)
    // through Ω.
    let (sign, w_pd, v_pd, w_o, v_o) = if min_m >= min_p {
        (1.0, w_m, v_m, w_p, v_p)
    } else {
        (-1.0, w_p, v_p, w_m, v_m)
    };
    let w_o: Vec<f64> = w_o
        .iter()
        .map(|&wk| if wk.abs() <= ZERO_MODE_TOL { 0.0 } else { wk })
        .collect();
    let other = rebuild(&w_o, &v_o);
    drop(v_o);
    stability.stable = true;
    let (s_half, s_inv_half) = sqrt_pair(&w_pd, &v_pd);
    drop(v_pd);
    let (w, z) = eigh(&sandwich(&s_half, other))?;
    stability.min_omega_sq = Some(w.iter().copied().fold(f64::INFINITY, f64::min));
    let sum_omega: f64 = w.iter().map(|&wk| wk.max(0.0).sqrt()).sum();
    let plasmon = 0.5 * (sum_omega - a.diag().sum());
    let sz = s_half.dot(&z);
    drop(s_half);
    let mut siz = s_inv_half.dot(&z);
    drop((s_inv_half, z));
    for (k, &wk) in w.iter().enumerate() {
        let om = wk.max(0.0).sqrt();
        siz.column_mut(k).mapv_inplace(|x| x * om);
    }
    let (t, residual) = ring_amplitudes((sz, siz), 0.5, sign, &a, b)?;
    Ok(Ok(RingSolution {
        t,
        residual,
        stability,
        plasmon,
    }))
}

/// `S M S`, with `M` and the first product freed on the way.
fn sandwich(s: &Array2<f64>, m: Array2<f64>) -> Array2<f64> {
    let sm = s.dot(&m);
    drop(m);
    sm.dot(s)
}

/// `T = sign · Y X⁻¹`, symmetrized, and its largest Riccati residual
/// `|B + A T + T A + T B T|`, from `X + Y` and `X − Y`, where
/// `X = scale · ((X + Y) + (X − Y))`. Holds five matrices beside `a` and `b`.
fn ring_amplitudes(
    (plus, minus): (Array2<f64>, Array2<f64>),
    scale: f64,
    sign: f64,
    a: &Array2<f64>,
    b: &Array2<f64>,
) -> Result<(Array2<f64>, f64), FerricError> {
    use ndarray_linalg::InverseInto;
    let (mut x, mut y) = (plus, minus);
    Zip::from(&mut x).and(&mut y).for_each(|x, y| {
        let (p, m) = (*x, *y);
        *x = (p + m) * scale;
        *y = (p - m) * scale;
    });
    let x_inv = x
        .inv_into()
        .map_err(|e| FerricError::Lapack(format!("ring amplitudes: X is singular: {e}")))?;
    let t_raw = y.dot(&x_inv) * sign;
    drop((x_inv, y));
    let t = (&t_raw + &t_raw.t()) * 0.5;
    drop(t_raw);
    let mut r = b + &a.dot(&t);
    r += &t.dot(a);
    let bt = b.dot(&t);
    r += &t.dot(&bt);
    let residual = r.iter().fold(0.0f64, |m, &x| m.max(x.abs()));
    Ok((t, residual))
}

/// Two null vectors of `A ∓ B` with a smaller cosine count as orthogonal.
const PAIRED_COS_MIN: f64 = 1e-6;

/// A channel where both `P = A − B` and `Q = A + B` have zero modes, their
/// eigenvalues within [`ZERO_MODE_TOL`] of zero set to exactly zero in each.
/// The energy is `½ (Σ Ω − ½ tr(P + Q))` of the matrices so changed.
///
/// It is the `ε → 0` limit of `A + ε`. The null vectors, paired by the
/// singular value decomposition `V₋ᵀ V₊ = G C Hᵀ`, have `Ω = ε / c` each,
/// with `X − Y ∝ V₋ g` and `X + Y ∝ V₊ h` of equal weight, which gives the `T`
/// returned. With unequal shifts of `A ∓ B` the energy is the same and `T` is
/// not (see [`ChannelStability::paired_zero_modes`]). One shared vector has
/// `c = 1`, `Y = 0`; the spin rotation of a spin-contaminated UHF has `c < 1`,
/// and `B` does not vanish on it. A null vector orthogonal to the other space
/// stands alone: `Y = ±X`.
/// Derivation: `book/src/18-rpa/07-rpax-plasmon.md#rpax-plasmon-zero-modes`.
fn solve_paired_zeros(
    mut stability: ChannelStability,
    a: Array2<f64>,
    b: &Array2<f64>,
    (w_m, v_m): (Vec<f64>, Array2<f64>),
    (w_p, v_p): (Vec<f64>, Array2<f64>),
) -> Result<RingSolution, FerricError> {
    use ndarray_linalg::SVD;
    let n = a.nrows();
    let zeroed = |w: &[f64]| -> Vec<f64> {
        w.iter()
            .map(|&x| if x.abs() <= ZERO_MODE_TOL { 0.0 } else { x })
            .collect()
    };
    let null = |w: &[f64], v: &Array2<f64>| {
        let cols: Vec<usize> = (0..n).filter(|&k| w[k] == 0.0).collect();
        v.select(Axis(1), &cols)
    };
    let (w_m, w_p) = (zeroed(&w_m), zeroed(&w_p));
    let (null_m, null_p) = (null(&w_m, &v_m), null(&w_p, &v_p));
    let trace = 0.5 * (w_m.iter().sum::<f64>() + w_p.iter().sum::<f64>());
    let root: Vec<f64> = w_m.iter().map(|x| x.sqrt()).collect();
    let s = rebuild(&root, &v_m);
    drop(v_m);
    let q = rebuild(&w_p, &v_p);
    drop(v_p);

    let (g, cos, ht) = null_m
        .t()
        .dot(&null_p)
        .svd(true, true)
        .map_err(|e| FerricError::Lapack(format!("ring zero modes: {e}")))?;
    let (g, ht) = (g.expect("U was asked for"), ht.expect("Vt was asked for"));
    let paired = cos.iter().filter(|&&c| c > PAIRED_COS_MIN).count();
    let nulls = null_m.ncols() + null_p.ncols() - paired;
    let (null_m, null_p) = (null_m.dot(&g), null_p.dot(&ht.t()));

    // The null space of S Q S has dimension `nulls` and is `eigh`'s first
    // columns; the rest have Ω > 0 and need no inverse of S.
    let sq = s.dot(&q);
    let sqs = sq.dot(&s);
    drop(sq);
    let (w, z) = eigh(&sqs)?;
    drop(sqs);
    let omega: Vec<f64> = w[nulls..].iter().map(|x| x.max(0.0).sqrt()).collect();
    let mut plus = Array2::<f64>::zeros((n, n));
    let mut minus = Array2::<f64>::zeros((n, n));
    plus.slice_mut(s![.., nulls..])
        .assign(&s.dot(&z.slice(s![.., nulls..])));
    drop((s, z));
    let q_plus = q.dot(&plus.slice(s![.., nulls..]));
    drop(q);
    for (k, &om) in omega.iter().enumerate() {
        if om > 0.0 {
            minus
                .column_mut(nulls + k)
                .assign(&(&q_plus.column(k) / om));
        }
    }
    drop(q_plus);
    // Pairs first, then the lone null vectors of A − B, then those of A + B.
    minus.slice_mut(s![.., ..null_m.ncols()]).assign(&null_m);
    plus.slice_mut(s![.., ..paired])
        .assign(&null_p.slice(s![.., ..paired]));
    plus.slice_mut(s![.., null_m.ncols()..nulls])
        .assign(&null_p.slice(s![.., paired..]));

    let (t, residual) = ring_amplitudes((plus, minus), 1.0, 1.0, &a, b)?;
    stability.stable = true;
    stability.min_omega_sq = Some(0.0);
    stability.paired_zero_modes = paired;
    stability.zero_mode_overlap = Some(cos.iter().copied().fold(1.0, f64::min));
    Ok(RingSolution {
        t,
        residual,
        stability,
        plasmon: 0.5 * (omega.iter().sum::<f64>() - trace),
    })
}

/// `V diag(w) Vᵀ` from an eigen-decomposition.
fn rebuild(w: &[f64], v: &Array2<f64>) -> Array2<f64> {
    let mut vw = v.clone();
    for (k, &wk) in w.iter().enumerate() {
        vw.column_mut(k).mapv_inplace(|x| x * wk);
    }
    vw.dot(&v.t())
}

/// `Q_α = (A−B)^½ M^{−½} (A−B)^½` at coupling `alpha`, or `Err(stability)`.
fn ac_q(
    label: String,
    delta: &Array1<f64>,
    a_coup: &Array2<f64>,
    b: &Array2<f64>,
    alpha: f64,
) -> Result<Result<Array2<f64>, ChannelStability>, FerricError> {
    let n = delta.len();
    let a = with_diag(&a_coup.mapv(|x| alpha * x), delta);
    let bs = b.mapv(|x| alpha * x);
    let apb = &a + &bs;
    let amb = &a - &bs;
    drop((a, bs));
    let (w_m, v_m) = eigh(&amb)?;
    drop(amb);
    let min_amb = w_m.iter().copied().fold(f64::INFINITY, f64::min);
    let min_apb = min_eig(&apb)?;
    if min_amb <= STABILITY_TOL || min_apb <= STABILITY_TOL {
        return Ok(Err(ChannelStability {
            channel: label,
            dim: n,
            min_eig_a_minus_b: min_amb,
            min_eig_a_plus_b: min_apb,
            zero_modes_a_minus_b: 0,
            zero_modes_a_plus_b: 0,
            max_abs_zero_mode: 0.0,
            zero_mode_overlap: None,
            paired_zero_modes: 0,
            stable: false,
            min_omega_sq: None,
        }));
    }
    let (s_half, _) = sqrt_pair(&w_m, &v_m);
    drop(v_m);
    let m = sandwich(&s_half, apb);
    let (w, z) = eigh(&m)?;
    drop(m);
    let mut zs = z;
    for k in 0..n {
        let r = w[k].sqrt().sqrt();
        zs.column_mut(k).mapv_inplace(|x| x / r);
    }
    let m_inv_half = zs.dot(&zs.t());
    drop(zs);
    Ok(Ok(sandwich(&s_half, m_inv_half)))
}

/// Why RPAx-I has no energy when the full-coupling channel `channel` has a
/// negative eigenvalue of `A − B` or `A + B`, if it has one.
fn endpoint_instability(stability: &[ChannelStability], channel: &str) -> Option<String> {
    stability
        .iter()
        .find(|c| c.channel == channel)
        .filter(|c| c.min_eig_a_minus_b.min(c.min_eig_a_plus_b) < -ZERO_MODE_TOL)
        .map(|c| {
            format!(
                "the coupling-constant path crosses an instability before α = 1: {}",
                unstable_reason(c)
            )
        })
}

/// The slot of a channel no requested variant reads.
fn not_wanted<T>() -> Result<T, String> {
    Err("not requested".to_string())
}

fn unstable_reason(s: &ChannelStability) -> String {
    let what = if s.min_eig_a_minus_b.min(s.min_eig_a_plus_b) < -ZERO_MODE_TOL {
        "unstable"
    } else {
        "singular (A-B and A+B both have a null vector)"
    };
    format!(
        "{} channel {what}: min eig(A-B) = {:.3e}, min eig(A+B) = {:.3e} Eh",
        s.channel, s.min_eig_a_minus_b, s.min_eig_a_plus_b
    )
}

/// Gauss-Legendre nodes and weights on [0, 1].
fn gl_unit(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (x, w) = crate::quadrature::gl_nodes_weights(n);
    (
        x.iter().map(|&xi| 0.5 * (xi + 1.0)).collect(),
        w.iter().map(|&wi| 0.5 * wi).collect(),
    )
}

impl RingProblem {
    /// The same problem with every two-electron block scaled by `lambda`.
    /// `E(λ)/λ²` tends to the second-order energy as `λ → 0`.
    pub fn scaled(&self, lambda: f64) -> Self {
        let sc = |c: &RingChannel| RingChannel {
            name: c.name,
            delta: c.delta.clone(),
            k: c.k.as_ref().map(|k| k.mapv(|x| lambda * x)),
            a_x: c.a_x.mapv(|x| lambda * x),
            b_x: c.b_x.mapv(|x| lambda * x),
            rpax_ii_weight: c.rpax_ii_weight,
        };
        Self {
            unrestricted: self.unrestricted,
            direct: sc(&self.direct),
            exchange_only: sc(&self.exchange_only),
        }
    }

    fn k(&self) -> &Array2<f64> {
        self.direct
            .k
            .as_ref()
            .expect("the direct channel carries K by construction")
    }

    fn pair_denominators(&self) -> Array2<f64> {
        let d = &self.direct.delta;
        let n = d.len();
        Array2::from_shape_fn((n, n), |(p, q)| d[p] + d[q])
    }

    /// Second-order energies `(MP2, direct MP2)` = `(−½ Σ K∘B/D, −½ Σ K∘K/D)`.
    pub fn second_order(&self) -> (f64, f64) {
        let dd = self.pair_denominators();
        let k = self.k();
        let mp2 = -0.5
            * Zip::from(k)
                .and(&self.direct.b_x)
                .and(&dd)
                .fold(0.0, |acc, &kk, &bb, &d| acc + kk * bb / d);
        let dmp2 = -0.5
            * Zip::from(k)
                .and(&dd)
                .fold(0.0, |acc, &kk, &d| acc + kk * kk / d);
        (mp2, dmp2)
    }

    /// Evaluate the requested variants against the process memory budget.
    pub fn energies(
        &self,
        variants: &[RpaVariant],
        coupling_points: usize,
    ) -> Result<RpaVariantsResult, FerricError> {
        self.energies_within(variants, coupling_points, None)
    }

    /// [`RingProblem::energies`] with the dense solves checked against
    /// `memory_budget_bytes` (`None` resolves the process budget).
    pub fn energies_within(
        &self,
        variants: &[RpaVariant],
        coupling_points: usize,
        memory_budget_bytes: Option<usize>,
    ) -> Result<RpaVariantsResult, FerricError> {
        let budget = ferric_core::memory::resolve_budget_bytes(memory_budget_bytes);
        let want = |v: RpaVariant| variants.contains(&v);
        let mut stability = Vec::new();
        let mut residual = 0.0f64;
        let tag = |stem: &str, kind: &str| format!("{stem}-{kind}");
        let mut record = |sol: Result<RingSolution, ChannelStability>,
                          stability: &mut Vec<ChannelStability>|
         -> Result<Array2<f64>, String> {
            match sol {
                Ok(s) => {
                    residual = residual.max(s.residual);
                    stability.push(s.stability);
                    Ok(s.t)
                }
                Err(st) => {
                    let why = unstable_reason(&st);
                    stability.push(st);
                    Err(why)
                }
            }
        };
        let d = &self.direct;
        let k = self.k();

        // Every solve is charged beside the channel blocks and the amplitudes
        // still wanted. Each variant's energy is taken as soon as its amplitudes
        // exist, so only SO1 (which subtracts the triplet's from the singlet's)
        // keeps one set through another solve.
        let x = &self.exchange_only;
        let blocks = held_elems(d.delta.len(), x.delta.len());
        let solve = |c: &RingChannel, kind: &str, (a, b): (&Array2<f64>, &Array2<f64>), kept| {
            let label = tag(c.name, kind);
            charge(&label, c.delta.len(), blocks + kept, budget)?;
            solve_ring(label, &c.delta, a, b)
        };
        let half_dot = |m: &Array2<f64>, t: &Array2<f64>| 0.5 * dot(m, t);

        let direct = if want(RpaVariant::Drpa) || want(RpaVariant::Sosex) {
            let t = record(solve(d, "direct", (k, k), 0)?, &mut stability);
            t.map(|t| (half_dot(k, &t), half_dot(&d.b_x, &t)))
        } else {
            not_wanted()
        };
        // RPAx-I reads the full-coupling exchange channel for its zero modes and
        // for an instability at the end of its integration path.
        let so1_ok = !self.unrestricted;
        let need_so1 = want(RpaVariant::So1) && so1_ok;
        let need_x1 = want(RpaVariant::RpaxII)
            || want(RpaVariant::So1)
            || want(RpaVariant::So2)
            || want(RpaVariant::RpaxI);
        // (SO2, the RPAx-II trace, the amplitudes if SO1 wants them)
        let singlet = if need_x1 {
            let t = record(solve(d, "exchange", (&d.a_x, &d.b_x), 0)?, &mut stability);
            t.map(|t| (half_dot(k, &t), dot(&d.b_x, &t), need_so1.then_some(t)))
        } else {
            not_wanted()
        };
        // (the RPAx-II trace, SO1's energy)
        let triplet = if want(RpaVariant::RpaxII) || need_so1 {
            let t1 = singlet.as_ref().ok().and_then(|s| s.2.as_ref());
            let kept = t1.map_or(0, Array2::len);
            let t = record(
                solve(x, "exchange", (&x.a_x, &x.b_x), kept)?,
                &mut stability,
            );
            t.map(|t| {
                let so1 = t1.map(|t1| {
                    let sum = Zip::from(&d.b_x)
                        .and(t1)
                        .and(&t)
                        .fold(0.0, |acc, &b, &t1, &t3| acc + b * (t1 - t3));
                    0.5 * sum
                });
                (dot(&x.b_x, &t), so1)
            })
        } else {
            not_wanted()
        };
        let singlet = singlet.map(|(so2, trace, _)| (so2, trace));
        let rpax2 = if want(RpaVariant::Rpax2) {
            let t = record(solve(d, "rpax2", (&d.b_x, &d.b_x), 0)?, &mut stability);
            t.map(|t| half_dot(k, &t))
        } else {
            not_wanted()
        };

        let sums = RingSums {
            direct,
            singlet,
            triplet,
            rpax2,
        };
        let held = (blocks, budget);
        let mut out = Vec::new();
        for v in RpaVariant::ALL {
            if !want(v) {
                continue;
            }
            let res = self.variant_energy(v, &sums, coupling_points, held, &mut stability)?;
            out.push((
                v,
                match res {
                    Ok(e) => VariantOutcome::Energy(e),
                    Err(why) => VariantOutcome::Unavailable(why),
                },
            ));
        }
        let mut notes = Vec::new();
        notes.extend(
            stability
                .iter()
                .filter_map(ChannelStability::zero_mode_note),
        );
        let x1_zero = stability
            .iter()
            .any(|c| c.channel == tag(d.name, "exchange") && c.zero_modes() > 0);
        if want(RpaVariant::RpaxI) && x1_zero {
            notes.push(format!(
                "RPAx-I: the coupling-constant integrand is singular at α = 1 (zero mode); \
                 {coupling_points} Gauss-Legendre points converge slowly there, so compare \
                 a larger coupling_points before relying on it"
            ));
        }
        let (mp2, direct_mp2) = self.second_order();
        Ok(RpaVariantsResult {
            reference_energy: 0.0,
            e_singles: None,
            unrestricted: self.unrestricted,
            variants: out,
            stability,
            max_riccati_residual: residual,
            notes,
            mp2,
            direct_mp2,
        })
    }

    /// The energy of the variant `v` from the traces `sums`, or why it has none.
    /// RPAx-I integrates here, its solves charged beside `held`, the elements of
    /// the channel blocks and the budget.
    fn variant_energy(
        &self,
        v: RpaVariant,
        sums: &RingSums,
        coupling_points: usize,
        held: (usize, usize),
        stability: &mut Vec<ChannelStability>,
    ) -> Result<Result<f64, String>, FerricError> {
        let RingSums {
            direct,
            singlet,
            triplet,
            rpax2,
        } = sums;
        let (d, x) = (&self.direct, &self.exchange_only);
        Ok(match v {
            RpaVariant::Drpa => direct.clone().map(|e| e.0),
            RpaVariant::Sosex => direct.clone().map(|e| e.1),
            RpaVariant::So2 => {
                match ambiguous_amplitudes(stability, &format!("{}-exchange", d.name), v) {
                    Some(why) => Err(why),
                    None => singlet.clone().map(|e| e.0),
                }
            }
            RpaVariant::Rpax2 => rpax2.clone(),
            RpaVariant::RpaxII => match (singlet, triplet) {
                (Ok((_, t1)), Ok((t3, _))) => Ok(d.rpax_ii_weight * t1 + x.rpax_ii_weight * t3),
                (Err(e), _) | (_, Err(e)) => Err(e.clone()),
            },
            RpaVariant::So1 if self.unrestricted => {
                Err("SO1 is defined for a closed-shell (restricted) reference only".to_string())
            }
            // ½ tr(¹B ¹T) is the singlet's plasmon energy; ½ tr(¹B ³T) is
            // no channel's.
            RpaVariant::So1 => match (singlet, triplet) {
                (Ok(_), Ok((_, so1))) => {
                    match ambiguous_amplitudes(stability, &format!("{}-exchange", x.name), v) {
                        Some(why) => Err(why),
                        None => Ok(so1.expect("the singlet amplitudes were kept for SO1")),
                    }
                }
                (Err(e), _) | (_, Err(e)) => Err(e.clone()),
            },
            // The path α ∈ [0, 1] ends at the full-coupling exchange
            // channel. A negative eigenvalue there means A ∓ B went
            // indefinite somewhere on the path, whether or not a
            // quadrature node lands past that point. A null vector
            // reached from the stable side still has an integral.
            RpaVariant::RpaxI => {
                match endpoint_instability(stability, &format!("{}-exchange", d.name)) {
                    Some(why) => Err(why),
                    None => self.rpax_i(coupling_points, held, stability)?,
                }
            }
        })
    }

    /// RPAx-I: `½ Σ_k w_k [tr(Q_{α_k} K) − tr K]` on Gauss-Legendre nodes.
    fn rpax_i(
        &self,
        points: usize,
        (blocks, budget): (usize, usize),
        stability: &mut Vec<ChannelStability>,
    ) -> Result<Result<f64, String>, FerricError> {
        if points == 0 {
            return Err(FerricError::General(
                "rpa variants: coupling_points must be at least 1".into(),
            ));
        }
        let d = &self.direct;
        let k = self.k();
        let tr_k: f64 = k.diag().sum();
        let (nodes, weights) = gl_unit(points);
        let mut e = 0.0;
        for (&alpha, &w) in nodes.iter().zip(&weights) {
            let label = format!("{}-exchange(alpha={alpha:.4})", d.name);
            charge(&label, d.delta.len(), blocks, budget)?;
            match ac_q(label, &d.delta, &d.a_x, &d.b_x, alpha)? {
                Ok(q) => e += w * 0.5 * (dot(&q, k) - tr_k),
                Err(st) => {
                    let why = unstable_reason(&st);
                    stability.push(st);
                    return Ok(Err(why));
                }
            }
        }
        Ok(Ok(e))
    }
}

/// The traces of the ring solves of [`RingProblem::energies_within`], each `Err`
/// with the reason where its channel is unstable or not wanted.
struct RingSums {
    /// dRPA, SOSEX.
    direct: Result<(f64, f64), String>,
    /// SO2, the singlet's RPAx-II trace.
    singlet: Result<(f64, f64), String>,
    /// The triplet's RPAx-II trace, SO1 when it is wanted.
    triplet: Result<(f64, Option<f64>), String>,
    rpax2: Result<f64, String>,
}

/// One channel of the RPAx plasmon energy ([`RingProblem::rpax`]).
#[derive(Clone, Debug)]
pub struct RpaxChannel {
    /// The channel's label, as in [`ChannelStability::channel`]
    /// (`"singlet-exchange"`, `"triplet-exchange"`, or the unrestricted
    /// `"spin-conserving-exchange"` / `"spin-flip-exchange"`).
    pub channel: String,
    /// Weight of the channel in `E_RPAx`: ½ singlet, 3/2 triplet (the
    /// McLachlan–Ball ½ times the multiplicity), ½ per unrestricted block.
    pub weight: f64,
    /// Plasmon energy `½ (Σ_n Ω_n − tr A)` (Eh); `None` when the channel is
    /// unstable (see [`RpaxChannel::stability`]), never a NaN.
    pub plasmon: Option<f64>,
    /// The channel's second-order term `−½ Σ_pq B_pq² / (Δ_p + Δ_q)` (Eh).
    pub second_order: f64,
    /// Stability of the channel, with its smallest `Ω²`.
    pub stability: ChannelStability,
}

/// The RPAx (TDHF-kernel) correlation energy of [`RingProblem::rpax`].
#[derive(Clone, Debug)]
#[must_use]
pub struct RpaxResult {
    /// Reference (SCF) total energy, Eh. `0` from [`RingProblem::rpax`].
    pub reference_energy: f64,
    /// Second-order singles energy of a ROHF reference, Eh
    /// ([`ferric_scf::singles::rohf_singles_energy`]), not in `e_corr`; `None`
    /// for every other reference and from [`RingProblem::rpax`].
    pub e_singles: Option<f64>,
    /// Whether the spin-orbital (unrestricted) form was used.
    pub unrestricted: bool,
    /// The exchange channel of the direct block (singlet), then the
    /// exchange-only block (triplet).
    pub channels: Vec<RpaxChannel>,
    /// `E_RPAx = Σ_c weight_c · plasmon_c` (closed shell
    /// `½ [E_pl(S) + 3 E_pl(T)]`); `None` when a channel is unstable.
    pub e_corr: Option<f64>,
    /// `Σ_c weight_c · second_order_c`: the second-order term of `E_RPAx`,
    /// which equals [`RpaxResult::mp2`] (MP2 with exchange) identically.
    pub second_order: f64,
    /// MP2 with exchange from the same integrals (Eh).
    pub mp2: f64,
}

impl RpaxResult {
    /// The correlation energy, or an error naming every unstable channel
    /// and its smallest `Ω²`.
    pub fn energy(&self) -> Result<f64, FerricError> {
        self.e_corr.ok_or_else(|| {
            let why: Vec<String> = self
                .channels
                .iter()
                .filter(|c| c.plasmon.is_none())
                .map(|c| {
                    let w2 = c
                        .stability
                        .min_omega_sq
                        .map_or("undefined".to_string(), |w| format!("{w:.3e}"));
                    format!("{}; min Omega^2 = {w2}", unstable_reason(&c.stability))
                })
                .collect();
            FerricError::General(format!(
                "rpax: the reference is unstable in the RPAx kernel, so the plasmon energy \
                 has no real value: {}",
                why.join("; ")
            ))
        })
    }

    /// Reference plus correlation energy (with the singles energy of a ROHF
    /// reference), when the correlation energy exists.
    pub fn total_energy(&self) -> Option<f64> {
        self.e_corr
            .map(|e| self.reference_energy + e + self.e_singles.unwrap_or(0.0))
    }
}

/// Elements of the channel blocks a [`RingProblem`] holds (`K`, `A'`, `B` of
/// the direct block, `A'`, `B` of the exchange-only one, and the gaps) for
/// `n` direct and `m` exchange-only excitations.
fn held_elems(n: usize, m: usize) -> usize {
    let sq = |x: usize| x.saturating_mul(x);
    sq(n)
        .saturating_mul(3)
        .saturating_add(sq(m).saturating_mul(2))
        .saturating_add(n)
        .saturating_add(m)
}

/// Dense `n × n` matrices one [`solve_ring`] holds at its peak: `A`, the two
/// square roots and the matrix to diagonalize, with the solver's copy, its
/// workspace of two and the eigenvectors. Measured in
/// `tests/rpax_peak_matches_the_heap.rs`.
const RING_SOLVE_MATRICES: usize = 8;

/// Peak bytes of a closed-shell [`run_rpax`] with `no` active occupied, `nv`
/// virtual orbitals and `naux` fitting functions under `op`: the larger of
/// building the ring problem (`construction_peak_bytes`) and the channel
/// solve (the held blocks plus one channel's dense eigensolve). For a
/// refusal before the SCF; [`run_rpax`] charges the same terms. RI route:
/// the factor terms are `naux · (ov + o² + v²)` (the `(P|ab)` band, `naux ·
/// v²`, is the largest), small next to the dense `(ov)²` blocks.
pub fn rpax_peak_bytes(no: usize, nv: usize, naux: usize, op: Operator) -> usize {
    rpax_peak_bytes_dims(&[(no, nv)], naux, op)
}

/// [`rpax_peak_bytes`] for per-spin active `(occupied, virtual)` counts
/// `dims`: one entry (restricted) or two, alpha then beta (unrestricted, whose
/// spin-conserving and spin-flip channels have `n` and `m` excitations,
/// `excitation_counts`; the channel solve holds its dense matrices for the
/// larger of them).
pub fn rpax_peak_bytes_dims(dims: &[(usize, usize)], naux: usize, op: Operator) -> usize {
    let (n, m) = excitation_counts(dims);
    let build = construction_peak_bytes(dims, naux, op);
    let widest = n.max(m);
    let solve = held_elems(n, m)
        .saturating_add(ring_solve_elems(widest))
        .saturating_mul(8);
    build.max(solve)
}

/// [`rpax_peak_bytes_dims`] of the open-shell [`rpax_on_uhf`] run from the
/// molecule and the basis sizes alone, for a driver to call BEFORE the
/// reference SCF: the occupied counts are the electron counts of `mol` and
/// its multiplicity less `frozen_core`, the virtuals fill `nbas`. A linearly
/// dependent basis can be refused here and admitted after the SCF, never the
/// reverse.
///
/// # Errors
///
/// An inconsistent electron count, a frozen core that leaves nothing to
/// correlate, or a peak over `budget_bytes`.
pub fn rpax_preflight_uhf(
    mol: &Molecule,
    nbas: usize,
    naux: usize,
    frozen_core: usize,
    op: Operator,
    budget_bytes: usize,
) -> Result<(), FerricError> {
    let spaces = ferric_core::orbitals::OrbitalSpaces::unrestricted(mol, [nbas; 2], frozen_core)?;
    let dims = spaces.alpha_beta()?.map(|s| (s.nocc, s.nvir));
    ferric_core::memory::check_alloc(
        &format!("rpax (active occupied, virtual per spin {dims:?}, naux {naux})"),
        rpax_peak_bytes_dims(&dims, naux, op),
        budget_bytes,
    )
}

/// The open-shell RPAx of the CLI and Python drivers, the sibling of the
/// closed-shell `run_rpax` call on an RHF reference: RI [`run_rpax`] under
/// `op` on the system `aux` was prepared on, `scf` checked against it
/// ([`PreparedAux::check_reference`]).
///
/// The reference must be a converged UHF result
/// ([`ferric_scf::semicanonical::require_converged_uhf`]). The ring problem
/// builder also takes ROHF (semicanonicalized) orbitals and Kohn-Sham
/// results; their exchange kernel does not make the `f_ia` terms vanish, so
/// this entry refuses them.
pub fn rpax_on_uhf(
    aux: &PreparedAux<'_>,
    op: Operator,
    scf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<RpaxResult, FerricError> {
    let sys = aux.system();
    aux.check_reference(scf)?;
    ferric_scf::semicanonical::require_converged_uhf(scf, "rpax (open shell)")?;
    run_rpax(
        sys.mol(),
        sys.basis(),
        RingIntegrals::Ri(aux.basis()),
        op,
        scf,
        frozen_core,
        memory_budget_bytes,
    )
}

impl RingProblem {
    /// The same problem with `other`'s interaction blocks (`K`, `A'`, `B`)
    /// subtracted; the gaps are kept. The blocks are linear in the
    /// interaction, so the problems built from the Coulomb and the terfc RI
    /// factors of the same orbitals give the terf problem as their
    /// difference (the signed-factor form of [`ferric_mp2::rimp2::SignedBOv`]).
    fn subtract_interaction(mut self, other: &RingProblem) -> Self {
        let sub = |c: &mut RingChannel, o: &RingChannel| {
            if let (Some(k), Some(ko)) = (c.k.as_mut(), o.k.as_ref()) {
                *k -= ko;
            }
            c.a_x -= &o.a_x;
            c.b_x -= &o.b_x;
        };
        sub(&mut self.direct, &other.direct);
        sub(&mut self.exchange_only, &other.exchange_only);
        self
    }

    /// The RPAx (TDHF-kernel) correlation energy by the plasmon formula,
    /// `E_RPAx = ½ Σ_c g_c · ½ (Σ_n Ω_n^c − tr A_c)` over the singlet
    /// (`g = 1`) and triplet (`g = 3`) channels of the exchange kernel
    /// (`A + B = Δ + 4J − J' − X'`, `A − B = Δ − J' + X'` singlet;
    /// `A + B = Δ − J' − X'`, `A − B = Δ − J' + X'` triplet;
    /// `J = (ia|jb)`, `J' = (ij|ab)`, `X' = (ib|ja)`). The outer ½ is the
    /// McLachlan–Ball normalization that makes the second-order term MP2
    /// with exchange; `Σ_c g_c E_pl(c)` alone counts it twice. This is
    /// [`RpaVariant::RpaxII`] (`½ tr(B T)` is a channel's plasmon energy)
    /// with its parts reported. Derivation:
    /// `book/src/18-rpa/07-rpax-plasmon.md#rpax-plasmon`.
    ///
    /// The channel blocks already held and the dense solve of one channel
    /// are charged to the memory pool (`MemoryPlan::from_global_pool` under
    /// `memory_budget_bytes`), and the call is refused over budget: a dense
    /// `(o v)²` eigensolve has no smaller tier to fall back to.
    pub fn rpax(&self, memory_budget_bytes: Option<usize>) -> Result<RpaxResult, FerricError> {
        use ferric_core::memory::plan::{Lifetime, MemoryPlan};
        let (nd, nx) = (self.direct.delta.len(), self.exchange_only.delta.len());
        let n = nd.max(nx);
        let mut plan = MemoryPlan::from_global_pool(
            memory_budget_bytes,
            format!("RPAx plasmon energy ({n} excitations per channel)"),
        );
        plan.reserve(
            "ring channel blocks (held)",
            held_elems(nd, nx),
            Lifetime::Resident,
        );
        plan.reserve(
            "one channel's dense eigensolve",
            ring_solve_elems(n),
            Lifetime::Transient,
        );
        let _charge = plan.commit()?;
        let mut channels = Vec::with_capacity(2);
        for c in [&self.direct, &self.exchange_only] {
            let label = format!("{}-exchange", c.name);
            let (plasmon, stability) = match solve_ring(label, &c.delta, &c.a_x, &c.b_x)? {
                Ok(sol) => (Some(sol.plasmon), sol.stability),
                Err(st) => (None, st),
            };
            channels.push(RpaxChannel {
                channel: stability.channel.clone(),
                weight: 2.0 * c.rpax_ii_weight,
                plasmon,
                second_order: channel_second_order(c),
                stability,
            });
        }
        let e_corr = channels
            .iter()
            .map(|c| c.plasmon.map(|e| c.weight * e))
            .sum::<Option<f64>>();
        let second_order = channels.iter().map(|c| c.weight * c.second_order).sum();
        Ok(RpaxResult {
            reference_energy: 0.0,
            e_singles: None,
            unrestricted: self.unrestricted,
            channels,
            e_corr,
            second_order,
            mp2: self.second_order().0,
        })
    }
}

/// `−½ Σ_pq B_pq² / (Δ_p + Δ_q)`: the second-order term of a channel's
/// plasmon energy (the `B²` term of `½ (Σ Ω − tr A)`; the coupling in `A`
/// enters at third order).
fn channel_second_order(c: &RingChannel) -> f64 {
    let d = &c.delta;
    -0.5 * c
        .b_x
        .indexed_iter()
        .map(|((p, q), &b)| b * b / (d[p] + d[q]))
        .sum::<f64>()
}

/// `(ia|jb)` from `b_l` (naux, o1·v1) and `b_r` (naux, o2·v2).
fn coul(b_l: &Array2<f64>, b_r: &Array2<f64>) -> Array2<f64> {
    b_l.t().dot(b_r)
}

/// `(ij|ab)` as an `(o1·v1) × (o2·v2)` matrix for excitations `i→a`, `j→b`,
/// from `b_oo` (naux, o1·o2) and `b_vv` (naux, v1·v2).
fn ijab(
    b_oo: &Array2<f64>,
    b_vv: &Array2<f64>,
    o1: usize,
    o2: usize,
    v1: usize,
    v2: usize,
) -> Array2<f64> {
    let g = b_oo.t().dot(b_vv); // (i j, a b)
    Array2::from_shape_fn((o1 * v1, o2 * v2), |(ia, jb)| {
        let (i, a) = (ia / v1, ia % v1);
        let (j, b) = (jb / v2, jb % v2);
        g[(i * o2 + j, a * v2 + b)]
    })
}

/// `(ib|ja)` for excitations `i→a` (i from spin σ occ, a from spin τ vir) and
/// `j→b` (j from τ occ, b from σ vir), given `c = (σ ov)ᵀ(τ ov)` with
/// `c[(i·vσ + b), (j·vτ + a)] = (ib|ja)`.
fn ibja(
    c: &Array2<f64>,
    o1: usize,
    v1: usize,
    o2: usize,
    v2: usize,
    v_sigma: usize,
    v_tau: usize,
) -> Array2<f64> {
    Array2::from_shape_fn((o1 * v1, o2 * v2), |(ia, jb)| {
        let (i, a) = (ia / v1, ia % v1);
        let (j, b) = (jb / v2, jb % v2);
        c[(i * v_sigma + b, j * v_tau + a)]
    })
}

/// Per-spin MO RI factors of one reference spin.
struct SpinFactors {
    eps_o: Vec<f64>,
    eps_v: Vec<f64>,
    b_ov: Array2<f64>,
    b_oo: Array2<f64>,
    b_vv: Array2<f64>,
}

impl SpinFactors {
    fn no(&self) -> usize {
        self.eps_o.len()
    }
    fn nv(&self) -> usize {
        self.eps_v.len()
    }
    fn gaps(&self) -> Array1<f64> {
        let (o, v) = (self.no(), self.nv());
        Array1::from_shape_fn(o * v, |ia| self.eps_v[ia % v] - self.eps_o[ia / v])
    }
}

/// Gaps of `σ occ → τ vir` excitations.
fn cross_gaps(occ: &SpinFactors, vir: &SpinFactors) -> Array1<f64> {
    let (o, v) = (occ.no(), vir.nv());
    Array1::from_shape_fn(o * v, |ia| vir.eps_v[ia % v] - occ.eps_o[ia / v])
}

impl RingProblem {
    /// Closed-shell (spin-adapted singlet/triplet) problem from whitened RI
    /// factors: `b_ov` (naux, o·v), `b_oo` (naux, o·o), `b_vv` (naux, v·v).
    pub fn restricted(
        eps_o: &[f64],
        eps_v: &[f64],
        b_ov: &Array2<f64>,
        b_oo: &Array2<f64>,
        b_vv: &Array2<f64>,
    ) -> Self {
        let f = SpinFactors {
            eps_o: eps_o.to_vec(),
            eps_v: eps_v.to_vec(),
            b_ov: b_ov.clone(),
            b_oo: b_oo.clone(),
            b_vv: b_vv.clone(),
        };
        let (o, v) = (f.no(), f.nv());
        let c = coul(&f.b_ov, &f.b_ov);
        let x_ijab = ijab(&f.b_oo, &f.b_vv, o, o, v, v);
        let x_ibja = ibja(&c, o, v, o, v, v, v);
        let delta = f.gaps();
        let k1 = c.mapv(|x| 2.0 * x);
        let singlet = RingChannel {
            name: "singlet",
            delta: delta.clone(),
            a_x: &k1 - &x_ijab,
            b_x: &k1 - &x_ibja,
            k: Some(k1),
            rpax_ii_weight: 0.25,
        };
        let triplet = RingChannel {
            name: "triplet",
            delta,
            k: None,
            a_x: x_ijab.mapv(|x| -x),
            b_x: x_ibja.mapv(|x| -x),
            rpax_ii_weight: 0.75,
        };
        Self {
            unrestricted: false,
            direct: singlet,
            exchange_only: triplet,
        }
    }

    /// Spin-orbital problem from per-spin factors (α first).
    fn unrestricted_from(fa: &SpinFactors, fb: &SpinFactors) -> Self {
        let (oa, va, ob, vb) = (fa.no(), fa.nv(), fb.no(), fb.nv());
        let (na, nb) = (oa * va, ob * vb);
        let n = na + nb;
        // Spin-conserving block, α then β.
        let c_aa = coul(&fa.b_ov, &fa.b_ov);
        let c_bb = coul(&fb.b_ov, &fb.b_ov);
        let c_ab = coul(&fa.b_ov, &fb.b_ov);
        let mut k = Array2::<f64>::zeros((n, n));
        k.slice_mut(s![..na, ..na]).assign(&c_aa);
        k.slice_mut(s![na.., na..]).assign(&c_bb);
        k.slice_mut(s![..na, na..]).assign(&c_ab);
        k.slice_mut(s![na.., ..na]).assign(&c_ab.t());
        let mut a_x = k.clone();
        let mut b_x = k.clone();
        {
            let x = ijab(&fa.b_oo, &fa.b_vv, oa, oa, va, va);
            let mut blk = a_x.slice_mut(s![..na, ..na]);
            blk -= &x;
            let x = ijab(&fb.b_oo, &fb.b_vv, ob, ob, vb, vb);
            let mut blk = a_x.slice_mut(s![na.., na..]);
            blk -= &x;
            let x = ibja(&c_aa, oa, va, oa, va, va, va);
            let mut blk = b_x.slice_mut(s![..na, ..na]);
            blk -= &x;
            let x = ibja(&c_bb, ob, vb, ob, vb, vb, vb);
            let mut blk = b_x.slice_mut(s![na.., na..]);
            blk -= &x;
        }
        let mut delta = Array1::<f64>::zeros(n);
        delta.slice_mut(s![..na]).assign(&fa.gaps());
        delta.slice_mut(s![na..]).assign(&fb.gaps());
        let sc = RingChannel {
            name: "spin-conserving",
            delta,
            k: Some(k),
            a_x,
            b_x,
            rpax_ii_weight: 0.25,
        };

        // Spin-flip block: set 1 = α occ → β vir, set 2 = β occ → α vir.
        let (n1, n2) = (oa * vb, ob * va);
        let m = n1 + n2;
        let mut a_sf = Array2::<f64>::zeros((m, m));
        // (ij|ab): i, j α occ; a, b β vir. Needs the mixed oo(α)/vv(β) product.
        let x1 = ijab(&fa.b_oo, &fb.b_vv, oa, oa, vb, vb);
        let x2 = ijab(&fb.b_oo, &fa.b_vv, ob, ob, va, va);
        a_sf.slice_mut(s![..n1, ..n1]).assign(&x1.mapv(|x| -x));
        a_sf.slice_mut(s![n1.., n1..]).assign(&x2.mapv(|x| -x));
        // B: set1 (iα→aβ) with set2 (jβ→bα): −(ib|ja), i,b α; j,a β.
        // c_ab[(i·va + b), (j·vb + a)] = (ib|ja) with i,b α and j,a β.
        let xb = ibja(&c_ab, oa, vb, ob, va, va, vb);
        let mut b_sf = Array2::<f64>::zeros((m, m));
        b_sf.slice_mut(s![..n1, n1..]).assign(&xb.mapv(|x| -x));
        b_sf.slice_mut(s![n1.., ..n1]).assign(&xb.t().mapv(|x| -x));
        let mut d_sf = Array1::<f64>::zeros(m);
        d_sf.slice_mut(s![..n1]).assign(&cross_gaps(fa, fb));
        d_sf.slice_mut(s![n1..]).assign(&cross_gaps(fb, fa));
        let sf = RingChannel {
            name: "spin-flip",
            delta: d_sf,
            k: None,
            a_x: a_sf,
            b_x: b_sf,
            rpax_ii_weight: 0.25,
        };
        Self {
            unrestricted: true,
            direct: sc,
            exchange_only: sf,
        }
    }

    /// Spin-orbital problem from per-spin RI factors and orbital energies,
    /// α then β (shapes as in [`RingProblem::restricted`]).
    pub fn unrestricted(
        eps_o: [&[f64]; 2],
        eps_v: [&[f64]; 2],
        b_ov: [&Array2<f64>; 2],
        b_oo: [&Array2<f64>; 2],
        b_vv: [&Array2<f64>; 2],
    ) -> Self {
        let mk = |s: usize| SpinFactors {
            eps_o: eps_o[s].to_vec(),
            eps_v: eps_v[s].to_vec(),
            b_ov: b_ov[s].clone(),
            b_oo: b_oo[s].clone(),
            b_vv: b_vv[s].clone(),
        };
        Self::unrestricted_from(&mk(0), &mk(1))
    }
}

/// Peak bytes of building a [`RingProblem`] from the per-spin active
/// occupied/virtual counts `dims` (one entry restricted, two unrestricted)
/// and `naux` fitting functions: the whitened RI factors plus the dense
/// channel blocks with their construction temporaries.
///
/// Restricted, `n = o v`: the five retained blocks, `(ia|jb)` and the two
/// exchange reorderings, `8 n²`. Unrestricted, `n = n_α + n_β` spin-conserving
/// and `m` spin-flip excitations: `K`, `A'`, `B`, the three Coulomb blocks
/// (`≤ n²`) and one exchange reordering (`≤ n²`), then the two spin-flip
/// blocks with their reorderings (`4 m²`), so `5 n² + 4 m²`.
fn construction_bytes(dims: &[(usize, usize)], naux: usize) -> usize {
    let sq = |n: usize| n.saturating_mul(n);
    let factors = dims.iter().fold(0usize, |acc, &(o, v)| {
        let pairs = (o.saturating_mul(v))
            .saturating_add(sq(o))
            .saturating_add(sq(v));
        acc.saturating_add(naux.saturating_mul(pairs))
    });
    let (n, m) = excitation_counts(dims);
    let blocks = match *dims {
        [_] => sq(n).saturating_mul(8),
        _ => sq(n)
            .saturating_mul(5)
            .saturating_add(sq(m).saturating_mul(4)),
    };
    factors.saturating_add(blocks).saturating_mul(8)
}

/// `(n, m)`: the excitations of the direct and of the exchange-only block
/// for the per-spin active `(occupied, virtual)` counts `dims` (restricted
/// `n = m = o v`; unrestricted spin-conserving and spin-flip counts).
fn excitation_counts(dims: &[(usize, usize)]) -> (usize, usize) {
    match *dims {
        [(o, v)] => (o.saturating_mul(v), o.saturating_mul(v)),
        [(oa, va), (ob, vb)] => (
            (oa.saturating_mul(va)).saturating_add(ob.saturating_mul(vb)),
            (oa.saturating_mul(vb)).saturating_add(ob.saturating_mul(va)),
        ),
        _ => unreachable!("one spin (restricted) or two (unrestricted)"),
    }
}

/// Whether `op` is built as Coulomb RI minus terfc RI (terf: its metric is
/// indefinite, see [`MetricFactor`]).
fn is_signed(op: Operator) -> bool {
    signed_split(op).is_some()
}

/// [`construction_bytes`] under `op`: for terf the finished Coulomb problem
/// is held while the terfc one is built.
fn construction_peak_bytes(dims: &[(usize, usize)], naux: usize, op: Operator) -> usize {
    let (n, m) = excitation_counts(dims);
    let held = if is_signed(op) {
        held_elems(n, m).saturating_mul(8)
    } else {
        0
    };
    construction_bytes(dims, naux).saturating_add(held)
}

/// Refuse a [`RingProblem`] whose construction does not fit in `budget`
/// bytes: `naux` factor rows per spin and `factor_build` bytes of setting the
/// factors up ([`RingIntegrals::rank_bound`],
/// [`RingIntegrals::factor_build_bytes`]).
fn preflight_construction(
    dims: &[(usize, usize)],
    (naux, factor_build): (usize, usize),
    op: Operator,
    budget: usize,
) -> Result<(), FerricError> {
    let need = construction_peak_bytes(dims, naux, op).saturating_add(factor_build);
    if need > budget {
        return Err(FerricError::General(format!(
            "rpa variants: building the dense ring blocks for {dims:?} active (occupied, \
             virtual) orbitals needs {:.2} GB over the memory budget ({:.2} GB); this dense \
             reference route suits small molecules only",
            need as f64 / 1e9,
            budget as f64 / 1e9
        )));
    }
    Ok(())
}

/// Which two-electron integrals the ring blocks `J`, `J'` and `X'` are
/// built from. Both routes produce factors `L` with `(pq|rs) = Σ_P L_P,pq
/// L_P,rs`, so every block of a problem comes from one factorization.
#[derive(Debug, Clone, Copy)]
pub enum RingIntegrals<'a> {
    /// Density fitting in this auxiliary basis: `L = V^{-1/2} (P|op|pq)`
    /// (the RI-MP2 factors: [`MetricFactor::for_operator`] and one pass of
    /// [`ferric_mp2::mo_factors::dressed_mo_blocks`]).
    Ri(&'a PreparedBasis),
    /// Exact four-centre integrals: the dense AO tensor
    /// ([`ferric_integrals::dense_eri::dense_ao_eri`]) factorized exactly by a
    /// symmetric eigendecomposition over AO pairs. `nbas⁴` memory and
    /// `O(nbas⁶)` time: small molecules only. Needs an operator whose kernel
    /// is positive semidefinite (Coulomb, erf, erfc); an indefinite one is
    /// refused.
    Exact,
}

impl RingIntegrals<'_> {
    /// Factor rows of this route on `obs`: the aux count, or the number of AO
    /// pairs `nbas (nbas + 1) / 2` that bounds the exact factorization's rank.
    fn rank_bound(&self, obs: &PreparedBasis) -> usize {
        match self {
            RingIntegrals::Ri(dfbs) => dfbs.nbasis(),
            RingIntegrals::Exact => ao_pairs(obs.nbasis()),
        }
    }

    /// Bytes of building the factors, before any MO band exists: none
    /// beyond the bands for RI (streamed); for the exact route the dense AO
    /// tensor plus the packed pair matrix, its eigenvectors and the factors.
    fn factor_build_bytes(&self, obs: &PreparedBasis) -> usize {
        match self {
            RingIntegrals::Ri(_) => 0,
            RingIntegrals::Exact => exact_factor_bytes(obs.nbasis()),
        }
    }
}

/// `nbas (nbas + 1) / 2`.
fn ao_pairs(nbas: usize) -> usize {
    nbas.saturating_mul(nbas.saturating_add(1)) / 2
}

/// Peak bytes of [`exact_ao_factors`]: the `nbas⁴` AO tensor while the
/// packed `P × P` pair matrix (`P = nbas (nbas + 1) / 2`) is filled, then
/// that matrix, its eigenvectors and the eigensolver workspace (three
/// `P × P`), plus the `P × nbas²` factors.
fn exact_factor_bytes(nbas: usize) -> usize {
    let n2 = nbas.saturating_mul(nbas);
    let pairs = ao_pairs(nbas);
    let pp = pairs.saturating_mul(pairs);
    n2.saturating_mul(n2)
        .saturating_add(pp)
        .max(pp.saturating_mul(3))
        .saturating_add(pairs.saturating_mul(n2))
        .saturating_mul(8)
}

/// Relative size of the most negative eigenvalue of the AO pair matrix that
/// is still read as rounding of a positive semidefinite kernel.
const EXACT_PSD_TOL: f64 = 1e-10;

/// Exact AO factors `L` (rank, nbas²) with `(μν|λσ) = Σ_P L_P,μν L_P,λσ`:
/// the eigendecomposition `G = U diag(w) Uᵀ` of the packed pair matrix
/// `G_(μ≥ν),(λ≥σ) = (μν|λσ)`, `L_P = √w_P U_P` unpacked symmetrically.
/// Eigenvalues `w ≤ 0` (rounding of a semidefinite kernel) are dropped; a
/// negative one beyond [`EXACT_PSD_TOL`] of the largest is an indefinite
/// operator and an error.
fn exact_ao_factors(obs: &PreparedBasis, op: Operator) -> Result<Array2<f64>, FerricError> {
    let nbas = obs.nbasis();
    let _charge = ferric_core::memory::pool::reserve_global(
        &format!("exact ring-block integrals: dense AO ERI and pair factors (nbas={nbas})"),
        exact_factor_bytes(nbas),
    )?;
    let pair_idx: Vec<(usize, usize)> = Triangle::Lower.pairs(nbas).collect();
    let g = {
        let ao = ferric_integrals::dense_eri::dense_ao_eri(obs, op)?;
        let at = |(m, n): (usize, usize), (l, t): (usize, usize)| {
            ao[((m * nbas + n) * nbas + l) * nbas + t]
        };
        Array2::from_shape_fn((pair_idx.len(), pair_idx.len()), |(p, q)| {
            at(pair_idx[p], pair_idx[q])
        })
    };
    let (w, u) = ferric_core::linalg::eigh_dc(&g, ferric_core::linalg::Uplo::Upper)?;
    drop(g);
    let w_max = w.iter().fold(0.0f64, |m, &x| m.max(x));
    let w_min = w.iter().fold(0.0f64, |m, &x| m.min(x));
    if w_min < -EXACT_PSD_TOL * w_max {
        return Err(FerricError::General(format!(
            "rpa ring blocks: the exact-integral route needs a positive semidefinite \
             operator; the AO pair matrix of {op:?} has eigenvalue {w_min:.3e} \
             (largest {w_max:.3e}). Use the RI route for this operator"
        )));
    }
    let keep: Vec<usize> = (0..w.len()).filter(|&k| w[k] > 0.0).collect();
    let mut l = Array2::<f64>::zeros((keep.len(), nbas * nbas));
    for (r, &k) in keep.iter().enumerate() {
        let sw = w[k].sqrt();
        for (p, &(m, n)) in pair_idx.iter().enumerate() {
            let x = sw * u[(p, k)];
            l[(r, m * nbas + n)] = x;
            l[(r, n * nbas + m)] = x;
        }
    }
    Ok(l)
}

/// The factor source of one [`RingIntegrals`] route, set up once per
/// problem and asked for MO bands `(naux, n_left · n_right)`, row-major in
/// `(p, q)` like [`ferric_mp2::mo_factors::dressed_mo_blocks`].
enum FactorSource {
    Ri {
        src: Box<ThreeIndexSource>,
        v_inv_sqrt: Array2<f64>,
    },
    Exact {
        nbas: usize,
        l: Array2<f64>,
    },
}

impl FactorSource {
    fn new(
        ints: RingIntegrals<'_>,
        obs: &PreparedBasis,
        op: Operator,
        budget: usize,
    ) -> Result<Self, FerricError> {
        Ok(match ints {
            RingIntegrals::Ri(dfbs) => FactorSource::Ri {
                // terf never reaches here: `build_ring_problem` splits it into
                // its Coulomb and terfc problems, and the signed factor is
                // refused as a single dressing.
                v_inv_sqrt: MetricFactor::for_operator(op, dfbs)?.into_matrix()?,
                src: Box::new(ThreeIndexSource::build(
                    op,
                    obs,
                    dfbs,
                    crate::b_ov_store::ao_source_budget(budget, dfbs.nbasis(), obs.nbasis())?,
                )?),
            },
            RingIntegrals::Exact => FactorSource::Exact {
                nbas: obs.nbasis(),
                l: exact_ao_factors(obs, op)?,
            },
        })
    }

    /// `L_P,pq` for every `(c_left, c_right)` of `pairs`, `p` over the
    /// columns of `c_left` and `q` over `c_right`, in pair order. The RI
    /// route makes ONE pass over its AO source for all of them.
    fn bands(&mut self, pairs: &[MoPair<'_>]) -> Result<Vec<Array2<f64>>, FerricError> {
        match self {
            FactorSource::Ri { src, v_inv_sqrt } => ferric_mp2::mo_factors::dressed_mo_blocks(
                src,
                v_inv_sqrt,
                pairs,
                None,
                ferric_mp2::rimp2::MO_STREAM_CHUNK,
            ),
            FactorSource::Exact { .. } => pairs
                .iter()
                .map(|p| self.exact_band(p.left, p.right))
                .collect(),
        }
    }

    /// One band of the exact route.
    fn exact_band(
        &self,
        c_left: &Array2<f64>,
        c_right: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        match self {
            FactorSource::Ri { .. } => unreachable!("exact_band of the RI route"),
            FactorSource::Exact { nbas, l } => {
                let (rank, nb) = (l.nrows(), *nbas);
                let (nl, nr) = (c_left.ncols(), c_right.ncols());
                // (P μ, ν) · C_right → (P μ, q), then C_leftᵀ per P.
                let half = l
                    .view()
                    .into_shape_with_order((rank * nb, nb))
                    .map_err(|e| FerricError::General(format!("exact factors reshape: {e}")))?
                    .dot(c_right);
                let mut out = Array2::<f64>::zeros((rank, nl * nr));
                for p in 0..rank {
                    let pq = c_left.t().dot(&half.slice(s![p * nb..(p + 1) * nb, ..]));
                    out.row_mut(p).assign(
                        &pq.into_shape_with_order(nl * nr).map_err(|e| {
                            FerricError::General(format!("exact band reshape: {e}"))
                        })?,
                    );
                }
                Ok(out)
            }
        }
    }
}

/// Rotate `c` (columns) to diagonalize `cᵀ F c`; returns the rotated
/// coefficients and the diagonal. The variants are first order in any Fock
/// inconsistency, as is dRPA (see `canonical_plasmon_drpa`).
fn semicanonical(
    c: &Array2<f64>,
    f_ao: &Array2<f64>,
) -> Result<(Array2<f64>, Vec<f64>), FerricError> {
    if c.ncols() == 0 {
        return Ok((c.clone(), Vec::new()));
    }
    let f = c.t().dot(&f_ao.dot(c));
    let (w, u) = ferric_core::linalg::eigh_dc(&f, ferric_core::linalg::Uplo::Upper)?;
    Ok((c.dot(&u), w))
}

fn occupations(mol: &Molecule, scf: &ScfResult) -> (usize, usize) {
    let nelec = mol.nelec();
    match scf.spin {
        Spin::Restricted => ((nelec / 2) as usize, (nelec / 2) as usize),
        _ => {
            let two_s = mol.multiplicity as i32 - 1;
            (
                ((nelec + two_s) / 2) as usize,
                ((nelec - two_s) / 2) as usize,
            )
        }
    }
}

/// Build the ring problem of an SCF reference: spin-adapted for a restricted
/// closed-shell reference, spin-orbital for UHF/UKS (and ROHF via its
/// semicanonical per-spin orbitals). Orbital energies are those of each
/// spin's Fock operator, re-diagonalized within the active occupied and the
/// virtual blocks.
pub fn build_ring_problem(
    mol: &Molecule,
    obs: &PreparedBasis,
    ints: RingIntegrals<'_>,
    op: Operator,
    scf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<RingProblem, FerricError> {
    let budget = ferric_core::memory::resolve_budget_bytes(memory_budget_bytes);
    // The retained MOs only: the virtual block is re-diagonalized below, where
    // a padded column would come back as a virtual at 0 Ha.
    let scf = &*scf.retained()?;
    // Refuse the dense blocks before any integral is formed.
    {
        let nmo = scf.mos_a().ncols();
        let (na, nb) = occupations(mol, scf);
        let dim = |nocc: usize| -> Result<(usize, usize), FerricError> {
            Ok((
                ferric_mp2::rimp2::active_occ(nocc, frozen_core)?,
                nmo.saturating_sub(nocc),
            ))
        };
        let dims = match scf.spin {
            Spin::Restricted => vec![dim(na)?],
            _ => vec![dim(na)?, dim(nb)?],
        };
        let factors = (ints.rank_bound(obs), ints.factor_build_bytes(obs));
        preflight_construction(&dims, factors, op, budget)?;
    }
    if mol.multiplicity != 1 && scf.spin == Spin::Restricted {
        return Err(FerricError::General(
            "rpa variants: a restricted reference must be closed shell".into(),
        ));
    }
    ferric_scf::occupations::require_gap(mol, scf, "rpa variants")?;
    let one = |op: Operator| ring_problem_for(mol, obs, ints, op, scf, frozen_core, budget);
    match signed_split(op) {
        // terf = Coulomb − terfc, each fitted in its own positive definite
        // metric (rs-mp2-rpa forms its terf rings the same way).
        Some((pos, neg)) => Ok(one(pos)?.subtract_interaction(&one(neg)?)),
        None => one(op),
    }
}

/// [`build_ring_problem`] for an operator with a positive definite RI
/// metric, after the preflight.
fn ring_problem_for(
    mol: &Molecule,
    obs: &PreparedBasis,
    ints: RingIntegrals<'_>,
    op: Operator,
    scf: &ScfResult,
    frozen_core: usize,
    budget: usize,
) -> Result<RingProblem, FerricError> {
    let mut src = FactorSource::new(ints, obs, op, budget)?;
    let nmo = scf.mos_a().ncols();
    let make = |src: &mut FactorSource,
                c: &Array2<f64>,
                f_ao: &Array2<f64>,
                nocc: usize|
     -> Result<SpinFactors, FerricError> {
        ferric_mp2::rimp2::active_occ(nocc, frozen_core)?;
        let (co, eo) = semicanonical(&c.slice(s![.., frozen_core..nocc]).to_owned(), f_ao)?;
        let (cv, ev) = semicanonical(&c.slice(s![.., nocc..nmo]).to_owned(), f_ao)?;
        let [b_ov, b_oo, b_vv]: [Array2<f64>; 3] = src
            .bands(&[
                MoPair::new(&co, &cv),
                MoPair::new(&co, &co),
                MoPair::new(&cv, &cv),
            ])?
            .try_into()
            .expect("three pairs in, three bands out");
        Ok(SpinFactors {
            b_ov,
            b_oo,
            b_vv,
            eps_o: eo,
            eps_v: ev,
        })
    };
    let (na, nb) = occupations(mol, scf);
    match scf.spin {
        Spin::Restricted => {
            let f = make(&mut src, scf.mos_r(), scf.fock_r(), na)?;
            Ok(RingProblem::restricted(
                &f.eps_o, &f.eps_v, &f.b_ov, &f.b_oo, &f.b_vv,
            ))
        }
        _ => {
            let view = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?;
            let u: &ScfResult = &view;
            let fb_ao = u.fock_beta.as_ref().ok_or_else(|| {
                FerricError::General("rpa variants: unrestricted reference has no beta Fock".into())
            })?;
            let fa = make(&mut src, u.mos_a(), &u.fock_alpha, na)?;
            let fb = make(&mut src, u.mos_b(), fb_ao, nb)?;
            Ok(RingProblem::unrestricted_from(&fa, &fb))
        }
    }
}

/// Evaluate the RPA variants on an SCF reference. See the module docs.
pub fn run_rpa_variants(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    cfg: &RpaVariantsConfig,
) -> Result<RpaVariantsResult, FerricError> {
    let problem = build_ring_problem(
        mol,
        obs,
        RingIntegrals::Ri(dfbs),
        op,
        scf,
        cfg.frozen_core,
        cfg.memory_budget_bytes,
    )?;
    let mut res =
        problem.energies_within(&cfg.variants, cfg.coupling_points, cfg.memory_budget_bytes)?;
    res.reference_energy = scf.energy;
    res.e_singles = crate::reference_singles(mol, scf, cfg.frozen_core)?;
    Ok(res)
}

/// The RPAx (TDHF-kernel) correlation energy of an SCF reference under the
/// interaction `op` (Coulomb, erf, erfc, terfc; terf as Coulomb minus terfc):
/// [`build_ring_problem`], then [`RingProblem::rpax`]. Every block, `J`,
/// `J'` and `X'`, comes from the same operator and the same integral route
/// `ints` (RI in an aux basis, the default of the CLI and Python, or exact
/// four-centre integrals for small molecules).
pub fn run_rpax(
    mol: &Molecule,
    obs: &PreparedBasis,
    ints: RingIntegrals<'_>,
    op: Operator,
    scf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<RpaxResult, FerricError> {
    let problem = build_ring_problem(mol, obs, ints, op, scf, frozen_core, memory_budget_bytes)?;
    let mut res = problem.rpax(memory_budget_bytes)?;
    res.reference_energy = scf.energy;
    res.e_singles = crate::reference_singles(mol, scf, frozen_core)?;
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small random closed-shell problem with a rank-`naux` positive
    /// factorization and gaps above 0.5 Eh.
    fn toy(o: usize, v: usize, naux: usize, seed: u64) -> (Vec<f64>, Vec<f64>, [Array2<f64>; 3]) {
        let (eo, ev, blocks, _) = toy_full(o, v, naux, seed);
        (eo, ev, blocks)
    }

    /// As [`toy`], plus the full `(naux, nmo²)` factor, `p·nmo + q` order.
    #[allow(clippy::type_complexity)]
    fn toy_full(
        o: usize,
        v: usize,
        naux: usize,
        seed: u64,
    ) -> (Vec<f64>, Vec<f64>, [Array2<f64>; 3], Array2<f64>) {
        let mut s = seed;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let eps_o: Vec<f64> = (0..o).map(|i| -1.0 - 0.3 * i as f64).collect();
        let eps_v: Vec<f64> = (0..v).map(|a| 0.2 + 0.25 * a as f64).collect();
        let nmo = o + v;
        let mut full = Array2::<f64>::zeros((naux, nmo * nmo));
        for p in 0..naux {
            for q in 0..nmo {
                for r in q..nmo {
                    let x = 0.15 * rnd();
                    full[(p, q * nmo + r)] = x;
                    full[(p, r * nmo + q)] = x;
                }
            }
        }
        let pick = |r0: usize, r1: usize, c0: usize, c1: usize| {
            let (nr, nc) = (r1 - r0, c1 - c0);
            Array2::from_shape_fn((naux, nr * nc), |(p, k)| {
                full[(p, (r0 + k / nc) * nmo + c0 + k % nc)]
            })
        };
        let blocks = [pick(0, o, o, nmo), pick(0, o, 0, o), pick(o, nmo, o, nmo)];
        (eps_o, eps_v, blocks, full)
    }

    fn restricted_toy() -> RingProblem {
        let (eo, ev, [ov, oo, vv]) = toy(3, 4, 6, 7);
        RingProblem::restricted(&eo, &ev, &ov, &oo, &vv)
    }

    fn unrestricted_copy_toy() -> RingProblem {
        let (eo, ev, [ov, oo, vv]) = toy(3, 4, 6, 7);
        RingProblem::unrestricted([&eo, &eo], [&ev, &ev], [&ov, &ov], [&oo, &oo], [&vv, &vv])
    }

    #[test]
    fn variant_names_round_trip() {
        for v in RpaVariant::ALL {
            assert_eq!(RpaVariant::parse(v.as_str()).unwrap(), v);
        }
        assert_eq!(RpaVariant::parse("RPAX_II").unwrap(), RpaVariant::RpaxII);
        assert!(RpaVariant::parse("rpax3").is_err());
    }

    #[test]
    fn ring_amplitudes_solve_riccati_and_match_plasmon_sum() {
        let p = restricted_toy();
        let d = &p.direct;
        let k = d.k.as_ref().unwrap();
        for (a, b) in [(k, k), (&d.a_x, &d.b_x)] {
            let sol = solve_ring("t".into(), &d.delta, a, b).unwrap().unwrap();
            assert!(sol.residual < 1e-11, "residual {}", sol.residual);
            // ½ tr(B T) = ½ (Σ Ω − tr A)
            let full_a = with_diag(a, &d.delta);
            let m = (&full_a - b).dot(&(&full_a + b));
            use ndarray_linalg::Eig;
            let (w, _) = m.eig().unwrap();
            let sum_om: f64 = w.iter().map(|l| l.re.sqrt()).sum();
            let plasmon = 0.5 * (sum_om - full_a.diag().sum());
            assert!((0.5 * dot(b, &sol.t) - plasmon).abs() < 1e-11);
        }
    }

    #[test]
    fn rpax_i_with_direct_kernel_reproduces_drpa() {
        // With A' = B = K the coupling-constant integral is dRPA (Ángyán 2011).
        let mut p = restricted_toy();
        let k = p.direct.k.clone().unwrap();
        p.direct.a_x = k.clone();
        p.direct.b_x = k;
        let r = p
            .energies(&[RpaVariant::Drpa, RpaVariant::RpaxI], 12)
            .unwrap();
        let (ed, ex) = (
            r.energy(RpaVariant::Drpa).unwrap(),
            r.energy(RpaVariant::RpaxI).unwrap(),
        );
        assert!((ed - ex).abs() < 1e-10, "dRPA {ed} vs AC {ex}");
    }

    #[test]
    fn second_order_limits() {
        let lam = 1e-4;
        let p = restricted_toy().scaled(lam);
        let r = p.energies(&RpaVariant::ALL, 8).unwrap();
        let (mp2, dmp2) = (r.mp2, r.direct_mp2);
        for (v, o) in &r.variants {
            let e = o.energy().unwrap();
            let want = if v.second_order_is_mp2() { mp2 } else { dmp2 };
            let rel = (e - want).abs() / want.abs();
            assert!(
                rel < 1e-3,
                "{v:?}: {e} vs second order {want} (rel {rel:.2e})"
            );
        }
        assert!(
            (mp2 - dmp2).abs() > 1e-3 * mp2.abs(),
            "toy must separate MP2 and dMP2"
        );
    }

    #[test]
    fn unrestricted_form_equals_spin_adapted_on_closed_shell() {
        let r = restricted_toy().energies(&RpaVariant::ALL, 8).unwrap();
        let u = unrestricted_copy_toy()
            .energies(&RpaVariant::ALL, 8)
            .unwrap();
        assert!((r.mp2 - u.mp2).abs() < 1e-12);
        assert!((r.direct_mp2 - u.direct_mp2).abs() < 1e-12);
        for v in RpaVariant::ALL {
            let er = r.energy(v).unwrap();
            match u.energy(v) {
                Some(eu) => assert!((er - eu).abs() < 1e-10, "{v:?}: {er} vs {eu}"),
                None => assert_eq!(v, RpaVariant::So1),
            }
        }
    }

    /// Every variant from a brute-force spin-orbital construction over all
    /// `i → a` spin-orbital excitations, spin flips included:
    /// `A = Δ + (ia|jb) − (ij|ab)`, `B = (ia|jb) − (ib|ja)`, `K = (ia|jb)`,
    /// RPAx-II `¼ Σ B∘T_x`. An open-shell toy with different α and β orbitals
    /// and occupations checks the spin-flip index maps that a closed shell
    /// cannot.
    #[test]
    fn unrestricted_matches_brute_force_spin_orbitals() {
        let (oa, ob, nmo, naux) = (3usize, 2usize, 7usize, 6usize);
        let (va, vb) = (nmo - oa, nmo - ob);
        let (eoa, eva, fa, la) = toy_full(oa, va, naux, 11);
        let (eob, evb, fb, lb) = toy_full(ob, vb, naux, 23);
        let u = RingProblem::unrestricted(
            [&eoa, &eob],
            [&eva, &evb],
            [&fa[0], &fb[0]],
            [&fa[1], &fb[1]],
            [&fa[2], &fb[2]],
        );
        // Spin orbitals: (spin, spatial index) with energies.
        let occ: Vec<(usize, usize, f64)> = (0..oa)
            .map(|i| (0, i, eoa[i]))
            .chain((0..ob).map(|i| (1, i, eob[i])))
            .collect();
        let vir: Vec<(usize, usize, f64)> = (0..va)
            .map(|a| (0, oa + a, eva[a]))
            .chain((0..vb).map(|a| (1, ob + a, evb[a])))
            .collect();
        let l = [&la, &lb];
        let eri = |p: (usize, usize, f64),
                   q: (usize, usize, f64),
                   r: (usize, usize, f64),
                   t: (usize, usize, f64)| {
            if p.0 != q.0 || r.0 != t.0 {
                return 0.0;
            }
            (0..naux)
                .map(|x| l[p.0][(x, p.1 * nmo + q.1)] * l[r.0][(x, r.1 * nmo + t.1)])
                .sum::<f64>()
        };
        let exc: Vec<_> = occ
            .iter()
            .flat_map(|&i| vir.iter().map(move |&a| (i, a)))
            .collect();
        let n = exc.len();
        let delta = Array1::from_iter(exc.iter().map(|(i, a)| a.2 - i.2));
        let k = Array2::from_shape_fn((n, n), |(p, q)| {
            let ((i, a), (j, b)) = (exc[p], exc[q]);
            eri(i, a, j, b)
        });
        let a_x = Array2::from_shape_fn((n, n), |(p, q)| {
            let ((i, a), (j, b)) = (exc[p], exc[q]);
            eri(i, a, j, b) - eri(i, j, a, b)
        });
        let b_x = Array2::from_shape_fn((n, n), |(p, q)| {
            let ((i, a), (j, b)) = (exc[p], exc[q]);
            eri(i, a, j, b) - eri(i, b, j, a)
        });
        let t = |a: &Array2<f64>, b: &Array2<f64>| {
            solve_ring("bf".into(), &delta, a, b).unwrap().unwrap().t
        };
        let (t_d, t_x, t_2) = (t(&k, &k), t(&a_x, &b_x), t(&b_x, &b_x));
        let want = [
            (RpaVariant::Drpa, 0.5 * dot(&k, &t_d)),
            (RpaVariant::Sosex, 0.5 * dot(&b_x, &t_d)),
            (RpaVariant::RpaxII, 0.25 * dot(&b_x, &t_x)),
            (RpaVariant::Rpax2, 0.5 * dot(&k, &t_2)),
            (RpaVariant::So2, 0.5 * dot(&k, &t_x)),
        ];
        let r = u.energies(&RpaVariant::ALL, 8).unwrap();
        assert!(r.energy(RpaVariant::So1).is_none());
        for (v, e) in want {
            let got = r.energy(v).unwrap();
            assert!((got - e).abs() < 1e-11, "{v:?}: {got} vs brute force {e}");
        }
        // The plasmon form of `rpax()` (the open-shell RPAx the CLI and
        // Python expose) is RPAx-II of the dense spin-orbital problem: its
        // spin-conserving and spin-flip channels are the diagonal blocks of
        // the brute-force matrix, so the two agree to the eigensolver's noise.
        let rx = u.rpax(None).unwrap();
        let want_rpax = 0.25 * dot(&b_x, &t_x);
        let got_rpax = rx.e_corr.unwrap();
        assert!(
            (got_rpax - want_rpax).abs() < 1e-10,
            "rpax(): {got_rpax} vs brute force {want_rpax}"
        );
        // The unrestricted admission formula is what `rpax` charges.
        let (nd, nx) = (u.direct.delta.len(), u.exchange_only.delta.len());
        let widest = nd.max(nx);
        let need = (held_elems(nd, nx) + ring_solve_elems(widest)) * 8;
        assert_eq!(
            rpax_peak_bytes_dims(&[(oa, va), (ob, vb)], 0, Operator::coulomb()),
            need
        );
        assert!(u.rpax(Some(need)).is_ok());
        assert!(u.rpax(Some(need - 1)).is_err());
        // RPAx-I by the same coupling-constant rule on the full space.
        let (nodes, weights) = gl_unit(8);
        let e_ac: f64 = nodes
            .iter()
            .zip(&weights)
            .map(|(&al, &w)| {
                let q = ac_q("bf".into(), &delta, &a_x, &b_x, al).unwrap().unwrap();
                w * 0.5 * (dot(&q, &k) - k.diag().sum())
            })
            .sum();
        assert!((r.energy(RpaVariant::RpaxI).unwrap() - e_ac).abs() < 1e-11);
    }

    /// A zero mode in `A + B`, then in `A − B`: the amplitudes stay finite,
    /// solve the Riccati equation, and are the limit of a slightly stable
    /// channel.
    #[test]
    fn zero_modes_give_the_stable_limit() {
        let p = restricted_toy();
        let d = &p.direct;
        let a = with_diag(&d.a_x, &d.delta);
        for sign in [1.0, -1.0] {
            // sign +1 drives A + B to `floor`, −1 drives A − B there.
            let target = &a + &d.b_x.mapv(|x| sign * x);
            let (w, v) = eigh(&target).unwrap();
            let u = v.column(0).to_owned();
            let uu = Array2::from_shape_fn((u.len(), u.len()), |(i, j)| u[i] * u[j]);
            let at = |floor: f64| {
                let shift = 0.5 * (w[0] - floor);
                let a_x = &d.a_x - &uu.mapv(|x| shift * x);
                let b_x = &d.b_x - &uu.mapv(|x| sign * shift * x);
                let sol = solve_ring("z".into(), &d.delta, &a_x, &b_x)
                    .unwrap()
                    .unwrap();
                (0.5 * dot(&b_x, &sol.t), sol)
            };
            let (e0, s0) = at(0.0);
            assert!(s0.stability.zero_modes() >= 1 && s0.stability.stable);
            assert!(s0.residual < 1e-9, "sign {sign}: residual {}", s0.residual);
            // SCF-size noise on the zero mode, either side of zero, is deflated:
            // the energy moves by O(noise), not O(√noise).
            for noise in [3e-5, -3e-5] {
                let (e, sn) = at(noise);
                assert!(sn.stability.stable && sn.residual < 1e-4);
                assert!(
                    (e - e0).abs() < 1e-4,
                    "sign {sign}, noise {noise}: {e} vs {e0}"
                );
            }
            // Just past the tolerance it is an ordinary stable mode, √-close.
            let (e_far, _) = at(2.0 * ZERO_MODE_TOL);
            assert!((e_far - e0).abs() < 0.05, "sign {sign}: {e_far} vs {e0}");
        }
    }

    /// `restricted_toy`'s singlet with null vectors `u` in `A − B` and `w` in
    /// `A + B` put in by projection: returns `(A − Δ, B)` plus `eps` in both
    /// matrices and `lm u uᵀ`, `lp w wᵀ` as the noise of the zero modes.
    /// `minus`, `plus` are the null vectors, orthonormal columns.
    fn with_null_vectors(
        delta: &Array1<f64>,
        d: &RingChannel,
        (minus, plus): (&Array2<f64>, &Array2<f64>),
        (lm, lp): (f64, f64),
        eps: f64,
    ) -> (Array2<f64>, Array2<f64>) {
        let n = delta.len();
        let a = with_diag(&d.a_x, delta);
        let put = |m: Array2<f64>, null: &Array2<f64>, noise: f64| {
            let vv = null.dot(&null.t());
            let keep = Array2::<f64>::eye(n) - &vv;
            keep.dot(&m).dot(&keep) + vv * noise + Array2::<f64>::eye(n) * eps
        };
        let p = put(&a - &d.b_x, minus, lm);
        let q = put(&a + &d.b_x, plus, lp);
        let mut a_x = (&p + &q) * 0.5;
        for (k, &x) in delta.iter().enumerate() {
            a_x[(k, k)] -= x;
        }
        (a_x, (&q - &p) * 0.5)
    }

    /// `f` extrapolated to `eps = 0` through eight shifts above
    /// [`ZERO_MODE_TOL`], where nothing is set to zero: a polynomial in
    /// `eps`, or in `√eps` when a null vector stands alone. `step` is the
    /// first shift (its root for `root`).
    fn to_zero_shift(f: impl Fn(f64) -> Array2<f64>, root: bool, step: f64) -> Array2<f64> {
        let x: Vec<f64> = (1..=8).map(|k| step * f64::from(k)).collect();
        let eps: Vec<f64> = x.iter().map(|x| if root { x * x } else { *x }).collect();
        let mut sum: Option<Array2<f64>> = None;
        for (j, &e) in eps.iter().enumerate() {
            let c: f64 = (0..8)
                .filter(|&m| m != j)
                .map(|m| x[m] / (x[m] - x[j]))
                .product();
            let term = f(e) * c;
            sum = Some(match sum {
                Some(s) => s + term,
                None => term,
            });
        }
        sum.unwrap()
    }

    /// Zero modes in `A − B` AND `A + B`: energy and amplitudes are the
    /// `ε → 0` limit of `A + ε`, for one shared null vector, for two different
    /// ones (the spin rotation of a contaminated UHF), and for null spaces of
    /// different size. The limit is taken from shifts that zero nothing.
    #[test]
    fn zero_modes_of_both_matrices_give_the_shifted_limit() {
        let p = restricted_toy();
        let d = &p.direct;
        let n = d.delta.len();
        let unit = |k: usize| Array1::from_shape_fn(n, |i| f64::from(u8::from(i == k)));
        // e0-e2 turned into general directions by one orthogonal matrix.
        let turn = eigh(&with_diag(&d.a_x, &d.delta)).unwrap().1;
        let cols = |v: &[Array1<f64>]| {
            let mut m = Array2::zeros((n, v.len()));
            for (k, c) in v.iter().enumerate() {
                m.column_mut(k).assign(&turn.dot(c));
            }
            m
        };
        let at = |c: f64| unit(0) * c + unit(1) * (1.0 - c * c).sqrt();
        let cases = [
            ("shared", cols(&[unit(0)]), cols(&[unit(0)]), 1.0),
            ("spin rotation", cols(&[unit(0)]), cols(&[at(0.985)]), 0.985),
            ("contaminated", cols(&[unit(0)]), cols(&[at(0.3)]), 0.3),
            (
                "two and one",
                cols(&[unit(0), unit(2)]),
                cols(&[at(0.6)]),
                0.6,
            ),
            ("orthogonal", cols(&[unit(0)]), cols(&[unit(1)]), 0.0),
        ];
        for (name, minus, plus, cos) in &cases {
            let null = (minus, plus);
            let solve = |noise, eps| {
                let (a_x, b) = with_null_vectors(&d.delta, d, null, noise, eps);
                let sol = solve_ring("z".into(), &d.delta, &a_x, &b);
                (b, sol.unwrap())
            };
            let (b, sol) = solve((0.0, 0.0), 0.0);
            let sol = sol.unwrap_or_else(|s| panic!("{name}: refused {s:?}"));
            let s = &sol.stability;
            assert_eq!(
                (s.zero_modes_a_minus_b, s.zero_modes_a_plus_b),
                (minus.ncols(), plus.ncols()),
                "{name}"
            );
            assert!((s.zero_mode_overlap.unwrap() - cos).abs() < 1e-9, "{name}");
            let note = s.zero_mode_note().unwrap();
            assert_eq!(
                note.contains("numbers differ"),
                minus.ncols() != plus.ncols(),
                "{note}"
            );
            assert!(sol.residual < 1e-10, "{name}: residual {}", sol.residual);
            assert!((0.5 * dot(&b, &sol.t) - sol.plasmon).abs() < 1e-10);
            let alone = minus.ncols() != plus.ncols() || *cos == 0.0;
            // The mode is at eps / cos, so the series in eps needs shifts
            // that shrink with the cosine; the smallest is still 3.6e-4.
            let step = if alone { 2e-2 } else { 4e-3 * cos * cos };
            let limit = |f: &dyn Fn(RingSolution) -> Array2<f64>| {
                to_zero_shift(|e| f(solve((0.0, 0.0), e).1.unwrap()), alone, step)
            };
            let tol = if alone { 1e-5 } else { 1e-9 };
            let e = limit(&|s| Array2::from_elem((1, 1), s.plasmon))[(0, 0)];
            assert!(
                (e - sol.plasmon).abs() < tol,
                "{name}: plasmon {} vs limit {e}",
                sol.plasmon
            );
            let t = limit(&|s| s.t);
            let off = (&t - &sol.t).iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(off < tol, "{name}: amplitudes off by {off:.2e}");

            // Noise inside the tolerance, either sign, changes nothing.
            for noise in [(3e-5, 3e-5), (-3e-5, -3e-5), (3e-5, -3e-5), (-9e-5, 0.0)] {
                let (_, sn) = solve(noise, 0.0);
                let sn = sn.unwrap_or_else(|s| panic!("{name} {noise:?}: refused {s:?}"));
                assert!(
                    (sn.plasmon - sol.plasmon).abs() < 1e-11,
                    "{name} {noise:?}: {} vs {}",
                    sn.plasmon,
                    sol.plasmon
                );
                let largest = noise.0.abs().max(noise.1.abs());
                assert!((sn.stability.max_abs_zero_mode - largest).abs() < 1e-12);
            }
            // A real, if small, instability in one matrix is refused.
            for noise in [(-1.1e-4, 0.0), (0.0, -1.1e-4), (-1.1e-4, 1.1e-4)] {
                let (_, sn) = solve(noise, 0.0);
                let s = sn.err().unwrap_or_else(|| panic!("{name} {noise:?}: ran"));
                assert!(!s.stable && unstable_reason(&s).contains("unstable"));
            }
        }
    }

    /// A shared zero mode with `ε` in `A − B` and `κε` in `A + B`: the energy
    /// `½ tr(B T)` has one limit for every `κ`, `½ tr(K T)` has not. So SO2
    /// refuses the zero mode in the channel it uses, SO1 in the triplet, and
    /// RPAx-II runs with either.
    #[test]
    fn a_shared_zero_mode_refuses_only_the_variants_it_makes_ambiguous() {
        let p = restricted_toy();
        let k = p.k();
        let d = &p.direct;
        let n = d.delta.len();
        let v = eigh(&with_diag(&d.a_x, &d.delta)).unwrap().1;
        let null = v.slice(s![.., ..1]).to_owned();
        let vv = null.dot(&null.t());
        let at = |kappa: f64| {
            let f = |eps: f64| {
                let (a_x, b) =
                    with_null_vectors(&d.delta, d, (&null, &null), (eps, kappa * eps), 0.0);
                let t = solve_ring("s".into(), &d.delta, &a_x, &b)
                    .unwrap()
                    .unwrap()
                    .t;
                Array2::from_shape_vec((1, 2), vec![0.5 * dot(&b, &t), 0.5 * dot(k, &t)]).unwrap()
            };
            to_zero_shift(f, false, 4e-3)
        };
        let equal = at(1.0);
        let k_vv = dot(k, &vv);
        assert!(k_vv > 1e-3, "the toy must couple the mode: {k_vv}");
        for kappa in [0.25f64, 4.0] {
            let e = at(kappa);
            assert!((e[(0, 0)] - equal[(0, 0)]).abs() < 1e-9, "kappa {kappa}");
            let r = kappa.sqrt();
            let want = 0.5 * k_vv * (1.0 - r) / (1.0 + r);
            let got = e[(0, 1)] - equal[(0, 1)];
            assert!((got - want).abs() < 1e-9, "kappa {kappa}: {got} vs {want}");
        }

        let (a_x, b) = with_null_vectors(&d.delta, d, (&null, &null), (0.0, 0.0), 0.0);
        let mut in_singlet = restricted_toy();
        in_singlet.direct.a_x = a_x;
        in_singlet.direct.b_x = b;
        let x = &p.exchange_only;
        let (a_x, b) = with_null_vectors(&x.delta, x, (&null, &null), (0.0, 0.0), 0.0);
        let mut in_triplet = restricted_toy();
        in_triplet.exchange_only.a_x = a_x;
        in_triplet.exchange_only.b_x = b;
        assert_eq!(n, x.delta.len());
        for (p, refused, runs) in [
            (in_singlet, RpaVariant::So2, RpaVariant::So1),
            (in_triplet, RpaVariant::So1, RpaVariant::So2),
        ] {
            let r = p.energies(&RpaVariant::ALL, 8).unwrap();
            let why = r.variants.iter().find(|x| x.0 == refused).unwrap();
            match &why.1 {
                VariantOutcome::Unavailable(w) => {
                    assert!(w.contains("no unique value"), "{refused:?}: {w}");
                }
                VariantOutcome::Energy(e) => panic!("{refused:?} returned {e}"),
            }
            assert!(r.energy(runs).is_some(), "{runs:?}: {:?}", r.variants);
            let ii = r.energy(RpaVariant::RpaxII).unwrap();
            assert!((ii - p.rpax(None).unwrap().energy().unwrap()).abs() < 1e-10);
        }
    }

    #[test]
    fn instability_is_reported_not_silent() {
        // Pull the triplet A below zero: its A−B and A+B become indefinite.
        let mut p = restricted_toy();
        for k in 0..p.exchange_only.delta.len() {
            p.exchange_only.a_x[(k, k)] -= 10.0;
        }
        let r = p.energies(&RpaVariant::ALL, 8).unwrap();
        assert!(r.energy(RpaVariant::Drpa).is_some());
        assert!(r.energy(RpaVariant::RpaxII).is_none());
        assert!(r.energy(RpaVariant::So1).is_none());
        assert!(r.energy(RpaVariant::So2).is_some());
        assert!(r
            .stability
            .iter()
            .any(|s| !s.stable && s.channel.starts_with("triplet")));
    }

    /// One excitation with `Δ = 1`, `A' = −0.91`, `B = 0.1`: `A − B` is
    /// `1 − 1.01 α`, positive on every node of the default 8-point rule
    /// (largest node 0.9801) and negative from `α = 0.990` on.
    fn crossing_problem() -> RingProblem {
        let one = |x: f64| Array2::from_elem((1, 1), x);
        let channel = |name, k: Option<Array2<f64>>| RingChannel {
            name,
            delta: Array1::from_elem(1, 1.0),
            k,
            a_x: one(-0.91),
            b_x: one(0.1),
            rpax_ii_weight: 0.25,
        };
        RingProblem {
            unrestricted: false,
            direct: channel("singlet", Some(one(0.1))),
            exchange_only: channel("triplet", None),
        }
    }

    #[test]
    fn rpax_i_refuses_a_path_that_ends_in_an_instability() {
        let p = crossing_problem();
        // The premise: no node of the default rule sees the instability.
        let (nodes, _) = gl_unit(DEFAULT_COUPLING_POINTS);
        for &alpha in &nodes {
            let d = &p.direct;
            assert!(
                ac_q("n".into(), &d.delta, &d.a_x, &d.b_x, alpha)
                    .unwrap()
                    .is_ok(),
                "node {alpha} should be stable"
            );
        }
        let r = p
            .energies(&[RpaVariant::RpaxI], DEFAULT_COUPLING_POINTS)
            .unwrap();
        match &r.variants[0].1 {
            VariantOutcome::Unavailable(why) => {
                assert!(why.contains("crosses an instability"), "{why}")
            }
            VariantOutcome::Energy(e) => panic!("RPAx-I returned {e} across an instability"),
        }
    }

    #[test]
    fn rpax_i_keeps_a_zero_mode_endpoint() {
        // A' = −0.9 puts A − B at exactly zero at α = 1, reached from the
        // stable side: the interior nodes still give an energy.
        let mut p = crossing_problem();
        p.direct.a_x[(0, 0)] = -0.9;
        let r = p
            .energies(&[RpaVariant::RpaxI], DEFAULT_COUPLING_POINTS)
            .unwrap();
        assert!(r.energy(RpaVariant::RpaxI).is_some(), "{:?}", r.variants);
    }

    #[test]
    fn dense_solves_are_checked_against_the_explicit_budget() {
        let p = restricted_toy();
        let n = p.direct.delta.len();
        // The ring blocks (five n×n matrices) and one ring solve.
        let fits = (held_elems(n, n) + ring_solve_elems(n)) * 8;
        assert!(p
            .energies_within(&[RpaVariant::Drpa], 8, Some(fits))
            .is_ok());
        let err = p
            .energies_within(&[RpaVariant::Drpa], 8, Some(fits - 1))
            .unwrap_err();
        assert!(format!("{err}").contains("memory budget"), "{err}");
        // The coupling-constant solves take the same budget.
        assert!(p
            .energies_within(&[RpaVariant::RpaxI], 8, Some(fits - 1))
            .is_err());
    }

    /// The plasmon form `½ [E_pl(S) + 3 E_pl(T)]` is RPAx-II (`¼ tr(¹B ¹T) +
    /// ¾ tr(³B ³T)`, amplitudes from the Riccati solve), restricted and
    /// spin-orbital alike.
    #[test]
    fn rpax_plasmon_is_rpax_ii() {
        for p in [restricted_toy(), unrestricted_copy_toy()] {
            let x = p.rpax(None).unwrap();
            let ii = p.energies(&[RpaVariant::RpaxII], 8).unwrap();
            let (e, e_ii) = (x.e_corr.unwrap(), ii.energy(RpaVariant::RpaxII).unwrap());
            assert!((e - e_ii).abs() < 1e-12, "plasmon {e} vs RPAx-II {e_ii}");
            for c in &x.channels {
                assert!(c.stability.stable && c.stability.min_omega_sq.unwrap() > 0.0);
            }
        }
        let r = restricted_toy().rpax(None).unwrap();
        let u = unrestricted_copy_toy().rpax(None).unwrap();
        // The certificate names the sum that was taken.
        for (x, names, weights, sum) in [
            (
                &r,
                ["singlet-exchange", "triplet-exchange"],
                [0.5, 1.5],
                "1/2 [E_pl(singlet) + 3 E_pl(triplet)]",
            ),
            (
                &u,
                ["spin-conserving-exchange", "spin-flip-exchange"],
                [0.5, 0.5],
                "1/2 [E_pl(spin-conserving) + E_pl(spin-flip)]",
            ),
        ] {
            let channels = x.channels.iter().map(|c| (c.channel.as_str(), c.weight));
            assert!(channels.eq(names.into_iter().zip(weights)));
            let c = crate::certificate::rpax_certificate(
                &ferric_core::certificate::Certificate::for_method_kind("rhf"),
                "aux",
                0,
                &Operator::coulomb(),
                x,
            );
            let route = c.routes.iter().find(|r| r.name == "rpa-energy").unwrap();
            assert_eq!(route.detail, format!("dense plasmon formula, {sum}"));
        }
        assert!((u.e_corr.unwrap() - r.e_corr.unwrap()).abs() < 1e-10);
    }

    /// Sharp identity: the second-order term `½ [E2(S) + 3 E2(T)]` is MP2
    /// with exchange, and the weight-free `E2(S) + 3 E2(T)` is twice it
    /// (the normalization bug this guards against). The `λ → 0` limit of
    /// the full plasmon energy agrees.
    #[test]
    fn rpax_second_order_is_mp2() {
        let p = restricted_toy();
        let r = p.rpax(None).unwrap();
        assert!(
            (r.second_order - r.mp2).abs() < 1e-15,
            "{} vs MP2 {}",
            r.second_order,
            r.mp2
        );
        let naive = r.channels[0].second_order + 3.0 * r.channels[1].second_order;
        assert!((naive - 2.0 * r.mp2).abs() < 1e-15);
        let lam = 1e-4;
        let e = p.scaled(lam).rpax(None).unwrap().e_corr.unwrap() / (lam * lam);
        assert!((e - r.mp2).abs() < 1e-3 * r.mp2.abs(), "{e} vs {}", r.mp2);
    }

    /// With exchange off (`J' = X' = 0`: singlet `A' = B = K`) the singlet
    /// plasmon is the dRPA energy.
    #[test]
    fn rpax_singlet_without_exchange_is_drpa() {
        let mut p = restricted_toy();
        let k = p.direct.k.clone().unwrap();
        p.direct.a_x = k.clone();
        p.direct.b_x = k;
        let drpa = p.energies(&[RpaVariant::Drpa], 8).unwrap();
        let x = p.rpax(None).unwrap();
        let (es, ed) = (
            x.channels[0].plasmon.unwrap(),
            drpa.energy(RpaVariant::Drpa).unwrap(),
        );
        assert!((es - ed).abs() < 1e-12, "singlet {es} vs dRPA {ed}");
    }

    /// An unstable triplet: no energy (never a NaN), an error naming the
    /// channel, and its negative smallest `Ω²`; the singlet still has one.
    #[test]
    fn rpax_reports_a_triplet_instability() {
        let mut p = restricted_toy();
        for k in 0..p.exchange_only.delta.len() {
            p.exchange_only.b_x[(k, k)] -= 3.0;
        }
        let r = p.rpax(None).unwrap();
        assert!(r.e_corr.is_none() && r.total_energy().is_none());
        let t = &r.channels[1];
        assert!(t.plasmon.is_none() && !t.stability.stable);
        let w2 = t
            .stability
            .min_omega_sq
            .expect("A - B stays positive definite");
        assert!(w2 < 0.0, "{w2}");
        assert!(r.channels[0].plasmon.is_some());
        let err = format!("{}", r.energy().unwrap_err());
        assert!(
            err.contains("triplet-exchange") && err.contains("Omega^2"),
            "{err}"
        );
    }

    #[test]
    fn rpax_is_refused_over_budget() {
        let p = restricted_toy();
        let n = p.direct.delta.len();
        let need = (held_elems(n, n) + ring_solve_elems(n)) * 8;
        assert!(p.rpax(Some(need)).is_ok());
        assert!(p.rpax(Some(need - 1)).is_err());
        assert_eq!(rpax_peak_bytes(3, 4, 0, Operator::coulomb()), need);
        // terf holds the Coulomb blocks while the terfc ones are built.
        assert_eq!(
            construction_peak_bytes(&[(3, 4)], 6, Operator::terf(1.0))
                - construction_peak_bytes(&[(3, 4)], 6, Operator::erfc(0.3)),
            held_elems(12, 12) * 8
        );
    }

    #[test]
    fn construction_preflight_counts_factors_and_blocks() {
        // Restricted, o = 10, v = 25, naux = 0: 8 blocks of 250×250 doubles.
        assert_eq!(construction_bytes(&[(10, 25)], 0), 8 * 250 * 250 * 8);
        assert!(preflight_construction(&[(10, 25)], (0, 0), Operator::coulomb(), 1 << 20).is_err());
        assert!(preflight_construction(
            &[(10, 25)],
            (0, 0),
            Operator::coulomb(),
            8 * 250 * 250 * 8
        )
        .is_ok());
        // The factors: naux (ov + oo + vv) per spin.
        assert_eq!(
            construction_bytes(&[(2, 3)], 7) - construction_bytes(&[(2, 3)], 0),
            7 * (6 + 4 + 9) * 8
        );
        // Unrestricted: 5 n² + 4 m² with n = 2·3 + 1·4, m = 2·4 + 1·3.
        assert_eq!(
            construction_bytes(&[(2, 3), (1, 4)], 0),
            (5 * 10 * 10 + 4 * 11 * 11) * 8
        );
    }
}
