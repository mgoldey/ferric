//! Imaginary-frequency quadrature grids for RPA correlation energy.
//!
//! Four schemes:
//! - `Elliptic`: the default of every RPA correlation energy and gradient. The
//!   midpoint rule of [`ferric_quadrature::elliptic`] on the range of the
//!   reference's excitation energies, with a closed-form estimate of its error.
//! - `GaussLegendre`: standard GL nodes mapped to [0,∞) via ω = u₀(1+x)/(1−x).
//!   Unbounded: max ω ~ 100 a.u. at n=20. The grid of the GW self-energy, whose
//!   product integration needs it, and of the α(iω) and C6 grids, which
//!   different molecules share.
//! - `MiniMax`: the same mapped Gauss-Legendre nodes, with u₀ taken from a
//!   three-entry step table in `n_points` (0.3 for n ≤ 8, 0.4 for n ≤ 16, 0.5
//!   above). It is not a minimax-optimized grid.
//! - `ChebyshevTan`: Eshuis-Yarkony-Furche (JCP 132, 234114, 2010) — Chebyshev-2
//!   nodes mapped to [0,∞) via ω = u₀ tan(π(1+x)/4). Its largest node is about
//!   0.4 of the Gauss-Legendre one at equal (n, u₀); both grow as n². Used with
//!   the Laplace χ₀ backend, which falls back to the dense kernel at any node
//!   with ω·t_max > π/2; at equal (n, u₀) the fallback count is within one of
//!   Gauss-Legendre's, and u₀ moves it more than the scheme does.
//!
//! The defaults are listed at [`QuadratureConfig`](crate::config::QuadratureConfig).

use crate::config::{QuadratureConfig, QuadratureScheme, QUAD_ERROR_WARN};
use ferric_core::FerricError;
pub use ferric_quadrature::EllipticRule;

/// Joint Minimax Quadrature arrays (Kaltak, Klimes, Kresse JCTC 2014)
/// that pre-bake the Fourier transform into the weights.
#[derive(Debug, Clone)]
pub struct MinimaxJointQuadrature {
    /// Imaginary-time nodes τ_l at which χ₀(τ) is built.
    pub tau_points: Vec<f64>,
    /// Imaginary-frequency nodes ω_k at which Π(iω) is evaluated.
    pub omega_points: Vec<f64>,
    /// Weights of the ω-integral of the RPA trace-log, one per `omega_points` entry.
    pub omega_weights: Vec<f64>,
    /// W_lk matrix flattened: shape (n_omega, n_tau)
    /// Maps tau-domain values to the omega-domain directly.
    pub w_transform: Vec<f64>,
}

/// Occupied and virtual orbital energies of one spin channel (or of the one
/// closed-shell channel), active orbitals only.
pub type SpinEnergies<'a> = (&'a [f64], &'a [f64]);

/// Frequencies and weights of one run's quadrature:
/// `∫₀^∞ f(ω) dω ≈ Σ_k weights[k] f(freqs[k])`, the Jacobian of the map in the
/// weights.
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyGrid {
    /// Nodes ω_k, Eₕ, ascending.
    pub freqs: Vec<f64>,
    /// Weights w_k.
    pub weights: Vec<f64>,
    /// The elliptic rule's interval and error estimate; `None` for the schemes
    /// that have none.
    pub estimate: Option<RangeEstimate>,
}

/// The interval the elliptic rule was built on and its error there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangeEstimate {
    /// Smallest and largest energy of the interval, Eₕ ([`excitation_range`]).
    pub range: (f64, f64),
    /// Largest relative error η of `∫₀^∞ e/(ω² + e²) dω` for `e` in the
    /// interval. With a positive kernel whose excitation energies lie in the
    /// interval a dRPA energy is off by at most `η Σ_σ Σ_ia,P (B^P_iaσ)²`,
    /// `2η Σ_ia,P (B^P_ia)²` for a closed shell. The interval's upper end is a
    /// choice and terf kernels are not positive ([`excitation_range`]), so for
    /// the energy this is an estimate, not a bound.
    pub relative_error: f64,
}

impl FrequencyGrid {
    /// One line for the log, e.g. `20 elliptic points on excitation energies
    /// 0.52 to 131 Eh, estimated relative error 1.2e-10`.
    pub fn describe(&self, cfg: &QuadratureConfig) -> String {
        let n = self.freqs.len();
        match (&self.estimate, &cfg.scheme) {
            (Some(b), _) => format!(
                "{n} elliptic points on excitation energies {:.3} to {:.4} Eh, estimated \
                 relative error {:.1e}",
                b.range.0, b.range.1, b.relative_error
            ),
            (None, QuadratureScheme::GaussLegendre) => {
                format!("Gauss-Legendre {n} points, u0 = {}", cfg.u0)
            }
            (None, other) => format!("{other:?} {n} points"),
        }
    }
}

/// The interval the elliptic rule is built on, for the excitation energies the
/// dRPA frequency integrand has poles at: from the smallest orbital-energy difference over all spins to
/// twice the largest. The kernel is positive, so the dRPA excitation energies
/// lie above the smallest difference; the factor 2 leaves room for those the
/// interaction lifts above the largest one (the rule's error depends on the
/// logarithm of the interval's ends). It covers them when no eigenvalue of the
/// static dielectric matrix exceeds 4; a larger one, or a kernel that is not
/// positive (terf), can put an excitation outside the interval. Spins with no excitation are skipped;
/// with none at all the integrand is zero and the interval is `(1, 1)`.
///
/// A reference with an occupied orbital above a virtual one has negative
/// differences. The integrand depends on their squares, so the interval then
/// covers their magnitudes, down to `1e-6` of the largest; the interaction can
/// move an excitation below the smallest one, so the run warns.
pub fn excitation_range(spins: &[SpinEnergies<'_>]) -> Result<(f64, f64), FerricError> {
    let min = |e: &[f64]| e.iter().copied().fold(f64::INFINITY, f64::min);
    let max = |e: &[f64]| e.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ends = spins
        .iter()
        .filter(|(occ, vir)| !occ.is_empty() && !vir.is_empty())
        .map(|(occ, vir)| (min(vir) - max(occ), max(vir) - min(occ)))
        .reduce(|x, y| (x.0.min(y.0), x.1.max(y.1)));
    let Some((lo, hi)) = ends else {
        return Ok((1.0, 1.0));
    };
    if !(lo.is_finite() && hi.is_finite()) {
        return Err(FerricError::General(format!(
            "RPA frequency quadrature: orbital-energy differences from {lo} to {hi} Eh"
        )));
    }
    if lo > 0.0 {
        return Ok((lo, 2.0 * hi));
    }
    let hi = hi.max(-lo).max(f64::MIN_POSITIVE);
    let smallest = spins
        .iter()
        .flat_map(|(occ, vir)| {
            occ.iter()
                .flat_map(move |o| vir.iter().map(move |v| (v - o).abs()))
        })
        .filter(|d| *d > 1e-6 * hi)
        .fold(hi, f64::min);
    eprintln!(
        "warning: an occupied orbital lies at or above a virtual one (smallest \
         orbital-energy difference {lo:.3e} Eh); an excitation may lie below the range of the RPA \
         frequency grid, and its error estimate may be too small"
    );
    Ok((smallest, 2.0 * hi))
}

/// The grid of `cfg` for a run on `spins`, one entry per spin channel. Only
/// [`QuadratureScheme::Elliptic`] reads the energies. Warns when its error
/// estimate is above [`QUAD_ERROR_WARN`].
pub fn build_quadrature(
    cfg: &QuadratureConfig,
    spins: &[SpinEnergies<'_>],
) -> Result<FrequencyGrid, FerricError> {
    let n = cfg.n_points;
    let (freqs, weights) = match cfg.scheme {
        QuadratureScheme::Elliptic => {
            let range = excitation_range(spins)?;
            let rule = EllipticRule::new(n, range.0, range.1)?;
            if rule.error_bound > QUAD_ERROR_WARN {
                eprintln!(
                    "warning: {n} frequency points on excitation energies {:.3e} to {:.3e} Eh \
                     leave an estimated relative error of {:.1e}; raise n_quad",
                    range.0, range.1, rule.error_bound
                );
            }
            return Ok(FrequencyGrid {
                freqs: rule.nodes,
                weights: rule.weights,
                estimate: Some(RangeEstimate {
                    range,
                    relative_error: rule.error_bound,
                }),
            });
        }
        QuadratureScheme::GaussLegendre => gauss_legendre_nodes(n, cfg.u0),
        QuadratureScheme::MiniMax => gauss_legendre_nodes(n, optimized_u0(n)),
        QuadratureScheme::ChebyshevTan => chebyshev_tan_nodes(n, cfg.u0),
    };
    Ok(FrequencyGrid {
        freqs,
        weights,
        estimate: None,
    })
}

/// [`build_quadrature`] on the active orbitals of `scf`: what a run on that
/// reference integrates with.
pub fn grid_of_reference(
    cfg: &QuadratureConfig,
    mol: &ferric_core::mol::Molecule,
    scf: &ferric_scf::ScfResult,
    frozen_core: usize,
) -> Result<FrequencyGrid, FerricError> {
    let view;
    let scf = if matches!(scf.spin, ferric_scf::Spin::Restricted) {
        scf
    } else {
        view = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?;
        &view
    };
    let spaces = scf.orbital_spaces(mol, frozen_core)?;
    if matches!(scf.spin, ferric_scf::Spin::Restricted) {
        let (s, e) = (spaces.closed_shell()?, scf.eps_r());
        return build_quadrature(
            cfg,
            &[(s.active_occupied().energies(e), s.virtuals().energies(e))],
        );
    }
    let [a, b] = spaces.alpha_beta()?;
    let (ea, eb) = (scf.eps_a(), scf.eps_b());
    build_quadrature(
        cfg,
        &[
            (a.active_occupied().energies(ea), a.virtuals().energies(ea)),
            (b.active_occupied().energies(eb), b.virtuals().energies(eb)),
        ],
    )
}

/// Recommended u₀ for ChebyshevTan when paired with Laplace χ₀: smaller
/// u₀ pushes more quadrature points into the Laplace-safe regime (ω·t_max
/// < π/2). On H2O/cc-pVDZ with t_max ≈ 1.5, u₀ = 0.2 keeps 16/20 points on
/// the cheap Laplace path; u₀ = 0.5 keeps only 13/20 (Gauss-Legendre: 15 and
/// 12). Calibrated for the Laplace backend only. Smaller still means
/// the high-ω tail is undersampled, so 0.2 balances safe-fraction vs
/// integrand coverage.
pub const CHEBYSHEV_TAN_RECOMMENDED_U0: f64 = 0.2;

/// Modified Gauss-Chebyshev nodes on `[0,∞)` via the tan-map of
/// Eshuis-Yarkony-Furche (JCP 132, 234114, 2010 §III).
///
/// Transform: ω = u₀ · tan(π(1+x)/4) with x ∈ (−1, 1).
/// Chebyshev-2 weight: w_k^cheb = π/(n+1) · sin²(π·k/(n+1)) on x_k = cos(π·k/(n+1)).
/// Final weight absorbs Jacobian and 1/√(1−x²): w_k = π/(n+1) · sin(θ_k) · (u₀ π/4) · sec²(arg).
///
/// In θ this is the trapezoid rule, so on smooth integrands the error falls
/// as O(n⁻²). The largest node is ω_max = u₀·cot((π/2)·sin²(π/(2(n+1)))):
/// finite at every n, growing as n², and about 0.4 of the Gauss-Legendre
/// map's largest node at equal (n, u₀) (57 vs 145 at n = 20, u₀ = 0.5).
/// The Laplace χ₀ backend falls back to the dense kernel at any node with
/// ω·t_max > π/2. At equal (n, u₀) this grid sends about as many nodes to that
/// fallback as Gauss-Legendre, one fewer or one more depending on t_max (n = 20,
/// u₀ = 0.5: 13 safe nodes to Gauss-Legendre's 12 at t_max ≈ 1.5, but 13 dense
/// nodes to its 12 at t_max = 2π).
/// Lowering u₀ moves more nodes onto the Laplace path than the scheme choice does.
pub fn chebyshev_tan_nodes(n: usize, u0: f64) -> (Vec<f64>, Vec<f64>) {
    let mut freqs = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let np1 = (n + 1) as f64;
    let pi = std::f64::consts::PI;
    for k in 1..=n {
        let theta_k = pi * (k as f64) / np1;
        let x_k = theta_k.cos();
        let arg = pi * (1.0 + x_k) / 4.0;
        let omega_k = u0 * arg.tan();
        let sec2 = 1.0 / arg.cos().powi(2);
        // w_k^cheb-2 · Jacobian · 1/sqrt(1-x²)
        //   = π/(n+1) · sin²(θ) · (u₀π/4)·sec²(arg) / sin(θ)
        //   = π/(n+1) · sin(θ) · (u₀π/4) · sec²(arg)
        let w_k = (pi / np1) * theta_k.sin() * (u0 * pi / 4.0) * sec2;
        freqs.push(omega_k);
        weights.push(w_k);
    }
    (freqs, weights)
}

/// Mapped Gauss-Legendre nodes on [0,∞).
///
/// Transform: ω = u₀(1+x)/(1−x), where x_k are standard GL nodes on (−1,1).
/// Jacobian: dω/dx = 2u₀/(1−x)².
/// Transformed weight: w̃_k = w_k · 2u₀ / (1−x_k)².
pub fn gauss_legendre_nodes(n: usize, u0: f64) -> (Vec<f64>, Vec<f64>) {
    let (x, w) = gl_nodes_weights(n);
    let freqs: Vec<f64> = x.iter().map(|&xi| u0 * (1.0 + xi) / (1.0 - xi)).collect();
    let weights: Vec<f64> = x
        .iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| wi * 2.0 * u0 / (1.0 - xi).powi(2))
        .collect();
    (freqs, weights)
}

/// u₀ for the `MiniMax` scheme: a three-entry step table in `n` (0.3 for n ≤ 8,
/// 0.4 for n ≤ 16, 0.5 above) feeding the mapped Gauss-Legendre nodes.
fn optimized_u0(n: usize) -> f64 {
    match n {
        1..=8 => 0.3,
        9..=16 => 0.4,
        _ => 0.5,
    }
}

/// Standard Gauss-Legendre nodes and weights on (−1, 1).
///
/// Uses Newton's method to find roots of the Legendre polynomial P_n(x).
pub(crate) fn gl_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0f64; n];
    let mut w = vec![0.0f64; n];
    let m = n.div_ceil(2);
    for i in 0..m {
        let mut xi = (std::f64::consts::PI * (4 * i + 3) as f64 / (4 * n + 2) as f64).cos();
        for _ in 0..100 {
            let (p, dp) = legendre_and_deriv(n, xi);
            let dx = -p / dp;
            xi += dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        let (_, dp) = legendre_and_deriv(n, xi);
        let wi = 2.0 / ((1.0 - xi * xi) * dp * dp);
        x[i] = -xi;
        x[n - 1 - i] = xi;
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    // Sort ascending
    let mut pairs: Vec<(f64, f64)> = x.into_iter().zip(w).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let x: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let w: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    (x, w)
}

/// Legendre polynomial P_n(x) and its derivative P_n'(x) via recurrence.
fn legendre_and_deriv(n: usize, x: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    if n == 1 {
        return (x, 1.0);
    }
    let mut p_prev = 1.0f64;
    let mut p_curr = x;
    for k in 2..=n {
        let p_next = ((2 * k - 1) as f64 * x * p_curr - (k - 1) as f64 * p_prev) / k as f64;
        p_prev = p_curr;
        p_curr = p_next;
    }
    let dp = n as f64 * (x * p_curr - p_prev) / (x * x - 1.0);
    (p_curr, dp)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The interval covers both spins, skips an empty one, and takes the
    /// magnitudes when an occupied orbital lies above a virtual one.
    #[test]
    fn excitation_range_spans_the_spins() {
        let a: SpinEnergies = (&[-2.0, -0.5], &[0.1, 3.0]);
        let b: SpinEnergies = (&[-1.9], &[-0.4, 3.5]);
        assert_eq!(excitation_range(&[a]).unwrap(), (0.6, 10.0));
        assert_eq!(excitation_range(&[a, b]).unwrap(), (0.6, 10.8));
        assert_eq!(excitation_range(&[a, (&[], &[1.0])]).unwrap(), (0.6, 10.0));
        assert_eq!(excitation_range(&[(&[], &[1.0])]).unwrap(), (1.0, 1.0));
        let swapped: SpinEnergies = (&[-2.0, 0.25], &[0.0, 3.0]);
        assert_eq!(excitation_range(&[swapped]).unwrap(), (0.25, 10.0));
        let degenerate: SpinEnergies = (&[-2.0, 0.0], &[0.0, 3.0]);
        assert_eq!(excitation_range(&[degenerate]).unwrap(), (2.0, 10.0));
        assert!(excitation_range(&[(&[f64::NAN], &[f64::INFINITY])]).is_err());
    }

    /// One excitation: `E_c = ½(√(D(D + 2b)) − D − b)` in closed form, over a
    /// range wide enough for all-electron neon in cc-pVQZ (gaps 1 to 170 Eh).
    /// The default rule reaches it to its bound at every D; the 48-point
    /// Gauss-Legendre map misses the largest ones by more than 1e-7.
    #[test]
    fn the_default_rule_integrates_core_excitations() {
        let ends: SpinEnergies = (&[-33.0, -0.9], &[0.1, 137.0]);
        let cfg = QuadratureConfig::elliptic_default();
        let grid = build_quadrature(&cfg, &[ends]).unwrap();
        let eta = grid.estimate.unwrap().relative_error;
        assert!(eta < 1e-9, "{eta:e}");
        let gl = build_quadrature(
            &QuadratureConfig {
                n_points: 48,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
        let energy = |g: &FrequencyGrid, d: f64, b: f64| -> f64 {
            g.freqs
                .iter()
                .zip(&g.weights)
                .map(|(u, w)| {
                    let x = 2.0 * b * d / (u * u + d * d);
                    w * (x.ln_1p() - x) / (2.0 * std::f64::consts::PI)
                })
                .sum()
        };
        let mut gl_worst = 0.0f64;
        for d in [1.0_f64, 5.0, 33.0, 100.0, 170.0] {
            let b = 0.5;
            let exact = 0.5 * ((d * (d + 2.0 * b)).sqrt() - d - b);
            let err = (energy(&grid, d, b) - exact).abs();
            assert!(err <= 2.0 * eta * b + 1e-13, "D = {d}: {err:e}");
            gl_worst = gl_worst.max((energy(&gl, d, b) - exact).abs());
        }
        assert!(gl_worst > 1e-7, "{gl_worst:e}");
    }

    #[test]
    fn gl_weights_sum_to_pi_over_2() {
        // For f(ω) = 1/(1+ω²), ∫₀^∞ dω = π/2.
        let (freqs, weights) = gauss_legendre_nodes(20, 0.5);
        let sum: f64 = freqs
            .iter()
            .zip(weights.iter())
            .map(|(w, wt)| wt / (1.0 + w * w))
            .sum();
        assert!(
            (sum - std::f64::consts::FRAC_PI_2).abs() < 1e-4,
            "GL quadrature error: |sum - π/2| = {}",
            (sum - std::f64::consts::FRAC_PI_2).abs()
        );
    }

    #[test]
    fn chebyshev_tan_weights_sum_to_pi_over_2() {
        // Same target as GL — must integrate 1/(1+ω²) to π/2 on [0,∞).
        let (freqs, weights) = chebyshev_tan_nodes(20, 0.5);
        let sum: f64 = freqs
            .iter()
            .zip(weights.iter())
            .map(|(w, wt)| wt / (1.0 + w * w))
            .sum();
        // Cheb-2 + tan-map converges as O(n⁻²) (error 3.7e-3 here); see
        // chebyshev_tan_lorentzian_error_falls_as_n_to_the_minus_two.
        assert!(
            (sum - std::f64::consts::FRAC_PI_2).abs() < 1e-2,
            "Cheb-tan: |sum - π/2| = {}",
            (sum - std::f64::consts::FRAC_PI_2).abs()
        );
    }

    #[test]
    fn chebyshev_tan_omega_max_finite() {
        // GL n=20, u₀=0.5 gives max ω ≈ 145; Cheb-tan with the same
        // parameters gives ≈ 57. The exact value is pinned by
        // chebyshev_tan_largest_node_matches_closed_form.
        let (freqs, _) = chebyshev_tan_nodes(20, 0.5);
        let omega_max = freqs.iter().cloned().fold(0.0_f64, f64::max);
        assert!(
            omega_max < 100.0,
            "Cheb-tan max ω = {}, should be tighter than GL (~145)",
            omega_max
        );
    }

    /// Exactness anchor for the Chebyshev-Tan weight. For the Lorentzian
    /// f(ω) = u₀/(u₀² + ω²), the tan-map Jacobian cancels f exactly:
    /// f(ω(x))·dω/dx = π/4 for every x. The rule therefore reduces to
    /// (π/4)·(π/(n+1))·Σ_k sin θ_k = (π/4)·(π/(n+1))·cot(π/(2(n+1))), a closed
    /// form that holds to round-off at every n. Any change to the sin θ
    /// factor, the 1/(n+1) step, the u₀π/4 factor or the sec² Jacobian
    /// breaks it.
    #[test]
    fn chebyshev_tan_lorentzian_at_a_equals_u0_matches_closed_form() {
        let pi = std::f64::consts::PI;
        for &u0 in &[0.2, 0.5, 1.3] {
            for &n in &[1usize, 4, 14, 20, 64] {
                let (freqs, weights) = chebyshev_tan_nodes(n, u0);
                let sum: f64 = freqs
                    .iter()
                    .zip(&weights)
                    .map(|(w, wt)| wt * u0 / (u0 * u0 + w * w))
                    .sum();
                let np1 = (n + 1) as f64;
                let exact = (pi / 4.0) * (pi / np1) / (pi / (2.0 * np1)).tan();
                assert!(
                    (sum - exact).abs() < 1e-13,
                    "u0={u0} n={n}: rule {sum} vs closed form {exact}"
                );
            }
        }
    }

    /// Convergence of the Chebyshev-Tan rule on ∫₀^∞ a/(a²+ω²) dω = π/2 with
    /// a ≠ u₀. The rule is the trapezoid rule in θ on an integrand that
    /// vanishes like sin θ at both ends, so the error is O(n⁻²): doubling n
    /// divides it by about 4.
    #[test]
    fn chebyshev_tan_lorentzian_error_falls_as_n_to_the_minus_two() {
        let half_pi = std::f64::consts::FRAC_PI_2;
        let u0 = 0.5;
        for &a in &[0.3, 3.0] {
            let err = |n: usize| {
                let (freqs, weights) = chebyshev_tan_nodes(n, u0);
                let sum: f64 = freqs
                    .iter()
                    .zip(&weights)
                    .map(|(w, wt)| wt * a / (a * a + w * w))
                    .sum();
                (sum - half_pi).abs()
            };
            let (e20, e40, e80) = (err(20), err(40), err(80));
            assert!(e80 < 1e-3, "a={a}: error at n=80 is {e80}");
            for (lo, hi) in [(e20, e40), (e40, e80)] {
                let ratio = lo / hi;
                assert!(
                    (3.5..4.5).contains(&ratio),
                    "a={a}: error ratio on doubling n is {ratio} (expected ~4)"
                );
            }
        }
    }

    /// The largest Chebyshev-Tan node is at k = 1:
    /// ω_max = u₀·cot((π/2)·sin²(π/(2(n+1)))). It is finite at every n and
    /// grows as n², like the Gauss-Legendre map's largest node; at equal
    /// (n, u₀) it is about 0.4 of the Gauss-Legendre one.
    #[test]
    fn chebyshev_tan_largest_node_matches_closed_form() {
        let pi = std::f64::consts::PI;
        for &(n, u0) in &[(10usize, 0.5), (20, 0.5), (20, 0.2), (40, 1.0)] {
            let (freqs, _) = chebyshev_tan_nodes(n, u0);
            let omega_max = freqs.iter().cloned().fold(0.0_f64, f64::max);
            let s = (pi / (2.0 * (n + 1) as f64)).sin();
            let exact = u0 / (0.5 * pi * s * s).tan();
            assert!(
                ((omega_max - exact) / exact).abs() < 1e-12,
                "n={n} u0={u0}: largest node {omega_max} vs closed form {exact}"
            );
            let (gl_freqs, _) = gauss_legendre_nodes(n, u0);
            let gl_max = gl_freqs.iter().cloned().fold(0.0_f64, f64::max);
            let ratio = omega_max / gl_max;
            assert!(
                (0.3..0.5).contains(&ratio),
                "n={n} u0={u0}: CT/GL largest-node ratio {ratio}"
            );
        }
    }

    #[test]
    fn nodes_are_positive() {
        let (freqs, weights) = gauss_legendre_nodes(12, 0.5);
        assert_eq!(freqs.len(), 12);
        assert_eq!(weights.len(), 12);
        for (&f, &w) in freqs.iter().zip(weights.iter()) {
            assert!(f > 0.0, "freq must be positive, got {}", f);
            assert!(w > 0.0, "weight must be positive, got {}", w);
        }
    }
}
