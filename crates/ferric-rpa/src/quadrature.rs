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
//! The rules themselves are in `ferric-quadrature`; this module picks one for a
//! reference. The defaults are listed at [`QuadratureConfig`].

use crate::config::{QuadratureConfig, QuadratureScheme, QUAD_ERROR_WARN};
use ferric_core::FerricError;
pub use ferric_quadrature::frequency::{
    chebyshev_tan_nodes, gauss_legendre_nodes, CHEBYSHEV_TAN_RECOMMENDED_U0,
};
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
            (None, scheme) => describe_fixed(scheme, n, cfg.u0),
        }
    }
}

/// The log line of a rule with no error estimate.
fn describe_fixed(scheme: &QuadratureScheme, n: usize, u0: f64) -> String {
    match scheme {
        QuadratureScheme::GaussLegendre => format!("Gauss-Legendre {n} points, u0 = {u0}"),
        QuadratureScheme::ChebyshevTan => format!(
            "Chebyshev-tan {n} points, u0 = {u0}, not placed on the excitation energies; \
             its error falls as 1/n^2"
        ),
        QuadratureScheme::MiniMax => format!(
            "Gauss-Legendre {n} points at the tabulated scale u0 = {} (\"minimax\"), not \
             placed on the excitation energies",
            tabulated_u0(n)
        ),
        QuadratureScheme::Elliptic => format!("elliptic {n} points"),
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
        QuadratureScheme::MiniMax => gauss_legendre_nodes(n, tabulated_u0(n)),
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

/// u₀ for the `MiniMax` scheme: a three-entry step table in `n` (0.3 for n ≤ 8,
/// 0.4 for n ≤ 16, 0.5 above) feeding the mapped Gauss-Legendre nodes. It reads
/// no excitation energy, and nothing in it is a minimax fit.
pub(crate) fn tabulated_u0(n: usize) -> f64 {
    match n {
        1..=8 => 0.3,
        9..=16 => 0.4,
        _ => 0.5,
    }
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

    /// `rule` on `∫₀^∞ e/(ω² + e²) dω`, less the exact π/2.
    fn lorentzian_error(rule: &FrequencyGrid, e: f64) -> f64 {
        let sum: f64 = std::iter::zip(&rule.freqs, &rule.weights)
            .map(|(w, dw)| dw * e / (w * w + e * e))
            .sum();
        sum - std::f64::consts::FRAC_PI_2
    }

    /// `rule` on the one-excitation dRPA energy
    /// `(1/2π)∫[ln(1 + x) − x]dω`, `x = 2bd/(ω² + d²)`, less its closed form
    /// `½(√(d(d + 2b)) − d − b)`.
    fn plasmon_error(rule: &FrequencyGrid, d: f64, b: f64) -> f64 {
        let sum: f64 = std::iter::zip(&rule.freqs, &rule.weights)
            .map(|(w, dw)| {
                let x = 2.0 * b * d / (w * w + d * d);
                dw * (x.ln_1p() - x) / (2.0 * std::f64::consts::PI)
            })
            .sum();
        sum - 0.5 * ((d * (d + 2.0 * b)).sqrt() - d - b)
    }

    fn scheme_grid(scheme: QuadratureScheme, n_points: usize, u0: f64) -> FrequencyGrid {
        let cfg = QuadratureConfig {
            scheme,
            n_points,
            u0,
        };
        build_quadrature(&cfg, &[]).unwrap()
    }

    /// Both maps send `x` and `−x` to frequencies whose product is `u0²`, so
    /// the geometric mean of the nodes is the scale the rule really used.
    fn scale_of(grid: &FrequencyGrid) -> f64 {
        let logs: f64 = grid.freqs.iter().map(|w| w.ln()).sum();
        (logs / grid.freqs.len() as f64).exp()
    }

    /// `minimax` against two closed forms.
    ///
    /// In the Gauss-Legendre variable the Lorentzian is two simple poles at
    /// `z = (±ie − u0)/(±ie + u0)`, on the unit circle, with residues of
    /// magnitude ½. The remainder of the n-point rule on `1/(z − x)` is
    /// `2Q_n(z)/P_n(z) → 2π ρ^−(2n+1)`, `ρ = |z + √(z² − 1)| > 1`, so the error
    /// is at most `2π ρ^−(2n+1)` (10 % is left for the 1/n correction). The
    /// plasmon integrand is a superposition of Lorentzians of width d to
    /// `√(d(d + 2b))`, less one of width d, which gives its bound.
    ///
    /// Planted mistakes: the Jacobian `2u0/(1 − x)` in place of
    /// `2u0/(1 − x)²` breaks the bounds; `cfg.u0` in place of the table breaks
    /// the scale.
    #[test]
    fn minimax_integrates_closed_forms_to_its_pole_bound() {
        use std::f64::consts::PI;
        let mut tightest = 0.0f64;
        for (n, u0) in [(8, 0.3), (12, 0.4), (16, 0.4), (20, 0.5), (48, 0.5)] {
            let grid = scheme_grid(QuadratureScheme::MiniMax, n, 7.0);
            let scale = scale_of(&grid);
            assert!((scale / u0 - 1.0).abs() < 1e-10, "n = {n}: {scale}");
            let bound = |e: f64| {
                // z = exp(i phi), so |z + sqrt(z^2 - 1)| depends on sin(phi) only.
                let sin = 2.0 * u0 * e / (u0 * u0 + e * e);
                let rho = (1.0 + sin).sqrt() + sin.sqrt();
                1.1 * 2.0 * PI * rho.powi(-(2 * n as i32 + 1))
            };
            for e in [0.1, 0.3, 1.0, 3.0, 10.0, 45.0] {
                let err = lorentzian_error(&grid, e).abs();
                assert!(err <= bound(e) + 1e-13, "n = {n}, e = {e}: {err:e}");
                if bound(e) > 1e-10 {
                    tightest = tightest.max(err / bound(e));
                }
                let b = 0.5;
                let top = (e * (e + 2.0 * b)).sqrt();
                let bar = ((top - e) * bound(e).max(bound(top)) + b * bound(e)) / PI;
                let err = plasmon_error(&grid, e, b).abs();
                assert!(err <= bar + 1e-13, "n = {n}, d = {e}: {err:e} > {bar:e}");
            }
        }
        // The bound is reached, so it is not a loose one.
        assert!(tightest > 0.5, "{tightest}");
    }

    /// `chebyshev-tan` against two closed forms.
    ///
    /// The rule is the trapezoid rule in θ with step `h = π/(n + 1)`, and the
    /// integrand does not vanish smoothly at the ends, so by Euler-Maclaurin
    /// its error is `−(h²/12)(f(1) + f(−1))` with `f = g(ω)dω/dx`:
    /// `−(πh²/48)(u0/e + e/u0)` for the Lorentzian and `−(πh²/48) u0 g(0)` for
    /// the plasmon integrand, which falls off as ω⁻⁴. The next order is h²
    /// smaller; at n = 96 that is 1e-3, and the test allows 1 %.
    ///
    /// Planted mistakes: weights `π/n`, a lost `sin θ`, or a fixed `u0` all
    /// move the error away from this value.
    #[test]
    fn chebyshev_tan_misses_closed_forms_by_its_end_terms() {
        use std::f64::consts::PI;
        let n = 96;
        let h = PI / (n as f64 + 1.0);
        let unit = -PI * h * h / 48.0;
        for u0 in [0.5, 1.0] {
            let grid = scheme_grid(QuadratureScheme::ChebyshevTan, n, u0);
            assert!((scale_of(&grid) / u0 - 1.0).abs() < 1e-10);
            for e in [0.2, 0.5, 1.0, 3.0] {
                let ratio = lorentzian_error(&grid, e) / (unit * (u0 / e + e / u0));
                assert!((ratio - 1.0).abs() < 0.01, "u0 = {u0}, e = {e}: {ratio}");
                let b = 0.5;
                let x = 2.0 * b / e;
                let expected = unit * u0 * (x.ln_1p() - x) / (2.0 * PI);
                let ratio = plasmon_error(&grid, e, b) / expected;
                assert!((ratio - 1.0).abs() < 0.01, "u0 = {u0}, d = {e}: {ratio}");
            }
        }
    }

    /// The log names what each fixed rule is. Planted mistake: print the
    /// scheme's name alone.
    #[test]
    fn the_printed_line_says_what_the_fixed_rules_are() {
        let line = |scheme: QuadratureScheme, n_points| {
            let cfg = QuadratureConfig {
                scheme,
                n_points,
                u0: 1.0,
            };
            build_quadrature(&cfg, &[]).unwrap().describe(&cfg)
        };
        let mm = line(QuadratureScheme::MiniMax, 16);
        assert!(mm.starts_with("Gauss-Legendre 16 points"), "{mm}");
        assert!(mm.contains("tabulated scale u0 = 0.4"), "{mm}");
        let ct = line(QuadratureScheme::ChebyshevTan, 48);
        assert!(ct.contains("u0 = 1") && ct.contains("1/n^2"), "{ct}");
    }
}
