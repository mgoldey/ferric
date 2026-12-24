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
//! reference. The defaults are listed at [`QuadratureConfig`](crate::config::QuadratureConfig).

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

/// u₀ for the `MiniMax` scheme: a three-entry step table in `n` (0.3 for n ≤ 8,
/// 0.4 for n ≤ 16, 0.5 above) feeding the mapped Gauss-Legendre nodes.
fn optimized_u0(n: usize) -> f64 {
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
}
