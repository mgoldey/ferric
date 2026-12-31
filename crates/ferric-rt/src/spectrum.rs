//! The absorption spectrum of a delta-kick run.

use num_complex::Complex64;

/// The polarizability along the kick at one frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectrumPoint {
    /// Angular frequency (Hartree).
    pub omega: f64,
    /// `α_nn(ω)`, atomic units.
    pub polarizability: Complex64,
    /// Dipole strength function `(2ω/π) Im α_nn(ω)`, whose area is the sum of
    /// the oscillator strengths along `n`.
    pub strength: f64,
}

/// Largest frequency (Hartree) of a spectrum whose grid is not given.
pub const DEFAULT_OMEGA_MAX: f64 = 2.0;
/// Number of frequencies of a spectrum whose grid is not given.
pub const DEFAULT_N_OMEGA: usize = 2001;

/// The damping of a spectrum whose damping is not given: the signal has decayed
/// by `e⁻⁴` at the end of the propagation.
#[must_use]
pub fn default_damping(total_time: f64) -> f64 {
    4.0 / total_time
}

/// `n` frequencies from 0 to `omega_max`, both included.
#[must_use]
pub fn uniform_omegas(omega_max: f64, n: usize) -> Vec<f64> {
    let step = omega_max / n.saturating_sub(1).max(1) as f64;
    (0..n).map(|k| step * k as f64).collect()
}

/// The local maxima of the strength function that reach `fraction` of the
/// largest, in order of frequency.
#[must_use]
pub fn spectrum_peaks(points: &[SpectrumPoint], fraction: f64) -> Vec<SpectrumPoint> {
    let top = points.iter().fold(0.0_f64, |m, p| m.max(p.strength));
    points
        .windows(3)
        .filter(|w| {
            w[1].strength > w[0].strength
                && w[1].strength >= w[2].strength
                && w[1].strength >= fraction * top
        })
        .map(|w| w[1])
        .collect()
}

/// `α(ω) = κ⁻¹ ∫ (μ(t) − μ(0)) e^{(iω − γ) t} dt` by the trapezoidal rule,
/// with `μ` the dipole along the kick, `κ` its strength and `γ` the damping.
///
/// The peaks have half width `γ`, and two lines closer than about `2π/T`
/// (`T` the propagated time) are not resolved. With `γ T` small the signal is
/// cut off and the peaks ring.
#[must_use]
pub fn kick_spectrum(
    times: &[f64],
    dipole: &[f64],
    kappa: f64,
    damping: f64,
    omegas: &[f64],
) -> Vec<SpectrumPoint> {
    let mu0 = dipole.first().copied().unwrap_or(0.0);
    omegas
        .iter()
        .map(|&omega| {
            let f = |k: usize| {
                (dipole[k] - mu0) * Complex64::new(-damping * times[k], omega * times[k]).exp()
            };
            let sum: Complex64 = (1..times.len().min(dipole.len()))
                .map(|k| 0.5 * (times[k] - times[k - 1]) * (f(k) + f(k - 1)))
                .sum();
            let polarizability = sum / kappa;
            SpectrumPoint {
                omega,
                polarizability,
                strength: 2.0 * omega / std::f64::consts::PI * polarizability.im,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One damped mode `μ(t) = A sin(w t)` has
    /// `α = A/(2κ) [1/(w+ω+iγ) + 1/(w−ω−iγ)]`.
    #[test]
    fn single_mode_has_its_lorentzian() {
        let (a, w, kappa, gamma, dt) = (0.02, 0.5, 0.01, 0.05, 0.02);
        let times: Vec<f64> = (0..20_000).map(|k| k as f64 * dt).collect();
        let dip: Vec<f64> = times.iter().map(|&t| 1.5 + a * (w * t).sin()).collect();
        for p in kick_spectrum(&times, &dip, kappa, gamma, &[0.2, 0.5, 0.9]) {
            let z = Complex64::new(p.omega, gamma);
            let exact = a / (2.0 * kappa) * ((w + z).inv() + (w - z).inv());
            assert!((p.polarizability - exact).norm() < 1e-4, "{p:?} {exact}");
        }
    }
}
