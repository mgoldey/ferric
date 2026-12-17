//! Shell-pair screening for the one-electron matrices (S, T, V).
//!
//! libint2's one-body engine does no primitive screening of its own (the
//! `ln_precision` it is created with is only read by the two-body path), so
//! building S, T or V visits every shell pair, and V additionally loops over
//! every nucleus inside each pair: `O(Nsh² · Natom)`, i.e. `N³` for a chain.
//! Almost all of those pairs are separated by many bohr and hold values far
//! below any physical relevance. This module bounds each pair's block and lets
//! [`crate::oneelectron`] skip the pairs whose bound is under a threshold,
//! leaving the exact zeros libint2 itself returns for an all-screened pair.
//!
//! # The bound
//!
//! For shell A (centre `A`, angular momentum `l_A`, primitives `a_i` with
//! unit-normalised radial coefficients `d_i`, so that
//! `∫ R_A(r)² r² dr = 1` and `|AO| ≤ g_l |R_A(r)|` with `g_l = 2l+1`, a
//! generous cover of the real-harmonic and Cartesian angular factors) and
//! shell B likewise, every primitive pair contributes at most
//!
//! ```text
//!   |d_i d_j| g_A g_B · K_ij · ∫ |r−A|^lA |r−B|^lB exp(−p |r−P|²) · w(r) dr,
//!   K_ij = exp(−a b/(a+b) |AB|²),   p = a+b,   P = (aA+bB)/p
//! ```
//!
//! with `w = 1` for S, `w = 1/|r−C|` for each nucleus in V and the gradient
//! products for T. Writing `|r−A| ≤ |PA| + t`, `|r−B| ≤ |PB| + t`,
//! `t = |r−P|`, the integral is a finite sum of exact Gaussian radial moments:
//!
//! * S (and the density of V and T): `∫ t^n e^{−p t²} 4π t² dt = 2π Γ((n+3)/2) / p^{(n+3)/2}`;
//! * V: the potential of a radial density is largest at its centre (shell
//!   theorem), so `Σ_C Z_C ∫ ρ/|r−C| ≤ Z_tot · 4π ∫ t · f(t) dt`, with moments
//!   `2π Γ((n+2)/2) / p^{(n+2)/2}`; `Z_tot` is the sum of `|charge|` of every
//!   attractor (nuclei plus external point charges);
//! * T: `½ |∇μ||∇ν|` with `|∇(r^l e^{−a r²})| ≤ (l r^{l−1} + 2a r^{l+1}) e^{−a r²}`.
//!
//! A pair is dropped when the largest of the three bounds is below the
//! threshold. Every dropped matrix element is therefore below the threshold in
//! absolute value (up to the stated angular cover), and every kept block is
//! computed by the same libint2 call as before, so it is bit-identical.

use crate::basis_bridge::PreparedBasis;

/// Default pair threshold, applied to the largest magnitude a dropped element
/// could have. With `N` basis functions the Frobenius error is below `N × thr`.
///
/// It sits far below the engines' own `1e-14` precision on purpose. Every
/// cutoff zeroes the coupling between atoms beyond some distance, and a
/// symmetric molecule whose two halves lose all coupling gets an exactly
/// degenerate core guess: H2 in STO-3G at 11 Å fell to a localized ionic RHF
/// state at `1e-14`. At `1e-30` that cliff moves to about 15 Å in minimal
/// bases (unscreened, f64 underflow puts it near 48 Å), for 1.3–1.6× the
/// `V` time of `1e-14` (C96–C128 alkanes in def2-SVP). Callers can loosen it,
/// or pass `0.0` for no screening, through the `*_with_threshold` functions.
pub const DEFAULT_PAIR_THRESHOLD: f64 = 1e-30;

/// Which matrix a screen is for: decides which bounds are evaluated.
#[derive(Clone, Copy, Debug)]
pub enum ScreenOp {
    /// Overlap only.
    Overlap,
    /// Kinetic energy only.
    Kinetic,
    /// Nuclear attraction; the payload is `Σ |charge|` over all attractors.
    Nuclear(f64),
}

struct ScreenShell {
    center: [f64; 3],
    l: usize,
    g: f64,
    exps: Vec<f64>,
    /// Largest / smallest exponent, `Σ|d_i|`: the envelope of the quick test.
    a_max: f64,
    a_min: f64,
    d_sum: f64,
    /// Unit-normalised radial coefficients (see the module doc).
    coefs: Vec<f64>,
}

/// Per-shell data for [`PairScreen::keep`].
pub struct PairScreen {
    shells: Vec<ScreenShell>,
    op: ScreenOp,
    threshold: f64,
}

/// `Γ(m/2)` for `m = 0..` (index 0 unused).
const GAMMA_HALF: [f64; 40] = {
    let mut t = [0.0; 40];
    t[1] = 1.772_453_850_905_516; // √π
    t[2] = 1.0;
    let mut m = 3;
    while m < 40 {
        t[m] = t[m - 2] * ((m - 2) as f64) / 2.0;
        m += 1;
    }
    t
};

/// `Γ(m/2)` for integer `1 ≤ m < 40`.
fn gamma_half(m: usize) -> f64 {
    GAMMA_HALF[m]
}

/// Binomial coefficients `C(n, k)` for `n ≤ 12`.
const BINOM: [[f64; 13]; 13] = {
    let mut t = [[0.0; 13]; 13];
    let mut n = 0;
    while n < 13 {
        t[n][0] = 1.0;
        let mut k = 1;
        while k <= n {
            t[n][k] = t[n - 1][k - 1] + if k < n { t[n - 1][k] } else { 0.0 };
            k += 1;
        }
        n += 1;
    }
    t
};

/// `Σ_{u,v} C(ka,u) C(kb,v) |PA|^{ka−u} |PB|^{kb−v} M(u+v)` with the radial
/// moment `M(n) = 2π Γ((n+off)/2) / p^{(n+off)/2}`; `off = 3` for a density
/// integral, `2` for the potential at the centre. Angular momenta above 5
/// (h) fall outside the tables and are never screened by [`PairScreen`].
fn poly_moment(ka: usize, kb: usize, pa: f64, pb: f64, p: f64, off: usize) -> f64 {
    let sp = p.sqrt();
    let inv = 1.0 / sp;
    let two_pi = 2.0 * std::f64::consts::PI;
    // powers of PA, PB and 1/√p
    let mut pap = [1.0; 13];
    let mut pbp = [1.0; 13];
    for i in 1..=ka {
        pap[i] = pap[i - 1] * pa;
    }
    for i in 1..=kb {
        pbp[i] = pbp[i - 1] * pb;
    }
    let mut s = 0.0;
    for u in 0..=ka {
        for v in 0..=kb {
            let n = u + v + off;
            let m = two_pi * gamma_half(n) * inv.powi(n as i32);
            s += BINOM[ka][u] * BINOM[kb][v] * pap[ka - u] * pbp[kb - v] * m;
        }
    }
    s
}

/// The scalars of one primitive pair that the moment factor reads: the two
/// exponents, the offsets `|PA|`, `|PB|` of the product centre from each
/// shell centre, and the total exponent `p = ea + eb` (for the worst-case
/// envelope, the largest exponents, `|PA| = |PB| = R` and the smallest `p`).
#[derive(Clone, Copy)]
struct PrimPair {
    ea: f64,
    eb: f64,
    pa: f64,
    pb: f64,
    p: f64,
}
impl PairScreen {
    /// Build the per-shell screening data. `threshold <= 0` keeps every pair.
    pub fn new(prep: &PreparedBasis, op: ScreenOp, threshold: f64) -> Self {
        let shells = prep
            .located_shells()
            .iter()
            .map(|sh| {
                let l = sh.l as usize;
                let lf = l as f64 + 1.5;
                let gam = gamma_half(2 * l + 3);
                // radial coefficient of each primitive with the primitive's own
                // unit normalisation folded in, then the contraction rescaled
                // to unit radial norm (libint2's unit-normalisation).
                let nrm = |a: f64| (2.0 * (2.0 * a).powf(lf) / gam).sqrt();
                let c: Vec<f64> = sh
                    .exponents
                    .iter()
                    .zip(sh.coefficients)
                    .map(|(&a, &c)| c * nrm(a))
                    .collect();
                let mut n2 = 0.0;
                for (i, &ai) in sh.exponents.iter().enumerate() {
                    for (j, &aj) in sh.exponents.iter().enumerate() {
                        n2 += c[i] * c[j] * gam / (2.0 * (ai + aj).powf(lf));
                    }
                }
                let scale = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 1.0 };
                let coefs: Vec<f64> = c.iter().map(|x| x * scale).collect();
                ScreenShell {
                    a_max: sh.exponents.iter().copied().fold(0.0, f64::max),
                    a_min: sh.exponents.iter().copied().fold(f64::INFINITY, f64::min),
                    d_sum: coefs.iter().map(|d| d.abs()).sum(),
                    center: sh.center,
                    l,
                    g: (2 * l + 1) as f64,
                    exps: sh.exponents.to_vec(),
                    coefs,
                }
            })
            .collect();
        Self {
            shells,
            op,
            threshold,
        }
    }

    /// The `(S|T|V)`-specific polynomial-moment factor of one primitive pair.
    /// `q.ea`/`q.eb` only enter T's gradient coefficients (`2a`, `2b`).
    fn prim_factor(&self, a: &ScreenShell, b: &ScreenShell, q: PrimPair) -> f64 {
        let PrimPair { ea, eb, pa, pb, p } = q;
        match self.op {
            ScreenOp::Overlap => poly_moment(a.l, b.l, pa, pb, p, 3),
            ScreenOp::Nuclear(ztot) => ztot * poly_moment(a.l, b.l, pa, pb, p, 2),
            ScreenOp::Kinetic => {
                // ½ (l r^{l−1} + 2a r^{l+1})(l' r'^{l'−1} + 2b r'^{l'+1})
                let mut t = 0.0;
                for (ca, ka) in [(a.l as f64, a.l as i64 - 1), (2.0 * ea, a.l as i64 + 1)] {
                    for (cb, kb) in [(b.l as f64, b.l as i64 - 1), (2.0 * eb, b.l as i64 + 1)] {
                        if ka < 0 || kb < 0 || ca == 0.0 || cb == 0.0 {
                            continue;
                        }
                        t += ca * cb * poly_moment(ka as usize, kb as usize, pa, pb, p, 3);
                    }
                }
                0.5 * t
            }
        }
    }

    /// Upper bound on the magnitude of any element of the `(s1, s2)` block.
    pub fn bound(&self, s1: usize, s2: usize) -> f64 {
        let (a, b) = (&self.shells[s1], &self.shells[s2]);
        let r2: f64 = (0..3).map(|k| (a.center[k] - b.center[k]).powi(2)).sum();
        let r = r2.sqrt();
        let mut tot = 0.0;
        for (i, &ea) in a.exps.iter().enumerate() {
            for (j, &eb) in b.exps.iter().enumerate() {
                let p = ea + eb;
                let k = (-ea * eb / p * r2).exp();
                if k == 0.0 {
                    continue;
                }
                let (pa, pb) = (eb * r / p, ea * r / p);
                let amp = (a.coefs[i] * b.coefs[j]).abs() * a.g * b.g * k;
                tot += amp * self.prim_factor(a, b, PrimPair { ea, eb, pa, pb, p });
            }
        }
        tot
    }

    /// A cheap upper bound on [`Self::bound`]: every primitive pair is
    /// replaced by the worst case over the two shells' exponents (`K` at the
    /// smallest `a b/(a+b)`, the moments at the smallest `p`, the offsets
    /// `|PA|,|PB| ≤ R`, T's gradient coefficients at the largest exponents).
    fn quick_bound(&self, s1: usize, s2: usize) -> f64 {
        let (a, b) = (&self.shells[s1], &self.shells[s2]);
        let r2: f64 = (0..3).map(|k| (a.center[k] - b.center[k]).powi(2)).sum();
        let r = r2.sqrt();
        let mu_min = a.a_min * b.a_min / (a.a_min + b.a_min);
        let k = (-mu_min * r2).exp();
        a.d_sum
            * b.d_sum
            * a.g
            * b.g
            * k
            * self.prim_factor(
                a,
                b,
                PrimPair {
                    ea: a.a_max,
                    eb: b.a_max,
                    pa: r,
                    pb: r,
                    p: a.a_min + b.a_min,
                },
            )
    }

    /// `true` when the `(s1, s2)` block must be computed.
    #[inline]
    pub fn keep(&self, s1: usize, s2: usize) -> bool {
        self.threshold <= 0.0
            || (self.quick_bound(s1, s2) >= self.threshold && self.bound(s1, s2) >= self.threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma_half_values() {
        let sp = std::f64::consts::PI.sqrt();
        assert!((gamma_half(1) - sp).abs() < 1e-15);
        assert!((gamma_half(2) - 1.0).abs() < 1e-15);
        assert!((gamma_half(3) - sp / 2.0).abs() < 1e-15);
        assert!((gamma_half(5) - 0.75 * sp).abs() < 1e-15);
        assert!((gamma_half(6) - 2.0).abs() < 1e-15);
    }
}
