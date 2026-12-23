//! Shell-pair screening for the per-grid-point three-centre-one-electron
//! blocks `A^g_{mu,nu} = ∫ chi_mu chi_nu / |r - r_g|` (COSX / sn-LinK), shared
//! by [`crate::cosx_a`] (libint2) and [`crate::md3c1e`] (MD kernel).
//!
//! # Why this module exists
//!
//! The first screen (2026-09-06) bounded a pair by `sqrt(max|S_block|) / d`
//! from the **signed** overlap block. That vanishes by symmetry for
//! same-centre s-p, s-d and p-d pairs while their `A^g` block is O(1)
//! (water/cc-pVDZ: 15/21 same-centre pairs dropped with `|A^g|` up to 0.233;
//! `max|K_scr - K_unscr| = 0.71` against a grid error of 5e-5). Same class of
//! bug as the Schwarz fix (#34): **a bound must never underestimate**.
//!
//! # Why NOT Cauchy-Schwarz on the diagonals
//!
//! `1/|r-C| > 0`, so `<f,g>_C = ∫ f g / |r-C|` is an inner product and
//! `|A^g_{mu,nu}| <= sqrt(A^g_{mu,mu} A^g_{nu,nu})` is valid with never-vanishing
//! diagonals. But `A^g_{mu,mu}(C) ~ 1/|A-C|` carries NO factor of the pair
//! overlap `K_AB = exp(-ab/p |A-B|^2)`: for `mu` on atom A and `nu` on a distant
//! atom B the bound is `~1/sqrt(|A-C||B-C|)` while the truth is `~K_AB/|P-C|`.
//! At any grid extent (`R <~ 30` Bohr) that bound exceeds every threshold in
//! use (`1e-7`), so it retains every pair — valid and vacuous. Screening needs
//! the overlap decay, which lives at the primitive-pair level.
//!
//! # The bound (Hölder on the primitive expansion)
//!
//! Every AO is a contraction over primitives with the shell normalization
//! folded in, `chi_mu = Σ_i c_i P_mu(r-A) e^{-a_i r_A^2}` where `P_mu` is one
//! Cartesian monomial `x^{lx} y^{ly} z^{lz}` of total degree `l_a`. For a
//! primitive pair `(a at A, b at B)` the Gaussian product theorem gives
//!
//! ```text
//!     e^{-a r_A^2} e^{-b r_B^2} = K_AB e^{-p rho^2},   p = a+b,  P = (aA+bB)/p,  rho = |r-P|.
//! ```
//!
//! With `|(r-A)_d| <= rho + d_A` (`d_A = |P-A|`) for every component `d`,
//!
//! ```text
//!     |P_mu(r-A) P_nu(r-B)| <= (rho + d_A)^{l_a} (rho + d_B)^{l_b} = Σ_k q_k rho^k,   q_k >= 0.
//! ```
//!
//! For `k = 0`: `∫ e^{-p rho^2} / |r-C| = (2π/p) F_0(p R^2)` exactly (`R = |P-C|`).
//! For `k >= 1`: `rho^k e^{-p rho^2} <= M_k e^{-p rho^2 / 2}` with
//! `M_k = sup_rho rho^k e^{-p rho^2/2} = (k/(p e))^{k/2}`, so
//! `∫ rho^k e^{-p rho^2}/|r-C| <= M_k (4π/p) F_0(p R^2 / 2)`.
//! Finally `F_0(T) <= min(1, ½ sqrt(π/T))` (`F_0 = ½ sqrt(π/T) erf(sqrt T)`).
//! Summing `|c_i c_j|` over primitive pairs (triangle inequality) bounds the
//! max over the Cartesian block; a pure (spherical) side multiplies by the
//! max absolute column sum of its cart→sph matrix (`|Σ_m C_mi x_m| <= Σ_m |C_mi| max|x|`).
//!
//! Every step is an inequality that holds pointwise, so the bound cannot
//! underestimate the exact value; a relative `ROUNDING_SLACK` covers the
//! only case where it is tight to rounding (single-primitive same-centre s-s
//! ON its nucleus, where `F_0(0) = 1` makes the bound equal the integral).
//! Pinned by `tests/cosx_screen_anchors.rs`.
//!
//! # Structure that survives
//!
//! Per primitive pair the bound is `|c_a c_b| K_AB × [β0 F_0^+(pR^2) + β1 F_0^+(pR^2/2)]`
//! — it decays as `K_AB` in the pair separation and as `1/R` in the distance
//! from the pair centre to the grid point, which is what gives screening its
//! asymptotic bite. What is lost relative to the exact block: (i) the
//! polynomial bound (a factor growing with `l_a + l_b` and with `d_A, d_B`);
//! (ii) the halved exponent for `k >= 1` (≤ 2√2 in the far field);
//! (iii) same-centre mixed-`l` pairs have zero monopole and truly decay as
//! `1/R^2`, but are bounded here as `1/R`. Tightness is REPORTED by the anchor
//! (`true/bound` distribution), not assumed.
//!
//! # Short-range (erfc) attenuation
//!
//! [`PairBounds::attenuate_erfc`](crate::cosx_screen::PairBounds::attenuate_erfc) tightens the bound for the kernel
//! `erfc(ω|r - C|)/|r - C|` (range-separated COSX). With `T = q R²` and
//! `t = ω/√(ω² + q)` the Gaussian integral becomes
//! `(2π/q) ∫_t^1 e^{-T u²} du <= (2π/q) (1 - t) e^{-t² T}` (the integrand
//! falls with `u`), so each term of the sum above (`q = p` for `k = 0`,
//! `q = p/2` for `k >= 1`) is ALSO bounded by `β (1 - t) e^{-a R²}`,
//! `a = ω² q/(ω² + q)`, and the attenuated term is the `min` of the two. For
//! the coarse bound every product centre has `R >= R_c` and `a >= a_min`, so
//! `coarse <= min(coulomb coarse, Σ β (1 - t) e^{-a_min R_c²})`. Without the
//! call (Coulomb, and the erf kernel, which is not short-range) every bound is
//! the Coulomb one bit for bit. The Coulomb `1/R` bound is valid for erfc but
//! keeps every pair the density screen does not drop at any range; at C20
//! (def2-SVP) it kept 1.8x the pairs per point it kept at C8.
//!
//! # Cost
//!
//! [`PairBounds::estimate`](crate::cosx_screen::PairBounds::estimate) costs one `sqrt`, one division and ~6 flops per
//! primitive pair of the shell pair — the same loop shape as the kernel's
//! Boys evaluation but without the `exp`/table lookup and without the
//! R-tensor/contraction work behind it (hundreds of flops per primitive pair
//! per point). [`PairBounds::any_exceeds`](crate::cosx_screen::PairBounds::any_exceeds) adds an O(1) early-out on the
//! pair's total weight `Σ β` so negligible-overlap pairs never enter the
//! per-point loop.

use ferric_core::error::FerricError;
use std::f64::consts::PI;

use crate::basis_bridge::PreparedBasis;
use crate::md3c1e::{ferric_cart2sph, prim_norm, MAX_L};
use crate::shell_pairs::{packed_index, packed_len, Triangle};

/// Screening policy for the per-grid-point shell-pair sweep.
///
/// A shell pair `(s1, s2)` is retained at grid point `r_g` when
/// [`PairBounds::estimate`]`(s1, s2, r_g) >= threshold`. `threshold <= 0.0`
/// disables screening entirely, which is the exactness anchor's trivial
/// limit (`screen_zero_threshold_matches_unscreened`).
#[derive(Debug, Clone, Copy)]
pub struct CosxScreen {
    /// Screening threshold; `<= 0.0` means "keep every pair".
    pub threshold: f64,
}

impl CosxScreen {
    /// The trivial limit: no pair is ever dropped.
    pub fn none() -> Self {
        Self { threshold: 0.0 }
    }

    /// A screen at the given threshold.
    pub fn at(threshold: f64) -> Self {
        Self { threshold }
    }

    /// True when this screen drops nothing by construction.
    pub fn is_vacuous(&self) -> bool {
        self.threshold <= 0.0
    }
}

/// Relative slack absorbing floating-point rounding in the one tight case
/// (see the module doc). `1e-10` is ~1e6 ulps: far above any accumulated
/// rounding in a few hundred flops, far below any screening threshold.
const ROUNDING_SLACK: f64 = 1.0 + 1e-10;
/// Extra relative slack on the coarse gate so `coarse >= fine` holds despite
/// the two being summed in different orders (they tie to the ulp when
/// `R_c <= 0`); the coarse bound only gates the fine evaluation, so this
/// affects cost, never validity.
const COARSE_SLACK: f64 = 1.0 + 1e-9;

/// One primitive pair's contribution to a shell pair's bound.
#[derive(Clone, Copy)]
struct PrimTerm {
    /// Gaussian product centre `P`.
    cen: [f64; 3],
    /// Weight of the `k = 0` term, already multiplied by its `R -> 0` value
    /// (`F_0^+ = 1`): `|c_a c_b| K_AB s_a s_b (2π/p) q_0`.
    beta0: f64,
    /// Weight of the `k >= 1` terms at `R -> 0`: `|c_a c_b| K_AB s_a s_b (4π/p) Σ_k q_k M_k`.
    beta1: f64,
    /// `½ sqrt(π/p)`: `F_0^+(p R^2) = min(1, g0 / R)`.
    g0: f64,
    /// `½ sqrt(2π/p)`: `F_0^+(p R^2 / 2) = min(1, g1 / R)`.
    g1: f64,
    /// erfc attenuation of the `k = 0` term: `beta0 * c0 * exp(-a0 R^2)` also
    /// bounds it (module doc, "Short-range (erfc) attenuation"); `a0 = 0`,
    /// `c0 = 1` until [`PairBounds::attenuate_erfc`].
    a0: f64,
    /// `1 - t` of the `k = 0` term.
    c0: f64,
    /// As `a0`, for the `k >= 1` terms (exponent `p / 2`).
    a1: f64,
    /// `1 - t` of the `k >= 1` terms.
    c1: f64,
}

impl PrimTerm {
    /// The Coulomb term at distance `d` (`F_0^+` form).
    #[inline]
    fn coulomb(&self, d: f64) -> f64 {
        if d <= self.g0 {
            // Both F_0^+ factors saturate at 1 (g1 > g0).
            self.beta0 + self.beta1
        } else {
            let inv = 1.0 / d;
            self.beta0 * (self.g0 * inv) + self.beta1 * (self.g1 * inv).min(1.0)
        }
    }

    /// The erfc-attenuated term: per component the min of the Coulomb factor
    /// and `(1 - t) exp(-a d^2)`.
    #[inline]
    fn erfc(&self, d: f64) -> f64 {
        let d2 = d * d;
        let (f0, f1) = if d <= self.g0 {
            (1.0, 1.0)
        } else {
            (self.g0 / d, (self.g1 / d).min(1.0))
        };
        self.beta0 * f0.min(self.c0 * (-self.a0 * d2).exp())
            + self.beta1 * f1.min(self.c1 * (-self.a1 * d2).exp())
    }
}

/// The coarse (one-sqrt) half of [`PairBounds`]: one fixed-size record per
/// shell pair `(s1 >= s2)`, enough for every bound over a REGION of points
/// ([`Self::coarse_estimate_sphere`], [`Self::coarse_estimate_box`]).
///
/// A K builder that screens per batch needs nothing else, and
/// [`CoarseBounds::build`] never stores the primitive-pair terms, which take
/// several times the memory ([`CoarseBounds::bytes_for`] is all it holds).
/// [`PairBounds`] dereferences to it.
pub struct CoarseBounds {
    nsh: usize,
    /// By [`packed_index`].
    coarse: Vec<Coarse>,
    /// `Some(ω)`: every estimate is the erfc-attenuated one.
    erfc_omega: Option<f64>,
}

/// Per-shell-pair screening data, precomputed once per geometry.
///
/// Holds, for each shell pair `(s1, s2)` with `s1 >= s2`, the list of
/// primitive-pair terms of the Hölder bound described in the module doc, for
/// the per-POINT estimates, plus the [`CoarseBounds`] whose methods it
/// dereferences to.
pub struct PairBounds {
    /// `term_start[packed_index(s1,s2)] .. term_start[packed_index(s1,s2)+1]` indexes `terms`.
    term_start: Vec<u32>,
    terms: Vec<PrimTerm>,
    coarse: CoarseBounds,
}

impl std::ops::Deref for PairBounds {
    type Target = CoarseBounds;
    fn deref(&self) -> &CoarseBounds {
        &self.coarse
    }
}

/// Per-shell-pair data for the coarse (one-sqrt) bound: every product centre
/// `P_ij` lies on the segment `AB`, so `|P_ij - r| >= |M - r| - |AB|/2 =: R_c`
/// with `M` the midpoint, and every term is non-increasing in its `R`.
#[derive(Clone, Copy)]
struct Coarse {
    mid: [f64; 3],
    /// `|A - B| / 2`.
    half: f64,
    /// `Σ (beta0 + beta1)`: the bound at `R = 0` (an upper bound everywhere).
    total: f64,
    /// `Σ (beta0 g0 + beta1 g1)`: the far-field numerator, `estimate <= sum_bg / R_c`.
    sum_bg: f64,
    /// erfc only: `Σ (beta0 c0 + beta1 c1)` (slack included), the attenuated
    /// bound's value at `R_c = 0`.
    sum_c: f64,
    /// erfc only: the smallest attenuation exponent over the pair's terms.
    a_min: f64,
}

impl Coarse {
    /// The coarse bound at `R_c` (`<= 0`: the region reaches the pair).
    #[inline]
    fn at(&self, rc: f64, erfc: bool) -> f64 {
        let coul = if rc <= 0.0 {
            self.total
        } else {
            self.total.min(self.sum_bg / rc)
        };
        if !erfc {
            return coul;
        }
        let r = rc.max(0.0);
        coul.min(self.sum_c * (-self.a_min * r * r).exp())
    }
}

/// Max absolute column sum of the cart→sph matrix for shell `l` (1 for
/// Cartesian or `l < 2`, where ferric never builds pure shells).
fn pure_factor(l: usize, pure: bool) -> f64 {
    if !pure || l < 2 {
        return 1.0;
    }
    let c = ferric_cart2sph(l);
    let nf = 2 * l + 1;
    let ncart = (l + 1) * (l + 2) / 2;
    (0..nf)
        .map(|j| (0..ncart).map(|n| c[n * nf + j].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Binomial coefficient for the small `l` in play.
fn binom(n: usize, k: usize) -> f64 {
    let mut v = 1.0_f64;
    for i in 0..k {
        v = v * (n - i) as f64 / (i + 1) as f64;
    }
    v
}

/// `sup_rho rho^k e^{-p rho^2 / 2} = (k / (p e))^{k/2}`; `1` for `k = 0`.
fn m_k(k: usize, p: f64) -> f64 {
    if k == 0 {
        1.0
    } else {
        (k as f64 / (p * std::f64::consts::E)).powf(0.5 * k as f64)
    }
}

/// Refuse an ω the erfc attenuation is not defined for.
fn check_omega(omega: f64) -> Result<(), FerricError> {
    if omega.is_finite() && omega > 0.0 {
        return Ok(());
    }
    Err(FerricError::General(format!(
        "cosx_screen: erfc attenuation needs a finite omega > 0 (got {omega})"
    )))
}

/// Tighten one pair's `terms` and its coarse record `c` for
/// `erfc(ω|r - C|)/|r - C|` (module doc, "Short-range (erfc) attenuation").
fn attenuate_pair(terms: &mut [PrimTerm], c: &mut Coarse, omega: f64) {
    // ω²q/(ω²+q) and ω²/(ω²+q) as q/(1+r), 1/(1+r) with r = q/ω/ω, so a
    // huge ω never squares to infinity (limits q and 1, not NaN).
    let att = |q: f64| {
        let r = q / omega / omega;
        (q / (1.0 + r), 1.0 - (1.0 / (1.0 + r)).sqrt())
    };
    let mut sum_c = 0.0_f64;
    let mut a_min = f64::INFINITY;
    for t in terms {
        // g0 = ½ sqrt(π/p)
        let p = std::f64::consts::PI / (4.0 * t.g0 * t.g0);
        (t.a0, t.c0) = att(p);
        (t.a1, t.c1) = att(0.5 * p);
        sum_c += t.beta0 * t.c0 + t.beta1 * t.c1;
        a_min = a_min.min(t.a1);
    }
    c.sum_c = sum_c * COARSE_SLACK;
    c.a_min = if a_min.is_finite() { a_min } else { 0.0 };
}

/// One shell as the bound sees it.
struct BoundShell {
    l: usize,
    center: [f64; 3],
    exps: Vec<f64>,
    /// `|coefficient|`, normalization included.
    coefs: Vec<f64>,
    sfac: f64,
}

/// The shells of `prep`, their contractions scaled by `s(c)^{-1/2}` when
/// `renormalize`. Errors on `l > MAX_L`.
fn bound_shells(prep: &PreparedBasis, renormalize: bool) -> Result<Vec<BoundShell>, FerricError> {
    let mut sh = Vec::with_capacity(prep.nshells());
    for (s, ls) in prep.located_shells().iter().enumerate() {
        if ls.l < 0 || ls.l as usize > MAX_L {
            return Err(FerricError::Basis(format!(
                "cosx_screen: shell {s} has l={} (supported 0..={MAX_L})",
                ls.l
            )));
        }
        if ls.exponents.len() != ls.coefficients.len() {
            return Err(FerricError::Basis(format!(
                "cosx_screen: shell {s} exponent/coefficient length mismatch"
            )));
        }
        let l = ls.l as usize;
        let scale = if renormalize {
            crate::contraction_rotation::contraction_scale(ls.l, ls.exponents, ls.coefficients)
                .map_err(|e| FerricError::Basis(format!("cosx_screen: shell {s}: {e}")))?
        } else {
            1.0
        };
        sh.push(BoundShell {
            l,
            center: ls.center,
            exps: ls.exponents.to_vec(),
            coefs: ls
                .exponents
                .iter()
                .zip(ls.coefficients)
                .map(|(&a, &c)| (c * scale * prim_norm(a, l)).abs())
                .collect(),
            sfac: pure_factor(l, ls.pure),
        });
    }
    Ok(sh)
}

/// Clear `terms` and write the primitive-pair terms of the pair `(sa, sb)`
/// into it, heaviest first; returns the pair's coarse record. Coulomb kernel.
fn pair_terms(sa: &BoundShell, sb: &BoundShell, terms: &mut Vec<PrimTerm>) -> Coarse {
    terms.clear();
    let (la, lb) = (sa.l, sb.l);
    let q = [
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    ];
    let ab2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    let ab = ab2.sqrt();
    let sfac = sa.sfac * sb.sfac;
    let mut tot = 0.0_f64;
    let mut sum_bg = 0.0_f64;
    for (&a, &ca) in sa.exps.iter().zip(&sa.coefs) {
        for (&b, &cb) in sb.exps.iter().zip(&sb.coefs) {
            let p = a + b;
            let kab = (-(a * b / p) * ab2).exp();
            let w = ca * cb * kab * sfac;
            if w == 0.0 {
                continue;
            }
            let cen = [
                (a * sa.center[0] + b * sb.center[0]) / p,
                (a * sa.center[1] + b * sb.center[1]) / p,
                (a * sa.center[2] + b * sb.center[2]) / p,
            ];
            // d_A = |P-A| = b/p |A-B|, d_B = a/p |A-B|.
            let da = b / p * ab;
            let db = a / p * ab;
            // q_k: coefficients of rho^k in (rho+d_A)^{la} (rho+d_B)^{lb}.
            let mut qk = [0.0_f64; 2 * MAX_L + 1];
            for m in 0..=la {
                let ca_m = binom(la, m) * da.powi((la - m) as i32);
                for n in 0..=lb {
                    qk[m + n] += ca_m * binom(lb, n) * db.powi((lb - n) as i32);
                }
            }
            let beta0 = w * (2.0 * PI / p) * qk[0];
            let mut s1k = 0.0_f64;
            for (k, &qv) in qk.iter().enumerate().skip(1) {
                if qv != 0.0 {
                    s1k += qv * m_k(k, p);
                }
            }
            let beta1 = w * (4.0 * PI / p) * s1k;
            let g0 = 0.5 * (PI / p).sqrt();
            let g1 = 0.5 * (2.0 * PI / p).sqrt();
            tot += beta0 + beta1;
            sum_bg += beta0 * g0 + beta1 * g1;
            terms.push(PrimTerm {
                cen,
                beta0: beta0 * ROUNDING_SLACK,
                beta1: beta1 * ROUNDING_SLACK,
                g0,
                g1,
                a0: 0.0,
                c0: 1.0,
                a1: 0.0,
                c1: 1.0,
            });
        }
    }
    // Heaviest terms first so the early-exit in `exceeds` usually
    // needs one term for a kept pair.
    terms.sort_by(|x, y| {
        (y.beta0 + y.beta1)
            .partial_cmp(&(x.beta0 + x.beta1))
            .expect("finite weights")
    });
    Coarse {
        mid: [
            0.5 * (sa.center[0] + sb.center[0]),
            0.5 * (sa.center[1] + sb.center[1]),
            0.5 * (sa.center[2] + sb.center[2]),
        ],
        half: 0.5 * ab,
        total: tot * ROUNDING_SLACK * COARSE_SLACK,
        sum_bg: sum_bg * ROUNDING_SLACK * COARSE_SLACK,
        sum_c: tot * ROUNDING_SLACK * COARSE_SLACK,
        a_min: 0.0,
    }
}

impl CoarseBounds {
    /// Bounds for `prep` alone, without the per-point terms. `renormalize` as
    /// [`PairBounds::build_renormalized`]; `erfc_omega` as
    /// [`PairBounds::attenuate_erfc`]. Every estimate equals the one of the
    /// [`PairBounds`] built the same way, bit for bit.
    pub fn build(
        prep: &PreparedBasis,
        renormalize: bool,
        erfc_omega: Option<f64>,
    ) -> Result<Self, FerricError> {
        if let Some(w) = erfc_omega {
            check_omega(w)?;
        }
        let sh = bound_shells(prep, renormalize)?;
        let mut coarse = Vec::with_capacity(packed_len(sh.len()));
        let mut terms = Vec::new();
        for (s1, s2) in Triangle::Lower.pairs(sh.len()) {
            let mut c = pair_terms(&sh[s1], &sh[s2], &mut terms);
            if let Some(w) = erfc_omega {
                attenuate_pair(&mut terms, &mut c, w);
            }
            coarse.push(c);
        }
        Ok(Self {
            nsh: sh.len(),
            coarse,
            erfc_omega,
        })
    }

    /// Bytes [`Self::build`] keeps for a basis of `nsh` shells.
    pub fn bytes_for(nsh: usize) -> usize {
        packed_len(nsh).saturating_mul(std::mem::size_of::<Coarse>())
    }

    /// `Some(ω)` when the bounds are erfc-attenuated ([`PairBounds::attenuate_erfc`]).
    pub fn erfc_omega(&self) -> Option<f64> {
        self.erfc_omega
    }

    /// Number of shells this was built for.
    pub fn nshells(&self) -> usize {
        self.nsh
    }

    /// The bound's value at `R = 0` for pair `(s1, s2)` — an upper bound for
    /// [`PairBounds::estimate`] at every point.
    #[inline]
    pub fn max_estimate(&self, s1: usize, s2: usize) -> f64 {
        let (s1, s2) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
        self.coarse[packed_index(s1, s2)].at(0.0, self.erfc_omega.is_some())
    }

    /// One-sqrt upper bound on [`PairBounds::estimate`]`(s1, s2, r)`:
    /// `min(total, sum_bg / R_c)` with `R_c = max(0, |M - r| - |AB|/2)`.
    /// Valid because every product centre lies on the segment `AB` (so its
    /// `R >= R_c`) and each term is non-increasing in `R` with
    /// `beta F_0^+(...) <= beta g / R`. Anchored as `coarse >= fine` on the
    /// same probe set as the underestimation anchor.
    #[inline]
    pub fn coarse_estimate(&self, s1: usize, s2: usize, r: &[f64; 3]) -> f64 {
        let (s1, s2) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
        let c = &self.coarse[packed_index(s1, s2)];
        let dx = r[0] - c.mid[0];
        let dy = r[1] - c.mid[1];
        let dz = r[2] - c.mid[2];
        let rc = (dx * dx + dy * dy + dz * dz).sqrt() - c.half;
        c.at(rc, self.erfc_omega.is_some())
    }

    /// Upper bound on [`PairBounds::estimate`]`(s1, s2, r)` for EVERY `r`
    /// within `radius` of `centre` — the coarse bound at
    /// `R_c = max(0, |M - centre| - radius - |AB|/2)`. This is the O(1)-per-pair
    /// test a K builder should run once per spatially local batch; only pairs
    /// that pass it need any per-point work.
    #[inline]
    pub fn coarse_estimate_sphere(
        &self,
        s1: usize,
        s2: usize,
        centre: &[f64; 3],
        radius: f64,
    ) -> f64 {
        let (s1, s2) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
        let c = &self.coarse[packed_index(s1, s2)];
        let dx = centre[0] - c.mid[0];
        let dy = centre[1] - c.mid[1];
        let dz = centre[2] - c.mid[2];
        let rc = (dx * dx + dy * dy + dz * dz).sqrt() - radius - c.half;
        c.at(rc, self.erfc_omega.is_some())
    }

    /// Upper bound on [`PairBounds::estimate`]`(s1, s2, r)` for EVERY `r` in
    /// the axis-aligned box `[lo, hi]` — the coarse bound at
    /// `R_c = max(0, d(M, box) - |AB|/2)`, with `d(M, box)` the EXACT distance
    /// from the pair midpoint to the box (0 when `M` is inside it).
    ///
    /// Same validity argument as [`CoarseBounds::coarse_estimate_sphere`]: every
    /// product centre `P_ij` lies on the segment `AB`, so
    /// `|P_ij - r| >= |M - r| - |AB|/2 >= d(M, box) - |AB|/2` for every `r` in
    /// the box, and every term of the bound is non-increasing in its `R`.
    ///
    /// # A box is NOT uniformly better than the centroid ball — measure, don't assume
    ///
    /// `d(M, box)` is exact for the box, whereas the sphere query's
    /// `|M - centre| - radius` is exact only for the ball. It is tempting to
    /// conclude the box therefore wins, and for the box's OWN circumscribing
    /// sphere it provably does (that ball contains the box, so a bound over the
    /// smaller region cannot be larger — 22.1% of queries on butane/def2-SVP,
    /// best ratio 5.5e-2).
    ///
    /// But the ball the COSX screen actually uses is built from the point
    /// CENTROID and the enclosing radius, and **neither region contains the
    /// other**: for a Lebedev arc the box's corners stick out of the centroid
    /// ball and the ball's caps stick out of the box. Measured on
    /// butane/def2-SVP, the centroid ball is tighter on **14.3%** of queries
    /// against the box's **8.8%**. So `box <= centroid-sphere` is FALSE in
    /// general (counter-example: water/cc-pVDZ pair (6,6), box 7.194e-1 vs
    /// sphere 6.769e-1).
    ///
    /// Both are valid, so a caller wanting the tightest available geometric
    /// bound should take the `min` of the two. `ferric_scf::cosx_k::Region`
    /// does exactly that.
    ///
    /// Anchored by `tests/cosx_screen_box_anchors.rs`: never underestimates
    /// inside its box, never exceeds ITS OWN CIRCUMSCRIBING sphere's value,
    /// degenerates to `total` less often than the centroid ball, and reproduces
    /// [`CoarseBounds::coarse_estimate`] bitwise when `lo == hi`.
    #[inline]
    pub fn coarse_estimate_box(&self, s1: usize, s2: usize, lo: &[f64; 3], hi: &[f64; 3]) -> f64 {
        let (s1, s2) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
        let c = &self.coarse[packed_index(s1, s2)];
        // Exact point-to-box distance: per axis, how far M lies outside the
        // slab [lo, hi] (0 when inside). `max` of the two signed overhangs is
        // the standard branchless form and is 0 exactly when lo <= M <= hi.
        let dx = (c.mid[0] - hi[0]).max(lo[0] - c.mid[0]).max(0.0);
        let dy = (c.mid[1] - hi[1]).max(lo[1] - c.mid[1]).max(0.0);
        let dz = (c.mid[2] - hi[2]).max(lo[2] - c.mid[2]).max(0.0);
        let rc = (dx * dx + dy * dy + dz * dz).sqrt() - c.half;
        c.at(rc, self.erfc_omega.is_some())
    }

    /// DIAGNOSTIC twin of [`CoarseBounds::coarse_estimate_box`] with the pair
    /// extent `|AB|/2` set to zero. Not a valid bound (it can underestimate);
    /// it exists only so a diagnostic can attribute a degenerate query to the
    /// REGION reaching the pair midpoint (still degenerate here) rather than
    /// to `|AB|/2` eating a positive distance (not degenerate here). See
    /// `tests/cosx_region_diagnostics.rs`.
    #[doc(hidden)]
    #[inline]
    pub fn coarse_estimate_box_zero_half(
        &self,
        s1: usize,
        s2: usize,
        lo: &[f64; 3],
        hi: &[f64; 3],
    ) -> f64 {
        let (s1, s2) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
        let c = &self.coarse[packed_index(s1, s2)];
        let dx = (c.mid[0] - hi[0]).max(lo[0] - c.mid[0]).max(0.0);
        let dy = (c.mid[1] - hi[1]).max(lo[1] - c.mid[1]).max(0.0);
        let dz = (c.mid[2] - hi[2]).max(lo[2] - c.mid[2]).max(0.0);
        let rc = (dx * dx + dy * dy + dz * dz).sqrt();
        c.at(rc, self.erfc_omega.is_some())
    }
}

impl PairBounds {
    /// Build the pair bounds for `prep`. Errors on `l > 4` (the shared
    /// normalization table stops there, as does the MD kernel).
    pub fn build(prep: &PreparedBasis) -> Result<Self, FerricError> {
        Self::build_with(prep, false)
    }

    /// [`PairBounds::build`] for a basis whose contractions are NOT
    /// unit-normalized: each is scaled by `s(c)^{-1/2}` first, as libint and
    /// [`crate::md3c1e::Md3c1e::new_renormalized`] do. The bound must see the
    /// coefficients the kernel uses: on raw contractions with `s(c) < 1` the
    /// plain build would underestimate.
    pub fn build_renormalized(prep: &PreparedBasis) -> Result<Self, FerricError> {
        Self::build_with(prep, true)
    }

    fn build_with(prep: &PreparedBasis, renormalize: bool) -> Result<Self, FerricError> {
        let sh = bound_shells(prep, renormalize)?;
        let npair = packed_len(sh.len());
        let mut term_start = Vec::with_capacity(npair + 1);
        let mut terms = Vec::new();
        let mut coarse = Vec::with_capacity(npair);
        let mut pair = Vec::new();
        for (s1, s2) in Triangle::Lower.pairs(sh.len()) {
            term_start.push(terms.len() as u32);
            coarse.push(pair_terms(&sh[s1], &sh[s2], &mut pair));
            terms.extend_from_slice(&pair);
        }
        term_start.push(terms.len() as u32);
        Ok(Self {
            term_start,
            terms,
            coarse: CoarseBounds {
                nsh: sh.len(),
                coarse,
                erfc_omega: None,
            },
        })
    }

    /// Bound the short-range kernel `erfc(ω|r - C|)/|r - C|` instead of
    /// `1/|r - C|` (module doc, "Short-range (erfc) attenuation"): every
    /// estimate becomes the min of the Coulomb one and the Gaussian-decaying
    /// one, so it still never underestimates the erfc block and never exceeds
    /// the Coulomb bound. Errors on a non-finite or non-positive ω, or when
    /// already attenuated.
    pub fn attenuate_erfc(mut self, omega: f64) -> Result<Self, FerricError> {
        check_omega(omega)?;
        if self.coarse.erfc_omega.is_some() {
            return Err(FerricError::General(
                "cosx_screen: pair bounds are already erfc-attenuated".into(),
            ));
        }
        for (idx, c) in self.coarse.coarse.iter_mut().enumerate() {
            let (lo, hi) = (
                self.term_start[idx] as usize,
                self.term_start[idx + 1] as usize,
            );
            attenuate_pair(&mut self.terms[lo..hi], c, omega);
        }
        self.coarse.erfc_omega = Some(omega);
        Ok(self)
    }

    /// Number of primitive-pair terms across all shell pairs (cost proxy).
    pub fn nterms(&self) -> usize {
        self.terms.len()
    }

    /// `estimate(s1, s2, r) >= threshold`, evaluated cheaply: an O(1)
    /// early-out on the `R = 0` value, then the one-sqrt coarse bound, then
    /// the per-term sum (heaviest first) stopping as soon as the partial sum
    /// reaches the threshold — valid because every term is non-negative.
    /// Identical decisions to comparing [`PairBounds::estimate`] directly.
    #[inline]
    pub fn exceeds(&self, s1: usize, s2: usize, r: &[f64; 3], threshold: f64) -> bool {
        let (s1, s2) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
        let idx = packed_index(s1, s2);
        if self.max_estimate(s1, s2) < threshold || self.coarse_estimate(s1, s2, r) < threshold {
            return false;
        }
        let (lo, hi) = (
            self.term_start[idx] as usize,
            self.term_start[idx + 1] as usize,
        );
        let erfc = self.erfc_omega.is_some();
        let mut acc = 0.0_f64;
        for t in &self.terms[lo..hi] {
            let dx = r[0] - t.cen[0];
            let dy = r[1] - t.cen[1];
            let dz = r[2] - t.cen[2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            acc += if erfc { t.erfc(d) } else { t.coulomb(d) };
            if acc >= threshold {
                return true;
            }
        }
        false
    }

    /// Upper bound on `max_{mu in s1, nu in s2} |A^g_{mu,nu}|` at point `r`.
    #[inline]
    pub fn estimate(&self, s1: usize, s2: usize, r: &[f64; 3]) -> f64 {
        let (s1, s2) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
        let idx = packed_index(s1, s2);
        let (lo, hi) = (
            self.term_start[idx] as usize,
            self.term_start[idx + 1] as usize,
        );
        let erfc = self.erfc_omega.is_some();
        let mut acc = 0.0_f64;
        for t in &self.terms[lo..hi] {
            let dx = r[0] - t.cen[0];
            let dy = r[1] - t.cen[1];
            let dz = r[2] - t.cen[2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            acc += if erfc { t.erfc(d) } else { t.coulomb(d) };
        }
        acc
    }

    /// Whether `estimate(s1, s2, r) >= threshold` for ANY `r` in `pts`, with
    /// an O(1) early-out when even the `R = 0` value is below threshold.
    /// This is the batch-level keep rule of `md3c1e`.
    pub fn any_exceeds(&self, s1: usize, s2: usize, pts: &[[f64; 3]], threshold: f64) -> bool {
        if self.max_estimate(s1, s2) < threshold {
            return false;
        }
        pts.iter().any(|r| self.exceeds(s1, s2, r, threshold))
    }
}
