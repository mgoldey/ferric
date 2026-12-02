//! Gaussian-geminal two-electron integrals: the correlation factors of Gaussian-fitted
//! F12 methods (Tew and Klopper's STG-nG fit of the Slater geminal), evaluated with the
//! McMurchie-Davidson scheme of [`crate::md3c1e`].
//!
//! libint2 evaluates these kernels (`cgtg`, `cgtg_x_coulomb`, `delcgtg2`) only when it is
//! built with the G12 integral class, which this tree's libint2 is not. They have a
//! closed form that needs no Boys function, so they are computed here.
//!
//! # The kernels
//!
//! A shell quartet `(ab|K|cd)` is integrated for a weighted sum of kernels
//!
//! * [`GeminalKernel::Gaussian`]: `exp(-ζ r12²)`;
//! * [`GeminalKernel::GaussianR2`]: `r12² exp(-ζ r12²) = -∂/∂ζ exp(-ζ r12²)`;
//! * [`GeminalKernel::GaussianOverR`]: `exp(-ζ r12²)/r12`.
//!
//! A fitted correlation factor `f = Σ c_i exp(-a_i r²)` needs `f`, `f²`
//! (`Σ c_i c_j exp(-(a_i+a_j) r²)`), `|∇f|² = Σ c_i c_j 4 a_i a_j r² exp(-(a_i+a_j) r²)` and
//! `f/r12`; [`fit_terms`] builds the four term lists.
//!
//! # The Gaussian kernel
//!
//! Expand each primitive pair density in Hermite Gaussians `Λ_t(r; p, P) =
//! ∂_P^t exp(-p |r-P|²)` (`E` coefficients: [`crate::md3c1e::e_table`]). The integral of two
//! Hermite Gaussians through `exp(-ζ r12²)` is a Gaussian of `R = P - Q`,
//!
//! ```text
//! ∫∫ e^{-p|r1-P|²} e^{-ζ r12²} e^{-q|r2-Q|²} = π³ Δ^{-3/2} exp(-λ R²),
//! Δ = pq + (p+q)ζ,   λ = pqζ / Δ,
//! ```
//!
//! so `(ab|G|cd) = π³Δ^{-3/2} Π_d Σ_{tτ} E_t E_τ (-1)^τ ∂_R^{t+τ} exp(-λ R_d²)`: it factorizes
//! over the three Cartesian directions and needs only 1D Hermite derivatives
//! `f_{n+1} = -2λ (R f_n + n f_{n-1})`.
//!
//! `r12²` kernels differentiate that closed form with respect to `ζ` (`∂λ/∂ζ = (pq/Δ)²`,
//! `∂Δ/∂ζ = p+q`). The `1/r12` kernel uses `1/r = (2/√π) ∫_0^∞ exp(-t² r²) dt`, i.e. the
//! Gaussian integral at `ζ + t²` integrated over `t` by Gauss-Legendre quadrature after the
//! map `t = t0 s/(1-s)`, `t0 = √(pq/(p+q) + ζ)`.
//!
//! Conventions (shell order, Cartesian components, normalization, pure transform) are those
//! of [`crate::md3c1e`] and libint2: the block of a quartet `(s1 s2|s3 s4)` is laid out
//! `[f1][f2][f3][f4]` exactly like `Engine::compute_quartet`.

use crate::basis_bridge::PreparedBasis;
use crate::md3c1e::{cart_components, e_table, ferric_cart2sph, prim_norm, MAX_L};
use ferric_core::error::FerricError;

/// Coefficients `c_i` of Psi4's `f12_cgtg` six-Gaussian fit of `-exp(-r)`
/// (`f(r) = Σ c_i exp(-a_i r²)`; Tew and Klopper, J. Chem. Phys. 123, 074101 (2005)).
pub const STG6G_COEFFS: [f64; 6] = [
    -0.31442480597241274,
    -0.30369575353387201,
    -0.16806968430232927,
    -0.098115812152857612,
    -0.060246640234342785,
    -0.037263541968504843,
];

/// Exponents `a_i` of the same fit.
pub const STG6G_EXPS: [f64; 6] = [
    0.22085085450735284,
    1.0040191632019282,
    3.6212173098378728,
    12.162483236221904,
    45.855332448029337,
    254.23460688554644,
];

/// The kernel of one term of a geminal operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeminalKernel {
    /// `exp(-ζ r12²)`.
    Gaussian,
    /// `r12² exp(-ζ r12²)`.
    GaussianR2,
    /// `exp(-ζ r12²) / r12`.
    GaussianOverR,
}

/// One weighted kernel of a geminal operator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeminalTerm {
    /// Weight of the term.
    pub weight: f64,
    /// The kernel.
    pub kernel: GeminalKernel,
    /// Gaussian exponent `ζ`.
    pub zeta: f64,
}

/// The four operators a Gaussian-fitted correlation factor `F(r) = Σ d_i exp(-a_i r²)` needs.
#[derive(Debug, Clone)]
pub struct FitTerms {
    /// `F`.
    pub f: Vec<GeminalTerm>,
    /// `F²`.
    pub f_squared: Vec<GeminalTerm>,
    /// `(dF/dr)² = |∇F|²`.
    pub grad_squared: Vec<GeminalTerm>,
    /// `F / r12`.
    pub f_over_r: Vec<GeminalTerm>,
}

/// Term lists of `F(r) = Σ d_i exp(-a_i r²)`.
pub fn fit_terms(d: &[f64], a: &[f64]) -> FitTerms {
    let n = d.len();
    let mut t = FitTerms {
        f: Vec::new(),
        f_squared: Vec::new(),
        grad_squared: Vec::new(),
        f_over_r: Vec::new(),
    };
    for i in 0..n {
        t.f.push(GeminalTerm {
            weight: d[i],
            kernel: GeminalKernel::Gaussian,
            zeta: a[i],
        });
        t.f_over_r.push(GeminalTerm {
            weight: d[i],
            kernel: GeminalKernel::GaussianOverR,
            zeta: a[i],
        });
        for j in i..n {
            let mult = if i == j { 1.0 } else { 2.0 };
            let z = a[i] + a[j];
            t.f_squared.push(GeminalTerm {
                weight: mult * d[i] * d[j],
                kernel: GeminalKernel::Gaussian,
                zeta: z,
            });
            t.grad_squared.push(GeminalTerm {
                weight: mult * d[i] * d[j] * 4.0 * a[i] * a[j],
                kernel: GeminalKernel::GaussianR2,
                zeta: z,
            });
        }
    }
    t
}

/// The correlation factor `F = -β f` that the MP2-F12 code works with, for the
/// Tew-Klopper fit of the Slater geminal `f = -exp(-β r)/β` scaled to `beta`:
/// `F(r) = -Σ c_i exp(-β² a_i r²)` (`F ≈ exp(-β r)`).
pub fn stg6g_terms(beta: f64) -> FitTerms {
    let d: Vec<f64> = STG6G_COEFFS.iter().map(|c| -c).collect();
    let a: Vec<f64> = STG6G_EXPS.iter().map(|x| x * beta * beta).collect();
    fit_terms(&d, &a)
}

struct ShellData {
    l: usize,
    pure: bool,
    center: [f64; 3],
    exps: Vec<f64>,
    coefs: Vec<f64>,
    ncart: usize,
    nfun: usize,
}

/// One primitive pair of the bra or the ket.
struct PairData {
    p: f64,
    center: [f64; 3],
    coef: f64,
    e: [Vec<f64>; 3],
}

/// Number of Gauss-Legendre nodes of the `1/r12` quadrature.
const N_QUAD: usize = 48;

/// Evaluator of a weighted sum of Gaussian-geminal kernels over shell quartets.
pub struct GeminalEngine {
    shells: Vec<ShellData>,
    terms: Vec<GeminalTerm>,
    comps: Vec<Vec<[u8; 3]>>,
    c2s: Vec<Vec<f64>>,
    nodes: Vec<(f64, f64)>,
    buf: Vec<f64>,
}

/// Gauss-Legendre nodes and weights on `(0, 1)`.
fn gauss_legendre_unit(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        out.push((0.5 * (x + 1.0), 0.5 * w));
    }
    out
}

impl GeminalEngine {
    /// Build the engine for the operator `terms` on the shells of `prep`.
    pub fn new(prep: &PreparedBasis, terms: Vec<GeminalTerm>) -> Result<Self, FerricError> {
        let dims = prep.shell_dims();
        let mut shells = Vec::with_capacity(prep.nshells());
        for (s, sh) in prep.located_shells().iter().enumerate() {
            if sh.l < 0 || sh.l as usize > MAX_L {
                return Err(FerricError::Basis(format!(
                    "gaussian geminal: shell {s} has l={} (supported 0..={MAX_L})",
                    sh.l
                )));
            }
            let l = sh.l as usize;
            if sh.pure && l == 1 {
                return Err(FerricError::Basis(format!(
                    "gaussian geminal: shell {s} is a pure p shell (unsupported)"
                )));
            }
            let pure = sh.pure && l >= 2;
            let ncart = (l + 1) * (l + 2) / 2;
            let nfun = if pure { 2 * l + 1 } else { ncart };
            if nfun != dims[s] {
                return Err(FerricError::Basis(format!(
                    "gaussian geminal: shell {s} (l={l}) has {nfun} functions but libint2 reports {}",
                    dims[s]
                )));
            }
            shells.push(ShellData {
                l,
                pure,
                center: sh.center,
                exps: sh.exponents.to_vec(),
                coefs: sh
                    .exponents
                    .iter()
                    .zip(sh.coefficients)
                    .map(|(&a, &c)| c * prim_norm(a, l))
                    .collect(),
                ncart,
                nfun,
            });
        }
        Ok(Self {
            shells,
            terms,
            comps: (0..=MAX_L).map(cart_components).collect(),
            c2s: (0..=MAX_L).map(ferric_cart2sph).collect(),
            nodes: gauss_legendre_unit(N_QUAD),
            buf: Vec::new(),
        })
    }

    fn pairs(&self, sa: usize, sb: usize) -> Vec<PairData> {
        let (a, b) = (&self.shells[sa], &self.shells[sb]);
        let mut out = Vec::new();
        for (&ea, &ca) in a.exps.iter().zip(&a.coefs) {
            for (&eb, &cb) in b.exps.iter().zip(&b.coefs) {
                let p = ea + eb;
                let mut center = [0.0; 3];
                let mut e: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                let mut e0 = 1.0;
                for d in 0..3 {
                    center[d] = (ea * a.center[d] + eb * b.center[d]) / p;
                    let mut t = vec![0.0; (a.l + 1) * (b.l + 1) * (a.l + b.l + 1)];
                    e_table(a.l, b.l, ea, eb, a.center[d] - b.center[d], &mut t);
                    e0 *= t[0];
                    e[d] = t;
                }
                if (ca * cb * e0).abs() < 1e-18 {
                    continue;
                }
                out.push(PairData {
                    p,
                    center,
                    coef: ca * cb,
                    e,
                });
            }
        }
        out
    }

    /// Integrals of the shell quartet `(s1 s2|s3 s4)`, flat `[f1][f2][f3][f4]`, or `None`
    /// when every primitive is negligible.
    pub fn compute_quartet(
        &mut self,
        s1: usize,
        s2: usize,
        s3: usize,
        s4: usize,
    ) -> Option<&[f64]> {
        let (sa, sb, sc, sd) = (
            &self.shells[s1],
            &self.shells[s2],
            &self.shells[s3],
            &self.shells[s4],
        );
        let (la, lb, lc, ld) = (sa.l, sb.l, sc.l, sd.l);
        let (na, nb, nc, nd) = (sa.ncart, sb.ncart, sc.ncart, sd.ncart);
        let bra = self.pairs(s1, s2);
        let ket = self.pairs(s3, s4);
        let mut cart = vec![0.0; na * nb * nc * nd];
        let ltot = la + lb + lc + ld;
        let ca = &self.comps[la];
        let cb = &self.comps[lb];
        let cc = &self.comps[lc];
        let cdd = &self.comps[ld];
        let mut any = false;
        let size = (la + 1) * (lb + 1) * (lc + 1) * (ld + 1);
        let mut f = vec![0.0; ltot + 1];
        let mut g = vec![0.0; ltot + 1];
        let mut m = [vec![0.0; size], vec![0.0; size], vec![0.0; size]];
        let mut dm = [vec![0.0; size], vec![0.0; size], vec![0.0; size]];
        for bp in &bra {
            for kp in &ket {
                let (p, q) = (bp.p, kp.p);
                let rv = [
                    bp.center[0] - kp.center[0],
                    bp.center[1] - kp.center[1],
                    bp.center[2] - kp.center[2],
                ];
                let cc_pair = bp.coef * kp.coef;
                for term in &self.terms {
                    // (zeta, quadrature weight) points of this term
                    let points: Vec<(f64, f64)> = match term.kernel {
                        GeminalKernel::GaussianOverR => {
                            let rho = p * q / (p + q);
                            let t0 = (rho + term.zeta).sqrt();
                            let pref = 2.0 / std::f64::consts::PI.sqrt();
                            self.nodes
                                .iter()
                                .map(|&(s, w)| {
                                    let t = t0 * s / (1.0 - s);
                                    let dt = t0 / ((1.0 - s) * (1.0 - s));
                                    (term.zeta + t * t, pref * w * dt)
                                })
                                .collect()
                        }
                        _ => vec![(term.zeta, 1.0)],
                    };
                    let want_deriv = term.kernel == GeminalKernel::GaussianR2;
                    for (zeta, qw) in points {
                        let delta = p * q + (p + q) * zeta;
                        let lam = p * q * zeta / delta;
                        let dlam = (p * q / delta) * (p * q / delta);
                        let pref = std::f64::consts::PI.powi(3) * delta.powf(-1.5);
                        let dpref = -1.5 * pref * (p + q) / delta;
                        for d in 0..3 {
                            hermite_1d(lam, rv[d], &mut f, &mut g);
                            m_table(&bp.e[d], (la, lb), &kp.e[d], (lc, ld), &f, &mut m[d]);
                            if want_deriv {
                                m_table(&bp.e[d], (la, lb), &kp.e[d], (lc, ld), &g, &mut dm[d]);
                            }
                        }
                        let w = term.weight * qw * cc_pair;
                        let mut idx = 0;
                        for &[ax, ay, az] in ca {
                            for &[bx, by, bz] in cb {
                                for &[cx, cy, cz] in cc {
                                    for &[dx, dy, dz] in cdd {
                                        let ix = (((ax as usize) * (lb + 1) + bx as usize)
                                            * (lc + 1)
                                            + cx as usize)
                                            * (ld + 1)
                                            + dx as usize;
                                        let iy = (((ay as usize) * (lb + 1) + by as usize)
                                            * (lc + 1)
                                            + cy as usize)
                                            * (ld + 1)
                                            + dy as usize;
                                        let iz = (((az as usize) * (lb + 1) + bz as usize)
                                            * (lc + 1)
                                            + cz as usize)
                                            * (ld + 1)
                                            + dz as usize;
                                        let (sx, sy, sz) = (m[0][ix], m[1][iy], m[2][iz]);
                                        let val = if want_deriv {
                                            // -d/dzeta [pref * Sx Sy Sz]
                                            let dsum = dm[0][ix] * sy * sz
                                                + sx * dm[1][iy] * sz
                                                + sx * sy * dm[2][iz];
                                            -(dpref * sx * sy * sz + pref * dlam * dsum)
                                        } else {
                                            pref * sx * sy * sz
                                        };
                                        cart[idx] += w * val;
                                        idx += 1;
                                    }
                                }
                            }
                        }
                        any = true;
                    }
                }
            }
        }
        if !any {
            return None;
        }
        // Cartesian -> pure, index by index.
        let dims = [
            (la, na, self.shells[s1].pure, self.shells[s1].nfun),
            (lb, nb, self.shells[s2].pure, self.shells[s2].nfun),
            (lc, nc, self.shells[s3].pure, self.shells[s3].nfun),
            (ld, nd, self.shells[s4].pure, self.shells[s4].nfun),
        ];
        let mut cur = cart;
        let mut shape = [na, nb, nc, nd];
        for k in 0..4 {
            let (l, ncart, pure, nfun) = dims[k];
            if !pure {
                continue;
            }
            let c2s = &self.c2s[l];
            let outer: usize = shape[..k].iter().product();
            let inner: usize = shape[k + 1..].iter().product();
            let mut next = vec![0.0; outer * nfun * inner];
            for o in 0..outer {
                for i in 0..ncart {
                    for s in 0..nfun {
                        let c = c2s[i * nfun + s];
                        if c == 0.0 {
                            continue;
                        }
                        let src = (o * ncart + i) * inner;
                        let dst = (o * nfun + s) * inner;
                        for r in 0..inner {
                            next[dst + r] += c * cur[src + r];
                        }
                    }
                }
            }
            cur = next;
            shape[k] = nfun;
        }
        self.buf = cur;
        Some(&self.buf)
    }
}

/// `f_n = ∂_R^n exp(-λ R²)` and `g_n = ∂f_n/∂λ` for `n = 0..f.len()`.
fn hermite_1d(lam: f64, r: f64, f: &mut [f64], g: &mut [f64]) {
    let e = (-lam * r * r).exp();
    f[0] = e;
    g[0] = -r * r * e;
    for n in 0..f.len() - 1 {
        let fm = if n > 0 { f[n - 1] } else { 0.0 };
        let gm = if n > 0 { g[n - 1] } else { 0.0 };
        let nn = n as f64;
        f[n + 1] = -2.0 * lam * (r * f[n] + nn * fm);
        g[n + 1] = -2.0 * (r * f[n] + nn * fm) - 2.0 * lam * (r * g[n] + nn * gm);
    }
}

/// `M[i][j][k][l] = Σ_{tτ} E1[i,j,t] E2[k,l,τ] (-1)^τ f_{t+τ}` for one Cartesian direction.
fn m_table(
    e1: &[f64],
    (la, lb): (usize, usize),
    e2: &[f64],
    (lc, ld): (usize, usize),
    f: &[f64],
    out: &mut [f64],
) {
    let sj1 = la + lb + 1;
    let si1 = (lb + 1) * sj1;
    let sj2 = lc + ld + 1;
    let si2 = (ld + 1) * sj2;
    let mut idx = 0;
    for i in 0..=la {
        for j in 0..=lb {
            for k in 0..=lc {
                for l in 0..=ld {
                    let mut s = 0.0;
                    for t in 0..=i + j {
                        let a = e1[i * si1 + j * sj1 + t];
                        if a == 0.0 {
                            continue;
                        }
                        for tau in 0..=k + l {
                            let b = e2[k * si2 + l * sj2 + tau];
                            let sign = if tau % 2 == 0 { 1.0 } else { -1.0 };
                            s += a * b * sign * f[t + tau];
                        }
                    }
                    out[idx] = s;
                    idx += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Engine;
    use crate::oneelectron;
    use crate::operator::Operator;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;

    fn water(basis_name: &str) -> PreparedBasis {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled(basis_name).unwrap();
        PreparedBasis::new(&mol, &bs).unwrap()
    }

    fn quartets(prep: &PreparedBasis) -> Vec<[usize; 4]> {
        // a deterministic spread that includes every angular momentum present
        let n = prep.nshells();
        let mut v = Vec::new();
        let mut state = 12345_u64;
        for _ in 0..40 {
            let mut q = [0; 4];
            for x in &mut q {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *x = ((state >> 33) as usize) % n;
            }
            v.push(q);
        }
        // the highest-l shells together
        let top = (0..n).max_by_key(|&s| prep.shell_dims()[s]).unwrap();
        v.push([top, 0, top, 1]);
        v.push([top, top, top, top]);
        v
    }

    #[test]
    fn zero_exponent_gaussian_is_the_product_of_overlaps() {
        // exp(-zeta r12^2) -> 1 as zeta -> 0, so (ab|1|cd) = S_ab S_cd. This checks the
        // normalization, the component order and the pure transform of every shell
        // against libint2's overlap, up to l = 4.
        let prep = water("cc-pvqz");
        let s = oneelectron::overlap(&prep);
        let offs = prep.shell_offsets().to_vec();
        let dims = prep.shell_dims().to_vec();
        let mut eng = GeminalEngine::new(
            &prep,
            vec![GeminalTerm {
                weight: 1.0,
                kernel: GeminalKernel::Gaussian,
                zeta: 1e-13,
            }],
        )
        .unwrap();
        let mut worst = 0.0_f64;
        for [a, b, c, d] in quartets(&prep) {
            let blk = eng.compute_quartet(a, b, c, d).expect("block").to_vec();
            let (n1, n2, n3, n4) = (dims[a], dims[b], dims[c], dims[d]);
            for i in 0..n1 {
                for j in 0..n2 {
                    for k in 0..n3 {
                        for l in 0..n4 {
                            let want =
                                s[(offs[a] + i, offs[b] + j)] * s[(offs[c] + k, offs[d] + l)];
                            let got = blk[((i * n2 + j) * n3 + k) * n4 + l];
                            worst = worst.max((got - want).abs());
                        }
                    }
                }
            }
        }
        assert!(worst < 1e-9, "max |(ab|1|cd) - S_ab S_cd| = {worst:e}");
    }

    #[test]
    fn zero_exponent_over_r_is_the_coulomb_integral() {
        // exp(-zeta r12^2)/r12 -> 1/r12 as zeta -> 0: the 1/r quadrature against
        // libint2's Coulomb engine, every angular momentum up to g.
        let prep = water("cc-pvqz");
        let dims = prep.shell_dims().to_vec();
        let mut lib = Engine::new_2e(Operator::coulomb(), &prep, 1e-14).unwrap();
        let mut eng = GeminalEngine::new(
            &prep,
            vec![GeminalTerm {
                weight: 1.0,
                kernel: GeminalKernel::GaussianOverR,
                zeta: 1e-14,
            }],
        )
        .unwrap();
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for [a, b, c, d] in quartets(&prep) {
            let Some(want) = lib.compute_quartet(&prep, a, b, c, d).map(<[f64]>::to_vec) else {
                continue;
            };
            let got = eng.compute_quartet(a, b, c, d).expect("block").to_vec();
            assert_eq!(got.len(), dims[a] * dims[b] * dims[c] * dims[d]);
            for (x, y) in got.iter().zip(&want) {
                worst = worst.max((x - y).abs());
                scale = scale.max(y.abs());
            }
        }
        assert!(
            worst < 1e-9 * scale.max(1.0),
            "max deviation {worst:e} (scale {scale:e})"
        );
    }

    #[test]
    fn r2_kernel_is_minus_the_zeta_derivative_of_the_gaussian() {
        let prep = water("cc-pvtz");
        let zeta = 0.7;
        let h = 1e-4;
        let mk = |kernel, z| {
            GeminalEngine::new(
                &prep,
                vec![GeminalTerm {
                    weight: 1.0,
                    kernel,
                    zeta: z,
                }],
            )
            .unwrap()
        };
        let mut plus = mk(GeminalKernel::Gaussian, zeta + h);
        let mut minus = mk(GeminalKernel::Gaussian, zeta - h);
        let mut r2 = mk(GeminalKernel::GaussianR2, zeta);
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for [a, b, c, d] in quartets(&prep) {
            let p = plus.compute_quartet(a, b, c, d).map(<[f64]>::to_vec);
            let m = minus.compute_quartet(a, b, c, d).map(<[f64]>::to_vec);
            let r = r2.compute_quartet(a, b, c, d).map(<[f64]>::to_vec);
            let (Some(p), Some(m), Some(r)) = (p, m, r) else {
                continue;
            };
            for i in 0..r.len() {
                let fd = -(p[i] - m[i]) / (2.0 * h);
                worst = worst.max((fd - r[i]).abs());
                scale = scale.max(r[i].abs());
            }
        }
        assert!(
            worst < 1e-6 * scale.max(1e-3),
            "max |fd - r2| = {worst:e} (scale {scale:e})"
        );
    }

    // Reference values from an independent brute-force quadrature
    // (`reference/mp2-f12/cgtg_reference.py`, numpy only, no ferric): Gauss-Legendre in each
    // Cartesian direction (200 points on [-14, 14]) for the Gaussian and r^2 kernels, and for
    // the 1/r kernel the relative-coordinate form int d^3R exp(-zeta R^2)/R C(R) with the
    // density cross-correlation C(R) = prod_d c_d(R_d), integrated in spherical coordinates
    // (the 1/R cancels against R^2). An earlier 1/r reference integrated the Gaussian result
    // at zeta + t^2 over t on the Cartesian grid, which cannot resolve the narrow kernel at
    // large t and was 7 percent off; the engine was right.
    // H2 at 0.7414 Angstrom; one s (0.8) and one p (0.6) primitive per atom; shells in
    // atom-major order are 0 = s(A), 1 = p(A), 2 = s(B), 3 = p(B).
    const GAUSS_SPPS: [f64; 9] = [
        1.732879901734e-02,
        -1.472830477631e-36,
        -3.751835216039e-19,
        -1.472830477631e-36,
        1.732879901734e-02,
        -3.751835216039e-19,
        -3.751835216039e-19,
        -3.751835216039e-19,
        -7.824409753861e-02,
    ];
    const R2_SPPS: [f64; 9] = [
        7.954898699298e-03,
        -1.060684880863e-36,
        8.368722195808e-19,
        -1.060684880863e-36,
        7.954898699298e-03,
        8.368722195808e-19,
        -1.489265614363e-18,
        -1.489265614363e-18,
        -8.940493130576e-02,
    ];
    const OVERR_SPPS: [f64; 9] = [
        3.099797210816e-02,
        -3.204626383047e-19,
        -1.916476211255e-18,
        -3.110792432110e-19,
        3.099797210816e-02,
        1.975528948342e-19,
        -1.742125530444e-18,
        3.150237083148e-19,
        -9.964068837228e-02,
    ];
    const GAUSS_PPPP: [f64; 81] = [
        1.133649209659e-01,
        -3.419796801263e-35,
        -2.210195019215e-18,
        -3.419796801263e-35,
        1.028741161929e-01,
        2.298009785201e-18,
        2.210195019215e-18,
        -2.298009785201e-18,
        -4.564493556723e-02,
        5.619066576736e-36,
        5.245402386525e-03,
        -4.141264532263e-19,
        5.245402386525e-03,
        5.619066576736e-36,
        -4.141264532263e-19,
        4.141264532263e-19,
        4.141264532263e-19,
        -1.004841508653e-35,
        4.550401510149e-19,
        -5.189054353679e-19,
        -2.829115768834e-02,
        -5.189054353679e-19,
        1.833988578574e-18,
        3.456006802508e-35,
        3.878196246139e-02,
        -4.737548302465e-35,
        -8.137352095749e-19,
        5.619066576736e-36,
        5.245402386525e-03,
        -4.141264532263e-19,
        5.245402386525e-03,
        5.619066576736e-36,
        -4.141264532263e-19,
        4.141264532263e-19,
        4.141264532263e-19,
        -1.004841508653e-35,
        1.028741161929e-01,
        -3.419796801263e-35,
        2.298009785201e-18,
        -3.419796801263e-35,
        1.133649209659e-01,
        -2.210195019215e-18,
        -2.298009785201e-18,
        2.210195019215e-18,
        -4.564493556723e-02,
        1.833988578574e-18,
        -5.189054353679e-19,
        3.456006802508e-35,
        -5.189054353679e-19,
        4.550401510149e-19,
        -2.829115768834e-02,
        -4.737548302465e-35,
        3.878196246139e-02,
        -8.137352095749e-19,
        -4.550401510149e-19,
        5.189054353679e-19,
        3.878196246139e-02,
        5.189054353679e-19,
        -1.833988578574e-18,
        -4.737548302465e-35,
        -2.829115768834e-02,
        3.456006802508e-35,
        8.137352095749e-19,
        -1.833988578574e-18,
        5.189054353679e-19,
        -4.737548302465e-35,
        5.189054353679e-19,
        -4.550401510149e-19,
        3.878196246139e-02,
        3.456006802508e-35,
        -2.829115768834e-02,
        8.137352095749e-19,
        -4.564493556723e-02,
        -1.577640551254e-35,
        -1.019620021636e-18,
        -1.577640551254e-35,
        -4.564493556723e-02,
        -1.019620021636e-18,
        1.019620021636e-18,
        1.019620021636e-18,
        3.074332523243e-02,
    ];
    const OVERR_PPPP: [f64; 81] = [
        1.188400680556e-01,
        7.358086552401e-20,
        2.857844866237e-19,
        7.358086552401e-20,
        8.733461708305e-02,
        -1.382372337752e-18,
        -3.263984696907e-19,
        1.404781671334e-18,
        -5.493137607997e-02,
        6.932399357341e-20,
        1.575272548627e-02,
        -7.460758160332e-19,
        1.575272548627e-02,
        -7.042135110276e-20,
        -1.657330038911e-18,
        7.555682047055e-19,
        1.636357940368e-18,
        -3.532688043930e-19,
        3.944848896110e-19,
        -6.359300377548e-19,
        -4.220749395052e-02,
        -6.359300377548e-19,
        2.479280059654e-18,
        7.971174775863e-19,
        7.371294492305e-02,
        -1.216662785809e-18,
        -1.864849904020e-18,
        6.932399357341e-20,
        1.575272548627e-02,
        -7.460758160332e-19,
        1.575272548627e-02,
        -7.042135110276e-20,
        -1.657330038911e-18,
        7.555682047055e-19,
        1.636357940368e-18,
        -3.532688043930e-19,
        8.733461708305e-02,
        -5.243741486262e-20,
        2.147721699971e-18,
        -5.243741486262e-20,
        1.188400680556e-01,
        7.541898603223e-19,
        -2.152899862663e-18,
        -7.443468851390e-19,
        -5.493137607997e-02,
        -1.043277142374e-18,
        -1.531799371835e-18,
        8.005874810049e-19,
        -1.531799371835e-18,
        9.031868227321e-19,
        -4.220749395052e-02,
        -1.256162350768e-18,
        7.371294492305e-02,
        9.054634895455e-20,
        -3.731387806784e-19,
        6.049518045984e-19,
        7.371294492305e-02,
        6.049518045984e-19,
        -2.433943823480e-18,
        -1.194002206721e-18,
        -4.220749395052e-02,
        7.869959709906e-19,
        1.850459094616e-18,
        1.045565239708e-18,
        1.532887450864e-18,
        -1.250553600278e-18,
        1.532887450864e-18,
        -9.169610816228e-19,
        7.371294492305e-02,
        7.833215647921e-19,
        -4.220749395052e-02,
        -1.269466767749e-19,
        -5.493137607997e-02,
        -3.692981402581e-19,
        -1.674466997944e-18,
        -3.692981402581e-19,
        -5.493137607997e-02,
        3.073134278108e-19,
        1.613200648002e-18,
        -3.466977101760e-19,
        7.012506556374e-02,
    ];

    fn h2_engine(zeta: f64, kernel: GeminalKernel) -> GeminalEngine {
        // one file per call: the tests run in parallel
        static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "gaussian_geminal_h2_{}_{n}.g94",
            std::process::id()
        ));
        std::fs::write(
            &path,
            "****\nH 0\nS 1 1.00\n   0.8 1.0\nP 1 1.00\n   0.6 1.0\n****\n",
        )
        .unwrap();
        let bs = basis::load_g94(path.to_str().unwrap()).unwrap();
        let mol = Molecule::load_xyz("../../testdata/molecules/h2.xyz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        GeminalEngine::new(
            &prep,
            vec![GeminalTerm {
                weight: 1.0,
                kernel,
                zeta,
            }],
        )
        .unwrap()
    }

    fn check(zeta: f64, kernel: GeminalKernel, q: [usize; 4], want: &[f64]) {
        let mut eng = h2_engine(zeta, kernel);
        let got = eng
            .compute_quartet(q[0], q[1], q[2], q[3])
            .unwrap()
            .to_vec();
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() < 1e-11,
                "{kernel:?} zeta {zeta} element {i}: {g:e} vs {w:e}"
            );
        }
    }

    #[test]
    fn kernels_match_independent_quadrature() {
        check(0.9, GeminalKernel::Gaussian, [0, 3, 1, 2], &GAUSS_SPPS);
        check(0.9, GeminalKernel::GaussianR2, [0, 3, 1, 2], &R2_SPPS);
        check(0.9, GeminalKernel::GaussianOverR, [0, 3, 1, 2], &OVERR_SPPS);
        check(0.35, GeminalKernel::Gaussian, [1, 3, 3, 1], &GAUSS_PPPP);
        check(
            0.35,
            GeminalKernel::GaussianOverR,
            [1, 3, 3, 1],
            &OVERR_PPPP,
        );
    }

    #[test]
    fn a_wrong_kernel_does_not_match_the_quadrature() {
        // mutation guards: the r^2 kernel is not the plain one, and a wrong exponent moves
        // every element away from the reference
        let mut eng = h2_engine(0.9, GeminalKernel::GaussianR2);
        let r2 = eng.compute_quartet(0, 3, 1, 2).unwrap().to_vec();
        assert!((r2[0] - GAUSS_SPPS[0]).abs() > 1e-3);
        let mut eng = h2_engine(0.95, GeminalKernel::Gaussian);
        let g = eng.compute_quartet(0, 3, 1, 2).unwrap().to_vec();
        assert!((g[0] - GAUSS_SPPS[0]).abs() > 1e-5);
    }
}
