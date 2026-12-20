//! Coulomb kernel for the low-`l` shell quartets of segmented shells
//! (`FERRIC_SEG_KERNEL`, the direct J/K builder's unrotated walk).
//!
//! # Why
//!
//! On a segmented basis such as def2-SVP the direct J/K walk spends most of
//! its libint2 time on quartets of s and p shells: on a 48-atom water chain
//! (PBE0/def2-SVP, 384 functions) `(ss|ss)`, `(ps|ss)`, `(ps|ps)` and
//! `(pp|ss)` are 57% of the libint2 calls' time, at 285-410 ns a quartet
//! for 5-14 primitive quartets each. Their cost is the call and the
//! per-primitive set-up, not the recursion. This kernel evaluates them in
//! Rust from primitive-pair data built once per geometry (the shell pairs'
//! exponent sums, centres, prefactors and HRR terms), with no FFI call and
//! no per-call set-up.
//!
//! # What it covers
//!
//! Every quartet whose four shells are s or Cartesian p (`pure = false`, the
//! basis loaders' p) with `l1 + l2 + l3 + l4 <= 2`:
//! `(ss|ss)`, the one-p classes with the p anywhere, `(ps|ps)` in every
//! arrangement and `(pp|ss)` / `(ss|pp)`. Anything else (`d` and higher,
//! pure p, `L > 2`) is [`Eval::NotCovered`](crate::seg_kernel::Eval::NotCovered) and stays on libint2.
//!
//! * **Operator:** the Coulomb operator only.
//! * **Normalisation:** libint's: the primitive norm folded into each
//!   coefficient and the contraction rescaled to unit self-overlap
//!   ([`crate::gc_kernel`]'s `libint_coefficients`).
//! * **Primitive pairs:** libint's `Original` screen at the caller's
//!   precision, `ln|c_i| + ln|c_j| − μ r² < ln ε` drops the pair.
//! * **Integrals:** Obara–Saika VRR on `[e0|f0]` per primitive quartet
//!   (`|e| <= l_a + l_b`, `|f| <= l_c + l_d`), contracted, then the
//!   Head-Gordon–Pople HRR once per quartet, written in libint's layout
//!   `((a · n2 + b) · n3 + c) · n4 + d` and its Cartesian p order (x, y, z).
//! * **Boys function:** a 7th-order Taylor table on a 0.1 grid for
//!   `F_0 .. F_2` (truncation below 1e-16 relative), the asymptotic form from
//!   `T = 40` (where `e^{-T} < 5e-18`).
//!
//! Against libint2 (tests in `seg_kernel/tests.rs`) every integral agrees to
//! `1e-13 |I| + 1e-15`; J/K move at the 1e-14 relative level and SCF
//! energies by ≤ 1e-10 Ha. Results are bitwise identical across thread
//! counts (each quartet is a function of its four shells alone).

use crate::basis_bridge::PreparedBasis;
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Boys function F_0 .. F_2
// ---------------------------------------------------------------------------

const BOYS_H: f64 = 0.1;
const BOYS_TMAX: f64 = 40.0;
/// Highest order the kernels need (`L <= 2`).
const BOYS_MAX_M: usize = 2;
/// Stored orders per grid point (`F_m .. F_{m+7}` for every `m <= MAX_M`).
const BOYS_NTAB: usize = BOYS_MAX_M + 8;

struct BoysTable {
    tab: Vec<[f64; BOYS_NTAB]>,
}

impl BoysTable {
    fn new() -> Self {
        let npt = (BOYS_TMAX / BOYS_H) as usize + 2;
        let tab = (0..npt)
            .map(|k| {
                let t = k as f64 * BOYS_H;
                let mtop = BOYS_NTAB - 1;
                // The series of F_mtop, then the stable downward recursion.
                let mut term = 1.0 / (2 * mtop + 1) as f64;
                let mut sum = term;
                let mut i = 1;
                while term > 1e-18 * sum || i < 5 {
                    term *= 2.0 * t / (2 * mtop + 2 * i + 1) as f64;
                    sum += term;
                    i += 1;
                    if i > 4000 {
                        break;
                    }
                }
                let et = (-t).exp();
                let mut f = [0.0; BOYS_NTAB];
                f[mtop] = et * sum;
                for m in (0..mtop).rev() {
                    f[m] = (2.0 * t * f[m + 1] + et) / (2 * m + 1) as f64;
                }
                f
            })
            .collect();
        BoysTable { tab }
    }

    fn get() -> &'static BoysTable {
        static TABLE: OnceLock<BoysTable> = OnceLock::new();
        TABLE.get_or_init(BoysTable::new)
    }

    /// `pre / √(p+q) · F_0 .. F_M(T)` for `T = x / s`, `x = p q |P−Q|²`,
    /// `s = p + q`, `inv = 1/s`. In the asymptotic range (`T >= 40`, tested
    /// as `x >= 40 s` without a division) `F_0 / √s = √π / (2 √x)` and
    /// `F_{m+1} = F_m (2m+1) / (2T)`, one square root instead of two.
    #[inline(always)]
    fn scaled<const M: usize>(&self, x: f64, s: f64, inv: f64, pre: f64) -> [f64; 3] {
        let mut f = [0.0; 3];
        if x >= BOYS_TMAX * s {
            const HALF_SQRT_PI: f64 = 0.886_226_925_452_758_0;
            f[0] = pre * HALF_SQRT_PI / x.sqrt();
            if M >= 1 {
                // 1 / (2T) = s / (2x).
                let h = 0.5 * s / x;
                f[1] = f[0] * h;
                if M >= 2 {
                    f[2] = f[1] * 3.0 * h;
                }
            }
            return f;
        }
        let t = x * inv;
        let pre = pre * inv.sqrt();
        let k = (t * (1.0 / BOYS_H) + 0.5) as usize;
        let md = k as f64 * BOYS_H - t;
        // SAFETY-BY-CONSTRUCTION: t < BOYS_TMAX, so k < npt.
        let row = &self.tab[k];
        f[0] = pre * taylor7(&row[0..8], md);
        if M >= 1 {
            f[1] = pre * taylor7(&row[1..9], md);
        }
        if M >= 2 {
            f[2] = pre * taylor7(&row[2..10], md);
        }
        f
    }

    /// `F_0 .. F_{M}` at `t` (`M <= 2`).
    #[inline(always)]
    fn fm<const M: usize>(&self, t: f64) -> [f64; 3] {
        let mut f = [0.0; 3];
        if t >= BOYS_TMAX {
            f[0] = 0.5 * (std::f64::consts::PI / t).sqrt();
            if M >= 1 {
                let h = 0.5 / t;
                f[1] = f[0] * h;
                if M >= 2 {
                    f[2] = f[1] * 3.0 * h;
                }
            }
            return f;
        }
        let k = (t * (1.0 / BOYS_H) + 0.5) as usize;
        let md = k as f64 * BOYS_H - t;
        // SAFETY-BY-CONSTRUCTION: t < BOYS_TMAX, so k <= TMAX/H + 0.5 < npt.
        let row = &self.tab[k];
        f[0] = taylor7(&row[0..8], md);
        if M >= 1 {
            f[1] = taylor7(&row[1..9], md);
        }
        if M >= 2 {
            f[2] = taylor7(&row[2..10], md);
        }
        f
    }
}

/// `Σ_{n=0}^{7} g[n] md^n / n!` (Horner).
#[inline(always)]
fn taylor7(g: &[f64], md: f64) -> f64 {
    g[0] + md
        * (g[1]
            + md * (g[2] * 0.5
                + md * (g[3] * (1.0 / 6.0)
                    + md * (g[4] * (1.0 / 24.0)
                        + md * (g[5] * (1.0 / 120.0)
                            + md * (g[6] * (1.0 / 720.0) + md * g[7] * (1.0 / 5040.0)))))))
}

/// `F_0 .. F_mmax` at `t` from the kernel's table (`mmax <= 2`), for tests.
#[doc(hidden)]
pub fn boys_for_tests(t: f64, mmax: usize) -> Vec<f64> {
    let f = BoysTable::get().fm::<2>(t);
    f[..=mmax].to_vec()
}

// ---------------------------------------------------------------------------
// Pair data
// ---------------------------------------------------------------------------

/// Cartesian functions with total `l <= L`: 1, 4, 10.
const NCUM: [usize; 3] = [1, 4, 10];
/// `INC[e][i]`: the index of `e + 1_i` for `|e| <= 1` (Cartesian order
/// s; x, y, z; xx, xy, xz, yy, yz, zz).
const INC: [[usize; 3]; 4] = [[1, 2, 3], [4, 5, 6], [5, 7, 8], [6, 8, 9]];

/// One HRR output function of a pair: up to two `(e, coefficient)` terms.
type Hrr = [(u8, f64); 2];

/// One ordered shell pair the kernel has data for.
#[derive(Debug, Clone)]
struct Pair {
    /// Primitive pairs at `off .. off + n` of the arenas.
    off: u32,
    n: u32,
    /// The centre of the first shell: positions are kept relative to it.
    anchor: [f64; 3],
    /// HRR terms per output function (`a`-major over the two shells'
    /// functions); `nf` of them.
    hrr: [Hrr; 9],
    nf: u8,
}

/// The HRR terms of a pair (`(a|b+1_i) = (a+1_i|b) + AB_i (a|b)`).
fn hrr_terms(la: u8, lb: u8, ab: [f64; 3]) -> ([Hrr; 9], u8) {
    let mut t = [[(0u8, 0.0); 2]; 9];
    let mut n = 0usize;
    let fa: &[usize] = if la == 0 { &[0] } else { &[1, 2, 3] };
    for &a in fa {
        if lb == 0 {
            t[n] = [(a as u8, 1.0), (0, 0.0)];
            n += 1;
        } else {
            for (i, &up) in INC[a].iter().enumerate() {
                t[n] = [(up as u8, 1.0), (a as u8, ab[i])];
                n += 1;
            }
        }
    }
    (t, n as u8)
}

/// What [`SegKernel::eval`] did with a quartet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eval {
    /// Not a covered class: use libint2.
    NotCovered,
    /// Covered, and a pair has no primitive pair left after the screen:
    /// every integral is (numerically) zero, as libint2's `None`.
    Zero,
    /// Covered: this many integrals were written.
    Done(usize),
}

const NONE: u32 = u32::MAX;
const EMPTY: u32 = u32::MAX - 1;

/// The segmented low-`l` kernel's data for one basis and geometry.
#[derive(Debug)]
pub struct SegKernel {
    nsh: usize,
    /// Per shell: `l` when covered (s, or Cartesian p), else `u8::MAX`.
    shell_l: Vec<u8>,
    /// `nsh × nsh`: index into `pairs`, or [`NONE`] / [`EMPTY`].
    pidx: Vec<u32>,
    pairs: Vec<Pair>,
    /// Primitive-pair arenas: `p`, `P − A`, and
    /// `c_a c_b √2 π^{5/4} exp(−μ r²) / p` (`hp` below).
    p: Vec<f64>,
    pa: Vec<[f64; 3]>,
    u: Vec<f64>,
    /// `1 / (2p)` per primitive pair (the VRR's `δ_ij` term).
    hp: Vec<f64>,
    precision: f64,
}

impl SegKernel {
    /// The kernel's pair data for every ordered pair of covered shells of
    /// `prep` with `l_a + l_b <= 2`, primitive pairs screened at `precision`
    /// (the engine precision of the walk that uses it).
    pub fn new(prep: &PreparedBasis, precision: f64) -> Self {
        let ls = prep.located_shells();
        let nsh = ls.len();
        let shell_l: Vec<u8> = ls
            .iter()
            .map(|s| match (s.l, s.pure) {
                (0, _) => 0,
                (1, false) => 1,
                _ => u8::MAX,
            })
            .collect();
        // libint-normalised coefficients of the covered shells, nonzero
        // primitives only.
        let prims: Vec<(Vec<f64>, Vec<f64>)> = ls
            .iter()
            .zip(&shell_l)
            .map(|(s, &l)| {
                if l == u8::MAX {
                    return (Vec::new(), Vec::new());
                }
                let (e, c): (Vec<f64>, Vec<f64>) = s
                    .exponents
                    .iter()
                    .zip(s.coefficients)
                    .filter(|(_, c)| **c != 0.0)
                    .map(|(e, c)| (*e, *c))
                    .unzip();
                let cn = crate::gc_kernel::libint_coefficients(s.l, &e, &c);
                (e, cn)
            })
            .collect();
        let ln_eps = if precision > 0.0 {
            precision.ln()
        } else {
            f64::NEG_INFINITY
        };
        let pref = 2f64.sqrt() * std::f64::consts::PI.powf(1.25);
        let mut k = SegKernel {
            nsh,
            shell_l,
            pidx: vec![NONE; nsh * nsh],
            pairs: Vec::new(),
            p: Vec::new(),
            pa: Vec::new(),
            u: Vec::new(),
            hp: Vec::new(),
            precision,
        };
        for a in 0..nsh {
            let la = k.shell_l[a];
            if la == u8::MAX {
                continue;
            }
            for b in 0..nsh {
                let lb = k.shell_l[b];
                if lb == u8::MAX || la + lb > 2 {
                    continue;
                }
                let (ca, cb) = (ls[a].center, ls[b].center);
                let ab = [ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]];
                let r2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                let off = k.p.len();
                let (ea, wa) = &prims[a];
                let (eb, wb) = &prims[b];
                for (&xa, &wa) in ea.iter().zip(wa) {
                    for (&xb, &wb) in eb.iter().zip(wb) {
                        let p = xa + xb;
                        let mu = xa * xb / p;
                        if wa.abs().ln() + wb.abs().ln() - mu * r2 < ln_eps {
                            continue;
                        }
                        // P − A = (b / p)(B − A), with AB = A − B.
                        let f = xb / p;
                        k.p.push(p);
                        k.pa.push([-f * ab[0], -f * ab[1], -f * ab[2]]);
                        k.u.push(wa * wb * pref * (-mu * r2).exp() / p);
                        k.hp.push(0.5 / p);
                    }
                }
                let n = k.p.len() - off;
                if n == 0 {
                    k.pidx[a * nsh + b] = EMPTY;
                    continue;
                }
                let (hrr, nf) = hrr_terms(la, lb, ab);
                k.pidx[a * nsh + b] = k.pairs.len() as u32;
                k.pairs.push(Pair {
                    off: off as u32,
                    n: n as u32,
                    anchor: ca,
                    hrr,
                    nf,
                });
            }
        }
        k
    }

    /// Heap bytes held (for a memory-pool charge).
    pub fn bytes(&self) -> usize {
        use std::mem::size_of;
        self.shell_l.len()
            + self.pidx.len() * size_of::<u32>()
            + self.pairs.len() * size_of::<Pair>()
            + (self.p.len() + self.u.len() + self.hp.len()) * size_of::<f64>()
            + self.pa.len() * size_of::<[f64; 3]>()
    }

    /// Number of shells of the basis it was built for.
    pub fn nshells(&self) -> usize {
        self.nsh
    }

    /// The primitive-pair precision it was built with.
    pub fn precision(&self) -> f64 {
        self.precision
    }

    /// Whether shell `s` is one the kernel covers (s or Cartesian p).
    #[inline(always)]
    pub fn covers_shell(&self, s: usize) -> bool {
        self.shell_l[s] != u8::MAX
    }

    /// `(s1 s2|s3 s4)` into `out` in libint's layout, when the class is
    /// covered. `out` must hold at least 9 doubles.
    #[inline]
    pub fn eval(&self, s: [usize; 4], out: &mut [f64]) -> Eval {
        let l = [
            self.shell_l[s[0]],
            self.shell_l[s[1]],
            self.shell_l[s[2]],
            self.shell_l[s[3]],
        ];
        if l.contains(&u8::MAX) {
            return Eval::NotCovered;
        }
        let (lab, lcd) = (l[0] + l[1], l[2] + l[3]);
        if lab + lcd > 2 {
            return Eval::NotCovered;
        }
        let ib = self.pidx[s[0] * self.nsh + s[1]];
        let ik = self.pidx[s[2] * self.nsh + s[3]];
        if ib == EMPTY || ik == EMPTY {
            return Eval::Zero;
        }
        debug_assert!(ib != NONE && ik != NONE, "covered pair without data");
        let (bra, ket) = (&self.pairs[ib as usize], &self.pairs[ik as usize]);
        let boys = BoysTable::get();
        let n = match (lab, lcd) {
            (0, 0) => self.ssss(boys, bra, ket, out),
            (1, 0) => self.class::<1, 0, 1>(boys, bra, ket, out),
            (0, 1) => self.class::<0, 1, 1>(boys, bra, ket, out),
            (1, 1) => self.class::<1, 1, 2>(boys, bra, ket, out),
            (2, 0) => self.class::<2, 0, 2>(boys, bra, ket, out),
            (0, 2) => self.class::<0, 2, 2>(boys, bra, ket, out),
            _ => unreachable!("L <= 2 checked above"),
        };
        Eval::Done(n)
    }

    /// `(ss|ss)`.
    #[inline(always)]
    fn ssss(&self, boys: &BoysTable, bra: &Pair, ket: &Pair, out: &mut [f64]) -> usize {
        let da = sub3(bra.anchor, ket.anchor);
        let (b0, b1) = (bra.off as usize, (bra.off + bra.n) as usize);
        let (k0, k1) = (ket.off as usize, (ket.off + ket.n) as usize);
        let (kp, kpa, ku) = (&self.p[k0..k1], &self.pa[k0..k1], &self.u[k0..k1]);
        let mut sum = 0.0;
        for ij in b0..b1 {
            let p = self.p[ij];
            let pc = add3(da, self.pa[ij]);
            let mut t = 0.0;
            for kl in 0..kp.len() {
                let q = kp[kl];
                let qc = kpa[kl];
                let sum = p + q;
                let dx = pc[0] - qc[0];
                let dy = pc[1] - qc[1];
                let dz = pc[2] - qc[2];
                let x = p * q * (dx * dx + dy * dy + dz * dz);
                let inv = if x >= BOYS_TMAX * sum { 0.0 } else { 1.0 / sum };
                t += boys.scaled::<0>(x, sum, inv, ku[kl])[0];
            }
            sum += self.u[ij] * t;
        }
        out[0] = sum;
        1
    }

    /// The classes with `l_ab = LAB`, `l_cd = LCD`, `M = LAB + LCD`
    /// (`1 <= M <= 2`): VRR per primitive quartet into the contracted
    /// `[e0|f0]` (`|e| <= LAB`, `|f| <= LCD`), then HRR.
    #[inline(always)]
    fn class<const LAB: usize, const LCD: usize, const M: usize>(
        &self,
        boys: &BoysTable,
        bra: &Pair,
        ket: &Pair,
        out: &mut [f64],
    ) -> usize {
        let nf = NCUM[LCD];
        // Contracted [e|f], e-major.
        let mut acc = [0.0f64; 16];
        let da = sub3(bra.anchor, ket.anchor);
        let (b0, b1) = (bra.off as usize, (bra.off + bra.n) as usize);
        let (k0, k1) = (ket.off as usize, (ket.off + ket.n) as usize);
        for ij in b0..b1 {
            let p = self.p[ij];
            let pa = self.pa[ij];
            let ub = self.u[ij];
            let hp = self.hp[ij];
            let pc = add3(da, pa);
            for kl in k0..k1 {
                let q = self.p[kl];
                let qc = self.pa[kl];
                let sum = p + q;
                let inv = 1.0 / sum;
                let d = [pc[0] - qc[0], pc[1] - qc[1], pc[2] - qc[2]];
                let x = p * q * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                let f = boys.scaled::<M>(x, sum, inv, ub * self.u[kl]);
                let (f0, f1, f2) = (f[0], f[1], f[2]);
                // W − P = −(q/(p+q)) d, W − Q = (p/(p+q)) d, d = P − Q.
                let a = q * inv;
                let b = p * inv;
                acc[0] += f0;
                match (LAB, LCD) {
                    (1, 0) => {
                        for i in 0..3 {
                            acc[1 + i] += pa[i] * f0 - a * d[i] * f1;
                        }
                    }
                    (0, 1) => {
                        for i in 0..3 {
                            acc[1 + i] += qc[i] * f0 + b * d[i] * f1;
                        }
                    }
                    (2, 0) => {
                        // [1_i]^0, [1_i]^1, then [1_i + 1_j]^0.
                        let mut e0 = [0.0; 3];
                        let mut e1 = [0.0; 3];
                        for i in 0..3 {
                            let wp = -a * d[i];
                            e0[i] = pa[i] * f0 + wp * f1;
                            e1[i] = pa[i] * f1 + wp * f2;
                            acc[1 + i] += e0[i];
                        }
                        let s = hp * (f0 - a * f1);
                        for i in 0..3 {
                            for j in i..3 {
                                let wp = -a * d[j];
                                let mut v = pa[j] * e0[i] + wp * e1[i];
                                if i == j {
                                    v += s;
                                }
                                acc[INC[1 + i][j]] += v;
                            }
                        }
                    }
                    (0, 2) => {
                        let mut e0 = [0.0; 3];
                        let mut e1 = [0.0; 3];
                        for i in 0..3 {
                            let wq = b * d[i];
                            e0[i] = qc[i] * f0 + wq * f1;
                            e1[i] = qc[i] * f1 + wq * f2;
                            acc[1 + i] += e0[i];
                        }
                        let s = self.hp[kl] * (f0 - b * f1);
                        for i in 0..3 {
                            for j in i..3 {
                                let wq = b * d[j];
                                let mut v = qc[j] * e0[i] + wq * e1[i];
                                if i == j {
                                    v += s;
                                }
                                acc[INC[1 + i][j]] += v;
                            }
                        }
                    }
                    (1, 1) => {
                        // acc layout: e (s, x, y, z) major, f (s, x, y, z).
                        let half = 0.5 * inv * f1;
                        let mut e0 = [0.0; 3];
                        let mut e1 = [0.0; 3];
                        for i in 0..3 {
                            let wp = -a * d[i];
                            e0[i] = pa[i] * f0 + wp * f1;
                            e1[i] = pa[i] * f1 + wp * f2;
                            acc[(1 + i) * 4] += e0[i];
                            acc[1 + i] += qc[i] * f0 + b * d[i] * f1;
                        }
                        for i in 0..3 {
                            for k in 0..3 {
                                let mut v = qc[k] * e0[i] + b * d[k] * e1[i];
                                if i == k {
                                    v += half;
                                }
                                acc[(1 + i) * 4 + 1 + k] += v;
                            }
                        }
                    }
                    _ => unreachable!("class of kernel"),
                }
            }
        }
        // The d entries were accumulated for i <= j only: each Cartesian d
        // index is one (i <= j) pair, so nothing is left to mirror.
        // HRR into libint's layout.
        let (nb, nk) = (bra.nf as usize, ket.nf as usize);
        for (fb, tb) in bra.hrr[..nb].iter().enumerate() {
            for (fk, tk) in ket.hrr[..nk].iter().enumerate() {
                let mut s = 0.0;
                for &(e, cb) in tb {
                    if cb == 0.0 {
                        continue;
                    }
                    for &(f, ck) in tk {
                        if ck == 0.0 {
                            continue;
                        }
                        s += cb * ck * acc[e as usize * nf + f as usize];
                    }
                }
                out[fb * nk + fk] = s;
            }
        }
        nb * nk
    }
}

#[inline(always)]
fn add3(x: [f64; 3], y: [f64; 3]) -> [f64; 3] {
    [x[0] + y[0], x[1] + y[1], x[2] + y[2]]
}

#[inline(always)]
fn sub3(x: [f64; 3], y: [f64; 3]) -> [f64; 3] {
    [x[0] - y[0], x[1] - y[1], x[2] - y[2]]
}

#[cfg(test)]
mod tests;
