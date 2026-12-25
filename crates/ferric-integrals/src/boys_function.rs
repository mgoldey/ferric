//! The Boys function `F_n(T) = ∫_0^1 u^{2n} e^{-T u²} du`: one table and the
//! evaluators of every Rust integral kernel.
//!
//! # The table
//!
//! `F_0 .. F_23` at the nodes `T = k/16`, `T <= 44`, one cache-aligned row per
//! node. [`boys_reference`] computes them in double-double arithmetic, so every
//! entry is the correctly rounded value. That decides the accuracy: a Taylor
//! step repeats the error of its node, and nodes from a plain `f64` series were
//! wrong by up to 1.3e-15.
//!
//! Between nodes `F_m(T) = Σ_j F_{m+j}(T_k) (T_k - T)^j / j!`, 8 terms with
//! `|T_k - T| <= 1/32`: the first one left out is below `(1/32)^8/8! = 2.3e-17`
//! of `F_m`. The node spacing is a power of two, so `T_k - T` is exact. The 8
//! values lie in at most two cache lines.
//!
//! # The evaluators
//!
//! | Method | Orders | Below the switch | Above it | Used by |
//! |---|---|---|---|---|
//! | [`BoysTable::f0`], [`BoysTable::f01`], [`BoysTable::orders`] | `<= 2` | one Taylor sum per order, no `exp` | from [`T_POWER_LAW`]: `F_{m+1} = F_m (2m+1)/(2T)` | `gc_kernel` |
//! | [`BoysTable::scaled`] | `<= 2` | the same, times `c/√s` | the same | `seg_kernel` |
//! | [`BoysTable::fill`], [`BoysTable::fill_lanes`] | `<= 16` | Taylor for the top order, then downward recursion | from [`T_UPWARD`]: `F_0 = ½√(π/T)`, upward recursion | `md3c1e`, split RI-J |
//! | [`BoysTable32::fill`] | `<= 16` | `fill` in `f32` | `fill` in `f32` | the `f32` block of `md3c1e` |
//!
//! # Error
//!
//! Largest relative error against 50 digits at 23642 points of `[0, 200]`,
//! which include both neighbours of every node, midpoint and switch:
//!
//! | Evaluator | Error |
//! |---|---|
//! | `f0`, `f01`, `orders` | 2.1e-16, 2.8e-16 and 4.1e-16 for `F_0`, `F_1`, `F_2` |
//! | `fill`, highest order 0, 4, 8, 14 | 2.1e-16, 7.2e-16, 1.3e-15, 2.1e-15 |
//!
//! The recursions set the error of `fill`: about one rounding per step.

use ferric_core::double_double::{add, div, mul, Dd};
use std::sync::OnceLock;

/// Highest order the table serves.
pub const MAX_ORDER: usize = 16;
/// Terms of the Taylor sum about the nearest node.
const TERMS: usize = 8;
/// Stored orders per node, `F_0 .. F_{MAX_ORDER + TERMS - 1}`.
const ORDERS: usize = MAX_ORDER + TERMS;
const STEP: f64 = 1.0 / 16.0;
const NODES_PER_UNIT: f64 = 16.0;
/// Nodes `k/16` up to `T_POWER_LAW`, which every smaller `T` rounds to at most.
const NODES: usize = 44 * 16 + 1;

/// From here on [`BoysTable::fill`] takes `F_0 = ½√(π/T)` and recurs upward.
/// What `F_0` leaves out, `erfc(√T)`, is 6e-17 of it here; at the common choice
/// of 25 it is 1.5e-12.
pub const T_UPWARD: f64 = 35.0;

/// From here on the evaluators without an `exp` drop the `e^{-T}` of the upward
/// recursion as well: below 2e-17 of `F_2` here, but 8e-16 at `T = 40`.
pub const T_POWER_LAW: f64 = 44.0;

const INV_FACT: [f64; TERMS] = [
    1.0,
    1.0,
    1.0 / 2.0,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
    1.0 / 5040.0,
];

/// `1/(2n+1)`.
const INV_ODD: [f64; MAX_ORDER] = {
    let mut a = [0.0_f64; MAX_ORDER];
    let mut n = 0;
    while n < MAX_ORDER {
        a[n] = 1.0 / (2 * n + 1) as f64;
        n += 1;
    }
    a
};

/// Largest `T` of [`boys_reference`]: beyond it `e^{-T}` and the series leave
/// the range where double-double products are exact.
pub const REFERENCE_MAX_T: f64 = 600.0;

/// `F_0(T) .. F_nmax(T)`, correctly rounded, for `0 <= T <= 600`: the values of
/// the table's nodes and the reference its evaluators are tested against. Slow.
///
/// In double-double arithmetic: the series of the highest order,
/// `F_n = e^{-T} Σ_k (2T)^k / ((2n+1)(2n+3) ⋯ (2n+2k+1))`, whose terms are all
/// positive, then `F_n = (2T F_{n+1} + e^{-T})/(2n+1)`, a sum of positive terms
/// too.
///
/// # Panics
/// If `t` is outside `[0, 600]` or NaN, or `out` is shorter than `nmax + 1`.
pub fn boys_reference(nmax: usize, t: f64, out: &mut [f64]) {
    assert!(
        (0.0..=REFERENCE_MAX_T).contains(&t),
        "boys_reference: T = {t} is outside [0, {REFERENCE_MAX_T}]"
    );
    let expt = exp_minus(t);
    let two_t = (2.0 * t, 0.0);
    let mut odd = (2 * nmax + 1) as f64;
    let mut term = div((1.0, 0.0), odd);
    let mut sum = term;
    while term.0 > 1e-33 * sum.0 {
        odd += 2.0;
        term = div(mul(term, two_t), odd);
        sum = add(sum, term);
    }
    let mut f = mul(expt, sum);
    out[nmax] = f.0;
    for n in (0..nmax).rev() {
        f = div(add(mul(two_t, f), expt), (2 * n + 1) as f64);
        out[n] = f.0;
    }
}

/// `e^{-t}`, `0 <= t <= 600`, in double-double: the Taylor series at `t/2^12`,
/// squared 12 times.
fn exp_minus(t: f64) -> Dd {
    const HALVINGS: usize = 12;
    let r = (-t / (1u64 << HALVINGS) as f64, 0.0);
    let mut term: Dd = (1.0, 0.0);
    let mut sum = term;
    let mut k = 1.0;
    while term.0.abs() > 1e-34 {
        term = div(mul(term, r), k);
        sum = add(sum, term);
        k += 1.0;
    }
    for _ in 0..HALVINGS {
        sum = mul(sum, sum);
    }
    sum
}

/// `F_0 .. F_{ORDERS-1}` of one node, on its own cache lines.
#[repr(align(64))]
struct Row<R>([R; ORDERS]);

/// `(k, T_k - T)` for the node nearest to `T`.
#[inline(always)]
fn nearest_node(t: f64) -> (usize, f64) {
    let k = (t * NODES_PER_UNIT + 0.5) as usize;
    (k, k as f64 * STEP - t)
}

/// `F_m .. F_{m+7}` of one node, for `m <= MAX_ORDER`.
#[inline(always)]
fn terms<R>(row: &Row<R>, m: usize) -> &[R; TERMS] {
    row.0[m..m + TERMS]
        .try_into()
        .expect("the range holds TERMS entries")
}

/// `F_m(T)` from its 8 [`terms`], `delta = T_k - T`.
#[inline(always)]
fn taylor(g: &[f64; TERMS], delta: f64) -> f64 {
    let mut f = g[TERMS - 1] * INV_FACT[TERMS - 1];
    for j in (0..TERMS - 1).rev() {
        f = f * delta + g[j] * INV_FACT[j];
    }
    f
}

/// One step down, `(2T F_{n+1} + e^{-T})/(2n+1)`. Dividing rounds once less than
/// multiplying by the rounded `1/(2n+1)`, which is the cheaper operation.
#[inline(always)]
fn down<const DIVIDE: bool>(two_t: f64, f: f64, expt: f64, n: usize) -> f64 {
    let v = two_t * f + expt;
    if DIVIDE {
        v / (2 * n + 1) as f64
    } else {
        v * INV_ODD[n]
    }
}

/// `e^{-t}`, skipping the call where it is exactly zero: `exp` underflows to
/// `+0.0` for every argument below about `-745.13`.
#[inline(always)]
fn exp_neg(t: f64) -> f64 {
    if t >= 746.0 {
        0.0
    } else {
        (-t).exp()
    }
}

/// The table (module doc).
pub struct BoysTable {
    rows: Vec<Row<f64>>,
}

impl BoysTable {
    /// The process-wide table, 135 kB, built at the first call.
    #[inline]
    pub fn get() -> &'static BoysTable {
        static TABLE: OnceLock<BoysTable> = OnceLock::new();
        TABLE.get_or_init(|| BoysTable {
            rows: (0..NODES)
                .map(|k| {
                    let mut row = [0.0; ORDERS];
                    boys_reference(ORDERS - 1, k as f64 * STEP, &mut row);
                    Row(row)
                })
                .collect(),
        })
    }

    /// `F_0(t)`.
    #[inline(always)]
    pub fn f0(&self, t: f64) -> f64 {
        self.orders::<0>(t)[0]
    }

    /// `F_0(t)` and `F_1(t)`.
    #[inline(always)]
    pub fn f01(&self, t: f64) -> [f64; 2] {
        let f = self.orders::<1>(t);
        [f[0], f[1]]
    }

    /// `F_0(t) .. F_M(t)`, `M <= 2`; the entries above `M` are 0.
    #[inline(always)]
    pub fn orders<const M: usize>(&self, t: f64) -> [f64; 3] {
        if t >= T_POWER_LAW {
            let f0 = 0.5 * (std::f64::consts::PI / t).sqrt();
            return power_law::<M>(f0, 0.5 / t);
        }
        self.per_order::<M>(t)
    }

    /// `c/√s · F_0(T) .. F_M(T)` for `T = x/s`, given `inv = 1/s`; `M <= 2` and
    /// the entries above `M` are 0. `x >= T_POWER_LAW · s` is tested without a
    /// division (`inv` is not read then), and there `F_0/√s = √π/(2√x)` needs one
    /// square root instead of two.
    #[inline(always)]
    pub fn scaled<const M: usize>(&self, x: f64, s: f64, inv: f64, c: f64) -> [f64; 3] {
        if x >= T_POWER_LAW * s {
            const HALF_SQRT_PI: f64 = 0.886_226_925_452_758_0;
            // 1/(2T) = s/(2x).
            return power_law::<M>(c * HALF_SQRT_PI / x.sqrt(), 0.5 * s / x);
        }
        let mut f = self.per_order::<M>(x * inv);
        let c = c * inv.sqrt();
        for v in &mut f[..=M] {
            *v *= c;
        }
        f
    }

    /// One Taylor sum per order, `t < T_POWER_LAW`.
    #[inline(always)]
    fn per_order<const M: usize>(&self, t: f64) -> [f64; 3] {
        let (k, delta) = nearest_node(t);
        let row = &self.rows[k];
        let mut f = [0.0; 3];
        for (m, v) in f[..=M].iter_mut().enumerate() {
            *v = taylor(terms(row, m), delta);
        }
        f
    }

    /// `F_n(t)` into `out[n · stride]` for `n = 0..=nmax`, `nmax <= MAX_ORDER`.
    ///
    /// `DIVIDE` chooses the step of the downward recursion: `true` divides by
    /// `2n + 1`, `false` multiplies by its rounded inverse. The largest errors are
    /// the same; the root mean square at 8 steps is 1.8e-16 and 1.9e-16.
    #[inline]
    pub fn fill<const DIVIDE: bool>(&self, nmax: usize, t: f64, out: &mut [f64], stride: usize) {
        if t < T_UPWARD {
            let (k, delta) = nearest_node(t);
            let mut f = taylor(terms(&self.rows[k], nmax), delta);
            out[nmax * stride] = f;
            if nmax > 0 {
                let expt = (-t).exp();
                let two_t = 2.0 * t;
                for n in (0..nmax).rev() {
                    f = down::<DIVIDE>(two_t, f, expt, n);
                    out[n * stride] = f;
                }
            }
        } else {
            let mut f = 0.5 * (std::f64::consts::PI / t).sqrt();
            out[0] = f;
            if nmax > 0 {
                let expt = exp_neg(t);
                let inv_2t = 0.5 / t;
                for n in 0..nmax {
                    f = ((2 * n + 1) as f64 * f - expt) * inv_2t;
                    out[(n + 1) * stride] = f;
                }
            }
        }
    }

    /// [`fill`](Self::fill)`::<true>` for `N` arguments, into `out[n][lane]`.
    /// Lanes that take the same branch run in lockstep (their division chains
    /// overlap); otherwise each lane is one scalar call. Every lane gets the
    /// bits of the scalar call either way.
    #[inline]
    pub fn fill_lanes<const N: usize>(&self, nmax: usize, t: &[f64; N], out: &mut [[f64; N]]) {
        let small = t.map(|x| x < T_UPWARD);
        if small.iter().all(|&b| b) {
            let near = t.map(nearest_node);
            let nodes = near.map(|(k, _)| terms(&self.rows[k], nmax));
            let mut f = nodes.map(|g| g[TERMS - 1] * INV_FACT[TERMS - 1]);
            for j in (0..TERMS - 1).rev() {
                for i in 0..N {
                    f[i] = f[i] * near[i].1 + nodes[i][j] * INV_FACT[j];
                }
            }
            out[nmax] = f;
            if nmax > 0 {
                let expt = t.map(|x| (-x).exp());
                let two_t = t.map(|x| 2.0 * x);
                for n in (0..nmax).rev() {
                    for i in 0..N {
                        f[i] = down::<true>(two_t[i], f[i], expt[i], n);
                    }
                    out[n] = f;
                }
            }
        } else if small.iter().all(|&b| !b) {
            let mut f = t.map(|x| 0.5 * (std::f64::consts::PI / x).sqrt());
            out[0] = f;
            if nmax > 0 {
                let expt = t.map(exp_neg);
                let inv_2t = t.map(|x| 0.5 / x);
                for n in 0..nmax {
                    let c = (2 * n + 1) as f64;
                    for i in 0..N {
                        f[i] = (c * f[i] - expt[i]) * inv_2t[i];
                    }
                    out[n + 1] = f;
                }
            }
        } else {
            let mut lane = [0.0; MAX_ORDER + 1];
            for i in 0..N {
                self.fill::<true>(nmax, t[i], &mut lane, 1);
                for n in 0..=nmax {
                    out[n][i] = lane[n];
                }
            }
        }
    }
}

/// `F_0 .. F_M` from `F_0` and `h = 1/(2T)`, `e^{-T}` neglected.
#[inline(always)]
fn power_law<const M: usize>(f0: f64, h: f64) -> [f64; 3] {
    let mut f = [f0, 0.0, 0.0];
    if M >= 1 {
        f[1] = f[0] * h;
    }
    if M >= 2 {
        f[2] = f[1] * 3.0 * h;
    }
    f
}

/// `F_0(t) .. F_nmax(t)` into `out[0..=nmax]`, `nmax <= MAX_ORDER`, `t >= 0`:
/// [`BoysTable::fill`] at its more accurate setting.
pub fn boys(nmax: usize, t: f64, out: &mut [f64]) {
    BoysTable::get().fill::<true>(nmax, t, out, 1);
}

/// [`BoysTable`] rounded to `f32`.
pub struct BoysTable32 {
    rows: Vec<Row<f32>>,
}

impl BoysTable32 {
    /// The process-wide table, built at the first call.
    #[inline]
    pub fn get() -> &'static BoysTable32 {
        static TABLE: OnceLock<BoysTable32> = OnceLock::new();
        TABLE.get_or_init(|| BoysTable32 {
            rows: BoysTable::get()
                .rows
                .iter()
                .map(|row| Row(row.0.map(|v| v as f32)))
                .collect(),
        })
    }

    /// [`BoysTable::fill`]`::<false>` in `f32` arithmetic throughout.
    #[inline(always)]
    pub fn fill(&self, nmax: usize, t: f32, out: &mut [f32], stride: usize) {
        let expt = (-t).exp();
        if t < T_UPWARD as f32 {
            let k = (t * NODES_PER_UNIT as f32 + 0.5) as usize;
            let delta = k as f32 * STEP as f32 - t;
            let g = terms(&self.rows[k], nmax);
            let mut f = g[TERMS - 1] * INV_FACT[TERMS - 1] as f32;
            for j in (0..TERMS - 1).rev() {
                f = f * delta + g[j] * INV_FACT[j] as f32;
            }
            out[nmax * stride] = f;
            let two_t = 2.0 * t;
            for n in (0..nmax).rev() {
                f = (two_t * f + expt) * INV_ODD[n] as f32;
                out[n * stride] = f;
            }
        } else {
            let mut f = 0.5 * (std::f32::consts::PI / t).sqrt();
            out[0] = f;
            let inv_2t = 0.5 / t;
            for n in 0..nmax {
                f = ((2 * n + 1) as f32 * f - expt) * inv_2t;
                out[(n + 1) * stride] = f;
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
