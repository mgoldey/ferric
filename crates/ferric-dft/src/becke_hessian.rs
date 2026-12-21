//! First and second nuclear derivatives of a Becke home-cell weight with the
//! point held FIXED in the lab frame.
//!
//! The moving-grid analytic Kohn-Sham Hessian (issue #490) needs, for every
//! grid point `r` of home atom `h`, the derivatives of
//! `w^h(r) = P_h(r) / Σ_C P_C(r)` with respect to the nuclei other than `h`
//! at fixed `r` (the point rides `h`, so moving another nucleus leaves it in
//! place; the `h` rows follow from translation invariance in the caller). The
//! partition is exactly [`crate::becke::becke_weights_all`]'s: Becke 1988, three
//! smoothing iterations, Bragg radii, size adjustment clamped to `|a| ≤ ½`.
//! Derivatives are returned for EVERY nucleus, the home one included (also at
//! fixed `r`), so the first derivatives are those of
//! [`crate::becke::becke_weights_and_grad`] for the home row.
//!
//! Construction. With `μ_AB = (r_A − r_B)/R_AB` (`r_X = |r − R_X|`),
//! `ν = μ + a_AB(1 − μ²)`, `s_AB = ½(1 − f(f(f(ν))))`, each pair `s_AB` is a
//! function of the six coordinates `(R_A, R_B)` only; its local gradient and
//! 6×6 Hessian follow from
//!
//! ```text
//! μ_x  = N_x/R − μ R_x/R,                        N = r_A − r_B, R = R_AB
//! μ_xy = N_xy/R − (N_x R_y + N_y R_x)/R² − μ R_xy/R + 2μ R_x R_y/R²
//! s_x  = s_μ μ_x,   s_xy = s_μμ μ_x μ_y + s_μ μ_xy
//! ```
//!
//! The cell `P_A = Π_B s_AB` is differentiated in log form,
//! `P' = P L'`, `P'' = P (L'' + L' L'ᵀ)` with `L = Σ_B ln s_AB`, and
//! `w = P_h/T`, `T = Σ_C P_C`:
//!
//! ```text
//! w'  = P_h'/T − P_h T'/T²
//! w'' = P_h''/T − (P_h' T'ᵀ + T' P_h'ᵀ)/T² − P_h T''/T² + 2 P_h T' T'ᵀ/T³
//! ```
//!
//! A cell with `P_A ≤ CELL_SCREEN · T` contributes its value to `T` but no
//! derivatives: every factor `s` of Becke's step vanishes as `(1 − ν)^8`, so such
//! a cell's first and second derivatives are below `~1e-16 T` (and the log form
//! never divides by a vanishing `s`). Cost `O(n³)` per point for `n` atoms.

use crate::becke::{
    bragg_slater_bohr, ssf_smoothing_derivs, BeckeGradScratch, BeckeScratch, BeckeTable,
    PartitionScheme,
};
use ferric_core::mol::Molecule;

/// Relative cell screen: cells with `P_A ≤ CELL_SCREEN · Σ_C P_C` carry no
/// derivatives (see the module doc).
pub const CELL_SCREEN: f64 = 1e-24;

/// The home-cell weight of one point and its nuclear derivatives at fixed `r`.
#[derive(Debug, Clone)]
pub struct HomeWeightDerivs {
    /// `w^h(r)` (equal to `becke_weights_all(mol, r)[h]` up to rounding).
    pub weight: f64,
    /// `∂w^h/∂R_{c,k}` at index `3c + k`.
    pub grad: Vec<f64>,
    /// `∂²w^h/∂R_{b,i}∂R_{c,j}`, row-major `(3n, 3n)`.
    pub hess: Vec<f64>,
}

/// One cell factor `s_AB` with its gradient and Hessian in the local
/// coordinates `(R_A,x, R_A,y, R_A,z, R_B,x, R_B,y, R_B,z)`.
struct PairTerm {
    s: f64,
    d: [f64; 6],
    dd: [[f64; 6]; 6],
}

fn atom_pos(mol: &Molecule, a: usize) -> [f64; 3] {
    let at = &mol.atoms[a];
    [at.x, at.y, at.zpos]
}

/// Becke's size adjustment `a_AB` (the expression of `becke_weights_all`).
fn size_adjustment(za: i32, zb: i32) -> f64 {
    let chi = bragg_slater_bohr(za) / bragg_slater_bohr(zb);
    let u = (chi - 1.0) / (chi + 1.0);
    (u / (u * u - 1.0)).clamp(-0.5, 0.5)
}

/// `f(f(f(ν)))` with its first and second derivatives in `ν`.
fn smooth3(nu: f64) -> (f64, f64, f64) {
    let (mut f, mut d1, mut d2) = (nu, 1.0, 0.0);
    for _ in 0..3 {
        let p1 = 1.5 * (1.0 - f * f);
        let p2 = -3.0 * f;
        d2 = p2 * d1 * d1 + p1 * d2;
        d1 *= p1;
        f = 0.5 * f * (3.0 - f * f);
    }
    (f, d1, d2)
}

/// Distance from `c` to `r` and the unit vector `(r − c)/|r − c|` (zero at
/// coincidence) with `(I − u uᵀ)/|r − c|` (zero at coincidence).
fn radial(r: [f64; 3], c: [f64; 3]) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    let v = [r[0] - c[0], r[1] - c[1], r[2] - c[2]];
    let d = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let inv = if d > 1e-30 { 1.0 / d } else { 0.0 };
    let u = [v[0] * inv, v[1] * inv, v[2] * inv];
    let mut p = [[0.0; 3]; 3];
    for (i, row) in p.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = (f64::from(u8::from(i == j)) - u[i] * u[j]) * inv;
        }
    }
    (d, u, p)
}

/// `radial(r, c)`: the distance from `c` to `r`, the unit vector and the
/// projector `(I − u uᵀ)/|r − c|`.
type Radial = (f64, [f64; 3], [[f64; 3]; 3]);

/// `μ_AB` with its local gradient and Hessian.
fn mu_derivs(ra: [f64; 3], rb: [f64; 3], r: [f64; 3]) -> Option<(f64, [f64; 6], [[f64; 6]; 6])> {
    // R_AB and its derivatives: R_x = (e, −e), R_xx = [[K, −K], [−K, K]].
    mu_derivs_from(&radial(r, ra), &radial(r, rb), &radial(rb, ra))
}

/// [`mu_derivs`] from `radial(r, R_A)`, `radial(r, R_B)` and `radial(R_B, R_A)`
/// (whose unit vector is `(R_B − R_A)/R = −e`).
fn mu_derivs_from(
    &(da, ua, pa): &Radial,
    &(db, ub, pb): &Radial,
    &(rr, e_neg, k): &Radial,
) -> Option<(f64, [f64; 6], [[f64; 6]; 6])> {
    if rr < 1e-12 {
        return None;
    }
    let mu = (da - db) / rr;
    let mut nx = [0.0; 6];
    let mut rx = [0.0; 6];
    for c in 0..3 {
        nx[c] = -ua[c];
        nx[3 + c] = ub[c];
        rx[c] = -e_neg[c];
        rx[3 + c] = e_neg[c];
    }
    let mut mux = [0.0; 6];
    for i in 0..6 {
        mux[i] = nx[i] / rr - mu * rx[i] / rr;
    }
    let mut muxx = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let (bi, bj, ci, cj) = (i / 3, j / 3, i % 3, j % 3);
            let nxx = match (bi, bj) {
                (0, 0) => pa[ci][cj],
                (1, 1) => -pb[ci][cj],
                _ => 0.0,
            };
            let rxx = if bi == bj { k[ci][cj] } else { -k[ci][cj] };
            muxx[i][j] = nxx / rr - (nx[i] * rx[j] + nx[j] * rx[i]) / (rr * rr) - mu * rxx / rr
                + 2.0 * mu * rx[i] * rx[j] / (rr * rr);
        }
    }
    Some((mu, mux, muxx))
}

/// `s_AB` with its local gradient and Hessian, or `None` for coincident nuclei
/// (skipped, as in `becke_weights_all`).
fn pair_term(
    ra: [f64; 3],
    rb: [f64; 3],
    r: [f64; 3],
    a_corr: f64,
    scheme: PartitionScheme,
) -> Option<PairTerm> {
    mu_derivs(ra, rb, r).map(|mu| pair_term_from(mu, a_corr, scheme))
}

/// `g(ν)` with its first and second derivatives for `scheme` (`s = ½(1 − g)`).
fn smooth_derivs(scheme: PartitionScheme, nu: f64) -> (f64, f64, f64) {
    match scheme {
        PartitionScheme::Becke => smooth3(nu),
        PartitionScheme::Ssf => ssf_smoothing_derivs(nu),
    }
}

/// [`pair_term`] from `μ_AB` and its derivatives. An SSF factor that is exactly
/// zero (or rounds below it) is `+0.0` with zero derivatives, as
/// `crate::becke::partition_cell_factor` clips it; its cell is then zero and
/// carries no derivatives.
fn pair_term_from(
    (mu, mux, muxx): (f64, [f64; 6], [[f64; 6]; 6]),
    a_corr: f64,
    scheme: PartitionScheme,
) -> PairTerm {
    let nu = mu + a_corr * (1.0 - mu * mu);
    let (f, f1, f2) = smooth_derivs(scheme, nu);
    if scheme == PartitionScheme::Ssf && 0.5 * (1.0 - f) <= 0.0 {
        return PairTerm {
            s: 0.0,
            d: [0.0; 6],
            dd: [[0.0; 6]; 6],
        };
    }
    let n1 = 1.0 - 2.0 * a_corr * mu;
    let s_mu = -0.5 * f1 * n1;
    let s_mumu = -0.5 * f2 * n1 * n1 + 0.5 * f1 * 2.0 * a_corr;
    let mut d = [0.0; 6];
    let mut dd = [[0.0; 6]; 6];
    for i in 0..6 {
        d[i] = s_mu * mux[i];
        for j in 0..6 {
            dd[i][j] = s_mumu * mux[i] * mux[j] + s_mu * muxx[i][j];
        }
    }
    PairTerm {
        s: 0.5 * (1.0 - f),
        d,
        dd,
    }
}

/// Add pair `(a, b)`'s terms to the gradient and Hessian of `ln P_A` (`L'`,
/// `L''`) over the `3n` coordinates (`m = 3n`). Its entries are the 3×3 blocks
/// `(a, a)`, `(a, b)`, `(b, a)` and `(b, b)` of `lh` and rows `a`, `b` of `lg`.
fn add_log_pair(pt: &PairTerm, a: usize, b: usize, m: usize, lg: &mut [f64], lh: &mut [f64]) {
    let inv = 1.0 / pt.s;
    let idx = [3 * a, 3 * a + 1, 3 * a + 2, 3 * b, 3 * b + 1, 3 * b + 2];
    for i in 0..6 {
        lg[idx[i]] += pt.d[i] * inv;
        for j in 0..6 {
            lh[idx[i] * m + idx[j]] += pt.dd[i][j] * inv - pt.d[i] * pt.d[j] * inv * inv;
        }
    }
}

/// Gradient and Hessian of `ln P_A` (`L'`, `L''`) over the `3n` coordinates.
fn log_cell_derivs(pairs: &[Option<PairTerm>], a: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let m = 3 * n;
    let mut lg = vec![0.0; m];
    let mut lh = vec![0.0; m * m];
    for (b, pt) in pairs[a * n..(a + 1) * n].iter().enumerate() {
        let Some(pt) = pt else { continue };
        add_log_pair(pt, a, b, m, &mut lg, &mut lh);
    }
    (lg, lh)
}

/// Add cell `P_A = p`'s `P'  = P L'` and `P'' = P (L'' + L' L'ᵀ)` to `g_out`, `h_out`.
fn add_cell(p: f64, lg: &[f64], lh: &[f64], g_out: &mut [f64], h_out: &mut [f64]) {
    let m = lg.len();
    for i in 0..m {
        g_out[i] += p * lg[i];
        for j in 0..m {
            h_out[i * m + j] += p * (lh[i * m + j] + lg[i] * lg[j]);
        }
    }
}

/// The quotient rule of the module doc: `w'` into `grad`, `w''` into `hess`
/// from `T = t`, `P_h = ph0`, the home cell's `P_h'`, `P_h''` (`pg`, `ph`) and
/// the other cells' sums (`tg`, `th`, which gain the home cell here).
fn quotient(
    t: f64,
    ph0: f64,
    (pg, ph): (&[f64], &[f64]),
    (tg, th): (&mut [f64], &mut [f64]),
    grad: &mut [f64],
    hess: &mut [f64],
) -> f64 {
    let m = pg.len();
    // T' and T'' include the home cell.
    for i in 0..m {
        tg[i] += pg[i];
        for j in 0..m {
            th[i * m + j] += ph[i * m + j];
        }
    }
    let (it, it2) = (1.0 / t, 1.0 / (t * t));
    for i in 0..m {
        grad[i] = pg[i] * it - ph0 * tg[i] * it2;
    }
    for i in 0..m {
        for j in 0..m {
            hess[i * m + j] = ph[i * m + j] * it
                - (pg[i] * tg[j] + tg[i] * pg[j]) * it2
                - ph0 * th[i * m + j] * it2
                + 2.0 * ph0 * tg[i] * tg[j] * it2 * it;
        }
    }
    ph0 * it
}

/// The home-cell Becke weight at `r` and its first and second derivatives with
/// respect to every nucleus, the point held fixed. See the module doc.
///
/// The reference algorithm (every pair's derivatives formed): for many points
/// of one molecule, [`HomeWeightTable::derivs`] returns the same bits.
pub fn becke_home_weight_hess(mol: &Molecule, r: [f64; 3], home: usize) -> HomeWeightDerivs {
    becke_home_weight_hess_screened(mol, r, home, CELL_SCREEN)
}

/// [`becke_home_weight_hess`] with an explicit relative cell screen (0 keeps
/// every cell; the screen's exactness test).
#[doc(hidden)]
pub fn becke_home_weight_hess_screened(
    mol: &Molecule,
    r: [f64; 3],
    home: usize,
    screen: f64,
) -> HomeWeightDerivs {
    home_weight_hess_screened_with(mol, r, home, screen, PartitionScheme::Becke)
}

/// [`becke_home_weight_hess_screened`] for `scheme`'s partition: the reference
/// [`HomeWeightTable::derivs`] is pinned to for SSF too.
#[doc(hidden)]
pub fn home_weight_hess_screened_with(
    mol: &Molecule,
    r: [f64; 3],
    home: usize,
    screen: f64,
    scheme: PartitionScheme,
) -> HomeWeightDerivs {
    let n = mol.atoms.len();
    let m = 3 * n;
    let zero = |w: f64| HomeWeightDerivs {
        weight: w,
        grad: vec![0.0; m],
        hess: vec![0.0; m * m],
    };
    if n <= 1 {
        return zero(if n == 1 { 1.0 } else { 0.0 });
    }
    let mut pairs: Vec<Option<PairTerm>> = Vec::with_capacity(n * n);
    for a in 0..n {
        for b in 0..n {
            pairs.push(if a == b {
                None
            } else {
                let a_corr = size_adjustment(mol.atoms[a].z, mol.atoms[b].z);
                pair_term(atom_pos(mol, a), atom_pos(mol, b), r, a_corr, scheme)
            });
        }
    }
    let cells: Vec<f64> = (0..n)
        .map(|a| {
            pairs[a * n..(a + 1) * n]
                .iter()
                .flatten()
                .map(|p| p.s)
                .product()
        })
        .collect();
    let t: f64 = cells.iter().sum();
    if t < 1e-30 {
        return zero(0.0);
    }
    let mut tg = vec![0.0; m];
    let mut th = vec![0.0; m * m];
    let mut pg = vec![0.0; m];
    let mut ph = vec![0.0; m * m];
    for (a, &p) in cells.iter().enumerate() {
        if p <= screen * t || p == 0.0 {
            continue;
        }
        let (lg, lh) = log_cell_derivs(&pairs, a, n);
        let (g_out, h_out) = if a == home {
            (&mut pg, &mut ph)
        } else {
            (&mut tg, &mut th)
        };
        add_cell(p, &lg, &lh, g_out, h_out);
    }
    let mut grad = vec![0.0; m];
    let mut hess = vec![0.0; m * m];
    let weight = quotient(
        t,
        cells[home],
        (&pg, &ph),
        (&mut tg, &mut th),
        &mut grad,
        &mut hess,
    );
    HomeWeightDerivs { weight, grad, hess }
}

/// [`becke_home_weight_hess`] and the home row of
/// [`crate::becke::becke_weights_and_grad`] for many points of one molecule,
/// with the same bits as those functions, the pair geometry hoisted out of the
/// per-point work and no allocation per point (per-thread
/// [`HomeWeightScratch`]).
///
/// # Same bits as [`becke_home_weight_hess`]
///
/// That function forms every pair's `s_AB` with its 6×6 derivatives (`natoms²`
/// pairs per point), takes the cell products, and then reads the derivatives of
/// only the cells that pass its screen (`P_A > CELL_SCREEN · T` and `P_A ≠ 0`).
/// [`Self::derivs`] instead
///
/// - takes the cell products from `BeckeTable::cells`. Each factor there is
///   the same expression on the same inputs (`|r − R_X|`, `R_AB` from the same
///   squared components, `μ = (r_A − r_B)/R_AB`, the same `a_AB`, `ν` and
///   smoothing), multiplied in the same ascending order from `1.0` and with the
///   same skipped pairs, so every product has the reference's bits; a cell
///   stopped there at an exact zero is `+0.0` in the reference too (the argument
///   on `BeckeTable`), and is skipped by the screen in both;
/// - forms the pair derivatives of only the rows the screen keeps, from the
///   per-point `radial(r, R_X)` and the per-molecule `radial(R_B, R_A)`, the
///   values the reference recomputes per pair;
/// - accumulates each kept row into scratch `L'`, `L''` that start at `+0.0`,
///   as the reference's fresh vectors do, and returns the touched blocks to
///   `+0.0` afterwards;
/// - shares the cell accumulation and the quotient rule with the reference.
///
/// Pinned by `table_derivs_are_becke_home_weight_hess_bit_for_bit`.
pub struct HomeWeightTable {
    n: usize,
    table: BeckeTable,
    xyz: Vec<[f64; 3]>,
    /// `radial(R_B, R_A)` at `a·n + b`.
    pair: Vec<Radial>,
    /// `a_AB` at `a·n + b`.
    a_corr: Vec<f64>,
    /// The partition's cell smoothing.
    scheme: PartitionScheme,
}

/// Per-thread work space of [`HomeWeightTable`].
pub struct HomeWeightScratch {
    cells: BeckeScratch,
    grad_s: BeckeGradScratch,
    grad_out: Vec<[f64; 3]>,
    radial: Vec<Radial>,
    row: Vec<Option<PairTerm>>,
    // The `m`- and `m²`-sized buffers of [`HomeWeightTable::derivs`]; empty
    // until its first call, so a gradient-only scratch stays `O(natoms)`.
    lg: Vec<f64>,
    lh: Vec<f64>,
    pg: Vec<f64>,
    ph: Vec<f64>,
    tg: Vec<f64>,
    th: Vec<f64>,
    grad: Vec<f64>,
    hess: Vec<f64>,
    /// Cells whose derivatives the last [`HomeWeightTable::derivs`] formed
    /// (tests only).
    #[cfg(test)]
    kept: usize,
}

/// The home weight and its derivatives at one point, borrowed from the
/// scratch: the fields of [`HomeWeightDerivs`].
pub struct HomeWeightDerivsRef<'s> {
    /// `w^h(r)`.
    pub weight: f64,
    /// `∂w^h/∂R_{c,k}` at index `3c + k`.
    pub grad: &'s [f64],
    /// `∂²w^h/∂R_{b,i}∂R_{c,j}`, row-major `(3n, 3n)`.
    pub hess: &'s [f64],
}

impl HomeWeightTable {
    /// The per-molecule pair geometry of the Becke partition.
    pub fn new(mol: &Molecule) -> Self {
        Self::new_with(mol, PartitionScheme::Becke)
    }

    /// [`Self::new`] for `scheme`'s partition (the grid's
    /// [`crate::grid::AtomicGridConfig::partition`]).
    pub fn new_with(mol: &Molecule, scheme: PartitionScheme) -> Self {
        let n = mol.atoms.len();
        let xyz: Vec<[f64; 3]> = (0..n).map(|a| atom_pos(mol, a)).collect();
        let mut pair = Vec::with_capacity(n * n);
        let mut a_corr = Vec::with_capacity(n * n);
        for a in 0..n {
            for b in 0..n {
                pair.push(radial(xyz[b], xyz[a]));
                a_corr.push(size_adjustment(mol.atoms[a].z, mol.atoms[b].z));
            }
        }
        Self {
            n,
            table: BeckeTable::new_for_grad_with(mol, scheme),
            xyz,
            pair,
            a_corr,
            scheme,
        }
    }

    /// Work space for one thread.
    pub fn scratch(&self) -> HomeWeightScratch {
        let n = self.n;
        HomeWeightScratch {
            cells: self.table.scratch(),
            grad_s: self.table.grad_scratch(),
            grad_out: vec![[0.0; 3]; n],
            radial: vec![(0.0, [0.0; 3], [[0.0; 3]; 3]); n],
            row: (0..n).map(|_| None).collect(),
            lg: Vec::new(),
            lh: Vec::new(),
            pg: Vec::new(),
            ph: Vec::new(),
            tg: Vec::new(),
            th: Vec::new(),
            grad: Vec::new(),
            hess: Vec::new(),
            #[cfg(test)]
            kept: 0,
        }
    }

    /// `becke_weights_and_grad(mol, r).1[home]`, bit for bit: the lab-fixed
    /// derivative of the home weight with respect to every nucleus, through the
    /// exact-zero screened `BeckeTable::home_weight_grad`.
    pub fn grad<'s>(
        &self,
        r: [f64; 3],
        home: usize,
        s: &'s mut HomeWeightScratch,
    ) -> &'s [[f64; 3]] {
        self.table
            .home_weight_grad(r, home, &mut s.grad_s, &mut s.grad_out);
        &s.grad_out
    }

    /// `becke_home_weight_hess(mol, r, home)`, bit for bit; see the type doc.
    pub fn derivs<'s>(
        &self,
        r: [f64; 3],
        home: usize,
        s: &'s mut HomeWeightScratch,
    ) -> HomeWeightDerivsRef<'s> {
        let n = self.n;
        let m = 3 * n;
        // The accumulators start at +0.0, as the reference's fresh vectors do;
        // `lg` and `lh` are kept at +0.0 between cells; `grad` and `hess` are
        // written in full by `quotient` (or zeroed for an early return).
        for v in [&mut s.pg, &mut s.tg] {
            v.clear();
            v.resize(m, 0.0);
        }
        for v in [&mut s.ph, &mut s.th] {
            v.clear();
            v.resize(m * m, 0.0);
        }
        s.grad.resize(m, 0.0);
        s.hess.resize(m * m, 0.0);
        if s.lg.len() != m {
            s.lg = vec![0.0; m];
            s.lh = vec![0.0; m * m];
        }
        #[cfg(test)]
        {
            s.kept = 0;
        }
        let early = |weight: f64, s: &'s mut HomeWeightScratch| {
            s.grad.iter_mut().for_each(|x| *x = 0.0);
            s.hess.iter_mut().for_each(|x| *x = 0.0);
            HomeWeightDerivsRef {
                weight,
                grad: &s.grad,
                hess: &s.hess,
            }
        };
        if n <= 1 {
            return early(if n == 1 { 1.0 } else { 0.0 }, s);
        }
        self.table.cells(r, &mut s.cells);
        let t: f64 = s.cells.cells().iter().sum();
        if t < 1e-30 {
            return early(0.0, s);
        }
        let cells = s.cells.cells();
        let mut have_radial = false;
        for (a, &p) in cells.iter().enumerate() {
            if p <= CELL_SCREEN * t || p == 0.0 {
                continue;
            }
            if !have_radial {
                for (x, rad) in s.radial.iter_mut().enumerate() {
                    *rad = radial(r, self.xyz[x]);
                }
                have_radial = true;
            }
            #[cfg(test)]
            {
                s.kept += 1;
            }
            for b in 0..n {
                let ab = a * n + b;
                s.row[b] = if a == b {
                    None
                } else {
                    mu_derivs_from(&s.radial[a], &s.radial[b], &self.pair[ab])
                        .map(|mu| pair_term_from(mu, self.a_corr[ab], self.scheme))
                };
                if let Some(pt) = &s.row[b] {
                    add_log_pair(pt, a, b, m, &mut s.lg, &mut s.lh);
                }
            }
            let (g_out, h_out) = if a == home {
                (&mut s.pg, &mut s.ph)
            } else {
                (&mut s.tg, &mut s.th)
            };
            add_cell(p, &s.lg, &s.lh, g_out, h_out);
            // Return L', L'' to +0.0 for the next cell: lg whole, lh's touched blocks.
            s.lg.iter_mut().for_each(|x| *x = 0.0);
            for b in (0..n).filter(|&b| s.row[b].is_some()) {
                for (u, v) in [(a, a), (a, b), (b, a), (b, b)] {
                    for i in 0..3 {
                        let o = (3 * u + i) * m + 3 * v;
                        s.lh[o..o + 3].iter_mut().for_each(|x| *x = 0.0);
                    }
                }
            }
        }
        let weight = quotient(
            t,
            cells[home],
            (&s.pg, &s.ph),
            (&mut s.tg, &mut s.th),
            &mut s.grad,
            &mut s.hess,
        );
        HomeWeightDerivsRef {
            weight,
            grad: &s.grad,
            hess: &s.hess,
        }
    }
}

#[cfg(test)]
mod tests {
    //! Mutation ledger: see `hessian_matches_difference_of_the_analytic_gradient`.
    use super::*;
    use crate::becke::{becke_weights_all, becke_weights_and_grad};
    use ferric_core::mol::Molecule;

    /// Distorted H2O plus a distant N (four atoms, three elements, no symmetry).
    fn mol4() -> Molecule {
        Molecule::parse_xyz(
            "4\n\nO 0.01 -0.02 0.12\nH 0.03 0.77 -0.46\nH -0.02 -0.74 -0.49\nN 1.9 0.3 0.8\n",
            0,
            2,
        )
        .unwrap()
    }

    /// Points spread around the molecule: near nuclei, in bonds, in cell
    /// boundaries, and outside.
    fn points() -> Vec<[f64; 3]> {
        let mut pts = Vec::new();
        for i in 0..7 {
            for j in 0..5 {
                let t = i as f64 * 0.9 - 2.4;
                let u = j as f64 * 0.8 - 1.5;
                pts.push([t, u + 0.13 * t, 0.37 * u - 0.21 * t + 0.4]);
            }
        }
        pts
    }

    fn displaced(mol: &Molecule, c: usize, h: f64) -> Molecule {
        let mut m = mol.clone();
        match c % 3 {
            0 => m.atoms[c / 3].x += h,
            1 => m.atoms[c / 3].y += h,
            _ => m.atoms[c / 3].zpos += h,
        }
        m
    }

    #[test]
    fn single_atom_has_zero_derivatives() {
        let mol = Molecule::parse_xyz("1\n\nO 0.1 0.2 0.3\n", 0, 1).unwrap();
        let d = becke_home_weight_hess(&mol, [0.5, -0.4, 1.1], 0);
        assert_eq!(d.weight, 1.0);
        assert!(d.grad.iter().chain(&d.hess).all(|&x| x == 0.0));
    }

    /// The value and first derivative reproduce the existing Becke routines.
    #[test]
    fn value_and_gradient_match_becke_weights_and_grad() {
        let mol = mol4();
        let mut worst = (0.0f64, 0.0f64);
        for r in points() {
            let all = becke_weights_all(&mol, r);
            let (_, dw) = becke_weights_and_grad(&mol, r);
            for h in 0..4 {
                let d = becke_home_weight_hess(&mol, r, h);
                worst.0 = worst.0.max((d.weight - all[h]).abs());
                for c in 0..4 {
                    for k in 0..3 {
                        worst.1 = worst.1.max((d.grad[3 * c + k] - dw[h][c][k]).abs());
                    }
                }
            }
        }
        eprintln!("value {:.2e}, gradient {:.2e}", worst.0, worst.1);
        assert!(worst.0 < 1e-14 && worst.1 < 1e-12, "{worst:?}");
    }

    /// The Hessian against a Richardson central difference (h = 1e-3, 5e-4)
    /// of the INDEPENDENT first-derivative routine `becke_weights_and_grad`,
    /// point fixed. Measured max 3.9e-12 over 35 points × 4 homes (max |w''|
    /// 2.3); bar 1e-10. Mutants (made by hand, each run against this test):
    /// `s_μ μ_xy` dropped 1.1; the sign of `2 P_h T'T'ᵀ/T³` flipped 0.48; the
    /// `−s's'ᵀ/s²` log term dropped 3.4; the `(N_x R_y + N_y R_x)/R²` term of
    /// `μ_xy` dropped 0.83.
    #[test]
    fn hessian_matches_difference_of_the_analytic_gradient() {
        let mol = mol4();
        let m = 12;
        let grad_at = |mol: &Molecule, r: [f64; 3], h: usize| -> Vec<f64> {
            let (_, dw) = becke_weights_and_grad(mol, r);
            (0..m).map(|i| dw[h][i / 3][i % 3]).collect()
        };
        let mut worst = 0.0f64;
        let mut largest = 0.0f64;
        for r in points() {
            for h in 0..4 {
                let an = becke_home_weight_hess(&mol, r, h);
                for c in 0..m {
                    let cd = |s: f64| -> Vec<f64> {
                        let p = grad_at(&displaced(&mol, c, s), r, h);
                        let q = grad_at(&displaced(&mol, c, -s), r, h);
                        p.iter().zip(&q).map(|(a, b)| (a - b) / (2.0 * s)).collect()
                    };
                    let (c1, c2) = (cd(1e-3), cd(5e-4));
                    for i in 0..m {
                        let fd = (4.0 * c2[i] - c1[i]) / 3.0;
                        worst = worst.max((an.hess[i * m + c] - fd).abs());
                        largest = largest.max(an.hess[i * m + c].abs());
                    }
                }
            }
        }
        eprintln!(
            "Becke weight Hessian vs FD of the gradient: {worst:.2e} (max |w''| {largest:.2e})"
        );
        assert!(worst < 1e-10, "{worst:.3e}");
        assert!(
            largest > 1e-2,
            "the points must exercise the weight Hessian"
        );
    }

    /// SSF partition: the table's weight is `partition_weight_over(Ssf, ..)`
    /// over the molecule's atoms, and the weights sum to one at every point.
    #[test]
    fn ssf_table_weight_is_the_neighbour_list_kernel() {
        use crate::becke::{partition_weight_over, NeighbourAtom};
        let mol = mol4();
        let list: Vec<NeighbourAtom> = mol
            .atoms
            .iter()
            .map(|a| NeighbourAtom {
                xyz: [a.x, a.y, a.zpos],
                z: a.z,
            })
            .collect();
        let table = BeckeTable::new_with(&mol, PartitionScheme::Ssf);
        let mut sc = table.scratch();
        let mut zeros = 0;
        for r in points() {
            let mut sum = 0.0;
            for h in 0..mol.atoms.len() {
                let w = table.weight(r, h, &mut sc);
                let want = partition_weight_over(PartitionScheme::Ssf, &list, h, r);
                assert!((w - want).abs() < 1e-14, "{r:?} {h}: {w} vs {want}");
                zeros += usize::from(w == 0.0);
                sum += w;
            }
            assert!((sum - 1.0).abs() < 1e-14, "{r:?}: {sum}");
        }
        assert!(zeros > 0, "SSF must give exactly-zero weights somewhere");
    }

    /// SSF partition: the analytic weight gradient (`BeckeTable::home_weight_grad`
    /// through [`HomeWeightTable::grad`]) is the central difference of the
    /// weight, and the Hessian ([`HomeWeightTable::derivs`]) is the central
    /// difference of that gradient (Richardson, steps 1e-3 and 5e-4 Bohr).
    /// Measured: gradient 1.0e-12, Hessian 5.8e-12 (max |w''| 2.3).
    /// Mutant: the sign of `g''` in `ssf_smoothing_derivs` flipped misses the
    /// Hessian by 4.9.
    #[test]
    fn ssf_gradient_and_hessian_match_finite_differences() {
        let mol = mol4();
        let n = mol.atoms.len();
        let m = 3 * n;
        let weight = |mol: &Molecule, r: [f64; 3], h: usize| {
            let t = BeckeTable::new_with(mol, PartitionScheme::Ssf);
            let mut sc = t.scratch();
            t.weight(r, h, &mut sc)
        };
        let grad = |mol: &Molecule, r: [f64; 3], h: usize| -> Vec<f64> {
            let t = HomeWeightTable::new_with(mol, PartitionScheme::Ssf);
            let mut sc = t.scratch();
            t.grad(r, h, &mut sc).iter().flatten().copied().collect()
        };
        let rich = |f: &dyn Fn(f64) -> Vec<f64>| -> Vec<f64> {
            let (p1, m1, p2, m2) = (f(1e-3), f(-1e-3), f(5e-4), f(-5e-4));
            (0..p1.len())
                .map(|i| (4.0 * (p2[i] - m2[i]) / 1e-3 - (p1[i] - m1[i]) / 2e-3) / 3.0)
                .collect()
        };
        let (mut worst_g, mut worst_h, mut largest_h) = (0.0f64, 0.0f64, 0.0f64);
        let table = HomeWeightTable::new_with(&mol, PartitionScheme::Ssf);
        let mut sc = table.scratch();
        for r in points() {
            for h in 0..n {
                let d = table.derivs(r, h, &mut sc);
                let (an_g, an_h) = (d.grad.to_vec(), d.hess.to_vec());
                let g_table = grad(&mol, r, h);
                for c in 0..m {
                    let fd = rich(&|s| vec![weight(&displaced(&mol, c, s), r, h)])[0];
                    worst_g = worst_g.max((g_table[c] - fd).abs());
                    worst_g = worst_g.max((an_g[c] - fd).abs());
                    let fdh = rich(&|s| grad(&displaced(&mol, c, s), r, h));
                    for i in 0..m {
                        worst_h = worst_h.max((an_h[i * m + c] - fdh[i]).abs());
                        largest_h = largest_h.max(an_h[i * m + c].abs());
                    }
                }
            }
        }
        eprintln!("SSF weight gradient vs FD {worst_g:.2e}; Hessian vs FD {worst_h:.2e} (max |w''| {largest_h:.2e})");
        assert!(worst_g < 1e-10, "gradient {worst_g:.3e}");
        assert!(worst_h < 1e-9, "Hessian {worst_h:.3e}");
        assert!(largest_h > 1e-2, "the points must exercise the SSF Hessian");
    }

    /// SSF: [`HomeWeightTable::derivs`] equals the reference
    /// [`home_weight_hess_screened_with`] bit for bit.
    #[test]
    fn ssf_table_derivs_are_the_reference() {
        let mol = mol4();
        let table = HomeWeightTable::new_with(&mol, PartitionScheme::Ssf);
        let mut sc = table.scratch();
        for r in points() {
            for h in 0..mol.atoms.len() {
                let want =
                    home_weight_hess_screened_with(&mol, r, h, CELL_SCREEN, PartitionScheme::Ssf);
                let got = table.derivs(r, h, &mut sc);
                assert_eq!(got.weight.to_bits(), want.weight.to_bits());
                assert!(got
                    .grad
                    .iter()
                    .zip(&want.grad)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(got
                    .hess
                    .iter()
                    .zip(&want.hess)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    /// The Hessian is symmetric.
    #[test]
    fn hessian_is_symmetric() {
        let mol = mol4();
        for r in points() {
            let d = becke_home_weight_hess(&mol, r, 2);
            for i in 0..12 {
                for j in 0..12 {
                    assert!((d.hess[i * 12 + j] - d.hess[j * 12 + i]).abs() < 1e-12);
                }
            }
        }
    }

    /// The cell screen changes nothing measurable (it drops only cells below
    /// `1e-24 T`): screened vs unscreened over the test points.
    #[test]
    fn cell_screen_is_inert() {
        let mol = mol4();
        let mut worst = 0.0f64;
        for r in points() {
            for h in 0..4 {
                let a = becke_home_weight_hess(&mol, r, h);
                let b = becke_home_weight_hess_screened(&mol, r, h, 0.0);
                for (x, y) in a.hess.iter().zip(&b.hess) {
                    worst = worst.max((x - y).abs());
                }
            }
        }
        assert!(worst < 1e-14, "{worst:.3e}");
    }
    /// The table kernel returns the reference's bits: weight, gradient and
    /// Hessian of `becke_home_weight_hess`, and `becke_weights_and_grad`'s home
    /// row, on an alkane (most cells screened), a compact water cluster, and a
    /// four-element molecule with Bragg-Slater size adjustments at the clamp.
    /// The reach covers a nucleus, the grid's radial range, and points past
    /// the exact-zero domain (`1e11`, where the table runs every factor). The
    /// row screen must really skip rows (`kept < n`) and keep some, and the
    /// home cell must be screened at some points.
    /// Mutants (run by hand, each fails this test): the kept-row `lh` reset
    /// dropped (stale `L''` leaks into the next cell); the screen weakened to
    /// `p == 0.0` (the cells under `CELL_SCREEN · T` gain derivatives); the
    /// gradient arm asked for the wrong home; `radial(r, R_X)` formed for the
    /// wrong atom.
    #[test]
    fn table_derivs_are_becke_home_weight_hess_bit_for_bit() {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/molecules");
        let alkane = Molecule::load_xyz(root.join("alkane_12.xyz").to_str().unwrap()).unwrap();
        let hetero = Molecule::parse_xyz(
            "6\nmixed\nO 0.01 -0.02 0.12\nH 0.03 0.77 -0.46\nLi -0.02 -1.74 -0.49\nBr 2.4 0.3 0.8\nF -1.9 1.2 0.3\nH 0.5 2.1 1.7\n",
            0,
            2,
        )
        .unwrap();
        let reach = [0.0, 0.05, 0.4, 1.3, 3.0, 7.0, 15.0, 1e4, 1e11];
        for (name, mol) in [
            ("alkane", alkane),
            (
                "cluster",
                crate::becke::partition_over_tests::water_cluster(2, 2, 2),
            ),
            ("hetero", hetero),
        ] {
            let n = mol.atoms.len();
            let m = 3 * n;
            let table = HomeWeightTable::new(&mol);
            let mut s = table.scratch();
            let (pts, _) = ferric_quadrature::lebedev::lebedev(14);
            let (mut kept, mut rows, mut home_screened, mut checked) = (0, 0, 0, 0);
            for (home, at) in mol.atoms.iter().enumerate() {
                for (ir, &rr) in reach.iter().enumerate() {
                    for (ip, p) in pts.iter().enumerate() {
                        let q = [at.x + rr * p[0], at.y + rr * p[1], at.zpos + rr * p[2]];
                        let h = if ip % 2 == 0 {
                            home
                        } else {
                            (home + 5 * ip + ir) % n
                        };
                        let want = becke_home_weight_hess(&mol, q, h);
                        let got = table.derivs(q, h, &mut s);
                        assert_eq!(
                            got.weight.to_bits(),
                            want.weight.to_bits(),
                            "{name} w at {q:?}"
                        );
                        for i in 0..m {
                            assert_eq!(
                                got.grad[i].to_bits(),
                                want.grad[i].to_bits(),
                                "{name} g{i} at {q:?}"
                            );
                        }
                        for i in 0..m * m {
                            assert_eq!(
                                got.hess[i].to_bits(),
                                want.hess[i].to_bits(),
                                "{name} h{i} at {q:?} home {h}"
                            );
                        }
                        kept += s.kept;
                        rows += n;
                        if s.cells.cells()[h] <= CELL_SCREEN * s.cells.cells().iter().sum::<f64>() {
                            home_screened += 1;
                        }
                        if ip % 3 == 0 {
                            let (_, dw) = becke_weights_and_grad(&mol, q);
                            let g = table.grad(q, h, &mut s);
                            for c in 0..n {
                                for k in 0..3 {
                                    assert_eq!(
                                        g[c][k].to_bits(),
                                        dw[h][c][k].to_bits(),
                                        "{name} dw at {q:?}"
                                    );
                                }
                            }
                        }
                        checked += 1;
                    }
                }
            }
            eprintln!("{name}: {checked} points, rows kept {kept} of {rows}, home screened at {home_screened}");
            assert!(
                kept > 0 && kept < rows,
                "{name}: the row screen must skip and keep rows"
            );
            assert!(home_screened > 0, "{name}: no point screens its home cell");
        }
    }
}
