//! Row-ordered contractions of the k-point XC derivatives, shared by the
//! closed-shell ([`crate::kxcgrad`], [`crate::kxcstress`]) and open-shell
//! ([`crate::kuxcgrad`], [`crate::kuxcstress`]) forces and stresses.
//!
//! Every AO plane is stored `(.., μ, g)`, so a point's `μ` sum strides over
//! the plane. The passes here sweep `μ` outside and the points of the chunk
//! inside, on slices, with one partial sum per point. Each point's `μ` sum
//! still runs ascending from zero and the points are added in ascending order,
//! so the sums do not depend on the thread count and are those of the
//! point-by-point formula, term by term.

use crate::dft::{BlochAoHess, BlochAoStrain};
use crate::kdft::{accumulate_re_column_dots, conj};
use crate::stress::Mat3;
use ferric_dft::density_on_grid::DensityGrid;
use ferric_dft::vxc::{above_density_floor, ClosedKernel};
use ndarray::{s, Array2, Array3, Array4, ArrayView2, Axis};
use num_complex::Complex64 as C64;
use std::ops::{AddAssign, Mul};

/// One density's gated kernel vectors on a chunk: `v_ρ`, the GGA vector `c_i`
/// and `v_τ` (zeros where the functional has no such term).
pub(crate) struct SpinKernel {
    pub(crate) vr: Vec<f64>,
    pub(crate) c: Array2<f64>,
    pub(crate) vt: Vec<f64>,
}

/// The closed-shell kernel vectors `v_ρ`, `c = 2 v_σ ∇ρ`, `v_τ`, zeroed where
/// `ρ` is at or below the functional's `DensityFloor` (the energy's gate).
pub(crate) fn closed_kernel_vectors(
    dens: &DensityGrid,
    kern: &ClosedKernel,
    gga: bool,
    mgga: bool,
) -> SpinKernel {
    let np = dens.rho.len();
    let live = |g: usize| above_density_floor(dens.rho[g], kern.floor);
    let gated = |on: bool, g: usize, x: f64| if on && live(g) { x } else { 0.0 };
    SpinKernel {
        vr: (0..np).map(|g| gated(true, g, kern.vrho[g])).collect(),
        c: Array2::from_shape_fn((3, np), |(i, g)| {
            gated(gga, g, 2.0 * kern.vsigma[g] * dens.grad[(i, g)])
        }),
        vt: (0..np).map(|g| gated(mgga, g, kern.vtau[g])).collect(),
    }
}

/// Adds `f · s · x[i]` to column `g` of the rows `first + i` of `planes`, a
/// contiguous stack of rows of length `np`.
#[inline]
pub(crate) fn add_to_column<T>(
    planes: &mut [T],
    np: usize,
    (first, g): (usize, usize),
    f: T,
    s: f64,
    x: &[f64],
) where
    T: Copy + AddAssign + Mul<f64, Output = T>,
{
    for (row, v) in planes[first * np..].chunks_exact_mut(np).zip(x) {
        row[g] += f * (v * s);
    }
}

/// `P = D φ*` and, if `gradients`, `M_i = D (∂_iφ)*` of one k-point.
struct ContractedAos {
    p: Array2<C64>,
    md: Option<[Array2<C64>; 3]>,
}

impl ContractedAos {
    fn new(d: &Array2<C64>, chi: &Array2<C64>, dchi: &Array3<C64>, gradients: bool) -> Self {
        Self {
            p: d.dot(&conj(chi)),
            md: gradients.then(|| {
                std::array::from_fn(|i| d.dot(&conj(&dchi.index_axis(Axis(0), i).to_owned())))
            }),
        }
    }
}

/// Switches of the strain contraction (production values unless a mutant).
pub(crate) struct StrainOpts {
    /// The GGA terms `c_i d∇_iρ/dε`.
    pub(crate) use_gga: bool,
    /// The first-moment part `m1 md` of the GGA term.
    pub(crate) moment: bool,
    /// The Hessian-moment part `m2 p` of the GGA term.
    pub(crate) hessian: bool,
    /// The meta-GGA term `v_τ dτ/dε`.
    pub(crate) tau_term: bool,
    /// The tau term with its strain indices exchanged (a test defect).
    pub(crate) tau_transpose: bool,
    pub(crate) pref: f64,
    pub(crate) tau_pref: f64,
    pub(crate) kscale: f64,
}

/// `q_μ(g) = v_ρ p_μ + Σ_i c_i md^i_μ`, what the first moment contracts with.
fn first_moment_factor(aos: &ContractedAos, sk: &SpinKernel, gradients: bool) -> Array2<C64> {
    let mut q = aos.p.clone();
    for mut row in q.rows_mut() {
        for (z, v) in row.iter_mut().zip(&sk.vr) {
            *z *= *v;
        }
    }
    if let (Some(md), true) = (aos.md.as_ref(), gradients) {
        for (m, c) in md.iter().zip(sk.c.rows()) {
            for (mut row, src) in q.rows_mut().into_iter().zip(m.rows()) {
                for ((z, x), c) in row.iter_mut().zip(src).zip(c) {
                    *z += *x * *c;
                }
            }
        }
    }
    q
}

/// The `(nbf, np)` plane `[i, j]` of a `(n_i, n_j, nbf, np)` moment.
fn plane(m: &Array4<C64>, i: usize, j: usize) -> ArrayView2<'_, C64> {
    m.slice(s![i, j, .., ..])
}

/// The AO strain term of one density,
///
/// ```text
/// ao[a,b] += Σ_g w_g Σ_k { pref Re Σ_μ [ m1[a,b]_μ q_μ + Σ_i c_i m2[3i+a,b]_μ p_μ ]
///                        + tau_pref v_τ Re Σ_{μ,i} m2[3i+a,b]_μ md^i_μ } · kscale
/// ```
///
/// (module docs of [`crate::kxcstress`], items 2 and 3; the `½` of `τ` cancels
/// the `μ↔ν` doubling, so `tau_pref = pref/2`).
pub(crate) fn ao_strain_pass(
    dm: &[Array2<C64>],
    sk: &SpinKernel,
    fb: &BlochAoStrain,
    w: &[f64],
    o: &StrainOpts,
    ao: &mut Mat3,
) {
    let np = w.len();
    let mut t = vec![0.0; np];
    let mut part = vec![0.0; np];
    let wg: Vec<f64> = w.iter().map(|w| o.pref * w * o.kscale).collect();
    let wt: Vec<f64> = w
        .iter()
        .zip(&sk.vt)
        .map(|(w, v)| o.tau_pref * w * o.kscale * v)
        .collect();
    for (k, dk) in dm.iter().enumerate() {
        let aos = ContractedAos::new(dk, &fb.chi[k], &fb.dchi[k], o.use_gga || o.tau_term);
        let q = first_moment_factor(&aos, sk, o.use_gga && o.moment);
        for a in 0..3 {
            for b in 0..3 {
                t.fill(0.0);
                accumulate_re_column_dots(&mut t, plane(&fb.m1[k], a, b), q.view());
                if o.use_gga && o.hessian {
                    for (i, c) in sk.c.rows().into_iter().enumerate() {
                        part.fill(0.0);
                        let m2 = plane(&fb.m2[k], 3 * i + a, b);
                        accumulate_re_column_dots(&mut part, m2, aos.p.view());
                        for ((t, h), c) in t.iter_mut().zip(&part).zip(c) {
                            *t += h * c;
                        }
                    }
                }
                // The tau sum of each point, zero without a tau term.
                part.fill(0.0);
                if let (Some(md), true) = (aos.md.as_ref(), o.tau_term) {
                    let (a, b) = if o.tau_transpose { (b, a) } else { (a, b) };
                    for (i, m) in md.iter().enumerate() {
                        let m2 = plane(&fb.m2[k], 3 * i + a, b);
                        accumulate_re_column_dots(&mut part, m2, m.view());
                    }
                }
                for (((t, tt), wg), wt) in t.iter().zip(&part).zip(&wg).zip(&wt) {
                    ao[a][b] += wg * t;
                    ao[a][b] += wt * tt;
                }
            }
        }
    }
}

/// Switches of the force contraction (production values unless a mutant).
pub(crate) struct ForceOpts {
    pub(crate) use_gga: bool,
    pub(crate) tau_term: bool,
    pub(crate) hessian: bool,
    pub(crate) pref: f64,
    pub(crate) tau_pref: f64,
    pub(crate) kscale: f64,
}

/// The per-point AO-motion force `a[A, j, g]` of one chunk.
pub(crate) struct PointForce<'a> {
    /// Atom of every AO.
    pub(crate) aoat: &'a [usize],
    /// `(natoms, 3, np)`.
    pub(crate) total: Array3<f64>,
    /// The tau part of `total` alone, kept only for the test defect that drops
    /// it from the point motion.
    pub(crate) tau: Option<Array3<f64>>,
}

impl<'a> PointForce<'a> {
    pub(crate) fn zeros(aoat: &'a [usize], natoms: usize, np: usize, keep_tau: bool) -> Self {
        let z = || Array3::zeros((natoms, 3, np));
        Self {
            aoat,
            total: z(),
            tau: keep_tau.then(z),
        }
    }
}

/// Row `[i, μ, ..]` of a `(n_i, nbf, np)` array.
fn row3<T>(a: &Array3<T>, i: usize, mu: usize) -> &[T] {
    let (_, nbf, np) = a.dim();
    &a.as_slice().expect("standard layout")[(i * nbf + mu) * np..][..np]
}

/// Row `[i, j, μ, ..]` of a `(n_i, n_j, nbf, np)` array.
fn row4<T>(a: &Array4<T>, i: usize, j: usize, mu: usize) -> &[T] {
    let (_, nj, nbf, np) = a.dim();
    &a.as_slice().expect("standard layout")[((i * nj + j) * nbf + mu) * np..][..np]
}

/// `out[g] += f[g] · t[g]`.
fn add_scaled(out: &mut Array3<f64>, (at, j): (usize, usize), f: &[f64], t: &[f64]) {
    let (_, _, np) = out.dim();
    let row = &mut out.as_slice_mut().expect("standard layout")[(at * 3 + j) * np..][..np];
    for ((o, f), t) in row.iter_mut().zip(f).zip(t) {
        *o += f * t;
    }
}

/// `Re(x y)`.
#[inline]
fn re_mul(x: C64, y: C64) -> f64 {
    x.re * y.re - x.im * y.im
}

/// The AO-motion force of one density,
///
/// ```text
/// a[A,j,g] += w_g Σ_k kscale Σ_{μ∈A} { pref Re [ v_ρ ∂_jφ_μ p_μ + Σ_i c_i (∂_jφ_μ md^i_μ + ∂_j∂_iφ_μ p_μ) ]
///                                    + tau_pref v_τ Re Σ_i ∂_j∂_iφ_μ md^i_μ }
/// ```
///
/// (module docs of [`crate::kxcgrad`], X1 and the tau term).
pub(crate) fn ao_force_pass(
    dm: &[Array2<C64>],
    sk: &SpinKernel,
    fb: &BlochAoHess,
    w: &[f64],
    o: &ForceOpts,
    out: &mut PointForce<'_>,
) {
    let np = w.len();
    let nbf = dm[0].nrows();
    let mut t = vec![0.0; np];
    let wg: Vec<f64> = w.iter().map(|w| o.pref * w * o.kscale).collect();
    let wt: Vec<f64> = w
        .iter()
        .zip(&sk.vt)
        .map(|(w, v)| o.tau_pref * w * o.kscale * v)
        .collect();
    let c = sk.c.as_slice().expect("standard layout");
    for (k, dk) in dm.iter().enumerate() {
        let aos = ContractedAos::new(dk, &fb.chi[k], &fb.dchi[k], o.use_gga || o.tau_term);
        let p = aos.p.as_standard_layout();
        let md = aos
            .md
            .as_ref()
            .map(|m| m.each_ref().map(|m| m.as_standard_layout()));
        for mu in 0..nbf {
            let at = out.aoat[mu];
            let pm = &p.as_slice().expect("standard layout")[mu * np..][..np];
            let md_mu = md.as_ref().map(|m| {
                m.each_ref()
                    .map(|m| &m.as_slice().expect("standard layout")[mu * np..][..np])
            });
            for j in 0..3 {
                let dj = row3(&fb.dchi[k], j, mu);
                for g in 0..np {
                    t[g] = re_mul(dj[g], pm[g]) * sk.vr[g];
                }
                if let (Some(md), true) = (md_mu, o.use_gga) {
                    for (i, mi) in md.into_iter().enumerate() {
                        let ci = &c[i * np..][..np];
                        if o.hessian {
                            let dd = row4(&fb.ddchi[k], j, i, mu);
                            for g in 0..np {
                                t[g] += (re_mul(dj[g], mi[g]) + re_mul(dd[g], pm[g])) * ci[g];
                            }
                        } else {
                            for g in 0..np {
                                t[g] += re_mul(dj[g], mi[g]) * ci[g];
                            }
                        }
                    }
                }
                add_scaled(&mut out.total, (at, j), &wg, &t);
                if let (Some(md), true) = (md_mu, o.tau_term) {
                    t.fill(0.0);
                    for (i, mi) in md.into_iter().enumerate() {
                        let dd = row4(&fb.ddchi[k], j, i, mu);
                        for g in 0..np {
                            t[g] += re_mul(dd[g], mi[g]);
                        }
                    }
                    add_scaled(&mut out.total, (at, j), &wt, &t);
                    if let Some(tau) = out.tau.as_mut() {
                        add_scaled(tau, (at, j), &wt, &t);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Ledger;
    use crate::dft::{BlochPhase, LatticeAoHess};
    use crate::lattice::Cell;
    use ferric_core::basis::{BasisSet, Shell};
    use ferric_core::mol::{Atom, Molecule};
    use ferric_dft::grid::GridPoint;
    use std::collections::HashMap;

    const KPTS: [[f64; 3]; 2] = [[0.0; 3], [0.31, -0.12, 0.47]];

    /// Two atoms with s and p shells in a triclinic cell.
    fn system() -> (Cell, BasisSet) {
        let atom = |position: [f64; 3]| Atom {
            symbol: "H".into(),
            z: 1,
            x: position[0],
            y: position[1],
            zpos: position[2],
            ghost: false,
            n_core_ecp: 0,
        };
        let mol = Molecule {
            atoms: vec![atom([0.1, 0.2, -0.1]), atom([1.3, 0.4, 0.8])],
            charge: 0,
            multiplicity: 1,
        };
        let cell = Cell::new(mol, [[4.0, 0.0, 0.0], [0.7, 4.3, 0.0], [0.3, -0.4, 3.9]]).unwrap();
        let shell = |l: i32, e: f64| Shell {
            l,
            pure: false,
            exponents: vec![e],
            coefficients: vec![1.0],
        };
        let bs = BasisSet {
            name: "xc-contract-sp".into(),
            shells: HashMap::from([(1, vec![shell(0, 0.6), shell(1, 0.8)])]),
            ecps: HashMap::new(),
        };
        (cell, bs)
    }

    fn points(n: usize) -> Vec<GridPoint> {
        (0..n)
            .map(|i| {
                let x = i as f64;
                GridPoint {
                    xyz: [0.37 * x - 0.5, 0.9 * (x * 1.3).sin(), 0.21 * x],
                    weight: 0.1 + 0.03 * x,
                    home_atom: i % 2,
                }
            })
            .collect()
    }

    /// Hermitian `D(k)`, gated-looking kernel vectors, one zero point.
    fn density(nbf: usize) -> Vec<Array2<C64>> {
        (0..KPTS.len())
            .map(|k| {
                let h = Array2::from_shape_fn((nbf, nbf), |(m, n)| {
                    let x = (1 + m + 3 * n + 7 * k) as f64;
                    C64::new((1.7 * x).sin(), (0.9 * x).cos())
                });
                &h + &h.t().mapv(|z| z.conj())
            })
            .collect()
    }

    fn kernel(np: usize) -> SpinKernel {
        let f = |g: usize, a: f64| {
            if g == 2 {
                0.0
            } else {
                (a * (g + 1) as f64).sin()
            }
        };
        SpinKernel {
            vr: (0..np).map(|g| f(g, 0.7)).collect(),
            c: Array2::from_shape_fn((3, np), |(i, g)| f(g, 1.1 + i as f64)),
            vt: (0..np).map(|g| f(g, 0.3)).collect(),
        }
    }

    /// `Σ_ν D_μν x_ν*` of point `g`, element by element.
    fn dx(d: &Array2<C64>, x: ArrayView2<'_, C64>, mu: usize, g: usize) -> C64 {
        (0..d.ncols())
            .map(|nu| d[(mu, nu)] * x[(nu, g)].conj())
            .sum()
    }

    /// Chunk values are those of the points evaluated one at a time, for every
    /// plane of all four evaluators: a row, plane or column written to the
    /// wrong place, or an image shell lost or counted twice, shows here.
    #[test]
    fn a_chunk_holds_the_values_of_its_points() {
        let (cell, bs) = system();
        let pts = points(9);
        let xyz: Vec<[f64; 3]> = pts.iter().map(|p| p.xyz).collect();
        let anchors: Vec<[f64; 3]> = pts.iter().map(|p| cell.positions()[p.home_atom]).collect();
        let ev = LatticeAoHess::new(&cell, &bs, &pts, 1e-10, &Ledger::new(1 << 30)).unwrap();
        let last = |x: &ndarray::ArrayViewD<'_, C64>, g: usize| {
            x.index_axis(Axis(x.ndim() - 1), g).to_owned()
        };
        let same = |what: &str,
                    all: ndarray::ArrayViewD<'_, C64>,
                    one: ndarray::ArrayViewD<'_, C64>,
                    g: usize| {
            let (x, y) = (last(&all, g), last(&one, 0));
            assert!(y.iter().any(|z| z.norm() > 1e-3), "{what}: empty check");
            let d = (&x - &y).iter().map(|z| z.norm()).fold(0.0, f64::max);
            assert!(d < 1e-14, "{what}, point {g}: {d:e}");
        };
        let cx = |x: ndarray::ArrayViewD<'_, f64>| x.mapv(|v| C64::new(v, 0.0));
        let ph = BlochPhase::True;
        let h = ev.eval_bloch(&xyz, &KPTS, ph, true).unwrap();
        let s = ev
            .eval_bloch_strain(&xyz, &anchors, &KPTS, ph, true)
            .unwrap();
        let (r0, r1, r2) = ev.eval(&xyz).unwrap();
        let m = ev.eval_strain(&xyz, &anchors, true).unwrap();
        for g in 0..xyz.len() {
            let (x1, a1) = (&xyz[g..=g], &anchors[g..=g]);
            let h1 = ev.eval_bloch(x1, &KPTS, ph, true).unwrap();
            let s1 = ev.eval_bloch_strain(x1, a1, &KPTS, ph, true).unwrap();
            for k in 0..KPTS.len() {
                same(
                    "chi",
                    h.chi[k].view().into_dyn(),
                    h1.chi[k].view().into_dyn(),
                    g,
                );
                same(
                    "dchi",
                    h.dchi[k].view().into_dyn(),
                    h1.dchi[k].view().into_dyn(),
                    g,
                );
                same(
                    "ddchi",
                    h.ddchi[k].view().into_dyn(),
                    h1.ddchi[k].view().into_dyn(),
                    g,
                );
                // The strain evaluator's values and gradients are the force's.
                same(
                    "strain chi",
                    s.chi[k].view().into_dyn(),
                    h1.chi[k].view().into_dyn(),
                    g,
                );
                same(
                    "strain dchi",
                    s.dchi[k].view().into_dyn(),
                    h1.dchi[k].view().into_dyn(),
                    g,
                );
                same(
                    "m1",
                    s.m1[k].view().into_dyn(),
                    s1.m1[k].view().into_dyn(),
                    g,
                );
                same(
                    "m2",
                    s.m2[k].view().into_dyn(),
                    s1.m2[k].view().into_dyn(),
                    g,
                );
            }
            // k = 0 has phase 1: the real evaluators are the Gamma values.
            let real = [
                (
                    "real chi",
                    cx(r0.view().into_dyn()),
                    h1.chi[0].view().into_dyn(),
                ),
                (
                    "real dchi",
                    cx(r1.view().into_dyn()),
                    h1.dchi[0].view().into_dyn(),
                ),
                (
                    "real ddchi",
                    cx(r2.view().into_dyn()),
                    h1.ddchi[0].view().into_dyn(),
                ),
                (
                    "real m1",
                    cx(m.m1.view().into_dyn()),
                    s1.m1[0].view().into_dyn(),
                ),
                (
                    "real m2",
                    cx(m.m2.as_ref().unwrap().view().into_dyn()),
                    s1.m2[0].view().into_dyn(),
                ),
            ];
            for (what, all, one) in real {
                same(what, all.view(), one, g);
            }
        }
    }

    /// The strain pass is its formula, written out element by element; every
    /// switch removes what it names.
    #[test]
    fn strain_pass_is_its_formula() {
        let (cell, bs) = system();
        let pts = points(7);
        let xyz: Vec<[f64; 3]> = pts.iter().map(|p| p.xyz).collect();
        let w: Vec<f64> = pts.iter().map(|p| p.weight).collect();
        let anchors: Vec<[f64; 3]> = pts.iter().map(|p| cell.positions()[p.home_atom]).collect();
        let ev = LatticeAoHess::new(&cell, &bs, &pts, 1e-10, &Ledger::new(1 << 30)).unwrap();
        let fb = ev
            .eval_bloch_strain(&xyz, &anchors, &KPTS, BlochPhase::True, true)
            .unwrap();
        let (nbf, np) = fb.chi[0].dim();
        let (dm, sk) = (density(nbf), kernel(np));
        for bits in 0..32_u32 {
            let on = |b: u32| (bits >> b) & 1 == 1;
            let o = StrainOpts {
                use_gga: on(0),
                moment: on(1),
                hessian: on(2),
                tau_term: on(3),
                tau_transpose: on(4),
                pref: 2.0,
                tau_pref: 1.0,
                kscale: 0.5,
            };
            let mut got = [[0.0; 3]; 3];
            ao_strain_pass(&dm, &sk, &fb, &w, &o, &mut got);
            for a in 0..3 {
                for b in 0..3 {
                    let (mut want, mut size) = (0.0, 0.0);
                    let mut add = |x: f64| {
                        want += x;
                        size += x.abs();
                    };
                    for k in 0..KPTS.len() {
                        for g in 0..np {
                            for mu in 0..nbf {
                                let p = dx(&dm[k], fb.chi[k].view(), mu, g);
                                let f = o.pref * o.kscale * w[g];
                                add(f * sk.vr[g] * (fb.m1[k][(a, b, mu, g)] * p).re);
                                for i in 0..3 {
                                    let md = dx(&dm[k], fb.dchi[k].index_axis(Axis(0), i), mu, g);
                                    let c = f * sk.c[(i, g)];
                                    if o.use_gga && o.moment {
                                        add(c * (fb.m1[k][(a, b, mu, g)] * md).re);
                                    }
                                    if o.use_gga && o.hessian {
                                        add(c * (fb.m2[k][(3 * i + a, b, mu, g)] * p).re);
                                    }
                                    if o.tau_term {
                                        let (x, y) = if o.tau_transpose { (b, a) } else { (a, b) };
                                        let ft = o.tau_pref * o.kscale * w[g] * sk.vt[g];
                                        add(ft * (fb.m2[k][(3 * i + x, y, mu, g)] * md).re);
                                    }
                                }
                            }
                        }
                    }
                    let d = (got[a][b] - want).abs();
                    assert!(size > 1e-3, "empty check");
                    assert!(
                        d < 1e-13 * size,
                        "switches {bits:05b} [{a}{b}]: {d:e} of {size:e}"
                    );
                }
            }
        }
    }

    /// The force pass is its formula, written out element by element, and the
    /// separate tau array is exactly the tau part.
    #[test]
    fn force_pass_is_its_formula() {
        let (cell, bs) = system();
        let pts = points(7);
        let xyz: Vec<[f64; 3]> = pts.iter().map(|p| p.xyz).collect();
        let w: Vec<f64> = pts.iter().map(|p| p.weight).collect();
        let ev = LatticeAoHess::new(&cell, &bs, &pts, 1e-10, &Ledger::new(1 << 30)).unwrap();
        let fb = ev.eval_bloch(&xyz, &KPTS, BlochPhase::True, true).unwrap();
        let (nbf, np) = fb.chi[0].dim();
        let aoat: Vec<usize> = (0..nbf).map(|mu| usize::from(mu >= nbf / 2)).collect();
        let (dm, sk) = (density(nbf), kernel(np));
        for bits in 0..8_u32 {
            let on = |b: u32| (bits >> b) & 1 == 1;
            let o = ForceOpts {
                use_gga: on(0),
                hessian: on(1),
                tau_term: on(2),
                pref: -2.0,
                tau_pref: -1.0,
                kscale: 0.5,
            };
            let mut got = PointForce::zeros(&aoat, 2, np, true);
            ao_force_pass(&dm, &sk, &fb, &w, &o, &mut got);
            let tau = got.tau.as_ref().unwrap();
            assert_eq!(tau.iter().any(|x| *x != 0.0), o.tau_term);
            for (at, j, g) in ndarray::indices((2, 3, np)) {
                let (mut want, mut want_tau, mut size) = (0.0, 0.0, 0.0);
                for k in 0..KPTS.len() {
                    for mu in (0..nbf).filter(|mu| aoat[*mu] == at) {
                        let p = dx(&dm[k], fb.chi[k].view(), mu, g);
                        let dj = fb.dchi[k][(j, mu, g)];
                        let f = o.pref * o.kscale * w[g];
                        let mut add = |x: f64| {
                            want += x;
                            size += x.abs();
                        };
                        add(f * sk.vr[g] * (dj * p).re);
                        for i in 0..3 {
                            let md = dx(&dm[k], fb.dchi[k].index_axis(Axis(0), i), mu, g);
                            let dd = fb.ddchi[k][(j, i, mu, g)];
                            let c = f * sk.c[(i, g)];
                            if o.use_gga {
                                add(c * (dj * md).re);
                            }
                            if o.use_gga && o.hessian {
                                add(c * (dd * p).re);
                            }
                            if o.tau_term {
                                let x = o.tau_pref * o.kscale * w[g] * sk.vt[g] * (dd * md).re;
                                add(x);
                                want_tau += x;
                            }
                        }
                    }
                }
                let d = (got.total[(at, j, g)] - want).abs();
                let dt = (tau[(at, j, g)] - want_tau).abs();
                let bar = 1e-13 * size;
                assert!(
                    d <= bar && dt <= bar,
                    "switches {bits:03b} [{at}{j}{g}]: {d:e} {dt:e}"
                );
            }
        }
    }
}
