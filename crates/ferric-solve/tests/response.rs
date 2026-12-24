//! [`ferric_solve::response`]: the TDA solve against the dense `eigh` and
//! against the solver `ferric_core::davidson` had for it, and the Hermitian
//! Casida solve against the general one.

use ferric_core::davidson::{
    guess_indices, guess_vectors, resolve_space, stalled_error, unconverged_error, DavidsonOutcome,
    DavidsonSettings, POSITIVE_ROOT,
};
use ferric_core::FerricError;
use ferric_solve::casida::davidson_casida;
use ferric_solve::response::{davidson_casida_diagonal_amb, davidson_tda};
use ndarray::{s, Array1, Array2, Axis};
use ndarray_linalg::{Eigh, UPLO};

struct Xorshift64(u64);
impl Xorshift64 {
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }
}

const DIM: usize = 90;
const N_ROOTS: usize = 5;

/// A response-like problem: `D_k` spread over [0.3, 2.3] with a few
/// near-degenerate pairs, plus symmetric couplings of size `c`.
fn diag_and_coupling(seed: u64, c: f64) -> (Array1<f64>, Array2<f64>) {
    let mut rng = Xorshift64(seed);
    let d = Array1::from_shape_fn(DIM, |k| {
        0.3 + 2.0 * (k / 2) as f64 / DIM as f64 + 1e-3 * (k % 2) as f64
    });
    let mut e = Array2::<f64>::zeros((DIM, DIM));
    for i in 0..DIM {
        for j in i..DIM {
            let v = c * rng.next_f64();
            e[(i, j)] = v;
            e[(j, i)] = v;
        }
    }
    (d, e)
}

fn with_diag(d: &Array1<f64>, e: &Array2<f64>) -> Array2<f64> {
    let mut a = e.clone();
    for k in 0..d.len() {
        a[(k, k)] += d[k];
    }
    a
}

fn spectral_norm(m: &Array2<f64>) -> f64 {
    let (w, _) = m.eigh(UPLO::Lower).unwrap();
    w.iter().fold(0.0_f64, |x, &y| x.max(y.abs()))
}

/// Distance from `w[k]` to the nearest other eigenvalue.
fn gap(w: &Array1<f64>, k: usize) -> f64 {
    (0..w.len())
        .filter(|&j| j != k)
        .map(|j| (w[j] - w[k]).abs())
        .fold(f64::INFINITY, f64::min)
}

fn settings(max_space: Option<usize>) -> DavidsonSettings {
    DavidsonSettings {
        conv_tol: 1e-9,
        max_iter: 200,
        max_space,
    }
}

/// TDA roots and vectors equal the dense `eigh`, both with the subspace
/// allowed to reach `dim` and at the default (restarting) subspace size.
///
/// Bars (derived): a Ritz pair (θ, x) with residual r has an eigenvalue
/// within `‖r‖²/gap` (quadratic residual bound for a symmetric matrix)
/// and `sin∠(x, x_k) ≤ ‖r‖/gap` (Davis–Kahan); the dense reference is
/// backward stable, so it adds `dim·ε·‖A‖₂` to the eigenvalue and that
/// over the gap to the angle.
///
/// Mutation (applied and reverted, 2026-11-13): returning `θ − D` instead
/// of dividing the residual by it in the preconditioner stalls the
/// subspace (the "cannot grow" error). A single Gram–Schmidt pass passes
/// here and fails its namesake in `casida.rs` (Casida
/// does not converge in 200 iterations).
#[test]
fn tda_matches_dense_eigh() {
    let (d, e) = diag_and_coupling(0x9E3779B97F4A7C15, 0.02);
    let a = with_diag(&d, &e);
    let (w, v) = a.eigh(UPLO::Lower).unwrap();
    let floor = DIM as f64 * f64::EPSILON * spectral_norm(&a);
    for max_space in [Some(DIM), None] {
        let out = davidson_tda(|x| Ok(a.dot(x)), &d, N_ROOTS, &settings(max_space)).unwrap();
        assert_eq!(out.eigenvalues.len(), N_ROOTS);
        for k in 0..N_ROOTS {
            let r = out.residuals[k];
            assert!(r <= 1e-9, "root {k}: residual {r:e}");
            let g = gap(&w, k);
            let de = (out.eigenvalues[k] - w[k]).abs();
            assert!(
                de <= r * r / g + floor,
                "root {k}: |dw| {de:e}, bar {:e}",
                r * r / g + floor
            );
            // ‖x − (x·v)v‖, not √(1 − c²): the latter floors at √(2ε).
            let (x, vk) = (out.vectors.column(k), v.column(k));
            let perp = &x - &(x.dot(&vk) * &vk);
            let sin = perp.dot(&perp).sqrt();
            assert!(sin <= (r + floor) / g, "root {k}: sin {sin:e}");
        }
    }
}

/// Check a Casida outcome against the dense solve of `(apb, amb)`, with
/// the bars of [`casida_matches_dense_solve`].
fn assert_casida_roots_match_dense(out: &DavidsonOutcome, apb: &Array2<f64>, amb: &Array2<f64>) {
    let (lam, u) = amb.eigh(UPLO::Lower).unwrap();
    assert!(lam.iter().all(|&l| l > 0.0));
    let mut us = u.clone();
    for (mut col, &l) in us.columns_mut().into_iter().zip(&lam) {
        col *= l.sqrt();
    }
    let amb_half = us.dot(&u.t());
    let h = amb_half.dot(apb).dot(&amb_half);
    let (w2, _) = h.eigh(UPLO::Lower).unwrap();
    let floor = DIM as f64 * f64::EPSILON * spectral_norm(&h);
    for k in 0..N_ROOTS {
        let om = out.eigenvalues[k];
        let xpy = out.vectors.column(k).to_owned();
        let res = out.residuals[k];
        assert!(res <= 1e-9, "root {k}: residual {res:e}");
        let xmy = apb.dot(&xpy) / om;
        let z = amb_half.dot(&xmy);
        let zz = z.dot(&z);
        let hz = h.dot(&z);
        let rho = z.dot(&hz) / zz;
        let rq = &hz - &(rho * &z);
        let rh = &hz - &(om * om * &z);
        let bar2 = z.dot(&rh).abs() / zz + rq.dot(&rq) / (zz * gap(&w2, k)) + floor;
        let om_d = w2[k].sqrt();
        let de = (om - om_d).abs();
        assert!(
            de <= bar2 / (om + om_d),
            "root {k}: |dOmega| {de:e}, bar {:e}",
            bar2 / (om + om_d)
        );
        let norm = xpy.dot(&apb.dot(&xpy)) / om - 1.0;
        let nbar = 2f64.sqrt() * xpy.dot(&xpy).sqrt() * res / om + floor;
        assert!(norm.abs() <= nbar, "root {k}: (X+Y).(X-Y) - 1 = {norm:e}");
    }
}

/// With `A − B = Δ` diagonal (a pure functional), the Hermitian solve
/// [`davidson_casida_diagonal_amb`] returns the dense roots with the
/// same normalization and residual bars as the general solve, the two
/// agree root by root, and it applies `A+B` to fewer vectors. Both at the
/// default (restarting) and the full subspace.
///
/// Its reported residual is the general solver's `√((‖r+‖² + ‖r−‖²)/2)`
/// of the returned pair, recomputed here from the dense matrices, so a
/// looser stop cannot pass as fewer products.
///
/// Mutations (applied and reverted, 2026-12-05): dropping the `1/√Ω` of
/// `X+Y` fails the normalization check; reporting `‖Δ^½ r_H‖` without
/// the `Ω^{-3/2}/√2` fails the recomputed-residual check.
#[test]
fn hermitian_casida_matches_the_general_solve_on_a_diagonal_a_minus_b() {
    let (d, e) = diag_and_coupling(0x452821E638D01377, 0.02);
    let apb = with_diag(&d, &e);
    let amb = Array2::from_diag(&d);
    for max_space in [Some(DIM), None] {
        let s = settings(max_space);
        let general = davidson_casida(|x| Ok((apb.dot(x), amb.dot(x))), &d, N_ROOTS, &s).unwrap();
        let herm = davidson_casida_diagonal_amb(|x| Ok(apb.dot(x)), &d, N_ROOTS, &s).unwrap();
        assert_casida_roots_match_dense(&general, &apb, &amb);
        assert_casida_roots_match_dense(&herm, &apb, &amb);
        for k in 0..N_ROOTS {
            let om = herm.eigenvalues[k];
            let xpy = herm.vectors.column(k).to_owned();
            let xmy = apb.dot(&xpy) / om;
            let rp = &apb.dot(&xpy) - &(om * &xmy);
            let rm = &amb.dot(&xmy) - &(om * &xpy);
            let res = (0.5 * (rp.dot(&rp) + rm.dot(&rm))).sqrt();
            // Both are differences of O(1) products: equal to 1e-3
            // relative plus rounding (an O(1) factor fails this).
            let diff = (res - herm.residuals[k]).abs();
            assert!(
                diff <= 1e-3 * res + 1e-13,
                "root {k}: residual {} vs recomputed {res}",
                herm.residuals[k]
            );
        }
        eprintln!(
            "max_space {max_space:?}: products general {} hermitian {}, iterations {} / {}",
            general.products, herm.products, general.iterations, herm.iterations
        );
        assert!(
            herm.products <= general.products,
            "more products than the general solve"
        );
    }
    let neg = Array1::from_shape_fn(DIM, |k| if k == 3 { -0.1 } else { d[k] });
    let err = davidson_casida_diagonal_amb(|x| Ok(apb.dot(x)), &neg, N_ROOTS, &settings(None))
        .unwrap_err();
    assert!(format!("{err}").contains("RPA instability"), "{err}");
}

/// A low root in a block no start index belongs to is still found.
///
/// The last two basis functions form their own block (a stand-in for an
/// irrep): diagonal 3.0, above every start index's, coupled by −2.9, so that
/// block's lowest eigenvalue 0.1 is the lowest of the whole matrix. Products
/// never mix the blocks, so pure unit vectors would converge on five roots of
/// the other block and return no error. Bar: a symmetric matrix has an
/// eigenvalue within `‖r‖` of a Ritz value with a unit vector; the dense
/// reference adds `dim·ε·‖A‖₂`. (The Casida solve on the same matrix is tested
/// in `casida.rs`.)
#[test]
fn root_in_a_block_no_start_vector_touches_is_found() {
    let (mut d, e) = diag_and_coupling(0x5851F42D4C957F2D, 0.02);
    let mut a = with_diag(&d, &e);
    let (p, q) = (DIM - 2, DIM - 1);
    for k in 0..DIM {
        for j in [p, q] {
            a[(k, j)] = 0.0;
            a[(j, k)] = 0.0;
        }
    }
    (a[(p, p)], a[(q, q)]) = (3.0, 3.0);
    (a[(p, q)], a[(q, p)]) = (-2.9, -2.9);
    (d[p], d[q]) = (3.0, 3.0);
    let (w, _) = a.eigh(UPLO::Lower).unwrap();
    assert!((w[0] - 0.1).abs() < 1e-12, "construction: lowest {}", w[0]);
    let floor = DIM as f64 * f64::EPSILON * spectral_norm(&a);
    let out = davidson_tda(|x| Ok(a.dot(x)), &d, N_ROOTS, &settings(None)).unwrap();
    for k in 0..N_ROOTS {
        let bar = out.residuals[k] + floor;
        let de = (out.eigenvalues[k] - w[k]).abs();
        assert!(de <= bar, "root {k}: off by {de:e}, bar {bar:e}");
    }
}

/// An eigenvalue below zero is not a root but is reported: the lowest Ritz
/// value bounds it from above (Rayleigh-Ritz), and the roots are the ones
/// above it.
#[test]
fn a_negative_eigenvalue_is_reported_beside_the_roots() {
    let (mut d, e) = diag_and_coupling(7, 0.02);
    d[0] = -0.5;
    let a = with_diag(&d, &e);
    let (w, _) = a.eigh(UPLO::Lower).unwrap();
    assert!(w[0] < 0.0 && w[1] > 0.0, "construction: {} {}", w[0], w[1]);
    let floor = DIM as f64 * f64::EPSILON * spectral_norm(&a);
    for max_space in [Some(DIM), None] {
        let out = davidson_tda(|x| Ok(a.dot(x)), &d, N_ROOTS, &settings(max_space)).unwrap();
        assert_eq!(out.nonpositive.len(), 1, "{:?}", out.nonpositive);
        let low = out.nonpositive[0];
        assert!(low < 0.0 && low >= w[0] - floor, "{low} against {}", w[0]);
        for k in 0..N_ROOTS {
            let de = (out.eigenvalues[k] - w[k + 1]).abs();
            let bar = out.residuals[k] + floor;
            assert!(de <= bar, "root {k}: off by {de:e}, bar {bar:e}");
        }
    }
}

/// Both failures are errors naming the solve: the iteration cap, and
/// fewer positive roots than wanted.
#[test]
fn unconverged_and_missing_roots_are_errors() {
    let (d, e) = diag_and_coupling(7, 0.02);
    let a = with_diag(&d, &e);
    let s = DavidsonSettings {
        conv_tol: 1e-12,
        max_iter: 1,
        max_space: None,
    };
    let err = davidson_tda(|x| Ok(a.dot(x)), &d, N_ROOTS, &s).unwrap_err();
    assert!(
        format!("{err}").contains("TDA Davidson did not converge"),
        "{err}"
    );
    // Two positive eigenvalues, three wanted.
    let few = Array1::from(vec![-1.0, -2.0, 0.5, 0.7, -0.4]);
    let m = Array2::from_diag(&few);
    let err = davidson_tda(|x| Ok(m.dot(x)), &few, 3, &settings(None)).unwrap_err();
    assert!(format!("{err}").contains("only 2 of 3 roots"), "{err}");
}

fn orthonormalize_against(v: &Array2<f64>, t: Array2<f64>) -> Array2<f64> {
    let mut kept: Vec<Array1<f64>> = Vec::new();
    for col in t.columns() {
        let mut c = col.to_owned();
        let n0 = c.dot(&c).sqrt();
        if n0 == 0.0 || !n0.is_finite() {
            continue;
        }
        c /= n0;
        for _ in 0..2 {
            if v.ncols() > 0 {
                let proj = v.t().dot(&c);
                c -= &v.dot(&proj);
            }
            for k in &kept {
                let p = k.dot(&c);
                c.scaled_add(-p, k);
            }
        }
        let n1 = c.dot(&c).sqrt();
        if n1 > 1e-10 {
            c /= n1;
            kept.push(c);
        }
    }
    let dim = v.nrows();
    let mut out = Array2::<f64>::zeros((dim, kept.len()));
    for (k, c) in kept.into_iter().enumerate() {
        out.column_mut(k).assign(&c);
    }
    out
}

fn append_columns(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    ndarray::concatenate(Axis(1), &[a.view(), b.view()]).expect("same row count")
}

fn symmetric_eigh(m: &Array2<f64>, what: &str) -> Result<(Array1<f64>, Array2<f64>), FerricError> {
    let sym = 0.5 * (m + &m.t());
    ferric_core::linalg::eigh_dc(&sym, ferric_core::linalg::Uplo::Upper)
        .map(|(w, v)| (Array1::from(w), v))
        .map_err(|e| FerricError::General(format!("Davidson: {what} diagonalization failed: {e}")))
}

fn targets(vals: &Array1<f64>, n_roots: usize) -> Vec<usize> {
    (0..vals.len())
        .filter(|&k| vals[k] > POSITIVE_ROOT)
        .take(n_roots)
        .collect()
}

fn inverse_shifted_diag(theta: f64, diag: &Array1<f64>) -> Array1<f64> {
    diag.mapv(|d| {
        let den = theta - d;
        1.0 / if den.abs() < 1e-8 {
            1e-8_f64.copysign(den)
        } else {
            den
        }
    })
}

fn diagonal_correction(
    r: &Array1<f64>,
    x: &ndarray::ArrayView1<f64>,
    theta: f64,
    diag: &Array1<f64>,
) -> Array1<f64> {
    let p = inverse_shifted_diag(theta, diag);
    let pr = &p * r;
    let px = &p * x;
    let den = x.dot(&px);
    if den.is_finite() && den != 0.0 {
        let eps = x.dot(&pr) / den;
        if eps.is_finite() {
            return pr - eps * px;
        }
    }
    pr
}

fn former_tda<F>(
    mut apply_a: F,
    diag: &Array1<f64>,
    n_roots: usize,
    settings: &DavidsonSettings,
) -> Result<DavidsonOutcome, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    let kind = "TDA";
    let dim = diag.len();
    let n_roots = n_roots.min(dim);
    let guess = guess_indices(diag, n_roots);
    let max_space = resolve_space(settings, guess.len(), n_roots, dim);
    let mut v = guess_vectors(dim, &guess);
    let mut av = apply_a(&v)?;
    let mut products = v.ncols();
    let mut residuals = Vec::new();
    for iter in 1..=settings.max_iter {
        let (theta, y) = symmetric_eigh(&v.t().dot(&av), kind)?;
        let tg = targets(&theta, n_roots);
        let yt = y.select(Axis(1), &tg);
        let x = v.dot(&yt);
        let ax = av.dot(&yt);
        let mut corr = Array2::<f64>::zeros((dim, 0));
        residuals.clear();
        for (k, &j) in tg.iter().enumerate() {
            let r = &ax.column(k) - &(theta[j] * &x.column(k));
            let rn = r.dot(&r).sqrt();
            residuals.push(rn);
            if rn > settings.conv_tol {
                let t = diagonal_correction(&r, &x.column(k), theta[j], diag);
                corr = append_columns(&corr, &t.insert_axis(Axis(1)));
            }
        }
        if tg.len() == n_roots && corr.ncols() == 0 {
            return Ok(DavidsonOutcome {
                eigenvalues: tg.iter().map(|&j| theta[j]).collect(),
                nonpositive: Vec::new(),
                vectors: x,
                residuals,
                iterations: iter,
                products,
            });
        }
        if v.ncols() + corr.ncols() > max_space {
            let keep = guess.len().max(n_roots).min(theta.len());
            let yk = y.slice(s![.., ..keep]);
            v = v.dot(&yk);
            av = av.dot(&yk);
        }
        let new = orthonormalize_against(&v, corr);
        if new.ncols() == 0 {
            return Err(stalled_error(
                kind,
                v.ncols(),
                dim,
                &residuals,
                settings.conv_tol,
            ));
        }
        let anew = apply_a(&new)?;
        products += new.ncols();
        v = append_columns(&v, &new);
        av = append_columns(&av, &anew);
    }
    Err(unconverged_error(
        kind,
        settings.max_iter,
        &residuals,
        settings.conv_tol,
    ))
}

/// The solver `ferric_core::davidson` had for the TDA problem (kept only here)
/// and the shared one: the same iterations and products, and the same roots to
/// the two residual bounds, with and without restarts.
#[test]
fn same_roots_iterations_and_products_as_the_former_solver() {
    let (d, e) = diag_and_coupling(0x9E3779B97F4A7C15, 0.005);
    let a = with_diag(&d, &e);
    let (w, _) = a.eigh(UPLO::Lower).unwrap();
    let floor = DIM as f64 * f64::EPSILON * spectral_norm(&a);
    for n_roots in [1, N_ROOTS] {
        for max_space in [Some(DIM), None, Some(1)] {
            let s = settings(max_space);
            let new = davidson_tda(|x| Ok(a.dot(x)), &d, n_roots, &s).unwrap();
            let old = former_tda(|x| Ok(a.dot(x)), &d, n_roots, &s).unwrap();
            let case = format!("{n_roots} roots, max_space {max_space:?}");
            assert_eq!(new.iterations, old.iterations, "{case}");
            assert_eq!(new.products, old.products, "{case}");
            if max_space == Some(1) {
                let cap = resolve_space(&s, guess_indices(&d, n_roots).len(), n_roots, DIM);
                assert!(new.products > cap, "{case}: no restart was tested");
            }
            for k in 0..n_roots {
                let (r, r0, g) = (new.residuals[k], old.residuals[k], gap(&w, k));
                let bar = (r * r + r0 * r0) / g + 2.0 * floor;
                let de = (new.eigenvalues[k] - old.eigenvalues[k]).abs();
                assert!(de <= bar, "{case}, root {k}: {de:e} apart, bar {bar:e}");
            }
        }
    }
}
