//! [`davidson_casida`] against the dense `(A−B)^½ (A+B) (A−B)^½` solve and
//! against the solver `ferric_core::davidson` had, iteration for iteration.

#[path = "former/casida.rs"]
#[allow(dead_code)]
mod former;

use ferric_core::davidson::{guess_count, resolve_space, DavidsonOutcome, DavidsonSettings};
use ferric_solve::casida::{casida_roots, davidson_casida};
use ferric_solve::{Outcome, Stall};
use ferric_tensors::store::Tier;
use ndarray::{Array1, Array2};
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

/// Casida roots equal the dense `(A−B)^½ (A+B) (A−B)^½` solve, and the
/// returned `X+Y` carries `(X+Y)·(X−Y) = 1`.
///
/// Bars (derived): with `X−Y := (A+B)(X+Y)/Ω` and
/// `z = (A−B)^½ (X−Y)`, `H z − Ω² z = r_H` for the symmetric
/// `H = (A−B)^½ (A+B) (A−B)^½`. The Rayleigh quotient ρ of z is within
/// `‖Hz − ρz‖²/(‖z‖² gap_H)` of an eigenvalue and Ω² is within
/// `|zᵀ r_H|/‖z‖²` of ρ; the dense reference adds `dim·ε·‖H‖₂`. The sum,
/// over `Ω + Ω_dense`, bounds |ΔΩ|. Normalization:
/// `(X+Y)ᵀ(A+B)(X+Y)/Ω − 1 = (X+Y)·r+/Ω`, bounded by `√2 ‖X+Y‖ res/Ω`.
///
/// Mutation (applied and reverted, 2026-11-13): dropping the `1/√Ω` in
/// `casida_ritz`'s `u` fails the normalization check (−0.76 for root 0);
/// using `M+` in place of `M−` for `L` stalls the subspace here and makes
/// `non_positive_a_minus_b_is_an_rpa_instability` miss the instability.
#[test]
fn casida_matches_dense_solve() {
    let (d, e1) = diag_and_coupling(0x243F6A8885A308D3, 0.02);
    let (_, e2) = diag_and_coupling(0x13198A2E03707344, 0.01);
    let a = with_diag(&d, &e1);
    let b = e2;
    let apb = &a + &b;
    let amb = &a - &b;
    for max_space in [Some(DIM), None] {
        let out = davidson_casida(
            |x| Ok((apb.dot(x), amb.dot(x))),
            &d,
            N_ROOTS,
            &settings(max_space),
        )
        .unwrap();
        assert_casida_roots_match_dense(&out, &apb, &amb);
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

/// A low root in a block no guess index belongs to is still found.
///
/// The last two basis functions form their own block (a stand-in for an
/// irrep): diagonal 3.0, above every guess index's, coupled by −2.9, so
/// that block's lowest eigenvalue 0.1 is the lowest of the whole matrix.
/// Products never mix the blocks, so pure unit-vector guesses converge on
/// five roots of the other block and return no error. Bar: a symmetric
/// matrix has an eigenvalue within `‖r‖` of a Ritz value with unit vector
/// (Bauer–Fike); with B = 0, `X+Y = X−Y` is a unit vector and the Casida
/// residual is `‖A x − Ω x‖`. The dense reference adds `dim·ε·‖A‖₂`.
///
/// Mutation (applied and reverted on the Tamm-Dancoff solve, 2026-11-13): with
/// `GUESS_SPREAD` = 0 it converged with 0.2374 as its lowest root (dense: 0.1).
#[test]
fn root_in_a_block_no_guess_touches_is_found() {
    let (d0, e) = diag_and_coupling(0x5851F42D4C957F2D, 0.02);
    let mut a = with_diag(&d0, &e);
    let mut d = d0.clone();
    let (p, q) = (DIM - 2, DIM - 1);
    for k in 0..DIM {
        for j in [p, q] {
            a[(k, j)] = 0.0;
            a[(j, k)] = 0.0;
        }
    }
    a[(p, p)] = 3.0;
    a[(q, q)] = 3.0;
    a[(p, q)] = -2.9;
    a[(q, p)] = -2.9;
    d[p] = 3.0;
    d[q] = 3.0;
    let (w, _) = a.eigh(UPLO::Lower).unwrap();
    assert!((w[0] - 0.1).abs() < 1e-12, "construction: lowest {}", w[0]);
    let floor = DIM as f64 * f64::EPSILON * spectral_norm(&a);
    // B = 0: the Casida roots are the eigenvalues of A.
    let cas = davidson_casida(|x| Ok((a.dot(x), a.dot(x))), &d, N_ROOTS, &settings(None)).unwrap();
    for k in 0..N_ROOTS {
        let bar = cas.residuals[k] + floor;
        let de = (cas.eigenvalues[k] - w[k]).abs();
        assert!(
            de <= bar,
            "root {k}: {} vs dense {} (bar {bar:e})",
            cas.eigenvalues[k],
            w[k]
        );
    }
}

#[test]
fn unconverged_root_is_an_error() {
    let (d, e) = diag_and_coupling(7, 0.02);
    let a = with_diag(&d, &e);
    let s = DavidsonSettings {
        conv_tol: 1e-12,
        max_iter: 1,
        max_space: None,
    };
    let err = davidson_casida(|x| Ok((a.dot(x), a.dot(x))), &d, N_ROOTS, &s).unwrap_err();
    assert!(format!("{err}").contains("did not converge"), "{err}");
}

#[test]
fn non_positive_a_minus_b_is_an_rpa_instability() {
    let (d, e) = diag_and_coupling(11, 0.02);
    let a = with_diag(&d, &e);
    // B = A + I makes A - B = -I.
    let b = &a + &Array2::<f64>::eye(DIM);
    let (apb, amb) = (&a + &b, &a - &b);
    let err = davidson_casida(
        |x| Ok((apb.dot(x), amb.dot(x))),
        &d,
        N_ROOTS,
        &DavidsonSettings::default(),
    )
    .unwrap_err();
    assert!(format!("{err}").contains("RPA instability"), "{err}");
}

/// `(A+B, A−B)` of the comparisons with the former solver.
fn pair(seed: u64) -> (Array1<f64>, Array2<f64>, Array2<f64>) {
    let (d, e1) = diag_and_coupling(seed, 0.005);
    let (_, e2) = diag_and_coupling(seed ^ 0xFF, 0.003);
    let a = with_diag(&d, &e1);
    let (apb, amb) = (&a + &e2, &a - &e2);
    (d, apb, amb)
}

/// The former solver's iterations, products and roots, with and without
/// restarts. Bar: the two residuals, first order (each root is an eigenvalue of
/// `[[A, B], [−B, −A]]`, whose eigenvector matrix has a condition of order one
/// for this small `B`; 4 covers it).
#[test]
fn same_roots_iterations_and_products_as_the_former_solver() {
    let (d, apb, amb) = pair(0x243F6A8885A308D3);
    let floor = DIM as f64 * f64::EPSILON * spectral_norm(&apb);
    for n_roots in [1, N_ROOTS] {
        for max_space in [Some(DIM), None, Some(1)] {
            let case = format!("{n_roots} roots, max_space {max_space:?}");
            let s = settings(max_space);
            let apply = |x: &Array2<f64>| Ok((apb.dot(x), amb.dot(x)));
            let new = davidson_casida(apply, &d, n_roots, &s).unwrap();
            let old = former::davidson_casida(apply, &d, n_roots, &s).unwrap();
            assert_eq!(new.iterations, old.iterations, "{case}");
            assert_eq!(new.products, old.products, "{case}");
            if max_space == Some(1) {
                let cap = resolve_space(&s, guess_count(&d, n_roots), n_roots, DIM);
                assert!(new.products > cap, "{case}: no restart was tested");
            }
            for k in 0..n_roots {
                let bar = 4.0 * (new.residuals[k] + old.residuals[k] + floor);
                let de = (new.eigenvalues[k] - old.eigenvalues[k]).abs();
                assert!(de <= bar, "{case}, root {k}: {de:e} apart, bar {bar:e}");
            }
        }
    }
}

/// The same bits in memory and on disk, restarts included, and the typed
/// outcome of an iteration cap.
#[test]
fn the_tiers_give_the_same_bits_and_the_cap_is_unconverged() {
    let (d, apb, amb) = pair(0x13198A2E03707344);
    let run = |tier, max_iter| {
        let s = DavidsonSettings {
            max_iter,
            ..settings(Some(1))
        };
        casida_roots(|x| Ok((apb.dot(x), amb.dot(x))), &d, 3, &s, tier).unwrap()
    };
    let (Outcome::Converged(mem, _), Outcome::Converged(disk, _)) =
        (run(Tier::Memory, 200), run(Tier::Disk, 200))
    else {
        panic!("not converged");
    };
    assert!(mem.restarts > 0);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&mem.eigenvalues), bits(&disk.eigenvalues));
    for (x, y) in mem.vectors.iter().zip(&disk.vectors) {
        assert!(bits(x) == bits(y));
    }
    let Outcome::Unconverged(u) = run(Tier::Memory, 2) else {
        panic!("converged in 2 iterations");
    };
    assert_eq!((u.reason, u.best.iterations), (Stall::MaxIterations, 2));
}
