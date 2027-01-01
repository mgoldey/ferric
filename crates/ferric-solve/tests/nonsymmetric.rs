//! [`davidson_nonsymmetric`] against matrices of known spectrum and against the
//! solver `ferric_cc::eom_davidson` had, iteration for iteration.

#[path = "former/nonsymmetric.rs"]
#[allow(dead_code)]
mod former;

use ferric_core::davidson::{guess_count, DavidsonSettings};
use ferric_core::FerricError;
use ferric_solve::{
    davidson_nonsymmetric, nonsymmetric_space, nonsymmetric_space_floor, nonsymmetric_space_for,
    ConvergedBy, MatrixOperator, Outcome, Stall,
};
use ferric_tensors::store::Tier;
use ndarray::{Array1, Array2};
use ndarray_linalg::Inverse;

/// `S diag(lams) S⁻¹`, `S` unit upper triangular with elements up to `size`
/// above the diagonal; also `‖S‖ ‖S⁻¹‖` (Frobenius), which bounds the
/// condition of every eigenvalue.
fn similar_to_diagonal(lams: &[f64], size: f64) -> (Array2<f64>, f64) {
    let n = lams.len();
    let s = Array2::from_shape_fn((n, n), |(i, j)| match i.cmp(&j) {
        std::cmp::Ordering::Equal => 1.0,
        std::cmp::Ordering::Less => size * ((i * n + 7 * j) as f64).sin(),
        std::cmp::Ordering::Greater => 0.0,
    });
    let inv = s.inv().unwrap();
    let fro = |m: &Array2<f64>| m.iter().map(|x| x * x).sum::<f64>().sqrt();
    let a = s
        .dot(&Array2::from_diag(&Array1::from(lams.to_vec())))
        .dot(&inv);
    (a, fro(&s) * fro(&inv))
}

fn spectrum(n: usize) -> Vec<f64> {
    (0..n).map(|k| 0.3 + 0.01 * k as f64).collect()
}

fn settings(max_space: Option<usize>, max_iter: usize) -> DavidsonSettings {
    DavidsonSettings {
        conv_tol: 1e-9,
        max_iter,
        max_space,
    }
}

fn solve(a: &Array2<f64>, n_roots: usize, s: &DavidsonSettings, tier: Tier) -> Outcome {
    let mut op = MatrixOperator::new(|x: &Array2<f64>| Ok(a.dot(x)));
    davidson_nonsymmetric(&mut op, &a.diag().to_owned(), n_roots, s, tier).unwrap()
}

/// The known roots, and the former solver's roots, iterations and products,
/// with room for the whole subspace and with restarts.
///
/// Bar: `|Δλ| ≤ κ ‖r‖` for a diagonalizable matrix (Bauer–Fike, `κ` the
/// condition of the eigenvector matrix), plus `κ n ε ‖A‖` of rounding.
#[test]
fn known_roots_in_the_former_solvers_iterations() {
    let n = 120;
    let lams = spectrum(n);
    let (a, kappa) = similar_to_diagonal(&lams, 0.02);
    let asymmetry = (&a - &a.t()).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(asymmetry > 1e-3, "the matrix is nearly symmetric");
    let diag = a.diag().to_owned();
    let rounding = n as f64 * f64::EPSILON * 2.0;
    for (n_roots, max_space) in [(4, None), (4, Some(1)), (1, None), (3, Some(20))] {
        let case = format!("{n_roots} roots, max_space {max_space:?}");
        let s = settings(max_space, 200);
        let Outcome::Converged(got, ConvergedBy::Residual) = solve(&a, n_roots, &s, Tier::Memory)
        else {
            panic!("{case}: not converged");
        };
        for (k, (&e, &r)) in got.eigenvalues.iter().zip(&got.residuals).enumerate() {
            let bar = kappa * (r + rounding);
            assert!(
                r <= s.conv_tol && (e - lams[k]).abs() <= bar,
                "{case}, root {k}"
            );
        }
        let old = former::davidson_nonsymmetric(
            |x| Ok(a.dot(x)),
            &diag,
            n_roots,
            &former::NonsymDavidsonSettings {
                conv_tol: s.conv_tol,
                max_iter: s.max_iter,
                max_space,
                tier: Tier::Memory,
            },
        )
        .unwrap();
        assert_eq!(got.iterations, old.iterations, "{case}");
        assert_eq!(got.products, old.products, "{case}");
        for (k, (e, e0)) in got.eigenvalues.iter().zip(&old.eigenvalues).enumerate() {
            let bar = kappa * (got.residuals[k] + old.residuals[k] + 2.0 * rounding);
            assert!((e - e0).abs() <= bar, "{case}, root {k}: {e} vs {e0}");
        }
        let space = nonsymmetric_space(&s, guess_count(&diag, n_roots), n_roots, n);
        assert!(got.restarts > 0 || got.products <= space, "{case}");
        if max_space == Some(1) {
            assert!(got.restarts > 0, "{case}: no restart was tested");
        }
    }
}

#[test]
fn the_tiers_give_the_same_bits() {
    let (a, _) = similar_to_diagonal(&spectrum(90), 0.02);
    let run = |tier| match solve(&a, 3, &settings(Some(18), 200), tier) {
        Outcome::Converged(p, _) => p,
        Outcome::Unconverged(u) => panic!("{u:?}"),
    };
    let (mem, disk) = (run(Tier::Memory), run(Tier::Disk));
    assert!(mem.restarts > 0);
    assert_eq!(mem.iterations, disk.iterations);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&mem.eigenvalues), bits(&disk.eigenvalues));
    for (x, y) in mem.vectors.iter().zip(&disk.vectors) {
        assert!(bits(x) == bits(y));
    }
}

/// A lowest pair that is truly complex never converges, and says so; the cap is
/// reported as the cap; too few positive roots as too few.
#[test]
fn what_cannot_converge_is_unconverged() {
    let n = 40;
    let mut a = Array2::from_diag(&Array1::from(spectrum(n)));
    // Eigenvalues 0.3 ± 0.05 i, below every other.
    a[(1, 1)] = 0.3;
    (a[(0, 1)], a[(1, 0)]) = (0.05, -0.05);
    let Outcome::Unconverged(u) = solve(&a, 2, &settings(None, 30), Tier::Memory) else {
        panic!("a complex pair converged");
    };
    assert!(u.best.residuals[0].is_infinite(), "{:?}", u.best.residuals);

    let (a, _) = similar_to_diagonal(&spectrum(60), 0.02);
    let Outcome::Unconverged(u) = solve(&a, 2, &settings(None, 2), Tier::Memory) else {
        panic!("converged in 2 iterations");
    };
    assert_eq!((u.reason, u.best.iterations), (Stall::MaxIterations, 2));

    let a = Array2::from_diag(&Array1::from(vec![-1.0, -2.0, 0.5, 0.7, -0.4]));
    let Outcome::Unconverged(u) = solve(&a, 3, &settings(None, 30), Tier::Memory) else {
        panic!("three roots of two");
    };
    let (found, wanted) = (2, 3);
    assert_eq!(u.reason, Stall::TooFewRoots { found, wanted });
}

#[test]
fn a_failed_or_non_finite_product_is_an_error() {
    let diag = Array1::from(spectrum(12));
    let s = settings(None, 10);
    let mut fails = MatrixOperator::new(|_: &Array2<f64>| Err(FerricError::General("mine".into())));
    let e = davidson_nonsymmetric(&mut fails, &diag, 1, &s, Tier::Memory).unwrap_err();
    assert!(e.to_string().contains("mine"), "{e}");
    let mut nan = MatrixOperator::new(|x: &Array2<f64>| Ok(x * f64::NAN));
    let e = davidson_nonsymmetric(&mut nan, &diag, 1, &s, Tier::Memory).unwrap_err();
    assert!(e.to_string().contains("not finite"), "{e}");
}

/// The subspace a caller charges for: the floor rule matches the solver's
/// rule on a non-degenerate diagonal, a degenerate edge of the guess set
/// only adds columns, and both respect the floor and the dimension cap.
/// MUTATION: drop the `n_guess + 2 n_roots` floor of `nonsymmetric_space` →
/// the `Some(1)` assertions fail.
#[test]
fn subspace_size_matches_the_solver_rule() {
    let space = |d: &Array1<f64>, n, m| nonsymmetric_space_for(&settings(m, 100), d, n);
    let floor = |dim, n, m| nonsymmetric_space_floor(&settings(m, 100), n, dim);
    let dim = 1000;
    let distinct = Array1::from_shape_fn(dim, |k| 0.1 + 1e-3 * k as f64);
    // 5 roots: 13 guesses, so at least 13 + 10 columns whatever is asked.
    assert_eq!(space(&distinct, 5, Some(1)), 23);
    assert_eq!(floor(dim, 5, Some(1)), 23);
    assert_eq!(floor(usize::MAX, 5, Some(1)), 23);
    assert_eq!(space(&distinct, 5, None), 63);
    assert_eq!(floor(dim, 5, None), 63);
    // Twenty equal values straddling the 13th guess pull them all in.
    let mut degenerate = distinct.clone();
    for k in 10..30 {
        degenerate[k] = 0.05;
    }
    for k in 0..10 {
        degenerate[k] = 0.0;
    }
    assert_eq!(space(&degenerate, 5, Some(1)), 30 + 10);
    assert!(space(&degenerate, 5, None) >= floor(dim, 5, None));
    // The dimension caps everything.
    let small = Array1::from_shape_fn(15, |k| k as f64);
    assert_eq!(space(&small, 5, None), 15);
    assert_eq!(floor(15, 5, Some(1)), 15);
}

/// A double eigenvalue that `dgeev` returns as a conjugate pair with a
/// rounding-sized imaginary part gives two independent vectors.
///
/// The 2x2 block `[[0.3, e], [-e, 0.3]]` with `e = 1e-15` is such a pair: its
/// shared complex eigenvector is `(1, ±i)/√2`, so the real part alone is the
/// same vector for both roots.
///
/// Mutation: taking the real part for both members (`ritz_pairs`) fails the
/// overlap assertion with `|x0·x1| = 1`.
#[test]
fn a_degenerate_pair_returned_as_complex_gives_two_vectors() {
    let mut a = Array2::from_diag(&Array1::from(vec![0.3, 0.3, 0.7, 0.9]));
    a[[0, 1]] = 1e-15;
    a[[1, 0]] = -1e-15;
    let s = settings(None, 50);
    let Outcome::Converged(got, _) = solve(&a, 2, &s, Tier::Memory) else {
        panic!("not converged");
    };
    let dot: f64 = got.vectors[0]
        .iter()
        .zip(&got.vectors[1])
        .map(|(x, y)| x * y)
        .sum();
    assert!(
        dot.abs() < 0.5,
        "one vector returned twice: |x0.x1| = {dot}"
    );
    for e in &got.eigenvalues {
        assert!((e - 0.3).abs() < 1e-12);
    }
}
