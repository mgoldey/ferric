//! [`augmented_hessian_step`] against the dense bordered eigenproblem and
//! against the solver `ferric_ci::casscf_newton` had, product for product.

#[path = "former/augmented.rs"]
#[allow(dead_code)]
mod former;

use ferric_solve::{augmented_hessian_step, AugmentedStep, FnOperator, StepEnd};
use ferric_testkit::matrices::{spectrum, with_spectrum};
use ndarray::{s, Array1, Array2, ArrayView1};
use ndarray_linalg::{Eigh, UPLO};

fn step(h: &Array2<f64>, g: &[f64], diag: &[f64], tol: f64, max_iter: usize) -> AugmentedStep {
    let mut op = FnOperator::new(|x: &[&[f64]]| {
        Ok(x.iter()
            .map(|v| h.dot(&ArrayView1::from(*v)).to_vec())
            .collect())
    });
    augmented_hessian_step(&mut op, g, diag, tol, max_iter).unwrap()
}

fn distance(x: &[f64], y: &[f64]) -> f64 {
    let d: f64 = x.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum();
    d.sqrt()
}

/// `s` from the lowest eigenvector of the dense bordered matrix, its shift `λ`,
/// and the lowest eigenvalue of `H`.
fn dense_step(h: &Array2<f64>, g: &[f64]) -> (Vec<f64>, f64, f64) {
    let n = g.len();
    let mut a = Array2::<f64>::zeros((n + 1, n + 1));
    a.slice_mut(s![1.., 1..]).assign(h);
    a.slice_mut(s![0, 1..]).assign(&ArrayView1::from(g));
    a.slice_mut(s![1.., 0]).assign(&ArrayView1::from(g));
    let (w, z) = a.eigh(UPLO::Upper).unwrap();
    let (lowest, _) = h.eigh(UPLO::Upper).unwrap();
    let s: Array1<f64> = &z.slice(s![1.., 0]) / z[(0, 0)];
    (s.to_vec(), w[0], lowest[0])
}

/// Positive definite and indefinite Hessians: the dense step and the former
/// solver's step, products and residual.
///
/// Bar: the step solves `(H − λ) s = −g + r`. To first order in `r` its error is
/// at most `‖r‖ / (λ_min(H) − λ)` from the residual plus `‖s‖/(λ_min − λ)` times
/// the error of `λ`, which is second order in `r`; the factor 4 covers the
/// latter and the rounding.
#[test]
fn the_dense_step_in_the_former_solvers_products() {
    let n = 60;
    for lowest in [0.5, -0.3] {
        let w = spectrum(n, 3, |k| lowest + 0.1 * k as f64, 1.0, 0.05);
        let h = with_spectrum(&w, 0.03, 0x9E37_79B9_7F4A_7C15);
        let diag: Vec<f64> = h.diag().iter().map(|d| d.abs().max(0.2)).collect();
        let g: Vec<f64> = (0..n)
            .map(|k| 0.05 * (1.0 + (3 * k) as f64).sin())
            .collect();
        let tol = 1e-9;
        let got = step(&h, &g, &diag, tol, 40);
        assert_eq!(got.end, StepEnd::Converged, "lowest {lowest}");
        assert!(got.residual <= tol);
        let (dense, shift, floor) = dense_step(&h, &g);
        assert!(shift < floor.min(0.0), "premise: a downhill shift");
        let bar = 4.0 * tol / (floor - shift);
        let off = distance(&got.step, &dense);
        assert!(
            off <= bar,
            "lowest {lowest}: {off:e} from the dense step, bar {bar:e}"
        );
        let image = h.dot(&ArrayView1::from(&got.step)).to_vec();
        assert!(distance(&got.h_step, &image) < 1e-12);

        let old = former::ah_davidson(
            |v| Ok(h.dot(&ArrayView1::from(v)).to_vec()),
            &g,
            &diag,
            tol,
            40,
        )
        .unwrap();
        assert!(old.converged);
        assert_eq!(got.products, old.products, "lowest {lowest}");
        assert!(distance(&got.step, &old.step) <= 2.0 * bar);
    }
}

/// Each way of not converging is named, and gives the former solver's step.
#[test]
fn the_other_ends_are_told_apart() {
    let n = 30;
    let h = with_spectrum(&spectrum(n, 0, |_| 0.0, 0.4, 0.05), 0.05, 7);
    let diag = h.diag().to_vec();
    let g: Vec<f64> = (0..n).map(|k| 0.1 * (k as f64).cos()).collect();
    let got = step(&h, &g, &diag, 1e-12, 2);
    assert_eq!((got.end, got.products), (StepEnd::MaxIterations, 2));
    assert!(got.residual > 1e-12);

    let zero = step(&h, &vec![0.0; n], &diag, 1e-9, 40);
    assert_eq!((zero.end, zero.products), (StepEnd::Converged, 0));
    assert!(zero.step.iter().all(|&x| x == 0.0));

    // One coordinate: the first vector spans it, and no residual meets 0 when
    // rounding leaves one.
    let one = Array2::from_elem((1, 1), 0.3);
    let got = step(&one, &[0.1], &[0.7], -1.0, 40);
    assert_eq!((got.end, got.products), (StepEnd::NoNewDirection, 1));

    // The first direction sees curvature −1 with a coupling of 1e-12: the lowest
    // root is that direction alone.
    let mut h = Array2::<f64>::eye(n);
    h[(0, 0)] = -1.0;
    let mut g = vec![0.0; n];
    g[0] = 1e-12;
    let got = step(&h, &g, &vec![1.0; n], 1e-15, 40);
    assert_eq!((got.end, got.products), (StepEnd::Uncoupled, 2));
    assert!(got.residual.is_infinite());
    assert_eq!(got.step[0], -1e-12);
    assert_eq!(got.h_step[0], 1e-12);
}
