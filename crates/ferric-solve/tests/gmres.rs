//! [`ferric_solve::gmres`] on non-symmetric systems: the residual of the
//! returned solution, restarts, a space that ends early, and the same bits in
//! memory and on disk.

use ferric_solve::{gmres, GmresOptions, Halt, LinearOutcome};
use ferric_tensors::store::Tier;
use ndarray::{Array1, Array2, ArrayView1};

/// Diagonal 1 to 3 with a non-symmetric coupling of up to 0.6 / √n a element.
fn system(n: usize) -> (Array2<f64>, Vec<f64>) {
    let c = 0.6 / (n as f64).sqrt();
    let a = Array2::from_shape_fn((n, n), |(i, j)| {
        let d = if i == j {
            1.0 + 2.0 * i as f64 / n as f64
        } else {
            0.0
        };
        d + c * ((3 * i + 1) as f64 * 0.7 + (5 * j + 2) as f64 * 1.3 + (i * j) as f64).sin()
    });
    let b = (0..n).map(|i| (0.3 + i as f64).cos()).collect();
    (a, b)
}

fn options() -> GmresOptions {
    GmresOptions {
        rtol: 1e-11,
        restart: 40,
        max_iter: 400,
        tier: Tier::Memory,
    }
}

fn solve(a: &Array2<f64>, b: &[f64], opts: &GmresOptions) -> LinearOutcome<Vec<f64>> {
    let diag = a.diag().to_vec();
    gmres(
        |y| Ok(a.dot(&Array1::from_vec(y)).to_vec()),
        |y| y.iter_mut().zip(&diag).for_each(|(y, d)| *y /= d),
        b,
        opts,
    )
    .unwrap()
}

fn relres(a: &Array2<f64>, x: &[f64], b: &[f64]) -> f64 {
    let b = Array1::from_vec(b.to_vec());
    let r = &b - &a.dot(&ArrayView1::from(x));
    (r.dot(&r) / b.dot(&b)).sqrt()
}

#[test]
fn solves_with_and_without_restarts_on_both_tiers() {
    let (a, b) = system(70);
    let full = solve(&a, &b, &options()).converged("full").unwrap();
    // The reported residual is the true one, up to the rounding of forming it.
    let true_res = relres(&a, &full.x, &b);
    assert!(full.residual < 1e-11 && (true_res - full.residual).abs() < 1e-14);
    assert!(full.iterations <= 40, "{} steps", full.iterations);

    let short = GmresOptions {
        restart: 5,
        ..options()
    };
    let mem = solve(&a, &b, &short).converged("restarted").unwrap();
    assert!(relres(&a, &mem.x, &b) < 1.01e-11);
    assert!(mem.iterations > 5, "it never restarted");
    assert!(mem.iterations >= full.iterations);
    let disk = GmresOptions {
        tier: Tier::Disk,
        ..short
    };
    let disk = solve(&a, &b, &disk).converged("disk").unwrap();
    assert_eq!((disk.iterations, disk.x), (mem.iterations, mem.x));
}

/// A right-hand side in an invariant subspace of dimension 2 ends the Krylov
/// space after two vectors, at the solution, whatever the scale of the system.
#[test]
fn an_exhausted_space_holds_the_solution() {
    let mut a = Array2::<f64>::eye(6);
    (a[(0, 1)], a[(1, 0)], a[(1, 1)]) = (0.5, -0.25, 3.0);
    for scale in [1.0, 1e-9, 1e9] {
        let b: Vec<f64> = [1.0, 2.0, 0.0, 0.0, 0.0, 0.0].map(|v| v * scale).to_vec();
        let s = solve(&a, &b, &options()).converged("exhausted").unwrap();
        assert_eq!(s.iterations, 2, "scale {scale:e}");
        // By Cramer's rule, determinant 3.125.
        let x = [2.0 / 3.125, 2.25 / 3.125];
        for (got, want) in s.x.iter().zip(x) {
            assert!((got / scale - want).abs() < 1e-14, "scale {scale:e}");
        }
    }
}

#[test]
fn failure_is_reported() {
    let (a, b) = system(70);
    let capped = GmresOptions {
        max_iter: 4,
        ..options()
    };
    let LinearOutcome::Stopped(s, Halt::MaxIterations) = solve(&a, &b, &capped) else {
        panic!("four steps cannot converge");
    };
    assert_eq!(s.iterations, 4);
    assert!((relres(&a, &s.x, &b) - s.residual).abs() < 1e-13);

    let nan = gmres(|y| Ok(vec![f64::NAN; y.len()]), |_| (), &b, &options()).unwrap();
    assert!(matches!(
        nan,
        LinearOutcome::Stopped(_, Halt::Breakdown { .. })
    ));
    let zero = solve(&a, &vec![0.0; b.len()], &options());
    assert!(matches!(zero, LinearOutcome::Converged(s) if s.iterations == 0));
}
