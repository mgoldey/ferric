//! [`ferric_solve::pcg`] and [`pcg_block`] on matrices of known spectrum: the
//! direct solution, every way of stopping, and the block solver against the
//! single one.

use ferric_core::FerricError;
use ferric_solve::space::{divide_blocks, max_abs, max_abs_blocks, Blocks, Dense};
use ferric_solve::{
    pcg, pcg_block, positive, Halt, LinearOutcome, Residual, Rules, Solution, System,
};
use ferric_testkit::matrices::with_spectrum;
use ndarray::{s, Array1, Array2, ArrayView1};
use std::cell::Cell;

const SEED: u64 = 0x9E3779B97F4A7C15;

/// Eigenvalues 1 to 5 and a right-hand side on all of them.
fn system(n: usize) -> (Array2<f64>, Vec<f64>) {
    let lams: Vec<f64> = (0..n)
        .map(|k| 1.0 + 4.0 * k as f64 / (n - 1) as f64)
        .collect();
    let b = (0..n).map(|i| (1.0 + i as f64).sin()).collect();
    (with_spectrum(&lams, 0.1, SEED), b)
}

fn times(a: &Array2<f64>, p: &[f64]) -> Vec<f64> {
    a.dot(&ArrayView1::from(p)).to_vec()
}

fn residual(a: &Array2<f64>, x: &[f64], b: &[f64]) -> f64 {
    max_abs(&(Array1::from_vec(b.to_vec()) - a.dot(&ArrayView1::from(x))))
}

/// `pcg` with the Jacobi preconditioner to `max|r| <= tol`.
fn solve(
    a: &Array2<f64>,
    b: &[f64],
    start: Option<Vec<f64>>,
    tol: f64,
    max_iter: usize,
) -> LinearOutcome<Vec<f64>> {
    let diag = a.diag().to_vec();
    pcg(
        &Dense,
        |p: &Vec<f64>, ap: &mut Vec<f64>| {
            *ap = times(a, p);
            Ok(())
        },
        |r: &Vec<f64>, z: &mut Vec<f64>| {
            for ((z, r), d) in z.iter_mut().zip(r).zip(&diag) {
                *z = r / d;
            }
        },
        b.to_vec(),
        start,
        Rules {
            max_iter,
            stop: |r: &Vec<f64>, _| Residual::at_most(max_abs(r), tol),
            curvature: positive,
        },
    )
    .unwrap()
}

fn converged(o: LinearOutcome<Vec<f64>>) -> Solution<Vec<f64>> {
    o.converged("test").unwrap()
}

/// `‖A x - b‖∞` of the returned `x` meets the tolerance, up to the rounding of
/// the recursive residual (`n ε ‖A‖ ‖x‖` per step, below 1e-13 here).
#[test]
fn solves_from_zero_and_from_a_guess() {
    let (a, b) = system(80);
    let zero = converged(solve(&a, &b, None, 1e-11, 200));
    assert!(residual(&a, &zero.x, &b) <= 1e-11 + 1e-13);
    assert!(zero.iterations > 5 && zero.products == zero.iterations);
    assert_eq!(zero.trace.alphas.len(), zero.iterations);
    assert_eq!(zero.trace.betas.len(), zero.iterations - 1);
    // Eigenvalues in [1, 5]: CG contracts the error by at most
    // (√5 - 1)/(√5 + 1) = 0.382 a step, whatever the start.
    assert!(zero.iterations < 40, "{} iterations", zero.iterations);

    let guess: Vec<f64> = zero.x.iter().map(|x| x * (1.0 + 1e-6)).collect();
    let near = converged(solve(&a, &b, Some(guess), 1e-11, 200));
    assert!(residual(&a, &near.x, &b) <= 1e-11 + 1e-13);
    assert!(near.iterations < zero.iterations);

    let done = converged(solve(&a, &b, Some(zero.x.clone()), 1e-9, 200));
    assert_eq!((done.iterations, done.products), (0, 0));
    assert_eq!(done.x, zero.x);
}

/// A zero right-hand side is solved by zero, without a product.
#[test]
fn zero_right_hand_side() {
    let (a, b) = system(10);
    let s = converged(solve(&a, &vec![0.0; b.len()], None, 0.0, 5));
    assert!(s.iterations == 0 && s.x.iter().all(|&x| x == 0.0));
}

/// The cap is a stop, never a convergence; the iterate and its residual are
/// those of the steps taken.
#[test]
fn the_cap_is_reported() {
    let (a, b) = system(80);
    let LinearOutcome::Stopped(s, Halt::MaxIterations) = solve(&a, &b, None, 1e-11, 3) else {
        panic!("three steps cannot converge");
    };
    assert_eq!((s.iterations, s.products), (3, 3));
    assert!((residual(&a, &s.x, &b) - s.residual).abs() < 1e-13);
    let err = solve(&a, &b, None, 1e-11, 3).converged("test").unwrap_err();
    assert!(matches!(&err, FerricError::Convergence(m) if m.contains("3 iterations")));
    assert!(matches!(
        solve(&a, &b, None, 1e-11, 0),
        LinearOutcome::Stopped(_, Halt::MaxIterations)
    ));
}

/// Negative curvature hands back the direction and the untouched iterate: with
/// the first direction refused, that is `M⁻¹ b` and zero.
#[test]
fn negative_curvature_is_reported_with_its_direction() {
    let a = Array2::from_diag(&Array1::from_vec(vec![-2.0, 1.0]));
    let refused = |o: LinearOutcome<Vec<f64>>| match o {
        LinearOutcome::Stopped(s, Halt::Curvature { p, pap }) => (s, p, pap),
        other => panic!("{other:?}"),
    };
    let run = |b: Vec<f64>| {
        pcg(
            &Dense,
            |p: &Vec<f64>, ap: &mut Vec<f64>| {
                *ap = times(&a, p);
                Ok(())
            },
            |r: &Vec<f64>, z: &mut Vec<f64>| z.clone_from(r),
            b,
            None,
            Rules {
                max_iter: 10,
                stop: |r: &Vec<f64>, _| Residual::at_most(max_abs(r), 1e-12),
                curvature: positive,
            },
        )
        .unwrap()
    };
    let (s, p, pap) = refused(run(vec![1.0, 0.0]));
    assert_eq!((s.x, p, pap), (vec![0.0, 0.0], vec![1.0, 0.0], -2.0));
    assert_eq!((s.iterations, s.products), (0, 1));
    // One step along (1, 3), curvature 7, then a direction of negative one.
    let (s, p, pap) = refused(run(vec![1.0, 3.0]));
    assert_eq!((s.iterations, s.products), (1, 2));
    assert!((s.x[0] - 10.0 / 7.0).abs() < 1e-14);
    let direct = -2.0 * p[0] * p[0] + p[1] * p[1];
    assert!(pap < 0.0 && (pap - direct).abs() < 1e-12 * pap.abs());
}

/// A product that is not finite is a breakdown, and the iterate stays finite.
#[test]
fn a_non_finite_product_is_a_breakdown() {
    let (a, b) = system(20);
    let calls = Cell::new(0);
    let o = pcg(
        &Dense,
        |p: &Vec<f64>, ap: &mut Vec<f64>| {
            calls.set(calls.get() + 1);
            *ap = times(&a, p);
            if calls.get() == 3 {
                ap[4] = f64::NAN;
            }
            Ok(())
        },
        |r: &Vec<f64>, z: &mut Vec<f64>| z.clone_from(r),
        b,
        None,
        Rules {
            max_iter: 10,
            stop: |r: &Vec<f64>, _| Residual::at_most(max_abs(r), 1e-12),
            // Accepting every direction must not hide it.
            curvature: |_: &Vec<f64>, _: &Vec<f64>, _| true,
        },
    )
    .unwrap();
    let LinearOutcome::Stopped(s, Halt::Breakdown { pap, .. }) = o else {
        panic!("a NaN product went unnoticed");
    };
    assert!(pap.is_nan() && s.iterations == 2 && s.x.iter().all(|x| x.is_finite()));
}

/// `pcg_block` gives every system the bits and counts of its own [`pcg`], asks
/// for the running systems only, and one failing system leaves the others be.
#[test]
fn a_block_runs_each_system_as_if_alone() {
    let (a, b) = system(60);
    // Five decades closer to the absolute tolerance: about half the steps.
    let easy: Vec<f64> = b.iter().map(|x| 1e-5 * x).collect();
    let rhs = [
        b.clone(),
        easy,
        vec![0.0; 60],
        b.iter().map(|x| 1e-3 * x).collect(),
    ];
    let starts = [None, None, None, Some(b.clone())];
    let diag = a.diag().to_vec();
    let widths = Cell::new(Vec::new());
    let caps = [200, 200, 200, 4];
    let out = pcg_block(
        &Dense,
        |ids: &[usize], ps: &[&Vec<f64>]| {
            assert_eq!(ids.len(), ps.len());
            let mut w = widths.take();
            w.push(ids.to_vec());
            widths.set(w);
            Ok(ps.iter().map(|p| times(&a, p)).collect())
        },
        |_, r: &Vec<f64>, z: &mut Vec<f64>| {
            for ((z, r), d) in z.iter_mut().zip(r).zip(&diag) {
                *z = r / d;
            }
        },
        rhs.iter()
            .cloned()
            .zip(starts.clone())
            .map(|(rhs, start)| System { rhs, start })
            .collect(),
        |i| Rules {
            max_iter: caps[i],
            stop: |r: &Vec<f64>, _| Residual::at_most(max_abs(r), 1e-11),
            curvature: positive,
        },
    )
    .unwrap();
    for (i, o) in out.into_iter().enumerate() {
        let alone = solve(&a, &rhs[i], starts[i].clone(), 1e-11, caps[i]);
        match (o, alone) {
            (LinearOutcome::Converged(p), LinearOutcome::Converged(q)) if i < 3 => {
                assert_eq!((p.iterations, &p.x), (q.iterations, &q.x), "system {i}");
            }
            (
                LinearOutcome::Stopped(p, Halt::MaxIterations),
                LinearOutcome::Stopped(q, Halt::MaxIterations),
            ) if i == 3 => assert_eq!(p.x, q.x),
            other => panic!("system {i}: {other:?}"),
        }
    }
    let widths = widths.into_inner();
    assert_eq!(widths[0], vec![3], "only the system with a guess");
    assert_eq!(widths[1], vec![0, 1, 3], "the zero system never runs");
    assert_eq!(widths.last(), Some(&vec![0]), "the slowest ends alone");
}

/// A vector split into matrices is the same linear problem as the flat one.
#[test]
fn blocks_solve_the_flat_system() {
    let (a, b) = system(30);
    let split = |v: &[f64]| -> [Array2<f64>; 2] {
        let v = Array1::from_vec(v.to_vec());
        let part = |lo: usize, hi: usize, c: usize| {
            let p = v.slice(s![lo..hi]).to_vec();
            Array2::from_shape_vec(((hi - lo) / c, c), p).unwrap()
        };
        [part(0, 12, 3), part(12, 30, 2)]
    };
    let flat = |v: &[Array2<f64>; 2]| -> Vec<f64> { v.iter().flatten().copied().collect() };
    let diag = split(&a.diag().to_vec());
    let s = pcg(
        &Blocks::new(),
        |p: &[Array2<f64>; 2], ap: &mut [Array2<f64>; 2]| {
            *ap = split(&times(&a, &flat(p)));
            Ok(())
        },
        |r: &[Array2<f64>; 2], z: &mut [Array2<f64>; 2]| {
            divide_blocks(r, &[&diag[0], &diag[1]], z);
        },
        split(&b),
        None,
        Rules {
            max_iter: 100,
            stop: |r: &[Array2<f64>; 2], _| Residual::at_most(max_abs_blocks(r), 1e-11),
            curvature: positive,
        },
    )
    .unwrap()
    .converged("blocks")
    .unwrap();
    assert!(residual(&a, &flat(&s.x), &b) <= 1e-11 + 1e-13);
    let dense = converged(solve(&a, &b, None, 1e-11, 100));
    assert_eq!(s.iterations, dense.iterations);
}

/// NaN anywhere makes the size NaN, which meets no tolerance.
#[test]
fn a_nan_residual_is_never_small() {
    for v in [[f64::NAN, 1.0], [1.0, f64::NAN]] {
        assert!(!Residual::at_most(max_abs(&v), f64::INFINITY).met);
    }
    assert_eq!(max_abs(&[-3.0, 2.0]), 3.0);
}
