//! [`lanczos`](ferric_solve::lanczos()) on matrices of known spectrum and
//! against the loops `ferric_rpa::lanczos` had, block for block.

#[path = "former/lanczos.rs"]
#[allow(dead_code)]
mod former;

use ferric_core::FerricError;
use ferric_solve::{
    lanczos, ConvergedBy, LanczosOptions, MatrixOperator, Outcome, RitzPairs, Stall, Unconverged,
    Wanted, DEFAULT_PANEL_BYTES,
};
use ferric_tensors::store::Tier;
use ferric_testkit::matrices::with_spectrum;
use ndarray::{s, Array2};

const N: usize = 120;

/// `n` vectors of full rank with components on every eigenvector.
fn start(dim: usize, n: usize) -> Array2<f64> {
    let w: Vec<f64> = (1..=dim).map(|k| k as f64).collect();
    let a = with_spectrum(&w, 1.0, 0x243F_6A88_85A3_08D3);
    a.slice(s![.., ..n]).to_owned()
}

fn columns(a: &Array2<f64>) -> Vec<Vec<f64>> {
    a.columns().into_iter().map(|c| c.to_vec()).collect()
}

/// Eigenvalues falling from 5 towards 1, and the matrix.
fn dielectric() -> (Vec<f64>, Array2<f64>) {
    let w: Vec<f64> = (0..N)
        .map(|k| 1.0 + 4.0 * ((N - k) as f64 / N as f64).powi(6))
        .collect();
    let a = with_spectrum(&w, 1.0, 0x9E37_79B9_7F4A_7C15);
    (w, a)
}

fn options(wanted: Wanted, conv_tol: f64, max_iter: usize) -> LanczosOptions {
    LanczosOptions {
        wanted,
        conv_tol,
        max_iter,
        tier: Tier::Memory,
        panel_bytes: DEFAULT_PANEL_BYTES,
    }
}

fn farthest(count: usize) -> Wanted {
    Wanted::Farthest { centre: 1.0, count }
}

fn solve(a: &Array2<f64>, start: &Array2<f64>, opts: &LanczosOptions) -> Outcome {
    let mut op = MatrixOperator::new(|x: &Array2<f64>| Ok(a.dot(x)));
    lanczos(&mut op, columns(start), opts).unwrap()
}

fn converged(o: Outcome) -> (RitzPairs, ConvergedBy) {
    match o {
        Outcome::Converged(p, by) => (p, by),
        Outcome::Unconverged(u) => panic!("{:?} after {}", u.reason, u.best.iterations),
    }
}

fn unconverged(o: Outcome) -> Unconverged {
    match o {
        Outcome::Unconverged(u) => u,
        Outcome::Converged(p, by) => panic!("converged ({by:?}) in {}", p.iterations),
    }
}

/// Eigenvalues within the residual of the known ones, and the residual that is
/// reported equal to `‖A x − θ x‖`: `n ε ‖A‖` of rounding, with room.
fn check(p: &RitzPairs, a: &Array2<f64>, w: &[f64]) {
    let rounding = 8.0 * a.nrows() as f64 * f64::EPSILON * w[0].abs().max(1.0);
    let x = p.columns(a.nrows());
    let ax = a.dot(&x);
    for (k, (&t, &r)) in p.eigenvalues.iter().zip(&p.residuals).enumerate() {
        assert!((t - w[k]).abs() <= r + rounding, "{k}: {t} vs {}", w[k]);
        let d = &ax.column(k) - &(t * &x.column(k));
        let truth = d.dot(&d).sqrt();
        assert!((truth - r).abs() <= rounding, "{k}: {r:e} for {truth:e}");
    }
}

/// The former loops' blocks and roots. `max_iter` counts block products here;
/// the former loops ran one more than theirs.
#[test]
fn known_pairs_in_the_former_solvers_blocks() {
    let (w, a) = dielectric();
    let tol = 1e-8;
    for (block, count) in [(6, 8), (4, 10)] {
        let seed = start(N, block);
        let (got, by) = converged(solve(&a, &seed, &options(farthest(count), tol, 61)));
        assert_eq!(by, ConvergedBy::Residual);
        check(&got, &a, &w);
        let old =
            former::block_krylov_loop(seed, &|x: &Array2<f64>| a.dot(x), count, 60, tol, false)
                .unwrap();
        assert!(old.converged && got.iterations > 2);
        assert_eq!(got.iterations, old.block_iterations, "block {block}");
        assert_eq!(got.products, old.subspace_dim, "block {block}");
        for (e, e0) in got.eigenvalues.iter().zip(&old.eigenvalues) {
            assert!((e - e0).abs() <= 2.0 * tol);
        }
    }
    let beyond = Wanted::Beyond {
        centre: 1.0,
        distance: 2.0,
    };
    let seed = start(N, 5);
    let (got, _) = converged(solve(&a, &seed, &options(beyond, tol, 61)));
    check(&got, &a, &w);
    assert_eq!(
        got.eigenvalues.len(),
        w.iter().filter(|&&x| x > 3.0).count()
    );
    let old = former::lanczos_targeted_iterations(seed, |x| a.dot(x), 2.0, 60, tol, false).unwrap();
    assert_eq!(got.iterations, old.block_iterations);
    assert_eq!(got.eigenvalues.len(), old.eigenvalues.len());
}

/// At one panel for the whole basis, at one that splits it unevenly and at one
/// vector at a time; the thread count is no part of the bits either. The panel
/// decides the rounding only: the same iterations, and the same pairs.
#[test]
fn the_tiers_and_threads_give_the_same_bits() {
    let (w, a) = dielectric();
    let run = |tier, panel_bytes, threads| {
        let opts = LanczosOptions {
            tier,
            panel_bytes,
            ..options(farthest(8), 1e-8, 61)
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| converged(solve(&a, &start(N, 6), &opts)).0)
    };
    let whole = run(Tier::Memory, DEFAULT_PANEL_BYTES, 1);
    for panel_bytes in [DEFAULT_PANEL_BYTES, 7 * 8 * N, 0] {
        let mem = run(Tier::Memory, panel_bytes, 1);
        for other in [
            run(Tier::Memory, panel_bytes, 3),
            run(Tier::Disk, panel_bytes, 3),
        ] {
            assert_eq!(mem.iterations, other.iterations);
            assert_eq!(mem.eigenvalues, other.eigenvalues);
            assert_eq!(mem.vectors, other.vectors);
        }
        assert_eq!(mem.iterations, whole.iterations, "{panel_bytes}");
        check(&mem, &a, &w);
        // Orthonormal, however the basis was cut.
        let x = mem.columns(N);
        let off = x.t().dot(&x) - Array2::<f64>::eye(x.ncols());
        assert!(off.iter().all(|d| d.abs() <= 8.0 * N as f64 * f64::EPSILON));
    }
}

/// The cap is named, with what is missing.
#[test]
fn a_capped_solve_is_unconverged_and_says_what_is_missing() {
    let (_, a) = dielectric();
    let opts = options(farthest(8), 1e-8, 3);
    let u = unconverged(solve(&a, &start(N, 6), &opts));
    assert_eq!(u.reason, Stall::MaxIterations);
    assert_eq!((u.best.iterations, u.best.products), (3, 18));
    let e = opts.error(&u).to_string();
    assert!(e.contains("residual is above"), "{e}");
    // Three vectors for eight pairs, at a tolerance everything meets.
    let opts = options(farthest(8), 1e3, 1);
    let u = unconverged(solve(&a, &start(N, 3), &opts));
    assert_eq!(u.best.eigenvalues.len(), 3);
    let e = opts.error(&u).to_string();
    assert!(
        e.contains("3 of the 8") && e.contains("for the count"),
        "{e}"
    );
}

/// A block that does not divide the dimension still fills the space, with a
/// narrower last block, and is then exact whatever the tolerance.
#[test]
fn a_full_space_is_converged() {
    let n = 40;
    let w: Vec<f64> = (0..n).map(|k| (n + 1 - k) as f64).collect();
    let up: Vec<f64> = w.iter().rev().copied().collect();
    let a = with_spectrum(&up, 1.0, 7);
    let (got, by) = converged(solve(
        &a,
        &start(n, 7),
        &options(farthest(n - 1), 1e-300, 50),
    ));
    assert_eq!(by, ConvergedBy::FullSpace);
    assert_eq!((got.iterations, got.products), (6, n));
    check(&got, &a, &w);
}

/// Every pair asked for: no iteration, one product per dimension in blocks no
/// wider than the start, and the spectrum of an independent solve. A single
/// start vector inside an invariant subspace is no obstacle, and one pair less
/// is iterated.
#[test]
fn a_request_for_every_pair_is_one_dense_solve() {
    let n = 40;
    let w: Vec<f64> = (0..n).map(|k| (n + 1 - k) as f64).collect();
    let up: Vec<f64> = w.iter().rev().copied().collect();
    let a = with_spectrum(&up, 1.0, 7);
    let (reference, _) =
        ferric_core::linalg::eigh_dc(&a, ferric_core::linalg::Uplo::Lower).unwrap();
    let run = |a: &Array2<f64>, seed: &Array2<f64>, count, tier| {
        let (mut applied, mut widest) = (0, 0);
        let mut op = MatrixOperator::new(|x: &Array2<f64>| {
            applied += x.ncols();
            widest = widest.max(x.ncols());
            Ok(a.dot(x))
        });
        let opts = LanczosOptions {
            tier,
            ..options(farthest(count), 1e-300, 50)
        };
        let out = lanczos(&mut op, columns(seed), &opts).unwrap();
        (out, applied, widest)
    };
    for (count, block, tier) in [
        (n, 1, Tier::Memory),
        (n, 7, Tier::Disk),
        (n + 5, 7, Tier::Memory),
    ] {
        let (out, applied, widest) = run(&a, &start(n, block), count, tier);
        let (got, by) = converged(out);
        assert_eq!(by, ConvergedBy::FullSpace);
        assert_eq!((got.iterations, got.products), (1, n));
        assert_eq!((applied, widest), (n, block));
        assert_eq!((got.eigenvalues.len(), got.residuals.len()), (n, n));
        check(&got, &a, &w);
        let rounding = 8.0 * n as f64 * f64::EPSILON * w[0];
        for (e, e0) in got.eigenvalues.iter().zip(reference.iter().rev()) {
            assert!((e - e0).abs() <= rounding, "{e} vs {e0}");
        }
    }
    // e_0 is an eigenvector of a diagonal matrix.
    let d = Array2::from_diag(&ndarray::Array1::from(w.clone()));
    let e0 = Array2::from_shape_fn((n, 1), |(i, _)| f64::from(u8::from(i == 0)));
    let (out, ..) = run(&d, &e0, n, Tier::Memory);
    check(&converged(out).0, &d, &w);
    let (out, ..) = run(&d, &e0, n - 1, Tier::Memory);
    assert!(matches!(
        unconverged(out).reason,
        Stall::TooFewRoots { found: 1, .. }
    ));
    let (out, ..) = run(&a, &start(n, 7), n - 1, Tier::Memory);
    assert!(converged(out).0.iterations > 1);
}

/// An invariant subspace smaller than the request is not a converged answer,
/// although its pairs are exact; for a request without a count it is.
#[test]
fn an_invariant_subspace_with_too_few_pairs_is_unconverged() {
    let n = 30;
    let a = Array2::from_diag(&ndarray::Array1::from_shape_fn(n, |k| (k + 2) as f64));
    let seed = Array2::from_shape_fn((n, 6), |(i, j)| f64::from(u8::from(i == j)));
    let opts = options(farthest(10), 1e-10, 50);
    let u = unconverged(solve(&a, &seed, &opts));
    let (found, wanted) = (6, 10);
    assert_eq!(u.reason, Stall::TooFewRoots { found, wanted });
    assert!(u.best.residuals.iter().all(|&r| r == 0.0));
    let e = opts.error(&u).to_string();
    assert!(
        e.contains("6 of the 10") && e.contains("other vectors"),
        "{e}"
    );
    let beyond = Wanted::Beyond {
        centre: 1.0,
        distance: 4.5,
    };
    let (got, _) = converged(solve(&a, &seed, &options(beyond, 1e-10, 50)));
    assert_eq!(got.eigenvalues, [7.0, 6.0]);
}

/// Four start vectors of rank two are a block of two: replacing the dependent
/// ones by arbitrary directions would break the residual formula.
#[test]
fn dependent_start_vectors_are_dropped() {
    let (w, a) = dielectric();
    let two = start(N, 2);
    let four = Array2::from_shape_fn((N, 4), |(i, j)| two[(i, j % 2)] * (1 + j) as f64);
    let opts = options(farthest(2), 1e-8, 61);
    let (x, _) = converged(solve(&a, &two, &opts));
    let (y, _) = converged(solve(&a, &four, &opts));
    check(&y, &a, &w);
    assert_eq!((x.iterations, x.products), (y.iterations, y.products));
}

#[test]
fn bad_input_and_bad_products_are_errors() {
    let opts = options(farthest(2), 1e-8, 5);
    let a = Array2::<f64>::eye(6);
    let mut op = MatrixOperator::new(|x: &Array2<f64>| Ok(a.dot(x)));
    for bad in [vec![], vec![vec![0.0; 6]], vec![vec![1.0; 6], vec![1.0; 5]]] {
        assert!(lanczos(&mut op, bad, &opts).is_err());
    }
    let start = || vec![vec![1.0; 6]];
    let mut nan = MatrixOperator::new(|x: &Array2<f64>| Ok(x * f64::NAN));
    let e = lanczos(&mut nan, start(), &opts).unwrap_err();
    assert!(e.to_string().contains("not finite"), "{e}");
    let mut fails = MatrixOperator::new(|_: &Array2<f64>| Err(FerricError::General("mine".into())));
    let e = lanczos(&mut fails, start(), &opts).unwrap_err();
    assert!(e.to_string().contains("mine"), "{e}");
}
