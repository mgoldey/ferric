//! [`ferric_solve::davidson_symmetric`] on matrices of known spectrum: every
//! restart rule, clustered and degenerate roots, every way of stopping, and the
//! same bits in memory and on disk for every thread count.

use ferric_core::FerricError;
use ferric_solve::{
    davidson_symmetric, davidson_symmetric_extended, ConvergedBy, Expand, Extension, FnOperator,
    Jacobi, MatrixOperator, NullDirection, Olsen, Outcome, Restart, RitzPairs, Stall,
    SymmetricOptions,
};
use ferric_tensors::store::Tier;
use ferric_testkit::matrices::{spectrum, with_spectrum};
use ndarray::{Array2, ArrayView1};

const N: usize = 90;
const SEED: u64 = 0x9E3779B97F4A7C15;

fn options(n_roots: usize) -> SymmetricOptions {
    SymmetricOptions {
        n_roots,
        n_track: n_roots,
        conv_tol: 1e-9,
        guard_tol: None,
        max_iter: 200,
        max_space: N,
        keep: 8,
        restart: Restart::CollapseThenExpand,
        expand: Expand::Unconverged,
        null_direction: NullDirection::Relative(1e-10),
        root_floor: None,
        accept_full_space: false,
        tier: Tier::Memory,
    }
}

fn unit(n: usize, k: usize) -> Vec<f64> {
    let mut e = vec![0.0; n];
    e[k] = 1.0;
    e
}

/// `count` start vectors: the unit vectors of the first indices, each with a
/// small part on every index.
fn starts(n: usize, count: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|k| {
            let mut v = unit(n, k);
            for (i, x) in v.iter_mut().enumerate() {
                *x += 0.01 * ((1 + k) as f64 * (i as f64 + 0.5)).sin();
            }
            v
        })
        .collect()
}

fn solve(a: &Array2<f64>, start: Vec<Vec<f64>>, opts: &SymmetricOptions) -> Outcome {
    let diag = a.diag().to_vec();
    let mut op = MatrixOperator::new(|x: &Array2<f64>| Ok(a.dot(x)));
    davidson_symmetric(&mut op, &Jacobi(&diag), start, opts).unwrap()
}

/// Rounding of the matrix, its product and the small eigenproblem.
fn floor(w: &[f64]) -> f64 {
    let norm = w.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    10.0 * w.len() as f64 * f64::EPSILON * norm
}

/// The pairs are the lowest of `w` (ascending), orthonormal, and their reported
/// residuals are the true ones. A Ritz value is within its residual norm of an
/// eigenvalue; the list, counted with multiplicity, is within the largest.
fn check_pairs(case: &str, a: &Array2<f64>, w: &[f64], p: &RitzPairs, tol: f64) {
    let fl = floor(w);
    for (k, v) in p.vectors.iter().enumerate() {
        let x = ArrayView1::from(v);
        let r = &a.dot(&x) - &(p.eigenvalues[k] * &x);
        let rn = r.dot(&r).sqrt();
        assert!(p.residuals[k] <= tol, "{case} root {k}: {}", p.residuals[k]);
        assert!(
            (rn - p.residuals[k]).abs() <= fl,
            "{case} root {k}: true residual {rn:e}, reported {:e}",
            p.residuals[k]
        );
        let bar = p.residuals.iter().fold(0.0_f64, |m, &r| m.max(r)) * 2.0 + fl;
        let de = (p.eigenvalues[k] - w[k]).abs();
        assert!(de <= bar, "{case} root {k}: off by {de:e}, bar {bar:e}");
        for (j, u) in p.vectors.iter().enumerate() {
            let s = x.dot(&ArrayView1::from(u)) - f64::from(u8::from(j == k));
            assert!(s.abs() < 1e-12, "{case}: <{k}|{j}> - delta = {s:e}");
        }
    }
}

/// Spread, clustered (1e-3 apart) and exactly degenerate roots, with each
/// restart rule, with and without restarts.
#[test]
fn known_spectra_with_every_restart_rule() {
    let spectra = [
        spectrum(N, 6, |k| -0.3 + 0.1 * k as f64, 0.4, 0.03),
        spectrum(N, 6, |k| 0.2 + 1e-3 * k as f64, 0.4, 0.03),
        spectrum(N, 6, |k| 0.2 + 0.05 * (k / 2) as f64, 0.4, 0.03),
    ];
    for (name, w) in ["spread", "cluster", "degenerate"].iter().zip(&spectra) {
        let a = with_spectrum(w, 0.03, SEED);
        for restart in [
            Restart::CollapseThenExpand,
            Restart::ExpandThenCollapse,
            Restart::FillThenCollapse,
        ] {
            for max_space in [N, 16] {
                let opts = SymmetricOptions {
                    restart,
                    max_space,
                    ..options(4)
                };
                let case = format!("{name} {restart:?} max_space {max_space}");
                match solve(&a, starts(N, 8), &opts) {
                    Outcome::Converged(p, ConvergedBy::Residual) => {
                        assert_eq!(p.eigenvalues.len(), 4, "{case}");
                        assert_eq!(p.restarts > 0, max_space == 16, "{case}: {}", p.restarts);
                        check_pairs(&case, &a, w, &p, opts.conv_tol);
                    }
                    other => panic!("{case}: {other:?}"),
                }
            }
        }
    }
}

/// `A x = D x + u (u·x) + t (x_(i-1) + x_(i+1))`, `D_k` rising from 0.3: a long
/// operator without a matrix. Serial, so the solver is all that could depend on
/// the threads. The neighbour coupling `t` is as large as the spacing of the
/// lowest `D_k`: without it the Olsen correction all but solves the rest (a
/// diagonal plus a rank-one term) and the solve ends in six iterations.
fn long_operator(x: &[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError> {
    let u = |i: usize| 0.02 * (0.7 * i as f64).cos() / (1.0 + 1e-3 * i as f64);
    Ok(x.iter()
        .map(|v| {
            let s: f64 = v.iter().enumerate().map(|(i, x)| u(i) * x).sum();
            v.iter()
                .enumerate()
                .map(|(i, x)| {
                    let near = if i > 0 { v[i - 1] } else { 0.0 } + v.get(i + 1).unwrap_or(&0.0);
                    long_diag(i) * x + u(i) * s + 0.05 * near
                })
                .collect()
        })
        .collect())
}

fn long_diag(i: usize) -> f64 {
    0.3 + 0.05 * (i as f64).sqrt()
}

/// Memory and disk, one thread and four: identical bits in every value, vector
/// and residual, for vectors shorter and longer than the length at which the
/// passes go parallel, across restarts, for a solve cut off by its cap too.
#[test]
fn storage_tier_and_thread_count_do_not_change_a_bit() {
    let run = |dim: usize, tier: Tier, threads: usize| {
        let diag: Vec<f64> = (0..dim).map(long_diag).collect();
        let opts = SymmetricOptions {
            max_space: 9,
            keep: 3,
            max_iter: 8,
            conv_tol: 1e-13,
            tier,
            ..options(3)
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let out = pool.install(|| {
            let mut op = FnOperator::new(long_operator);
            davidson_symmetric(&mut op, &Olsen(&diag), starts(dim, 4), &opts).unwrap()
        });
        match out {
            Outcome::Unconverged(u) => {
                assert_eq!(u.reason, Stall::MaxIterations);
                assert!(u.best.restarts > 0, "no restart was tested");
                u.best
            }
            Outcome::Converged(..) => panic!("the cap was meant to stop this"),
        }
    };
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for dim in [1003, 40_003] {
        let want = run(dim, Tier::Memory, 1);
        for (tier, threads) in [(Tier::Memory, 4), (Tier::Disk, 1), (Tier::Disk, 4)] {
            let got = run(dim, tier, threads);
            let case = format!("dim {dim}, {tier:?}, {threads} threads");
            assert_eq!(bits(&got.eigenvalues), bits(&want.eigenvalues), "{case}");
            assert_eq!(bits(&got.residuals), bits(&want.residuals), "{case}");
            for (g, w) in got.vectors.iter().zip(&want.vectors) {
                assert!(bits(g) == bits(w), "{case}: a vector differs");
            }
        }
    }
}

/// A subspace that cannot grow is a stall with its reason, never converged: here
/// the absolute cut drops corrections shorter than 1e-3 while the tolerance is
/// 1e-9. The best value is still an upper bound.
#[test]
fn a_stall_is_unconverged_with_its_reason() {
    let w = spectrum(N, 6, |k| -0.3 + 0.1 * k as f64, 0.4, 0.03);
    let a = with_spectrum(&w, 0.03, SEED);
    let opts = SymmetricOptions {
        null_direction: NullDirection::Absolute(1e-3),
        ..options(1)
    };
    let Outcome::Unconverged(u) = solve(&a, starts(N, 1), &opts) else {
        panic!("reported as converged");
    };
    assert!(
        matches!(u.reason, Stall::NoNewDirection { space, dim: N } if space < N),
        "{:?}",
        u.reason
    );
    assert!(u.best.residuals[0] > opts.conv_tol);
    assert!(u.best.eigenvalues[0] >= w[0] - floor(&w));
    let err = Outcome::Unconverged(u).converged("test").unwrap_err();
    assert!(format!("{err}").contains("cannot grow"), "{err}");
}

/// An operator that never leaves the block of its start vector gives that
/// block's roots only; asking for more is a stall that says how many there are.
#[test]
fn too_few_reachable_roots_is_a_stall() {
    // {0, 1} is a block with eigenvalues 0.5 and 1.5.
    let mut a = Array2::from_diag(&ndarray::array![1.0, 1.0, 0.1, 2.0, 3.0]);
    (a[(0, 1)], a[(1, 0)]) = (0.5, 0.5);
    let opts = SymmetricOptions {
        max_space: 5,
        keep: 1,
        ..options(3)
    };
    let Outcome::Unconverged(u) = solve(&a, vec![unit(5, 0)], &opts) else {
        panic!("reported as converged");
    };
    let want = Stall::TooFewRoots {
        found: 2,
        wanted: 3,
    };
    assert_eq!(u.reason, want);
    assert!((u.best.eigenvalues[0] - 0.5).abs() < 1e-14);
    assert!((u.best.eigenvalues[1] - 1.5).abs() < 1e-14);
}

/// The iteration cap stops at that iteration, unconverged; 0 is read as 1.
#[test]
fn the_iteration_cap_is_unconverged() {
    let w = spectrum(N, 6, |k| -0.3 + 0.1 * k as f64, 0.4, 0.03);
    let a = with_spectrum(&w, 0.03, SEED);
    for (max_iter, taken) in [(3, 3), (0, 1)] {
        let opts = SymmetricOptions {
            max_iter,
            ..options(2)
        };
        let Outcome::Unconverged(u) = solve(&a, starts(N, 4), &opts) else {
            panic!("reported as converged");
        };
        assert_eq!(u.reason, Stall::MaxIterations);
        assert_eq!(u.best.iterations, taken);
        for (k, e) in u.best.eigenvalues.iter().enumerate() {
            assert!(*e >= w[k] - floor(&w), "root {k} is not an upper bound");
        }
        let err = Outcome::Unconverged(u).converged("test").unwrap_err();
        assert!(format!("{err}").contains("did not converge"), "{err}");
    }
}

/// A solve stopped by its iteration cap goes on from where it was: the roots are
/// the exact ones, `extended` says so, the products of the first part are not
/// repeated, and the bits do not depend on the tier. A second cap that is
/// missed too is still unconverged.
#[test]
fn an_extension_continues_the_same_solve() {
    let w = spectrum(N, 6, |k| -0.3 + 0.1 * k as f64, 0.4, 0.03);
    let a = with_spectrum(&w, 0.03, SEED);
    let diag = a.diag().to_vec();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for restart in [
        Restart::CollapseThenExpand,
        Restart::ExpandThenCollapse,
        Restart::FillThenCollapse,
    ] {
        let short = SymmetricOptions {
            max_iter: 5,
            max_space: 12,
            restart,
            ..options(2)
        };
        let run = |opts: &SymmetricOptions, extension: Option<Extension>| {
            let mut applied = 0;
            let mut op = MatrixOperator::new(|x: &Array2<f64>| {
                applied += x.ncols();
                Ok(a.dot(x))
            });
            let p = Jacobi(&diag);
            let got = match extension {
                None => davidson_symmetric(&mut op, &p, starts(N, 4), opts),
                Some(e) => davidson_symmetric_extended(&mut op, &p, starts(N, 4), opts, e),
            };
            (got.unwrap(), applied)
        };
        // Premise: the first limits are too small.
        let (first, _) = run(&short, None);
        let Outcome::Unconverged(first) = first else {
            panic!("{restart:?}: converged within 5 iterations");
        };
        assert!(!first.best.extended);

        let more = Extension {
            max_iter: 200,
            max_space: 24,
        };
        let (got, applied) = run(&short, Some(more));
        let Outcome::Converged(got, ConvergedBy::Residual) = got else {
            panic!("{restart:?}: {got:?}");
        };
        assert!(got.extended && got.iterations > 5, "{restart:?}");
        assert_eq!(got.products, applied, "{restart:?}");
        check_pairs(&format!("{restart:?}"), &a, &w, &got, short.conv_tol);
        let on_disk = SymmetricOptions {
            tier: Tier::Disk,
            ..short
        };
        let (disk, _) = run(&on_disk, Some(more));
        let disk = disk.converged("disk").unwrap();
        assert!(
            bits(&disk.eigenvalues) == bits(&got.eigenvalues),
            "{restart:?}"
        );
        assert!(
            bits(&disk.vectors[0]) == bits(&got.vectors[0]),
            "{restart:?}"
        );

        // Not needed: the plain solve's bits.
        let enough = SymmetricOptions {
            max_iter: 200,
            ..short
        };
        let plain = run(&enough, None).0.converged("plain").unwrap();
        let same = run(&enough, Some(more)).0.converged("plain").unwrap();
        assert!(!same.extended);
        assert!(
            bits(&same.vectors[0]) == bits(&plain.vectors[0]),
            "{restart:?}"
        );

        // Missed twice.
        let little = Extension {
            max_iter: 6,
            max_space: 24,
        };
        let Outcome::Unconverged(u) = run(&short, Some(little)).0 else {
            panic!("{restart:?}: converged within 6 iterations");
        };
        assert_eq!(u.reason, Stall::MaxIterations);
        assert_eq!(u.best.iterations, 6);
        assert!(u.best.extended);
    }
}

/// The memory an extended solve is charged: both histories at the larger size,
/// one at the former size during the copy, and the tracked pairs.
#[test]
fn the_extension_charge_is_its_largest_holding() {
    let opts = SymmetricOptions {
        max_space: 12,
        ..options(2)
    };
    let held = |cap| ferric_tensors::store::VecHistory::capacity_elems(cap, N);
    let peak = |max_space| {
        Extension {
            max_iter: 1,
            max_space,
        }
        .peak_elems(&opts, N)
    };
    assert_eq!(peak(24), 2 * held(24) + held(12) + 5 * N);
    // No growth, no copy; the dimension is the largest subspace.
    assert_eq!(peak(12), 2 * held(12) + 5 * N);
    assert_eq!(peak(10 * N), 2 * held(N) + held(12) + 5 * N);
}

/// With a tolerance no residual meets, the whole space is accepted when asked
/// for, with the exact roots, and is a stall otherwise.
#[test]
fn the_whole_space_is_exact_and_accepted_only_on_request() {
    let w = spectrum(10, 0, |_| 0.0, -0.4, 0.17);
    let a = with_spectrum(&w, 0.4, SEED);
    for accept_full_space in [true, false] {
        let opts = SymmetricOptions {
            conv_tol: 1e-300,
            max_space: 10,
            keep: 3,
            accept_full_space,
            ..options(3)
        };
        let best = match solve(&a, starts(10, 4), &opts) {
            Outcome::Converged(p, ConvergedBy::FullSpace) if accept_full_space => p,
            Outcome::Unconverged(u) if !accept_full_space => {
                assert_eq!(u.reason, Stall::NoNewDirection { space: 10, dim: 10 });
                u.best
            }
            other => panic!("accept {accept_full_space}: {other:?}"),
        };
        for k in 0..3 {
            let de = (best.eigenvalues[k] - w[k]).abs();
            assert!(de <= floor(&w), "root {k}: off by {de:e}");
        }
    }
}

/// Every root asked for: no iteration, `dim` products, the spectrum of an
/// independent solve, a start vector inside a block notwithstanding. The
/// tolerance, the root floor and an operator that is not symmetric are judged
/// as in an iterated solve; one root less is iterated.
#[test]
fn a_request_for_every_root_is_one_dense_solve() {
    let n = 30;
    let w = spectrum(n, 0, |_| 0.0, -0.4, 0.17);
    let a = with_spectrum(&w, 0.4, SEED);
    let (reference, _) =
        ferric_core::linalg::eigh_dc(&a, ferric_core::linalg::Uplo::Lower).unwrap();
    let fl = floor(&w);
    for n_roots in [n, n + 3] {
        for count in [1, 4] {
            let opts = SymmetricOptions {
                conv_tol: fl,
                ..options(n_roots)
            };
            let Outcome::Converged(p, by) = solve(&a, starts(n, count), &opts) else {
                panic!("{n_roots} roots from {count}: not converged");
            };
            assert_eq!(by, ConvergedBy::FullSpace);
            assert_eq!((p.iterations, p.products, p.restarts), (1, n, 0));
            check_pairs("every root", &a, &w, &p, fl);
            for (e, e0) in p.eigenvalues.iter().zip(&reference) {
                assert!((e - e0).abs() <= fl, "{e} vs {e0}");
            }
        }
    }
    let d = Array2::from_diag(&ndarray::Array1::from(w.clone()));
    let Outcome::Converged(p, _) = solve(&d, vec![unit(n, 0)], &options(n)) else {
        panic!("not converged from one unit vector");
    };
    check_pairs("one unit vector", &d, &w, &p, fl);

    let strict = SymmetricOptions {
        conv_tol: 0.0,
        ..options(n)
    };
    let Outcome::Unconverged(u) = solve(&a, starts(n, 1), &strict) else {
        panic!("a tolerance of zero was met");
    };
    assert_eq!(u.reason, Stall::NoNewDirection { space: n, dim: n });
    let accept = SymmetricOptions {
        accept_full_space: true,
        ..strict
    };
    assert!(matches!(
        solve(&a, starts(n, 1), &accept),
        Outcome::Converged(_, ConvergedBy::FullSpace)
    ));
    // The averaged matrix is solved, and the residuals are those of `a`.
    let mut skew = a.clone();
    skew[(0, n - 1)] += 1e-3;
    skew[(n - 1, 0)] -= 1e-3;
    let Outcome::Unconverged(u) = solve(&skew, starts(n, 1), &options(n)) else {
        panic!("the asymmetry of the operator was hidden");
    };
    assert!((u.best.eigenvalues[0] - w[0]).abs() <= fl);
    assert!(u.best.residuals.iter().any(|&r| r > 1e-5));

    let above = w.iter().filter(|&&x| x > 0.0).count();
    let floored = SymmetricOptions {
        root_floor: Some(0.0),
        ..options(n)
    };
    let Outcome::Unconverged(u) = solve(&a, starts(n, 1), &floored) else {
        panic!("roots below the floor were counted");
    };
    let (found, wanted) = (above, n);
    assert_eq!(u.reason, Stall::TooFewRoots { found, wanted });

    let Outcome::Converged(p, _) = solve(&a, starts(n, 4), &options(n - 1)) else {
        panic!("not converged");
    };
    assert!(p.iterations > 1);
}

/// Broken operators and start vectors are errors.
#[test]
fn broken_input_is_an_error() {
    let diag = [1.0, 2.0, 3.0, 4.0];
    let opts = SymmetricOptions {
        max_space: 4,
        keep: 1,
        ..options(1)
    };
    let run = |f: fn(&[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError>, start: Vec<Vec<f64>>| {
        davidson_symmetric(&mut FnOperator::new(f), &Jacobi(&diag), start, &opts)
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    fn copy(x: &[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError> {
        Ok(x.iter().map(|v| v.to_vec()).collect())
    }
    let nan = run(|x| Ok(vec![vec![f64::NAN; 4]; x.len()]), vec![unit(4, 0)]);
    assert!(nan.contains("not finite"), "{nan}");
    let count = run(|_| Ok(Vec::new()), vec![unit(4, 0)]);
    assert!(count.contains("returned 0 images"), "{count}");
    let short = run(|x| Ok(vec![vec![1.0; 3]; x.len()]), vec![unit(4, 0)]);
    assert!(short.contains("images"), "{short}");
    let zero = run(copy, vec![vec![0.0; 4]]);
    assert!(zero.contains("zero or not finite"), "{zero}");
    let ragged = run(copy, vec![unit(4, 0), unit(3, 0)]);
    assert!(ragged.contains("differ in length"), "{ragged}");
    let none = run(copy, Vec::new());
    assert!(none.contains("no start vector"), "{none}");
}

/// The looser tolerance holds for the root that is only followed: it ends the
/// solve earlier and the returned pair still meets the strict one.
///
/// MUTATION: reading `conv_tol` for every root: RED (no fewer products).
/// Reading the guard for the returned root: RED (its residual).
#[test]
fn the_guard_tolerance_applies_to_the_followed_root_only() {
    let a = with_spectrum(
        &spectrum(N, 3, |k| 1.0 + 0.3 * k as f64, 4.0, 0.5),
        0.1,
        SEED,
    );
    let diag = a.diag().to_vec();
    let start = || vec![unit(N, 0), ferric_solve::dense_start(N)];
    let run = |guard_tol| {
        let opts = SymmetricOptions {
            n_track: 2,
            guard_tol,
            keep: 2,
            ..options(1)
        };
        let mut op = FnOperator::new(|x: &[&[f64]]| {
            Ok(x.iter()
                .map(|v| a.dot(&ArrayView1::from(*v)).to_vec())
                .collect())
        });
        davidson_symmetric(&mut op, &Jacobi(&diag), start(), &opts)
            .unwrap()
            .converged("guard")
            .unwrap()
    };
    let (strict, loose) = (run(None), run(Some(1e-2)));
    assert!(
        loose.products < strict.products,
        "{} {}",
        loose.products,
        strict.products
    );
    assert!(loose.residuals[0] <= 1e-9 && loose.residuals[1] <= 1e-2);
    assert!(loose.residuals[1] > 1e-9, "the guard changed nothing");
    assert_eq!(loose.eigenvalues.len(), 1);
    assert!((loose.eigenvalues[0] - strict.eigenvalues[0]).abs() < 1e-12);
}
