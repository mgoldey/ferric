//! The CI Davidson on `ferric_solve` against the solver ferric-ci had before it:
//! the same root, iteration count and number of sigma calls, with and without
//! restarts, from both kinds of start, and on a solve that runs out of
//! iterations. The former solver is kept only here (its long-vector kernels
//! written serially, which its fixed-chunk reductions made equivalent).

use ferric_ci::davidson::{davidson_lowest_from, CiDavidsonResult};
use ferric_core::FerricError;
use ferric_testkit::matrices::{spectrum, with_spectrum};
use ndarray::Array2;
use ndarray_linalg::{Eigh, UPLO};
use std::cell::Cell;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.chunks(4096)
        .zip(b.chunks(4096))
        .map(|(x, y)| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>())
        .sum()
}

fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (a, b) in y.iter_mut().zip(x) {
        *a += alpha * b;
    }
}

fn scale_down(x: &mut [f64], s: f64) {
    x.iter_mut().for_each(|e| *e /= s);
}

fn ritz(y: &[f64], v: &[Vec<f64>], hv: &[Vec<f64>], x: &mut [f64], hx: &mut [f64]) {
    for (i, &yi) in y.iter().enumerate() {
        axpy(yi, &v[i], x);
        axpy(yi, &hv[i], hx);
    }
}

fn former<F>(
    ndet: usize,
    matvec: F,
    diag: &[f64],
    guess: Option<&[f64]>,
    conv_thresh: f64,
    max_subspace: usize,
    max_iter: usize,
) -> Result<CiDavidsonResult, FerricError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    if ndet == 0 {
        return Err(FerricError::General(
            "CI Davidson: empty determinant space".to_string(),
        ));
    }
    if ndet == 1 {
        let e = diag[0];
        return Ok(CiDavidsonResult {
            eigenvalue: e,
            eigenvector: vec![1.0],
            iterations: 0,
            converged: true,
        });
    }

    let max_sub = max_subspace.max(2).min(ndet);

    let mut lowest = 0usize;
    for (i, &d) in diag.iter().enumerate() {
        if d < diag[lowest] {
            lowest = i;
        }
    }

    let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(max_sub);
    let mut hv_basis: Vec<Vec<f64>> = Vec::with_capacity(max_sub);
    let mut g = Array2::<f64>::zeros((max_sub, max_sub));
    let push_column = |g: &mut Array2<f64>, v_basis: &[Vec<f64>], hv_j: &[f64]| {
        let j = v_basis.len() - 1;
        for (i, v) in v_basis.iter().enumerate() {
            let val = dot(v, hv_j);
            g[(i, j)] = val;
            g[(j, i)] = val;
        }
    };

    let start: Vec<f64> = match guess {
        Some(g)
            if g.len() == ndet
                && g.iter().all(|x| x.is_finite())
                && g.iter().any(|&x| x != 0.0) =>
        {
            let nrm = g.iter().map(|x| x * x).sum::<f64>().sqrt();
            g.iter().map(|x| x / nrm).collect()
        }
        _ => {
            let mut v = vec![0.0f64; ndet];
            v[lowest] = 1.0;
            v
        }
    };
    v_basis.push(start.clone());

    let mut theta = diag[lowest];
    let mut best_vec = start;
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..max_iter {
        iters = iter + 1;
        while hv_basis.len() < v_basis.len() {
            let idx = hv_basis.len();
            let hv = matvec(&v_basis[idx]);
            push_column(&mut g, &v_basis[..=idx], &hv);
            hv_basis.push(hv);
        }

        let m = v_basis.len();
        let (evals, evecs) = Array2::from_shape_fn((m, m), |(i, j)| g[(i, j)])
            .eigh(UPLO::Upper)
            .map_err(|e| FerricError::General(format!("CI Davidson eigh failed: {e}")))?;
        theta = evals[0];
        let y: Vec<f64> = evecs.column(0).to_vec();

        let mut x = vec![0.0f64; ndet];
        let mut hx = vec![0.0f64; ndet];
        ritz(&y, &v_basis, &hv_basis, &mut x, &mut hx);
        best_vec.copy_from_slice(&x);

        let mut t = vec![0.0f64; ndet];
        for ((r, a), h) in t.iter_mut().zip(&x).zip(&hx) {
            *r = h - theta * a;
        }
        let resid_norm = dot(&t, &t).sqrt();

        if resid_norm < conv_thresh {
            converged = true;
            break;
        }

        for (r, &d) in t.iter_mut().zip(diag) {
            let denom = d - theta;
            *r /= if denom.abs() < 1e-8 {
                1e-8_f64.copysign(denom)
            } else {
                denom
            };
        }
        let t0norm = dot(&t, &t).sqrt();
        for _ in 0..2 {
            for v in &v_basis {
                let overlap = dot(&t, v);
                axpy(-overlap, v, &mut t);
            }
        }
        let tnorm = dot(&t, &t).sqrt();
        if !(tnorm > 1e-10 * t0norm) {
            break;
        }
        scale_down(&mut t, tnorm);

        if m + 1 > max_sub {
            let xnorm = dot(&x, &x).sqrt();
            scale_down(&mut x, xnorm);
            scale_down(&mut hx, xnorm);
            v_basis.clear();
            hv_basis.clear();
            v_basis.push(x);
            push_column(&mut g, &v_basis, &hx);
            hv_basis.push(hx);
        }
        v_basis.push(t);
    }

    let nrm = dot(&best_vec, &best_vec).sqrt();
    if nrm > 0.0 {
        scale_down(&mut best_vec, nrm);
    }

    Ok(CiDavidsonResult {
        eigenvalue: theta,
        eigenvector: best_vec,
        iterations: iters,
        converged,
    })
}

const N: usize = 90;

/// What one solver did on one case.
fn counted(
    a: &Array2<f64>,
    solve: impl Fn(&dyn Fn(&[f64]) -> Vec<f64>) -> CiDavidsonResult,
) -> (CiDavidsonResult, usize) {
    let calls = Cell::new(0usize);
    let matvec = |x: &[f64]| {
        calls.set(calls.get() + 1);
        a.dot(&ndarray::ArrayView1::from(x)).to_vec()
    };
    let out = solve(&matvec);
    (out, calls.get())
}

/// Both solvers stop with a residual r below `tol`, so each value is within
/// `r²/gap` of the same eigenvalue (the quadratic residual bound), plus the
/// `n ε ‖A‖` of the arithmetic.
#[test]
fn same_root_iterations_and_sigma_calls_as_the_former_solver() {
    let tol = 1e-9;
    let spread = spectrum(N, 6, |k| -0.3 + 0.1 * k as f64, 0.4, 0.03);
    let cluster = spectrum(N, 6, |k| 0.2 + 1e-3 * k as f64, 0.4, 0.03);
    let ragged: Vec<f64> = (0..N).map(|k| 1.0 / (1 + k) as f64).collect();
    for (name, w, spaces) in [
        ("spread", &spread, &[4, 6, 50][..]),
        ("cluster", &cluster, &[50][..]),
    ] {
        let a = with_spectrum(w, 0.03, 0x9E3779B97F4A7C15);
        let diag = a.diag().to_vec();
        let bar = 2.0 * (tol * tol / (w[1] - w[0]) + N as f64 * f64::EPSILON * w[N - 1]);
        for &space in spaces {
            for guess in [None, Some(ragged.as_slice())] {
                for max_iter in [100, 4] {
                    let (new, new_calls) = counted(&a, |m| {
                        davidson_lowest_from(N, m, &diag, guess, tol, space, max_iter).unwrap()
                    });
                    let (old, old_calls) = counted(&a, |m| {
                        former(N, m, &diag, guess, tol, space, max_iter).unwrap()
                    });
                    let case = format!(
                        "{name}, subspace {space}, guess {}, max_iter {max_iter}",
                        guess.is_some()
                    );
                    assert_eq!(new.converged, max_iter == 100, "{case}");
                    assert_eq!(new.converged, old.converged, "{case}");
                    assert_eq!(new.iterations, old.iterations, "{case}");
                    assert_eq!(new_calls, old_calls, "{case}");
                    if new.converged {
                        for (which, e) in [("new", new.eigenvalue), ("former", old.eigenvalue)] {
                            let err = (e - w[0]).abs();
                            assert!(err <= bar, "{case}: {which} off by {err:e}, bar {bar:e}");
                        }
                        if space == 4 {
                            assert!(new.iterations > space, "{case}: no restart was tested");
                        }
                    }
                }
            }
        }
    }
}
