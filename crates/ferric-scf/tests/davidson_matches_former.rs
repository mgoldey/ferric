//! The orbital-Hessian Davidson on `ferric_solve` against the solver
//! `stability.rs` had before it: the same root and iteration count, with and
//! without restarts, and no more products (a restart reuses them now). The
//! former solver is kept only here.

use ferric_core::FerricError;
use ferric_scf::stability::{davidson_lowest_batched, LowestEigenpair, StabilityConfig};
use ferric_testkit::matrices::{spectrum, with_spectrum};
use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, UPLO};
use std::cell::Cell;

/// It had no `lowest_confirmed` and reported no block residuals: those fields
/// are unset here and not compared.
fn former<F>(
    dim: usize,
    matvecs: F,
    diag: &[f64],
    cfg: &StabilityConfig,
) -> Result<LowestEigenpair, FerricError>
where
    F: Fn(&[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError>,
{
    let matvec_block = |vs: &[&[f64]]| -> Result<Vec<Vec<f64>>, FerricError> {
        let hv = matvecs(vs)?;
        if hv.len() != vs.len() {
            return Err(FerricError::General(format!(
                "Davidson: the block operator returned {} images for {} vectors",
                hv.len(),
                vs.len()
            )));
        }
        Ok(hv)
    };
    if dim == 0 {
        return Err(FerricError::General(
            "Davidson: empty eigenvalue problem".to_string(),
        ));
    }
    assert_eq!(diag.len(), dim, "Davidson: diagonal length must equal dim");

    if dim == 1 {
        let hv = matvec_block(&[&[1.0]])?.remove(0);
        return Ok(LowestEigenpair {
            eigenvalue: hv[0],
            eigenvector: vec![1.0],
            residual: 0.0,
            iterations: 0,
            converged: true,
            lowest_confirmed: false,
            block_residuals: Vec::new(),
        });
    }

    let max_sub = cfg.max_subspace.max(4).min(dim);

    let n_seed = cfg.n_seed.max(1).min(max_sub).min(dim);
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| {
        diag[a]
            .partial_cmp(&diag[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut v_basis: Vec<Array1<f64>> = Vec::with_capacity(max_sub);

    let mut rng: u64 = 0x2545_F491_4F6C_DD1D;
    let mut dense = Array1::<f64>::zeros(dim);
    for i in 0..dim {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        dense[i] = ((rng >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
    }
    let dn = dense.dot(&dense).sqrt();
    v_basis.push(&dense / dn);

    for &idx in order.iter().take(n_seed) {
        if v_basis.len() >= max_sub {
            break;
        }
        let mut e = Array1::<f64>::zeros(dim);
        e[idx] = 1.0;
        for v in &v_basis {
            let ov = v.dot(&e);
            e.scaled_add(-ov, v);
        }
        let en = e.dot(&e).sqrt();
        if en > 1e-8 {
            v_basis.push(&e / en);
        }
    }
    let mut hv_basis: Vec<Array1<f64>> = Vec::new();

    let mut theta = diag[order[0]];
    let mut best_vec = v_basis[0].to_vec();
    let mut resid_norm = f64::INFINITY;
    let mut iters = 0usize;

    for it in 0..cfg.max_iter {
        iters = it + 1;

        if hv_basis.len() < v_basis.len() {
            let fresh: Vec<&[f64]> = v_basis[hv_basis.len()..]
                .iter()
                .map(|v| v.as_slice().expect("a fresh Array1 is contiguous"))
                .collect();
            for hv in matvec_block(&fresh)? {
                hv_basis.push(Array1::from(hv));
            }
        }

        let m = v_basis.len();

        let mut sub = Array2::<f64>::zeros((m, m));
        for i in 0..m {
            for j in 0..m {
                sub[(i, j)] = v_basis[i].dot(&hv_basis[j]);
            }
        }
        let sub_sym = 0.5 * (&sub + &sub.t());

        let (evals, evecs) = sub_sym
            .eigh(UPLO::Lower)
            .map_err(|e| FerricError::Lapack(format!("Davidson subspace eigh: {e}")))?;

        let mut ord: Vec<usize> = (0..m).collect();
        ord.sort_by(|&a, &b| {
            evals[a]
                .partial_cmp(&evals[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let n_block = cfg.n_block.max(1).min(m);
        theta = evals[ord[0]];

        let mut residuals: Vec<Array1<f64>> = Vec::with_capacity(n_block);
        let mut worst_resid = 0.0f64;
        for (bi, &root) in ord.iter().take(n_block).enumerate() {
            let mut x = Array1::<f64>::zeros(dim);
            let mut hx = Array1::<f64>::zeros(dim);
            for i in 0..m {
                let c = evecs[(i, root)];
                x.scaled_add(c, &v_basis[i]);
                hx.scaled_add(c, &hv_basis[i]);
            }
            let r = &hx - &(evals[root] * &x);
            let rn = r.dot(&r).sqrt();
            if bi == 0 {
                best_vec = x.to_vec();
                resid_norm = rn;
            }
            worst_resid = worst_resid.max(rn);
            residuals.push(r);
        }

        if worst_resid < cfg.conv_thresh || m >= dim {
            return Ok(LowestEigenpair {
                eigenvalue: theta,
                eigenvector: best_vec,
                residual: resid_norm,
                iterations: iters,
                converged: true,
                lowest_confirmed: false,
                block_residuals: Vec::new(),
            });
        }

        if m >= max_sub && m < dim {
            let keep = n_block.min(m).min(max_sub.saturating_sub(n_block).max(1));
            let idx = &ord;
            let mut new_basis: Vec<Array1<f64>> = Vec::with_capacity(keep);
            for &r in idx.iter().take(keep) {
                let mut y = Array1::<f64>::zeros(dim);
                for i in 0..m {
                    y.scaled_add(evecs[(i, r)], &v_basis[i]);
                }
                for v in &new_basis {
                    let ov = v.dot(&y);
                    y.scaled_add(-ov, v);
                }
                let ny = y.dot(&y).sqrt();
                if ny > 1e-10 {
                    new_basis.push(&y / ny);
                }
            }
            v_basis = new_basis;
            hv_basis.clear();
            continue;
        }

        let mut added = 0usize;
        for (bi, &root) in ord.iter().take(n_block).enumerate() {
            if v_basis.len() >= max_sub {
                break;
            }
            let th = evals[root];
            let r = &residuals[bi];
            let mut t = Array1::<f64>::zeros(dim);
            for i in 0..dim {
                let d = diag[i] - th;
                t[i] = if d.abs() < 1e-8 {
                    r[i] / 1e-8
                } else {
                    r[i] / d
                };
            }
            for _ in 0..2 {
                for v in &v_basis {
                    let ov = v.dot(&t);
                    t.scaled_add(-ov, v);
                }
            }
            let tn = t.dot(&t).sqrt();
            if tn > 1e-8 {
                v_basis.push(&t / tn);
                added += 1;
            }
        }
        if added == 0 {
            if m >= dim {
                return Ok(LowestEigenpair {
                    eigenvalue: theta,
                    eigenvector: best_vec,
                    residual: resid_norm,
                    iterations: iters,
                    converged: true,
                    lowest_confirmed: false,
                    block_residuals: Vec::new(),
                });
            }
            break;
        }
    }

    Ok(LowestEigenpair {
        eigenvalue: theta,
        eigenvector: best_vec,
        residual: resid_norm,
        iterations: iters,
        converged: resid_norm < cfg.conv_thresh,
        lowest_confirmed: false,
        block_residuals: Vec::new(),
    })
}

const N: usize = 90;

type Images = Result<Vec<Vec<f64>>, FerricError>;

/// What one solver did on one case, and the vectors it multiplied.
fn counted(
    a: &Array2<f64>,
    solve: impl Fn(&dyn Fn(&[&[f64]]) -> Images) -> LowestEigenpair,
) -> (LowestEigenpair, usize) {
    let products = Cell::new(0usize);
    let matvecs = |vs: &[&[f64]]| -> Images {
        products.set(products.get() + vs.len());
        Ok(vs
            .iter()
            .map(|v| a.dot(&ndarray::ArrayView1::from(*v)).to_vec())
            .collect())
    };
    let out = solve(&matvecs);
    (out, products.get())
}

/// Both solvers stop with the lowest residual r below `tol`, so each value is
/// within `r²/gap` of the same eigenvalue (the quadratic residual bound), plus
/// the `n ε ‖A‖` of the arithmetic.
#[test]
fn same_root_and_iterations_as_the_former_solver_with_no_more_products() {
    let spread = spectrum(N, 6, |k| -0.3 + 0.1 * k as f64, 0.4, 0.03);
    let cluster = spectrum(N, 6, |k| 0.2 + 1e-3 * k as f64, 0.4, 0.03);
    // (subspace, block, seeds, tolerance): the stability default, the same with
    // restarts, the augmented-Hessian setting, and that with restarts.
    let settings = [
        (40, 6, 8, 1e-6),
        (12, 6, 8, 1e-6),
        (50, 2, 2, 1e-7),
        (8, 2, 2, 1e-7),
    ];
    for (name, w, settings) in [
        ("spread", &spread, &settings[..]),
        ("cluster", &cluster, &settings[..3]),
    ] {
        let a = with_spectrum(w, 0.03, 0x9E3779B97F4A7C15);
        let diag = a.diag().to_vec();
        for &(max_subspace, n_block, n_seed, tol) in settings {
            let cfg = StabilityConfig {
                conv_thresh: tol,
                max_subspace,
                n_block,
                n_seed,
                ..StabilityConfig::default()
            };
            let (new, new_products) =
                counted(&a, |m| davidson_lowest_batched(N, m, &diag, &cfg).unwrap());
            let (old, old_products) = counted(&a, |m| former(N, m, &diag, &cfg).unwrap());
            let case = format!("{name}, subspace {max_subspace}, block {n_block}");
            assert!(new.converged && old.converged, "{case}");
            assert_eq!(new.iterations, old.iterations, "{case}");
            assert!(
                new_products <= old_products,
                "{case}: {new_products} products, formerly {old_products}"
            );
            if max_subspace < 20 {
                assert!(
                    new_products < old_products,
                    "{case}: no restart was tested ({new_products} products)"
                );
            }
            let bar = 2.0 * (tol * tol / (w[1] - w[0]) + N as f64 * f64::EPSILON * w[N - 1]);
            for (which, e) in [("new", new.eigenvalue), ("former", old.eigenvalue)] {
                let err = (e - w[0]).abs();
                assert!(err <= bar, "{case}: {which} off by {err:e}, bar {bar:e}");
            }
        }
    }
}

/// A solve that runs out of iterations is not reported as converged by either.
#[test]
fn an_iteration_cap_is_unconverged_as_before() {
    let w = spectrum(N, 6, |k| 0.2 + 1e-3 * k as f64, 0.4, 0.03);
    let a = with_spectrum(&w, 0.03, 0x9E3779B97F4A7C15);
    let diag = a.diag().to_vec();
    let cfg = StabilityConfig {
        max_iter: 3,
        ..StabilityConfig::default()
    };
    let (new, _) = counted(&a, |m| davidson_lowest_batched(N, m, &diag, &cfg).unwrap());
    let (old, _) = counted(&a, |m| former(N, m, &diag, &cfg).unwrap());
    assert!(!new.converged && !old.converged);
    assert_eq!((new.iterations, old.iterations), (3, 3));
    assert!(new.eigenvalue >= w[0] - 1e-12, "not an upper bound");
}

/// Two uncoupled blocks. The first (20 rows, diagonal from 0.5) holds the
/// smallest diagonal elements, so every unit start vector lies in it. The
/// second (40 rows, diagonal 8, all off-diagonal elements -q) holds the lowest
/// root, 8 - 39 q = 0.2975 for q = 7.9/40, and only the dense start vector
/// reaches it. Returns the matrix and that root.
fn hidden_lowest_root() -> (Array2<f64>, f64) {
    let (n1, n2, hi) = (20usize, 40usize, 8.0);
    let q = 7.9 / n2 as f64;
    let a = Array2::from_shape_fn((n1 + n2, n1 + n2), |(i, j)| {
        match (i < n1, j < n1, i == j) {
            (true, true, true) => 0.5 + 0.3 * i as f64,
            (true, true, false) => 1e-3 / (1.0 + i.abs_diff(j) as f64),
            (false, false, true) => hi,
            (false, false, false) => -q,
            _ => 0.0,
        }
    });
    (a, hi - (n2 - 1) as f64 * q)
}

/// Stopped after two iterations, the lowest pair of the first block has met
/// the tolerance and the lowest root of the matrix has not appeared yet. The
/// pair is reported as converged but not as confirmed.
#[test]
fn a_missed_lowest_root_is_not_confirmed() {
    let (a, lowest) = hidden_lowest_root();
    let diag = a.diag().to_vec();
    let cfg = StabilityConfig {
        max_iter: 2,
        ..StabilityConfig::default()
    };
    let (r, _) = counted(&a, |m| {
        davidson_lowest_batched(diag.len(), m, &diag, &cfg).unwrap()
    });
    // The test is about a converged pair at the wrong root.
    assert!(r.converged && r.residual < cfg.conv_thresh, "{r:?}");
    assert!(r.eigenvalue > lowest + 0.1, "{} found", r.eigenvalue);
    assert!(!r.lowest_confirmed);
    assert_eq!(r.block_residuals.len(), cfg.n_block);
    assert_eq!(r.block_residuals[0], r.residual);
    assert!(
        r.block_residuals.iter().any(|&x| x >= cfg.conv_thresh),
        "{:?}",
        r.block_residuals
    );
}

/// The same matrix with the default iteration limit: the hidden root is found
/// and confirmed. Its value is within `r²/gap` of the exact one plus rounding.
#[test]
fn the_lowest_root_is_confirmed_once_the_block_converges() {
    let (a, lowest) = hidden_lowest_root();
    let diag = a.diag().to_vec();
    let cfg = StabilityConfig::default();
    let (r, _) = counted(&a, |m| {
        davidson_lowest_batched(diag.len(), m, &diag, &cfg).unwrap()
    });
    assert!(r.converged && r.lowest_confirmed, "{r:?}");
    assert!(r.block_residuals.iter().all(|&x| x < cfg.conv_thresh));
    let (w, _) = a.eigh(UPLO::Lower).unwrap();
    let tol = cfg.conv_thresh;
    let round = diag.len() as f64 * f64::EPSILON * w[w.len() - 1];
    let bar = 2.0 * (tol * tol / (w[1] - w[0]) + round);
    let err = (r.eigenvalue - lowest).abs();
    assert!(err <= bar, "off by {err:e}, bar {bar:e}");
}

/// One tracked root on the same matrix converges in the first block. A block
/// of one says nothing about lower roots, so it is never a confirmation.
#[test]
fn a_block_of_one_root_confirms_nothing() {
    let (a, lowest) = hidden_lowest_root();
    let diag = a.diag().to_vec();
    let cfg = StabilityConfig {
        n_block: 1,
        ..StabilityConfig::default()
    };
    let (r, _) = counted(&a, |m| {
        davidson_lowest_batched(diag.len(), m, &diag, &cfg).unwrap()
    });
    assert!(r.converged, "{r:?}");
    assert!(r.eigenvalue > lowest + 0.1, "{} found", r.eigenvalue);
    assert!(!r.lowest_confirmed);
}
