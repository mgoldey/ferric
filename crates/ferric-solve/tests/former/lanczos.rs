//! The Lanczos loops `ferric_rpa::lanczos` had before `ferric_solve`, kept only
//! as the reference of `tests/lanczos.rs`.

use ferric_core::FerricError;
use ndarray::{s, Array2};
use ndarray_linalg::{Eigh, QR, UPLO};

/// `a.max(b)`, except a NaN in either operand is returned as NaN. `f64::max`
/// drops a NaN, so a NaN Ritz residual would read as `0.0` and pass the
/// `max_resid < conv_thresh` gate.
fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Block-Lanczos residual estimate over the picked Ritz pairs: the max over
/// columns `0..n_pick` of `||β_k · y_pick[tail_start.., col]||`, reduced with
/// [`nan_max`] so a NaN in any column survives. The ONE reduction both the
/// seeded and the targeted loop call, so neither can drift back to `f64::max`.
fn max_ritz_residual(
    beta_k: &Array2<f64>,
    y_pick: &Array2<f64>,
    tail_start: usize,
    n_pick: usize,
) -> f64 {
    (0..n_pick).fold(0.0f64, |acc, col| {
        let y_tail = y_pick.slice(s![tail_start.., col]).to_owned();
        let r_vec = beta_k.dot(&y_tail);
        nan_max(acc, r_vec.dot(&r_vec).sqrt())
    })
}

#[derive(Debug, Clone)]
pub struct LanczosResult {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Array2<f64>,
    pub converged: bool,
    pub max_resid: f64,
    pub subspace_dim: usize,
    pub n_desired: usize,
    pub block_iterations: usize,
    pub hit_ambient_cap: bool,
}

/// QR-orthonormalize columns; returns Q with the same shape as the input when
/// it is "tall" (rows ≥ cols), else returns the input unchanged.
fn qr_orthonormalize(mat: Array2<f64>) -> Result<Array2<f64>, FerricError> {
    if mat.ncols() > mat.nrows() {
        return Ok(mat);
    }
    let (q, _r) = mat
        .qr()
        .map_err(|e| FerricError::General(format!("Lanczos QR failed: {e}")))?;
    Ok(q)
}

pub fn block_krylov_loop<F>(
    seed: Array2<f64>,
    matvec: &F,
    n_desired: usize,
    max_iter: usize,
    conv_thresh: f64,
    verbose: bool,
) -> Result<LanczosResult, FerricError>
where
    F: Fn(&Array2<f64>) -> Array2<f64>,
{
    let v0 = qr_orthonormalize(seed)?;
    let (naux, block_size) = v0.dim();

    // Stacked basis Q = [V_0 | V_1 | ... | V_k]. We grow this column-by-block.
    let mut q_basis: Array2<f64> = v0.clone();

    // Block tridiagonal entries. We store them as a flat Vec of blocks
    // (block_size × block_size) for α and β.
    // T has the structure (block-tridiag):
    //   diag blocks: α_0, α_1, ..., α_k
    //   off-diag:    β_0, β_1, ..., β_{k-1}    (β_j connects V_j and V_{j+1})
    let mut alphas: Vec<Array2<f64>> = Vec::new();
    let mut betas: Vec<Array2<f64>> = Vec::new();

    // Most recent V_k; previous block V_{k-1} (for the three-term recurrence).
    let mut v_curr: Array2<f64> = v0;
    let mut v_prev: Option<Array2<f64>> = None;
    // Most recent β block (β_{k-1}) used in the three-term recurrence.
    let mut beta_prev: Option<Array2<f64>> = None;

    // Cap the Krylov dimension so we don't exceed the ambient space.
    let max_krylov = max_iter
        .saturating_add(1)
        .saturating_mul(block_size)
        .min(naux);
    let outer_iters = (max_krylov / block_size).max(1);

    // Track best result across iterations to return if convergence isn't reached.
    let mut last_result: Option<LanczosResult> = None;

    for k in 0..outer_iters {
        // W = A · V_k
        let mut w: Array2<f64> = matvec(&v_curr);

        // α_k = V_k^T W   (block_size × block_size)
        let alpha_k: Array2<f64> = v_curr.t().dot(&w);
        // Use the UNSYMMETRIZED α_k for projection so V_k^T W_new = 0 exactly.
        // Store its symmetrization into T for the eigenproblem.
        let alpha_k_sym: Array2<f64> = 0.5 * (&alpha_k + &alpha_k.t());

        // W ← W − V_k α_k − V_{k-1} β_{k-1}^T
        w = &w - &v_curr.dot(&alpha_k);
        if let (Some(vp), Some(bp)) = (v_prev.as_ref(), beta_prev.as_ref()) {
            // β_{k-1} is (block_size × block_size) upper-triangular; we use β^T.
            w = &w - &vp.dot(&bp.t());
        }

        // Full reorthogonalization against the entire stacked basis Q.
        //   W ← W − Q (Q^T W)
        // Apply twice for numerical safety ("twice is enough").
        for _pass in 0..2 {
            let proj: Array2<f64> = q_basis.t().dot(&w);
            w = &w - &q_basis.dot(&proj);
        }

        alphas.push(alpha_k_sym);

        // QR decompose W = V_{k+1} β_k. If naux − cols(Q) < block_size we must
        // shrink the new block.
        let space_left = naux.saturating_sub(q_basis.ncols());
        let next_block_size = block_size.min(space_left);
        let v_next_opt: Option<Array2<f64>> = if next_block_size == 0 {
            None
        } else {
            let (q_new, r_new) = w
                .qr()
                .map_err(|e| FerricError::General(format!("Lanczos QR failed: {e}")))?;
            // q_new is (naux × block_size); r_new is (block_size × block_size).
            // If the block lost rank (norm tiny), early-terminate.
            let r_norm_sq: f64 = r_new.iter().map(|x| x * x).sum();
            if r_norm_sq.sqrt() < 1e-14 {
                None
            } else {
                betas.push(r_new);
                Some(q_new)
            }
        };

        // Assemble the block-tridiagonal T from alphas/betas built so far.
        let nb = alphas.len();
        let tdim = nb * block_size;
        let mut t = Array2::<f64>::zeros((tdim, tdim));
        for (j, a) in alphas.iter().enumerate() {
            let r0 = j * block_size;
            t.slice_mut(s![r0..r0 + block_size, r0..r0 + block_size])
                .assign(a);
        }
        for (j, b) in betas.iter().enumerate() {
            if j + 1 >= nb {
                break; // β_j connects block j and j+1; need both present in T.
            }
            let r0 = j * block_size;
            let c0 = (j + 1) * block_size;
            // T[k, k+1] = V_k^T A V_{k+1} = β_k^T  ; T[k+1, k] = β_k.
            let bt = b.t().to_owned();
            t.slice_mut(s![r0..r0 + block_size, c0..c0 + block_size])
                .assign(&bt);
            t.slice_mut(s![c0..c0 + block_size, r0..r0 + block_size])
                .assign(b);
        }
        // Symmetrize T explicitly to wash out drift.
        let t_sym: Array2<f64> = 0.5 * (&t + &t.t());

        // Diagonalize.
        let (theta, y) = t_sym
            .eigh(UPLO::Upper)
            .map_err(|e| FerricError::General(format!("Lanczos T-diag failed: {e}")))?;

        // Pick the top n_desired by |λ − 1| descending (PDEP relevance metric).
        let mut order: Vec<usize> = (0..theta.len()).collect();
        order.sort_by(|&i, &j| (theta[j] - 1.0).abs().total_cmp(&(theta[i] - 1.0).abs()));
        let n_keep = n_desired.min(order.len());
        let picks = &order[..n_keep];

        // Build Ritz vectors X = Q · Y_pick where Y_pick selects picked columns.
        // y is (tdim × tdim); we want columns indexed by picks.
        let mut y_pick = Array2::<f64>::zeros((tdim, n_keep));
        for (slot, &col) in picks.iter().enumerate() {
            y_pick.slice_mut(s![.., slot]).assign(&y.slice(s![.., col]));
        }
        let ritz: Array2<f64> = q_basis.dot(&y_pick);
        let eigenvalues: Vec<f64> = picks.iter().map(|&c| theta[c]).collect();

        // Residual estimate for block Lanczos: for each picked Ritz pair, the
        // residual norm equals ||β_k · y_i[-block_size:]|| where β_k is the
        // most recent QR R-factor and y_i[-block_size:] is the trailing block
        // of the Ritz coefficient.
        let mut max_resid = 0.0f64;
        if let Some(beta_k) = betas.last() {
            // Only meaningful when we actually have a *next* block of Q to advance to.
            if v_next_opt.is_some() {
                max_resid = max_ritz_residual(beta_k, &y_pick, tdim - block_size, picks.len());
            }
        } else {
            // No β computed yet (single-iteration corner case); count as converged.
            max_resid = 0.0;
        }

        // Termination criteria (checked in order):
        //   1. No further Krylov expansion possible (v_next_opt is None) — the
        //      subspace is either invariant (lucky breakdown) or spans the
        //      full ambient naux-dim space, so the block-tridiagonal T's
        //      eigenpairs are exact for that (sub)space — converged.
        //   2. Residual below threshold with enough eigenpairs — converged.
        //   3. Neither holds and the outer-iteration budget is exhausted on
        //      this pass — NOT converged; the caller gets the best Ritz pairs
        //      found so far, flagged accordingly (mirrors Davidson's "soft"
        //      fall-through, but with the flag Davidson doesn't have).
        let no_more_expansion = v_next_opt.is_none();
        let residual_ok = max_resid < conv_thresh && nb * block_size >= n_desired;
        let is_last_iter = k + 1 == outer_iters;
        let converged = no_more_expansion || residual_ok || !is_last_iter;

        // Live per-iteration progress for a user watching a long-running PDEP
        // eigensolve (opt-in via `verbose`, threaded from
        // `PdepRpaConfig::verbose`). Printed to STDOUT (normal-operation
        // progress, not a warning), one line per outer block iteration,
        // mirroring the RHF/UHF/ROHF/OO-RI-MP2 verbose-trace convention.
        if verbose {
            println!(
                "Lanczos iter={k:4}  block={block_size:4}  krylov_dim={tdim:5}  \
                 max_resid={max_resid:.3e}  conv_thresh={conv_thresh:.3e}"
            );
        }

        let result = LanczosResult {
            eigenvalues,
            eigenvectors: ritz,
            converged,
            max_resid,
            subspace_dim: tdim,
            n_desired,
            block_iterations: k + 1,
            hit_ambient_cap: !converged && outer_iters <= max_iter,
        };
        last_result = Some(result);

        if no_more_expansion {
            break;
        }
        if residual_ok {
            break;
        }

        // Advance the recurrence: shift V_{k-1} ← V_k, V_k ← V_{k+1}, β_{k-1} ← β_k.
        let v_next = v_next_opt.unwrap();
        v_prev = Some(v_curr);
        v_curr = v_next.clone();
        beta_prev = betas.last().cloned();

        // Append V_{k+1} to the stacked basis.
        let old_cols = q_basis.ncols();
        let new_cols = old_cols + v_next.ncols();
        let mut q_new = Array2::<f64>::zeros((naux, new_cols));
        q_new.slice_mut(s![.., ..old_cols]).assign(&q_basis);
        q_new.slice_mut(s![.., old_cols..]).assign(&v_next);
        q_basis = q_new;

        // Sanity stop: if we've already exhausted the ambient space.
        if q_basis.ncols() >= naux {
            // One more pass on the existing Krylov basis to update Ritz vectors,
            // then stop. Easiest: just break here; last_result holds the latest.
            // For consistency, run one more (k+1) iteration so α_k+1 is captured.
            let _ = k; // suppress unused if loop body completes.
        }
    }

    last_result.ok_or_else(|| FerricError::General("Lanczos produced no result".into()))
}

pub fn lanczos_targeted_iterations<F>(
    seed: Array2<f64>,
    matvec: F,
    depart_thresh: f64,
    max_iter: usize,
    conv_thresh: f64,
    verbose: bool,
) -> Result<LanczosResult, FerricError>
where
    F: Fn(&Array2<f64>) -> Array2<f64>,
{
    let naux = seed.nrows();

    let v0 = qr_orthonormalize(seed)?;
    let block_size = v0.ncols();
    if block_size == 0 {
        return Ok(LanczosResult {
            eigenvalues: Vec::new(),
            eigenvectors: Array2::zeros((naux, 0)),
            converged: true,
            max_resid: 0.0,
            subspace_dim: 0,
            n_desired: 0,
            block_iterations: 0,
            hit_ambient_cap: false,
        });
    }

    let mut q_basis: Array2<f64> = v0.clone();
    let mut alphas: Vec<Array2<f64>> = Vec::new();
    let mut betas: Vec<Array2<f64>> = Vec::new();
    let mut v_curr: Array2<f64> = v0;
    let mut v_prev: Option<Array2<f64>> = None;
    let mut beta_prev: Option<Array2<f64>> = None;

    let max_krylov = max_iter
        .saturating_add(1)
        .saturating_mul(block_size)
        .min(naux);
    let outer_iters = (max_krylov / block_size).max(1);
    let mut last_result: Option<LanczosResult> = None;
    let mut last_y_pick: Option<Array2<f64>> = None;

    for k in 0..outer_iters {
        let mut w: Array2<f64> = matvec(&v_curr);
        let alpha_k: Array2<f64> = v_curr.t().dot(&w);
        let alpha_k_sym: Array2<f64> = 0.5 * (&alpha_k + &alpha_k.t());

        w = &w - &v_curr.dot(&alpha_k);
        if let (Some(vp), Some(bp)) = (v_prev.as_ref(), beta_prev.as_ref()) {
            w = &w - &vp.dot(&bp.t());
        }

        for _pass in 0..2 {
            let proj: Array2<f64> = q_basis.t().dot(&w);
            w = &w - &q_basis.dot(&proj);
        }

        alphas.push(alpha_k_sym);

        let space_left = naux.saturating_sub(q_basis.ncols());
        let next_block_size = block_size.min(space_left);
        let v_next_opt: Option<Array2<f64>> = if next_block_size == 0 {
            None
        } else {
            let (q_new, r_new) = w
                .qr()
                .map_err(|e| FerricError::General(format!("Lanczos QR failed: {e}")))?;
            let r_norm_sq: f64 = r_new.iter().map(|x| x * x).sum();
            if r_norm_sq.sqrt() < 1e-14 {
                None
            } else {
                betas.push(r_new);
                Some(q_new)
            }
        };

        let nb = alphas.len();
        let tdim = nb * block_size;
        let mut t = Array2::<f64>::zeros((tdim, tdim));
        for (j, a) in alphas.iter().enumerate() {
            let r0 = j * block_size;
            t.slice_mut(s![r0..r0 + block_size, r0..r0 + block_size])
                .assign(a);
        }
        for (j, b) in betas.iter().enumerate() {
            if j + 1 >= nb {
                break;
            }
            let r0 = j * block_size;
            let c0 = (j + 1) * block_size;
            let bt = b.t().to_owned();
            t.slice_mut(s![r0..r0 + block_size, c0..c0 + block_size])
                .assign(&bt);
            t.slice_mut(s![c0..c0 + block_size, r0..r0 + block_size])
                .assign(b);
        }
        let t_sym: Array2<f64> = 0.5 * (&t + &t.t());

        let (theta, y) = t_sym
            .eigh(UPLO::Upper)
            .map_err(|e| FerricError::General(format!("Lanczos T-diag failed: {e}")))?;

        // Pick only modes with |λ−1| > depart_thresh, ordered by |λ−1| descending.
        let mut order: Vec<usize> = (0..theta.len())
            .filter(|&i| (theta[i] - 1.0).abs() > depart_thresh)
            .collect();
        order.sort_by(|&i, &j| (theta[j] - 1.0).abs().total_cmp(&(theta[i] - 1.0).abs()));
        let n_keep = order.len();

        let mut y_pick = Array2::<f64>::zeros((tdim, n_keep.max(1)));
        let mut eigenvalues = Vec::with_capacity(n_keep);
        for (slot, &col) in order.iter().enumerate() {
            y_pick.slice_mut(s![.., slot]).assign(&y.slice(s![.., col]));
            eigenvalues.push(theta[col]);
        }

        // Residual from the T-eigenvector tail — no full Ritz vectors needed.
        let mut max_resid = 0.0f64;
        if let Some(beta_k) = betas.last() {
            if v_next_opt.is_some() && n_keep > 0 {
                max_resid = max_ritz_residual(beta_k, &y_pick, tdim - block_size, n_keep);
            }
        }

        let no_more_expansion = v_next_opt.is_none();
        let krylov_wide_enough = tdim >= (3 * n_keep / 2).max(2 * block_size);
        let residual_ok = n_keep > 0 && max_resid < conv_thresh && krylov_wide_enough;
        let converged = no_more_expansion || residual_ok;

        if verbose {
            println!(
                "targeted Lanczos iter={k:4}  block={block_size:4}  krylov_dim={tdim:5}  \
                 n_above_thresh={n_keep:4}  max_resid={max_resid:.3e}  \
                 conv_thresh={conv_thresh:.3e}"
            );
        }

        last_y_pick = Some(y_pick.slice(s![.., ..n_keep]).to_owned());
        last_result = Some(LanczosResult {
            eigenvalues,
            eigenvectors: Array2::zeros((naux, 0)),
            converged,
            max_resid,
            subspace_dim: tdim,
            n_desired: n_keep,
            block_iterations: k + 1,
            hit_ambient_cap: !converged && k + 1 == outer_iters && outer_iters <= max_iter,
        });

        if no_more_expansion || residual_ok {
            break;
        }

        let v_next = v_next_opt.unwrap();
        v_prev = Some(v_curr);
        v_curr = v_next.clone();
        beta_prev = betas.last().cloned();

        let old_cols = q_basis.ncols();
        let new_cols = old_cols + v_next.ncols();
        let mut q_new = Array2::<f64>::zeros((naux, new_cols));
        q_new.slice_mut(s![.., ..old_cols]).assign(&q_basis);
        q_new.slice_mut(s![.., old_cols..]).assign(&v_next);
        q_basis = q_new;
    }

    // Compute Ritz vectors once after the loop (deferred from per-iteration).
    let mut result = last_result
        .ok_or_else(|| FerricError::General("targeted Lanczos produced no result".into()))?;
    if let Some(yp) = last_y_pick {
        let tdim = yp.nrows();
        if yp.ncols() > 0 && tdim > 0 {
            let qb = q_basis.slice(s![.., ..tdim]);
            result.eigenvectors = qb.dot(&yp);
        }
    }
    Ok(result)
}
