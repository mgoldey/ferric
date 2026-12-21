//! Block Davidson eigensolvers for the TDA and Casida response problems, with
//! a caller-supplied matrix-free product.
//!
//! # TDA
//!
//! `A X = ω X`, A symmetric. Rayleigh–Ritz on an orthonormal subspace `V`
//! (`H = Vᵀ A V`), residual `r = A x − θ x` for each target Ritz pair, and
//! Olsen's diagonal correction `t = P r − ε P x`, `P = (θ − D)⁻¹` with
//! `D_ia = ε_a − ε_i` and `ε` making `t ⊥ x` (see `diagonal_correction`).
//!
//! # Casida
//!
//! `(A+B)(X+Y) = Ω (X−Y)`, `(A−B)(X−Y) = Ω (X+Y)`, both `A ± B` symmetric and
//! `A − B` positive definite for a stable reference. One subspace `V` serves
//! both vectors. With `M± = Vᵀ (A±B) V`, the Galerkin conditions
//! `M+ u = Ω v`, `M− v = Ω u` give `M− M+ u = Ω² u`; with `L = M−^½` and
//! `u = L z`, that is the symmetric `L M+ L z = Ω² z` — the subspace image of
//! the dense `(A−B)^½ (A+B) (A−B)^½` problem. For unit `z`,
//! `u = Ω^{-½} L z` carries `(X+Y)·(X−Y) = 1`, the dense normalization.
//! Residuals `r+ = (A+B)(X+Y) − Ω (X−Y)` and `r− = (A−B)(X−Y) − Ω (X+Y)`;
//! the corrections solve the diagonal model `[[D, −Ω], [−Ω, D]] δ = −r`
//! per element with Olsen's projection (see `casida_correction`), and both
//! `δ+` and `δ−` join the subspace.
//!
//! The reported Casida residual is `√((‖r+‖² + ‖r−‖²)/2)`: the residual of
//! the full `[[A, B], [B, A]] [X; Y] = Ω [X; −Y]` problem in the
//! `|X|² − |Y|² = 1` normalization (`r_X = (r+ + r−)/2`, `r_Y = (r+ − r−)/2`).
//!
//! # Roots
//!
//! Targets are the lowest `n_roots` Ritz values above [`POSITIVE_ROOT`], the
//! dense path's root selection. Guess vectors sit on the lowest diagonal
//! elements, at least `max(2·n_roots, n_roots + 8)` of them and every
//! diagonal element tied with the last one taken (a degenerate pair of
//! orbital differences is never split). Each also carries a small
//! deterministic dense part, so the subspace reaches every symmetry block
//! (see `guess_vectors`).
//!
//! An unconverged root after `max_iter` iterations is an error, never a
//! returned number, and so is a negative Casida `Ω²` (an instability of the
//! reference in the run's spin channel).

use crate::FerricError;
use ndarray::{s, Array1, Array2, Axis};

/// Ritz values at or below this are not roots (the dense path's cut).
pub const POSITIVE_ROOT: f64 = 1e-10;

/// An `Ω²` below `−NEGATIVE_OMEGA_SQ` (Ha²) is an instability of the
/// reference in the run's spin channel, refused rather than dropped from the
/// root list. The dense path's positive-root cut, mirrored.
pub const NEGATIVE_OMEGA_SQ: f64 = POSITIVE_ROOT;

/// The error for a Casida `Ω² < 0` (`book/src/19-tddft/05-triplets.md#triplets-spin-blocks`).
pub fn negative_omega_sq_error(w2: f64) -> FerricError {
    FerricError::General(format!(
        "TDDFT: Casida has an imaginary root (Omega^2 = {w2:.6e} Ha^2): A+B is not \
         positive definite, so the reference is unstable in this spin channel (for \
         spin = triplet, a triplet instability). Refused rather than dropped from the \
         roots; TDA has no such failure."
    ))
}

/// A correction whose norm after two Gram–Schmidt passes is below this
/// fraction of its norm before is treated as already spanned (two passes
/// leave a spanned vector at ~1e-16·√m relative size).
const NULL_DIRECTION_REL: f64 = 1e-10;

/// Smallest `|θ − D|` the diagonal preconditioner divides by.
const PRECOND_FLOOR: f64 = 1e-8;

/// Iteration controls of a Davidson solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DavidsonSettings {
    /// Converged when every target root's residual norm is at or below this
    /// (Hartree; see the module docs for the Casida residual). The energy
    /// error of a converged root is second order, `≲ ‖r‖² / gap`.
    pub conv_tol: f64,
    /// Iteration cap; reaching it with an unconverged root is an error.
    pub max_iter: usize,
    /// Largest subspace before a collapse onto the current Ritz vectors.
    /// `None`: `max(n_guess + 10·n_roots, 50)`. Capped at the dimension.
    pub max_space: Option<usize>,
}

impl Default for DavidsonSettings {
    fn default() -> Self {
        Self {
            conv_tol: 1e-6,
            max_iter: 100,
            max_space: None,
        }
    }
}

/// Converged roots of a Davidson solve.
#[derive(Debug, Clone)]
pub struct DavidsonOutcome {
    /// The lowest `n_roots` positive eigenvalues (ω for TDA, Ω for Casida),
    /// ascending.
    pub eigenvalues: Array1<f64>,
    /// Column n: TDA `X_n` (unit norm); Casida `(X+Y)_n` with
    /// `(X+Y)·(X−Y) = 1`.
    pub vectors: Array2<f64>,
    /// Final residual norm of each root.
    pub residuals: Vec<f64>,
    /// Iterations taken.
    pub iterations: usize,
    /// Vectors the product was applied to, in total.
    pub products: usize,
}

/// Number of guess vectors for `n_roots` roots in `dim` dimensions with
/// diagonal `diag`, and their indices (lowest diagonal first, ties at the
/// cut included).
fn guess_indices(diag: &Array1<f64>, n_roots: usize) -> Vec<usize> {
    let dim = diag.len();
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| diag[a].total_cmp(&diag[b]).then(a.cmp(&b)));
    let mut n = (2 * n_roots).max(n_roots + 8).min(dim);
    while n < dim && (diag[order[n]] - diag[order[n - 1]]).abs() <= 1e-8 {
        n += 1;
    }
    order.truncate(n);
    order
}

/// Relative size of the dense part of each guess vector (see [`guess_vectors`]).
const GUESS_SPREAD: f64 = 0.1;

/// Orthonormalized unit vectors on `idx`, each first given a deterministic
/// dense part (elements uniform in `±GUESS_SPREAD/√dim`, norm about
/// `GUESS_SPREAD/√3`).
///
/// Neither the products nor the diagonal preconditioner mix point-group
/// irreps, so a subspace grown from pure unit vectors never reaches an irrep
/// none of them belongs to, and a low root there is skipped while every
/// returned root converges. The dense part gives each guess a component in
/// every irrep.
fn guess_vectors(dim: usize, idx: &[usize]) -> Array2<f64> {
    let amp = GUESS_SPREAD / (dim as f64).sqrt();
    let mut v = Array2::from_shape_fn((dim, idx.len()), |(i, k)| {
        amp * splitmix_unit(((k as u64) << 32) | i as u64)
    });
    for (k, &i) in idx.iter().enumerate() {
        v[(i, k)] += 1.0;
    }
    orthonormalize_against(&Array2::zeros((dim, 0)), v)
}

/// A deterministic value in [−1, 1) from `seed` (one SplitMix64 step).
fn splitmix_unit(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// Columns of each subspace block (`B`, `A B`, ...) a solve for `n_roots`
/// roots in `dim` dimensions allocates at most: the lower bound of the guess
/// count (ties at the cut can add a few, see [`guess_count`]), the subspace
/// cap, and the `2 * n_roots` columns a restart can append beyond it (the
/// collapse keeps the target directions and the corrections are then appended
/// without a second width check: one per unconverged root for the
/// Tamm-Dancoff solver, two (`X+Y` and `X-Y`) for the Casida one, so the
/// larger bound covers both), sized by the same rules as [`davidson_tda`] and
/// [`davidson_casida`] so a caller's memory charge cannot be smaller than the
/// solver's workspace. `n_roots` is clamped to `dim` first, so a huge request
/// cannot overflow.
pub fn workspace_columns(settings: &DavidsonSettings, n_roots: usize, dim: usize) -> usize {
    let n_roots = n_roots.min(dim);
    let n_guess = n_roots
        .saturating_mul(2)
        .max(n_roots.saturating_add(8))
        .min(dim);
    resolve_space(settings, n_guess, n_roots, dim)
        .saturating_add(n_roots.saturating_mul(2))
        .min(dim)
}

/// The number of guess vectors a solve for `n_roots` roots with diagonal
/// `diag` starts from: [`workspace_columns`] assumes the lower bound, and a
/// tied diagonal (equal entries at the cut) raises it. A caller that reserves
/// memory for the lower bound reserves the difference once the diagonal is
/// known.
pub fn guess_count(diag: &Array1<f64>, n_roots: usize) -> usize {
    guess_indices(diag, n_roots.min(diag.len())).len()
}

fn resolve_space(s: &DavidsonSettings, n_guess: usize, n_roots: usize, dim: usize) -> usize {
    s.max_space
        .unwrap_or_else(|| n_guess.saturating_add(n_roots.saturating_mul(10)).max(50))
        .max(n_guess.saturating_add(n_roots))
        .min(dim)
}

/// Orthonormalize the columns of `t` against the orthonormal columns of `v`
/// and among themselves (two classical Gram–Schmidt passes); columns that are
/// already spanned are dropped. Returns the surviving columns.
fn orthonormalize_against(v: &Array2<f64>, t: Array2<f64>) -> Array2<f64> {
    let mut kept: Vec<Array1<f64>> = Vec::new();
    for col in t.columns() {
        let mut c = col.to_owned();
        let n0 = c.dot(&c).sqrt();
        if n0 == 0.0 || !n0.is_finite() {
            continue;
        }
        c /= n0;
        for _ in 0..2 {
            if v.ncols() > 0 {
                let proj = v.t().dot(&c);
                c -= &v.dot(&proj);
            }
            for k in &kept {
                let p = k.dot(&c);
                c.scaled_add(-p, k);
            }
        }
        let n1 = c.dot(&c).sqrt();
        if n1 > NULL_DIRECTION_REL {
            c /= n1;
            kept.push(c);
        }
    }
    let dim = v.nrows();
    let mut out = Array2::<f64>::zeros((dim, kept.len()));
    for (k, c) in kept.into_iter().enumerate() {
        out.column_mut(k).assign(&c);
    }
    out
}

fn append_columns(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    ndarray::concatenate(Axis(1), &[a.view(), b.view()]).expect("same row count")
}

fn symmetric_eigh(m: &Array2<f64>, what: &str) -> Result<(Array1<f64>, Array2<f64>), FerricError> {
    let sym = 0.5 * (m + &m.t());
    crate::linalg::eigh_dc(&sym, crate::linalg::Uplo::Upper)
        .map(|(w, v)| (Array1::from(w), v))
        .map_err(|e| FerricError::General(format!("Davidson: {what} diagonalization failed: {e}")))
}

/// Indices (into ascending `vals`) of the first `n_roots` values above
/// [`POSITIVE_ROOT`].
fn targets(vals: &Array1<f64>, n_roots: usize) -> Vec<usize> {
    (0..vals.len())
        .filter(|&k| vals[k] > POSITIVE_ROOT)
        .take(n_roots)
        .collect()
}

fn residual_list(residuals: &[f64]) -> String {
    let listed: Vec<String> = residuals.iter().map(|r| format!("{r:.2e}")).collect();
    listed.join(", ")
}

fn stalled_error(kind: &str, m: usize, dim: usize, residuals: &[f64], tol: f64) -> FerricError {
    FerricError::General(format!(
        "{kind} Davidson: the subspace ({m} of {dim} dimensions) cannot grow, with root \
         residuals [{}] above conv_tol {tol:e}",
        residual_list(residuals)
    ))
}

fn unconverged_error(kind: &str, iters: usize, residuals: &[f64], tol: f64) -> FerricError {
    FerricError::General(format!(
        "{kind} Davidson did not converge in {iters} iterations: root residuals [{}] \
         against conv_tol {tol:e}. Raise the iteration cap, or use the dense solver",
        residual_list(residuals)
    ))
}

/// `1 / (θ − D)` per element, `|θ − D|` floored at [`PRECOND_FLOOR`].
fn inverse_shifted_diag(theta: f64, diag: &Array1<f64>) -> Array1<f64> {
    diag.mapv(|d| {
        let den = theta - d;
        1.0 / if den.abs() < PRECOND_FLOOR {
            PRECOND_FLOOR.copysign(den)
        } else {
            den
        }
    })
}

/// Olsen's correction `t = P r − ε P x`, `P = (θ − D)⁻¹`, with
/// `ε = xᵀ P r / xᵀ P x` so that `xᵀ t = 0`.
///
/// The plain `P r` stalls when the root's eigenvector lives on a block of
/// equal orbital differences whose value is the eigenvalue itself
/// (`A u = D u = λ u`, e.g. a coupling-free combination of a degenerate
/// π → π* set): there `P r ≈ −x` plus the leakage amplified by
/// `1/(θ − λ)` on that same block, so almost every new direction is
/// already spanned. Removing the `x` part first keeps the step in the
/// complement. `ε` is skipped when `xᵀ P x` is not finite or vanishes.
fn diagonal_correction(
    r: &Array1<f64>,
    x: &ndarray::ArrayView1<f64>,
    theta: f64,
    diag: &Array1<f64>,
) -> Array1<f64> {
    let p = inverse_shifted_diag(theta, diag);
    let pr = &p * r;
    let px = &p * x;
    let den = x.dot(&px);
    if den.is_finite() && den != 0.0 {
        let eps = x.dot(&pr) / den;
        if eps.is_finite() {
            return pr - eps * px;
        }
    }
    pr
}

/// The lowest `n_roots` positive TDA roots of the symmetric operator whose
/// product is `apply_a` (columns of the argument → columns of `A x`), with
/// diagonal preconditioner `diag`.
///
/// # Errors
///
/// An unconverged root after `settings.max_iter` iterations; a subspace that
/// can grow no further with a root above tolerance; a failed product.
pub fn davidson_tda<F>(
    apply_a: F,
    diag: &Array1<f64>,
    n_roots: usize,
    settings: &DavidsonSettings,
) -> Result<DavidsonOutcome, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    let tda = Symmetric {
        kind: "TDA",
        residual_norm: |_: f64, r: &Array1<f64>| r.dot(r).sqrt(),
        refuse_negative: false,
    };
    davidson_symmetric(apply_a, diag, n_roots, settings, tda)
}

/// What distinguishes the symmetric problems [`davidson_symmetric`] solves.
struct Symmetric<R> {
    /// Name in errors.
    kind: &'static str,
    /// The norm a root's residual `r = A x − θ x` is reported and converged
    /// in, from θ and r.
    residual_norm: R,
    /// Refuse a Ritz value below `−NEGATIVE_OMEGA_SQ` (an `Ω²` problem).
    refuse_negative: bool,
}

/// Davidson on the symmetric operator `apply_a` (see [`davidson_tda`]).
fn davidson_symmetric<F, R>(
    mut apply_a: F,
    diag: &Array1<f64>,
    n_roots: usize,
    settings: &DavidsonSettings,
    problem: Symmetric<R>,
) -> Result<DavidsonOutcome, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
    R: Fn(f64, &Array1<f64>) -> f64,
{
    let kind = problem.kind;
    let dim = diag.len();
    let n_roots = n_roots.min(dim);
    let guess = guess_indices(diag, n_roots);
    let max_space = resolve_space(settings, guess.len(), n_roots, dim);
    let mut v = guess_vectors(dim, &guess);
    let mut av = apply_a(&v)?;
    let mut products = v.ncols();
    let mut residuals = Vec::new();
    for iter in 1..=settings.max_iter {
        let (theta, y) = symmetric_eigh(&v.t().dot(&av), kind)?;
        if problem.refuse_negative {
            if let Some(&w2) = theta.iter().find(|&&w| w < -NEGATIVE_OMEGA_SQ) {
                return Err(negative_omega_sq_error(w2));
            }
        }
        let tg = targets(&theta, n_roots);
        let yt = y.select(Axis(1), &tg);
        let x = v.dot(&yt);
        let ax = av.dot(&yt);
        let mut corr = Array2::<f64>::zeros((dim, 0));
        residuals.clear();
        for (k, &j) in tg.iter().enumerate() {
            let r = &ax.column(k) - &(theta[j] * &x.column(k));
            let rn = (problem.residual_norm)(theta[j], &r);
            residuals.push(rn);
            if rn > settings.conv_tol {
                let t = diagonal_correction(&r, &x.column(k), theta[j], diag);
                corr = append_columns(&corr, &t.insert_axis(Axis(1)));
            }
        }
        if tg.len() == n_roots && corr.ncols() == 0 {
            return Ok(DavidsonOutcome {
                eigenvalues: tg.iter().map(|&j| theta[j]).collect(),
                vectors: x,
                residuals,
                iterations: iter,
                products,
            });
        }
        if v.ncols() + corr.ncols() > max_space {
            // Collapse onto the lowest Ritz vectors (orthonormal, since Y is),
            // reusing the products: no new A applications.
            let keep = guess.len().max(n_roots).min(theta.len());
            let yk = y.slice(s![.., ..keep]);
            v = v.dot(&yk);
            av = av.dot(&yk);
        }
        let new = orthonormalize_against(&v, corr);
        if new.ncols() == 0 {
            return Err(stalled_error(
                kind,
                v.ncols(),
                dim,
                &residuals,
                settings.conv_tol,
            ));
        }
        let anew = apply_a(&new)?;
        products += new.ncols();
        v = append_columns(&v, &new);
        av = append_columns(&av, &anew);
    }
    Err(unconverged_error(
        kind,
        settings.max_iter,
        &residuals,
        settings.conv_tol,
    ))
}

/// Ritz pairs of the projected Casida problem: Ω and the subspace
/// coefficients `u` (of X+Y) and `v` (of X−Y) for each positive root, the
/// first `n_roots` of them; and the X+Y directions `(A−B)^½ z` of the lowest
/// `n_low` subspace eigenvectors, positive or not (the extra collapse
/// directions of [`davidson_casida`]).
fn casida_ritz(
    mp: &Array2<f64>,
    mm: &Array2<f64>,
    n_roots: usize,
    n_low: usize,
) -> Result<CasidaRitz, FerricError> {
    let (lam, w) = symmetric_eigh(mm, "Casida (A-B) subspace")?;
    if let Some(&bad) = lam.iter().find(|&&l| l <= 0.0) {
        return Err(FerricError::General(format!(
            "TDDFT: (A-B) has a non-positive eigenvalue {bad:.6e} on the Davidson subspace \
             — RPA instability"
        )));
    }
    let l_half = {
        let mut ws = w.clone();
        for (mut col, &l) in ws.columns_mut().into_iter().zip(&lam) {
            col *= l.sqrt();
        }
        ws.dot(&w.t())
    };
    let h = l_half.dot(mp).dot(&l_half);
    let (om2, z) = symmetric_eigh(&h, "Casida subspace")?;
    // A negative subspace Ω² means Vᵀ(A+B)V, hence A+B, is indefinite: an
    // instability of the reference, refused as the dense path does.
    if let Some(&w2) = om2.iter().find(|&&w| w < -NEGATIVE_OMEGA_SQ) {
        return Err(negative_omega_sq_error(w2));
    }
    let tg = targets(&om2, n_roots);
    let m = mp.nrows();
    let mut u = Array2::<f64>::zeros((m, tg.len()));
    let mut v = Array2::<f64>::zeros((m, tg.len()));
    let mut omegas = Vec::with_capacity(tg.len());
    for (k, &j) in tg.iter().enumerate() {
        let om = om2[j].sqrt();
        let uk = l_half.dot(&z.column(j)) / om.sqrt();
        let vk = mp.dot(&uk) / om;
        u.column_mut(k).assign(&uk);
        v.column_mut(k).assign(&vk);
        omegas.push(om);
    }
    let low = l_half.dot(&z.slice(s![.., ..n_low.min(m)]));
    Ok((omegas, u, v, low))
}

/// [`casida_ritz`]'s Ω, `u`, `v` and lowest Ritz directions.
type CasidaRitz = (Vec<f64>, Array2<f64>, Array2<f64>, Array2<f64>);

/// The lowest `n_roots` positive Casida roots. `apply_pm` maps the columns of
/// its argument to the columns of `((A+B) x, (A−B) x)`.
///
/// # Errors
///
/// As [`davidson_tda`], plus an `A − B` that is not positive definite on the
/// subspace (an RPA instability, as the dense path).
pub fn davidson_casida<F>(
    mut apply_pm: F,
    diag: &Array1<f64>,
    n_roots: usize,
    settings: &DavidsonSettings,
) -> Result<DavidsonOutcome, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), FerricError>,
{
    let dim = diag.len();
    let n_roots = n_roots.min(dim);
    let guess = guess_indices(diag, n_roots);
    let max_space = resolve_space(settings, guess.len(), n_roots, dim);
    let mut b = guess_vectors(dim, &guess);
    let (mut pb, mut mb) = apply_pm(&b)?;
    let mut products = b.ncols();
    let mut residuals = Vec::new();
    for iter in 1..=settings.max_iter {
        let n_low = guess.len().max(n_roots);
        let (omegas, u, w, low) = casida_ritz(&b.t().dot(&pb), &b.t().dot(&mb), n_roots, n_low)?;
        let (xpy, xmy) = (b.dot(&u), b.dot(&w));
        let (p_xpy, m_xmy) = (pb.dot(&u), mb.dot(&w));
        let mut corr = Array2::<f64>::zeros((dim, 0));
        residuals.clear();
        for (k, &om) in omegas.iter().enumerate() {
            let rp = &p_xpy.column(k) - &(om * &xmy.column(k));
            let rm = &m_xmy.column(k) - &(om * &xpy.column(k));
            let rn = (0.5 * (rp.dot(&rp) + rm.dot(&rm))).sqrt();
            residuals.push(rn);
            if rn > settings.conv_tol {
                let (dp, dm) =
                    casida_correction((&rp, &rm), (&xpy.column(k), &xmy.column(k)), om, diag);
                corr = append_columns(&corr, &dp.insert_axis(Axis(1)));
                corr = append_columns(&corr, &dm.insert_axis(Axis(1)));
            }
        }
        if omegas.len() == n_roots && corr.ncols() == 0 {
            return Ok(DavidsonOutcome {
                eigenvalues: Array1::from(omegas),
                vectors: xpy,
                residuals,
                iterations: iter,
                products,
            });
        }
        if b.ncols() + corr.ncols() > max_space {
            // Collapse onto span{X+Y, X−Y} of the current target roots plus
            // the lowest guess-count Ritz directions (as TDA), reusing the
            // products. The extra directions matter: neither the products nor
            // the diagonal preconditioner mix point-group irreps, so a root
            // whose Ritz value is not yet among the targets at the collapse
            // (it sits above a faster-converging one) would otherwise lose its
            // irrep for good and be skipped while every returned root
            // converges (benzene/6-31G r2SCAN triplet Casida at 4 rayon
            // threads, `validation_tddft_rsh.rs` `benzene_r2scan`, returned
            // the sixth root 7.42150 eV in place of the fifth, 7.42065).
            let keep = collapse_basis(&u, &w, &low);
            b = b.dot(&keep);
            pb = pb.dot(&keep);
            mb = mb.dot(&keep);
        }
        let new = orthonormalize_against(&b, corr);
        if new.ncols() == 0 {
            return Err(stalled_error(
                "Casida",
                b.ncols(),
                dim,
                &residuals,
                settings.conv_tol,
            ));
        }
        let (pn, mn) = apply_pm(&new)?;
        products += new.ncols();
        b = append_columns(&b, &new);
        pb = append_columns(&pb, &pn);
        mb = append_columns(&mb, &mn);
    }
    Err(unconverged_error(
        "Casida",
        settings.max_iter,
        &residuals,
        settings.conv_tol,
    ))
}

/// The lowest `n_roots` positive Casida roots when `A − B = Δ` is diagonal
/// and positive (no exact exchange: `apply_apb` maps the columns of its
/// argument to the columns of `(A+B) x`, and `delta` is `Δ`).
///
/// Then `(A−B)^½ = Δ^½`, and the Casida problem is the symmetric
/// `H z = Ω² z`, `H = Δ^½ (A+B) Δ^½`, solved by `davidson_symmetric` with
/// one correction per unconverged root (PySCF's `TDDFTNoHybrid`) instead of
/// the two of [`davidson_casida`], and the preconditioner `Δ²` (H's diagonal
/// without the coupling). With unit `z`, `X+Y = Ω^{-½} Δ^½ z` carries
/// `(X+Y)·(X−Y) = 1` for `X−Y := (A+B)(X+Y)/Ω` (as the dense solve and
/// [`davidson_casida`]).
///
/// Convergence is judged in [`davidson_casida`]'s residual: with that
/// `X−Y`, `r+ = 0` and `r− = Δ(X−Y) − Ω(X+Y) = Ω^{-3/2} Δ^½ r_H` for the H
/// residual `r_H = H z − Ω² z`, so the reported `√((‖r+‖² + ‖r−‖²)/2)` is
/// `‖Δ^½ r_H‖ / (√2 Ω^{3/2})`.
///
/// Not called by the drivers: fewer products than [`davidson_casida`] on
/// water/cc-pVDZ and benzene/octane def2-SVP PBE, but 24 iterations against
/// 10 and a 24% slower f_xc product on octane/def2-TZVP (2026-12-06).
///
/// # Errors
///
/// As [`davidson_casida`]; a `Δ` element that is not positive (then `A − B`
/// is not positive definite) and a negative `Ω²` are refused as RPA
/// instabilities.
pub fn davidson_casida_diagonal_amb<F>(
    mut apply_apb: F,
    delta: &Array1<f64>,
    n_roots: usize,
    settings: &DavidsonSettings,
) -> Result<DavidsonOutcome, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    if let Some(&bad) = delta.iter().find(|&&d| d.is_nan() || d <= 0.0) {
        return Err(FerricError::General(format!(
            "TDDFT: (A-B) = Delta has a non-positive element {bad:.6e} — RPA instability"
        )));
    }
    let half = delta.mapv(f64::sqrt);
    let scale_rows = |x: &Array2<f64>| {
        let mut y = x.clone();
        for (mut row, &h) in y.rows_mut().into_iter().zip(&half) {
            row *= h;
        }
        y
    };
    let hermitian = Symmetric {
        kind: "Casida",
        residual_norm: |w2: f64, r: &Array1<f64>| {
            let dr = &half * r;
            dr.dot(&dr).sqrt() / (std::f64::consts::SQRT_2 * w2.powf(0.75))
        },
        refuse_negative: true,
    };
    let diag = delta.mapv(|d| d * d);
    let out = davidson_symmetric(
        |x| Ok(scale_rows(&apply_apb(&scale_rows(x))?)),
        &diag,
        n_roots,
        settings,
        hermitian,
    )?;
    let omega = out.eigenvalues.mapv(f64::sqrt);
    let mut xpy = scale_rows(&out.vectors);
    for (mut col, &om) in xpy.columns_mut().into_iter().zip(&omega) {
        col /= om.sqrt();
    }
    Ok(DavidsonOutcome {
        eigenvalues: omega,
        vectors: xpy,
        ..out
    })
}

/// Orthonormal subspace coefficients spanning the current roots' `u` and `v`
/// and the lowest Ritz directions `low` (the collapse target of
/// [`davidson_casida`]).
fn collapse_basis(u: &Array2<f64>, w: &Array2<f64>, low: &Array2<f64>) -> Array2<f64> {
    let m = u.nrows();
    let empty = Array2::<f64>::zeros((m, 0));
    orthonormalize_against(&empty, append_columns(&append_columns(u, w), low))
}

/// `K⁻¹ [a; b]` for the per-element model `K = [[D, −Ω], [−Ω, D]]`
/// (`|det|` floored at [`PRECOND_FLOOR`]).
fn casida_model_solve(
    a: &Array1<f64>,
    b: &ndarray::ArrayView1<f64>,
    om: f64,
    diag: &Array1<f64>,
) -> (Array1<f64>, Array1<f64>) {
    let n = diag.len();
    let mut p = Array1::<f64>::zeros(n);
    let mut m = Array1::<f64>::zeros(n);
    for k in 0..n {
        let d = diag[k];
        let det = d * d - om * om;
        let det = if det.abs() < PRECOND_FLOOR {
            PRECOND_FLOOR.copysign(det)
        } else {
            det
        };
        p[k] = (d * a[k] + om * b[k]) / det;
        m[k] = (om * a[k] + d * b[k]) / det;
    }
    (p, m)
}

/// Olsen's correction for the Casida model: `δ = −K⁻¹ r + ε K⁻¹ q`, with
/// `r = [r+; r−]`, `q = [X−Y; X+Y]` (the metric partner of the current
/// `[X+Y; X−Y]`, so `H z = Ω q` at convergence) and
/// `ε = qᵀ K⁻¹ r / qᵀ K⁻¹ q`, which makes `qᵀ δ = 0`. As for TDA (see
/// [`diagonal_correction`]), the plain `−K⁻¹ r` stalls on a root whose
/// eigenvector sits on a block of equal orbital differences equal to `Ω`.
/// `ε` is skipped when `qᵀ K⁻¹ q` is not finite or vanishes.
fn casida_correction(
    (rp, rm): (&Array1<f64>, &Array1<f64>),
    (xpy, xmy): (&ndarray::ArrayView1<f64>, &ndarray::ArrayView1<f64>),
    om: f64,
    diag: &Array1<f64>,
) -> (Array1<f64>, Array1<f64>) {
    let (kp, km) = casida_model_solve(rp, &rm.view(), om, diag);
    let (qp, qm) = casida_model_solve(&xmy.to_owned(), xpy, om, diag);
    let den = xmy.dot(&qp) + xpy.dot(&qm);
    let num = xmy.dot(&kp) + xpy.dot(&km);
    let eps = num / den;
    if den.is_finite() && den != 0.0 && eps.is_finite() {
        (-kp + eps * qp, -km + eps * qm)
    } else {
        (-kp, -km)
    }
}

#[cfg(test)]
mod tests {

    /// Catches: the workspace bound counting one restart correction per root
    /// where the Casida solver appends two (`X+Y` and `X-Y`): with a tight
    /// `max_space` the collapse keeps `resolve_space` columns and the appended
    /// corrections then reach `retained + 2 * n_roots`.
    #[test]
    fn workspace_bound_covers_two_casida_corrections_per_root() {
        let settings = DavidsonSettings {
            max_space: Some(1),
            ..DavidsonSettings::default()
        };
        // 5 roots: 13 guesses, retained space max(1, 13 + 5) = 18, plus 2 * 5.
        assert_eq!(workspace_columns(&settings, 5, 80), 28);
        // Never above the dimension, and a huge request cannot overflow.
        assert_eq!(workspace_columns(&settings, 5, 20), 20);
        assert_eq!(workspace_columns(&settings, usize::MAX, 30), 30);
    }
    use super::*;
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

    /// TDA roots and vectors equal the dense `eigh`, both with the subspace
    /// allowed to reach `dim` and at the default (restarting) subspace size.
    ///
    /// Bars (derived): a Ritz pair (θ, x) with residual r has an eigenvalue
    /// within `‖r‖²/gap` (quadratic residual bound for a symmetric matrix)
    /// and `sin∠(x, x_k) ≤ ‖r‖/gap` (Davis–Kahan); the dense reference is
    /// backward stable, so it adds `dim·ε·‖A‖₂` to the eigenvalue and that
    /// over the gap to the angle.
    ///
    /// Mutation (applied and reverted, 2026-11-13): returning `θ − D` instead
    /// of dividing the residual by it in `diagonal_correction` stalls the
    /// subspace (the "cannot grow" error). A single Gram–Schmidt pass passes
    /// here and fails `root_in_a_block_no_guess_touches_is_found` (Casida
    /// does not converge in 200 iterations).
    #[test]
    fn tda_matches_dense_eigh() {
        let (d, e) = diag_and_coupling(0x9E3779B97F4A7C15, 0.02);
        let a = with_diag(&d, &e);
        let (w, v) = a.eigh(UPLO::Lower).unwrap();
        let floor = DIM as f64 * f64::EPSILON * spectral_norm(&a);
        for max_space in [Some(DIM), None] {
            let out = davidson_tda(|x| Ok(a.dot(x)), &d, N_ROOTS, &settings(max_space)).unwrap();
            assert_eq!(out.eigenvalues.len(), N_ROOTS);
            for k in 0..N_ROOTS {
                let r = out.residuals[k];
                assert!(r <= 1e-9, "root {k}: residual {r:e}");
                let g = gap(&w, k);
                let de = (out.eigenvalues[k] - w[k]).abs();
                assert!(
                    de <= r * r / g + floor,
                    "root {k}: |dw| {de:e}, bar {:e}",
                    r * r / g + floor
                );
                // ‖x − (x·v)v‖, not √(1 − c²): the latter floors at √(2ε).
                let (x, vk) = (out.vectors.column(k), v.column(k));
                let perp = &x - &(x.dot(&vk) * &vk);
                let sin = perp.dot(&perp).sqrt();
                assert!(sin <= (r + floor) / g, "root {k}: sin {sin:e}");
            }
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
    fn assert_casida_roots_match_dense(
        out: &DavidsonOutcome,
        apb: &Array2<f64>,
        amb: &Array2<f64>,
    ) {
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

    /// With `A − B = Δ` diagonal (a pure functional), the Hermitian solve
    /// [`davidson_casida_diagonal_amb`] returns the dense roots with the
    /// same normalization and residual bars as the general solve, the two
    /// agree root by root, and it applies `A+B` to fewer vectors. Both at the
    /// default (restarting) and the full subspace.
    ///
    /// Its reported residual is the general solver's `√((‖r+‖² + ‖r−‖²)/2)`
    /// of the returned pair, recomputed here from the dense matrices, so a
    /// looser stop cannot pass as fewer products.
    ///
    /// Mutations (applied and reverted, 2026-12-05): dropping the `1/√Ω` of
    /// `X+Y` fails the normalization check; reporting `‖Δ^½ r_H‖` without
    /// the `Ω^{-3/2}/√2` fails the recomputed-residual check.
    #[test]
    fn hermitian_casida_matches_the_general_solve_on_a_diagonal_a_minus_b() {
        let (d, e) = diag_and_coupling(0x452821E638D01377, 0.02);
        let apb = with_diag(&d, &e);
        let amb = Array2::from_diag(&d);
        for max_space in [Some(DIM), None] {
            let s = settings(max_space);
            let general =
                davidson_casida(|x| Ok((apb.dot(x), amb.dot(x))), &d, N_ROOTS, &s).unwrap();
            let herm = davidson_casida_diagonal_amb(|x| Ok(apb.dot(x)), &d, N_ROOTS, &s).unwrap();
            assert_casida_roots_match_dense(&general, &apb, &amb);
            assert_casida_roots_match_dense(&herm, &apb, &amb);
            for k in 0..N_ROOTS {
                let om = herm.eigenvalues[k];
                let xpy = herm.vectors.column(k).to_owned();
                let xmy = apb.dot(&xpy) / om;
                let rp = &apb.dot(&xpy) - &(om * &xmy);
                let rm = &amb.dot(&xmy) - &(om * &xpy);
                let res = (0.5 * (rp.dot(&rp) + rm.dot(&rm))).sqrt();
                // Both are differences of O(1) products: equal to 1e-3
                // relative plus rounding (an O(1) factor fails this).
                let diff = (res - herm.residuals[k]).abs();
                assert!(
                    diff <= 1e-3 * res + 1e-13,
                    "root {k}: residual {} vs recomputed {res}",
                    herm.residuals[k]
                );
            }
            eprintln!(
                "max_space {max_space:?}: products general {} hermitian {}, iterations {} / {}",
                general.products, herm.products, general.iterations, herm.iterations
            );
            assert!(
                herm.products <= general.products,
                "more products than the general solve"
            );
        }
        let neg = Array1::from_shape_fn(DIM, |k| if k == 3 { -0.1 } else { d[k] });
        let err = davidson_casida_diagonal_amb(|x| Ok(apb.dot(x)), &neg, N_ROOTS, &settings(None))
            .unwrap_err();
        assert!(format!("{err}").contains("RPA instability"), "{err}");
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
    /// Mutation (applied and reverted, 2026-11-13): with `GUESS_SPREAD` = 0
    /// the TDA solve converges with 0.2374 as its lowest root (dense: 0.1).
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
        let tda = davidson_tda(|x| Ok(a.dot(x)), &d, N_ROOTS, &settings(None)).unwrap();
        // B = 0: the Casida roots are the TDA roots.
        let cas =
            davidson_casida(|x| Ok((a.dot(x), a.dot(x))), &d, N_ROOTS, &settings(None)).unwrap();
        for (label, out) in [("TDA", &tda), ("Casida", &cas)] {
            for k in 0..N_ROOTS {
                let r = out.residuals[k];
                let bar = r + floor;
                let de = (out.eigenvalues[k] - w[k]).abs();
                assert!(
                    de <= bar,
                    "{label} root {k}: {} vs dense {} (bar {bar:e})",
                    out.eigenvalues[k],
                    w[k]
                );
            }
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
        let err = davidson_tda(|x| Ok(a.dot(x)), &d, N_ROOTS, &s).unwrap_err();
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
}
