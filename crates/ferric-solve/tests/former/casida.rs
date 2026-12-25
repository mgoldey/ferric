//! The solver `ferric_core::davidson` had for the Casida problem before
//! `ferric_solve`, kept only as the reference of `tests/casida.rs`.

use ferric_core::davidson::{
    guess_indices, guess_vectors, negative_omega_sq_error, resolve_space, stalled_error,
    unconverged_error, DavidsonOutcome, DavidsonSettings, NEGATIVE_OMEGA_SQ, POSITIVE_ROOT,
};
use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::FerricError;
use ndarray::{s, Array1, Array2, Axis};

const NULL_DIRECTION_REL: f64 = 1e-10;
const PRECOND_FLOOR: f64 = 1e-8;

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
    eigh_dc(&sym, Uplo::Upper)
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
/// An unconverged root after `settings.max_iter` iterations; a subspace that
/// can grow no further with a root above tolerance; a failed product; an `A − B` that is not positive definite on the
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
                nonpositive: Vec::new(),
                vectors: xpy,
                residuals,
                iterations: iter,
                products,
            });
        }
        if b.ncols() + corr.ncols() > max_space {
            // Collapse onto span{X+Y, X−Y} of the current target roots plus
            // the lowest guess-count Ritz directions, reusing the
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
/// `ferric_solve::precond::Olsen`), the plain `−K⁻¹ r` stalls on a root whose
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
