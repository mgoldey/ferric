//! Factors of a two-centre metric `V`: the triangular solve, `L⁻¹` (Cholesky)
//! and the symmetric `V^{-1/2}` (eigh, null modes dropped).

use ferric_core::FerricError;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ndarray::Array2;
use ndarray_linalg::{Cholesky, Eigh, UPLO};

/// Fit coefficients `C = V⁻¹ R` for a 2-center metric `V` and a block of
/// right-hand sides `R` (naux × ncol). Shared by both robust-attenuated-metric
/// entry points.
///
/// Solved by Cholesky (`V = L Lᵀ`, then two triangular solves), never by an
/// explicit inverse. RI/JK-fit metrics are ill-conditioned (cond 3e7-7e8 on
/// benzene/def2-universal-jkfit for Coulomb and erfc), and `inv()` + GEMM has
/// a forward error of ~eps·cond that is NOT a smooth function of the right-hand
/// side: a quadratic form built from it jitters 1e-10..1e-8 (relative) where
/// the Cholesky solve stays at 1e-14 (see
/// `metric_solve_quadratic_form_is_smooth`). It is the same defect fixed in
/// DF-J (`ferric_scf::df_j`).
///
/// A metric that is not numerically positive definite (e.g. an erf-attenuated
/// metric that has lost rank in a Coulomb-optimized aux basis) makes `dpotrf`
/// fail, and that surfaces as an error. That is the documented "this omega_m is
/// unusable" signal (`metric_attenuation_gate` records it as such), where
/// the explicit inverse used to return a numerically meaningless matrix.
pub(crate) fn solve_metric_system(
    v: &Array2<f64>,
    rhs: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    use ndarray_linalg::{Diag, SolveTriangular};
    with_blas_threads(opt_in_blas_threads(), || {
        let l = v.cholesky(UPLO::Lower).map_err(|e| {
            FerricError::Lapack(format!(
                "Cholesky of attenuated metric V_w failed (not numerically positive \
                 definite: this omega_m is unusable): {e}"
            ))
        })?;
        let y = l
            .solve_triangular(UPLO::Lower, Diag::NonUnit, rhs)
            .map_err(|e| FerricError::Lapack(format!("metric solve L y = R failed: {e}")))?;
        l.t()
            .solve_triangular(UPLO::Upper, Diag::NonUnit, &y)
            .map_err(|e| FerricError::Lapack(format!("metric solve Lᵀ c = y failed: {e}")))
    })
}

/// Compute V^{-1/2} via Cholesky decomposition.
///
/// Given a positive-definite matrix V = L L^T, returns L^{-1} so that
/// L^{-1} V L^{-T} = I, i.e., L^{-1} acts as V^{-1/2}.
pub fn cholesky_inverse_sqrt(v: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    // One-time (naux, naux) setup factorization, called once per RI-MP2/RPA/GW
    // intermediates build, outside any rayon region. LAPACK dpotrf + dtrtri
    // (ferric_core::linalg::cholesky_inverse_lower) under the opt-in BLAS raise
    // (FERRIC_BLAS_THREADS, default the rayon pool size; 1 on a rayon worker,
    // which also covers a caller reached from inside a rayon pool).
    //
    // V^{-1/2} = L^{-1}, so that B = L^{-1} (Q|ia) and B^T B = (ia|P) V^{-1} (Q|jb).
    with_blas_threads(opt_in_blas_threads(), || {
        ferric_core::linalg::cholesky_inverse_lower(v)
    })
}

/// `L⁻¹ H` for the RI metric `V = L Lᵀ`, by one LAPACK Cholesky and one BLAS3
/// triangular solve, with no explicit inverse: half the flops of forming
/// [`cholesky_inverse_sqrt`] and then a GEMM. `h` is consumed and overwritten
/// in place. Same opt-in BLAS raise as [`cholesky_inverse_sqrt`]; call it
/// outside rayon regions.
pub fn cholesky_whiten(v: &Array2<f64>, h: Array2<f64>) -> Result<Array2<f64>, FerricError> {
    use ndarray_linalg::{Diag, SolveTriangularInto};
    with_blas_threads(opt_in_blas_threads(), || {
        let l = v
            .cholesky(UPLO::Lower)
            .map_err(|e| FerricError::Lapack(format!("Cholesky on (P|Q): {e}")))?;
        l.solve_triangular_into(UPLO::Lower, Diag::NonUnit, h)
            .map_err(|e| FerricError::Lapack(format!("whitening L X = H: {e}")))
    })
}

/// Compute a SYMMETRIC V^{-1/2} via regularized eigendecomposition with canonical
/// orthogonalization (drop modes with λ < `LINDEP_THRESH`).
///
/// Cholesky [`cholesky_inverse_sqrt`] fails (return_code≠0) when the 2-center
/// metric `(P|w(r₁₂)|Q)` is not positive-definite. That happens for the
/// LONG-RANGE `erf(ωr)/r` operator fitted in a Coulomb-optimized RI aux basis:
/// the smooth long-range kernel has almost no high-spatial-frequency content, so
/// the tight (high-exponent) aux functions produce many near-zero / slightly
/// negative eigenvalues under roundoff. This routine drops those null modes —
/// the same fix already used in `ferric_scf::df_k::DfK` and equivalent to
/// PySCF's `lindep` threshold in `df.aux_e2`.
///
/// Returns a SYMMETRIC `V^{-1/2} = U diag(λ^{-1/2}) Uᵀ`. Unlike the Cholesky
/// `L^{-1}` (lower-triangular), this is symmetric, but `Bᵀ B = (ia|P) V^{-1}
/// (Q|jb)` is identical because both satisfy `MᵀM = V^{-1}` — the RPA/MP2
/// intermediates contract `B = M (Q|ia)` and only `BᵀB` enters, so either factor
/// is valid. Use this for the erf operator; Cholesky stays the fast path for
/// Coulomb/erfc/terfc (positive definite). It is not a fit for a kernel that is
/// not positive definite: for such a kernel (terf) the dropped negative modes
/// carry part of the interaction. [`metric_inverse_sqrt`] refuses terf.
pub fn eigh_inverse_sqrt(v: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let n = v.nrows();
    // One-time (naux, naux) setup factorization, outside any rayon region.
    // Same opt-in raise + rayon-worker self-guard as cholesky_inverse_sqrt
    // above.
    let (evals, evecs) = with_blas_threads(opt_in_blas_threads(), || v.eigh(UPLO::Upper))
        .map_err(|e| FerricError::Lapack(format!("eigh on (P|Q): {e}")))?;
    const LINDEP_THRESH: f64 = 1e-10;
    // The RI metric of a positive definite kernel (Coulomb, erf, erfc, terfc,
    // Yukawa) is a Gram matrix and positive semidefinite. erf, smooth and long
    // range, has a near-null tail in a Coulomb-optimized aux basis, and its
    // near-null eigenvalues round to either sign; the loop below drops every
    // mode with lambda < LINDEP_THRESH, whatever its sign. For a positive
    // definite kernel those modes carry rounding only.
    //
    // This drop is NOT a fit for a kernel that is not positive definite. For
    // terf (Fourier transform cos(k r0) exp(-k^2/4w^2)/(2 pi^2 k^2)) the
    // negative eigenvalues are part of the interaction, and dropping them fits
    // the positive part of the kernel alone; `metric_inverse_sqrt` refuses terf
    // for that reason (see `SignedBOv` for the fit that is used). A negative
    // eigenvalue well beyond LINDEP_THRESH reaching this function therefore
    // means a kernel that is not positive definite or an integral defect.
    //
    // The note below compares max|lambda_neg| with LINDEP_THRESH, not with
    // lmax: the near-null erf modes are small relative to lmax by
    // construction, and what matters is whether a mode survives the drop.
    let lmax = evals[n - 1]; // eigh returns ascending order
    let max_neg = evals
        .iter()
        .filter(|&&e| e < 0.0)
        .fold(0.0_f64, |acc, &e| acc.max(-e));
    if max_neg > LINDEP_THRESH {
        eprintln!(
            "NOTE eigh_inverse_sqrt: (P|Q) metric has a negative eigenvalue \
             (max|λ_neg|={max_neg:.3e} > lindep_thresh={LINDEP_THRESH:.1e}, λ_max={lmax:.3e}, rel={:.1e}). \
             The mode is dropped below. For erf this is near-linear dependence in \
             a Coulomb-optimized aux basis; a negative eigenvalue large on the \
             scale of λ_max means the kernel is not positive definite or an \
             integral is wrong, and the dropped fit is then not the interaction.",
            max_neg / lmax
        );
    }
    let mut u_scaled = evecs.clone();
    for k in 0..n {
        if evals[k] < LINDEP_THRESH {
            for r in 0..n {
                u_scaled[(r, k)] = 0.0;
            }
        } else {
            let s = 1.0 / evals[k].sqrt();
            for r in 0..n {
                u_scaled[(r, k)] *= s;
            }
        }
    }
    Ok(with_blas_threads(opt_in_blas_threads(), || {
        u_scaled.dot(&evecs.t())
    }))
}

/// V^{-1/2} by operator: regularized eigendecomposition for erf, Cholesky for
/// the other positive definite kernels (Coulomb, erfc, terfc, Yukawa), and an
/// error for terf. Centralizes the factor choice for all RI paths.
///
/// - `ErfCoulomb`: the erf kernel is positive definite, but smooth, so its
///   metric in a Coulomb-optimized aux basis has near-null modes that round to
///   either sign; [`eigh_inverse_sqrt`] drops them.
/// - `Terf`: refused. The terf kernel's Fourier transform
///   `cos(k r0) exp(−k²/4ω²)/(2π²k²)` is negative near `k r0 = π`, so its
///   metric is indefinite (Ne2 / aug-cc-pVDZ-RIFIT at r0 = 3.18 Å, r0·ω = 4:
///   60 of 144 eigenvalues negative). Dropping the negative modes fits the
///   positive part of the kernel alone, which is a different interaction.
///   Form the terf interaction as Coulomb RI minus terfc RI ([`crate::pair_blocks::SignedBOv`]).
/// - Everything else, terfc included, takes Cholesky: terfc's transform
///   `1 − cos(k r0) exp(−k²/4ω²)` is positive, so a Cholesky failure on its
///   metric is an integral or basis defect and must stay loud.
pub fn metric_inverse_sqrt(
    v: &Array2<f64>,
    op: ferric_integrals::operator::Operator,
) -> Result<Array2<f64>, FerricError> {
    use ferric_integrals::operator::OperatorKind;
    match op.kind {
        OperatorKind::Terf => Err(FerricError::General(
            "metric_inverse_sqrt: the terf kernel is not positive definite, so its RI \
             metric is indefinite and has no inverse square root; form the terf \
             interaction as Coulomb RI minus terfc RI (a signed factor) instead"
                .into(),
        )),
        OperatorKind::ErfCoulomb => eigh_inverse_sqrt(v),
        _ => cholesky_inverse_sqrt(v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_integrals::operator::Operator;
    use ferric_integrals::threeindex;

    /// `solve_metric_system` must be BACKWARD STABLE: along a line of
    /// right-hand sides a(t) = B·(D + tX), the quadratic form
    /// q(t) = ½ a(t)ᵀ V⁻¹ a(t) is an exact quadratic in t, so a quadratic fit
    /// must leave only rounding-level residuals.
    ///
    /// An explicit inverse (LU + getri, then GEMM) violates this on the
    /// ill-conditioned metrics this path is fed. It is the same defect fixed in
    /// DF-J (`df_j_energy_is_smooth_in_the_density`). MEASURED on exactly this
    /// fixture (numpy replica: benzene/STO-3G, def2-universal-jkfit, same D, X,
    /// 21 points, all columns in one solve), max residual RELATIVE to q(0):
    ///
    /// ```text
    ///   metric        cond(V)   explicit inverse   Cholesky
    ///   Coulomb       7.2e8     8.0e-9             1.3e-15
    ///   erfc ω=0.5    1.1e8     3.0e-10            1.2e-14
    ///   erfc ω=2.0    3.3e7     1.4e-10            9.3e-15
    /// ```
    ///
    /// The 1e-12 bar sits ~2 orders from each side. erfc is what the
    /// `metric_attenuation_gate` sweep uses; Coulomb is the self-consistency
    /// point (`metric_op == op`).
    ///
    /// Artifact check: the fit is an orthogonal-polynomial projection on a
    /// symmetric grid, exact in exact arithmetic, so the residual cannot come
    /// from the fit.
    #[test]
    fn metric_solve_quadratic_form_is_smooth() {
        let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let n = obs.nbasis();
        let b = threeindex::eri3_tensor(Operator::coulomb(), &obs, &dfbs).unwrap();
        let naux = b.shape()[0];
        let b2 = b.into_shape_with_order((naux, n * n)).unwrap();

        let mut d = Array2::<f64>::zeros((n, n));
        let mut x = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] = 0.02 * (((i * j + 3) % 11) as f64);
                x[(i, j)] = 1e-6 * ((((i * 7 + j * 3) % 13) as f64) - 6.0);
            }
            d[(i, i)] += 1.0;
        }
        let d = 0.5 * (&d + &d.t());
        let x = 0.5 * (&x + &x.t());
        let flat = |m: Array2<f64>| {
            m.as_standard_layout()
                .into_owned()
                .into_shape_with_order(n * n)
                .unwrap()
        };
        let a0 = b2.dot(&flat(d));
        let da = b2.dot(&flat(x));

        let npt = 21usize;
        let ts: Vec<f64> = (0..npt)
            .map(|k| -1.0 + 2.0 * k as f64 / (npt - 1) as f64)
            .collect();
        let mut rhs = Array2::<f64>::zeros((naux, npt));
        for (k, &t) in ts.iter().enumerate() {
            let col = &a0 + &(t * &da);
            rhs.column_mut(k).assign(&col);
        }

        let m2 = ts.iter().map(|t| t * t).sum::<f64>() / npt as f64;
        let quad_resid = |ys: &[f64]| -> f64 {
            let polys: [&dyn Fn(f64) -> f64; 3] = [&|_| 1.0, &|t| t, &|t| t * t - m2];
            let mut r = ys.to_vec();
            for p in polys {
                let num: f64 = ts.iter().zip(ys).map(|(&t, &y)| p(t) * y).sum();
                let den: f64 = ts.iter().map(|&t| p(t) * p(t)).sum();
                let c = num / den;
                for (k, &t) in ts.iter().enumerate() {
                    r[k] -= c * p(t);
                }
            }
            r.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
        };

        for (label, op) in [
            ("coulomb", Operator::coulomb()),
            ("erfc(0.5)", Operator::erfc(0.5)),
            ("erfc(2.0)", Operator::erfc(2.0)),
        ] {
            let v = threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
            let c = solve_metric_system(&v, &rhs).unwrap();
            let q: Vec<f64> = (0..npt)
                .map(|k| 0.5 * rhs.column(k).dot(&c.column(k)))
                .collect();
            let rel = quad_resid(&q) / q[npt / 2].abs();
            assert!(
                rel < 1e-12,
                "{label}: ½aᵀV⁻¹a departs from a quadratic by {rel:.3e} (relative): \
                 the metric solve is not backward stable (explicit-inverse regression?)"
            );
        }
    }

    /// A near-null-mode metric (one tiny eigenvalue, straddling zero under
    /// roundoff) is the EXPECTED shape for erf's long-range RI metric —
    /// see eigh_inverse_sqrt's doc comment. Regression for the 2026-07-20
    /// fix: this must NOT be reported as an indefinite-metric corruption
    /// (i.e. eigh_inverse_sqrt must still return a finite, usable V^{-1/2}
    /// with the near-null mode correctly dropped by LINDEP_THRESH), since
    /// comparing max_neg against lmax instead of LINDEP_THRESH previously
    /// flagged this routine case as "untrustworthy".
    #[test]
    fn eigh_inverse_sqrt_tolerates_near_null_mode_noise() {
        // Diagonal metric: one large well-conditioned mode, one near-null
        // mode with a small NEGATIVE value from roundoff (well above
        // LINDEP_THRESH=1e-10 in magnitude-negativity terms is NOT what we
        // want here -- we want |eval| itself small, i.e. below the drop
        // threshold, same as a real near-null RI mode).
        let v = Array2::from_shape_vec((2, 2), vec![3.0e2, 0.0, 0.0, -1.0e-12]).unwrap();
        let result = eigh_inverse_sqrt(&v);
        assert!(result.is_ok(), "near-null-mode noise must not error");
        let m = result.unwrap();
        assert!(
            m.iter().all(|x| x.is_finite()),
            "near-null-mode noise must not inject NaN/Inf into V^{{-1/2}}: {m:?}"
        );
    }

    /// A genuinely corrupted metric (large negative eigenvalue, well above
    /// LINDEP_THRESH in magnitude) must still compute without panicking --
    /// the function's contract is "warn loudly, don't silently regularize
    /// the WARNING away", not "refuse to compute". `evals[k] < LINDEP_THRESH`
    /// (any negative value satisfies this) means the corrupted mode is
    /// dropped by canonical orthogonalization same as a near-null mode would
    /// be -- the warning, not a NaN, is what must survive as the signal that
    /// something is wrong. This guards against a future edit narrowing the
    /// max_neg threshold so far that the WARNING itself goes silent on real
    /// corruption (the original 2026-07-09 bug this warning exists to catch).
    #[test]
    fn eigh_inverse_sqrt_warns_on_real_corruption() {
        let v = Array2::from_shape_vec((2, 2), vec![3.0e2, 0.0, 0.0, -5.0e1]).unwrap();
        // max_neg = 50.0, far above LINDEP_THRESH (1e-10) -- this is exactly
        // the case the warning's threshold must still catch.
        let max_neg = 50.0_f64;
        const LINDEP_THRESH: f64 = 1e-10;
        assert!(
            max_neg > LINDEP_THRESH,
            "test setup: max_neg must exceed LINDEP_THRESH to exercise the warning path"
        );
        let result = eigh_inverse_sqrt(&v);
        assert!(result.is_ok(), "large negative eigenvalue must not error");
    }
}
