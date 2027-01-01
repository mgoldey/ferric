//! The canonical orthogonalizer, its linear-dependence threshold, and the
//! virtual level shift.

use super::RhfInputs;
use ferric_core::FerricError;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ndarray::Array2;

/// Default linear-dependence threshold for canonical orthogonalization:
/// eigenvectors of the overlap matrix with eigenvalue below this are dropped from
/// the variational space. PySCF's default is ~1e-6 to 1e-7; 1e-6 is conservative.
pub(crate) const LINDEP_THRESH: f64 = 1e-6;

/// Effective linear-dependence threshold, overridable via `FERRIC_LINDEP_THRESH`.
///
/// The default [`LINDEP_THRESH`] (1e-6) drops nothing on the diffuse alkali/d-block
/// clusters (Na4/Na6/Cu2 at aug-cc-pVTZ), whose near-null overlap modes sit at
/// λ ≈ 3e-5–5e-5 — kept and amplified ~150× by 1/√λ, which parks the DIIS orbital
/// gradient just above `density_conv` so the SCF plateau-spins to `max_iter`
/// without ever declaring convergence. Raising the threshold for those systems
/// projects the offending modes out and lets DIIS converge. Env-scoped rather
/// than a global bump because a blanket 1e-4 would also drop legitimate in-band
/// modes on well-conditioned aromatics (C6H6/aug-cc-pVTZ has 19 modes in
/// [1e-6,1e-4) that DIIS drains fine), perturbing their banked energies.
pub(crate) fn lindep_thresh() -> f64 {
    static LINDEP: ferric_core::config::ConfigVar<f64> = ferric_core::config::ConfigVar {
        env_name: "FERRIC_LINDEP_THRESH",
        default: LINDEP_THRESH,
        parse: |s| s.parse::<f64>().map_err(|e| e.to_string()),
        validate: |v| {
            (v.is_finite() && *v > 0.0)
                .then_some(())
                .ok_or_else(|| "must be finite > 0".to_string())
        },
    };
    // A malformed/invalid override uses the default (was silent; now warns) —
    // this is read on the SCF hot path with no Result to propagate.
    LINDEP.get().map(|r| r.value).unwrap_or_else(|e| {
        eprintln!("[config] FERRIC_LINDEP_THRESH: {e}; using default {LINDEP_THRESH}");
        LINDEP_THRESH
    })
}

/// Adds the virtual-block level shift to `f`: `shift · S·C_v·C_vᵀ·S` with the
/// previous iteration's virtual MOs, ramped to zero with `err_max` (see the
/// call in `RhfState::diis_step`). Nothing before there is a previous `C` or
/// when the shift is off. Runs inside the caller's BLAS scope.
pub(super) fn add_virtual_level_shift(
    inp: &RhfInputs<'_, '_>,
    c_prev: Option<&Array2<f64>>,
    err_max: f64,
    f: &mut Array2<f64>,
) {
    if inp.effective_level_shift <= 0.0 {
        return;
    }
    let Some(c_p) = c_prev else { return };
    let shift_ramp =
        crate::driver::closed_shell_level_shift_ramp(inp.effective_level_shift, err_max);
    if shift_ramp > 0.0 {
        crate::blas_probe::record(&crate::blas_probe::RHF_LEVEL_SHIFT);
        let s = &inp.env.s;
        let c_vir = c_p.slice(ndarray::s![.., inp.nocc..]);
        let scv = s.dot(&c_vir); // (n × nvir)
        let shift_term = shift_ramp * scv.dot(&scv.t());
        *f = &*f + &shift_term;
    }
}

/// Build the canonical orthogonalizer X (n × m) from the overlap matrix S.
///
/// X = U_kept · diag(1/sqrt(λ_kept)), where U_kept are the eigenvectors of S
/// whose eigenvalue λ ≥ [`LINDEP_THRESH`]. `eigh` returns eigenvalues in
/// ASCENDING order, so the near-singular modes are first and are skipped.
/// For a well-conditioned S, m == n and no mode is dropped (regression-safe).
///
/// X is NOT symmetric (even when m == n) — callers must use the rectangular
/// transform Fʹ = Xᵀ F X, C = X Vʹ (see `crate::driver::diagonalize_rect`).
pub(crate) fn canonical_orthogonalizer(s: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let n = s.nrows();
    // Runs once at SCF setup, serially (called before the iteration loop, no
    // enclosing rayon region). Opt-in BLAS raise (default: the rayon pool size; 1 on a rayon
    // worker) — see the DIIS FDS/SDF comment above for the SAD/free-atom
    // protection argument (identical here: opt_in_blas_threads()'s
    // rayon-worker self-guard resolves to 1 inside guess.rs's run_serial_pool).
    let (s_evals, s_evecs) = with_blas_threads(opt_in_blas_threads(), || {
        ferric_core::linalg::eigh_dc(s, ferric_core::linalg::Uplo::Upper)
    })
    .map_err(|e| FerricError::Lapack(format!("S diag: {e}")))?;
    // eigenvalues ascending: kept columns are those with λ ≥ the effective
    // threshold (default LINDEP_THRESH, overridable via FERRIC_LINDEP_THRESH).
    Ok(canonical_orthogonalizer_from_eigh(n, &s_evals, &s_evecs))
}

pub(crate) fn canonical_orthogonalizer_from_eigh(
    n: usize,
    s_evals: &[f64],
    s_evecs: &Array2<f64>,
) -> Array2<f64> {
    let thresh = lindep_thresh();
    let kept: Vec<usize> = (0..n).filter(|&i| s_evals[i] >= thresh).collect();
    let m = kept.len();
    let mut x = Array2::<f64>::zeros((n, m));
    for (col, &i) in kept.iter().enumerate() {
        let scale = 1.0 / s_evals[i].sqrt();
        for mu in 0..n {
            x[(mu, col)] = s_evecs[(mu, i)] * scale;
        }
    }
    x
}
