//! Response eigenproblems on [`davidson_symmetric`]: the lowest roots of a
//! symmetric operator with a dominant diagonal (orbital-energy differences),
//! started from that diagonal. TDA-TDDFT, matrix-free BSE and ADC(2) call
//! [`davidson_tda`].

use crate::davidson::{
    davidson_symmetric, Expand, NullDirection, Outcome, Restart, SymmetricOptions,
};
use crate::operator::{columns_to_vecs, to_columns, MatrixOperator, SymmetricOperator};
use crate::precond::Olsen;
use crate::{BlockOperator, RitzPairs};
use ferric_core::davidson::{
    guess_indices, guess_vectors, negative_omega_sq_error, resolve_space, DavidsonOutcome,
    DavidsonSettings, NEGATIVE_OMEGA_SQ, POSITIVE_ROOT,
};
use ferric_core::FerricError;
use ferric_tensors::store::{LaneDot, Tier};
use ndarray::{Array1, Array2};

/// The lowest `n_roots` eigenpairs of `op` above `root_floor`, started from the
/// lowest elements of its diagonal `diag` and preconditioned by it.
///
/// At least `max(2·n_roots, n_roots + 8)` start vectors, ties at the cut
/// included, each with a small dense part so the subspace reaches every
/// symmetry block; a restart keeps as many Ritz vectors.
///
/// # Errors
///
/// As [`davidson_symmetric`].
pub fn lowest_from_diagonal<O: SymmetricOperator + ?Sized>(
    op: &mut O,
    diag: &Array1<f64>,
    n_roots: usize,
    settings: &DavidsonSettings,
    root_floor: Option<f64>,
    tier: Tier,
) -> Result<Outcome, FerricError> {
    let dim = diag.len();
    let n_roots = n_roots.min(dim);
    let guess = guess_indices(diag, n_roots);
    let opts = SymmetricOptions {
        n_roots,
        n_track: n_roots,
        conv_tol: settings.conv_tol,
        max_iter: settings.max_iter,
        max_space: resolve_space(settings, guess.len(), n_roots, dim),
        keep: guess.len(),
        restart: Restart::CollapseThenExpand,
        expand: Expand::Unconverged,
        null_direction: NullDirection::Relative(1e-10),
        root_floor,
        accept_full_space: false,
        tier,
    };
    let start = columns_to_vecs(&guess_vectors(dim, &guess));
    let diag = diag.as_standard_layout();
    let precond = Olsen(diag.as_slice().expect("standard layout"));
    davidson_symmetric(op, &precond, start, &opts)
}

/// The lowest `n_roots` positive TDA roots of the symmetric operator whose
/// product is `apply_a` (columns of the argument → columns of `A x`), with
/// diagonal preconditioner `diag`.
///
/// # Errors
///
/// An unconverged root after `settings.max_iter` iterations; a subspace that
/// can grow no further with a root above tolerance; fewer than `n_roots`
/// positive roots; a failed product.
pub fn davidson_tda<F>(
    apply_a: F,
    diag: &Array1<f64>,
    n_roots: usize,
    settings: &DavidsonSettings,
) -> Result<DavidsonOutcome, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    let mut op = MatrixOperator::new(apply_a);
    let floor = Some(POSITIVE_ROOT);
    lowest_from_diagonal(&mut op, diag, n_roots, settings, floor, Tier::Memory)?
        .converged("TDA")
        .map(|p| columns(diag.len(), p))
}

/// The pairs with their vectors as matrix columns.
fn columns(dim: usize, p: RitzPairs) -> DavidsonOutcome {
    DavidsonOutcome {
        vectors: to_columns(dim, &p.vectors),
        eigenvalues: Array1::from(p.eigenvalues),
        residuals: p.residuals,
        iterations: p.iterations,
        products: p.products,
    }
}

/// `H = Δ^½ (A+B) Δ^½`, with the Casida residual as its residual norm.
struct HermitianCasida<F> {
    apply_apb: MatrixOperator<F>,
    /// `Δ^½`.
    half: Vec<f64>,
}

impl<F> HermitianCasida<F> {
    fn scale(&self, x: &[f64]) -> Vec<f64> {
        x.iter().zip(&self.half).map(|(x, h)| x * h).collect()
    }
}

impl<F> BlockOperator for HermitianCasida<F>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    fn apply(&mut self, x: &[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError> {
        let scaled: Vec<Vec<f64>> = x.iter().map(|v| self.scale(v)).collect();
        let refs: Vec<&[f64]> = scaled.iter().map(Vec::as_slice).collect();
        let out = self.apply_apb.apply(&refs)?;
        Ok(out.iter().map(|v| self.scale(v)).collect())
    }
}

impl<F> SymmetricOperator for HermitianCasida<F>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    fn residual_norm(&self, w2: f64, r: &[f64]) -> f64 {
        let dr = self.scale(r);
        LaneDot::dot(&dr, &dr).sqrt() / (std::f64::consts::SQRT_2 * w2.powf(0.75))
    }

    fn check_ritz(&self, w2: &[f64]) -> Result<(), FerricError> {
        match w2.iter().find(|&&w| w < -NEGATIVE_OMEGA_SQ) {
            Some(&w) => Err(negative_omega_sq_error(w)),
            None => Ok(()),
        }
    }
}

/// The lowest `n_roots` positive Casida roots when `A − B = Δ` is diagonal
/// and positive (no exact exchange: `apply_apb` maps the columns of its
/// argument to the columns of `(A+B) x`, and `delta` is `Δ`).
///
/// Then `(A−B)^½ = Δ^½`, and the Casida problem is the symmetric
/// `H z = Ω² z`, `H = Δ^½ (A+B) Δ^½`, solved with one correction per
/// unconverged root (PySCF's `TDDFTNoHybrid`) instead of the two of
/// [`davidson_casida`](ferric_core::davidson::davidson_casida), and the
/// preconditioner `Δ²` (H's diagonal without the coupling). With unit `z`,
/// `X+Y = Ω^{-½} Δ^½ z` carries `(X+Y)·(X−Y) = 1` for
/// `X−Y := (A+B)(X+Y)/Ω`, as the dense solve and the general one.
///
/// Convergence is judged in the general solver's residual: with that
/// `X−Y`, `r+ = 0` and `r− = Δ(X−Y) − Ω(X+Y) = Ω^{-3/2} Δ^½ r_H` for the H
/// residual `r_H = H z − Ω² z`, so the reported `√((‖r+‖² + ‖r−‖²)/2)` is
/// `‖Δ^½ r_H‖ / (√2 Ω^{3/2})`.
///
/// Not called by the drivers: fewer products than the general solve on
/// water/cc-pVDZ and benzene/octane def2-SVP PBE, but 24 iterations against
/// 10 and a 24% slower f_xc product on octane/def2-TZVP (2026-12-06).
///
/// # Errors
///
/// As [`davidson_tda`]; a `Δ` element that is not positive (then `A − B`
/// is not positive definite) and a negative `Ω²` are refused as RPA
/// instabilities.
pub fn davidson_casida_diagonal_amb<F>(
    apply_apb: F,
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
    let mut op = HermitianCasida {
        apply_apb: MatrixOperator::new(apply_apb),
        half: delta.iter().map(|d| d.sqrt()).collect(),
    };
    let diag = delta.mapv(|d| d * d);
    let floor = Some(POSITIVE_ROOT);
    let mut p = lowest_from_diagonal(&mut op, &diag, n_roots, settings, floor, Tier::Memory)?
        .converged("Casida")?;
    for (w2, z) in p.eigenvalues.iter_mut().zip(&mut p.vectors) {
        *w2 = w2.sqrt();
        let root = w2.sqrt();
        *z = op.scale(z);
        z.iter_mut().for_each(|x| *x /= root);
    }
    Ok(columns(delta.len(), p))
}
