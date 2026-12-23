//! Block Davidson for the lowest right eigenpairs of a real non-symmetric
//! operator with a caller-supplied product (the EOM-CCSD similarity-
//! transformed Hamiltonian).
//!
//! Rayleigh–Ritz on an orthonormal subspace `V`: `G = Vᵀ A V` is a general
//! real matrix, diagonalized by LAPACK `dgeev`. A target Ritz pair `(θ, y)`
//! gives `x = V y` (unit norm) and the residual `r = A x − θ x`. The
//! correction is Olsen's `t = P r − ε P x`, `P = (θ − D)⁻¹`, `ε = xᵀ P r /
//! xᵀ P x` (so `xᵀ t = 0`), the same step as the TDDFT solver
//! (`ferric_tddft::davidson`), with `D` the caller's diagonal.
//!
//! For a non-symmetric operator the eigenvalue error of a pair with residual
//! `r` is first order in `‖r‖` (`|Δθ| ≲ ‖r‖ ‖l‖ / |lᵀx|` with `l` the left
//! eigenvector), not second order as in the symmetric case, so `conv_tol` is
//! a bound on the energy error up to that condition factor.
//!
//! Targets are the lowest `n_roots` Ritz values by real part above
//! [`POSITIVE_ROOT`](crate::eom_davidson::POSITIVE_ROOT). A target with a
//! non-negligible imaginary part (a complex
//! pair of the projected matrix, which a real symmetric operator never
//! produces) is unconverged: both its real and imaginary Ritz vectors join the
//! subspace, and a pair still complex at `max_iter` is an error.
//!
//! Guess vectors sit on the lowest diagonal elements (ties at the cut
//! included), each with a small deterministic dense part so the subspace
//! reaches every point-group irrep. A collapse keeps the lowest Ritz vectors
//! and reuses their products.

use ferric_core::FerricError;
use ferric_tensors::store::{LaneDot, Tier, VecHistory};
use ndarray::{s, Array1, Array2, Axis};
use ndarray_linalg::Eig;

/// Ritz values at or below this are not roots.
pub const POSITIVE_ROOT: f64 = 1e-10;

/// A Ritz value is complex when `|Im θ|` exceeds this times `max(1, |Re θ|)`.
const COMPLEX_REL: f64 = 1e-10;

/// A correction whose norm after two Gram–Schmidt passes is below this
/// fraction of its norm before is already spanned.
const NULL_DIRECTION_REL: f64 = 1e-10;

/// Smallest `|θ − D|` the diagonal preconditioner divides by.
const PRECOND_FLOOR: f64 = 1e-8;

/// Relative size of the dense part of each guess vector.
const GUESS_SPREAD: f64 = 0.1;

/// Iteration controls of a non-symmetric Davidson solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonsymDavidsonSettings {
    /// Converged when every target root's residual norm `‖A x − θ x‖`
    /// (unit `x`) is at or below this (Hartree).
    pub conv_tol: f64,
    /// Iteration cap; reaching it with an unconverged root is an error.
    pub max_iter: usize,
    /// Largest subspace before a collapse. `None`: `max(n_guess + 10·n_roots,
    /// 50)`. Capped at the dimension.
    pub max_space: Option<usize>,
    /// Where the subspace `V` and its products `A V` live (the plan's
    /// decision); the roots are the same bits on either tier.
    pub tier: Tier,
}

impl Default for NonsymDavidsonSettings {
    fn default() -> Self {
        Self {
            conv_tol: 1e-6,
            max_iter: 100,
            max_space: None,
            tier: Tier::Memory,
        }
    }
}

/// Converged roots of a non-symmetric Davidson solve.
#[derive(Debug, Clone)]
pub struct NonsymDavidsonOutcome {
    /// The lowest `n_roots` eigenvalues above [`POSITIVE_ROOT`], ascending.
    pub eigenvalues: Vec<f64>,
    /// Column n: the unit-norm right eigenvector of root n.
    pub vectors: Array2<f64>,
    /// Final residual norm of each root.
    pub residuals: Vec<f64>,
    /// Iterations taken.
    pub iterations: usize,
    /// Vectors the product was applied to, in total.
    pub products: usize,
}

/// Guess vectors before the degenerate tail of the diagonal is taken in:
/// `max(2 n_roots, n_roots + 8)`, at most `dim`.
fn guess_floor(dim: usize, n_roots: usize) -> usize {
    (2 * n_roots).max(n_roots + 8).min(dim)
}

/// Subspace columns for `n_guess` guess vectors: `max_space` (default
/// `max(n_guess + 10 n_roots, 50)`), raised to `n_guess + 2 n_roots`, at
/// most `dim`.
fn space_for(n_guess: usize, n_roots: usize, max_space: Option<usize>, dim: usize) -> usize {
    max_space
        .unwrap_or_else(|| (n_guess + 10 * n_roots).max(50))
        .max(n_guess + 2 * n_roots)
        .min(dim)
}

/// The subspace columns [`davidson_nonsymmetric`] keeps (vectors and
/// products each) for `n_roots` roots of the operator with diagonal `diag`:
/// the guess count with its degenerate tail, the `max_space` floor and the
/// dimension cap. A caller that charges memory for the subspace charges this.
#[must_use]
pub fn nonsym_max_space(diag: &Array1<f64>, n_roots: usize, max_space: Option<usize>) -> usize {
    let dim = diag.len();
    let n_roots = n_roots.min(dim);
    space_for(guess_indices(diag, n_roots).len(), n_roots, max_space, dim)
}

/// [`nonsym_max_space`] before the diagonal is known: the same rule with the
/// guess count's floor, so it is exact unless the diagonal is degenerate at
/// the edge of the guess set (then [`nonsym_max_space`] is larger). `dim`
/// may be `usize::MAX` when the dimension is not known yet either.
#[must_use]
pub fn nonsym_max_space_floor(dim: usize, n_roots: usize, max_space: Option<usize>) -> usize {
    let n_roots = n_roots.min(dim);
    space_for(guess_floor(dim, n_roots), n_roots, max_space, dim)
}

fn guess_indices(diag: &Array1<f64>, n_roots: usize) -> Vec<usize> {
    let dim = diag.len();
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| diag[a].total_cmp(&diag[b]).then(a.cmp(&b)));
    let mut n = guess_floor(dim, n_roots);
    while n < dim && (diag[order[n]] - diag[order[n - 1]]).abs() <= 1e-8 {
        n += 1;
    }
    order.truncate(n);
    order
}

/// A deterministic value in [−1, 1) from `seed` (one SplitMix64 step).
fn splitmix_unit(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

fn guess_vectors(dim: usize, idx: &[usize]) -> Result<Array2<f64>, FerricError> {
    let amp = GUESS_SPREAD / (dim as f64).sqrt();
    let mut v = Array2::from_shape_fn((dim, idx.len()), |(i, k)| {
        amp * splitmix_unit(((k as u64) << 32) | i as u64)
    });
    for (k, &i) in idx.iter().enumerate() {
        v[(i, k)] += 1.0;
    }
    orthonormalize_against(None, v)
}

/// Orthonormalize the columns of `t` against the orthonormal subspace `v`
/// (when given) and among themselves (two classical Gram–Schmidt passes),
/// dropping columns already spanned.
fn orthonormalize_against(
    v: Option<&Subspace>,
    t: Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let mut kept: Vec<Array1<f64>> = Vec::new();
    for col in t.columns() {
        let mut c = col.to_owned();
        let n0 = ldot(&c, &c).sqrt();
        if n0 == 0.0 || !n0.is_finite() {
            continue;
        }
        c /= n0;
        for _ in 0..2 {
            if let Some(v) = v.filter(|v| v.ncols() > 0) {
                let proj = v.project(&c)?;
                let (vp, _) = v.combine(&proj, false)?;
                c -= &vp;
            }
            for k in &kept {
                let p = ldot(k, &c);
                c.scaled_add(-p, k);
            }
        }
        let n1 = ldot(&c, &c).sqrt();
        if n1 > NULL_DIRECTION_REL {
            c /= n1;
            kept.push(c);
        }
    }
    let mut out = Array2::<f64>::zeros((t.nrows(), kept.len()));
    for (k, c) in kept.into_iter().enumerate() {
        out.column_mut(k).assign(&c);
    }
    Ok(out)
}

fn append_columns(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    ndarray::concatenate(Axis(1), &[a.view(), b.view()]).expect("same row count")
}

/// Olsen's correction `t = P r − ε P x`, `P = (θ − D)⁻¹`, `xᵀ t = 0`.
fn olsen_correction(
    r: &Array1<f64>,
    x: &ndarray::ArrayView1<f64>,
    theta: f64,
    diag: &Array1<f64>,
) -> Array1<f64> {
    let p = diag.mapv(|d| {
        let den = theta - d;
        1.0 / if den.abs() < PRECOND_FLOOR {
            PRECOND_FLOOR.copysign(den)
        } else {
            den
        }
    });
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

/// One Ritz pair of the projected matrix, real part of the coefficients and
/// (for a complex value) the imaginary part.
struct Ritz {
    theta: f64,
    complex: bool,
    re: Array1<f64>,
    im: Array1<f64>,
}

/// Ritz pairs of `G`, ordered by real part, keeping those above
/// [`POSITIVE_ROOT`].
fn ritz_pairs(g: &Array2<f64>) -> Result<Vec<Ritz>, FerricError> {
    let (w, y) = g.eig().map_err(|e| {
        FerricError::General(format!(
            "EOM Davidson: subspace diagonalization failed: {e}"
        ))
    })?;
    let mut order: Vec<usize> = (0..w.len()).collect();
    order.sort_by(|&a, &b| w[a].re.total_cmp(&w[b].re).then(a.cmp(&b)));
    let mut out = Vec::new();
    for k in order {
        if w[k].re <= POSITIVE_ROOT {
            continue;
        }
        // Of a conjugate pair keep the member with Im > 0 (its vector carries
        // both real directions).
        let complex = w[k].im.abs() > COMPLEX_REL * w[k].re.abs().max(1.0);
        if complex && w[k].im < 0.0 {
            continue;
        }
        let col = y.column(k);
        out.push(Ritz {
            theta: w[k].re,
            complex,
            re: col.mapv(|c| c.re),
            im: col.mapv(|c| c.im),
        });
    }
    Ok(out)
}

fn residual_list(residuals: &[f64]) -> String {
    let listed: Vec<String> = residuals.iter().map(|r| format!("{r:.2e}")).collect();
    listed.join(", ")
}

/// The subspace `V` and its products `A V`: two [`VecHistory`]s of the
/// same columns (slot `k` is column `k`; the subspace never exceeds the
/// capacity, and a collapse rewrites both from slot 0), plus the cached
/// projected matrix `G = Vᵀ A V`. Every inner product is a [`LaneDot`] and
/// every combination `Σ_k c_k v_k` accumulates from zero in column order, so
/// the solve is the same bits whether the histories are in memory or on
/// scratch disk.
struct Subspace {
    v: VecHistory,
    av: VecHistory,
    g: Array2<f64>,
}

impl Subspace {
    fn new(cap: usize, dim: usize, tier: Tier) -> Result<Self, FerricError> {
        Ok(Self {
            v: VecHistory::new(cap, dim, "EOM Davidson subspace V", tier)?,
            av: VecHistory::new(cap, dim, "EOM Davidson products AV", tier)?,
            g: Array2::zeros((0, 0)),
        })
    }

    fn ncols(&self) -> usize {
        self.v.len()
    }

    fn slots(&self) -> Vec<usize> {
        (0..self.ncols()).collect()
    }

    /// Append the columns of `new` and their products `anew`, extending `G`
    /// by the new rows and columns only.
    fn append(&mut self, new: &Array2<f64>, anew: &Array2<f64>) -> Result<(), FerricError> {
        let m0 = self.ncols();
        for (c, ac) in new.columns().into_iter().zip(anew.columns()) {
            self.v.push(&c.to_vec())?;
            self.av.push(&ac.to_vec())?;
        }
        let m = self.ncols();
        let mut g = Array2::<f64>::zeros((m, m));
        g.slice_mut(s![..m0, ..m0]).assign(&self.g);
        let all = self.slots();
        let mut buf = vec![0.0; self.v.dim()];
        // Columns j ≥ m0: <v_i, av_j> for every i.
        for j in m0..m {
            self.av.read(j, &mut buf)?;
            let col = self.v.dots_with(&all, &buf)?;
            for (i, x) in col.into_iter().enumerate() {
                g[(i, j)] = x;
            }
        }
        // Rows i ≥ m0 of the old columns: <v_i, av_j> for j < m0.
        let old: Vec<usize> = (0..m0).collect();
        for i in m0..m {
            self.v.read(i, &mut buf)?;
            let row = self.av.dots_with(&old, &buf)?;
            for (j, x) in row.into_iter().enumerate() {
                g[(i, j)] = x;
            }
        }
        self.g = g;
        Ok(())
    }

    /// `V c` and, when `with_products`, `A V c`.
    fn combine(
        &self,
        c: &Array1<f64>,
        with_products: bool,
    ) -> Result<(Array1<f64>, Option<Array1<f64>>), FerricError> {
        let slots = self.slots();
        let coef = c.to_vec();
        let mut x = Array1::<f64>::zeros(self.v.dim());
        self.v
            .combine(&coef, &slots, x.as_slice_mut().expect("fresh"))?;
        let ax = if with_products {
            let mut ax = Array1::<f64>::zeros(self.v.dim());
            self.av
                .combine(&coef, &slots, ax.as_slice_mut().expect("fresh"))?;
            Some(ax)
        } else {
            None
        };
        Ok((x, ax))
    }

    /// `Vᵀ c`.
    fn project(&self, c: &Array1<f64>) -> Result<Array1<f64>, FerricError> {
        let p = self
            .v
            .dots_with(&self.slots(), c.as_slice().expect("standard layout"))?;
        Ok(Array1::from(p))
    }

    /// Replace the subspace by the orthonormal columns `q` (in `span(V)`) and
    /// their products `A V (Vᵀ q)`, exact because `q` lies in `span(V)`.
    fn collapse(&mut self, q: &Array2<f64>) -> Result<(), FerricError> {
        let mut aq = Array2::<f64>::zeros(q.raw_dim());
        for (k, col) in q.columns().into_iter().enumerate() {
            let c = self.project(&col.to_owned())?;
            let (_, ax) = self.combine(&c, true)?;
            aq.column_mut(k).assign(&ax.expect("products requested"));
        }
        self.v.clear();
        self.av.clear();
        self.g = Array2::zeros((0, 0));
        self.append(q, &aq)
    }
}

/// `xᵀ y` as one [`LaneDot`] (both standard layout).
fn ldot(x: &Array1<f64>, y: &Array1<f64>) -> f64 {
    LaneDot::dot(
        x.as_slice().expect("standard layout"),
        y.as_slice().expect("standard layout"),
    )
}

/// The lowest `n_roots` right eigenpairs (by real part, above
/// [`POSITIVE_ROOT`]) of the operator whose product is `apply` (columns of
/// the argument → columns of `A x`), preconditioned by `diag`.
///
/// The subspace and its products live at `settings.tier` (`Subspace`).
///
/// # Errors
///
/// An unconverged or still-complex root after `settings.max_iter`
/// iterations; a subspace that can grow no further with a root above
/// tolerance; fewer than `n_roots` roots above [`POSITIVE_ROOT`] in the full
/// space; a failed product, subspace diagonalization or scratch-disk IO.
pub fn davidson_nonsymmetric<F>(
    mut apply: F,
    diag: &Array1<f64>,
    n_roots: usize,
    settings: &NonsymDavidsonSettings,
) -> Result<NonsymDavidsonOutcome, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    let dim = diag.len();
    let n_roots = n_roots.min(dim);
    let guess = guess_indices(diag, n_roots);
    let max_space = space_for(guess.len(), n_roots, settings.max_space, dim);
    let mut sub = Subspace::new(max_space, dim, settings.tier)?;
    let v0 = guess_vectors(dim, &guess)?;
    let av0 = apply(&v0)?;
    sub.append(&v0, &av0)?;
    drop((v0, av0));
    let mut products = sub.ncols();
    let mut residuals: Vec<f64> = Vec::new();
    for iter in 1..=settings.max_iter {
        let ritz = ritz_pairs(&sub.g)?;
        let tg = &ritz[..ritz.len().min(n_roots)];
        let mut corr = Array2::<f64>::zeros((dim, 0));
        let mut x_all = Array2::<f64>::zeros((dim, tg.len()));
        residuals.clear();
        let mut any_complex = false;
        for (k, p) in tg.iter().enumerate() {
            let (x0, ax0) = sub.combine(&p.re, true)?;
            let ax0 = ax0.expect("products requested");
            let nx = ldot(&x0, &x0).sqrt();
            let x = &x0 / nx;
            let ax = ax0 / nx;
            let r = &ax - &(p.theta * &x);
            let rn = ldot(&r, &r).sqrt();
            x_all.column_mut(k).assign(&x);
            if p.complex {
                any_complex = true;
                residuals.push(f64::INFINITY);
                let (xi, _) = sub.combine(&p.im, false)?;
                corr = append_columns(&corr, &xi.insert_axis(Axis(1)));
            } else {
                residuals.push(rn);
            }
            if p.complex || rn > settings.conv_tol {
                let t = olsen_correction(&r, &x.view(), p.theta, diag);
                corr = append_columns(&corr, &t.insert_axis(Axis(1)));
            }
        }
        let full_space = sub.ncols() == dim;
        if corr.ncols() == 0 && (tg.len() == n_roots || full_space) && !any_complex {
            if tg.len() < n_roots {
                return Err(FerricError::General(format!(
                    "EOM Davidson: only {} of {n_roots} roots lie above {POSITIVE_ROOT:e} in the \
                     {dim}-dimensional space",
                    tg.len()
                )));
            }
            return Ok(NonsymDavidsonOutcome {
                eigenvalues: tg.iter().map(|p| p.theta).collect(),
                vectors: x_all,
                residuals,
                iterations: iter,
                products,
            });
        }
        if sub.ncols() + corr.ncols() > max_space {
            // Collapse onto the lowest Ritz vectors (real and imaginary parts
            // of complex ones), reusing the products.
            let keep = guess.len().max(n_roots).min(ritz.len());
            let mut q = Array2::<f64>::zeros((dim, 0));
            for p in &ritz[..keep] {
                let (x, _) = sub.combine(&p.re, false)?;
                q = append_columns(&q, &x.insert_axis(Axis(1)));
                if p.complex {
                    let (xi, _) = sub.combine(&p.im, false)?;
                    q = append_columns(&q, &xi.insert_axis(Axis(1)));
                }
            }
            let q = orthonormalize_against(None, q)?;
            sub.collapse(&q)?;
        }
        let new = orthonormalize_against(Some(&sub), corr)?;
        if new.ncols() == 0 {
            return Err(FerricError::General(format!(
                "EOM Davidson: the subspace ({} of {dim} dimensions) cannot grow, with root \
                 residuals [{}] above conv_tol {:e}",
                sub.ncols(),
                residual_list(&residuals),
                settings.conv_tol
            )));
        }
        let anew = apply(&new)?;
        products += new.ncols();
        sub.append(&new, &anew)?;
    }
    Err(FerricError::General(format!(
        "EOM Davidson did not converge in {} iterations: root residuals [{}] against conv_tol \
         {:e} (inf = a complex Ritz pair)",
        settings.max_iter,
        residual_list(&residuals),
        settings.conv_tol
    )))
}

/// All eigenvalues of the dense matrix `a` with real part above
/// [`POSITIVE_ROOT`], ascending by real part, as `(re, im)` pairs. The
/// oracle the Davidson roots are tested against.
///
/// # Errors
///
/// A failed LAPACK `dgeev`.
pub fn dense_eigenvalues(a: &Array2<f64>) -> Result<Vec<(f64, f64)>, FerricError> {
    let (w, _) = a
        .eig()
        .map_err(|e| FerricError::General(format!("dense eig failed: {e}")))?;
    let mut out: Vec<(f64, f64)> = w
        .iter()
        .filter(|c| c.re > POSITIVE_ROOT)
        .map(|c| (c.re, c.im))
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A non-symmetric matrix with known real spectrum: S diag(λ) S⁻¹ with S
    /// upper unit-triangular, so S⁻¹ is exact by back substitution.
    fn similar_to_diagonal(lams: &[f64]) -> Array2<f64> {
        let n = lams.len();
        let mut s = Array2::<f64>::eye(n);
        for i in 0..n {
            for j in i + 1..n {
                s[(i, j)] = 0.05 * splitmix_unit((i * n + j) as u64);
            }
        }
        // S⁻¹ of a unit upper-triangular matrix, column by column.
        let mut sinv = Array2::<f64>::eye(n);
        for j in 0..n {
            for i in (0..j).rev() {
                let mut acc = 0.0;
                for k in i + 1..=j {
                    acc += s[(i, k)] * sinv[(k, j)];
                }
                sinv[(i, j)] = -acc;
            }
        }
        let d = Array2::from_diag(&Array1::from(lams.to_vec()));
        s.dot(&d).dot(&sinv)
    }

    #[test]
    fn finds_the_lowest_roots_of_a_non_symmetric_matrix() {
        let n = 120;
        let lams: Vec<f64> = (0..n).map(|k| 0.3 + 0.01 * k as f64).collect();
        let a = similar_to_diagonal(&lams);
        let asym = (&a - &a.t()).iter().map(|x| x.abs()).fold(0.0, f64::max);
        assert!(asym > 1e-3, "test matrix is not non-symmetric enough");
        let diag = a.diag().to_owned();
        let out = davidson_nonsymmetric(
            |x| Ok(a.dot(x)),
            &diag,
            4,
            &NonsymDavidsonSettings {
                conv_tol: 1e-10,
                max_iter: 200,
                max_space: Some(20),
                tier: Tier::Memory,
            },
        )
        .unwrap();
        for (k, &e) in out.eigenvalues.iter().enumerate() {
            assert!((e - lams[k]).abs() < 1e-9, "root {k}: {e} vs {}", lams[k]);
        }
        let dense = dense_eigenvalues(&a).unwrap();
        assert!((dense[0].0 - lams[0]).abs() < 1e-12);
    }

    /// The subspace a caller charges for: the floor rule matches the solver's
    /// rule on a non-degenerate diagonal, a degenerate edge of the guess set
    /// only adds columns, and both respect the floor and the dimension cap.
    /// MUTATION: drop `.max(n_guess + 2 * n_roots)` from `space_for` → the
    /// `Some(1)` assertions fail.
    #[test]
    fn subspace_size_matches_the_solver_rule() {
        let dim = 1000;
        let distinct = Array1::from_shape_fn(dim, |k| 0.1 + 1e-3 * k as f64);
        // 5 roots: 13 guesses, so at least 13 + 10 columns whatever is asked.
        assert_eq!(nonsym_max_space(&distinct, 5, Some(1)), 23);
        assert_eq!(nonsym_max_space_floor(dim, 5, Some(1)), 23);
        assert_eq!(nonsym_max_space_floor(usize::MAX, 5, Some(1)), 23);
        assert_eq!(nonsym_max_space(&distinct, 5, None), 63);
        assert_eq!(nonsym_max_space_floor(dim, 5, None), 63);
        // Twenty equal values straddling the 13th guess pull them all in.
        let mut degenerate = distinct.clone();
        for k in 10..30 {
            degenerate[k] = 0.05;
        }
        for k in 0..10 {
            degenerate[k] = 0.0;
        }
        assert_eq!(nonsym_max_space(&degenerate, 5, Some(1)), 30 + 10);
        assert!(nonsym_max_space(&degenerate, 5, None) >= nonsym_max_space_floor(dim, 5, None));
        // The dimension caps everything.
        let small = Array1::from_shape_fn(15, |k| k as f64);
        assert_eq!(nonsym_max_space(&small, 5, None), 15);
        assert_eq!(nonsym_max_space_floor(15, 5, Some(1)), 15);
    }
}
