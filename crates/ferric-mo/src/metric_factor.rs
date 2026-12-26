//! The one place that picks the RI metric factor for an operator.
//!
//! A dressed RI factor is `B = F (Q|pq)` with `F V Fᵀ = I` on the kept modes
//! (`V = (P|op|Q)`), so that `BᵀB = (pq|P) V⁻¹ (Q|rs)`. Which `F` depends on
//! the kernel:
//!
//! | operator | metric | factor |
//! |---|---|---|
//! | Coulomb, erfc, terfc, Yukawa, ... (positive definite) | `V = L Lᵀ` | [`MetricFactor::Cholesky`]: `F = L⁻¹` (lower triangular) |
//! | erf (near-null tail in a Coulomb aux basis) | `V = U diag(λ) Uᵀ` | [`MetricFactor::Eigh`]: symmetric `V^{-1/2}`, modes with `λ < 1e-10` dropped |
//! | terf (indefinite kernel) | none | [`MetricFactor::Signed`]: Coulomb RI minus terfc RI, each in its own Cholesky metric |
//!
//! terf has no inverse square root: its Fourier transform changes sign, so
//! the metric is indefinite and dropping its negative modes fits the positive
//! part of the kernel only. It is formed as `terf = Coulomb − terfc` (an exact
//! identity of the kernels), each part fitted in its own positive definite
//! metric, and enters a method as a signed factor ([`crate::pair_blocks::SignedBOv`]).
//!
//! A fit that must have no step along a path of geometries takes
//! [`MetricFactor::faded`] instead of the erf row: the same modes, faded out
//! between 1e-9 and 1e-10 instead of cut at 1e-10.
//!
//! The factorizations themselves are [`crate::metric::cholesky_inverse_sqrt`]
//! and [`crate::metric::eigh_inverse_sqrt`]; this module only chooses between
//! them, so a factor built here has the bits those functions give.

use crate::metric::{cholesky_inverse_sqrt, eigh_inverse_sqrt, faded_inverse_sqrt};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::{Operator, OperatorKind};
use ferric_integrals::threeindex;
use ndarray::{concatenate, s, Array2, ArrayView2, Axis};

/// One positive definite part of a [`MetricFactor::Signed`]: the operator of
/// its 3-index integrals and its Cholesky factor `L⁻¹`.
#[derive(Debug, Clone)]
pub struct SignedPart {
    /// The operator the part's 3-index integrals `(Q|op|pq)` are built with.
    pub op: Operator,
    /// `L⁻¹` of that operator's metric.
    pub factor: Array2<f64>,
}

/// The dressing `F` of an operator's RI factor (see the module docs).
#[derive(Debug, Clone)]
pub enum MetricFactor {
    /// `F = L⁻¹` with `V = L Lᵀ`: square and lower triangular, its upper
    /// triangle exact zeros (the MO stream skips them).
    Cholesky(Array2<f64>),
    /// From the eigenvalues, near-null modes dropped (the symmetric `V^{-1/2}`)
    /// or faded out ([`MetricFactor::faded`], one row per mode); square.
    Eigh(Array2<f64>),
    /// terf as Coulomb RI (`pos`, sign +1) minus terfc RI (`neg`, sign −1).
    Signed {
        /// The Coulomb part.
        pos: Box<SignedPart>,
        /// The terfc part of the same `(r0, ω)`.
        neg: Box<SignedPart>,
    },
}

/// The `(pos, neg)` operators of a kernel fitted as a signed factor: terf
/// (any `(r0, ω)`) as Coulomb minus terfc of the same `(r0, ω)`; `None` for
/// a kernel with a positive definite metric.
pub fn signed_split(op: Operator) -> Option<(Operator, Operator)> {
    match op.kind {
        OperatorKind::Terf => Some((
            Operator::coulomb(),
            Operator::terfc_with_omega(op.distance, op.omega),
        )),
        _ => None,
    }
}

impl MetricFactor {
    /// [`MetricFactor::faded`] if `fade`, else [`MetricFactor::for_operator`].
    pub fn for_operator_or_faded(
        op: Operator,
        dfbs: &PreparedBasis,
        fade: bool,
    ) -> Result<Self, FerricError> {
        if fade {
            return Self::faded(op, dfbs);
        }
        Self::for_operator(op, dfbs)
    }

    /// Build the metric `(P|op|Q)` in `dfbs` (both metrics for terf) and
    /// factor it as `op` requires.
    pub fn for_operator(op: Operator, dfbs: &PreparedBasis) -> Result<Self, FerricError> {
        match signed_split(op) {
            Some((pos, neg)) => {
                let part = |op: Operator| -> Result<SignedPart, FerricError> {
                    let v = threeindex::coulomb_metric_2c(op, dfbs)?;
                    Ok(SignedPart {
                        op,
                        factor: cholesky_inverse_sqrt(&v)?,
                    })
                };
                Ok(MetricFactor::Signed {
                    pos: Box::new(part(pos)?),
                    neg: Box::new(part(neg)?),
                })
            }
            None => Self::of_metric(op, &threeindex::coulomb_metric_2c(op, dfbs)?),
        }
    }

    /// Factor an already built metric `v` of `op`. terf is refused: its
    /// signed factor needs two metrics ([`Self::for_operator`] builds them).
    pub fn of_metric(op: Operator, v: &Array2<f64>) -> Result<Self, FerricError> {
        match op.kind {
            OperatorKind::Terf => Err(FerricError::General(
                "MetricFactor: the terf kernel is not positive definite, so its RI metric is \
                 indefinite and has no inverse square root; terf is fitted as Coulomb RI minus \
                 terfc RI (MetricFactor::for_operator builds that signed factor)"
                    .into(),
            )),
            OperatorKind::ErfCoulomb => Ok(MetricFactor::Eigh(eigh_inverse_sqrt(v)?)),
            _ => Self::cholesky(v),
        }
    }

    /// The factor of a positive definite metric whose near-null modes fade out
    /// smoothly instead of being cut ([`faded_inverse_sqrt`]): for a fit that
    /// must have no step along a path of geometries.
    pub fn faded(op: Operator, dfbs: &PreparedBasis) -> Result<Self, FerricError> {
        if signed_split(op).is_some() {
            return Err(signed_refusal());
        }
        let v = threeindex::coulomb_metric_2c(op, dfbs)?;
        Ok(MetricFactor::Eigh(faded_inverse_sqrt(v)?))
    }

    /// The Cholesky factor `L⁻¹` of `v`, whatever the operator: for a caller
    /// whose downstream reads the triangular structure (GW's
    /// `redress_eigenpotentials` back-substitution, the localized screen).
    pub fn cholesky(v: &Array2<f64>) -> Result<Self, FerricError> {
        Ok(MetricFactor::Cholesky(cholesky_inverse_sqrt(v)?))
    }

    /// The one dressing matrix of an unsigned factor. A signed factor has two
    /// and is refused: the caller must take the signed path.
    pub fn matrix(&self) -> Result<&Array2<f64>, FerricError> {
        match self {
            MetricFactor::Cholesky(m) | MetricFactor::Eigh(m) => Ok(m),
            MetricFactor::Signed { .. } => Err(signed_refusal()),
        }
    }

    /// [`Self::matrix`] by value.
    pub fn into_matrix(self) -> Result<Array2<f64>, FerricError> {
        match self {
            MetricFactor::Cholesky(m) | MetricFactor::Eigh(m) => Ok(m),
            MetricFactor::Signed { .. } => Err(signed_refusal()),
        }
    }

    /// Dressed rows of the factor (`F.nrows()`): `naux`, or fewer for an
    /// [`MetricFactor::Eigh`] factor whose dropped modes were removed by the
    /// caller. For a signed factor, the rows of both parts.
    pub fn rows(&self) -> usize {
        match self {
            MetricFactor::Cholesky(m) | MetricFactor::Eigh(m) => m.nrows(),
            MetricFactor::Signed { pos, neg } => pos.factor.nrows() + neg.factor.nrows(),
        }
    }
}

/// The dressing of a kernel fitted in the metric of another one:
/// `(ia|op|jb) ≈ cᵀ V_op c` with the fit `c = V_fit⁻¹ (P|fit|ia)`.
///
/// With `W V_fit Wᵀ = 1` and `W V_op Wᵀ = U diag(λ) Uᵀ` the rows
/// `|λ|^{1/2} Uᵀ W` map `(P|fit|ia)` to a signed factor whose sign is that of
/// `λ`. The kernel's own metric is never inverted, so a zero of `λ` is a zero
/// of the energy and not a pole. For `op = terf` and `fit = erf` of the same
/// omega every `λ` lies in [-1, 1]
/// (`book/src/26-rs-mp2-rpa/09-small-set.md`).
#[derive(Debug, Clone)]
pub struct CrossDressing {
    /// The operator the 3-index integrals are built with.
    pub fit: Operator,
    rows: Array2<f64>,
    n_pos: usize,
}

impl CrossDressing {
    /// The dressing of `op` through the metric of `fit`, both in `dfbs`. The
    /// metric of a kernel with no positive one is the difference of its two
    /// parts ([`signed_split`]).
    pub fn new(op: Operator, fit: Operator, dfbs: &PreparedBasis) -> Result<Self, FerricError> {
        let v = match signed_split(op) {
            None => threeindex::coulomb_metric_2c(op, dfbs)?,
            Some((pos, neg)) => {
                threeindex::coulomb_metric_2c(pos, dfbs)?
                    - threeindex::coulomb_metric_2c(neg, dfbs)?
            }
        };
        let w = MetricFactor::faded(fit, dfbs)?.into_matrix()?;
        Self::from_matrices(fit, w, v)
    }

    /// The most memory [`CrossDressing::new`] holds for `naux` functions.
    pub fn build_bytes(naux: usize) -> usize {
        let strip = naux.min(STRIP);
        (2 * naux + strip)
            .saturating_mul(naux)
            .saturating_mul(size_of::<f64>())
    }

    /// [`CrossDressing::new`] from `w`, the whitening of the metric of `fit`,
    /// and `v`, the metric of the kernel. Works in the memory of its arguments.
    /// Public for the test of that.
    #[doc(hidden)]
    pub fn from_matrices(
        fit: Operator,
        mut w: Array2<f64>,
        mut v: Array2<f64>,
    ) -> Result<Self, FerricError> {
        use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
        use ndarray_linalg::{EighInto, UPLO};
        with_blas_threads(opt_in_blas_threads(), || {
            for mut rows in v.axis_chunks_iter_mut(Axis(0), STRIP) {
                let product = rows.dot(&w.t());
                rows.assign(&product);
            }
            left_multiply(&w, &mut v);
            let (lambda, mut u) = v
                .eigh_into(UPLO::Upper)
                .map_err(|e| FerricError::Lapack(format!("eigh of a cross metric: {e}")))?;
            for (mut column, l) in u.columns_mut().into_iter().zip(&lambda) {
                column *= l.abs().sqrt();
            }
            left_multiply(&u.t(), &mut w);
            drop(u);
            // Eigenvalues ascend: the negative ones come first, reversed here
            // so that the rows with sign +1 do. Not before the product, which
            // BLAS takes with positive strides only.
            w.invert_axis(Axis(0));
            let mut rows = in_standard_layout(w);
            let mut n_pos = lambda.iter().filter(|l| **l >= 0.0).count();
            // A part without rows is a zero row, so that no consumer meets an
            // empty factor.
            let zero = Array2::zeros((1, rows.ncols()));
            if n_pos == rows.nrows() {
                rows = concatenate![Axis(0), rows, zero];
            } else if n_pos == 0 {
                rows = concatenate![Axis(0), zero, rows];
                n_pos = 1;
            }
            Ok(Self { fit, rows, n_pos })
        })
    }

    /// All rows, those with sign +1 first.
    pub fn matrix(&self) -> &Array2<f64> {
        &self.rows
    }

    /// The number of rows with sign +1.
    pub fn n_pos(&self) -> usize {
        self.n_pos
    }

    /// The rows with sign +1 and those with sign -1.
    pub fn split(&self) -> (ArrayView2<'_, f64>, ArrayView2<'_, f64>) {
        (
            self.rows.slice(s![..self.n_pos, ..]),
            self.rows.slice(s![self.n_pos.., ..]),
        )
    }
}

/// Columns or rows of a square matrix replaced at once by their product with
/// another one.
const STRIP: usize = 128;

/// `a` with its rows contiguous and in order; `a` is freed on return.
fn in_standard_layout(a: Array2<f64>) -> Array2<f64> {
    if a.is_standard_layout() {
        return a;
    }
    a.as_standard_layout().into_owned()
}

/// `m = a m` in the memory of `m`, for a square `a`.
fn left_multiply<S: ndarray::Data<Elem = f64>>(
    a: &ndarray::ArrayBase<S, ndarray::Ix2>,
    m: &mut Array2<f64>,
) {
    for mut columns in m.axis_chunks_iter_mut(Axis(1), STRIP) {
        let product = a.dot(&columns);
        columns.assign(&product);
    }
}

fn signed_refusal() -> FerricError {
    FerricError::General(
        "MetricFactor: this is the signed (terf) factor, Coulomb RI minus terfc RI; it has no \
         single dressing matrix"
            .into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::{basis, mol::Molecule};

    /// The shells of a fitting set that `lr` needs on water. The full set is
    /// nearly singular in an erf metric, whose factor drops the modes below
    /// 1e-10.
    fn water_aux(lr: Operator) -> PreparedBasis {
        let xyz = "3\n\nO 0 0 0.117\nH 0 0.757 -0.47\nH 0 -0.757 -0.47\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let full = basis::bundled("def2-svp-rifit").unwrap();
        let set = ferric_integrals::long_range_aux::long_range_auxiliary(&full, &[8, 1], lr, 1e-2);
        PreparedBasis::new(&mol, &set.unwrap()).unwrap()
    }

    /// `D+ᵀ D+ - D-ᵀ D- = V_erf⁻¹ V_terf V_erf⁻¹`, checked where no inverse is
    /// needed: `V_erf (·) V_erf = V_terf`. The rows' eigenvalues are those of
    /// terf against erf and lie in [-1, 1].
    #[test]
    fn a_cross_dressing_gives_the_kernel_back_and_is_bounded() {
        // Not `use_terf_tables`: it sets the environment, beside other threads.
        let tables = ferric_testkit::paths::workspace_root().join("terf-tables");
        ferric_integrals::terf_tables::set_default_table_dir(Some(tables));
        for (r0, omega) in [(1.38, 1.0 / (1.38 * 2f64.sqrt())), (3.0, 0.9)] {
            let (op, fit) = (Operator::terf_with_omega(r0, omega), Operator::erf(omega));
            let aux = water_aux(fit);
            let d = CrossDressing::new(op, fit, &aux).unwrap();
            let (pos, neg) = d.split();
            assert!(pos.nrows() > 0 && neg.nrows() > 0);
            assert_eq!(pos.nrows(), d.n_pos());
            let v = threeindex::coulomb_metric_2c(fit, &aux).unwrap();
            let terfc = Operator::terfc_with_omega(r0, omega);
            let want = threeindex::coulomb_metric_2c(Operator::coulomb(), &aux).unwrap()
                - threeindex::coulomb_metric_2c(terfc, &aux).unwrap();
            let (p, n) = (pos.dot(&v), neg.dot(&v));
            let got = p.t().dot(&p) - n.t().dot(&n);
            let off = (&got - &want).iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(off < 1e-9, "r0 = {r0}, omega = {omega}: {off:e}");
            // |λ| is the squared length of a row in the fit's norm.
            for part in [&pos, &neg] {
                let lengths = (&part.dot(&v) * part).sum_axis(Axis(1));
                assert!(lengths.iter().all(|l| *l < 1.0 + 1e-8), "{lengths}");
            }
        }
    }

    /// A positive kernel has no negative part, and gets a zero row for it.
    #[test]
    fn a_positive_kernel_has_an_empty_negative_part() {
        let aux = water_aux(Operator::erf(0.9));
        let d = CrossDressing::new(Operator::erf(0.2), Operator::erf(0.9), &aux).unwrap();
        let (_, neg) = d.split();
        assert!(neg.nrows() >= 1);
        assert!(neg.iter().all(|x| x.abs() < 1e-3));
        let same = CrossDressing::new(Operator::coulomb(), Operator::coulomb(), &aux).unwrap();
        assert_eq!(same.n_pos(), aux.nbasis());
        assert_eq!(same.matrix().nrows(), aux.nbasis() + 1);
        assert!(same.split().1.iter().all(|x| *x == 0.0));
    }

    fn spd(n: usize) -> Array2<f64> {
        let a = Array2::from_shape_fn((n, n), |(i, j)| ((i * 7 + j * 3) as f64 * 0.37).sin());
        let mut v = a.t().dot(&a);
        for i in 0..n {
            v[(i, i)] += n as f64;
        }
        v
    }

    /// The choice is the factorization each operator needs, with the bits of
    /// the factorization it delegates to.
    #[test]
    fn picks_the_factor_of_each_operator() {
        let v = spd(9);
        let chol = cholesky_inverse_sqrt(&v).unwrap();
        let eig = eigh_inverse_sqrt(&v).unwrap();
        let bits = |a: &Array2<f64>, b: &Array2<f64>| {
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        for op in [
            Operator::coulomb(),
            Operator::erfc(0.4),
            Operator::terfc(2.0),
        ] {
            match MetricFactor::of_metric(op, &v).unwrap() {
                MetricFactor::Cholesky(m) => assert!(bits(&m, &chol)),
                other => panic!("{op:?}: {other:?}"),
            }
        }
        match MetricFactor::of_metric(Operator::erf(0.4), &v).unwrap() {
            MetricFactor::Eigh(m) => assert!(bits(&m, &eig)),
            other => panic!("erf: {other:?}"),
        }
        assert!(MetricFactor::of_metric(Operator::terf(2.0), &v).is_err());
        assert!(bits(
            MetricFactor::cholesky(&v).unwrap().matrix().unwrap(),
            &chol
        ));
    }

    #[test]
    fn terf_splits_into_coulomb_minus_terfc_of_the_same_parameters() {
        let terf = Operator::terf_with_omega(2.5, 0.7);
        let (pos, neg) = signed_split(terf).unwrap();
        assert_eq!(pos, Operator::coulomb());
        assert_eq!(neg, Operator::terfc_with_omega(2.5, 0.7));
        for op in [
            Operator::coulomb(),
            Operator::erf(0.3),
            Operator::terfc(2.0),
        ] {
            assert!(signed_split(op).is_none());
        }
    }

    #[test]
    fn a_signed_factor_has_no_single_matrix() {
        let v = spd(4);
        let part = |op| SignedPart {
            op,
            factor: cholesky_inverse_sqrt(&v).unwrap(),
        };
        let f = MetricFactor::Signed {
            pos: Box::new(part(Operator::coulomb())),
            neg: Box::new(part(Operator::terfc(2.0))),
        };
        assert!(f.matrix().is_err());
        assert_eq!(f.rows(), 8);
        assert!(f.into_matrix().is_err());
    }
}
