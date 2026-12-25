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
//! The factorizations themselves are [`crate::metric::cholesky_inverse_sqrt`]
//! and [`crate::metric::eigh_inverse_sqrt`]; this module only chooses between
//! them, so a factor built here has the bits those functions give.

use crate::metric::{cholesky_inverse_sqrt, eigh_inverse_sqrt};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::{Operator, OperatorKind};
use ferric_integrals::threeindex;
use ndarray::Array2;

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
    /// The symmetric regularized `V^{-1/2}`: square, near-null modes dropped.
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
