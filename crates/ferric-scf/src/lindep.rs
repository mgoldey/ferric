//! What the SCF dropped from a nearly linearly dependent basis.
//!
//! The canonical orthogonalizer removes every overlap eigenvector with an
//! eigenvalue below the cutoff (`FERRIC_LINDEP_THRESH`, default 1e-6), so the
//! energy is that of a smaller space than the basis named in the input.
//! [`ScfResult::linear_dependence`] states how much smaller. It is read off
//! the orbitals, so it holds for every solver and for a result read from a
//! file.

use crate::result::ScfResult;
use ferric_core::linalg::{eigvalsh_dc, Uplo};
use ferric_core::orbitals::{leading_columns, retained_mo_count};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};

/// The functions an SCF dropped ([`ScfResult::linear_dependence`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearDependence {
    /// Basis functions.
    pub n_basis: usize,
    /// Orbitals kept.
    pub retained: usize,
    /// The overlap eigenvalue below which a direction is dropped.
    pub cutoff: f64,
    /// The smallest overlap eigenvalue kept.
    pub smallest_kept: f64,
}

/// Orbitals an SCF in `obs` keeps, known before it runs: the overlap
/// eigenvalues at or above the cutoff, counted by the SCF's own orthogonalizer.
///
/// # Errors
///
/// The overlap cannot be diagonalized.
pub fn retained_orbitals(obs: &PreparedBasis) -> Result<usize, FerricError> {
    let s = ferric_integrals::oneelectron::overlap(obs);
    Ok(crate::rhf::canonical_orthogonalizer(&s)?.ncols())
}

/// One `lindep` output line: the cutoff, then what the cut kept. Molecular
/// and periodic runs print the same line.
pub fn lindep_line(cutoff: f64, kept: &str) -> String {
    format!("  lindep     = threshold {cutoff:.1e}, {kept}")
}

impl LinearDependence {
    /// Functions dropped.
    pub fn dropped(&self) -> usize {
        self.n_basis - self.retained
    }

    /// The output line.
    pub fn line(&self) -> String {
        lindep_line(
            self.cutoff,
            &format!(
                "kept {} of {} ({} dropped), smallest kept eigenvalue {:.3e}",
                self.retained,
                self.n_basis,
                self.dropped(),
                self.smallest_kept
            ),
        )
    }

    /// The certificate's `lindep` entry.
    pub fn describe(&self) -> String {
        format!(
            "{} of {} basis functions dropped (overlap eigenvalues below {:.1e}); smallest kept \
             eigenvalue {:.3e}",
            self.dropped(),
            self.n_basis,
            self.cutoff,
            self.smallest_kept
        )
    }

    /// The run log's `lindep` record.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "dropped": self.dropped(),
            "retained": self.retained,
            "n_basis": self.n_basis,
            "cutoff": self.cutoff,
            "smallest_kept_eigenvalue": self.smallest_kept,
        })
    }
}

impl ScfResult {
    /// The functions this SCF dropped, or `None` when it kept them all.
    ///
    /// The retained orbitals are `C = U λ^{-1/2} V` (`U`, `λ` the kept
    /// overlap eigenpairs, `V` orthogonal), so `CᵀC` has the eigenvalues
    /// `1/λ` and its largest one gives the smallest kept `λ`. Nothing is
    /// diagonalized when nothing was dropped.
    pub fn linear_dependence(&self) -> Result<Option<LinearDependence>, FerricError> {
        let c = &self.mos_alpha;
        let (n_basis, retained) = (c.nrows(), retained_mo_count(c)?);
        // No orbital at all is a result assembled by hand, not a cut.
        if retained == 0 || retained >= n_basis {
            return Ok(None);
        }
        let c = leading_columns(c, retained);
        let inverse = with_blas_threads(opt_in_blas_threads(), || {
            eigvalsh_dc(&c.t().dot(&*c), Uplo::Upper)
        })?;
        Ok(Some(LinearDependence {
            n_basis,
            retained,
            cutoff: crate::rhf::lindep_thresh(),
            smallest_kept: 1.0 / inverse[retained - 1],
        }))
    }
}
