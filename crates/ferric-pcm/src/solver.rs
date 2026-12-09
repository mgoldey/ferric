//! IEF-PCM linear solve for the apparent surface charge `q`, and the
//! resulting solvation ("reaction field") energy.

use ferric_core::FerricError;
use ndarray::{Array1, Array2, OwnedRepr};
use ndarray_linalg::{Factorize, Inverse, LUFactorized, Solve};

/// Result of one IEF-PCM charge solve.
#[derive(Debug, Clone)]
#[must_use]
pub struct PcmChargeResult {
    /// Apparent surface charge at each tessera, in a.u. (symmetrized — see
    /// below).
    pub q: Array1<f64>,
    /// Reaction-field ("solvation") energy contribution: `E_pcm = ½ q·v`,
    /// where `v` is the solute potential at the tesserae. This is the
    /// energy term to be ADDED to the total electronic energy (it is
    /// already negative/stabilizing for a polar solute in a solvent, by
    /// construction of the sign convention below).
    pub e_pcm: f64,
}

/// Solve the IEF-PCM working equation `K q = R v` for the apparent surface
/// charge `q`, given the total (nuclear + electronic) electrostatic
/// potential `v` at the cavity tesserae.
///
/// Following Cancès-Mennucci-Tomasi (and as implemented, non-anisotropic
/// case, by every mainstream PCM code): with the IEF-PCM response operator
/// `Q = K⁻¹ R`, the *symmetric* part of `Q` is applied,
///
/// ```text
///     q = ½ [ K⁻¹ R v + Rᵀ (Kᵀ)⁻¹ v ] = ½ (Q + Qᵀ) v
/// ```
///
/// rather than the bare (non-symmetric) `Q v`, because the raw IEF-PCM
/// operator is not symmetric (`D` is not symmetric) and using it directly
/// would make the reaction-field Fock contribution inconsistent with the
/// energy. Symmetrizing leaves the quadratic form unchanged, so the energy
/// `½ q·v = ½ vᵀ K⁻¹ R v` is exactly the unsymmetrized one. This is PySCF
/// `pcm.py::_get_vind`'s `q_sym = (q + qt)/2` with `qt = Rᵀ (Kᵀ)⁻¹ v`
/// (equation-level cross-check only, no code copied).
///
/// The order of `Rᵀ` and `(Kᵀ)⁻¹` in the second term matters: `(Kᵀ)⁻¹ Rᵀ v`
/// is `(R K⁻¹)ᵀ v`, whose quadratic form `vᵀ R K⁻¹ v` is a different number
/// (`K` and `R` do not commute because `S` does not commute with `D A`).
/// On water/STO-3G at ε = 78.4 that wrong ordering shifts `E_pcm` by
/// 3.2e-4 Ha (5%). `crates/ferric-scf/tests/validation_pcm.rs` pins this
/// solve against PySCF's charges on a shared cavity.
///
/// `energy_conv` is not iterative here: for a single frozen density this is
/// an exact (LAPACK-precision) linear solve, not a fixed-point iteration —
/// the *self-consistency* with the QM density is handled by the SCF outer
/// loop re-calling this once per iteration with the updated `v`.
///
/// Returns `Err(FerricError::Lapack(..))` if either solve is singular
/// (degenerate/ill-conditioned cavity — e.g. two tesserae coincide) rather
/// than silently returning NaN/garbage charges.
pub fn solve_pcm_charges(
    k: &Array2<f64>,
    r: &Array2<f64>,
    v: &Array1<f64>,
) -> Result<PcmChargeResult, FerricError> {
    check_shapes(k.shape(), r, v)?;
    PcmFactors::new(k)?.solve(r, v)
}

fn check_shapes(k_shape: &[usize], r: &Array2<f64>, v: &Array1<f64>) -> Result<(), FerricError> {
    let n = v.len();
    if k_shape != [n, n] || r.shape() != [n, n] {
        return Err(FerricError::General(format!(
            "solve_pcm_charges: shape mismatch — k={k_shape:?}, r={:?}, v.len()={n}",
            r.shape()
        )));
    }
    Ok(())
}

/// The two LU factorizations [`solve_pcm_charges`] needs — of `K` and of a
/// copy of `Kᵀ` — kept so a caller that solves many right-hand sides against
/// one cavity (the SCF loop: `K` depends only on the cavity and `ε`) factors
/// once and pays two `getrs` per solve instead of two `getrf`.
///
/// Bitwise contract: `Solve::solve` on a matrix is `factorize()` (an owned
/// copy, then `getrf`) followed by `getrs` on that factor, so
/// [`PcmFactors::solve`] on factors built at the same BLAS thread count gives
/// the same bits as the factor-every-call path. The separate factor of the
/// `Kᵀ` copy is kept for that reason (`getrs('T')` on `LU(K)` would be only
/// rounding-equal).
#[derive(Clone)]
pub struct PcmFactors {
    n: usize,
    k_lu: LUFactorized<OwnedRepr<f64>>,
    kt_lu: LUFactorized<OwnedRepr<f64>>,
}

impl std::fmt::Debug for PcmFactors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PcmFactors")
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl PcmFactors {
    /// Factor `K` and `Kᵀ` at the current BLAS thread count. Returns
    /// `Err(FerricError::Lapack(..))` when either is singular (a
    /// degenerate/ill-conditioned cavity, e.g. two coincident tesserae).
    pub fn new(k: &Array2<f64>) -> Result<Self, FerricError> {
        let n = k.nrows();
        if k.shape() != [n, n] {
            return Err(FerricError::General(format!(
                "PcmFactors::new: K is not square ({:?})",
                k.shape()
            )));
        }
        let k_lu = k.factorize().map_err(|e| {
            FerricError::Lapack(format!(
                "IEF-PCM charge solve (K q = R v) failed — singular/ill-conditioned cavity: {e}"
            ))
        })?;
        let kt_lu = k.t().to_owned().factorize().map_err(|e| {
            FerricError::Lapack(format!(
                "IEF-PCM transpose solve (Kᵀ x = v) failed — singular/ill-conditioned cavity: {e}"
            ))
        })?;
        Ok(Self { n, k_lu, kt_lu })
    }

    /// Order of the factored `K` (the tessera count).
    pub fn n(&self) -> usize {
        self.n
    }

    /// `K⁻¹` from the stored factor (`getri` on `LU(K)`), for the response
    /// matrix, which needs the operator and not one solve.
    pub fn k_inverse(&self) -> Result<Array2<f64>, FerricError> {
        self.k_lu.inv().map_err(|e| {
            FerricError::Lapack(format!(
                "IEF-PCM response matrix: K is singular (degenerate cavity): {e}"
            ))
        })
    }

    /// [`solve_pcm_charges`] against these factors: `q = ½ [K⁻¹ R v + Rᵀ
    /// (Kᵀ)⁻¹ v]`, `E_pcm = ½ q·v`. `r` must be the `R` built with the
    /// factored `K`.
    pub fn solve(&self, r: &Array2<f64>, v: &Array1<f64>) -> Result<PcmChargeResult, FerricError> {
        check_shapes(&[self.n, self.n], r, v)?;
        let rv = r.dot(v);
        let q1 = self.k_lu.solve(&rv).map_err(|e| {
            FerricError::Lapack(format!(
                "IEF-PCM charge solve (K q = R v) failed — singular/ill-conditioned cavity: {e}"
            ))
        })?;
        let kt_inv_v = self.kt_lu.solve(v).map_err(|e| {
            FerricError::Lapack(format!(
                "IEF-PCM transpose solve (Kᵀ x = v) failed — singular/ill-conditioned cavity: {e}"
            ))
        })?;
        let q2 = r.t().dot(&kt_inv_v);

        let q = 0.5 * (&q1 + &q2);
        let e_pcm = 0.5 * q.dot(v);

        Ok(PcmChargeResult { q, e_pcm })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cavity::{build_cavity, CavityConfig};
    use crate::matrices::{build_k_r, build_s_d};
    use ferric_core::mol::Molecule;

    #[test]
    fn shape_mismatch_is_an_error() {
        let k = Array2::<f64>::eye(3);
        let r = Array2::<f64>::eye(3);
        let v = Array1::<f64>::zeros(4);
        assert!(solve_pcm_charges(&k, &r, &v).is_err());
    }

    #[test]
    fn zero_potential_gives_zero_charge_and_energy() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let tess = build_cavity(&mol, &CavityConfig::default()).unwrap();
        let (s, d) = build_s_d(&tess);
        let (k, r, _f) = build_k_r(&s, &d, &tess, 78.4).unwrap();
        let v = Array1::<f64>::zeros(tess.len());
        let res = solve_pcm_charges(&k, &r, &v).unwrap();
        assert!(res.q.iter().all(|&x| x == 0.0));
        assert_eq!(res.e_pcm, 0.0);
    }

    /// Symmetrizing `Q = K⁻¹R` must leave the energy's quadratic form
    /// unchanged: `½ q_sym·v == ½ vᵀ K⁻¹ R v`. The transposed-product
    /// ordering `(Kᵀ)⁻¹ Rᵀ v` breaks this by ~5% on this cavity, so this test
    /// fails if that ordering comes back.
    #[test]
    fn symmetrized_energy_equals_unsymmetrized_quadratic_form() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let tess = build_cavity(&mol, &CavityConfig::default()).unwrap();
        let (s, d) = build_s_d(&tess);
        let (k, r, _f) = build_k_r(&s, &d, &tess, 78.4).unwrap();
        // A non-uniform potential: a uniform one is too symmetric to expose
        // an operator-ordering error.
        let v = Array1::from_iter(
            tess.iter()
                .map(|t| 0.1 + 0.05 * t.position[2] + 0.02 * t.position[1] * t.position[1]),
        );
        let res = solve_pcm_charges(&k, &r, &v).unwrap();
        let q_raw = k.solve(&r.dot(&v)).unwrap();
        let e_raw = 0.5 * q_raw.dot(&v);
        assert!(
            (res.e_pcm - e_raw).abs() < 1e-10 * e_raw.abs().max(1.0),
            "symmetrized E {} != unsymmetrized E {}",
            res.e_pcm,
            e_raw
        );
    }

    #[test]
    fn uniform_positive_potential_gives_stabilizing_negative_energy() {
        // A uniform positive potential (as if from a positive point charge
        // far away, roughly constant across the cavity) should induce a net
        // negative surface charge (screening) and a net-negative (stabilizing)
        // PCM energy contribution -- the qualitative sign check.
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let tess = build_cavity(&mol, &CavityConfig::default()).unwrap();
        let (s, d) = build_s_d(&tess);
        let (k, r, _f) = build_k_r(&s, &d, &tess, 78.4).unwrap();
        let v = Array1::<f64>::from_elem(tess.len(), 0.1);
        let res = solve_pcm_charges(&k, &r, &v).unwrap();
        assert!(
            res.e_pcm < 0.0,
            "expected stabilizing (negative) E_pcm, got {}",
            res.e_pcm
        );
    }
}
