//! Fock matrix builder traits.
//!
//! The [`crate::fock::JBuilder`] and [`crate::fock::KBuilder`] traits abstract the Coulomb and exchange
//! matrix construction, allowing future pluggable implementations (e.g., LinK, CFMM).

use ferric_core::FerricError;
use ndarray::Array2;

/// Trait for building the Coulomb matrix J from a density matrix.
pub trait JBuilder {
    /// Build the Coulomb matrix of the AO density `d` into `j`. Some
    /// implementations add to `j` and others overwrite it, so callers pass a
    /// zeroed matrix. Returns the number of ERI quartets computed (0 for the
    /// density-fitted builders).
    fn build(&mut self, d: &Array2<f64>, j: &mut Array2<f64>) -> Result<usize, FerricError>;
    /// Drop state cached from earlier builds (CFMM clears its leaf caches);
    /// a no-op for the stateless builders.
    fn reset(&mut self);
}

/// Trait for building the exchange matrix K from a density matrix.
pub trait KBuilder {
    /// Build the exchange matrix `K_μν = Σ_λσ (μλ|νσ) D_λσ` of the AO density
    /// `d` into `k`. Some implementations add to `k` and others overwrite it,
    /// so callers pass a zeroed matrix. Returns the number of ERI quartets
    /// computed (0 for builders that compute none).
    fn build(&mut self, d: &Array2<f64>, k: &mut Array2<f64>) -> Result<usize, FerricError>;

    /// Build K from occupied MO coefficients `c_occ` (an `(n, nocc)` matrix)
    /// instead of the full `(n, n)` density. This computes exactly
    ///
    ///   K_{μν} = Σ_i Σ_{λσ} (μλ|νσ) C_{λi} C_{σi}
    ///
    /// i.e. the exchange matrix for the density `D = C_occ · C_occᵀ`
    /// (occupation weight 1 per column). K is linear in the density, so a caller
    /// whose physical density carries a scalar occupation factor scales the
    /// RETURNED K rather than pre-scaling `c_occ`: RHF's `D = 2·C_occ·C_occᵀ` is
    /// reproduced by passing the bare `C_occ` and doubling K (`K(D) = 2·K(C·Cᵀ)`
    /// — an exact power-of-2 scaling, no rounding, so the closed-shell SCF
    /// trajectory is perturbed only by the B-vs-D contraction reassociation, not
    /// by a √2 pre-scaling of C). UHF's per-spin `D_σ = C_occ,σ·C_occ,σᵀ` maps
    /// directly (factor 1). Fractional / smeared occupations are NOT expressible
    /// as a plain `C·Cᵀ`, so those paths must keep using [`KBuilder::build`] on
    /// the explicit density.
    ///
    /// The default implementation reconstructs `D = c_occ·c_occᵀ` and delegates
    /// to [`KBuilder::build`] — correct but no speedup (used by `DirectK`/`LinkK`,
    /// which have no density-fit factorization to exploit). `DfK` overrides this
    /// with an O(naux·n²·nocc) half-transform (contract the fitted 3-index tensor
    /// against `c_occ` FIRST), replacing the O(naux·n³) density contraction — the
    /// dominant kernel win at large basis / few occupied orbitals.
    fn build_from_occ(
        &mut self,
        c_occ: &Array2<f64>,
        k: &mut Array2<f64>,
    ) -> Result<usize, FerricError> {
        let d = c_occ.dot(&c_occ.t());
        self.build(&d, k)
    }

    /// Prepare for a `build` on `d`; the open-shell solvers call it before
    /// each per-spin build. LinK rebuilds its density-pair screen here; the
    /// other builders ignore it.
    fn update_density(&mut self, d: &Array2<f64>);
    /// Drop density-dependent state from earlier builds (LinK's density-pair
    /// screen); a no-op for builders that hold none.
    fn reset(&mut self);

    /// Exchange-grid point count of a grid-based (COSX) builder; `None` for
    /// the integral-driven builders. Read only by the COSX grid schedule's
    /// per-iteration record.
    fn exchange_grid_npts(&self) -> Option<usize> {
        None
    }

    /// Whether the SCF may build this K from the density change ΔD on its
    /// incremental iterations (`fock_assembly::DeltaFock`): `K(D_last) +
    /// K(ΔD)` must reproduce `K(D)` to the builder's own integral threshold,
    /// so the converged energy does not depend on the iteration history.
    /// `false` by default. LinK: `true` (its screens are bounds at
    /// `integral_thresh`). COSX: `false`, measured: its default pair and row
    /// screens (`screen_thresh` 1e-7) drop a DIFFERENT set on ΔD than on D,
    /// so the accumulated K is off by ~1e-6 (water/cc-pVDZ, mid-SCF), the
    /// SCF-grid energy by up to ~3e-6 Ha, and benzene/cc-pVDZ RIJCOSX took
    /// 16 iterations instead of 9 (`fock_assembly::delta_fock_tests`).
    fn incremental_exact(&self) -> bool {
        false
    }

    /// Whether this builder can also build the four-centre Coulomb matrix in
    /// the same integral pass as K ([`KBuilder::build_jk`],
    /// [`KBuilder::build_jk_open`]). An SCF with exact J asks once, before
    /// its loop, and then builds J and K together every iteration instead of
    /// running a separate direct-J pass that recomputes the exchange
    /// quartets. `false` by default.
    fn fuses_coulomb(&mut self) -> bool {
        false
    }

    /// Build J and K of the symmetric density `d` in one integral pass,
    /// OVERWRITING `j` and `k`; returns the number of quartets computed.
    /// Called only when [`KBuilder::fuses_coulomb`] said `true`, after
    /// [`KBuilder::update_density`] on the same `d`.
    fn build_jk(
        &mut self,
        _d: &Array2<f64>,
        _j: &mut Array2<f64>,
        _k: &mut Array2<f64>,
    ) -> Result<usize, FerricError> {
        Err(FerricError::General(
            "this exchange builder does not build J".into(),
        ))
    }

    /// The open-shell [`KBuilder::build_jk`]: `J[D_α + D_β]`, `K[D_α]` and
    /// `K[D_β]` in one integral pass, OVERWRITING all three. Called only when
    /// [`KBuilder::fuses_coulomb`] said `true`.
    fn build_jk_open(
        &mut self,
        _d: (&Array2<f64>, &Array2<f64>),
        _j: &mut Array2<f64>,
        _k: (&mut Array2<f64>, &mut Array2<f64>),
    ) -> Result<usize, FerricError> {
        Err(FerricError::General(
            "this exchange builder does not build J".into(),
        ))
    }
}

/// A density-dependent open-shell Fock term for
/// [`crate::uhf::solve_uhf_with_hook`] and
/// [`crate::rohf::solve_rohf_with_hook`]: called with the per-spin densities
/// `(D_α, D_β)` every iteration, it returns `(E, V_α, V_β)`, the term's energy
/// and its potentials `V_σ = ∂E/∂D_σ` (each `(nbasis, nbasis)`, symmetric).
/// The closed-shell counterpart is [`crate::rhf::RhfFockHook`].
pub type SpinFockHook<'a> =
    &'a mut dyn FnMut(
        &Array2<f64>,
        &Array2<f64>,
    ) -> Result<(f64, Array2<f64>, Array2<f64>), FerricError>;

/// Add `hook(d_a, d_b)`'s potentials to `f_a`/`f_b` and return its energy
/// (0 without a hook). `who` names the solver in the shape error.
pub(crate) fn apply_spin_fock_hook(
    hook: Option<&mut SpinFockHook<'_>>,
    who: &str,
    (d_a, d_b): (&Array2<f64>, &Array2<f64>),
    f_a: &mut Array2<f64>,
    f_b: &mut Array2<f64>,
) -> Result<f64, FerricError> {
    let Some(h) = hook else {
        return Ok(0.0);
    };
    let (e, v_a, v_b) = h(d_a, d_b)?;
    if v_a.dim() != f_a.dim() || v_b.dim() != f_b.dim() || !e.is_finite() {
        return Err(FerricError::General(format!(
            "{who}: hook returned V_a/V_b of shapes {:?}/{:?} (expected {:?}) and E = {e}",
            v_a.dim(),
            v_b.dim(),
            f_a.dim()
        )));
    }
    *f_a += &v_a;
    *f_b += &v_b;
    Ok(e)
}
