//! The dressed occupied-virtual factor of one set of orbitals with its metric
//! factor, for RPA, GW, MP2 and their unrestricted forms.

use crate::mo_stream::{eri3_budget_bytes, stream_dressed_mo_band};
use crate::omega_ri::RiFit;
use ferric_core::orbitals::{OrbitalSpace, OrbitalSpaces};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::ScfResult;
use ndarray::{Array2, ArrayView2};

/// Compact RI-MO intermediates needed for RPA-family methods.
///
/// Holds only the occ-vir B tensor and V^{-1/2}, skipping the full MP2
/// amplitudes, occ-occ / vir-vir B blocks, and quadruple-loop MP2 energy
/// that `compute_mp2_intermediates` produces. For benzene/cc-pVDZ this
/// drops the setup cost from ~5 s to ~0.5 s.
#[derive(Debug, Clone)]
pub struct RpaIntermediates {
    /// Metric-dressed `B = F·(Q|ia)`, shape `(naux, nocc·nvir)`.
    pub b_ov: Array2<f64>,
    /// The metric factor `F`, shape `(naux, naux_src)`: the map from the
    /// `naux_src` physical aux functions onto the `naux` dressed rows of
    /// `b_ov`, i.e. `B = F·(Q|ia)` with `F V Fᵀ = I` (`V = (P|Q)`; a projector when a lindep-filtered eigh zeroes modes).
    ///
    /// ONE convention for every builder and reader (#573): the physical aux
    /// coefficients of a dressed vector `u` are `c = Fᵀ·u` (so `cᵀ V c = I`).
    /// * molecular Coulomb: `F = L⁻¹` (Cholesky, lower-triangular, square);
    /// * molecular erf: `F` = symmetric `V^{-1/2}` (square); terf is never
    ///   fitted (see [`crate::pair_blocks::SignedBOv`]);
    /// * periodic RS-GDF: `F = Wᵀ = s_kept^{-1/2} U_keptᵀ`, `(naux_kept,
    ///   naux_ao)` — rectangular after a lindep cut. Store the TRANSPOSE of
    ///   `RsGdf::metric_inv_sqrt()`, never the map itself.
    ///
    /// Only the eigenpotential back-transform reads it; no energy does.
    pub v_inv_sqrt: Array2<f64>,
    /// Active (non-frozen) occupied orbitals.
    pub nocc: usize,
    /// Virtual orbitals (all orbitals above `nocc_total`).
    pub nvir: usize,
    /// All doubly occupied orbitals, frozen core included.
    pub nocc_total: usize,
    /// MO index of the first active occupied (= `frozen_core`).
    pub first_occ: usize,
    /// Number of auxiliary basis functions (`dfbs.nbasis()` for the molecular builders).
    pub naux: usize,
}

impl RpaIntermediates {
    /// The active occupied/virtual orbital partition for these intermediates.
    pub fn orbital_space(&self) -> OrbitalSpace {
        OrbitalSpace::new(self.nocc, self.nvir, self.nocc_total, self.first_occ)
    }
}

/// Per-spin RI-MO intermediates for U-RPA / U-MP2.
///
/// Closed-shell `compute_rpa_intermediates` builds one B_ov tensor and
/// uses spin counting (factor 4) in the dielectric. Open-shell wants
/// `Π = Π_α + Π_β` with `Π_σ = B_ov_σ · diag(2/Δε_σ) · B_ov_σ^T`. Caller
/// builds both α and β intermediates separately and the RPA driver sums
/// the channels at every Davidson matvec.
///
/// `is_alpha = true` selects the α MO set; `false` selects β. Both spins
/// share the same aux-basis metric `V^{-1/2}` (returned in the result),
/// but each has its own `b_ov` shape `(naux, nocc_σ · nvir_σ)`.
///
/// `spaces` are those of `scf` (`ScfResult::orbital_spaces`).
/// `memory_budget_bytes` bounds the AO three-index source; `None` resolves it
/// as `RiMp2Config::memory_budget_bytes` (ferric-mp2) does.
pub fn compute_rpa_intermediates_spin(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    spaces: &OrbitalSpaces,
    memory_budget_bytes: Option<usize>,
    is_alpha: bool,
) -> Result<RpaIntermediates, FerricError> {
    compute_rpa_intermediates_spin_fitted(
        obs,
        dfbs,
        op,
        scf,
        spaces,
        memory_budget_bytes,
        is_alpha,
        &RiFit::Coulomb,
    )
}

/// The full MO matrix and the orbital space of spin `is_alpha`; an error for
/// the spaces of a closed shell.
fn spin_orbitals<'a>(
    scf: &'a ScfResult,
    spaces: &OrbitalSpaces,
    is_alpha: bool,
) -> Result<(&'a Array2<f64>, OrbitalSpace), FerricError> {
    let [a, b] = spaces.alpha_beta()?;
    // A raw ROHF result stores one MO set (mos_alpha); β falls back to it.
    // The unrestricted drivers (u_ri_mp2, run_u_pdep_rpa, run_u_gw, the
    // open-shell polarizabilities) never reach this fallback: they pass the
    // per-spin semi-canonical view (`ferric_scf::semicanonical::
    // unrestricted_reference`) instead.
    Ok(if is_alpha {
        (scf.mos_a(), *a)
    } else if matches!(scf.spin, ferric_scf::Spin::RestrictedOpen) {
        (scf.mos_a(), *b)
    } else {
        (scf.mos_b(), *b)
    })
}

/// One spin's active occupied and virtual coefficient blocks of an
/// unrestricted (or ROHF) reference, as [`compute_rpa_intermediates_spin`]
/// builds them: the virtuals the SCF retained, no lindep padding.
pub struct SpinOv {
    /// `(nao, nocc)` active occupied coefficients.
    pub c_occ: Array2<f64>,
    /// `(nao, nvir)` virtual coefficients.
    pub c_vir: Array2<f64>,
    /// Active occupied orbitals.
    pub nocc: usize,
    /// Virtual orbitals.
    pub nvir: usize,
    /// Occupied orbitals, frozen core included.
    pub nocc_total: usize,
    /// First active occupied orbital (the frozen core).
    pub first_occ: usize,
}

impl SpinOv {
    /// The active occupied and the virtual orbital energies of `eps`, the
    /// spin's full list.
    pub fn energies<'a>(&self, eps: &'a [f64]) -> (&'a [f64], &'a [f64]) {
        self.orbital_space().active_energies(eps)
    }

    /// The active occupied/virtual partition the blocks were cut from.
    pub fn orbital_space(&self) -> OrbitalSpace {
        OrbitalSpace::new(self.nocc, self.nvir, self.nocc_total, self.first_occ)
    }
}

/// [`SpinOv`] of spin `is_alpha`; an error for the spaces of a closed shell.
pub fn spin_ov_blocks(
    scf: &ScfResult,
    spaces: &OrbitalSpaces,
    is_alpha: bool,
) -> Result<SpinOv, FerricError> {
    let (c, space) = spin_orbitals(scf, spaces, is_alpha)?;
    let (c_occ, c_vir) = space.active_blocks(c)?;
    Ok(SpinOv {
        c_occ,
        c_vir,
        nocc: space.nocc,
        nvir: space.nvir,
        nocc_total: space.nocc_total,
        first_occ: space.first_occ,
    })
}

/// [`compute_rpa_intermediates_spin`] with an explicit fitting metric. For
/// `RiFit::OmegaRi` the returned `v_inv_sqrt` is the omega-RI dressing
/// `Lᵀ V~^-1`, which maps the ERFC 3-index rows (not the Coulomb ones): no
/// energy reads it, and the eigenpotential back-transform is not defined for
/// this fit.
#[allow(clippy::too_many_arguments)]
pub fn compute_rpa_intermediates_spin_fitted(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    spaces: &OrbitalSpaces,
    memory_budget_bytes: Option<usize>,
    is_alpha: bool,
    fit: &RiFit,
) -> Result<RpaIntermediates, FerricError> {
    let (c, space) = spin_orbitals(scf, spaces, is_alpha)?;
    intermediates_of_space(obs, dfbs, op, c, space, memory_budget_bytes, fit)
}

/// [`RpaIntermediates`] of one set of orbitals: `space` of the full MO matrix
/// `c`. Every closed- and open-shell builder ends here.
fn intermediates_of_space(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    c: &Array2<f64>,
    space: OrbitalSpace,
    memory_budget_bytes: Option<usize>,
    fit: &RiFit,
) -> Result<RpaIntermediates, FerricError> {
    let (c_occ, c_vir) = space.active_blocks(c)?;

    // erf metric loses rank numerically in a Coulomb aux basis → regularized
    // eigh V^{-1/2}; Cholesky for Coulomb/erfc/terfc; terf is refused. The
    // omega-RI fit swaps in erfc 3-index integrals and the Lᵀ V~^-1 dressing.
    let budget_bytes = eri3_budget_bytes(memory_budget_bytes);
    let (src_op, v_inv_sqrt) = crate::omega_ri::fit_dressing(fit, op, dfbs, budget_bytes)?;

    // Stream raw (P|mu nu) aux-blocks from a budgeted ThreeIndexSource and
    // dress each block with V^{-1/2} on the fly via the canonical streamer —
    // one resident (naux, nocc*nvir) tensor, not the old two-tensor peak
    // (a full eri3_mo_ov_blocked MO tensor THEN a separately-allocated
    // v_inv_sqrt.dot(..) dressed copy co-resident during the dot). Mirrors
    // ri_mp2_spin_components's identical migration. Exactness: same
    // contraction, reordered per aux-block, not approximated — see
    // stream_dressed_mo_band's doc.
    let mut src = crate::mo_factors::ao_source(src_op, obs, dfbs, budget_bytes)?;
    let b_ov = stream_dressed_mo_band(&mut src, &v_inv_sqrt, &c_occ, &c_vir, None)?;

    Ok(RpaIntermediates {
        b_ov,
        v_inv_sqrt,
        nocc: space.nocc,
        nvir: space.nvir,
        nocc_total: space.nocc_total,
        first_occ: space.first_occ,
        naux: dfbs.nbasis(),
    })
}

/// The signed factor `(pos, neg)` of a kernel fitted through `dressing`
/// ([`crate::metric_factor::CrossDressing`]), from one pass over the 3-index
/// integrals: `(ia|op|jb) = pos.b_ovᵀ pos.b_ov - neg.b_ovᵀ neg.b_ov`. Each part's
/// `naux` is its own row count and its `v_inv_sqrt` its rows of the dressing.
/// `spin` is `None` for a closed shell, else whether to take alpha.
pub fn compute_signed_intermediates(
    (obs, dfbs): (&PreparedBasis, &PreparedBasis),
    dressing: &crate::metric_factor::CrossDressing,
    scf: &ScfResult,
    spaces: &OrbitalSpaces,
    memory_budget_bytes: Option<usize>,
    spin: Option<bool>,
) -> Result<(RpaIntermediates, RpaIntermediates), FerricError> {
    let (c, space) = match spin {
        None => (scf.mos_r(), *spaces.closed_shell()?),
        Some(is_alpha) => spin_orbitals(scf, spaces, is_alpha)?,
    };
    let (c_occ, c_vir) = space.active_blocks(c)?;
    let budget = eri3_budget_bytes(memory_budget_bytes);
    let pos = {
        let mut src = crate::mo_factors::ao_source(dressing.fit, obs, dfbs, budget)?;
        stream_dressed_mo_band(&mut src, dressing.matrix(), &c_occ, &c_vir, None)?
    };
    let nov = pos.ncols();
    // The rows are in order in memory, so the tail is the negative part.
    let (mut values, offset) = pos.into_raw_vec_and_offset();
    debug_assert_eq!(offset.unwrap_or(0), 0);
    let tail = values.split_off(dressing.n_pos() * nov);
    let part = |values: Vec<f64>, rows: ArrayView2<'_, f64>| {
        let naux = rows.nrows();
        Ok::<_, FerricError>(RpaIntermediates {
            b_ov: Array2::from_shape_vec((naux, nov), values)
                .map_err(|e| FerricError::General(format!("signed factor: {e}")))?,
            v_inv_sqrt: rows.to_owned(),
            nocc: space.nocc,
            nvir: space.nvir,
            nocc_total: space.nocc_total,
            first_occ: space.first_occ,
            naux,
        })
    };
    let (rows_pos, rows_neg) = dressing.split();
    Ok((part(values, rows_pos)?, part(tail, rows_neg)?))
}

/// Build B^P_{ia} = V^{-1/2} (P|ia) plus V^{-1/2} for RPA. Skips the MP2
/// amplitude/energy/density work in `compute_mp2_intermediates`.
///
/// # DELIBERATELY NOT POOL-CHARGED for its own `b_ov` (2026-09-17)
///
/// This function and [`compute_rpa_intermediates_spin`] return their `b_ov`
/// inside an [`RpaIntermediates`], which is constructed by STRUCT LITERAL in
/// ferric-rpa (`dlpno_rpa.rs`, `tests/dlpno_rpa_localized_occupied.rs`). Adding
/// a private `_charge` field -- the only shape that makes drop-of-tensor equal
/// drop-of-charge -- would break those literals, and ferric-rpa is outside
/// this migration's crate scope.
///
/// A guard taken INSIDE this function is not an acceptable substitute: `b_ov`
/// is returned by value, so the guard would credit its bytes back the instant
/// this function returns, while the tensor stays resident for the whole
/// downstream RPA/GW solve. That is decoration, and it is exactly the lifetime
/// error the `_charge` field pattern exists to prevent.
///
/// So the charge is taken by the CALLERS inside this crate that hold the
/// tensor for a known span -- `ferric_mp2::u_rimp2::u_ri_mp2` and
/// `ferric_mp2::u_rimp2::compute_u_mp2_amplitudes`, both of which hold BOTH spins
/// at once and charge them together. The AO 3-index tensor this function
/// builds IS charged, by `ThreeIndexSource` in ferric-integrals.
///
/// What remains uncharged is `b_ov` when an EXTERNAL (ferric-rpa / ferric-gw)
/// caller holds it. Closing that means giving `RpaIntermediates` a
/// constructor and a `_charge` field in one cross-crate change; reported, not
/// made here.
///
/// `spaces` and `memory_budget_bytes` as for [`compute_rpa_intermediates_spin`].
pub fn compute_rpa_intermediates(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    spaces: &OrbitalSpaces,
    memory_budget_bytes: Option<usize>,
) -> Result<RpaIntermediates, FerricError> {
    compute_rpa_intermediates_fitted(
        obs,
        dfbs,
        op,
        rhf,
        spaces,
        memory_budget_bytes,
        &RiFit::Coulomb,
    )
}

/// [`compute_rpa_intermediates`] with an explicit fitting metric (see
/// [`compute_rpa_intermediates_spin_fitted`] for what `v_inv_sqrt` holds under
/// the omega-RI fit).
pub fn compute_rpa_intermediates_fitted(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    spaces: &OrbitalSpaces,
    memory_budget_bytes: Option<usize>,
    fit: &RiFit,
) -> Result<RpaIntermediates, FerricError> {
    let space = *spaces.closed_shell()?;
    let c = rhf.mos_r();
    intermediates_of_space(obs, dfbs, op, c, space, memory_budget_bytes, fit)
}
