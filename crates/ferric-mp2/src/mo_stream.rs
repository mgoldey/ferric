//! MO blocks of the three-index tensor streamed from a budgeted AO source,
//! undressed and dressed.

use crate::mo_rows::MO_STREAM_CHUNK;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_integrals::threeindex;
use ndarray::{Array2, Array3};

/// The column-rotated orbital basis and the MO coefficients on it for an RI
/// 3-index build whose AO indices are contracted with MO coefficients at once.
///
/// With `χ_μ = Σ_m T_μm χ'_m` ([`RotatedBasis`]), an orbital
/// `φ_i = Σ_μ C_μi χ_μ = Σ_m (TᵀC)_mi χ'_m`, so
/// `(P|ia) = Σ_mn (TᵀC_occ)_mi (TᵀC_vir)_na (P|m n)'`: the rotated shells are
/// integrated directly and the back-transform is folded into the
/// coefficients (an `nbf² · nmo` GEMM) instead of applied to the tensor.
/// A generally contracted basis (cc-pVXZ, ANO) then evaluates each shared
/// primitive set once per rotated shell instead of once per contracted
/// column. The energy moves at the integral-screening level (~1e-12 Eh).
///
/// Returns `None` when the rotation is off or nothing rotates; the caller
/// then builds on `obs` with the original coefficients, bit for bit.
///
/// [`RotatedBasis`]: ferric_integrals::contraction_rotation::RotatedBasis
pub fn rotated_three_index_basis(
    obs: &PreparedBasis,
    mode: Option<ferric_scf::direct_jk::GcRotate>,
    coefs: &[&Array2<f64>],
) -> Result<Option<(PreparedBasis, Vec<Array2<f64>>)>, FerricError> {
    use ferric_integrals::contraction_rotation::RotatedBasis;
    use ferric_scf::direct_jk::GcRotate;
    let Some(level) = GcRotate::resolve(mode)?.level() else {
        return Ok(None);
    };
    let Some(rot) = RotatedBasis::detect_prepared(obs, level)? else {
        return Ok(None);
    };
    let rotated = coefs.iter().map(|c| rot.forward_coefficients(c)).collect();
    Ok(Some((rot.prep, rotated)))
}

/// Resident-bytes ceiling for the raw (P|μν) tensor during MO transforms.
///
/// Resolves via [`ferric_core::memory::resolve_budget_bytes`]: `explicit`
/// (from [`RiMp2Config::memory_budget_bytes`]) is honored unless an env override
/// (`FERRIC_MEM_BUDGET_GB` / legacy vars) wins; otherwise auto 0.8×RAM, then a
/// 2 GiB fallback. Passing `None` reproduces the pure-env/auto chain.
pub fn eri3_budget_bytes(explicit: Option<usize>) -> usize {
    ferric_core::memory::resolve_budget_bytes(explicit)
}

/// Build the UNDRESSED (P|ia), shape `(naux, nocc, nvir)`, streaming the raw
/// (P|μν) in aux blocks of `budget_bytes / (nao² · 8)` rows: each block is
/// built on the fly, MO-transformed by the one AO→MO pass
/// ([`crate::mo_factors::mo_blocks_produced`], its undressed mode) and
/// dropped. One pass, no spill file, and never more than one AO block live
/// (the whole tensor only when it fits `budget_bytes`, as before).
///
/// Bit-identical to `transform_3center_ov(&eri3_tensor(..), ..)` at any block
/// width: each output row is its own AO row's two GEMMs (occupied side
/// first), with no sum over aux.
pub fn eri3_mo_ov_blocked(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
    budget_bytes: usize,
) -> Result<Array3<f64>, FerricError> {
    // One streaming pass: AO aux blocks sized by `mo_ov_block_rows` are built
    // on the fly, transformed and dropped -- never a full AO tensor, never a
    // spill file. Block width depends on (shape, budget) only, and the
    // transform is per aux row, so any width gives the same bits.
    let naux = dfbs.nbasis();
    let ov = c_occ.ncols() * c_vir.ncols();
    let block_naux = mo_ov_block_rows(naux, obs.nbasis(), ov, budget_bytes);
    let pairs = [crate::mo_factors::MoPair::new(c_occ, c_vir)];
    let flat = crate::mo_factors::mo_blocks_produced(naux, block_naux, &pairs, |p0, p1| {
        threeindex::eri3_block(op, obs, dfbs, p0, p1)
    })?
    .pop()
    .expect("one pair in, one block out");
    let shape = (naux, c_occ.ncols(), c_vir.ncols());
    flat.into_shape_with_order(shape)
        .map_err(|e| FerricError::General(format!("eri3_mo_ov_blocked reshape: {e}")))
}

/// Aux rows per AO block of [`eri3_mo_ov_blocked`]: what `budget` leaves
/// beside the `(naux, ov)` output, where a row holds its `nao²` AO integrals
/// and its `ov` transformed ones. At least one row.
fn mo_ov_block_rows(naux: usize, nao: usize, ov: usize, budget: usize) -> usize {
    let row = nao.saturating_mul(nao).saturating_add(ov).saturating_mul(8);
    let output = naux.saturating_mul(ov).saturating_mul(8);
    (budget.saturating_sub(output) / row.max(1)).clamp(1, naux.max(1))
}

/// Build a DRESSED MO 3-index block `B^P_{pq} = Σ_Q V^{-1/2}[P,Q] (c_left^T
/// (Q|μν) c_right)[pq]`, shape `(naux, nleft*nright)`, streaming raw AO
/// aux-blocks from `src` under its budget and dressing each block on the fly.
///
/// This is the general (occ/vir agnostic) form of the `eri3_mo_ov_blocked` +
/// `v_inv_sqrt.dot(..)` pair used by the energy path, mirroring M3's
/// `compute_b_full_mo_with` streaming idiom: the output is allocated once and
/// the metric GEMM accumulates in place (beta=1), so the peak transient is one
/// aux-block MO panel instead of the full `(naux, nao²)` AO tensor plus a
/// second full-size dressed copy. Exactness: the same contraction as
/// `v_inv_sqrt.dot(transform_3center(eri3_tensor(..), c_left, c_right))`,
/// reordered per aux-block, not approximated.
pub(crate) fn eri3_mo_block_dressed(
    src: &mut ThreeIndexSource,
    v_inv_sqrt: &Array2<f64>,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let naux = src.naux();
    eri3_mo_block_dressed_band(src, v_inv_sqrt, c_left, c_right, 0, naux)
}

/// Band-restricted sibling of [`eri3_mo_block_dressed`]: builds only the
/// GLOBAL output aux rows `[band_p0, band_p1)` of the dressed MO block, shape
/// `(band_p1 - band_p0, nleft*nright)`. `src` must stream the FULL raw `[0,
/// naux)` range — the dressing sum `Σ_Q V^{-1/2}[P,Q] (Q|pq)` runs over every
/// Q regardless of which P band is requested, exactly like
/// [`ThreeIndexSource::build_dressed_band`]'s `raw` requirement — but `src`
/// itself may be budget-bounded / disk-spilled, so its full footprint need
/// not be resident.
///
/// This is the MPI RI-MP2 memory lever (T9), mirroring DF-K's
/// `build_dressed_band`: each rank calls this with its own
/// `ctx.aux_band(naux)` so the **held** dressed `B^P_{ia}` is `(band) x
/// nocc*nvir`, not the full `naux x nocc*nvir` tensor.
///
/// Delegates to [`stream_dressed_mo_band`] (the canonical chunked-streaming +
/// rayon-parallel MO transform, promoted from `oo_rimp2.rs`) restricted to the
/// caller's `[band_p0, band_p1)` output band — this function is now a thin
/// `(c_left, c_right) = (c_occ, c_vir)`-shaped wrapper kept for its existing
/// callers/name.
pub(crate) fn eri3_mo_block_dressed_band(
    src: &mut ThreeIndexSource,
    v_inv_sqrt: &Array2<f64>,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
    band_p0: usize,
    band_p1: usize,
) -> Result<Array2<f64>, FerricError> {
    stream_dressed_mo_band(src, v_inv_sqrt, c_left, c_right, Some((band_p0, band_p1)))
}

/// Canonical streamed + dressed MO 3-index tensor builder: `B^P_{pq} = Σ_Q
/// V^{-1/2}[P,Q] · (c_left^T (Q|μν) c_right)[pq]`, generalizing
/// `oo_rimp2.rs::compute_b_full_mo_with` (formerly hardcoded to `c_left ==
/// c_right == c`, the full-MO square) to arbitrary `(c_left, c_right)` and an
/// optional output aux-band restriction.
///
/// Streams raw AO aux-blocks from `src` (which may itself be budget-bounded /
/// disk-spilled), MO-transforms each in chunks of at most `MO_STREAM_CHUNK`
/// aux rows (BLAS3: `half = c_left^T·(B^Q_AO)`, then `half·c_right`, rayon-
/// parallel across chunk rows above `PAR_MO_TRANSFORM_WORK_THRESHOLD`), and
/// dresses each chunk into the output with `V^{-1/2}` on the fly (in place,
/// `beta=1` — no second full-size copy). Exactness: the same contraction as
/// `v_inv_sqrt.dot(transform_3center(eri3_tensor(..), c_left, c_right))`,
/// reordered per aux-block, not approximated.
///
/// `output_band`: `Some((band_p0, band_p1))` restricts the returned tensor to
/// those GLOBAL output aux rows (shape `(band_p1-band_p0, nleft*nright)`) —
/// `src` must still stream the FULL raw `[0, naux)` range (the dressing sum
/// runs over every raw aux index regardless of which output band is kept),
/// but the caller (e.g. MPI RI-MP2, one rank per band) never holds more than
/// its own band. `None` returns the full `(naux, nleft*nright)` tensor.
///
/// `pub` (not `pub(crate)`) so `ferric-gw::mo_b` can share this exact
/// streaming+dressing implementation for its full-active-MO-square `MoB`
/// build (see that module's `build_mo_b_from_source`) instead of maintaining
/// a second copy of the same chunked-streaming logic.
pub fn stream_dressed_mo_band(
    src: &mut ThreeIndexSource,
    v_inv_sqrt: &Array2<f64>,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
    output_band: Option<(usize, usize)>,
) -> Result<Array2<f64>, FerricError> {
    // Chunks sit at global multiples of the chunk (crate::mo_factors), so the
    // source's block size, and so its tier, does not change the bits.
    let pair = [crate::mo_factors::MoPair::new(c_left, c_right)];
    let mut out =
        crate::mo_factors::dressed_mo_blocks(src, v_inv_sqrt, &pair, output_band, MO_STREAM_CHUNK)?;
    Ok(out.pop().expect("one pair in, one block out"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;

    #[test]
    fn eri3_mo_ov_blocked_is_bit_identical_to_incore() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let nao = obs.nbasis();
        let c = ndarray::Array2::<f64>::eye(nao);
        let c_occ = c.slice(ndarray::s![.., ..5]).to_owned();
        let c_vir = c.slice(ndarray::s![.., 5..]).to_owned();

        let eri3_ao = threeindex::eri3_tensor(op, &obs, &dfbs).unwrap();
        let reference = crate::mo_transform::transform_3center_ov(&eri3_ao, &c_occ, &c_vir);
        // 1-byte budget forces single-aux-row blocking (max fragmentation)
        let blocked = eri3_mo_ov_blocked(op, &obs, &dfbs, &c_occ, &c_vir, 1).unwrap();

        assert_eq!(reference.shape(), blocked.shape());
        let maxdiff = reference
            .iter()
            .zip(blocked.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            maxdiff == 0.0,
            "blocked (P|ia) differs from in-core, maxdiff={maxdiff:e}"
        );
    }

    /// The AO block of `eri3_mo_ov_blocked` fits the budget beside the output
    /// it fills, and is as wide as that allows.
    #[test]
    fn the_mo_ov_block_fits_beside_its_output() {
        let (naux, nao, ov) = (1621, 536, 49 * 468);
        let held = |n: usize| (naux * ov + n * (nao * nao + ov)) * 8;
        for budget in [1_000_000_000, 2_000_000_000, 4_000_000_000] {
            let n = mo_ov_block_rows(naux, nao, ov, budget);
            assert!(n > 1 && held(n) <= budget, "{n} rows at {budget}");
            assert!(n == naux || held(n + 1) > budget, "{n} rows at {budget}");
        }
        assert_eq!(mo_ov_block_rows(naux, nao, ov, usize::MAX), naux);
        assert_eq!(mo_ov_block_rows(naux, nao, ov, 1), 1);
    }
}
