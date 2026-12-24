//! The occupied-pair blocks `(ia|jb)`, one pair at a time, from dressed
//! `B(P|ia)` panels on the tensor store.
//!
//! A pair-local method (per-pair natural orbitals, pair screening) needs each
//! pair's `nvir × nvir` integral block once, to compress it. [`ov_pair_blocks`](crate::ov_pairs::ov_pair_blocks)
//! hands them out from the RI-MP2 pair loop ([`ov_pair_loop`](crate::mo_factors::ov_pair_loop)), so no
//! `o²v²` array is ever formed: the factor lives where the budget and the
//! storage policy put it, and one worker holds the blocks of one `i`.

use crate::mo_factors::{ao_source, ov_pair_loop, ov_panels, MoPair};
use crate::rimp2::{OvSource, OvStorePlan, RiFit, MO_STREAM_CHUNK};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_tensors::store::{Residency, Tier};
use ndarray::{Array2, ArrayView2};

/// The name a collapsed worker width is reported under.
const WIDTH: &str = "occupied-pair block workers";

/// What [`ov_pair_blocks`] builds, and the memory it may use.
#[derive(Clone, Copy)]
pub struct OvPairBlocks<'a> {
    /// Names the memory plan in refusals and reports.
    pub label: &'a str,
    /// Orbital basis.
    pub obs: &'a PreparedBasis,
    /// Auxiliary basis.
    pub dfbs: &'a PreparedBasis,
    /// Two-electron operator.
    pub op: Operator,
    /// Occupied MO coefficients `(nao, nocc)`.
    pub c_occ: &'a Array2<f64>,
    /// Virtual MO coefficients `(nao, nvir)`.
    pub c_vir: &'a Array2<f64>,
    /// Bytes one `task` allocates while it runs (its result included),
    /// beside the `nocc·nvir²` of its integrals.
    pub task_bytes: usize,
    /// Bytes the caller holds, or accumulates from the results, meanwhile.
    pub beside_bytes: usize,
    /// The budget for all of it.
    pub budget_bytes: usize,
}

/// `task(i, g_i)` for every occupied `i`, with
/// `g_i[a, (j − i)·nvir + b] = (ia|jb)` over `j ≥ i`; the results go to
/// `consume` in ascending `i`. Returns `B(P|ij)` as `(naux, nocc²)`, dressed
/// in the same pass over the AO integrals.
///
/// The factor `B(P|ia)` is in memory, on scratch disk or recomputed by the
/// storage policy and the budget; every tier gives the same bits.
///
/// # Errors
///
/// A refusal naming `job.label` when one worker beside the narrowest panels
/// does not fit; IO and integral errors.
pub fn ov_pair_blocks<T: Send>(
    job: &OvPairBlocks<'_>,
    task: impl Fn(usize, ArrayView2<'_, f64>) -> T + Sync + Send,
    consume: impl FnMut(usize, T),
) -> Result<Array2<f64>, FerricError> {
    let b_oo = pair_blocks(job, true, task, consume)?;
    b_oo.ok_or_else(|| FerricError::General(format!("{}: B(P|ij) left memory", job.label)))
}

/// [`ov_pair_blocks`] for a caller that needs no `B(P|ij)`: it is neither
/// built nor charged.
pub fn ov_pair_blocks_only<T: Send>(
    job: &OvPairBlocks<'_>,
    task: impl Fn(usize, ArrayView2<'_, f64>) -> T + Sync + Send,
    consume: impl FnMut(usize, T),
) -> Result<(), FerricError> {
    pair_blocks(job, false, task, consume).map(|_| ())
}

/// The pair loop, with `B(P|ij)` when `with_oo`.
fn pair_blocks<T: Send>(
    job: &OvPairBlocks<'_>,
    with_oo: bool,
    task: impl Fn(usize, ArrayView2<'_, f64>) -> T + Sync + Send,
    consume: impl FnMut(usize, T),
) -> Result<Option<Array2<f64>>, FerricError> {
    let (naux, nao) = (job.dfbs.nbasis(), job.obs.nbasis());
    let (no, nv) = (job.c_occ.ncols(), job.c_vir.ncols());
    let bytes = |rows: usize, cols: usize| rows.saturating_mul(cols).saturating_mul(8);
    // B(P|ij): the block, and the caller's copy or the MO chunk of its fill.
    let oo = if with_oo {
        bytes(naux.saturating_mul(2), no.saturating_mul(no))
    } else {
        0
    };
    let beside = job.beside_bytes.saturating_add(oo);
    let budget = job.budget_bytes.saturating_sub(beside);
    let per_worker = bytes(no.saturating_mul(nv), nv).saturating_add(job.task_bytes);
    let source = OvSource {
        naux,
        nao,
        chunk: MO_STREAM_CHUNK,
    };
    let (plan, source_budget) =
        OvStorePlan::decide_with(job.label, &[(naux, no, nv)], per_worker, budget)?
            .beside_source(source, budget)?;
    let wave_bytes = plan
        .width
        .bytes_at(plan.width.run_width(WIDTH))
        .max(plan.held_bytes());
    let _charge = crate::rimp2::charge_mo_side_soft(job.label, wave_bytes.saturating_add(beside));

    let (src_op, dress) =
        crate::omega_ri::fit_dressing(&RiFit::Coulomb, job.op, job.dfbs, job.budget_bytes)?;
    let src = std::cell::RefCell::new(Some(ao_source(src_op, job.obs, job.dfbs, source_budget)?));
    let resident = Residency {
        tier: Tier::Memory,
        panel_rows: no.max(1),
    };
    let pairs = [
        MoPair::new(job.c_occ, job.c_vir),
        MoPair::new(job.c_occ, job.c_occ),
    ];
    let n = if with_oo { 2 } else { 1 };
    let mut factors = ov_panels(
        &src,
        &dress,
        &pairs[..n],
        MO_STREAM_CHUNK,
        &[plan.residency[0], resident][..n],
        job.label,
    )?;
    let b_oo = if with_oo { factors.pop() } else { None };
    let mut b_ov = factors.pop().expect("one factor out per factor in");
    if b_ov.tier() != Tier::Recompute {
        drop(src.borrow_mut().take());
    }
    // One panel of a factor is aux-major: (naux, nocc·nocc).
    let b_oo = b_oo.and_then(|b| {
        let v = b.store()?.as_memory()?.to_slice()?.to_vec();
        Array2::from_shape_vec((naux, no * no), v).ok()
    });
    let wave = plan.wave(&b_ov, WIDTH);
    ov_pair_loop(&mut b_ov, None, (nv, nv), true, wave, task, consume)?;
    Ok(b_oo)
}
