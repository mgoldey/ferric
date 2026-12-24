//! Plane sizes for ferric-gw's large tensors, and the one helper that decides
//! whether a soft charge may take its bytes.
//!
//! # Why this module exists
//!
//! Before the pool migration, ferric-gw had nine sites reading a memory budget
//! and not one of them debited a shared ledger: `guard_b_full` asked "does a
//! `(naux, n_act, n_act)` tensor fit in the budget?", `guard_m_proj` asked
//! "does `m_proj + b_full` fit in the budget?", and both said yes while the
//! process held the sum of all three. That is precisely the 27-atom
//! `memory budget: 4.72 GiB -> MAXRSS 6.04 GiB` failure the pool exists to
//! retire, with GW's tensor pair in place of the DF/grid pair.
//!
//! The functions here are shape arithmetic only. They are `pub` so the gate
//! tests can derive their capacities from the SAME expressions the gates
//! charge, rather than freezing a constant that goes stale (the ferric-rpa
//! migration froze one at this box's 12 workers and broke 3 of 7 tests at
//! narrower widths).

/// Bytes per `f64`.
const F64_BYTES: usize = 8;

/// The dressed MO tensor `b_full`, shape `(naux, n_act, n_act)`.
///
/// This is GW's single largest resident allocation: one per spin channel, held
/// for the whole method (`MoB` is passed by reference into every Σ driver and
/// every evGW outer iteration).
pub fn b_full_bytes(naux: usize, n_act: usize) -> usize {
    b_full_rows_bytes(naux, n_act, n_act)
}

/// `b_full` restricted to `n_rows` rows (the quasiparticle window):
/// `(naux, n_rows, n_act)` f64 (`mo_b::build_window_b`).
pub fn b_full_rows_bytes(naux: usize, n_rows: usize, n_act: usize) -> usize {
    naux.saturating_mul(n_rows)
        .saturating_mul(n_act)
        .saturating_mul(F64_BYTES)
}

/// One panel of the dressed core block `(naux, n_rows, n_core)` of every spin
/// channel, `width` of its frozen orbitals wide: what `mo_b` holds beside
/// `b_full` while it sums the core's part of Σ_x.
pub fn core_exchange_bytes(naux: usize, n_rows: usize, width: usize, n_spins: usize) -> usize {
    b_full_rows_bytes(naux, n_rows, width).saturating_mul(n_spins)
}

/// How many of the `n_core` frozen orbitals [`core_exchange_bytes`] covers at
/// once when `room` bytes are left beside `b_full`: all of them when they fit
/// in half of it (the other half stays with the AO source streamed in the same
/// pass), else as many as do, and at least one. Shapes and the budget alone
/// decide it. Each further panel costs one more pass over the AO source.
pub fn core_exchange_width(
    naux: usize,
    n_rows: usize,
    n_core: usize,
    n_spins: usize,
    room: usize,
) -> usize {
    ferric_core::memory::plan::WidthRule::up_to(n_core.max(1))
        .width_within(room / 2, core_exchange_bytes(naux, n_rows, 1, n_spins))
}

/// The projected tensor `m_proj`, shape `(m_modes, n_act, n_act)`.
///
/// `m_modes == naux` at the default full rank (`trunc_thresh = 0`), so this is
/// the same size as [`b_full_bytes`] unless truncation is on.
pub fn m_proj_bytes(m_modes: usize, n_act: usize) -> usize {
    m_proj_rows_bytes(m_modes, n_act, n_act)
}

/// `m_proj` projected from a `b_full` of `n_rows` rows:
/// `(m_modes, n_rows, n_act)` f64.
pub fn m_proj_rows_bytes(m_modes: usize, n_rows: usize, n_act: usize) -> usize {
    m_modes
        .saturating_mul(n_rows)
        .saturating_mul(n_act)
        .saturating_mul(F64_BYTES)
}

/// The raw AO 3-index tensor `(naux, nao, nao)` that `ThreeIndexSource` holds
/// in-core while the AO→MO stream (`mo_b::build_mo_bs_from_source`) reads out
/// of it.
///
/// ferric-gw does NOT charge this -- `ferric_integrals::three_index_source`
/// hard-charges it itself, inside `ThreeIndexSource::build`, and charging it
/// twice would double-count. `mo_b::build_mo_bs` charges `b_full` first and
/// builds the source at what is left, so it spills when both do not fit.
pub fn ao_source_bytes(naux: usize, nao: usize) -> usize {
    naux.saturating_mul(nao)
        .saturating_mul(nao)
        .saturating_mul(F64_BYTES)
}

/// The peak of one `project_b_into_pdep` call: `m_proj` and the `b_full` it is
/// built FROM, which is live across the whole GEMM.
///
/// Summed rather than doubled because truncation makes `m_modes < naux`.
pub fn projection_peak_bytes(m_modes: usize, n_act: usize, naux: usize) -> usize {
    m_proj_bytes(m_modes, n_act).saturating_add(b_full_bytes(naux, n_act))
}

/// Both spin channels' [`projection_peak_bytes`], which U-GW holds at once.
pub fn projection_peak_bytes_both_spins(
    m_modes: usize,
    n_act_a: usize,
    n_act_b: usize,
    naux: usize,
) -> usize {
    projection_peak_bytes(m_modes, n_act_a, naux)
        .saturating_add(projection_peak_bytes(m_modes, n_act_b, naux))
}

/// Bytes of the evGW₀ screened-element cache: one `(n_act, n_quad)` matrix per
/// QP state (`sigma::ScreenedCache`).
pub fn screened_cache_bytes(n_states: usize, n_act: usize, n_quad: usize) -> usize {
    n_states
        .saturating_mul(n_act)
        .saturating_mul(n_quad)
        .saturating_mul(F64_BYTES)
}

/// One batch of `sigma::screened_elements_rows`, `batch` states wide: the
/// gathered `V` and the product `W̃·V` of `(m_modes, batch·n_act)`, and the
/// batch's elements at every frequency with one column of them.
pub fn screened_batch_bytes(m_modes: usize, batch: usize, n_act: usize, n_quad: usize) -> usize {
    m_modes
        .saturating_mul(2)
        .saturating_add(n_quad.saturating_add(1))
        .saturating_mul(batch.max(1).saturating_mul(n_act))
        .saturating_mul(F64_BYTES)
}

/// The dense BSE/TDHF `A` (and, off-TDA, `B`) matrices, shape `(nov, nov)`.
///
/// `n_matrices` is how many are co-resident: 1 for TDA, 2 for the full
/// A/B problem. The eigensolve adds its own `(nov, nov)` eigenvector output,
/// which the caller counts by asking for one more matrix.
pub fn dense_ab_bytes(nov: usize, n_matrices: usize) -> usize {
    nov.saturating_mul(nov)
        .saturating_mul(F64_BYTES)
        .saturating_mul(n_matrices)
}

/// Per-worker scratch held concurrently by the QP-solve `par_iter`.
///
/// Each state's QP solve builds its screened elements once
/// (`sigma::screened_elements`): `v_owned` and one `wv` of shape
/// `(m_modes, n_act)`, plus `w_nk` of shape `(n_act, n_quad)`, held while that
/// state's Padé nodes are sampled. The solves run inside the QP sweep's
/// `par_iter` in `run_g0w0` / `run_evgw0` / `run_evgw` (and both spin channels
/// of the U- variants), so at the peak `n_workers` copies are live at once.
///
/// This is the term that scales with the RAYON THREAD COUNT rather than with
/// any budget knob -- structurally the same plane as `ferric_rpa`'s
/// per-worker frequency-quadrature scratch, which was the crux of the
/// 2026-07-13 over-budget incident.
///
/// `n_channels` is 1 for closed-shell and 2 for U-GW, whose alpha and beta
/// sweeps are separate `par_iter`s but whose `m_proj_a`/`m_proj_b` are both
/// live; passing 2 charges the wider of the two shapes twice, which is
/// conservative only in the degenerate case where the channels differ.
pub fn qp_worker_scratch_bytes(
    m_modes: usize,
    n_act: usize,
    n_quad: usize,
    n_workers: usize,
    n_channels: usize,
) -> usize {
    let per_worker = m_modes
        .saturating_mul(n_act)
        .saturating_mul(2) // v_owned + one live `wv`
        .saturating_add(n_act.saturating_mul(n_quad)) // w_nk
        .saturating_mul(F64_BYTES);
    per_worker
        .saturating_mul(n_workers.max(1))
        .saturating_mul(n_channels.max(1))
}

/// Per-worker scratch of one contour-deformation QP solve
/// (`crate::contour`), on top of [`qp_worker_scratch_bytes`]: the
/// PDEP-basis dielectric `ε̃(ν)` and its LU factors (`2 m_modes²`), the
/// scaled occupied–virtual panel (`m_modes × n_vir`) and three
/// `m_modes`-vectors (`v`, `u`, `t`).
pub fn contour_worker_scratch_bytes(m_modes: usize, n_vir: usize) -> usize {
    m_modes
        .saturating_mul(m_modes)
        .saturating_mul(2)
        .saturating_add(m_modes.saturating_mul(n_vir))
        .saturating_add(m_modes.saturating_mul(3))
        .saturating_mul(F64_BYTES)
}

/// May a ferric-gw plane of `want` bytes be taken, given that the AO 3-index
/// source is about to be (or already is) charged by ferric-integrals?
///
/// `pending_hard` is what other crates have yet to charge. Bytes already
/// outstanding must not be passed: `available_bytes()` has been debited for
/// them, and subtracting them again refuses a job that fits.
///
/// `mo_b::build_mo_bs` needs no such question: it charges every spin's
/// `b_full` first and builds the AO source, which can spill, at what they
/// leave.
///
/// Returns `true` when the plane fits. `None` from `global_available_bytes`
/// (no pool) is `true` unconditionally -- the trivial limit.
pub fn fits_beside_pending(want: usize, pending_hard: usize) -> bool {
    match ferric_core::memory::pool::global_available_bytes() {
        None => true,
        Some(avail) => want.saturating_add(pending_hard) <= avail,
    }
}

/// Bytes a PDEP result's retained inverse-dielectric stack holds in memory
/// ([`InverseDielectric::resident_bytes`]); 0 when it carries none.
///
/// [`InverseDielectric::resident_bytes`]: ferric_rpa::InverseDielectric::resident_bytes
pub fn inv_dielectric_stack_bytes(pdep: &ferric_rpa::PdepRpaResult) -> usize {
    pdep.inv_dielectric_freq
        .as_ref()
        .map_or(0, |stack| stack.resident_bytes())
}

/// Bytes of the `b_full` that `mo_b` holds.
pub(crate) fn mo_b_bytes(mo_b: &crate::mo_b::MoB) -> usize {
    b_full_rows_bytes(mo_b.naux, mo_b.n_rows(), mo_b.n_act)
}

/// Bytes a self-energy stage adds to a built `b_full` of
/// `(naux, n_rows, n_act)` for the projection onto `m_modes` modes: a second
/// tensor, or at full rank the copy of the modes and one rotation block
/// ([`crate::mo_b::MoB::rotate_to`]); and beside either the contour screening
/// check's three `m_modes²` matrices.
pub(crate) fn projection_shape_bytes(
    (naux, n_rows, n_act): (usize, usize, usize),
    m_modes: usize,
) -> usize {
    let square = |n: usize| n.saturating_mul(n).saturating_mul(F64_BYTES);
    let check = square(m_modes).saturating_mul(3);
    if m_modes < naux {
        return m_proj_rows_bytes(m_modes, n_rows, n_act).saturating_add(check);
    }
    rotation_bytes((naux, n_rows, n_act), true)
}

/// Bytes a full-rank stage adds to `b_full` of `(naux, n_rows, n_act)`: the
/// copy of the modes, beside it one rotation block
/// ([`crate::mo_b::MoB::rotate_to`]) and then, with `contour`, the contour
/// screening check's three `naux²` matrices.
pub(crate) fn rotation_bytes((naux, n_rows, n_act): (usize, usize, usize), contour: bool) -> usize {
    let square = naux.saturating_mul(naux).saturating_mul(F64_BYTES);
    let width = crate::mo_b::rotation_width(naux, n_rows.saturating_mul(n_act));
    let block = naux.saturating_mul(width).saturating_mul(F64_BYTES);
    let check = if contour { square.saturating_mul(3) } else { 0 };
    square.saturating_add(block.max(check))
}

/// [`projection_shape_bytes`] of a built `mo_b`.
pub(crate) fn projection_bytes(mo_b: &crate::mo_b::MoB, m_modes: usize) -> usize {
    projection_shape_bytes((mo_b.naux, mo_b.n_rows(), mo_b.n_act), m_modes)
}

/// Bytes of the modes a self-energy stage keeps beside its tensors: the two
/// `(naux, m_modes)` vector sets of the PDEP result and their dressed copy.
pub fn mode_bytes(naux: usize, m_modes: usize) -> usize {
    naux.saturating_mul(m_modes).saturating_mul(3 * F64_BYTES)
}

/// Bytes of one [`crate::mo_b::MoB`]'s dressing factor `V^{-1/2}`.
pub fn factor_bytes(naux: usize) -> usize {
    naux.saturating_mul(naux).saturating_mul(F64_BYTES)
}

/// The pool's count of the dressed modes `v`, for as long as they live. Counted,
/// never refused ([`ferric_core::memory::pool::MemoryPool::count`]).
pub(crate) fn count_modes(v: &ndarray::Array2<f64>) -> ferric_core::memory::pool::Reservation {
    ferric_core::memory::pool::count_global("GW dressed modes", v.len() * F64_BYTES)
}

/// [`count_modes`] of the two vector sets a PDEP result carries.
pub(crate) fn count_vectors(
    pdep: &ferric_rpa::PdepRpaResult,
) -> ferric_core::memory::pool::Reservation {
    let words = pdep.eigenpotentials.len() + pdep.dressed_eigenvectors.len();
    ferric_core::memory::pool::count_global("GW eigenpotentials of W", words * F64_BYTES)
}

/// Free what a rebuild of W replaces, before it starts: the stack, its charge
/// and the vectors.
pub(crate) fn free_screening(pdep: &mut ferric_rpa::PdepRpaResult, stack: StackCharge) {
    pdep.inv_dielectric_freq = None;
    pdep.eigenpotentials = Default::default();
    pdep.dressed_eigenvectors = Default::default();
    drop(stack);
}

/// Move `pdep`'s inverse-dielectric stack to scratch disk when the stage that
/// reads it does not fit beside it in memory: `held` bytes are resident already
/// (and charged to the pool), `coming` are still to be allocated. The matrices
/// are the same bits on either tier ([`ferric_rpa::inverse_dielectric`]), so
/// this moves time, never a result. `[memory] storage` decides as everywhere.
///
/// # Errors
///
/// A malformed storage policy, or a failed write to the scratch disk.
pub fn make_room(
    pdep: &mut ferric_rpa::PdepRpaResult,
    (held, coming): (usize, usize),
    budget: Option<usize>,
) -> Result<(), ferric_core::FerricError> {
    use ferric_rpa::{inverse_dielectric::placement, DielectricNodes};
    let Some(stack) = pdep.inv_dielectric_freq.as_mut() else {
        return Ok(());
    };
    let bytes = stack.resident_bytes();
    let need = bytes.saturating_add(held).saturating_add(coming);
    let fits = need <= ferric_core::memory::resolve_budget_bytes(budget)
        && fits_beside_pending(bytes, coming);
    match placement((stack.n_nodes(), stack.modes()), fits)? {
        ferric_tensors::store::Tier::Disk => stack.to_disk(),
        _ => Ok(()),
    }
}

/// The budget a guard must compare against while `held` bytes are resident
/// beside the tensor it guards: the resolved budget less `held`. `held == 0`
/// returns `budget` unchanged (the trivial limit).
pub fn budget_beside(budget: Option<usize>, held: usize) -> Option<usize> {
    if held == 0 {
        budget
    } else {
        Some(ferric_core::memory::resolve_budget_bytes(budget).saturating_sub(held))
    }
}

/// The pool charge of a GW run's resident inverse-dielectric stack, held for
/// as long as the stack is.
///
/// The PDEP-RPA pre-flight charges the stack only for the RPA run; it ended
/// there, but GW keeps the stack for Σc through the whole QP sweep, beside
/// `b_full` and `m_proj`. Holding this charge for the stack's life lets the
/// pool see it, and [`StackCharge::beside`] lets the ceiling guards
/// (`guard_b_full`, `guard_m_proj`) compare against what it leaves. HARD:
/// the stack already exists, there is nothing to fall back to. The PDEP vectors,
/// which live as long, are counted beside it and never refused.
pub struct StackCharge {
    bytes: usize,
    _vectors: ferric_core::memory::pool::Reservation,
    _charge: ferric_core::memory::pool::Reservation,
}

impl StackCharge {
    /// Charge `pdep`'s stack.
    pub fn of(pdep: &ferric_rpa::PdepRpaResult) -> Result<Self, ferric_core::FerricError> {
        let bytes = inv_dielectric_stack_bytes(pdep);
        let label = match pdep.inv_dielectric_freq.as_ref() {
            Some(s) => format!(
                "GW inverse-dielectric stack ({} x {m}x{m}, {:?})",
                ferric_rpa::DielectricNodes::n_nodes(s),
                s.tier(),
                m = s.modes()
            ),
            None => "GW inverse-dielectric stack (none)".to_string(),
        };
        Ok(Self {
            bytes,
            _charge: ferric_core::memory::pool::reserve_global(&label, bytes)?,
            _vectors: count_vectors(pdep),
        })
    }

    /// The stack's bytes, without the vectors.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// [`budget_beside`] this stack.
    pub fn beside(&self, budget: Option<usize>) -> Option<usize> {
        budget_beside(budget, self.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_peak_sums_the_two_co_resident_tensors() {
        // Full rank: m_modes == naux, so the peak is exactly 2x one tensor.
        let one = b_full_bytes(200, 50);
        assert_eq!(projection_peak_bytes(200, 50, 200), 2 * one);
    }

    #[test]
    fn projection_peak_is_a_sum_not_a_doubling_under_truncation() {
        // m_modes < naux: doubling b_full would OVER-charge, and an
        // over-estimating guard refuses jobs that fit.
        let truncated = projection_peak_bytes(50, 50, 200);
        let doubled = 2 * b_full_bytes(200, 50);
        assert!(
            truncated < doubled,
            "truncation must shrink the charge: {truncated} vs {doubled}"
        );
        assert_eq!(truncated, m_proj_bytes(50, 50) + b_full_bytes(200, 50));
    }

    #[test]
    fn both_spins_sums_unequal_channels() {
        let a = projection_peak_bytes(200, 50, 200);
        let b = projection_peak_bytes(200, 25, 200);
        assert_eq!(projection_peak_bytes_both_spins(200, 50, 25, 200), a + b);
    }

    #[test]
    fn shape_arithmetic_saturates_rather_than_wrapping() {
        // A nonsense shape must report usize::MAX (refused), never a small
        // wrapped number that would PASS a check.
        assert_eq!(b_full_bytes(usize::MAX, usize::MAX), usize::MAX);
        assert_eq!(dense_ab_bytes(usize::MAX, 2), usize::MAX);
    }

    #[test]
    fn fits_beside_pending_is_unconditionally_true_without_a_pool() {
        // The trivial limit: no pool installed => never refuse, never resize.
        assert!(ferric_core::memory::pool::global().is_none());
        assert!(fits_beside_pending(usize::MAX, usize::MAX));
    }
}
