//! Where occupied-panel factors `B(P|ia)` live (memory, disk, recomputed) and
//! what their pair loop may hold beside them.

use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_tensors::grid::Grid;
use ferric_tensors::store::{Panels, Residency, StoreWant, Tier};

/// Pre-flight gate for the MO-side blocks of the RI-MP2 energy lane.
///
/// `ThreeIndexSource::build` checks the budget against the AO tensor
/// (`naux·nao²`) ONLY, spilling to disk when it does not fit. Everything built
/// on top — `b_flat` at `(naux, nocc·nvir)`, the per-worker `g_i` transients in
/// the energy loop, and `b_vv` at `(naux, nvir²)` where that block is built —
/// was then allocated unconditionally, so the peak was ALWAYS strictly greater
/// than the budget by construction, with no check, no warning, and no log line.
/// `rimp2.rs` and `u_rimp2.rs` had zero `check_alloc` sites; the guarded paths
/// in this crate were the OO-optimized and reference ones, not the hot lanes.
///
/// `g_i` is allocated inside `into_par_iter()`, so it is charged PER WORKER —
/// counting one copy would repeat the mistake that made the RPA dipole banding
/// scale with core count. Its widest slice is `i = 0`, giving `nocc·nvir²` per
/// worker.
///
/// Call immediately before the first MO-side allocation. See
/// `tests/mwe_rimp2_has_no_guard.rs`.
/// MO-side block bytes for the RI-MP2 lane, worker count excluded.
///
/// Pure, so the arithmetic can be tested without a rayon pool. `include_b_vv`
/// adds the `(naux, nvir, nvir)` block — which is `nvir/nocc` times `b_ov` and
/// therefore the largest MO-side term at any production shape:
///
/// ```text
///   system                  naux  nocc  nvir      b_ov      b_vv
///   benzene/aug-cc-pVTZ     1512    21   393   0.100 GB  1.868 GB
///   danuglipron/def2-SVP    2800    90   610   1.230 GB  8.335 GB
/// ```
///
/// That flag used to be DEAD: the single call site in the workspace passed
/// `false`, while `compute_mp2_intermediates_impl` built `b_vv` on a different
/// path with no gate at all — its own comment calling it "the 13 GB hog".
pub fn mo_side_alloc_bytes(naux: usize, nocc: usize, nvir: usize, include_b_vv: bool) -> usize {
    let b_flat = naux
        .saturating_mul(nocc)
        .saturating_mul(nvir)
        .saturating_mul(8);
    let b_vv = if include_b_vv {
        naux.saturating_mul(nvir)
            .saturating_mul(nvir)
            .saturating_mul(8)
    } else {
        0
    };
    b_flat.saturating_add(b_vv)
}

/// Debit the process-global [`MemoryPool`](ferric_core::memory::pool::MemoryPool)
/// for an MP2 MO-side plane, or hand back an inert guard when no pool is
/// installed.
///
/// # Why this exists on top of `check_mo_side_alloc`
///
/// `check_mo_side_alloc` COMPARES a projected peak against a ceiling. That is
/// exactly the shape that produced the measured defect this migration fixes:
/// on `benzene/cc-pVDZ` the AO 3-index tensor (`naux·nao²·8` = 0.0437 GB) is
/// charged to the pool by `ThreeIndexSource`, and `b_flat`
/// (`naux·nocc·nvir·8` = 0.0066 GB) was allocated ON TOP of it while both are
/// resident — but `check_mo_side_alloc` compared `b_flat` against the WHOLE
/// budget, as if the AO tensor were not there. MEASURED on the pre-migration
/// tree: `pool.peak_bytes()` = 0.0437 GB, i.e. exactly the AO tensor and not
/// one byte of the MO side. The process held the sum; the ledger saw 87% of
/// it. At `danuglipron/def2-SVP` (naux=2800, nocc=90, nvir=610) the unseen MO
/// side is 1.23 GB (`b_ov`) + 8.34 GB (`b_vv`) against a ~1.1 GB AO tensor.
///
/// Deliberately `reserve` (HARD), not `try_reserve`: by the time this is
/// called the caller is about to allocate `b_flat`/`b_vv` unconditionally and
/// has no streaming fallback — the MO-side blocks are dense by construction
/// and the stream's chunk ([`crate::mo_rows::MO_STREAM_CHUNK`]) bounds the
/// TRANSIENT, not the output tensor. So a pool that cannot cover it must
/// refuse up front with an occupancy breakdown naming the dominant plane,
/// which is the entire acceptance criterion, rather than walk into the
/// allocator and be OOM-killed. `charge_mo_side_soft` is the soft sibling for
/// the one plane that does have a fallback.
///
/// Inert when no pool is installed — the trivial limit that keeps the
/// unbudgeted path bit-identical, pinned by
/// `tests/mwe_mp2_pool_is_inert_without_a_pool.rs`.
pub(crate) fn charge_mo_side(
    label: &str,
    bytes: usize,
) -> Result<ferric_core::memory::pool::Reservation, FerricError> {
    ferric_core::memory::pool::reserve_global(label, bytes)
}

/// Charge a plane that has a genuine fallback: debit if it fits, otherwise
/// record the occupancy and carry on without refusing.
///
/// # Why soft, when [`charge_mo_side`] is hard — MEASURED, not guessed
///
/// This is used for the PER-WORKER `g_i` energy transient (`nocc·nvir²·8` per
/// rayon worker, allocated inside `into_par_iter()` in
/// `spin_components_from_b_ov_kappa`). Three reasons it cannot be hard:
///
/// 1. Its size reads `rayon::current_num_threads()`, which is not a
///    configuration. A HARD gate on it would make ADMISSION depend on
///    `RAYON_NUM_THREADS` — the same class of nondeterminism that
///    [`crate::mo_rows::MO_STREAM_CHUNK`]'s doc forbids for widths, and that `19ade072`
///    removed from the KS grid batch width. A job that runs on 4 threads and
///    is refused on 12 is a refusal the pre-migration tree does not make.
/// 2. The fallback is real: rayon's work-stealing means the transient is
///    bounded by however many workers are actually active, and the loop makes
///    progress at any width down to one worker. Nothing about the None branch
///    is a lie — the loop already runs at whatever concurrency the pool can
///    support.
/// 3. MEASURED refusal on the pre-migration tree: at `benzene/cc-pVDZ` with
///    12 workers, `g_i` is 12 × 21 × 93² × 8 = 0.0174 GB against a
///    0.0437 GB AO tensor already outstanding; hard-charging it plus `b_flat`
///    refuses at any `budget_gb` below ~0.07, while the same job completes on
///    the pre-migration tree at `budget_gb = 0.05`. Per the standing decision
///    ("THE MIGRATION MUST NOT REFUSE A JOB THAT THE CURRENT TREE
///    COMPLETES"), it is soft and reported.
pub(crate) fn charge_mo_side_soft(
    label: &str,
    bytes: usize,
) -> ferric_core::memory::pool::Reservation {
    ferric_core::memory::pool::try_reserve_global(label, bytes)
        .unwrap_or_else(|| ferric_core::memory::pool::Reservation::inert(label))
}

/// One energy-loop worker's `g_i` transient: the `i = 0` block
/// `(nvir, nocc·nvir)` of [`spin_components_from_b_ov_kappa_cpu`].
pub fn mo_side_worker_bytes(nocc: usize, nvir: usize) -> usize {
    nocc.saturating_mul(nvir)
        .saturating_mul(nvir)
        .saturating_mul(8)
}

/// One open-shell energy-loop worker's largest `g_i` block: the same-spin
/// `(nvir_σ, nocc_σ·nvir_σ)` of either spin, or the opposite-spin
/// `(nvir_α, nocc_β·nvir_β)`. The spin loops run one after another, so only
/// one kind is live at a time.
pub fn u_mo_side_worker_bytes(nocc_a: usize, nvir_a: usize, nocc_b: usize, nvir_b: usize) -> usize {
    mo_side_worker_bytes(nocc_a, nvir_a)
        .max(mo_side_worker_bytes(nocc_b, nvir_b))
        .max(
            nvir_a
                .saturating_mul(nocc_b)
                .saturating_mul(nvir_b)
                .saturating_mul(8),
        )
}

/// The decided residency of one or more occupied-panel factors `B(P|ia)`
/// ([`crate::mo_factors::ov_panels`]; both spins of U-RI-MP2 share one plan)
/// and the widths that go with it.
#[derive(Clone, Debug)]
pub(crate) struct OvStorePlan {
    /// Per factor, parallel to the shapes it was decided for; the panel height
    /// (shared) is also the occupied orbitals per AO pass of the build.
    pub residency: Vec<Residency>,
    /// Pair-loop workers the plan holds.
    pub width: WorkerWidth,
    /// The plan's peak at one worker.
    pub floor_bytes: usize,
    /// The `(naux, nocc, nvir)` it was decided for, and one worker's `g_i`.
    shapes: Vec<(usize, usize, usize)>,
    per_worker: usize,
    /// Whether the pairs have blocks of their own, so that a cut panel forms
    /// nothing beside itself ([`crate::mo_factors::cut_panel_bytes`]).
    own_blocks: bool,
    /// Whether the panels go through [`crate::mo_factors::ov_pair_loop`].
    pair_loop: bool,
    /// Bytes held beyond `floor_bytes` where panels cut a block: by the fill,
    /// which forms whole dressing blocks, or by the pair loop, which gathers a
    /// block of right orbitals. The run is not refused for them, so it can
    /// hold that much over its budget: a block is cut only below 256 virtuals
    /// and is then under 512 columns, about 4 MB at 1000 auxiliary functions.
    cut_bytes: usize,
}

/// The AO source the factors of an [`OvStorePlan`] are streamed from: its
/// shape and the aux rows per MO chunk of its stream.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OvSource {
    pub naux: usize,
    pub nao: usize,
    pub chunk: usize,
}

impl OvStorePlan {
    /// Decide the factors of `shapes` (`(naux, nocc, nvir)` each) against
    /// `budget`, beside one closed-shell pair-loop worker's `g_i`
    /// (`nocc·nvir²` of the widest factor).
    pub(crate) fn decide(
        label: &str,
        shapes: &[(usize, usize, usize)],
        budget: usize,
    ) -> Result<Self, FerricError> {
        let per_worker = shapes
            .iter()
            .map(|&(_, o, v)| mo_side_worker_bytes(o, v))
            .max()
            .unwrap_or(0);
        Self::decide_with(label, shapes, per_worker, budget)
    }

    /// [`decide`](Self::decide) with an explicit per-worker `g_i` size. Panels
    /// are whole dressing blocks of every factor wherever one block fits; a
    /// narrower one keeps the bits and forms its blocks in scratch, which
    /// [`beside_source`](Self::beside_source) takes off the source's budget and
    /// [`charge`](Self::charge) counts.
    pub(crate) fn decide_with(
        label: &str,
        shapes: &[(usize, usize, usize)],
        per_worker: usize,
        budget: usize,
    ) -> Result<Self, FerricError> {
        // Powers of two: the largest is a multiple of the others.
        let block =
            |&(_, o, v): &(usize, usize, usize)| crate::mo_factors::dress_grid(o, v).block();
        let grid = shapes.iter().map(block).max().unwrap_or(1);
        let mut plan = Self::decide_on_grid(label, shapes, per_worker, grid, budget)?;
        plan.own_blocks = false;
        plan.pair_loop = true;
        let nocc = plan.nocc_max();
        let need = plan.whole_bytes().saturating_add(per_worker);
        crate::mo_factors::note_row_panels(need, plan.panel_rows(), nocc);
        Ok(plan)
    }

    /// Occupied orbitals of the widest factor.
    fn nocc_max(&self) -> usize {
        self.shapes.iter().map(|s| s.1).max().unwrap_or(0).max(1)
    }

    /// Bytes of every factor whole.
    fn whole_bytes(&self) -> usize {
        let one = |&(naux, o, v): &(usize, usize, usize)| {
            naux.saturating_mul(o).saturating_mul(v).saturating_mul(8)
        };
        self.shapes.iter().map(one).fold(0, usize::saturating_add)
    }

    /// Occupied orbitals per panel (all of a factor that has fewer).
    pub(crate) fn panel_rows(&self) -> usize {
        self.residency
            .iter()
            .map(|r| r.panel_rows)
            .max()
            .unwrap_or(1)
    }

    /// [`decide_with`](Self::decide_with) in panels of whole blocks of `grid`
    /// occupied orbitals wherever one block fits, for factors built on that
    /// grid ([`crate::mo_factors::MoPair::on_left_grid`]). The caller records
    /// the choice ([`crate::mo_factors::note_grid_panels`]).
    pub(crate) fn decide_on_grid(
        label: &str,
        shapes: &[(usize, usize, usize)],
        per_worker: usize,
        grid: usize,
        budget: usize,
    ) -> Result<Self, FerricError> {
        use ferric_core::memory::plan::{Lifetime, MemoryPlan, WidthRule};
        let row = |&(naux, _, v): &(usize, usize, usize)| naux.saturating_mul(v);
        let whole: usize = shapes
            .iter()
            .map(|s| s.1.saturating_mul(row(s)).saturating_mul(8))
            .fold(0, usize::saturating_add);
        let nocc_max = shapes.iter().map(|s| s.1).max().unwrap_or(0).max(1);
        let row_bytes: usize = shapes
            .iter()
            .map(|s| row(s).saturating_mul(8))
            .fold(0, usize::saturating_add)
            .max(1);
        let avail = budget.saturating_sub(per_worker);
        // Panel height, also the build's occupied orbitals per AO pass: all of
        // them when the factors fit beside one worker (the aux-major route's
        // admission; the one pass's output is the store), keeping its shapes
        // and bits; else what fits three panels of every factor (two on disk,
        // plus the one being produced).
        let panel_rows = if whole <= avail {
            nocc_max
        } else {
            let fit = WidthRule::up_to(nocc_max).width_within(avail, 3 * row_bytes);
            Grid::new(nocc_max, grid).whole_or_less(fit)
        };
        let mut plan = MemoryPlan::with_budget_bytes(budget, label);
        plan.reserve(
            &format!("{label} pair-loop g_i (one worker)"),
            per_worker / 8,
            Lifetime::Resident,
        );
        if panel_rows < nocc_max {
            plan.reserve(
                &format!("{label} B(P|ia) panel being produced ({panel_rows} occupied)"),
                panel_rows.saturating_mul(row_bytes) / 8,
                Lifetime::Transient,
            );
        }
        let wants: Vec<StoreWant> = shapes
            .iter()
            .enumerate()
            .map(|(k, s)| {
                StoreWant::new(
                    format!("{label} B(P|ia) occupied panels #{k}"),
                    s.1,
                    row(s),
                    panel_rows,
                )
                .recomputable()
            })
            .collect();
        let residency = ferric_tensors::store::decide_all(&mut plan, &wants)?;
        // A pair loop over a recomputed factor holds three of its panels: the
        // left and right ones and the producer's output. A recomputed want is
        // charged one, beside one produced panel of every factor.
        let held = residency
            .iter()
            .zip(shapes)
            .filter(|(r, _)| r.tier == Tier::Recompute)
            .map(|(_, s)| 2 * row(s).saturating_mul(8))
            .max()
            .unwrap_or(0);
        if panel_rows < nocc_max && held > row_bytes {
            plan.reserve(
                &format!("{label} B(P|ia) second panel of the pair loop"),
                panel_rows.saturating_mul(held - row_bytes) / 8,
                Lifetime::Resident,
            );
        }
        let resident = plan.peak_bytes().saturating_sub(per_worker);
        let width = WorkerWidth::admit(
            &format!("{label} MO-side blocks (B(P|ia) occupied panels)"),
            resident,
            per_worker,
            budget,
        )?;
        Ok(Self {
            residency,
            floor_bytes: plan.peak_bytes(),
            width,
            shapes: shapes.to_vec(),
            per_worker,
            own_blocks: true,
            pair_loop: false,
            cut_bytes: 0,
        })
    }

    /// The plan with the AO source `src` beside it, and the budget to build
    /// that source at: what the factors and the MO chunk leave while they are
    /// filled. The tiers and panel heights stay as decided, and a run the plan
    /// admitted is not refused.
    ///
    /// Stored factors free the source before the pair loop, so its workers are
    /// unchanged. A recomputed factor keeps the source through the loop, and
    /// each regeneration holds an MO chunk and (at one panel, which the
    /// decision does not charge) the producer's output: those and the source
    /// come off the room the extra workers take.
    pub(crate) fn beside_source(
        mut self,
        src: OvSource,
        budget: usize,
    ) -> Result<(Self, usize), FerricError> {
        let (whole, regenerated) = self.fill_bytes(src);
        let cut = self.charge_cuts(whole);
        let build = budget.saturating_sub(whole);
        let shape = (src.naux, src.nao);
        let Some(regenerated) = regenerated else {
            let source = crate::mo_factors::usable_source_budget(build, shape, budget);
            return Ok((self, source));
        };
        let room = budget.saturating_sub(self.floor_bytes);
        if cut {
            self.cut_bytes = self.cut_bytes.max(regenerated.saturating_sub(room));
        }
        let regenerated = regenerated.min(room);
        self.floor_bytes = self.floor_bytes.saturating_add(regenerated);
        let room = room - regenerated;
        let ao = src
            .naux
            .saturating_mul(src.nao)
            .saturating_mul(src.nao)
            .saturating_mul(8);
        // In core where it fits beside one worker, else spilled in half the
        // room (the workers get the other half).
        let share = if ao <= room { room } else { room / 2 };
        let source = share.min(build);
        self.width = WorkerWidth::admit(
            "RI-MP2 pair loop beside a recomputed B(P|ia) and its AO source",
            self.floor_bytes
                .saturating_sub(self.per_worker)
                .saturating_add(source.min(ao)),
            self.per_worker,
            budget,
        )?;
        let source = crate::mo_factors::usable_source_budget(source, shape, budget);
        Ok((self, source))
    }

    /// Set `cut_bytes` from a fill of `whole` bytes, and return whether a panel
    /// cuts a block of the dressing or of the pair loop.
    fn charge_cuts(&mut self, whole: usize) -> bool {
        let gathered = self.gathered_bytes();
        let formed = (0..self.shapes.len()).any(|k| self.cut_bytes_of(k) > 0);
        if formed {
            self.cut_bytes = whole.saturating_sub(self.floor_bytes);
        }
        // The pair loop holds no panel being produced for a stored factor,
        // which `floor_bytes` counts.
        self.cut_bytes = self
            .cut_bytes
            .max(gathered.saturating_sub(self.produced_bytes()));
        formed || gathered > 0
    }

    /// Bytes beside the source while [`crate::mo_factors::ov_panels`] fills
    /// the factors, MO chunks included; and, when a factor is recomputed, what
    /// one regeneration holds beyond the plan's own charge.
    fn fill_bytes(&self, src: OvSource) -> (usize, Option<usize>) {
        let q = src.chunk.min(src.naux);
        let bytes = |rows: usize, width: usize| rows.saturating_mul(width).saturating_mul(8);
        let one_panel = self
            .residency
            .iter()
            .zip(&self.shapes)
            .all(|(r, s)| r.panel_rows >= s.1);
        // One pass fills every stored one-panel factor; the others follow a
        // panel at a time (the panel and the producer's output).
        let (mut joint, mut in_memory, mut panelled) = (0usize, 0usize, 0usize);
        let mut regenerated: Option<usize> = None;
        for (k, (r, &(naux, o, v))) in self.residency.iter().zip(&self.shapes).enumerate() {
            let width = r.panel_rows.min(o).saturating_mul(v);
            // A cut panel is formed as whole blocks, which its chunk spans.
            let cut = self.cut_bytes_of(k);
            let formed = width.max(cut / (8 * naux.max(1)));
            let (panel, chunk) = (bytes(naux, width), bytes(q, formed));
            if r.tier == Tier::Memory {
                in_memory = in_memory.saturating_add(bytes(naux, o.saturating_mul(v)));
            }
            if r.tier != Tier::Recompute && r.panel_rows >= o {
                joint = joint.saturating_add(panel).saturating_add(chunk);
            } else {
                let one = panel.saturating_mul(2).saturating_add(chunk);
                panelled = panelled.max(one.saturating_add(cut));
            }
            if r.tier == Tier::Recompute {
                let output = if one_panel { panel } else { 0 };
                let one = output.saturating_add(chunk).saturating_add(cut);
                regenerated = regenerated.max(Some(one));
            }
        }
        // A right panel is regenerated beside the block it is gathered in.
        let regenerated = regenerated.map(|r| r.saturating_add(self.gathered_bytes()));
        (joint.max(in_memory.saturating_add(panelled)), regenerated)
    }

    /// For panels that no [`crate::mo_factors::ov_pair_loop`] reads.
    pub(crate) fn without_pair_loop(self) -> Self {
        Self {
            pair_loop: false,
            ..self
        }
    }

    /// The block of right orbitals the pair loop gathers from cut panels.
    fn gathered_bytes(&self) -> usize {
        if !self.pair_loop {
            return 0;
        }
        let of = |(r, &(naux, o, v)): (&Residency, &(usize, usize, usize))| {
            crate::mo_factors::gathered_pair_bytes(naux, (o, v), r.panel_rows)
        };
        let all = self.residency.iter().zip(&self.shapes).map(of);
        all.max().unwrap_or(0)
    }

    /// The panels being produced that the decision counts: one of each factor.
    fn produced_bytes(&self) -> usize {
        let h = self.panel_rows();
        if h >= self.nocc_max() {
            return 0;
        }
        let row = |&(naux, _, v): &(usize, usize, usize)| naux.saturating_mul(v).saturating_mul(8);
        self.shapes
            .iter()
            .map(row)
            .fold(0, usize::saturating_add)
            .saturating_mul(h)
    }

    /// Bytes the run holds at one worker, the fill of cut panels included.
    pub(crate) fn held_bytes(&self) -> usize {
        self.floor_bytes.saturating_add(self.cut_bytes)
    }

    /// Scratch of factor `k`'s panels that cut a dressing block.
    fn cut_bytes_of(&self, k: usize) -> usize {
        if self.own_blocks {
            return 0;
        }
        let (naux, o, v) = self.shapes[k];
        crate::mo_factors::cut_panel_bytes(naux, (o, v), self.residency[k].panel_rows)
    }

    /// Debit the process pool for the plan's one-worker peak, SOFT as the
    /// aux-major lane's `b_ov` charge (a job the budget admits is not refused
    /// for what the ledger holds elsewhere).
    pub(crate) fn charge(&self, label: &str) -> ferric_core::memory::pool::Reservation {
        charge_mo_side_soft(label, self.held_bytes())
    }

    /// Occupied orbitals per pair-loop wave: the admitted run width, and off
    /// memory no more than a panel.
    pub(crate) fn wave(&self, b: &Panels<'_>, what: &'static str) -> usize {
        let run = self.width.run_width(what);
        match b.tier() {
            Tier::Memory => run,
            _ => run.min(b.panel_rows()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mo_rows::{mo_stream_scratch_bytes, MO_STREAM_CHUNK};
    use ferric_tensors::store::StoragePolicy;
    use ferric_testkit::tiers::{with_policy, POLICY};

    /// The pair loop over recomputed panels holds three (left, right and the
    /// producer's output), and the plan charges three.
    #[test]
    fn a_recomputed_factor_is_charged_three_panels() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let shape = (1621, 49, 468);
        let whole = mo_side_alloc_bytes(shape.0, shape.1, shape.2, false);
        let worker = mo_side_worker_bytes(shape.1, shape.2);
        let budget = worker + whole / 2;
        let decide = |shapes: &[(usize, usize, usize)]| {
            with_policy(StoragePolicy::Recompute, || {
                OvStorePlan::decide("t", shapes, budget).unwrap()
            })
        };
        let one = decide(&[shape]);
        let r = one.residency[0];
        assert_eq!(r.tier, Tier::Recompute);
        assert!(r.panel_rows < shape.1);
        let panel = r.panel_rows * shape.0 * shape.2 * 8;
        assert_eq!(one.floor_bytes, worker + 3 * panel);
        assert!(one.floor_bytes <= budget);
        // Two equal factors: one panel each and one produced of each covers
        // the three any one pair loop holds.
        let two = decide(&[shape, shape]);
        let panel = two.residency[0].panel_rows * shape.0 * shape.2 * 8;
        assert_eq!(two.floor_bytes, worker + 4 * panel);
    }

    /// Closed-shell and U-RI-MP2 energies with a budget that holds the factors,
    /// the MO chunk and the AO source: the factors in memory in one panel (one
    /// AO pass), the workers of the factors alone, and the source unpacked in
    /// core.
    #[test]
    fn an_ample_energy_plan_is_unchanged_by_the_ao_source() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let (naux, nao) = (1621usize, 536usize);
        let ao = naux * nao * nao * 8;
        let alpha = (naux, 49, 468);
        for shapes in [vec![alpha], vec![alpha, (naux, 47, 470)]] {
            let ov: usize = shapes.iter().map(|s| s.1 * s.2).sum();
            let whole = naux * ov * 8;
            let worker = mo_side_worker_bytes(49, 470);
            for (chunk, workers) in [(MO_STREAM_CHUNK, 1), (MO_STREAM_CHUNK, 12), (32, 5)] {
                let budget = (whole + chunk * ov * 8 + ao).max(whole + workers * worker);
                let src = OvSource { naux, nao, chunk };
                let plan = OvStorePlan::decide_with("t", &shapes, worker, budget).unwrap();
                let (got, source) = plan.clone().beside_source(src, budget).unwrap();
                for (r, s) in got.residency.iter().zip(&shapes) {
                    assert_eq!(r.tier, Tier::Memory);
                    assert!(r.panel_rows >= s.1);
                }
                let alone = WorkerWidth::admit("t", whole, worker, budget).unwrap();
                assert_eq!(got.width.width, alone.width);
                assert_eq!(got.floor_bytes, whole + worker);
                assert!(source >= ao, "{source} < {ao}");
                assert_eq!(
                    ferric_integrals::three_index_source::planned_residency(nao, naux, source),
                    ferric_integrals::three_index_source::planned_residency(nao, naux, budget),
                );
            }
        }
    }

    /// Below that, whatever the plan admits it still admits with the source
    /// beside it, at the same tiers and panel heights, with the factors, the
    /// chunk and the source (at least its smallest useful blocks) in budget
    /// while the factors are filled.
    #[test]
    fn a_tight_energy_plan_shrinks_the_source_and_refuses_nothing_new() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let (naux, nao) = (1621usize, 536usize);
        let src = OvSource {
            naux,
            nao,
            chunk: MO_STREAM_CHUNK,
        };
        let ao = naux * nao * nao * 8;
        let least = 64 * nao * nao * 8;
        let shapes = [(naux, 49, 468), (naux, 47, 470)];
        for policy in [StoragePolicy::Auto, StoragePolicy::Recompute] {
            for shapes in [&shapes[..1], &shapes[..]] {
                for budget in (1..80).map(|k| k * 100_000_000) {
                    with_policy(policy, || {
                        let Ok(plan) = OvStorePlan::decide("t", shapes, budget) else {
                            return;
                        };
                        let (got, source) = plan.clone().beside_source(src, budget).unwrap();
                        for (a, b) in got.residency.iter().zip(&plan.residency) {
                            assert_eq!((a.tier, a.panel_rows), (b.tier, b.panel_rows));
                        }
                        assert!(got.floor_bytes >= plan.floor_bytes && got.floor_bytes <= budget);
                        assert!(got.width.width >= 1 && got.width.width <= plan.width.width);
                        let (fill, regenerated) = got.fill_bytes(src);
                        let held = source.min(ao);
                        assert!(
                            held <= least || fill + held <= budget,
                            "{budget}: {fill} + {held}"
                        );
                        if regenerated.is_some() {
                            assert!(held <= least || got.floor_bytes + held <= budget);
                        }
                    });
                }
            }
        }
    }

    /// Forced recompute at one panel: the pair loop holds the panel, the
    /// producer's output and its chunk beside one worker, charged where they
    /// fit; a budget that holds only the panel and the worker still runs.
    #[test]
    fn a_one_panel_recompute_charges_the_producers_output() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let shape = (1621usize, 49usize, 468usize);
        let src = OvSource {
            naux: shape.0,
            nao: 536,
            chunk: MO_STREAM_CHUNK,
        };
        let whole = mo_side_alloc_bytes(shape.0, shape.1, shape.2, false);
        let worker = mo_side_worker_bytes(shape.1, shape.2);
        let chunk = mo_stream_scratch_bytes(shape.0, shape.1 * shape.2);
        let floor_at = |budget: usize| {
            with_policy(StoragePolicy::Recompute, || {
                let plan = OvStorePlan::decide("t", &[shape], budget).unwrap();
                assert_eq!(plan.residency[0].panel_rows, shape.1);
                plan.beside_source(src, budget).unwrap().0.floor_bytes
            })
        };
        assert_eq!(floor_at(20 * whole), worker + 2 * whole + chunk);
        assert_eq!(floor_at(worker + whole), worker + whole);
    }
}
