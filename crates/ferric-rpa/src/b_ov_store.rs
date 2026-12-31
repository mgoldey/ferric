//! `B(P|ia)` on the tensor store, and the dRPA frequency loop that reads it
//! panel by panel.
//!
//! # Layout
//!
//! `B_ov` is `(naux, nov)`, aux-major, `nov = nocc·nvir` columns `ia = i·nvir + a`.
//! It is held as `Panels` of `ceil(nov / W)` rows: row `k` is the ov panel
//! `B[:, kW .. min((k+1)W, nov)]`, stored aux-major as `(naux, W)` and
//! zero-padded past the ragged end of the last panel. `W` is the frequency
//! loop's panel width.
//!
//! # Tiers
//!
//! One producer fills a panel: it streams the occupied orbitals the panel's
//! columns touch through the shared AO→MO streamer
//! ([`ferric_mo::mo_factors::dressed_mo_blocks`]) and keeps the panel's
//! columns. The orbitals run in the blocks of the dressing's GEMMs, and what one
//! pass over the AO integrals forms beyond the panel is kept for the next ones,
//! so no block is formed twice. In memory and on
//! disk it runs once per panel at build time; recomputed, nothing is stored
//! and it runs again when the frequency loop reads the panel (once per run:
//! the loop is panel-outer). The producer sees the same panel on every tier,
//! so the panels, and everything summed from them, have the same bits on
//! every tier.
//!
//! # The loop
//!
//! In core ([`crate::energy`]) the frequency loop is frequency-outer: each
//! worker takes a frequency ω and sums `ε̃(iω) = I + Σ_panels (B_p∘s_p)(B_p∘s_p)ᵀ`
//! over the ov panels of width `W`, in order. Here it is panel-outer,
//! frequency-inner: each panel is read once (from memory, from disk with the
//! next one read ahead, or regenerated) and added into one `naux × naux`
//! accumulator per frequency. Each accumulator receives the same panels, in
//! the same order, through the same kernel (the shared loop,
//! [`crate::panel_freq::dielectrics_over_panels`]) with
//! a scratch of the same width, so for a given `B` the summands have the bits
//! of the in-core loop at the same `W` (unit tests below).
//!
//! The sum over the columns runs in blocks of 256 ([`SYRK_SUM_BLOCK`]). While
//! `W` is a multiple of that, both `B` and the sum have the bits of the in-core
//! route, so neither the budget nor the free memory shows in the energy. Where
//! not even one block fits, `W` is what fits, only the panel's own orbitals are
//! formed, and the run record says that last digits moved. The store route is
//! taken only when the in-core plan does not fit, or under
//! `[memory] storage = "disk"` / `"recompute"`.
//!
//! # Memory
//!
//! The store route holds the metric planes, the `B` panels its tier charges
//! (all of them in memory, two on disk — the one in use and the one read
//! ahead — one recomputed), `n_quad` accumulators of `naux²`, one scaled panel
//! per worker and the producer's block, instead of the whole `B` and one
//! `naux²` plane per worker. A run is refused only when even the recomputed
//! tier at width 1 does not fit.

use crate::energy::dielectric_trace_log_summand;
use crate::panel_freq::{dielectrics_over_panels, OvPanelSource};
use crate::sternheimer::SYRK_SUM_BLOCK;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::FerricError;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_mo::mo_factors::{dressed_mo_blocks, MoPair};
use ferric_mo::mo_rows::MO_STREAM_CHUNK;
use ferric_tensors::grid::Grid;
use ferric_tensors::store::{Panels, Residency, StoreWant, Tier};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};

/// `B(P|ia)`, `(naux, nov)`, in ov panels of `width` columns (see the module
/// docs).
pub struct BOvPanels<'p> {
    panels: Panels<'p>,
    naux: usize,
    nov: usize,
    width: usize,
}

/// Panels of `width` columns covering `nov`.
fn n_panels(nov: usize, width: usize) -> usize {
    nov.div_ceil(width.max(1)).max(1)
}

fn shape_err(e: ndarray::ShapeError) -> FerricError {
    FerricError::General(format!("B(P|ia) panel shape: {e}"))
}

/// Columns `[c0, c1)` of ov panel `k`.
fn panel_cols(k: usize, width: usize, nov: usize) -> (usize, usize) {
    (k * width, ((k + 1) * width).min(nov))
}

/// Whether panels of `width` of the `nov` columns are whole blocks of the sum
/// over them, and so move no bit.
fn whole_panels(nov: usize, width: usize) -> bool {
    width >= nov || width.is_multiple_of(SYRK_SUM_BLOCK)
}

/// The occupied orbitals the producer forms together for panels of `width`
/// columns: the blocks of the dressing's GEMMs, or single orbitals for panels
/// that cut the sum's blocks anyway ([`whole_panels`]).
fn orbital_blocks(pair: &MoPair<'_>, width: usize) -> Grid {
    let (nocc, nov) = (pair.left.ncols(), pair.width());
    if whole_panels(nov, width) {
        pair.dress_grid()
    } else {
        Grid::new(nocc, 1)
    }
}

/// The producer of [`BOvPanels::build`].
struct OvProducer<'p> {
    src: &'p mut ThreeIndexSource,
    m: &'p Array2<f64>,
    pair: MoPair<'p>,
    blocks: Grid,
    /// Columns one pass over the AO integrals forms, rounded up to whole
    /// `blocks`.
    per_pass: usize,
    /// What the last pass formed, from ov column `.0`, while the next panel
    /// needs some of it.
    formed: Option<(usize, Array2<f64>)>,
}

impl OvProducer<'_> {
    /// Columns `[c0, c1)` of `B` into `out`: from what the last pass formed,
    /// then from as many more as it takes. Holds one pass's block at a time.
    fn fill(
        &mut self,
        c0: usize,
        c1: usize,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), FerricError> {
        let mut at = c0;
        while at < c1 {
            let (k0, block) = match self.formed.take() {
                Some((k0, b)) if (k0..k0 + b.ncols()).contains(&at) => (k0, b),
                _ => self.pass(at)?,
            };
            let to = c1.min(k0 + block.ncols());
            out.slice_mut(s![.., at - c0..to - c0])
                .assign(&block.slice(s![.., at - k0..to - k0]));
            if to < k0 + block.ncols() {
                self.formed = Some((k0, block));
            }
            at = to;
        }
        Ok(())
    }

    /// The columns of whole blocks of orbitals from the one that holds column
    /// `at` on, and the first of them.
    fn pass(&mut self, at: usize) -> Result<(usize, Array2<f64>), FerricError> {
        let nvir = self.pair.right.ncols();
        let nocc = self.blocks.n();
        let end = at.saturating_add(self.per_pass).div_ceil(nvir).min(nocc);
        let (i0, i1) = self.blocks.cover(at / nvir, end);
        let pair = [self.pair.with_rows(i0, i1)];
        let block = dressed_mo_blocks(self.src, self.m, &pair, None, MO_STREAM_CHUNK)?
            .pop()
            .expect("one pair in, one block out");
        Ok((i0 * nvir, block))
    }
}

impl<'p> BOvPanels<'p> {
    /// The store want of a `(naux, nov)` `B` in panels of `width` columns
    /// (recomputable: the producer regenerates a panel from the AO source).
    pub fn want(naux: usize, nov: usize, width: usize) -> StoreWant {
        StoreWant::new(
            "B(P|ia) [ov panel][P][ia]",
            n_panels(nov, width),
            naux.saturating_mul(width.max(1)),
            1,
        )
        .recomputable()
    }

    /// Panels of `width` columns at `residency`, panel `k` (columns
    /// `[c0, c1)`) filled by `fill(c0, c1, out)` into `out` `(naux, c1 − c0)`.
    fn with_producer(
        (naux, nov, width): (usize, usize, usize),
        residency: &Residency,
        mut fill: impl FnMut(usize, usize, ArrayViewMut2<'_, f64>) -> Result<(), FerricError> + 'p,
    ) -> Result<Self, FerricError> {
        let width = width.clamp(1, nov.max(1));
        let w = Self::want(naux, nov, width);
        let panels = Panels::build(w.rows, w.cols, &w.label, residency, move |k0, mut rows| {
            for (dk, row) in rows.outer_iter_mut().enumerate() {
                let (c0, c1) = panel_cols(k0 + dk, width, nov);
                let mut panel = row
                    .into_shape_with_order((naux, width))
                    .map_err(shape_err)?;
                panel.slice_mut(s![.., c1 - c0..]).fill(0.0);
                fill(c0, c1, panel.slice_mut(s![.., ..c1 - c0]))?;
            }
            Ok(())
        })?;
        Ok(Self {
            panels,
            naux,
            nov,
            width,
        })
    }

    /// An in-core `b_ov` `(naux, nov)` in panels of `width` columns.
    pub fn from_dense(
        b_ov: ArrayView2<'p, f64>,
        width: usize,
        residency: &Residency,
    ) -> Result<Self, FerricError> {
        let (naux, nov) = b_ov.dim();
        Self::with_producer((naux, nov, width), residency, move |c0, c1, mut out| {
            out.assign(&b_ov.slice(s![.., c0..c1]));
            Ok(())
        })
    }

    /// `B = m (Q|ia)` (`c_occ`, `c_vir` the active occupied and the virtual
    /// coefficients) streamed from `src` into panels of `width` columns at
    /// `residency`. Each panel streams the occupied orbitals its columns
    /// touch; recomputed, `src` stays borrowed for the panels' lifetime. Panels
    /// of whole blocks of [`SYRK_SUM_BLOCK`] columns hold the bits of `B`
    /// built in one piece.
    pub fn build(
        src: &'p mut ThreeIndexSource,
        m: &'p Array2<f64>,
        (c_occ, c_vir): (&'p Array2<f64>, &'p Array2<f64>),
        width: usize,
        residency: &Residency,
    ) -> Result<Self, FerricError> {
        Self::build_in_passes(src, m, (c_occ, c_vir), (width, width), residency)
    }

    /// [`build`](Self::build) with at least `per_pass` columns formed in one
    /// pass over the AO integrals; no bit depends on it in panels of whole
    /// blocks.
    fn build_in_passes(
        src: &'p mut ThreeIndexSource,
        m: &'p Array2<f64>,
        (c_occ, c_vir): (&'p Array2<f64>, &'p Array2<f64>),
        (width, per_pass): (usize, usize),
        residency: &Residency,
    ) -> Result<Self, FerricError> {
        let pair = MoPair::new(c_occ, c_vir);
        let nov = pair.width();
        let mut producer = OvProducer {
            src,
            m,
            blocks: orbital_blocks(&pair, width.clamp(1, nov.max(1))),
            pair,
            per_pass: per_pass.max(1),
            formed: None,
        };
        let shape = (m.nrows(), nov, width);
        Self::with_producer(shape, residency, move |c0, c1, out| {
            producer.fill(c0, c1, out)
        })
    }

    /// Where the panels live.
    pub fn tier(&self) -> Tier {
        self.panels.tier()
    }

    /// `B` back as one `(naux, nov)` matrix (reads every panel).
    pub fn to_dense(&mut self) -> Result<Array2<f64>, FerricError> {
        let mut out = Array2::<f64>::zeros((self.naux, self.nov));
        self.for_each_panel(&mut |c0, c1, panel| {
            out.slice_mut(s![.., c0..c1]).assign(&panel);
            Ok(())
        })?;
        Ok(out)
    }

    /// The per-frequency summands `S(iω) = ln det ε̃ − tr(ε̃ − I)` of the
    /// aux-basis log-det route, `ε̃(iω) = I + B S(iω)² Bᵀ`, from the shared
    /// panel-outer loop ([`dielectrics_over_panels`]): each panel read or
    /// regenerated once for all frequencies, and the bits of
    /// `energy::eval_trace_log_summands_aux_panelled` at the panel width
    /// `W`.
    pub fn trace_log_summands(
        &mut self,
        eps_occ: &[f64],
        eps_vir: &[f64],
        quad_freqs: &[f64],
    ) -> Result<Vec<f64>, FerricError> {
        let kernel = crate::config::Chi0Backend::Dense;
        self.trace_log_summands_on(kernel, (eps_occ, eps_vir), quad_freqs)
    }

    /// [`trace_log_summands`](Self::trace_log_summands) with the energy
    /// denominator of χ₀ evaluated by `kernel`.
    pub(crate) fn trace_log_summands_on(
        &mut self,
        kernel: crate::config::Chi0Backend,
        (eps_occ, eps_vir): (&[f64], &[f64]),
        quad_freqs: &[f64],
    ) -> Result<Vec<f64>, FerricError> {
        use ferric_integrals::blas_threads::with_blas_threads;
        use rayon::prelude::*;
        if eps_occ.len() * eps_vir.len() != self.nov {
            return Err(FerricError::General(format!(
                "B(P|ia) store: {} occupied x {} virtual energies for {} columns",
                eps_occ.len(),
                eps_vir.len(),
                self.nov
            )));
        }
        let scales = quad_freqs
            .iter()
            .map(|&omega| {
                crate::laplace_chi0::backend_scale_factors(kernel, (eps_occ, eps_vir), omega, 4.0)
            })
            .collect::<Result<Vec<_>, FerricError>>()?;
        let eps = dielectrics_over_panels(self, &scales)?;
        with_blas_threads(1, || {
            eps.par_iter()
                .map(|e| dielectric_trace_log_summand(e, "dielectric log-det failed"))
                .collect()
        })
    }
}

impl OvPanelSource for BOvPanels<'_> {
    fn naux(&self) -> usize {
        self.naux
    }
    fn nov(&self) -> usize {
        self.nov
    }
    fn width(&self) -> usize {
        self.width
    }
    fn for_each_panel(
        &mut self,
        f: &mut dyn FnMut(usize, usize, ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let (naux, nov, width) = (self.naux, self.nov, self.width);
        self.panels.for_each_panel(|k0, rows| {
            for (dk, row) in rows.outer_iter().enumerate() {
                let (c0, c1) = panel_cols(k0 + dk, width, nov);
                let panel = row
                    .into_shape_with_order((naux, width))
                    .map_err(shape_err)?;
                f(c0, c1, panel.slice(s![.., ..c1 - c0]))?;
            }
            Ok(())
        })
    }
}

pub use ferric_mo::mo_factors::ao_source_budget;

/// The store route of the aux-basis log-det dRPA: where `B` lives, its panel
/// width and AO budget, and the pool charge held for the run.
#[derive(Debug)]
pub(crate) struct StoredPlan {
    residency: Residency,
    width: usize,
    /// Columns the producer forms per pass over the AO integrals.
    per_pass: usize,
    ao_budget: usize,
    _charge: ferric_core::memory::pool::Reservation,
}

/// Decide whether the aux-basis log-det route of `config` runs on the store
/// route, and plan it. `None`: the in-core route runs, unchanged (its plan
/// fits and the policy is `auto`, or the policy is `memory`, or the run asks
/// for the diagnostic energy, which reads the dense `B`).
///
/// The panel width `W` is a function of the shape and the numeric budget
/// ([`ferric_core::memory::resolve_numeric_budget`]: the set one, else 8 GiB)
/// only, never of the tier or the policy; free memory sets the tier, and
/// narrows `W` only where that width does not fit it. `W` is the in-core
/// loop's own width when its plan fits and the store holds that width too;
/// otherwise the most whole blocks of [`SYRK_SUM_BLOCK`] columns whose two read
/// panels, per-worker scaled panels and producer block fit beside the metric
/// planes, the `n_quad` accumulators and the stream chunk. Every such `W` gives
/// the same bits. A budget that holds no block gets what fits, recorded.
/// [`ferric_tensors::store::decide_all`] then keeps `B` in memory if it fits,
/// else on disk, else recomputed.
pub(crate) fn plan_stored_route(
    mol: &ferric_core::mol::Molecule,
    obs: &ferric_integrals::basis_bridge::PreparedBasis,
    nmo: usize,
    dfbs: &ferric_integrals::basis_bridge::PreparedBasis,
    config: &crate::config::PdepRpaConfig,
) -> Result<Option<StoredPlan>, FerricError> {
    use ferric_tensors::store::{storage_policy, StoragePolicy};
    if config.run_diagnostics {
        return Ok(None);
    }
    let planes = crate::budget::EnergyRoutePlanes::AuxBasisLogDet;
    let (shape, charge, allowance) =
        crate::closed_shell_charge(mol, obs, nmo, dfbs, config, planes)?;
    let live = ferric_core::memory::resolve_budget(config.memory_budget_bytes);
    let budget = live.bytes;
    // The route sets the panel width, so it is decided at the nominal worker
    // count whatever the pool. `charge` holds one worker's scratch, the least
    // the in-core loop runs with.
    let in_core_need = in_core_need(shape, config, planes, live);
    let in_core_fits = in_core_need <= budget;
    let policy = storage_policy()?;
    match policy {
        StoragePolicy::Memory => return Ok(None),
        StoragePolicy::Auto if in_core_fits => return Ok(None),
        _ => {}
    }
    let in_core_runs = policy == StoragePolicy::Auto && charge.total <= budget;
    let plan = stored_plan(config, (shape, &charge, allowance), budget);
    match plan {
        // The store does not fit either, but the in-core loop does with fewer
        // workers' scratch: run that rather than refuse.
        Err(_) if in_core_runs => Ok(None),
        p => p.map(Some),
    }
}

/// What the in-core route needs at the nominal worker count
/// ([`crate::energy::NOMINAL_PANEL_WORKERS`]) under `budget`.
fn in_core_need(
    shape: crate::budget::PeakEstimateShape,
    config: &crate::config::PdepRpaConfig,
    planes: crate::budget::EnergyRoutePlanes,
    budget: ferric_core::memory::BudgetResolution,
) -> usize {
    let nominal = crate::budget::PeakEstimateShape {
        n_workers: crate::energy::NOMINAL_PANEL_WORKERS,
        ..shape
    };
    crate::closed_shell_charge_of(
        nominal,
        planes,
        crate::frequency_loop_is_panelled(config),
        (budget.bytes, budget.explicit_bytes()),
    )
    .0
    .total
}

/// What the plan of the store route leaves for the panels of `B` and the
/// blocks beside them.
struct PanelRoom {
    /// Everything but the panels.
    plan: MemoryPlan,
    m: usize,
    nvir: usize,
    nov: usize,
    workers: usize,
}

/// A plan with the panels in it, where they live, and `(width, columns formed
/// per pass over the AO integrals)`.
type PlacedPanels = (MemoryPlan, Residency, (usize, usize));

impl PanelRoom {
    /// The last block of orbitals of a pass, of which the panel may need one
    /// column: f64.
    fn slack(&self, blocks: Grid) -> usize {
        blocks
            .widest()
            .saturating_mul(self.nvir)
            .saturating_mul(self.m)
    }

    /// Columns that fit beside `slack`. Each takes two read panels, one scaled
    /// panel per worker and the producer's own.
    fn columns(&self, slack: usize) -> usize {
        let col = (3 + self.workers).saturating_mul(self.m).saturating_mul(8);
        let room = self
            .plan
            .remaining()
            .saturating_sub(slack.saturating_mul(8));
        room / col.max(1)
    }

    /// Columns of longer passes over the AO integrals: what rounding the width
    /// down to `width`, whole blocks, left. Without them the rounding could cost
    /// a pass; more would come out of the AO source's memory.
    fn longer(&self, slack: usize, width: usize) -> usize {
        let left = self.columns(slack).saturating_sub(width);
        left.min(SYRK_SUM_BLOCK - 1)
            .saturating_mul(3 + self.workers)
            .min(self.nov.saturating_sub(width))
    }

    /// Panels of `width` columns, `longer` more formed per pass.
    fn place(
        &self,
        slack: usize,
        (width, longer): (usize, usize),
    ) -> Result<PlacedPanels, FerricError> {
        let mut plan = self.plan.clone();
        let beside = slack.saturating_add(longer.saturating_mul(self.m));
        plan.reserve("producer block beyond a panel", beside, Lifetime::Resident);
        let scratch = (1 + self.workers)
            .saturating_mul(self.m)
            .saturating_mul(width);
        plan.reserve(
            "scaled panels + producer block",
            scratch,
            Lifetime::Resident,
        );
        let want = BOvPanels::want(self.m, self.nov, width);
        let residency = ferric_tensors::store::decide_all(&mut plan, &[want])?[0];
        plan.check()?;
        Ok((plan, residency, (width, width + longer)))
    }

    /// The in-core loop's width `in_core` where the store holds it, else the
    /// most whole blocks of the sum that fit, else (the last resort) less than
    /// one block. `dressed`: the blocks of orbitals of the dressing.
    fn choose(&self, in_core: Option<usize>, dressed: Grid) -> Result<PlacedPanels, FerricError> {
        let blocks = Grid::new(self.nov, SYRK_SUM_BLOCK);
        let slack = self.slack(dressed);
        let fit = self.columns(slack);
        let same = in_core.filter(|&w| whole_panels(self.nov, w));
        let most = (fit >= blocks.widest()).then(|| {
            let w = blocks.whole(fit);
            (w, self.longer(slack, w))
        });
        for widths in [same.map(|w| (w, 0)), most].into_iter().flatten() {
            if let Ok(placed) = self.place(slack, widths) {
                return Ok(placed);
            }
        }
        let cut = self.slack(Grid::new(dressed.n(), 1));
        let below = blocks.widest().saturating_sub(1).max(1);
        let fit = self.columns(cut).min(in_core.unwrap_or(below));
        self.place(cut, (fit.clamp(1, below), 0))
    }
}

/// The panels of `B`: their width chosen from the numeric budget's `room`, then
/// placed in the memory there is, `live`. Free memory narrows them only where
/// that width does not fit. Returns the width the numeric budget chose too.
fn place_panels(
    room: impl Fn(usize) -> PanelRoom,
    (numeric, live): (usize, usize),
    in_core: Option<usize>,
    dressed: Grid,
) -> Result<(PlacedPanels, usize), FerricError> {
    let chosen = room(numeric).choose(in_core, dressed);
    if numeric == live {
        return chosen.map(|p| {
            let width = p.2 .0;
            (p, width)
        });
    }
    let room = room(live);
    // A numeric budget too small for the store chooses no width.
    let Ok((_, _, (wanted, _))) = chosen else {
        return room
            .choose(None, dressed)
            .map(|p| (p, dressed.n() * room.nvir));
    };
    let blocks = match whole_panels(room.nov, wanted) {
        true => dressed,
        false => Grid::new(dressed.n(), 1),
    };
    let slack = room.slack(blocks);
    let placed = room
        .place(slack, (wanted, room.longer(slack, wanted)))
        .or_else(|_| room.choose(None, dressed))?;
    Ok((placed, wanted))
}

/// Put the panel width of the store route in the run record. Panels of whole
/// blocks of the sum over them move no bit; a narrower one is recorded with
/// what was short where the budget had chosen `wanted` columns.
fn note_store_panels(
    numeric: ferric_core::memory::BudgetResolution,
    (width, wanted, nov): (usize, usize, usize),
) {
    use ferric_core::memory::choices;
    const SITE: &str = crate::energy::FREQUENCY_PANEL_SITE;
    let chosen = format!("panels of {width} of {nov} occupied-virtual columns");
    if whole_panels(nov, width) {
        choices::record(SITE, chosen, numeric);
    } else if width < wanted {
        let what = format!("the budget's panels of {wanted} columns");
        choices::record_short(SITE, chosen, numeric, &what);
    } else {
        let why = format!("its panels are not whole blocks of {SYRK_SUM_BLOCK} columns");
        choices::record_narrowed(SITE, chosen, numeric, why);
    }
}

/// The store route's plan in `live` bytes ([`plan_stored_route`]).
fn stored_plan(
    config: &crate::config::PdepRpaConfig,
    of: (
        crate::budget::PeakEstimateShape,
        &crate::budget::ScanCharge,
        crate::energy::PanelAllowance,
    ),
    live: usize,
) -> Result<StoredPlan, FerricError> {
    let numeric = ferric_core::memory::resolve_numeric_budget(config.memory_budget_bytes);
    let ((plan, residency, (width, per_pass)), wanted) =
        stored_panels(config, of, (numeric, live))?;
    let _charge = ferric_core::memory::pool::reserve_global(plan.label(), plan.peak_bytes())?;
    note_store_panels(numeric, (width, wanted, of.0.nocc * of.0.nvir));
    Ok(StoredPlan {
        residency,
        width,
        per_pass,
        ao_budget: live.saturating_sub(plan.peak_bytes()).max(1),
        _charge,
    })
}

/// The panels of [`stored_plan`], their width from the `numeric` budget, and
/// the width that budget chose.
fn stored_panels(
    config: &crate::config::PdepRpaConfig,
    (shape, charge, allowance): (
        crate::budget::PeakEstimateShape,
        &crate::budget::ScanCharge,
        crate::energy::PanelAllowance,
    ),
    (numeric, live): (ferric_core::memory::BudgetResolution, usize),
) -> Result<(PlacedPanels, usize), FerricError> {
    let workers = crate::energy::panel_sizing_workers();
    let (m, nvir) = (shape.naux, shape.nvir);
    let nov = shape.nocc.saturating_mul(nvir);
    let b_elems = m.saturating_mul(nov);
    let room = |bytes: usize| {
        let mut plan = MemoryPlan::with_budget_bytes(
            bytes,
            format!("PDEP-RPA aux log-det, B(P|ia) on the tensor store (naux={m}, nov={nov})"),
        );
        plan.reserve(
            "RI metric planes",
            (charge.persistent / 8).saturating_sub(b_elems),
            Lifetime::Resident,
        );
        // The producer's stream chunk, at its widest (every ov column).
        plan.reserve(
            "MO stream chunk",
            ferric_mo::mo_rows::mo_stream_scratch_bytes(m, nov) / 8,
            Lifetime::Resident,
        );
        let acc = shape.n_quad.max(1).saturating_mul(m).saturating_mul(m);
        plan.reserve("n_quad naux^2 accumulators", acc, Lifetime::Resident);
        PanelRoom {
            plan,
            m,
            nvir,
            nov,
            workers,
        }
    };
    let planes = crate::budget::EnergyRoutePlanes::AuxBasisLogDet;
    let in_core = (in_core_need(shape, config, planes, numeric) <= numeric.bytes)
        .then(|| crate::energy::panel_width(m, nov, workers, allowance));
    let dressed = ferric_mo::mo_factors::dress_grid(shape.nocc, nvir);
    place_panels(room, (numeric.bytes, live), in_core, dressed)
}

/// The closed-shell aux-basis log-det dRPA energy on the store route `plan`:
/// `B` from the AO source into its panels ([`BOvPanels::build`], with the
/// operator's [`MetricFactor`] — the dressing `compute_rpa_intermediates`
/// uses), then the panel-outer frequency loop. Returns the summands,
/// `naux` and the frequency grid. `kernel` evaluates the energy denominator of χ₀.
///
/// [`MetricFactor`]: ferric_mo::metric_factor::MetricFactor
pub(crate) fn stored_aux_summands(
    sys: (
        &ferric_core::mol::Molecule,
        &ferric_integrals::basis_bridge::PreparedBasis,
        &ferric_integrals::basis_bridge::PreparedBasis,
        ferric_integrals::operator::Operator,
        &ferric_scf::ScfResult,
    ),
    (config, kernel): (&crate::config::PdepRpaConfig, crate::config::Chi0Backend),
    plan: &StoredPlan,
) -> Result<(Vec<f64>, usize, crate::quadrature::FrequencyGrid), FerricError> {
    let (mol, obs, dfbs, op, rhf) = sys;
    let space = rhf.closed_shell_space(mol, config.frozen_core)?;
    let (c_occ, c_vir) = space.active_blocks(rhf.mos_r())?;
    let m = ferric_mo::metric_factor::MetricFactor::for_operator(op, dfbs)?.into_matrix()?;
    let budget = ao_source_budget(plan.ao_budget, dfbs.nbasis(), obs.nbasis())?;
    let mut src = ThreeIndexSource::build(op, obs, dfbs, budget)?;
    let t = crate::timing::Stage::start("pdep:b_ov_store(ERI3+metric+MOtransform)");
    let widths = (plan.width, plan.per_pass);
    let coeffs = (&c_occ, &c_vir);
    let mut b = BOvPanels::build_in_passes(&mut src, &m, coeffs, widths, &plan.residency)?;
    t.end();
    let spin = space.active_energies(rhf.eps_r());
    let grid = crate::quadrature::build_quadrature(&config.quadrature, &[spin])?;
    let t = crate::timing::Stage::start("pdep:freq_quad(aux-basis logdet, stored B)");
    let summands = b.trace_log_summands_on(kernel, spin, &grid.freqs)?;
    t.end();
    Ok((summands, m.nrows(), grid))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::energy::{eval_trace_log_summands_aux_panelled, PanelAllowance};

    fn fill(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }

    const TIERS: [Tier; 3] = [Tier::Memory, Tier::Disk, Tier::Recompute];

    /// Catches: the store route taken at eight threads and the in-core one at
    /// one, on the same input and set budget, where only the scratch of the
    /// live workers decides whether the in-core plan fits.
    #[test]
    fn the_storage_route_does_not_read_the_thread_count() {
        let planes = crate::budget::EnergyRoutePlanes::AuxBasisLogDet;
        let shape = |n_workers: usize| crate::budget::PeakEstimateShape {
            naux: 400,
            nocc: 10,
            nvir: 60,
            n_quad: 16,
            n_workers,
            n_keep: 400,
            grid: None,
            nao: 70,
            inv_dielectric: None,
        };
        let mut live_differs = false;
        for mb in 1..60usize {
            let budget = mb << 20;
            let config = crate::config::PdepRpaConfig {
                memory_budget_bytes: Some(budget),
                ..Default::default()
            };
            let set = ferric_core::memory::resolve_budget(Some(budget));
            let fits = |n: usize| in_core_need(shape(n), &config, planes, set) <= budget;
            assert_eq!(fits(1), fits(8), "{mb} MiB");
            let live = |n: usize| {
                let at = (budget, Some(budget));
                crate::closed_shell_charge_of(shape(n), planes, true, at)
                    .0
                    .total
                    <= budget
            };
            live_differs |= live(1) != live(8);
        }
        assert!(live_differs, "vacuous: the live charge decides the same");
    }

    /// Without a set budget the panel width is that of the nominal 8 GiB, not
    /// of the free memory: the same with 9 GB free and with 200. Too little
    /// free memory narrows it, in whole blocks while one fits. FAILS if the
    /// width is sized from the free memory.
    #[test]
    fn the_panel_width_without_a_budget_does_not_follow_free_memory() {
        use ferric_core::memory::{BudgetResolution, BudgetSource, NOMINAL_BUDGET_BYTES};
        let shape = crate::budget::PeakEstimateShape {
            naux: 3000,
            nocc: 60,
            nvir: 800,
            n_quad: 16,
            n_workers: 1,
            n_keep: 3000,
            grid: None,
            nao: 860,
            inv_dielectric: None,
        };
        let planes = crate::budget::EnergyRoutePlanes::AuxBasisLogDet;
        let nominal = BudgetResolution {
            bytes: NOMINAL_BUDGET_BYTES,
            source: BudgetSource::Nominal,
        };
        let at = |live: usize| {
            let (charge, allowance) =
                crate::closed_shell_charge_of(shape, planes, true, (live, None));
            let of = (shape, &charge, allowance);
            let config = crate::config::PdepRpaConfig::default();
            let (placed, wanted) = stored_panels(&config, of, (nominal, live)).unwrap();
            let (plan, _, (width, per_pass)) = placed;
            assert!(plan.peak_bytes() <= live && per_pass >= width);
            (width, wanted)
        };
        let (width, wanted) = at(9_000_000_000);
        assert_eq!(width, wanted);
        assert!(width < 48_000 && whole_panels(48_000, width), "{width}");
        for live in [20_000_000_000, 60_000_000_000, 200_000_000_000] {
            assert_eq!(at(live), (width, wanted), "{live} B free");
        }
        let (less, still) = at(3_000_000_000);
        assert!(less < width && whole_panels(48_000, less) && still == wanted);
        let (cut, still) = at(1_500_000_000);
        assert!(cut < SYRK_SUM_BLOCK && still == wanted, "{cut}");
    }

    /// The panel-outer loop over a stored `B`, on every tier, gives the bits
    /// of the in-core frequency-outer loop at the same panel width, for a
    /// full-width panel, an aligned one and a ragged one.
    #[test]
    fn stored_summands_are_the_in_core_bits_on_every_tier() {
        let (naux, nocc, nvir) = (19, 3, 7);
        let nov = nocc * nvir;
        let mut seed = 11u64;
        let b = Array2::from_shape_fn((naux, nov), |_| 0.3 * fill(&mut seed));
        let eo: Vec<f64> = (0..nocc).map(|i| -1.6 + 0.3 * i as f64).collect();
        let ev: Vec<f64> = (0..nvir).map(|a| 0.2 + 0.17 * a as f64).collect();
        let freqs = [0.05, 0.4, 1.3, 7.0];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // Scratch allowances giving about W = nov, 2·nvir (aligned) and 5
        // (ragged) for 8 nominal workers, n·(m·W + m²)·8 bytes; the width is
        // the in-core loop's own for the live pool.
        let workers = crate::energy::panel_sizing_workers();
        let mut widths = Vec::new();
        for target in [nov, 2 * nvir, 5] {
            let allowance = PanelAllowance::Scratch(8 * (naux * target + naux * naux) * 8);
            let w = crate::energy::panel_width(naux, nov, workers, allowance);
            widths.push(w);
            let reference =
                eval_trace_log_summands_aux_panelled(&b, &eo, &ev, &freqs, allowance).unwrap();
            for tier in TIERS {
                let r = Residency {
                    tier,
                    panel_rows: 1,
                };
                let mut stored = BOvPanels::from_dense(b.view(), w, &r).unwrap();
                assert_eq!(stored.tier(), tier);
                assert_eq!(stored.to_dense().unwrap(), b, "W = {w}, {tier:?}");
                let got = stored.trace_log_summands(&eo, &ev, &freqs).unwrap();
                assert_eq!(bits(&got), bits(&reference), "W = {w}, {tier:?}");
            }
        }
        widths.dedup();
        assert_eq!(
            widths.len(),
            3,
            "the allowances must give three widths: {widths:?}"
        );
    }
}
