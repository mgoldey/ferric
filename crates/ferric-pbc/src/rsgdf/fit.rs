//! Where the fitted `B` of a Gamma build lives: in memory, on scratch disk or
//! recomputed ([`ferric_tensors::store`]), and the `J3` it is made from.
//!
//! `J3` (`(nao², naux)`) is built in windows of whole aux shells
//! ([`AuxWindow`]) and `B = Wᵀ J3ᵀ` (`(naux_kept, nao²)`) is accumulated
//! window by window into panels of whole rows:
//!
//! ```text
//! B[k, μν] = Σ_windows Σ_blocks Σ_{P in block} W[P, k] J3[μν, P]
//! ```
//!
//! Every GEMM works on one fixed column block of `J3` ([`J3_AUX_BLOCK`]), one
//! fixed run of `nao²` columns and a fixed run of `B` rows, in ascending block
//! order. So an element's bits do not depend on the tier, on how many aux
//! functions a window holds, on the panel width or on the thread count. The
//! one thing the budget can move is the number of G vectors of an LR chunk
//! ([`FitPlan::chunk_budget`]), which is the same in every tier.
//!
//! Consumers read `B` one exchange group ([`super::exchange_aux_groups`]) at a
//! time ([`FittedB::for_groups`]); a panel is a whole number of them.
//!
//! Peak bytes beside the build's metric and lists: `B` at its tier (all of it
//! in memory, two panels on disk, one recomputed), one `J3` window and one LR
//! chunk. The least a build runs in is one panel (a sixth of `B`), the widest
//! column block of `J3` and one G vector.

use super::split::{self, G0Terms, SplitPlan};
use super::{
    exchange_aux_groups, gamma_sr_three_index, lr_chunk_budget_for, lr_extra_bytes_per_g,
    symmetrize_pairs, AuxWindow, LrKernel, PairSym, RangeSplit, Sr3Rotation, SrBinning, Stage,
    EXCHANGE_AUX_GROUPS, LR_GEMM_MIN_K, SR_WALKS,
};
use crate::budget::{bytes_of, Ledger};
use crate::lattice::Cell;
use crate::pair_ft::{basis_lmax, pair_ft_bytes_per_g};
use crate::timing::{PbcTimings, StageClock};
use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan};
use ferric_core::worker_width::{try_ordered_waves, WorkerWidth};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_tensors::store::{
    decide_all, memory_only_notice, PanelStore, Panels, Residency, StoreWant, Tier,
};
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2, Axis, CowArray, Ix2};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

/// The name of `B` in memory plans, notices and store traces.
pub(super) const B_LABEL: &str = "RsGdf B(k|mu nu) [k][mu nu]";

/// Exchange groups in one step of a panel, and in one row tile of
/// [`accumulate_b`]. A constant: it decides which GEMM an element belongs to.
const TILE_GROUPS: usize = 4;

/// `nao²` columns of one tile of [`accumulate_b`]. A constant, as above.
const TILE_COLS: usize = 512;

/// The rows of an exchange group of an `naux`-row `B`.
fn group_rows(naux: usize) -> usize {
    naux.div_ceil(EXCHANGE_AUX_GROUPS).max(1)
}

// ---------------------------------------------------------------------------
// J3 by windows
// ---------------------------------------------------------------------------

/// Everything the three-index integrals of one Gamma build need, owned, so a
/// recomputed `B` can make them again after the build.
pub(super) struct J3Source {
    pub(super) cell: Cell,
    pub(super) obs: PreparedBasis,
    pub(super) aux: PreparedBasis,
    pub(super) omega: f64,
    pub(super) thresh: f64,
    pub(super) sr_screen: bool,
    pub(super) range_split: Option<RangeSplit>,
    pub(super) pair_sym: PairSym,
    pub(super) plan: Option<SplitPlan>,
    pub(super) rotation: Option<Sr3Rotation>,
    /// Pair images.
    pub(super) images: Vec<[f64; 3]>,
    /// Half-sphere G vectors.
    pub(super) gv: Vec<[f64; 3]>,
    pub(super) g0: G0Terms,
    /// Bytes of one LR chunk.
    pub(super) chunk_budget: usize,
    /// Bytes the short-range tasks may hold together.
    pub(super) sr_spare: usize,
}

/// What the windows of one build counted, summed (`asym` the largest).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct J3Counts {
    pub(super) triplets: usize,
    pub(super) triplets_ordered: usize,
    pub(super) asym: f64,
    /// LR chunks of the pass that also summed the metric.
    pub(super) g_chunks: usize,
}

impl J3Source {
    /// The build's stage over the aux functions `win`.
    fn stage(&self, win: &AuxWindow) -> Result<Stage<'_>, FerricError> {
        let bases = (&self.obs, &self.aux);
        let mut st = Stage::new(
            &self.cell,
            bases,
            "RsGdf",
            self.omega,
            self.thresh,
            self.sr_screen,
        )?;
        st.win = win.clone();
        Ok(st)
    }

    /// The LR terms added to `j2` and `j3` (either may be left out), with the
    /// stage timings; returns the chunk count.
    fn add_lr(
        &self,
        st: &Stage<'_>,
        j2: Option<&mut Array2<f64>>,
        j3: Option<&mut Array2<f64>>,
        timings: &mut PbcTimings,
    ) -> Result<usize, FerricError> {
        let clock = StageClock::start();
        let mut sub = PbcTimings::default();
        let (chunks, sink_wall, sink_cpu) = split::lr_accumulate(
            st,
            self.plan.as_ref(),
            &self.gv,
            j2,
            j3,
            self.chunk_budget,
            LrKernel::Production,
            &mut sub,
        )?;
        let (wall, cpu) = clock.elapsed();
        timings.add(
            "rsgdf LR pair FT",
            (wall - sink_wall).max(0.0),
            match (cpu, sink_cpu) {
                (Some(a), Some(b)) => Some((a - b).max(0.0)),
                (a, None) => a,
                (None, Some(_)) => None,
            },
            1,
        );
        timings.add(
            "rsgdf LR aux FT + GEMM",
            sink_wall,
            sink_cpu.or(cpu.map(|_| 0.0)),
            chunks as u64,
        );
        // Breakdown of the two LR stages (sub-stages, not leaves) + counters.
        timings.absorb(&sub);
        Ok(chunks)
    }

    /// The LR terms of the metric alone, bit for bit those
    /// [`J3Source::window`] adds; returns the chunk count.
    pub(super) fn metric_lr(
        &self,
        j2: &mut Array2<f64>,
        timings: &mut PbcTimings,
    ) -> Result<usize, FerricError> {
        let st = self.stage(&AuxWindow::whole(&self.aux))?;
        self.add_lr(&st, Some(j2), None, timings)
    }

    /// `J3` over the aux functions `win`, `(nao², win)`: SR, LR and G = 0
    /// terms, symmetrised. With `j2`, the LR pass sums the metric's terms too.
    pub(super) fn window(
        &self,
        win: &AuxWindow,
        j2: Option<&mut Array2<f64>>,
        counts: &mut J3Counts,
        timings: &mut PbcTimings,
    ) -> Result<Array2<f64>, FerricError> {
        let st = self.stage(win)?;
        let clock = StageClock::start();
        let one = st.sr_scratch_bytes_per_task(SrBinning::GAMMA);
        let width = WorkerWidth::beside(one, 0, self.sr_spare);
        let (mut j3, n, n_ordered) = width.install(SR_WALKS, || {
            gamma_sr_three_index(
                self.pair_sym,
                &st,
                self.plan.as_ref(),
                self.rotation.as_ref(),
                self.range_split,
                &self.images,
            )
        })??;
        timings.stop("rsgdf SR 3-centre", &clock);
        counts.triplets += n;
        counts.triplets_ordered += n_ordered;
        let with_metric = j2.is_some();
        let chunks = self.add_lr(&st, j2, Some(&mut j3), timings)?;
        if with_metric {
            counts.g_chunks = chunks;
        }
        let clock = StageClock::start();
        self.g0.subtract_three(&mut j3, win);
        counts.asym = counts.asym.max(symmetrize_pairs(&mut j3, st.obs.nbasis()));
        timings.stop("rsgdf G=0 + symmetrise", &clock);
        Ok(j3)
    }
}

// ---------------------------------------------------------------------------
// The plan
// ---------------------------------------------------------------------------

/// The shapes a [`FitPlan`] is a function of, beside the budget.
pub(super) struct FitShape<'s> {
    pub(super) n: usize,
    pub(super) naux: usize,
    /// Column blocks of `J3` over the whole aux basis.
    pub(super) blocks: &'s [AuxWindow],
    /// Rows of the range split's `(ss | X_c)` accumulator (0: none).
    pub(super) smooth_pairs: usize,
    /// Whether the LR sink holds the split's extra aux rows.
    pub(super) moved_aux: bool,
    pub(super) lmax: usize,
    /// Functions of the widest orbital shell.
    pub(super) nfun_max: usize,
    /// Bytes of one short-range metric task.
    pub(super) metric_task: usize,
}

impl<'s> FitShape<'s> {
    /// The shape of a build on the stage `st` under `plan`.
    pub(super) fn new(st: &Stage<'_>, plan: Option<&SplitPlan>, blocks: &'s [AuxWindow]) -> Self {
        let widest = |sh: &[super::GShell]| sh.iter().map(|s| s.nfun).max().unwrap_or(0);
        let nq = widest(&st.aux_sh);
        Self {
            n: st.obs.nbasis(),
            naux: st.aux.nbasis(),
            blocks,
            smooth_pairs: plan.map_or(0, SplitPlan::smooth_pairs),
            moved_aux: plan.is_some_and(SplitPlan::moves_aux),
            lmax: basis_lmax(st.obs),
            nfun_max: widest(&st.obs_sh),
            metric_task: bytes_of((nq * nq) as u64, 8),
        }
    }

    /// Bytes of `rows` rows of `B`.
    fn b_bytes(&self, rows: usize) -> usize {
        bytes_of((rows as u64).saturating_mul((self.n * self.n) as u64), 8)
    }

    /// Bytes a `J3` window of `w` aux functions holds: itself and the split's
    /// accumulator over it.
    fn j3_bytes(&self, w: usize) -> usize {
        let rows = (self.n * self.n).saturating_add(self.smooth_pairs);
        bytes_of((w as u64).saturating_mul(rows as u64), 8)
    }

    /// Bytes of one short-range task beside a window of `w` functions.
    fn sr_task(&self, w: usize) -> usize {
        let nf = (self.nfun_max * self.nfun_max) as u64;
        bytes_of(nf.saturating_mul(w as u64), 8).max(self.metric_task)
    }

    /// Bytes per G vector of an LR chunk.
    fn per_g(&self) -> usize {
        let extra = if self.moved_aux {
            split::moved_aux_extra_bytes_per_g(self.n, self.naux)
        } else {
            lr_extra_bytes_per_g(self.n, self.naux)
        };
        pair_ft_bytes_per_g(self.n, self.lmax).saturating_add(extra)
    }

    /// Functions of the widest column block.
    fn widest_block(&self) -> usize {
        self.blocks.iter().map(AuxWindow::len).max().unwrap_or(0)
    }

    /// Rows of the narrowest panel.
    fn unit_rows(&self) -> usize {
        (TILE_GROUPS * group_rows(self.naux)).min(self.naux)
    }

    /// The least a window of `w` functions runs in.
    fn window_floor(&self, w: usize) -> usize {
        self.j3_bytes(w)
            .saturating_add(self.per_g().max(self.sr_task(w)))
    }

    /// Bytes of one LR chunk beside `B` and all of `J3` in `left` bytes: the
    /// largest chunk, or what is left.
    fn chunk_beside_all(&self, left: usize) -> usize {
        let whole = self
            .b_bytes(self.naux)
            .saturating_add(self.j3_bytes(self.naux));
        lr_chunk_budget_for(left.saturating_sub(whole), self.per_g())
    }

    /// Bytes of one LR chunk with `left` bytes for the whole fit. Not a
    /// function of the tier: the chunk groups the G sum, so it sets bits.
    ///
    /// * `B` and all of `J3` fit beside a chunk of [`LR_GEMM_MIN_K`] vectors:
    ///   [`lr_chunk_budget_for`] what is left.
    /// * `B` and one block of `J3` do: [`LR_GEMM_MIN_K`] vectors.
    /// * Else as many as fit beside two panels, or one when that is all there
    ///   is room for.
    fn chunk_budget(&self, left: usize) -> usize {
        let (per_g, b) = (self.per_g(), self.b_bytes(self.naux));
        let min_k = per_g.saturating_mul(LR_GEMM_MIN_K);
        let block = self.j3_bytes(self.widest_block());
        let beside = |held: usize| left.saturating_sub(held);
        let all = self.chunk_beside_all(left);
        if all >= min_k.min(b).max(per_g) {
            return all;
        }
        if beside(b.saturating_add(block)) >= min_k {
            return min_k;
        }
        let panel = self.b_bytes(self.unit_rows());
        let two = beside(panel.saturating_mul(2).min(b).saturating_add(block));
        let room = if two >= per_g {
            two
        } else {
            beside(panel.saturating_add(block))
        };
        room.min(min_k)
    }
}

/// How one build spends its budget.
#[derive(Debug, Clone)]
pub(super) struct FitPlan {
    /// Bytes of one LR chunk ([`FitShape::chunk_budget`]).
    pub(super) chunk_budget: usize,
    /// Where `B` goes.
    pub(super) tier: Tier,
    /// Steps of [`TILE_GROUPS`] exchange groups in a panel off memory.
    steps: usize,
    /// Bytes charged for `B`.
    charged: usize,
    /// The windows `J3` is built in, covering the aux basis in order.
    pub(super) windows: Vec<AuxWindow>,
    /// Bytes left for the short-range tasks beside `B` and the widest window.
    pub(super) sr_spare: usize,
}

impl FitPlan {
    /// The plan of a build whose `B` (`movable`) goes where the storage policy
    /// and what `ledger` has left put it, reserving `B` at its tier and the
    /// widest `J3` window. A build that is not movable (the forces' and the
    /// domain fits' parts hold all of `J3`) keeps `B` in memory and has one
    /// window.
    ///
    /// # Errors
    ///
    /// Not even one panel of `B` fits beside one column block of `J3` and one
    /// G vector.
    pub(super) fn new(
        shape: &FitShape<'_>,
        movable: bool,
        ledger: &mut Ledger,
    ) -> Result<Self, FerricError> {
        let (n, naux) = (shape.n, shape.naux);
        let unit = shape.unit_rows();
        let block = shape.widest_block();
        if movable {
            ledger.check(
                &format!(
                    "RsGdf 3-index fit: a panel of B ({unit} rows) + a block of J3 ({block} aux \
                     functions) + one G vector (naux = {naux}, nao = {n})"
                ),
                shape
                    .b_bytes(unit)
                    .saturating_add(shape.window_floor(block)),
            )?;
        } else {
            ledger.check(
                &format!(
                    "RsGdf 3-index J3 + B in memory + one G vector (naux = {naux}, nao = {n})"
                ),
                shape.b_bytes(naux).saturating_add(shape.window_floor(naux)),
            )?;
        }
        let left = ledger.remaining();
        let chunk_budget = if movable {
            shape.chunk_budget(left)
        } else {
            shape.chunk_beside_all(left)
        };
        let transient = |w: usize| chunk_budget.max(shape.sr_task(w));
        let (tier, steps, charged) = if movable {
            let spare = left.saturating_sub(shape.j3_bytes(block).saturating_add(transient(block)));
            // Two panels on disk leave half of the rest to wider J3 windows.
            let steps = widest_fitting(EXCHANGE_AUX_GROUPS / TILE_GROUPS / 2, |u| {
                shape.b_bytes(u * unit) <= spare / 4
            });
            let want = StoreWant::new(B_LABEL, naux, n * n, steps * unit).recomputable();
            let mut plan = MemoryPlan::with_budget_bytes(left, "the periodic RS-GDF fit");
            for (what, bytes, life) in [
                ("one J3 block", shape.j3_bytes(block), Lifetime::Resident),
                ("one LR chunk", chunk_budget, Lifetime::Transient),
                ("one SR task", shape.sr_task(block), Lifetime::Transient),
            ] {
                plan.reserve_sized(what, bytes, 1, life, 1);
            }
            let tier = decide_all(&mut plan, std::slice::from_ref(&want))?[0].tier;
            (tier, steps, bytes_of(want.charged_elems(tier) as u64, 8))
        } else {
            memory_only_notice(
                "B of a periodic RS-GDF force or domain fit",
                shape.b_bytes(naux),
            )?;
            (Tier::Memory, 1, shape.b_bytes(naux))
        };
        let widest = if movable {
            let fits = |w: usize| {
                let window = shape.j3_bytes(w).saturating_add(transient(w));
                charged.saturating_add(window) <= left
            };
            widest_fitting(naux, fits).max(block)
        } else {
            naux
        };
        let windows = cut_windows(shape.blocks, widest);
        let held = windows.iter().map(AuxWindow::len).max().unwrap_or(0);
        ledger.reserve(
            &format!("{B_LABEL} at its tier (naux = {naux}, nao = {n})"),
            charged,
        )?;
        ledger.reserve(
            &format!("RsGdf J3 window ({held} of {naux} aux functions, nao = {n})"),
            shape.j3_bytes(held),
        )?;
        Ok(Self {
            chunk_budget,
            tier,
            steps,
            charged,
            windows,
            sr_spare: ledger.remaining(),
        })
    }

    /// The residency of the `nkeep` rows the metric kept. Their exchange groups
    /// are no larger than the plan's, so neither are the panels.
    fn kept(&self, nkeep: usize) -> Residency {
        let panel_rows = match self.tier {
            Tier::Memory => nkeep,
            _ => self.steps * TILE_GROUPS * group_rows(nkeep),
        };
        Residency {
            tier: self.tier,
            panel_rows: panel_rows.clamp(1, nkeep.max(1)),
        }
    }

    /// The line the run's record keeps of where `B` went.
    pub(super) fn describe(&self, nkeep: usize) -> String {
        let r = self.kept(nkeep).panel_rows;
        match self.tier {
            Tier::Memory => "fitted B in memory".into(),
            Tier::Disk => format!("fitted B on scratch disk in panels of {r} rows"),
            Tier::Recompute => format!("fitted B recomputed in panels of {r} rows"),
        }
    }
}

/// Runs of `blocks` of at most `widest` functions (at least one block each).
fn cut_windows(blocks: &[AuxWindow], widest: usize) -> Vec<AuxWindow> {
    let mut out: Vec<AuxWindow> = Vec::new();
    for b in blocks {
        match out.last_mut() {
            Some(w) if w.len() + b.len() <= widest => *w = AuxWindow::join(w, b),
            _ => out.push(b.clone()),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// B
// ---------------------------------------------------------------------------

/// `B[k0.., μν] += Σ_{P in win} W[P, k] J3[μν, P]` for the rows of `b`, `j3`
/// holding the columns `win`, one GEMM per tile of `tile_rows` rows and
/// [`TILE_COLS`] columns and per column block `cols` of `j3` (module doc).
fn accumulate_b(
    b: ArrayViewMut2<'_, f64>,
    k0: usize,
    w: &Array2<f64>,
    (j3, win): (&Array2<f64>, &AuxWindow),
    cols: &[Range<usize>],
    tile_rows: usize,
) {
    let mut tiles: Vec<(usize, usize, ArrayViewMut2<'_, f64>)> = Vec::new();
    let mut rest = b;
    let mut k = k0;
    while rest.nrows() > 0 {
        let (mut row, below) = {
            let at = tile_rows.min(rest.nrows());
            rest.split_at(Axis(0), at)
        };
        let rows = row.nrows();
        let mut c = 0;
        while row.ncols() > 0 {
            let at = TILE_COLS.min(row.ncols());
            let (tile, right) = row.split_at(Axis(1), at);
            tiles.push((k, c, tile));
            c += at;
            row = right;
        }
        k += rows;
        rest = below;
    }
    tiles.into_par_iter().for_each(|(k, c, mut tile)| {
        let (m, n) = tile.dim();
        for q in cols {
            let p = win.f.start + q.start..win.f.start + q.end;
            let wk = w.slice(s![p, k..k + m]);
            let j = j3.slice(s![c..c + n, q.clone()]);
            general_mat_mul(1.0, &wk.t(), &j.t(), 1.0, &mut tile);
        }
    });
}

/// What makes the panels of a `B` that is not stored.
pub(super) struct RecomputedB {
    source: J3Source,
    /// `W`, `(naux, naux_kept)`.
    w: Arc<Array2<f64>>,
    windows: Vec<AuxWindow>,
    /// The column blocks of each window.
    cols: Vec<Vec<Range<usize>>>,
    residency: Residency,
    /// Bytes of a panel and of what makes it.
    held: usize,
}

impl RecomputedB {
    /// Fills the rows of `panel` from `r0` on: every `J3` window once.
    fn produce(&self, r0: usize, mut panel: ArrayViewMut2<'_, f64>) -> Result<(), FerricError> {
        let mut unread = (J3Counts::default(), PbcTimings::default());
        let tile = TILE_GROUPS * group_rows(self.w.ncols());
        for (win, cols) in self.windows.iter().zip(&self.cols) {
            let j3 = self
                .source
                .window(win, None, &mut unread.0, &mut unread.1)?;
            accumulate_b(panel.view_mut(), r0, &self.w, (&j3, win), cols, tile);
        }
        Ok(())
    }
}

/// The fitted `(naux_kept, nao²)` tensor at its tier. Cheap to clone.
#[derive(Clone)]
pub(super) enum FittedB {
    Stored(Arc<PanelStore>),
    Recomputed(Arc<RecomputedB>),
}

impl std::fmt::Debug for FittedB {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FittedB")
            .field("dim", &self.dim())
            .field("tier", &self.tier())
            .finish()
    }
}

/// The metric's map onto the kept rows and what the first LR pass left.
pub(super) struct FirstPass {
    /// `W`, `(naux, naux_kept)`.
    pub(super) w: Arc<Array2<f64>>,
    /// `J3` over the plan's first window, when that pass made it.
    pub(super) j3: Option<Array2<f64>>,
}

impl FittedB {
    /// `B` where `plan` puts it. `first` may bring the first window of `J3`;
    /// the others are built here (a stored `B`) or whenever a panel is read (a
    /// recomputed one). Returns the `J3` of a plan with one window beside it.
    pub(super) fn build(
        source: J3Source,
        plan: &FitPlan,
        first: FirstPass,
        counts: &mut J3Counts,
        timings: &mut PbcTimings,
    ) -> Result<(Self, Option<Array2<f64>>), FerricError> {
        let FirstPass { w, mut j3 } = first;
        let nkeep = w.ncols();
        let n2 = source.obs.nbasis() * source.obs.nbasis();
        let residency = plan.kept(nkeep);
        let aux_sh = source.stage(&AuxWindow::whole(&source.aux))?.aux_sh;
        let windows = plan.windows.clone();
        let cols: Vec<Vec<Range<usize>>> = windows.iter().map(|x| x.block_cols(&aux_sh)).collect();
        if residency.tier == Tier::Recompute {
            let made = RecomputedB {
                source,
                w,
                windows,
                cols,
                residency,
                held: plan.charged,
            };
            return Ok((Self::Recomputed(Arc::new(made)), None));
        }
        let tile = TILE_GROUPS * group_rows(nkeep);
        let mut store = PanelStore::new(nkeep, n2, B_LABEL, &residency)?;
        for (i, (win, cols)) in windows.iter().zip(&cols).enumerate() {
            let window = match j3.take().filter(|_| i == 0) {
                Some(j3) => j3,
                None => source.window(win, None, counts, timings)?,
            };
            let clock = StageClock::start();
            let mut add = |r0: usize, b: ArrayViewMut2<'_, f64>| -> Result<(), FerricError> {
                accumulate_b(b, r0, &w, (&window, win), cols, tile);
                Ok(())
            };
            if i == 0 && residency.tier == Tier::Disk {
                store.fill_panels(|r0, mut b| {
                    b.fill(0.0);
                    add(r0, b)
                })?;
            } else {
                store.for_each_panel_mut(&mut add)?;
            }
            timings.stop("rsgdf B = (J3 W)^T", &clock);
            if windows.len() == 1 {
                j3 = Some(window);
                break;
            }
        }
        store.finish_writes()?;
        Ok((Self::Stored(Arc::new(store)), j3))
    }

    /// `(naux_kept, nao²)`.
    pub(super) fn dim(&self) -> (usize, usize) {
        match self {
            Self::Stored(s) => (s.rows(), s.cols()),
            Self::Recomputed(r) => {
                let n = r.source.obs.nbasis();
                (r.w.ncols(), n * n)
            }
        }
    }

    /// Where it lives.
    pub(super) fn tier(&self) -> Tier {
        match self {
            Self::Stored(s) => s.tier(),
            Self::Recomputed(_) => Tier::Recompute,
        }
    }

    /// Bytes held in memory while it is read: all of it, two panels on disk, or
    /// the panel a recomputed one makes (what makes it is freed by then).
    pub(super) fn held_bytes(&self) -> usize {
        let (rows, cols) = self.dim();
        match self {
            Self::Stored(s) => {
                let want = StoreWant::new(B_LABEL, rows, cols, s.panel_rows());
                bytes_of(want.charged_elems(s.tier()) as u64, 8)
            }
            Self::Recomputed(r) => r.held,
        }
    }

    /// Read through the panel interface.
    fn panels(&self) -> Result<Panels<'_>, FerricError> {
        match self {
            Self::Stored(s) => Ok(Panels::view(s)),
            Self::Recomputed(r) => {
                let (rows, cols) = self.dim();
                Panels::build(rows, cols, B_LABEL, &r.residency, move |r0, p| {
                    r.produce(r0, p)
                })
            }
        }
    }

    /// The whole tensor: borrowed in memory, gathered from the other tiers.
    pub(super) fn dense(&self) -> Result<CowArray<'_, f64, Ix2>, FerricError> {
        if let Self::Stored(s) = self {
            if let Some(b) = s.as_memory() {
                return Ok(b.into());
            }
        }
        let mut out = Array2::<f64>::zeros(self.dim());
        self.panels()?.for_each_panel(|r0, p| {
            out.slice_mut(s![r0..r0 + p.nrows(), ..]).assign(&p);
            Ok(())
        })?;
        Ok(out.into())
    }

    /// `consume(g, task(B_g))` for every exchange group `g`
    /// ([`super::exchange_aux_groups`]) in ascending order, `B_g` its rows.
    /// The tasks of one panel run in parallel, as many at once as `spare` bytes
    /// hold at `task_bytes` each (at least one), so the width moves no bit.
    pub(super) fn for_groups<T: Send>(
        &self,
        (task_bytes, spare): (usize, usize),
        task: impl Fn(ArrayView2<'_, f64>) -> Result<T, FerricError> + Sync + Send,
        mut consume: impl FnMut(Range<usize>, T),
    ) -> Result<(), FerricError> {
        let groups = exchange_aux_groups(self.dim().0);
        let width = WorkerWidth::beside(task_bytes, 0, spare);
        self.panels()?.for_each_panel(|r0, p| {
            let r1 = r0 + p.nrows();
            let here: Vec<&Range<usize>> = groups
                .iter()
                .filter(|g| r0 <= g.start && g.end <= r1)
                .collect();
            let covered: usize = here.iter().map(|g| g.len()).sum();
            if covered != p.nrows() {
                return Err(FerricError::General(format!(
                    "{B_LABEL}: panel {r0}..{r1} is not whole exchange groups"
                )));
            }
            try_ordered_waves(
                here.len(),
                width.held_wave("periodic RS-GDF aux groups", here.len()),
                || (),
                |_, i| task(p.slice(s![here[i].start - r0..here[i].end - r0, ..])),
                |i, t| consume(here[i].clone(), t),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hcore::G_CHUNK_BYTES;

    fn blocks(widths: &[usize]) -> Vec<AuxWindow> {
        let mut at = 0;
        let cut = |(i, &w): (usize, &usize)| {
            at += w;
            AuxWindow {
                sh: i..i + 1,
                f: at - w..at,
            }
        };
        widths.iter().enumerate().map(cut).collect()
    }

    fn shape(blocks: &[AuxWindow], n: usize) -> FitShape<'_> {
        FitShape {
            n,
            naux: blocks.last().map_or(0, |b| b.f.end),
            blocks,
            smooth_pairs: 0,
            moved_aux: false,
            lmax: 2,
            nfun_max: 5,
            metric_task: 8 * 81,
        }
    }

    /// Every budget from the floor up gives a plan whose parts add up to no
    /// more than it, whose windows cover the aux basis, and whose chunk holds
    /// one G vector; the chunk is the same whatever the tier.
    #[test]
    fn every_admitted_budget_holds_what_the_plan_spends() {
        let blocks = blocks(&[128, 120, 128, 40]);
        let shape = shape(&blocks, 30);
        let floor = shape.b_bytes(shape.unit_rows()) + shape.window_floor(shape.widest_block());
        assert!(FitPlan::new(&shape, true, &mut Ledger::new(floor - 1)).is_err());
        let old = 3 * shape.b_bytes(shape.naux) + shape.per_g();
        assert!(floor < old, "the least budget rose: {floor} from {old}");
        for budget in [
            floor,
            floor + 1,
            2 * floor,
            3 * floor,
            old,
            4 * old,
            1 << 30,
        ] {
            let mut ledger = Ledger::new(budget);
            let p = FitPlan::new(&shape, true, &mut ledger).unwrap();
            assert!(p.chunk_budget >= shape.per_g(), "{budget}: {p:?}");
            let widest = p.windows.iter().map(AuxWindow::len).max().unwrap();
            let used = p.charged + shape.j3_bytes(widest) + p.chunk_budget;
            assert!(used <= budget, "{budget}: {used} used by {p:?}");
            assert!(p.sr_spare >= shape.sr_task(widest), "{budget}: {p:?}");
            let ends: Vec<usize> = p.windows.iter().map(|w| w.f.end).collect();
            assert_eq!(ends.last(), Some(&shape.naux));
            for (w, start) in p.windows.iter().zip(std::iter::once(&0).chain(&ends)) {
                assert_eq!(w.f.start, *start);
            }
        }
        // With room for everything: memory, one window, the largest chunk.
        let p = FitPlan::new(&shape, true, &mut Ledger::new(1 << 30)).unwrap();
        assert_eq!(p.windows.len(), 1);
        assert_eq!(p.chunk_budget, G_CHUNK_BYTES);
    }

    /// `B` has the same bits however `J3` is cut into windows of whole blocks
    /// and `B` into panels of whole tiles.
    #[test]
    fn windows_and_panels_move_no_bit() {
        let blocks = blocks(&[9, 11, 10]);
        let (n2, naux, nkeep, tile) = (600, 30, 28, 8);
        let f = |i: usize, j: usize, s: f64| ((i * 7 + 3 * j) as f64 * s).sin();
        let j3 = Array2::from_shape_fn((n2, naux), |(i, j)| f(i, j, 0.31));
        let w = Array2::from_shape_fn((naux, nkeep), |(i, j)| f(i, j, 0.17));
        let build = |widest: usize, panel: usize| {
            let mut b = Array2::<f64>::zeros((nkeep, n2));
            for win in cut_windows(&blocks, widest) {
                let part = j3.slice(s![.., win.f.clone()]).to_owned();
                let inside = blocks.iter().filter(|x| win.sh.contains(&x.sh.start));
                let cols: Vec<Range<usize>> = inside
                    .map(|x| x.f.start - win.f.start..x.f.end - win.f.start)
                    .collect();
                for (i, p) in b.axis_chunks_iter_mut(Axis(0), panel).enumerate() {
                    accumulate_b(p, i * panel, &w, (&part, &win), &cols, tile);
                }
            }
            b
        };
        let want = build(naux, nkeep);
        assert!(want.iter().any(|x| x.abs() > 0.1));
        for (widest, panel) in [(1, nkeep), (21, tile), (naux, 2 * tile)] {
            let got = build(widest, panel);
            let same = |(a, b): (&f64, &f64)| a.to_bits() == b.to_bits();
            assert!(want.iter().zip(&got).all(same), "{widest}, {panel}");
        }
        let exact = j3.dot(&w);
        for ((k, mn), x) in want.indexed_iter() {
            assert!((x - exact[(mn, k)]).abs() < 1e-12);
        }
    }
}
