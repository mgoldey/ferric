//! Stage 3 of the integral-direct assembly: the strips of the occupieds and,
//! for the occupied gate of a smooth cutoff, of the DRESSED occupieds
//!
//! `φ'_i = Σ_{k ≠ i} F_ik φ_k`,  `(P|i'a) = Σ_{k ≠ i} F_ik (P|ka)`,
//!
//! which are orbitals like the others: one more coefficient column each, with
//! the aux and virtual domains of occupied `i`. So the batched, the aux-major and
//! the rank-owned pass build their strips without knowing of them. The strip of
//! `i'` has index `no + i`.
//!
//! The dressed strips take as much memory as the plain ones. When both fit, one
//! pass builds both. Otherwise a pass of its own builds the dressed ones, after
//! the plain ones went to scratch disk, and they follow them there: no pass then
//! holds more than the plain strips. The two ways give the same strips to
//! rounding (the integrals are evaluated once more, not differently).
//!
//! Under `storage = "memory"`, or when the scratch disk has no room or fails, both
//! kinds stay in memory. A run without the dressed strips fitted, so this one is
//! not refused for them: what they need above the budget is allowed ([`Over`]),
//! and [`assemble_gated`] prints and records it.
//!
//! Where the strips are changes no width and no group: whether the dressed ones
//! are charged follows from the shapes and the budget ([`Built::charged`]).
use super::*;
use ferric_tensors::store::{move_notice, scratch, RaggedStore, StoragePolicy, Tier};
use std::ops::Range;

/// Why the dressed strips are in memory although the budget does not hold them.
/// The numbers pass between the ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Over {
    /// `[memory] storage` keeps them there.
    Named = 1,
    /// The scratch directory has no room for them.
    NoRoom = 2,
    /// The scratch disk failed.
    Failed = 3,
}

impl Over {
    /// The variant of number `x`.
    pub(super) fn of(x: usize) -> Option<Self> {
        let all = [Self::Named, Self::NoRoom, Self::Failed];
        all.into_iter().find(|&o| o as usize == x)
    }

    pub(super) fn why(self) -> &'static str {
        match self {
            Self::Named => "[memory] storage = \"memory\" keeps them there",
            Self::NoRoom => "the scratch directory has no room for them",
            Self::Failed => "the scratch disk failed",
        }
    }
}

/// Where strips go: to scratch disk, or in memory, where they are over the budget
/// for the reason given if it does not hold them.
type Place = Result<(), Over>;

/// The strips of one assembly.
pub(super) struct Built {
    /// The plain ones, then the dressed ones if they were asked for.
    pub(super) strips: Vec<Strip>,
    /// What a decision counts the dressed ones at: all their bytes where the budget
    /// holds them beside everything of stage 5, wherever they are, and nothing where
    /// it does not. They are then on scratch disk, or [`Over`].
    pub(super) charged: usize,
    pub(super) over: Option<Over>,
}

/// The orbitals one pass builds the strips of.
struct StripOrbitals {
    /// The occupied whose domains each orbital has.
    of: Vec<usize>,
    /// Their coefficients, one column each.
    c: Array2<f64>,
    /// The AO shells they are read on.
    supp: Vec<Vec<usize>>,
}

/// What every pass of one assembly reads.
pub(super) struct StripPasses<'a> {
    pub(super) op: Operator,
    pub(super) obs: &'a PreparedBasis,
    pub(super) dfbs: &'a PreparedBasis,
    pub(super) spaces: &'a LocalizedSpaces,
    pub(super) dcfg: &'a DirectConfig,
    pub(super) maps: &'a LocalityMaps,
    pub(super) qpair: Option<&'a (Array2<f64>, Vec<f64>)>,
    /// The budget of the solve gate, which refuses a run that needs more (`None`:
    /// ungated).
    pub(super) gate: Option<usize>,
    /// The memory budget, which decides how the dressed strips are built and where
    /// they go. It refuses no run without a gate.
    pub(super) budget: usize,
}

impl RankStripe {
    /// This stripe for orbitals with the domains of the occupieds `of`.
    fn on_orbitals(&self, of: &[usize]) -> Self {
        let pick = |p: &Vec<Vec<usize>>| of.iter().map(|&i| p[i].clone()).collect();
        Self {
            ctx: self.ctx,
            mine: self.mine.clone(),
            needed: of.iter().map(|&i| self.needed[i]).collect(),
            partners_all: self.partners_all.iter().map(pick).collect(),
        }
    }
}

impl StripPasses<'_> {
    /// The plain orbitals of the occupieds `plain`, then the dressed ones of
    /// `dressed`.
    fn orbitals(&self, plain: Range<usize>, dressed: Range<usize>) -> StripOrbitals {
        let c_occ = &self.spaces.c_locc;
        let of: Vec<usize> = plain.clone().chain(dressed.clone()).collect();
        let mut c = Array2::<f64>::zeros((c_occ.nrows(), of.len()));
        for (x, i) in plain.clone().enumerate() {
            c.column_mut(x).assign(&c_occ.column(i));
        }
        for (x, i) in dressed.enumerate() {
            let mut col = c.column_mut(plain.len() + x);
            for k in (0..self.spaces.no).filter(|&k| k != i) {
                col.scaled_add(self.spaces.f_oo[(i, k)], &c_occ.column(k));
            }
        }
        let (c, supp) = without_tails(self.obs, &c, self.dcfg);
        let c = c.into_owned();
        StripOrbitals { of, c, supp }
    }

    /// Bytes of this rank's strips of `orb`.
    fn bytes(&self, orb: &StripOrbitals) -> usize {
        let (naux, nv) = (self.dfbs.nbasis(), self.spaces.nv);
        let one = |&i: &usize| self.maps.strip_bytes(i, self.dfbs.shell_dims(), (naux, nv));
        orb.of.iter().map(one).sum()
    }

    /// One evaluation of the integrals for the strips of `orb`. Under a budget
    /// the slab scratch gets what these strips and the `held` bytes of others leave.
    fn run(
        &self,
        orb: &StripOrbitals,
        held: usize,
        budget: Option<usize>,
        stats: &mut DirectStats,
    ) -> Result<Vec<Strip>, FerricError> {
        let (maps, dcfg) = (self.maps, self.dcfg);
        let left = |strips: usize| match budget {
            Some(b) => stage3_scratch(dcfg.scratch_budget_bytes, b, strips),
            None => dcfg.scratch_budget_bytes,
        };
        let scratch = left(self.bytes(orb) + held);
        // The strips' last bits follow the slab size, so a slab's share of the cap
        // is a function of the cap alone; the width caps the batches in flight.
        let slab_cap = batch_slab_cap(dcfg, scratch);
        let worker_budget = (slab_cap / SLAB_WORKERS).max(1);
        let slab_width = WorkerWidth::admit("lmp2_direct batch slabs", 0, worker_budget, slab_cap)?;
        let of = |sets: &[Vec<usize>]| -> Vec<Vec<usize>> {
            orb.of.iter().map(|&i| sets[i].clone()).collect()
        };
        let (aux_ext, virt_ext) = (of(&maps.aux_ext), of(&maps.virt_ext));
        let stripe = maps.stripe.as_ref().map(|s| s.on_orbitals(&orb.of));
        let bctx = BatchCtx {
            op: self.op,
            obs: self.obs,
            dfbs: self.dfbs,
            spaces: self.spaces,
            c_occ: &orb.c,
            c_virt: maps.c_virt.as_ref().unwrap_or(&self.spaces.c_vloc),
            aux_ext: &aux_ext,
            virt_ext: &virt_ext,
            occ_supp: &orb.supp,
            virt_supp: &maps.virt_supp,
            qpair: self.qpair,
            schwarz_skip: dcfg.skip_floor(),
            skip_window: dcfg.skip_window(),
            worker_budget,
            split_timers: dcfg.split_eri3_timers,
        };
        let batch_out: Vec<BatchOut> = match dcfg.eri3_pass {
            Eri3Pass::Batches => {
                // the batches of the occupieds, each with its orbitals
                let on = |is: &Vec<usize>| -> Vec<usize> {
                    let at = |i: usize| (0..orb.of.len()).filter(move |&x| orb.of[x] == i);
                    is.iter().flat_map(|&i| at(i)).collect()
                };
                let mut batches: Vec<Vec<usize>> = maps.batches.iter().map(|b| on(&b.1)).collect();
                batches.retain(|is| !is.is_empty());
                let wave = slab_width.wave_len("lmp2_direct batch slabs", batches.len());
                let mut out = Vec::with_capacity(batches.len());
                ordered_waves(
                    batches.len(),
                    wave,
                    |k| eval_batch(&bctx, &batches[k], fill_slab),
                    |_, b| out.push(b),
                );
                out
            }
            Eri3Pass::AuxMajor => match stripe.as_ref() {
                None => aux_major_pass(&bctx, scratch, stats),
                Some(s) => {
                    let limits = strip_owner::Stage3Budget {
                        scratch: left(held),
                        total: budget,
                    };
                    let doms = (maps.aux_dom.as_slice(), maps.virt_dom.as_slice());
                    strip_owner::owned_aux_major_pass(&bctx, s, doms, limits, stats)?
                }
            },
        };
        stats.n_strip_passes += 1;
        let needed = stripe.as_ref().map(|s| s.needed.as_slice());
        collect_strips(
            orb.of.len(),
            batch_out,
            dcfg.split_eri3_timers,
            needed,
            stats,
        )
    }

    /// The strips of every occupied, then with `dressed` those of the dressed
    /// occupieds, in memory or on scratch disk ([`strip_passes`](self)).
    pub(super) fn build(
        &self,
        dressed: bool,
        est: &DirectMemoryEstimate,
        stats: &mut DirectStats,
    ) -> Result<Built, FerricError> {
        let no = self.spaces.no;
        let built = if !dressed {
            let mut strips = Vec::with_capacity(no);
            self.in_pieces(false, (0, self.gate), stats, |run| strips.append(run))?;
            strip_shapes(&strips, self.maps.stripe.as_ref(), stats);
            store_strips(&mut strips, est, self.gate)?;
            Built {
                strips,
                charged: 0,
                over: None,
            }
        } else if let Some(mut strips) = self.both_at_once(est, stats)? {
            strip_shapes(&strips[..no], self.maps.stripe.as_ref(), stats);
            let (fits, to) = self.place(&strips[..no], est)?;
            let to = to.and_then(|()| to_disk(&mut strips));
            Built {
                charged: if fits { bytes_of(&strips[no..]) } else { 0 },
                over: to.err().filter(|_| !fits),
                strips,
            }
        } else {
            self.one_after_the_other(est, stats)?
        };
        stats.strips_on_disk = built.strips.iter().any(|st| st.disk.is_some());
        Ok(built)
    }

    /// [`place`] for plain strips and as many dressed ones, with the same outcome on
    /// every rank if it fails on one.
    fn place(
        &self,
        plain: &[Strip],
        est: &DirectMemoryEstimate,
    ) -> Result<(bool, Place), FerricError> {
        let lens: Vec<usize> = plain.iter().map(Strip::len).collect();
        let placed = place(&[lens.as_slice(), &lens].concat(), est, self.budget);
        agree_on_stripe(self.dcfg, "the store of the strips", placed)
    }

    /// Both kinds of strips from one pass, or `None` when some rank cannot hold
    /// them: the slab scratch must keep its configured size, or half of what the
    /// plain strips would leave it.
    fn both_at_once(
        &self,
        est: &DirectMemoryEstimate,
        stats: &mut DirectStats,
    ) -> Result<Option<Vec<Strip>>, FerricError> {
        let b = self.budget;
        let scratch = b.saturating_sub(est.strips_bytes) / 2;
        let fits = (2 * est.strips_bytes + est.metric_bytes)
            .saturating_add(scratch.min(self.dcfg.scratch_budget_bytes))
            <= b;
        let agreed = match &self.maps.stripe {
            Some(s) => s.ctx.all_true(fits, "LMP2 strips: both kinds fit"),
            None => fits,
        };
        if !agreed {
            return Ok(None);
        }
        let no = self.spaces.no;
        match self.run(&self.orbitals(0..no, 0..no), 0, Some(b), stats) {
            Ok(strips) => Ok(Some(strips)),
            // the strip owners' refusal: voted, before any integral
            Err(FerricError::MemoryExhausted(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// The plain or the dressed strips in as few passes as the budget admits (the
    /// strip owners refuse a pass that is too large, on every rank alike), each
    /// given to `take`. `held` bytes of other strips are in memory beside them.
    /// Without a gate, a pass for one occupied that is refused runs without the
    /// budget.
    fn in_pieces(
        &self,
        dressed: bool,
        (held, mut budget): (usize, Option<usize>),
        stats: &mut DirectStats,
        mut take: impl FnMut(&mut Vec<Strip>),
    ) -> Result<(), FerricError> {
        let no = self.spaces.no;
        let (mut start, mut n) = (0, no);
        while start < no {
            let end = (start + n).min(no);
            let orb = match dressed {
                true => self.orbitals(0..0, start..end),
                false => self.orbitals(start..end, 0..0),
            };
            match self.run(&orb, held, budget, stats) {
                Ok(mut run) => take(&mut run),
                Err(FerricError::MemoryExhausted(_)) if end - start > 1 => {
                    n = (end - start).div_ceil(2);
                    continue;
                }
                Err(FerricError::MemoryExhausted(_)) if self.gate.is_none() && budget.is_some() => {
                    budget = None;
                    continue;
                }
                Err(e) => return Err(e),
            }
            start = end;
        }
        Ok(())
    }

    /// The plain strips, moved to scratch disk where they may go there, then the
    /// dressed ones. Prints that the integrals are evaluated twice.
    fn one_after_the_other(
        &self,
        est: &DirectMemoryEstimate,
        stats: &mut DirectStats,
    ) -> Result<Built, FerricError> {
        let no = self.spaces.no;
        if self.dcfg.mpi.is_none_or(|c| c.rank == 0) {
            eprintln!(
                "lmp2_direct: the memory budget does not hold the strips of the occupied gate \
                 beside the plain ones; they are built in a second pass over the integrals \
                 (same energy to rounding)"
            );
        }
        let budget = Some(self.budget);
        let mut strips = Vec::with_capacity(2 * no);
        self.in_pieces(false, (0, budget), stats, |run| strips.append(run))?;
        strip_shapes(&strips, self.maps.stripe.as_ref(), stats);
        let (fits, to) = self.place(&strips, est)?;
        let mut to = to.and_then(|()| to_disk(&mut strips));
        // The slabs of this pass get what the plain strips leave where the budget
        // holds both kinds, else what the dressed ones alone leave: by the budget,
        // not by where the plain ones are.
        let held = if fits { bytes_of(&strips) } else { 0 };
        self.in_pieces(true, (held, budget), stats, |run| {
            to = to.and_then(|()| to_disk(run));
            strips.append(run);
        })?;
        Ok(Built {
            charged: if fits { bytes_of(&strips[no..]) } else { 0 },
            over: to.err().filter(|_| !fits),
            strips,
        })
    }
}

/// Bytes of the values of `strips`, wherever they are.
fn bytes_of(strips: &[Strip]) -> usize {
    8 * strips.iter().map(Strip::len).sum::<usize>()
}

/// The plain and dressed strips in their messages.
const STRIPS: &str = "lmp2_direct per-occupied RI strips with those of the occupied gate";

/// Move the values of `strips` to a scratch file of their own. When the disk
/// fails, which is printed, they are in memory as before.
pub(super) fn to_disk(strips: &mut [Strip]) -> Place {
    let write = |strips: &[Strip]| {
        let lens: Vec<usize> = strips.iter().map(Strip::len).collect();
        let what = "lmp2_direct per-occupied RI strips";
        let mut store = RaggedStore::new(&lens, 1, what, Tier::Disk)?;
        for (k, st) in strips.iter().enumerate() {
            let b = st.b.as_standard_layout();
            store.write_row(k, b.as_slice().expect("standard layout"))?;
        }
        store.finish_writes()?;
        Ok::<_, FerricError>(std::sync::Arc::new(store))
    };
    let store = write(strips).map_err(|e| {
        eprintln!(
            "ferric WARNING: {:.3} GB of lmp2_direct strips go on in memory, with the same bits, \
             because the scratch disk failed: {e}",
            bytes_of(strips) as f64 / 1e9
        );
        Over::Failed
    })?;
    for (k, st) in strips.iter_mut().enumerate() {
        st.b = Array2::zeros((0, 0));
        st.disk = Some((std::sync::Arc::clone(&store), k));
    }
    #[cfg(test)]
    STRIPS_STORED.with(|c| c.set(c.get() + 1));
    Ok(())
}

/// Whether plain and dressed strips of `lens` elements fit the budget beside
/// everything stage 5 may hold (the metric, the bound of the pair blocks, a group's
/// scratch), and where they go: in memory when they fit or `[memory] storage` keeps
/// tensors there, else to scratch disk if that has room for all of them. The
/// pair-block bound is loose, so this never refuses, and strips that stay by it
/// never cost a later stage its memory.
fn place(
    lens: &[usize],
    est: &DirectMemoryEstimate,
    budget: usize,
) -> Result<(bool, Place), FerricError> {
    let bytes = 8 * lens.iter().sum::<usize>();
    let need = bytes + est.metric_bytes + est.pair_block_bytes + 2 * est.group_scratch_bytes;
    let fits = need <= budget;
    let policy = crate::local_memory::local_storage_policy()?;
    let on_disk = match policy {
        StoragePolicy::Memory => false,
        StoragePolicy::Disk | StoragePolicy::Recompute => true,
        StoragePolicy::Auto => !fits,
    };
    if !on_disk {
        return Ok((fits, Err(Over::Named)));
    }
    let dir = scratch::scratch_dir();
    if scratch::free_bytes(&dir).is_some_and(|f| !scratch::disk_fits(bytes as u64, f)) {
        eprintln!(
            "lmp2_direct: the strips stay in memory, because {} has no room for their {:.3} GB",
            dir.display(),
            bytes as f64 / 1e9
        );
        return Ok((fits, Err(Over::NoRoom)));
    }
    if policy == StoragePolicy::Auto {
        let want = RaggedStore::want(STRIPS, lens, 1);
        move_notice("lmp2_direct stage 5 (pair fits)", &want, Tier::Disk);
    }
    Ok((fits, Ok(())))
}

/// The row and column counts of the plain strips and their bytes.
fn strip_shapes(strips: &[Strip], stripe: Option<&RankStripe>, stats: &mut DirectStats) {
    let n_built = stripe.map_or(strips.len(), |s| s.needed.iter().filter(|&&b| b).count());
    stats.n_strips_built = n_built;
    for st in strips {
        stats.strip_rows_mean += st.rows.len() as f64;
        stats.strip_rows_max = stats.strip_rows_max.max(st.rows.len());
        stats.strip_cols_mean += st.cols.len() as f64;
        stats.strip_cols_max = stats.strip_cols_max.max(st.cols.len());
        stats.strip_bytes_total += st.b.len() * 8;
    }
    if n_built > 0 {
        stats.strip_rows_mean /= n_built as f64;
        stats.strip_cols_mean /= n_built as f64;
    }
}
