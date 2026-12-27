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
//! Under `storage = "memory"`, or when the scratch disk has no room, both kinds
//! stay in memory. A run without the dressed strips fitted, so this one is not
//! refused for them: what they need above the budget is allowed, printed and
//! recorded ([`Placed::Over`]).
use super::*;
use ferric_tensors::store::{move_notice, scratch, RaggedStore, StoragePolicy, Tier};
use std::ops::Range;

/// Where the plain and the dressed strips are.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Placed {
    /// In memory, beside all that stage 5 may hold.
    Memory,
    /// On scratch disk.
    Disk,
    /// In memory although they may not fit, for the reason given.
    Over(String),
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
    /// The memory budget of the solve gate (`None`: ungated).
    pub(super) budget: Option<usize>,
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
        stats: &mut DirectStats,
    ) -> Result<Vec<Strip>, FerricError> {
        let (maps, dcfg) = (self.maps, self.dcfg);
        let left = |strips: usize| match self.budget {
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
                        total: self.budget,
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
    /// occupieds, each in memory or on scratch disk ([`strip_passes`](self)).
    pub(super) fn build(
        &self,
        dressed: bool,
        est: &DirectMemoryEstimate,
        stats: &mut DirectStats,
    ) -> Result<(Vec<Strip>, Option<String>), FerricError> {
        let no = self.spaces.no;
        if !dressed {
            let mut strips = Vec::with_capacity(no);
            self.in_pieces(false, 0, stats, |_, run| {
                strips.append(run);
                Ok(())
            })?;
            strip_shapes(&strips, self.maps.stripe.as_ref(), stats);
            store_strips(&mut strips, est, self.budget)?;
            stats.strips_on_disk = strips.iter().any(|st| st.disk.is_some());
            return Ok((strips, None));
        }
        let (strips, placed) = match self.both_at_once(est, stats)? {
            Some(mut strips) => {
                strip_shapes(&strips[..no], self.maps.stripe.as_ref(), stats);
                let placed = place_with_dressed(&mut strips, est, self.budget);
                (
                    strips,
                    agree_on_stripe(self.dcfg, "the store of the strips", placed)?,
                )
            }
            None => self.one_after_the_other(est, stats)?,
        };
        stats.strips_on_disk = placed == Placed::Disk;
        let over = match placed {
            Placed::Over(why) => Some(why),
            _ => None,
        };
        Ok((strips, over))
    }

    /// Both kinds of strips from one pass, or `None` when some rank cannot hold
    /// them: the slab scratch must keep its configured size, or half of what the
    /// plain strips would leave it.
    fn both_at_once(
        &self,
        est: &DirectMemoryEstimate,
        stats: &mut DirectStats,
    ) -> Result<Option<Vec<Strip>>, FerricError> {
        let fits = self.budget.is_none_or(|b| {
            let beside = est.strips_bytes + est.metric_bytes;
            let scratch = b.saturating_sub(est.strips_bytes) / 2;
            beside
                .saturating_add(est.strips_bytes)
                .saturating_add(scratch.min(self.dcfg.scratch_budget_bytes))
                <= b
        });
        let agreed = match &self.maps.stripe {
            Some(s) => s.ctx.all_true(fits, "LMP2 strips: both kinds fit"),
            None => fits,
        };
        if !agreed {
            return Ok(None);
        }
        let no = self.spaces.no;
        match self.run(&self.orbitals(0..no, 0..no), 0, stats) {
            Ok(strips) => Ok(Some(strips)),
            // the strip owners' refusal: voted, before any integral
            Err(FerricError::MemoryExhausted(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// The plain or the dressed strips in as few passes as the budget admits (the
    /// strip owners refuse a pass that is too large, on every rank alike), each
    /// given to `take` with the number of its first occupied. `held` bytes of
    /// other strips are in memory beside them.
    fn in_pieces(
        &self,
        dressed: bool,
        held: usize,
        stats: &mut DirectStats,
        mut take: impl FnMut(usize, &mut Vec<Strip>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let no = self.spaces.no;
        let (mut start, mut n) = (0, no);
        while start < no {
            let end = (start + n).min(no);
            let orb = match dressed {
                true => self.orbitals(0..0, start..end),
                false => self.orbitals(start..end, 0..0),
            };
            match self.run(&orb, held, stats) {
                Ok(mut run) => take(start, &mut run)?,
                Err(FerricError::MemoryExhausted(_)) if end - start > 1 => {
                    n = (end - start).div_ceil(2);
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
    ) -> Result<(Vec<Strip>, Placed), FerricError> {
        let no = self.spaces.no;
        if self.dcfg.mpi.is_none_or(|c| c.rank == 0) {
            eprintln!(
                "lmp2_direct: the memory budget does not hold the strips of the occupied gate \
                 beside the plain ones; they are built in a second pass over the integrals \
                 (same energy to rounding)"
            );
        }
        let mut strips = Vec::with_capacity(2 * no);
        self.in_pieces(false, 0, stats, |_, run| {
            strips.append(run);
            Ok(())
        })?;
        strip_shapes(&strips, self.maps.stripe.as_ref(), stats);
        let lens: Vec<usize> = strips.iter().map(|st| st.b.len()).collect();
        let lens = [lens.as_slice(), &lens].concat();
        // the ranks may choose differently: each makes the same agreements
        let made = place(&lens, est, self.budget).and_then(|placed| {
            let store = match placed {
                Placed::Disk => {
                    let mut store = StripStore::new(&lens, Tier::Disk)?;
                    store.write(0, &mut strips)?;
                    Some(store)
                }
                _ => None,
            };
            Ok((store, placed))
        });
        let (mut store, placed) = agree_on_stripe(self.dcfg, "the store of the strips", made)?;
        let held = 8 * strips.iter().map(|st| st.b.len()).sum::<usize>();
        self.in_pieces(true, held, stats, |start, run| {
            let wrote = match &mut store {
                Some(store) => store.write(no + start, run),
                None => Ok(()),
            };
            agree_on_stripe(self.dcfg, "the store of the dressed strips", wrote)?;
            strips.append(run);
            Ok(())
        })?;
        let attached = store.map_or(Ok(()), |store| store.attach(&mut strips));
        agree_on_stripe(self.dcfg, "the strip store", attached)?;
        Ok((strips, placed))
    }
}

/// The plain and dressed strips in their messages.
const STRIPS: &str = "lmp2_direct per-occupied RI strips with those of the occupied gate";

/// The scratch-disk store of a list of strips, one row per strip.
pub(super) struct StripStore(RaggedStore<'static>);

impl StripStore {
    pub(super) fn new(lens: &[usize], tier: Tier) -> Result<Self, FerricError> {
        RaggedStore::new(lens, 1, "lmp2_direct per-occupied RI strips", tier).map(Self)
    }

    /// Move the values of `strips` to the rows from `first` on.
    pub(super) fn write(&mut self, first: usize, strips: &mut [Strip]) -> Result<(), FerricError> {
        for (k, st) in strips.iter_mut().enumerate() {
            let b = std::mem::replace(&mut st.b, Array2::zeros((0, 0)));
            let b = b.as_standard_layout();
            self.0
                .write_row(first + k, b.as_slice().expect("standard layout"))?;
        }
        Ok(())
    }

    /// Every row is written: strip `k` reads row `k` from now on.
    pub(super) fn attach(mut self, strips: &mut [Strip]) -> Result<(), FerricError> {
        self.0.finish_writes()?;
        let store = std::sync::Arc::new(self.0);
        for (k, st) in strips.iter_mut().enumerate() {
            st.disk = Some((std::sync::Arc::clone(&store), k));
        }
        #[cfg(test)]
        STRIPS_STORED.with(|c| c.set(c.get() + 1));
        Ok(())
    }
}

/// Where plain and dressed strips of `lens` elements go: in memory when they fit
/// beside everything stage 5 may hold (the metric, the bound of the pair blocks, a
/// group's scratch) or `[memory] storage` keeps tensors there, else to scratch
/// disk if that has room for all of them. The pair-block bound is loose, so this
/// never refuses, and strips that stay by it never cost a later stage its memory.
fn place(
    lens: &[usize],
    est: &DirectMemoryEstimate,
    budget: Option<usize>,
) -> Result<Placed, FerricError> {
    let bytes = 8 * lens.iter().sum::<usize>();
    let need = bytes + est.metric_bytes + est.pair_block_bytes + 2 * est.group_scratch_bytes;
    let fits = need <= ferric_core::memory::resolve_budget_bytes(budget);
    let policy = crate::local_memory::local_storage_policy()?;
    let to_disk = match policy {
        StoragePolicy::Memory => false,
        StoragePolicy::Disk | StoragePolicy::Recompute => true,
        StoragePolicy::Auto => !fits,
    };
    let dir = scratch::scratch_dir();
    if to_disk && scratch::free_bytes(&dir).is_none_or(|f| scratch::disk_fits(bytes as u64, f)) {
        if policy == StoragePolicy::Auto {
            let want = RaggedStore::want(STRIPS, lens, 1);
            move_notice("lmp2_direct stage 5 (pair fits)", &want, Tier::Disk);
        }
        return Ok(Placed::Disk);
    }
    let no_room = || format!("{} has no room for them", dir.display());
    if to_disk && fits {
        eprintln!(
            "lmp2_direct: the strips stay in memory, because {}",
            no_room()
        );
    }
    Ok(match (fits, to_disk) {
        (true, _) => Placed::Memory,
        (false, true) => Placed::Over(no_room()),
        (false, false) => Placed::Over("[memory] storage = \"memory\" keeps them there".into()),
    })
}

/// Put the strips of one pass where [`place`] says.
fn place_with_dressed(
    strips: &mut [Strip],
    est: &DirectMemoryEstimate,
    budget: Option<usize>,
) -> Result<Placed, FerricError> {
    let lens: Vec<usize> = strips.iter().map(|st| st.b.len()).collect();
    let placed = place(&lens, est, budget)?;
    if placed == Placed::Disk {
        let mut store = StripStore::new(&lens, Tier::Disk)?;
        store.write(0, strips)?;
        store.attach(strips)?;
    }
    Ok(placed)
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
