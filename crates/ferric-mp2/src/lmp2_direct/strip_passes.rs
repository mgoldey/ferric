//! Stage 3 of the integral-direct assembly: the strips of the occupieds, in as few
//! passes over the integrals as the memory budget admits.
use super::*;
use crate::local_memory::local_storage_policy;
use ferric_tensors::store::StoragePolicy;
use std::ops::Range;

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
    /// The budget that decides where the strips are, gated or not.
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
    /// The orbitals of the occupieds `is`.
    fn orbitals(&self, is: Range<usize>) -> StripOrbitals {
        let c = self.spaces.c_locc.slice(s![.., is.clone()]).to_owned();
        let (c, supp) = without_tails(self.obs, &c, self.dcfg);
        let c = c.into_owned();
        StripOrbitals {
            of: is.collect(),
            c,
            supp,
        }
    }

    /// Bytes of this rank's strips of the occupieds `is`.
    fn bytes(&self, is: Range<usize>) -> usize {
        let (naux, nv) = (self.dfbs.nbasis(), self.spaces.nv);
        let one = |i: usize| self.maps.strip_bytes(i, self.dfbs.shell_dims(), (naux, nv));
        is.map(one).sum()
    }

    /// One evaluation of the integrals for the strips of the occupieds `is`. Under a budget
    /// the slab scratch gets what these strips leave.
    fn run(&self, is: Range<usize>, stats: &mut DirectStats) -> Result<Vec<Strip>, FerricError> {
        let (maps, dcfg, budget) = (self.maps, self.dcfg, self.gate);
        let left = |strips: usize| match budget {
            Some(b) => stage3_scratch(dcfg.scratch_budget_bytes, b, strips),
            None => dcfg.scratch_budget_bytes,
        };
        let scratch = left(self.bytes(is.clone()));
        let orb = &self.orbitals(is);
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
                        scratch: left(0),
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

    /// Put strips that one pass made where [`store_strips`] says, and why they are in
    /// memory if the budget may have no room for them. Without a gate a budget that is
    /// too small for either place refuses nothing.
    fn store(
        &self,
        strips: &mut [Strip],
        est: &DirectMemoryEstimate,
    ) -> Result<Option<&'static str>, FerricError> {
        let named = local_storage_policy()? == StoragePolicy::Memory;
        let stored = match store_strips(strips, est, self.budget) {
            Err(FerricError::MemoryExhausted(_)) if self.gate.is_none() => named || to_disk(strips),
            stored => stored?,
        };
        Ok(match (stored, self.gate) {
            (false, _) => Some(DISK_FAILED),
            (true, None) if named => Some(NAMED),
            (true, _) => None,
        })
    }

    /// The strips of every occupied, in memory or on scratch disk. The second value
    /// is why they are in memory where the budget has no room for them.
    pub(super) fn build(
        &self,
        est: &DirectMemoryEstimate,
        stats: &mut DirectStats,
    ) -> Result<(Vec<Strip>, Option<&'static str>), FerricError> {
        let no = self.spaces.no;
        let whole = agree_on_most(self.dcfg, est.strips_bytes);
        let budget = self.budget;
        // without a gate one pass makes them all, whatever the budget: nothing is refused
        // The ranks may have different budgets and must make the same passes: one that
        // cannot is enough.
        let all = |fits: bool| agree_on_most(self.dcfg, usize::from(!fits)) == 0;
        let fits = self.gate.is_none() || whole <= budget;
        let in_one = all(fits);
        let mut strips = Vec::with_capacity(no);
        let mut failed = None;
        // Strips over the budget are made a part at a time, each of up to half of it.
        let (mut start, mut n) = (0, no);
        while !in_one && n > 1 {
            let most = (0..no)
                .step_by(n)
                .map(|s| self.bytes(s..(s + n).min(no)))
                .max();
            if all(most.unwrap_or(0) <= budget / 2) {
                break;
            }
            n = n.div_ceil(2);
        }
        while start < no {
            let end = (start + n).min(no);
            let mut run = self.run(start..end, stats);
            if injected(FailPoint::StripPass) {
                run = Err(injected_error(FailPoint::StripPass));
            }
            // a rank that failed alone must not leave the others in the next pass
            match agreed_pass(self.dcfg, run) {
                Ok(mut run) => {
                    if !fits && !to_disk(&mut run) {
                        failed = Some(DISK_FAILED);
                    }
                    strips.append(&mut run);
                }
                // a pass that is too large for one rank is for all
                Err(FerricError::MemoryExhausted(_)) if end - start > 1 => {
                    n = (end - start).div_ceil(2);
                    continue;
                }
                Err(e) => return Err(e),
            }
            start = end;
        }
        strip_shapes(&strips, self.maps.stripe.as_ref(), stats);
        if fits {
            failed = self.store(&mut strips, est)?;
        }
        stats.strips_on_disk = strips.iter().any(|st| st.disk.is_some());
        Ok((strips, failed))
    }
}

/// Why strips are in memory that `storage = "memory"` keeps there.
const NAMED: &str = "storage = \"memory\" keeps them there";

pub(super) const DISK_FAILED: &str = "the scratch disk failed";

/// Every reason, which the ranks pass on by its place here.
pub(super) const WHY_IN_MEMORY: [&str; 3] = [NAMED, DISK_FAILED, TILE];

/// Why a run may go over the budget with its strips where the budget wants them.
pub(super) const TILE: &str =
    "a tile of its occupied gate, the weights of the gate or the products of one pair are that large";

/// The largest `x` of the ranks of a stripe.
pub(super) fn agree_on_most(dcfg: &DirectConfig, x: usize) -> usize {
    match dcfg.mpi.filter(|c| c.size > 1) {
        Some(c) => c.all_reduce_extremes(x as f64).0 as usize,
        None => x,
    }
}

/// A pass over the integrals with its outcome on every rank of a stripe: if one failed all
/// have an error, and [`FerricError::MemoryExhausted`] only where no rank has another.
fn agreed_pass<T>(dcfg: &DirectConfig, run: Result<T, FerricError>) -> Result<T, FerricError> {
    let mine = match &run {
        Ok(_) => 0,
        Err(FerricError::MemoryExhausted(_)) => 1,
        Err(_) => 2,
    };
    let what = "lmp2_direct: another rank failed in a pass over the integrals";
    match (agree_on_most(dcfg, mine), run) {
        (0, run) => run,
        (1, Ok(_)) => Err(FerricError::MemoryExhausted(what.into())),
        (2, Ok(_) | Err(FerricError::MemoryExhausted(_))) => Err(FerricError::General(what.into())),
        (_, run) => run,
    }
}

/// Move the values of `strips` to a scratch file of their own. When the disk
/// fails, which is printed, they are in memory as before.
pub(super) fn to_disk(strips: &mut [Strip]) -> bool {
    let write = |strips: &[Strip]| {
        let heights = strips.iter().map(|st| st.values().nrows()).collect();
        let cols: Vec<&[usize]> = strips.iter().map(|st| st.cols.as_slice()).collect();
        let mut file = ColumnFile::new(heights, &cols, "lmp2_direct per-occupied RI strips")?;
        let values: Vec<_> = strips.iter().map(Strip::values).collect();
        let values: Vec<_> = values.iter().map(|b| b.view()).collect();
        file.write(0, &values)?;
        file.finish()?;
        Ok::<_, FerricError>(Arc::new(file))
    };
    let file = match write(strips) {
        Ok(file) => file,
        Err(e) => {
            eprintln!(
            "ferric WARNING: {:.3} GB of lmp2_direct strips go on in memory, with the same bits, \
             because the scratch disk failed: {e}",
            8e-9 * strips.iter().map(|st| st.values().len()).sum::<usize>() as f64
            );
            return false;
        }
    };
    for (k, st) in strips.iter_mut().enumerate() {
        *st.values_mut() = Array2::default((0, 0));
        st.disk = Some((Arc::clone(&file), k));
    }
    #[cfg(test)]
    STRIPS_STORED.with(|c| c.set(c.get() + 1));
    true
}

/// The row and column counts of the strips and their bytes.
fn strip_shapes(strips: &[Strip], stripe: Option<&RankStripe>, stats: &mut DirectStats) {
    let n_built = stripe.map_or(strips.len(), |s| s.needed.iter().filter(|&&b| b).count());
    stats.n_strips_built = n_built;
    for st in strips {
        stats.strip_rows_mean += st.rows.len() as f64;
        stats.strip_rows_max = stats.strip_rows_max.max(st.rows.len());
        stats.strip_cols_mean += st.cols.len() as f64;
        stats.strip_cols_max = stats.strip_cols_max.max(st.cols.len());
        stats.strip_bytes_total += st.len() * 8;
    }
    if n_built > 0 {
        stats.strip_rows_mean /= n_built as f64;
        stats.strip_cols_mean /= n_built as f64;
    }
}
