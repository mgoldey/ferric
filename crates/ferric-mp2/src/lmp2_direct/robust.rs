//! Stage 5 of the integral-direct assembly: one robust local fit per occupied
//! ([`crate::robust_fit`]) and the pair integrals from them. Derivation:
//! `book/src/13-local-mp2/08-robust-local-fit.md`.
//!
//! The fit of occupied `k` reads its strip `(P|ka)` on its own aux domain, and its
//! residual the rows of its later partners. Every integral then is a product of two
//! occupieds, whichever other pairs there are, so a pair has no aux domain of its
//! own and none of its integrals depends on how the pairs are grouped.
//!
//! The occupied gate of a smooth cutoff reads the same integrals of ALL pairs
//! ([`crate::occupied_weights`]), each times the reach of its two virtuals: a virtual
//! that is far from both occupieds has no integral there either. A pair the distance
//! gate dropped counts as zero.
use super::pair_rows::{
    blocks_within, never_more, KeptSquares, Making, Pair, PairBlocks, PairRows, Product, RowBytes,
};
use super::*;
use crate::lmp2_pair_skip::{gate_bound, proved_empty, unit_fock_weight};
use crate::occupied_weights::{
    kept_within, mirror_lower, on_blocks, reach_of, tile_cap, virtual_blocks, Copies, GateInput,
    OccupiedWeights, OnBlocks, TileSource, Tiles,
};
use crate::robust_fit::sketch::{sketch_bytes, KeptPair, PairSketch, SketchCut};
use crate::robust_fit::{
    column_runs, copy_runs, largest_column, least_pair_bytes, pass_of, FitDomain, FitFrame,
    FitInputs, FitNorms, FitStore, FitTiles, PairBytes, PARTNERS,
};
use ferric_core::exec::Exec;
use ferric_core::linalg::CholeskyFactor;
use ferric_core::memory::{BudgetResolution, BudgetSource};
use ferric_tensors::store::{StoragePolicy, Tier};
use ndarray::ArrayViewMut2;
use std::ops::Range;

/// Products of pairs between two looks at the memory of the blocks: a constant, so what
/// is kept follows the shapes and the budget alone.
const RUNS_AT_ONCE: usize = 16;

/// An integral of the occupied gate whose bound times the scale is below this is
/// zero: under the rounding of the sums it enters.
const NEGLIGIBLE: f64 = 1e-16;

/// The strips and the metric blocks as the fits read them.
#[derive(Clone, Copy)]
struct StripInputs<'a> {
    strips: &'a [Strip],
    metric: &'a MetricBlocks,
    dims: &'a [usize],
    offsets: &'a [usize],
}

impl StripInputs<'_> {
    fn functions(&self, p: &[usize]) -> Vec<usize> {
        p.iter()
            .flat_map(|&p| self.offsets[p]..self.offsets[p] + self.dims[p])
            .collect()
    }
}

impl FitInputs for StripInputs<'_> {
    fn shell_dims(&self) -> &[usize] {
        self.dims
    }

    fn metric(&self, p: &[usize], q: &[usize]) -> Result<Array2<f64>, FerricError> {
        let functions = |x: &[usize]| x.iter().map(|&p| self.dims[p]).sum::<usize>();
        let mut out = Array2::<f64>::zeros((functions(p), functions(q)));
        let mut row = 0;
        for &p in p {
            let rows = row..row + self.dims[p];
            row = rows.end;
            let mut col = 0;
            for &q in q {
                let cols = col..col + self.dims[q];
                col = cols.end;
                let block = self.metric.get(p.max(q), p.min(q)).ok_or_else(|| {
                    FerricError::General(format!(
                        "lmp2_direct: the metric block of the aux shells {p} and {q} was not made"
                    ))
                })?;
                let mut out = out.slice_mut(s![rows.clone(), cols]);
                match p >= q {
                    true => out.assign(block),
                    false => out.assign(&block.t()),
                }
            }
        }
        Ok(out)
    }

    fn integrals(
        &self,
        k: usize,
        (p, cols): (&[usize], &[usize]),
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), FerricError> {
        let strip = &self.strips[k];
        let row_of = |f: usize| match strip.row_pos.get(f) {
            Some(&r) if r != usize::MAX => Ok(r),
            _ => Err(FerricError::General(format!(
                "lmp2_direct: the strip of occupied {k} has no aux function {f}"
            ))),
        };
        let rows = self.functions(p).into_iter().map(row_of);
        let from = rows.collect::<Result<Vec<_>, _>>()?;
        let at: Vec<usize> = cols.iter().map(|&a| strip.col_pos[a]).collect();
        let runs = column_runs(&at);
        strip.with_b(|b| {
            for (out, &r) in out.rows_mut().into_iter().zip(&from) {
                copy_runs(&runs, b.row(r), out);
            }
        })
    }

    /// Every file of strips is gone over once, for the columns asked for.
    fn gathered(
        &self,
        occupieds: &[usize],
        virtuals: &[usize],
        copies: Copies,
    ) -> Result<Option<Box<dyn FitInputs + '_>>, FerricError> {
        let in_memory = occupieds.iter().all(|&k| self.strips[k].disk.is_none());
        if copies == Copies::OffMemory && in_memory {
            return Ok(None);
        }
        let mut strips: Vec<Strip> = self.strips.iter().map(|_| Strip::absent()).collect();
        let here = |k: &usize| !self.strips[*k].rows.is_empty();
        let occupieds: Vec<usize> = occupieds.iter().copied().filter(here).collect();
        let of: Vec<&Strip> = occupieds.iter().map(|&k| &self.strips[k]).collect();
        let on = |st: &&Strip| {
            let at = virtuals.iter().map(|&a| st.col_pos[a]);
            at.filter(|&c| c != usize::MAX).collect()
        };
        let at: Vec<Vec<usize>> = of.iter().map(on).collect();
        let values = Strip::columns(&of, &at, pass_of(copies))?;
        for (((&k, from), at), b) in occupieds.iter().zip(of).zip(at).zip(values) {
            let cols: Vec<usize> = at.iter().map(|&c| from.cols[c]).collect();
            let mut col_pos = vec![usize::MAX; from.col_pos.len()];
            cols.iter().enumerate().for_each(|(c, &a)| col_pos[a] = c);
            strips[k] = Strip {
                b: RwLock::new(b),
                rows: from.rows.clone(),
                row_pos: from.row_pos.clone(),
                cols,
                col_pos,
                disk: None,
            };
        }
        Ok(Some(Box::new(GatheredStrips { of: *self, strips })))
    }

    /// The columns of the largest strips, and what one is read through from disk.
    fn gathered_bytes(&self, occupieds: usize, n: usize, copies: Copies) -> usize {
        let in_memory = self.strips.iter().all(|st| st.disk.is_none());
        if copies == Copies::OffMemory && in_memory {
            return 0;
        }
        let copy = |st: &Strip| (st.rows.len(), st.cols.len().min(n));
        let largest = self.strips.iter().map(|st| 8 * copy(st).0 * copy(st).1);
        let on_disk = self.strips.iter().filter(|st| st.disk.is_some()).map(copy);
        occupieds * largest.max().unwrap_or(0) + ColumnFile::buffer_bytes(on_disk, pass_of(copies))
    }

    /// The strips on disk, and what they are read through.
    fn off_memory_bytes(&self, occupieds: &[usize], n: usize) -> (usize, usize) {
        let of = occupieds.iter().map(|&k| &self.strips[k]);
        let on_disk = of.filter(|st| st.disk.is_some());
        let asked = on_disk.map(|st| (st.rows.len(), st.cols.len().min(n)));
        let held = asked.clone().map(|(rows, cols)| 8 * rows * cols).sum();
        (held, held + ColumnFile::buffer_bytes(asked, Pass::Pair))
    }
}

/// Columns of the strips, with the metric of the whole ones.
struct GatheredStrips<'a> {
    of: StripInputs<'a>,
    strips: Vec<Strip>,
}

impl GatheredStrips<'_> {
    fn inputs(&self) -> StripInputs<'_> {
        StripInputs {
            strips: &self.strips,
            ..self.of
        }
    }
}

impl FitInputs for GatheredStrips<'_> {
    fn shell_dims(&self) -> &[usize] {
        self.of.dims
    }

    fn metric(&self, p: &[usize], q: &[usize]) -> Result<Array2<f64>, FerricError> {
        self.of.metric(p, q)
    }

    fn integrals(
        &self,
        k: usize,
        on: (&[usize], &[usize]),
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), FerricError> {
        self.inputs().integrals(k, on, out)
    }
}

/// Which pairs have integrals here, and on which virtuals.
struct PairsHere {
    no: usize,
    /// For `k·no + j`, `k ≤ j`: whether this process makes `J_kj`.
    on: Vec<bool>,
    /// The factor of each virtual with each occupied; `None`: all 1.
    reach: Option<Array2<f64>>,
}

impl PairsHere {
    /// Whether virtual `a` is in reach of the pair `kj`.
    fn near(&self, kj: (usize, usize), a: usize) -> bool {
        self.reach.as_ref().is_none_or(|s| reach_of(s, kj, a) > 0.0)
    }

    /// The positions in `of` of the virtuals in reach of the pair `kj`.
    fn in_reach(&self, kj: (usize, usize), of: &[usize]) -> Vec<usize> {
        (0..of.len()).filter(|&r| self.near(kj, of[r])).collect()
    }
}

/// The integrals of the pairs that are here, zero for the others and for virtuals
/// out of reach.
struct DirectTiles<'a> {
    source: &'a dyn TileSource,
    pairs: &'a PairsHere,
}

impl TileSource for DirectTiles<'_> {
    fn row(
        &self,
        k: usize,
        partners: Range<usize>,
        (a, b): (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError> {
        let nb = b.len();
        let mut out = Array2::<f64>::zeros((a.len(), partners.len() * nb));
        let first = partners.start;
        let on_here = |j: &usize| self.pairs.on[k * self.pairs.no + j];
        let here: Vec<usize> = partners.filter(on_here).collect();
        let pick = |of: &[usize], at: &[usize]| at.iter().map(|&r| of[r]).collect::<Vec<_>>();
        // Partners with the same virtuals in reach are made side by side. The virtuals of
        // a product are those of its pair, so its bits do not follow the other partners.
        let reach = |&j: &usize| {
            (
                j,
                self.pairs.in_reach((k, j), a),
                self.pairs.in_reach((k, j), b),
            )
        };
        let here: Vec<_> = here.iter().map(reach).collect();
        let alike = |(i, a, b): &(usize, Vec<usize>, Vec<usize>),
                     y: &(usize, Vec<usize>, Vec<usize>)| {
            i + 1 == y.0 && (a, b) == (&y.1, &y.2)
        };
        for js in here.chunk_by(alike).flat_map(|js| js.chunks(PARTNERS)) {
            let (j, at_a, at_b) = &js[0];
            if at_a.is_empty() || at_b.is_empty() {
                continue;
            }
            let on = (pick(a, at_a), pick(b, at_b));
            let g = self.source.row(k, *j..j + js.len(), (&on.0, &on.1))?;
            let runs = column_runs(at_b);
            for (w, pair) in g.axis_chunks_iter(Axis(1), at_b.len()).enumerate() {
                for (from, &r) in pair.rows().into_iter().zip(at_a) {
                    let mut to = out.row_mut(r);
                    for &(c, b, n) in &runs {
                        let b = (j + w - first) * nb + b;
                        to.slice_mut(s![b..b + n]).assign(&from.slice(s![c..c + n]));
                    }
                }
            }
        }
        Ok(out)
    }

    fn on_blocks(
        &self,
        (k, no): (usize, usize),
        (block_of, n): (&[usize], usize),
    ) -> Vec<(usize, OnBlocks)> {
        let of = |j: usize| {
            let near = (0..block_of.len()).filter(|&a| self.pairs.near((k, j), a));
            let near: Vec<usize> = near.collect();
            (j, on_blocks((&near, &near), (block_of, n)))
        };
        let here = |j: &usize| self.pairs.on[k * self.pairs.no + j];
        (k..no).filter(here).map(of).collect()
    }

    fn row_bytes(&self, partners: usize, block: usize) -> usize {
        self.source.row_bytes(partners.min(PARTNERS), block) + 8 * block * partners * block
    }

    fn gathered(
        &self,
        kj: (&[usize], &[usize]),
        virtuals: &[usize],
        copies: Copies,
    ) -> Result<Option<Box<dyn TileSource + '_>>, FerricError> {
        let near = self.source.gathered(kj, virtuals, copies)?;
        Ok(near.map(|source| {
            Box::new(GatheredDirect {
                source,
                pairs: self.pairs,
            }) as Box<dyn TileSource + '_>
        }))
    }

    fn gathered_bytes(&self, occupieds: usize, n: usize, copies: Copies) -> usize {
        self.source.gathered_bytes(occupieds, n, copies)
    }
}

/// [`DirectTiles`] on copies in memory.
struct GatheredDirect<'a> {
    source: Box<dyn TileSource + 'a>,
    pairs: &'a PairsHere,
}

impl GatheredDirect<'_> {
    fn tiles(&self) -> DirectTiles<'_> {
        DirectTiles {
            source: self.source.as_ref(),
            pairs: self.pairs,
        }
    }
}

impl TileSource for GatheredDirect<'_> {
    fn row(
        &self,
        k: usize,
        partners: Range<usize>,
        on: (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError> {
        self.tiles().row(k, partners, on)
    }

    fn row_bytes(&self, partners: usize, block: usize) -> usize {
        self.tiles().row_bytes(partners, block)
    }
}

/// The frame of the fit of every occupied this process has a strip of: its columns
/// are those of the strip, its residual covers the shells of the later partners
/// (`later[k]`) that its own domain leaves out.
fn frames(
    inputs: &StripInputs<'_>,
    domains: &[FitDomain],
    later: &[Vec<usize>],
) -> Result<Vec<FitFrame>, FerricError> {
    let shells = later_shells(domains, later);
    let frame = |k: usize| {
        let strip = &inputs.strips[k];
        if strip.cols.is_empty() {
            return Ok(FitFrame::absent(k));
        }
        let own = &domains[k];
        let mut rest = shells[k].clone();
        rest.retain(|p| own.shells.binary_search(p).is_err());
        FitFrame::new(inputs, k, own.clone(), strip.cols.clone(), rest)
    };
    (0..domains.len()).map(frame).collect()
}

/// Per occupied, the shells of the domains of its partners among the later ones and
/// itself.
fn later_shells(domains: &[FitDomain], later: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let of = |js: &Vec<usize>| sorted_union(js.iter().map(|&j| domains[j].shells.iter().copied()));
    later.iter().map(of).collect()
}

/// The partners of every occupied among the later ones and itself, over the pairs
/// that are `mine`.
fn later_partners(no: usize, unique: &[(usize, usize)], mine: &[bool]) -> Vec<Vec<usize>> {
    let mut later = vec![Vec::new(); no];
    for (&(i, j), _) in unique.iter().zip(mine).filter(|&(_, &m)| m) {
        later[i].push(j);
    }
    later
}

/// Bytes of the largest pair of this process where no fit is kept, all of its
/// candidates kept, beside its blocks. `squares`: [`gate_squares`].
pub(super) fn least_scratch(
    maps: &LocalityMaps,
    dims: &[usize],
    no: usize,
    squares: usize,
) -> usize {
    let unique = kept_pairs(&maps.keep, no);
    let mine: Vec<bool> = match &maps.stripe {
        Some(s) => s.mine.clone(),
        None => vec![true; unique.len()],
    };
    let shells = later_shells(&maps.fit_dom, &later_partners(no, &unique, &mine));
    let of = |&(i, j): &(usize, usize)| {
        let near = |k: usize| maps.virt_dom[k].iter().copied();
        let n = sorted_union([near(i), near(j)]).len();
        let domains = (&maps.fit_dom[i], &maps.fit_dom[j]);
        let made = least_pair_bytes(dims, domains, &shells[i], n);
        8 * n * n + made.max(8 * squares * n * n)
    };
    let here = unique.iter().zip(&mine).filter(|&(_, &m)| m);
    here.map(|(ij, _)| of(ij)).max().unwrap_or(0)
}

/// Whether `J_kj` of each pair is worth making, from the bound of
/// [`FitNorms::bound`].
struct Bounds {
    /// Per pair of `unique`: at least every `|scale · J_ij[a, b]|`. NaN for a pair
    /// that has no bound here.
    g: Vec<f64>,
    /// κ of the Fock screen and its largest weight.
    fock: Option<(f64, f64)>,
}

/// The bounds of the pairs `mine`. `None` where the pair skip is off or the Fock
/// screen has no bound.
fn pair_bounds(
    input: &PairFitInput<'_>,
    inputs: &StripInputs<'_>,
    fits: &FitStore<'_>,
    (unique, mine): (&[(usize, usize)], &[bool]),
) -> Result<Option<Bounds>, FerricError> {
    let eps = input.cut.floor();
    if !input.pre.pair_skip.evaluates() || !(eps > 0.0) {
        return Ok(None);
    }
    let spaces = input.spaces;
    let fo: Vec<f64> = spaces.f_oo.diag().to_vec();
    let fv: Vec<f64> = spaces.f_vv.diag().to_vec();
    let fock = match input.fock_screen {
        None => None,
        Some(kappa) => match unit_fock_weight(&spaces.f_vv, &fo, &fv) {
            Some(w) => Some((kappa, w)),
            None => return Ok(None),
        },
    };
    let norms = |k: usize| -> Result<(FitNorms, Vec<f64>), FerricError> {
        let strip = &inputs.strips[k];
        let mut b = vec![f64::NAN; inputs.dims.len()];
        strip.with_b(|v| {
            for (p, norm) in b.iter_mut().enumerate() {
                let first = strip.row_pos.get(inputs.offsets[p]);
                if let Some(&r) = first.filter(|&&r| r != usize::MAX) {
                    *norm = largest_column(v.slice(s![r..r + inputs.dims[p], ..]));
                }
            }
        })?;
        Ok((FitNorms::new(inputs.dims, &fits.get(k)?), b))
    };
    let no = spaces.no;
    let mut of: Vec<Option<(FitNorms, Vec<f64>)>> = (0..no).map(|_| None).collect();
    for (k, of) in of.iter_mut().enumerate() {
        if !inputs.strips[k].cols.is_empty() {
            *of = Some(norms(k)?);
        }
    }
    #[cfg(test)]
    let weaker = input.pre.bound_mutant;
    #[cfg(not(test))]
    let weaker = 1.0;
    let bound = |(&(i, j), &here): (&(usize, usize), &bool)| match (&of[i], &of[j]) {
        (Some(x), Some(y)) if here => weaker * input.scale.abs() * x.0.bound(&y.0, &y.1),
        _ => f64::NAN,
    };
    let g = unique.iter().zip(mine).map(bound).collect();
    Ok(Some(Bounds { g, fock }))
}

/// `budget` bytes, as the record of choices has them.
fn decided_by(budget: usize) -> BudgetResolution {
    BudgetResolution {
        bytes: budget,
        source: BudgetSource::Explicit,
    }
}

/// The site of [`say_made_again`] in the record of choices.
pub(super) const FITS_SITE: &str = "lmp2-local-fits";

/// What the tiles of the gate are sized beside: a function of the shapes and the budget,
/// not of where the strips and fits then are.
#[derive(Clone, Copy, PartialEq, Eq)]
enum InMemory {
    StripsAndFits,
    Strips,
    Neither,
}

impl InMemory {
    /// For strips of `strips` bytes, which the fits do not exceed. The strips are held
    /// where `store_strips` keeps them if disk is allowed: beside the metric and the
    /// bound of the pair blocks. The fits are too where the tiles then still have the
    /// room of the strips.
    fn within(budget: usize, est: &DirectMemoryEstimate, strips: usize) -> Self {
        if strips + est.fits_beside_strips() > budget {
            Self::Neither
        } else if budget.saturating_sub(est.metric_bytes) / 3 >= strips {
            Self::StripsAndFits
        } else {
            Self::Strips
        }
    }

    fn bytes(self, strips: usize) -> usize {
        strips
            * match self {
                Self::StripsAndFits => 2,
                Self::Strips => 1,
                Self::Neither => 0,
            }
    }
}

/// The bytes of the strips, the most of all ranks: these cut the virtuals alike.
fn agreed_strips(pre: &StripsAndMetric) -> usize {
    let strips: usize = pre.strips.iter().map(|st| 8 * st.len()).sum();
    match &pre.stripe {
        Some(s) => s.ctx.all_reduce_extremes(strips as f64).0 as usize,
        None => strips,
    }
}

/// Print and record that the budget does not hold the fits and the disk does not take
/// them, because of `why`. `blocks`: those of [`PairRows`], where it holds the integrals.
fn say_made_again(budget: usize, blocks: Option<usize>, why: &str) {
    let readers = match blocks {
        Some(1) => "the bounds or estimates of the pairs and for their integrals".to_string(),
        Some(n) => format!("each of {n} blocks of occupied orbitals"),
        None => "every tile and pair".to_string(),
    };
    let chosen = format!(
        "made again for {readers}, with the same bits, which can take many times as \
         long: the memory budget does not hold them and they do not go to scratch disk ({why})"
    );
    eprintln!("ferric WARNING [{FITS_SITE}]: the local fits are {chosen}");
    ferric_core::memory::choices::record(FITS_SITE, chosen, decided_by(budget));
}

/// Where the fits go beside the strips, the metric and the pair blocks: in memory,
/// on scratch disk, or made again for each reader, and then why. Never refused.
fn placed<'a>(
    inputs: StripInputs<'a>,
    frames: Vec<FitFrame>,
    (resident, blocks): (usize, usize),
    (budget, in_memory): (usize, InMemory),
) -> Result<(FitStore<'a>, Option<String>), FerricError> {
    use ferric_core::memory::plan::{Lifetime, MemoryPlan};
    let mut plan = MemoryPlan::resolve(Some(budget), "lmp2_direct local fits");
    plan.reserve("strips and metric", resident / 8, Lifetime::Resident);
    let want = FitStore::want(&frames);
    // the disk unless it is ruled out: a tile asks for part of every fit, and making
    // the fits again for each tile takes far longer than reading them
    let policy = crate::local_memory::local_storage_policy()?;
    let least = want.charged_elems(match policy {
        StoragePolicy::Auto | StoragePolicy::Disk => Tier::Disk,
        _ => Tier::Recompute,
    });
    let room = (budget / 8).saturating_sub(resident / 8 + least);
    // the pair blocks are a loose bound: they do not refuse a tier that is left. Where
    // the tiles are sized for strips and fits that are not both in memory, they get the
    // room
    let beside = match in_memory {
        InMemory::StripsAndFits => room.min(blocks / 8),
        _ if policy == StoragePolicy::Auto => room,
        _ => room.min(blocks / 8),
    };
    plan.reserve(
        "pair blocks, their scratch and the tiles",
        beside,
        Lifetime::Resident,
    );
    let wants = std::slice::from_ref(&want);
    let tier = match crate::local_memory::decide_local_stores(&mut plan, wants) {
        Ok(placed) => placed[0].tier,
        Err(FerricError::MemoryExhausted(_)) => Tier::Recompute,
        Err(e) => return Err(e),
    };
    let mut why = None;
    if tier == Tier::Recompute && policy != StoragePolicy::Recompute {
        why = Some(match policy {
            StoragePolicy::Memory => "storage = \"memory\"".to_string(),
            _ => "it has no room".to_string(),
        });
    }
    if tier == Tier::Disk {
        match FitStore::new(inputs, frames.clone(), tier, plan.remaining()) {
            Err(FerricError::Io(e)) => {
                why = Some(format!("the scratch disk failed: {e}"));
            }
            fits => return Ok((fits?, None)),
        }
    }
    let tier = why.as_ref().map_or(tier, |_| Tier::Recompute);
    Ok((FitStore::new(inputs, frames, tier, plan.remaining())?, why))
}

/// The products of blocks of virtuals that the readers of each pair ask for: `blocks` those
/// of the tiles; a pair without them is one product on its candidates.
fn whole_pairs(
    stage: &PairStage<'_>,
    pairs: &PairsHere,
    blocks: Option<&[Vec<usize>]>,
) -> Vec<Vec<PairBlocks>> {
    let mut rows: Vec<Vec<PairBlocks>> = (0..pairs.no).map(|_| Vec::new()).collect();
    let here = |&(k, j): &(usize, usize)| pairs.on[k * pairs.no + j];
    for (px, &(k, j)) in stage.unique.iter().enumerate().filter(|(_, kj)| here(kj)) {
        let near = |of: &[usize]| -> Vec<usize> {
            let near = of.iter().copied();
            near.filter(|&a| pairs.near((k, j), a)).collect()
        };
        let mut on: Vec<Vec<usize>> = match blocks {
            Some(blocks) => blocks.iter().map(|b| near(b)).collect(),
            None => vec![near(&stage.cands[px])],
        };
        on.retain(|b| !b.is_empty());
        if !on.is_empty() {
            rows[k].push(PairBlocks::square(j, on));
        }
    }
    rows
}

/// Whether [`held_rows`] may hold the integrals of whole pairs: the fits are made again for
/// each reader, and nothing is on scratch disk.
fn may_hold_whole(stage: &PairStage<'_>) -> Result<bool, FerricError> {
    let strips = &stage.input.pre.strips;
    Ok(stage.fitted.fits.tier() == Tier::Recompute
        && crate::local_memory::local_storage_policy()? != StoragePolicy::Recompute
        && strips.iter().all(|st| st.disk.is_none()))
}

/// The bytes of the fits and products behind the integrals of the pairs. `strip`: of the
/// strips that go with their row.
fn row_bytes(stage: &PairStage<'_>, rows: &[Vec<PairBlocks>], strip: Vec<usize>) -> RowBytes {
    let FitTiles { inputs, fits, .. } = *stage.fitted;
    let widest = rows.iter().flatten().map(PairBlocks::widest).max();
    let widest = widest.unwrap_or(0);
    let product = stage.fitted.row_bytes(1, widest) + 8 * widest * widest;
    let in_memory = fits.tier() == Tier::Memory;
    let all = 0..rows.len();
    // the integrals of one partner are read beside the products
    let read = |k: usize| inputs.off_memory_bytes(&[k], fits.columns(k)).1;
    let solve = |k: usize| match in_memory {
        true => product + read(k),
        false => fits.solve_bytes(inputs, k).max(product + read(k)),
    };
    RowBytes {
        strip,
        fit: match in_memory {
            true => vec![0; rows.len()],
            false => all.clone().map(|k| fits.fit_bytes(k)).collect(),
        },
        solve: all.map(solve).collect(),
        stay: true,
    }
}

/// The integrals `rows`, made once and kept, where the budget holds them in place of the
/// strips.
fn held_rows(
    stage: &PairStage<'_>,
    rows: &[Vec<PairBlocks>],
    product: &Product<'_>,
    (resident, budget): (usize, usize),
) -> Result<Option<PairRows>, FerricError> {
    let strips = &stage.input.pre.strips;
    // strips that a failed disk leaves in memory are not counted, and give no room
    let over = stage.input.pre.over.is_some();
    let strip: Vec<usize> = strips.iter().map(|st| 8 * st.values().len()).collect();
    let held = match over {
        true => resident - stage.input.pre.strips_in_memory(),
        false => resident,
    };
    let counted = |b: &usize| if over { 0 } else { *b };
    // and the integrals that take their place must not be more
    if over && !stage.rows_are_less(rows, &strip, true) {
        return Ok(None);
    }
    let rest = held - strip.iter().map(counted).sum::<usize>();
    if rest + stage.beside_rows(rows) > budget && !stage.rows_are_less(rows, &strip, false) {
        return Ok(None);
    }
    let bytes = row_bytes(stage, rows, strip.iter().map(counted).collect());
    let Some(mut parts) = blocks_within(rows, &bytes, held, budget) else {
        return Ok(None);
    };
    let (mut left, mut first) = (resident - held, 0);
    for b in &mut parts {
        b.need += left;
        if over {
            left -= strip[first..b.end].iter().sum::<usize>();
        }
        first = b.end;
    }
    let making = Making {
        pairs: rows,
        fitted: stage.fitted,
        product,
        bytes,
        held,
        budget,
    };
    let drop_strip = |k: usize| {
        strips[k].forget();
    };
    PairRows::new(&making, &parts, &drop_strip, resident).map(Some)
}

/// Over the size where the weights end (0.05 ε at the default switch): a row or a column of a
/// `J_kj` whose estimated norm is not above this is zero.
const UNREAD: f64 = 0.1;

/// Over the same size: a pair is made if any of its estimated norms reaches this.
const PAIR_MADE: f64 = 0.4;

/// The virtuals of every pair whose estimated norms are not small, and the most bytes that
/// finding them took.
fn sketched_pairs(
    stage: &PairStage<'_>,
    pairs: &PairsHere,
    later: &[Vec<usize>],
    (resident, budget): (usize, usize),
) -> Result<(Vec<Vec<PairBlocks>>, usize), FerricError> {
    let here = |(k, js): (usize, &Vec<usize>)| {
        let here = js.iter().copied();
        here.filter(|j| pairs.on[k * pairs.no + j]).collect()
    };
    let later: Vec<Vec<usize>> = later.iter().enumerate().map(here).collect();
    let (floor, naux) = (
        stage.input.cut.floor(),
        stage.input.dfbs.shell_dims().iter().sum(),
    );
    let room = budget.saturating_sub(resident);
    let sketch = PairSketch {
        tiles: stage.fitted,
        later: &later,
        near: &|kj, a| pairs.near(kj, a),
        cut: SketchCut {
            row: UNREAD * floor,
            pair: PAIR_MADE * floor,
        },
        at_once: (room / 2 / sketch_bytes(naux)).max(1),
        room: room - room / 2,
    };
    let (kept, most) = sketch.kept()?;
    let of = |row: Vec<KeptPair>| row.into_iter().map(PairBlocks::from).collect();
    Ok((kept.into_iter().map(of).collect(), most))
}

/// The site of the integrals of the gate in the record of choices.
pub(super) const INTEGRALS_SITE: &str = "lmp2-gate-integrals";

/// The integrals of the pairs `rows` of the sketch: in memory where the budget holds them,
/// else on scratch disk, else made again for every tile and pair. Printed and recorded.
fn placed_rows<'a>(
    stage: &PairStage<'a>,
    rows: &'a [Vec<PairBlocks>],
    product: &'a Product<'a>,
    (resident, budget): (usize, usize),
) -> Result<Source<'a>, FerricError> {
    let policy = crate::local_memory::local_storage_policy()?;
    let held = match policy {
        StoragePolicy::Memory | StoragePolicy::Auto => {
            held_rows(stage, rows, product, (resident, budget))?
        }
        _ => None,
    };
    let (source, place) = match held {
        Some(held) => (Source::Held(held), "in memory".to_string()),
        None => {
            let mut bytes = row_bytes(stage, rows, vec![0; rows.len()]);
            bytes.stay = false;
            let mut kept = KeptSquares::remade(Making {
                pairs: rows,
                fitted: stage.fitted,
                product,
                bytes,
                held: resident,
                budget,
            });
            let disk = matches!(policy, StoragePolicy::Disk | StoragePolicy::Auto);
            let place = match disk.then(|| kept.put_on_disk()) {
                Some(Ok(())) => "on scratch disk".to_string(),
                Some(Err(e)) => format!("made again for every tile and pair ({e})"),
                None => "made again for every tile and pair".to_string(),
            };
            (Source::Kept(Box::new(kept)), place)
        }
    };
    let bytes: usize = rows.iter().flatten().map(PairBlocks::bytes).sum();
    let pairs = rows.iter().map(Vec::len).sum::<usize>();
    let chosen = format!("{pairs} pairs, {:.3} GB, {place}", bytes as f64 / 1e9);
    eprintln!("local MP2 occupied gate: integrals of {chosen}");
    ferric_core::memory::choices::record(INTEGRALS_SITE, chosen, decided_by(budget));
    Ok(source)
}

/// Integrals of the pairs that are not made tile by tile.
enum Source<'a> {
    Held(PairRows),
    Kept(Box<KeptSquares<'a>>),
}

impl Source<'_> {
    fn tiles(&self) -> &dyn TileSource {
        match self {
            Self::Held(rows) => rows,
            Self::Kept(kept) => kept.as_ref(),
        }
    }

    fn held(&self) -> Option<&PairRows> {
        match self {
            Self::Held(rows) => Some(rows),
            Self::Kept(_) => None,
        }
    }

    /// The blocks of occupieds they were made in once; `None` where they are made again.
    fn blocks(&self) -> Option<usize> {
        match self {
            Self::Held(rows) => Some(rows.blocks),
            Self::Kept(kept) => kept.on_disk().then(|| kept.blocks().len()),
        }
    }

    /// The bytes held from now on where `resident` were, and those that making the integrals
    /// took beside them. The strips go where nothing reads them any more.
    fn beside(
        &self,
        pre: &StripsAndMetric,
        (fits, resident): (&FitStore<'_>, usize),
    ) -> (usize, usize) {
        let (rows, made) = match self {
            Self::Held(rows) => (rows.bytes(), rows.made_beside),
            Self::Kept(kept) if kept.on_disk() => (0, kept.made_beside()),
            Self::Kept(_) => return (resident, 0),
        };
        pre.strips.iter().for_each(|st| {
            st.forget();
        });
        let fits = match fits.tier() {
            Tier::Memory => fits.bytes(),
            _ => 0,
        };
        (pre.metric_blocks.bytes() + fits + rows, made)
    }
}

/// The occupied gate's weights and its tiles.
type Gate<'a> = Option<(Tiles<'a>, OccupiedWeights)>;

/// Everything the pairs are made from.
struct PairStage<'a> {
    input: PairFitInput<'a>,
    unique: &'a [(usize, usize)],
    mine: &'a [bool],
    /// The candidate virtuals of each pair.
    cands: &'a [Vec<usize>],
    fitted: &'a FitTiles<'a>,
    source: &'a dyn TileSource,
    /// Behind [`PairStage::source`], where the integrals are not made tile by tile.
    rows: Option<&'a Source<'a>>,
    bounds: Option<&'a Bounds>,
    energies: (&'a [f64], &'a [f64]),
}

/// The blocks of a pair, `max|g|` and the largest value its gate reads.
type PairDone = (Vec<PairBlock>, Option<(f64, f64)>);

impl PairStage<'_> {
    /// Whether nothing of pair `px` can be kept: its integrals are bounded below the
    /// cutoff with their Fock couplings, and the occupied gate gives it no weight.
    fn is_empty(&self, px: usize, weights: Option<&OccupiedWeights>) -> bool {
        self.bounds.is_some_and(|b| {
            proved_empty(b.g[px], self.input.cut.floor(), b.fock)
                && weights.is_none_or(|w| w.virtuals(self.unique[px]).is_empty())
        })
    }

    /// The candidates of any of the pairs `pxs`.
    fn candidates(&self, pxs: &[usize]) -> Vec<usize> {
        sorted_union(pxs.iter().map(|&px| self.cands[px].iter().copied()))
    }

    /// The partners from the first to the last of the pairs `pxs` of one occupied.
    fn partners(&self, pxs: &[usize]) -> Range<usize> {
        self.unique[pxs[0]].1..self.unique[pxs[pxs.len() - 1]].1 + 1
    }

    /// The blocks of the pairs `pxs`: one, or several of one [`Tiles::runs`].
    fn pairs(&self, pxs: &[usize], gate: &Gate<'_>) -> Result<Vec<PairDone>, FerricError> {
        let (i, j) = self.unique[pxs[0]];
        let on = self.candidates(pxs);
        let g = match gate {
            // whole pairs: no need to go over the tiles
            Some(_) if self.rows.is_some() => {
                let partners = self.partners(pxs);
                let mut g = self.source.row(i, partners, (&on, &on))?;
                if i == j {
                    mirror_lower(&mut g);
                }
                g
            }
            Some((tiles, _)) => tiles.square(i, self.partners(pxs), &on)?,
            None => {
                let near = self.source.gathered((&[i], &[j]), &on, Copies::OffMemory)?;
                let source = near.as_deref().unwrap_or(self.source);
                let mut g = source.row(i, j..j + 1, (&on, &on))?;
                if i == j {
                    mirror_lower(&mut g);
                }
                g
            }
        };
        if let &[px] = pxs {
            return Ok(vec![self.pair(px, g, gate)]);
        }
        let square = |px: usize| {
            let (w, n) = (self.unique[px].1 - j, on.len());
            let g = g.slice(s![.., w * n..(w + 1) * n]);
            let cand = &self.cands[px];
            match cand.len() == n {
                true => g.to_owned(),
                false => {
                    let at = |a: &usize| on.partition_point(|x| x < a);
                    let at: Vec<usize> = cand.iter().map(at).collect();
                    Array2::from_shape_fn((at.len(), at.len()), |(r, c)| g[(at[r], at[c])])
                }
            }
        };
        let of = |&px: &usize| self.pair(px, square(px), gate);
        Ok(pxs.iter().map(of).collect())
    }

    /// The blocks of pair `px` from its integrals on its candidates.
    fn pair(&self, px: usize, g: Array2<f64>, gate: &Gate<'_>) -> PairDone {
        let ((i, j), cand) = (self.unique[px], &self.cands[px]);
        let PairFitInput {
            spaces,
            cut,
            fock_screen,
            pre,
            ..
        } = self.input;
        let audit = (pre.pair_skip == PairSkip::Audit).then(|| self.largest(&g, (i, j), cand));
        let term = gate
            .as_ref()
            .map(|(_, w)| OccupiedTerm::Weights(w.on((i, j), cand)));
        let (fo, fv) = self.energies;
        let blocks = pair_blocks_in_reach(
            (i, j),
            &g,
            (cand, &pair_reach(pre.reach.as_ref(), (i, j), cand)),
            (&spaces.f_vv, fo, fv),
            (cut, &spaces.near),
            fock_screen,
            term,
        );
        (blocks, audit)
    }

    /// `max|g|` and the largest value the retention test reads.
    fn largest(&self, g: &Array2<f64>, (i, j): (usize, usize), cand: &[usize]) -> (f64, f64) {
        let most = |g: &Array2<f64>| g.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let (fo, fv) = self.energies;
        let gate = match self.input.fock_screen {
            Some(kappa) if self.input.cut.floor() > 0.0 => {
                let f_vv = &self.input.spaces.f_vv;
                let dressed =
                    crate::ragged::fock_dressed_gate(g, cand, f_vv, fo[i], fo[j], fv, kappa);
                most(&dressed)
            }
            _ => most(g),
        };
        (most(g), gate)
    }

    /// Bytes the pairs `pxs` hold at once beside their blocks.
    fn pair_bytes(&self, pxs: &[usize], gate: &Gate<'_>) -> PairBytes {
        let on = self.candidates(pxs);
        let (i, partners) = (self.unique[pxs[0]].0, self.partners(pxs));
        let (n, run) = (on.len(), partners.len());
        let squares = gate_squares(self.input.cut.floor(), self.input.fock_screen.is_some());
        // beside the product of a block of virtuals its copy, and that of the mirror block
        let made = match gate {
            _ if self.rows.is_some() => match self.rows {
                Some(Source::Kept(kept)) => kept.pair_bytes((i, partners)),
                _ => 0.into(),
            },
            Some((tiles, _)) if tiles.n_kept() == tiles.n_tiles() => 0.into(),
            Some((tiles, _)) => {
                let (block, wide) = (tiles.block(), tiles.whole_blocks(&on));
                let made = self.fitted.pair_bytes((i, partners), &wide, block);
                made.map(|made| made + 2 * 8 * run * block * block)
            }
            None => self.fitted.pair_bytes((i, partners), &on, n),
        };
        made.map(|made| 8 * run * n * n + made.max(8 * squares * n * n))
    }

    /// Bytes the integrals `rows` and the blocks made from them take at most. Those of an
    /// occupied go once the products that are made at once with its last pair are done.
    fn beside_rows(&self, rows: &[Vec<PairBlocks>]) -> usize {
        let none: Gate<'_> = None;
        let here = |px: &usize| self.mine[*px];
        let pairs: Vec<usize> = (0..self.unique.len()).filter(here).collect();
        let one = pairs.iter().map(|&px| self.pair_bytes(&[px], &none).held);
        let one = one.max();
        let mut kept: usize = rows.iter().flatten().map(PairBlocks::bytes).sum();
        let mut upto = vec![0];
        for &px in &pairs {
            upto.push(upto[upto.len() - 1] + self.block_bytes(px));
        }
        let mut most = 0;
        for (k, row) in rows.iter().enumerate() {
            let done = pairs.partition_point(|&px| self.unique[px].0 <= k);
            let done = (done + RUNS_AT_ONCE * PARTNERS).min(pairs.len());
            most = most.max(kept + upto[done]);
            kept -= row.iter().map(PairBlocks::bytes).sum::<usize>();
        }
        most + one.unwrap_or(0)
    }

    /// Whether the integrals `rows` never take more beside the blocks than the strips and
    /// the largest pair do without them. No run is refused then for its blocks that would
    /// not be without `rows`, however loose the bound of [`PairStage::beside_rows`].
    /// `strictly`: nor do the integrals take more than the strips they replace.
    fn rows_are_less(&self, rows: &[Vec<PairBlocks>], strips: &[usize], strictly: bool) -> bool {
        let none: Gate<'_> = None;
        let here = (0..self.unique.len()).filter(|&px| self.mine[px]);
        let one = |px: usize| {
            let n = self.cands[px].len();
            let made = self.pair_bytes(&[px], &none).refused_for;
            let squares = gate_squares(self.input.cut.floor(), self.input.fock_screen.is_some());
            (made, 8 * (1 + squares) * n * n)
        };
        let (made, copied) = here
            .map(one)
            .fold((0, 0), |(x, y), (a, b)| (x.max(a), y.max(b)));
        let first = match strictly {
            true => (copied.saturating_sub(made), 0),
            false => (copied, made),
        };
        let of = |row: &Vec<PairBlocks>| row.iter().map(PairBlocks::bytes).sum();
        never_more(&rows.iter().map(of).collect::<Vec<usize>>(), strips, first)
    }

    /// Bytes the blocks of pair `px` hold at most, with all its candidates kept.
    fn block_bytes(&self, px: usize) -> usize {
        let (cand, nv) = (&self.cands[px], self.input.spaces.nv);
        let reach = pair_reach(self.input.pre.reach.as_ref(), self.unique[px], cand);
        pair_bytes(cand.len(), nv, n_shifts(self.input.cut, cand.len(), &reach))
    }
}

/// The virtuals in blocks for the tiles of the gate, and the partners of one product.
/// A tile, one of its products and the columns it reads of strips and fits on disk stay
/// within [`tile_cap`], and so do the squares of the partners. What is left for them is
/// that of [`InMemory`]: the blocks must not follow the storage.
fn gate_blocks(
    source: &dyn TileSource,
    input: &PairFitInput<'_>,
    (budget, strips, in_memory): (usize, usize, InMemory),
) -> (Vec<Vec<usize>>, usize) {
    let nv = input.spaces.nv;
    let copies = |w: usize| 2 * (strips / nv.max(1)) * (2 * w).min(nv);
    let row = |w: usize| match &input.pre.stripe {
        Some(s) => {
            s.ctx
                .all_reduce_extremes(source.row_bytes(PARTNERS, w) as f64)
                .0 as usize
        }
        None => source.row_bytes(PARTNERS, w),
    };
    let one = |w: usize| row(w) + copies(w);
    let held = in_memory.bytes(strips) + input.pre.metric_blocks.bytes();
    let cap = tile_cap(strips, budget.saturating_sub(held));
    let cap = match &input.pre.stripe {
        Some(s) => s.ctx.all_reduce_extremes(cap as f64).1 as usize,
        None => cap,
    };
    let mut run = PARTNERS;
    while run > 1 && 8 * run * nv * nv > cap {
        run /= 2;
    }
    let pairs = input.pre.keep.iter().filter(|&&keep| keep).count();
    let blocks = virtual_blocks(&input.spaces.near, (pairs, nv), one, cap);
    (blocks, run)
}

/// The occupied gate over the pairs of every rank. `room`: the resident bytes and the
/// budget its tiles are kept within, `None` where the source holds the integrals.
fn occupied_gate<'a>(
    source: &'a dyn TileSource,
    input: &PairFitInput<'_>,
    (pairs, reach): (&[(usize, usize)], Option<&Array2<f64>>),
    energies: (&[f64], &[f64]),
    (kappa, blocks, run): (f64, Vec<Vec<usize>>, usize),
    room: Option<(usize, usize)>,
) -> Result<Gate<'a>, FerricError> {
    let no = input.spaces.no;
    let ranks = input.pre.stripe.as_ref().map(|s| s.ctx);
    let mut tiles = Tiles::new(source, blocks, (no, 2 * pairs.len()), run);
    if let Some(ranks) = &ranks {
        tiles.join(ranks);
    }
    // copies of strips in memory only make the products faster
    if let Some((resident, budget)) = room.filter(|_| input.pre.strips_in_memory() > 0) {
        if resident + tiles.made_bytes() > budget {
            tiles.copy_only_off_memory();
        }
    }
    let keep = match room {
        Some((resident, budget)) => kept_within(&mut tiles, resident, decided_by(budget)),
        None => Ok(0),
    };
    let keep = agree_on_stripe(input.dcfg, "the tiles of the occupied gate", keep)?;
    let gate = GateInput {
        f_oo: &input.spaces.f_oo,
        energies,
        near: &input.spaces.near,
        cut: input.cut,
        kappa,
        pairs,
        reach,
        ranks,
    };
    let weights = gate.weights(&mut tiles, keep)?;
    Ok(Some((tiles, weights)))
}

/// Stage 5: per pair slot the blocks this rank made, and the most bytes that the strips,
/// the metric, the fits and integrals in memory, the blocks and one run of pairs held.
pub(super) fn pair_slots(
    input: PairFitInput<'_>,
    budget: usize,
    stats: &mut DirectStats,
) -> Result<(Vec<crate::ragged_transport::Slot>, usize), FerricError> {
    let PairFitInput {
        pre, dfbs, spaces, ..
    } = input;
    let no = spaces.no;
    let unique = kept_pairs(&pre.keep, no);
    let mine: Vec<bool> = match &pre.stripe {
        Some(s) => s.mine.clone(),
        None => vec![true; unique.len()],
    };
    let fo: Vec<f64> = spaces.f_oo.diag().to_vec();
    let fv: Vec<f64> = spaces.f_vv.diag().to_vec();
    let cands = candidates(&input, (&unique, &mine), stats);
    let cands = agree_on_stripe(input.dcfg, "the candidates of the pairs", cands)?;

    let mut clock = Instant::now();
    let inputs = StripInputs {
        strips: &pre.strips,
        metric: &pre.metric_blocks,
        dims: dfbs.shell_dims(),
        offsets: dfbs.shell_offsets(),
    };
    let later = later_partners(no, &unique, &mine);
    let resident = pre.strips_in_memory() + pre.metric_blocks.bytes();
    let strips = agreed_strips(pre);
    let in_memory = InMemory::within(budget, &stats.memory, strips);
    // before the tiles, which the ranks add up
    let fits = frames(&inputs, &pre.fit_dom, &later).and_then(|frames| {
        let blocks = stats.memory.pair_block_bytes + stats.memory.pair_scratch_bytes;
        placed(inputs, frames, (resident, blocks), (budget, in_memory))
    });
    let fits = agree_on_stripe(input.dcfg, "the local fits", fits)?;
    let (fits, why) = fits;
    let resident = match fits.tier() {
        Tier::Memory => resident + fits.bytes(),
        _ => resident,
    };
    stats.pair_fit_s[0] += lap(&mut clock);
    stats.n_pairs_here = mine.iter().filter(|&&m| m).count();
    stats.fit_bytes = fits.bytes();

    stats.pair_skip = pre.pair_skip;
    let bounds = pair_bounds(&input, &inputs, &fits, (&unique, &mine));
    let bounds = agree_on_stripe(input.dcfg, "the bounds of the pairs", bounds)?;
    stats.t_pair_skip_s = lap(&mut clock);
    let made_for_bounds = fits.solves();
    let mut pairs = PairsHere {
        no,
        on: vec![false; no * no],
        reach: gate_reach(&input),
    };
    for (px, &(i, j)) in unique.iter().enumerate() {
        let none =
            pre.pair_skip == PairSkip::On && bounds.as_ref().is_some_and(|b| b.g[px] <= NEGLIGIBLE);
        pairs.on[i * no + j] = mine[px] && !none;
    }
    let fitted = FitTiles {
        inputs: &inputs,
        fits: &fits,
        scale: input.scale,
    };
    let made = DirectTiles {
        source: &fitted,
        pairs: &pairs,
    };
    let kappa = occupied_kappa(input.cut, input.fock_screen).filter(|_| no > 1);
    let gated = kappa.map(|kappa| {
        let (blocks, run) = gate_blocks(&made, &input, (budget, strips, in_memory));
        (kappa, blocks, run)
    });
    let mut stage = PairStage {
        input,
        unique: &unique,
        mine: &mine,
        cands: &cands,
        fitted: &fitted,
        source: &made,
        rows: None,
        bounds: bounds.as_ref(),
        energies: (&fo, &fv),
    };
    let blocks = gated.as_ref().map(|(_, blocks, _)| blocks.as_slice());
    let screened = blocks.is_some() && !input.dcfg.exact_gate;
    let table = match screened {
        true => sketched_pairs(&stage, &pairs, &later, (resident, budget)).map(Some),
        false => {
            may_hold_whole(&stage).map(|may| may.then(|| (whole_pairs(&stage, &pairs, blocks), 0)))
        }
    };
    let table = agree_on_stripe(input.dcfg, "the estimates of the integrals", table)?;
    let mut most = resident + table.as_ref().map_or(0, |t| t.1);
    let product = |tiles: &FitTiles<'_>, (k, j, on): Pair<'_>| {
        let (source, pairs): (&dyn TileSource, _) = (tiles, &pairs);
        DirectTiles { source, pairs }.row(k, j..j + 1, on)
    };
    let rows = match &table {
        None => Ok(None),
        Some((rows, _)) if screened => {
            placed_rows(&stage, rows, &product, (resident, budget)).map(Some)
        }
        Some((rows, _)) => {
            held_rows(&stage, rows, &product, (resident, budget)).map(|rows| rows.map(Source::Held))
        }
    };
    let rows = agree_on_stripe(input.dcfg, "the integrals of the pairs", rows)?;
    let resident = match &rows {
        Some(rows) => {
            stage.source = rows.tiles();
            stage.rows = Some(rows);
            let (left, made) = rows.beside(pre, (&fits, resident));
            stats.pair_scratch_bytes_max = made;
            most = most.max(resident + made);
            left
        }
        None => resident,
    };
    let parts = rows.as_ref().and_then(Source::blocks);
    let once = made_for_bounds == 0 && !screened && parts.is_some_and(|n| n <= 1);
    stats.fits_kept = fits.tier() != Tier::Recompute || once;
    if let Some(why) = why.filter(|_| !stats.fits_kept) {
        say_made_again(budget, parts, &why);
    }
    let here = unique.iter().zip(&mine).filter(|&(_, &m)| m);
    let own: Vec<(usize, usize)> = here.map(|(&ij, _)| ij).collect();
    let mut gate = None;
    if let Some(gated) = gated {
        let reach = pairs.reach.as_ref();
        let room = rows.is_none().then_some((resident, budget));
        gate = occupied_gate(stage.source, &input, (&own, reach), (&fo, &fv), gated, room)?;
        let held = gate.as_ref().map_or(0, |(t, w)| w.peak_bytes(t));
        most = most.max(resident + held);
    }
    stats.pair_fit_s[1] += lap(&mut clock);

    let (done, pairs_most) = all_pairs(&stage, &mut gate, (resident, budget), stats)?;
    let most = most.max(pairs_most);
    stats.pair_fit_s[2] += lap(&mut clock);
    stats.n_fit_solves += fits.solves();
    if let Some(b) = &bounds {
        audit_bounds(b, &done, stats);
    }
    Ok((done.into_iter().map(|d| d.map(|d| d.0)).collect(), most))
}

/// The factors of the integrals in the occupied gate: those of the pairs, or 1 on the
/// virtual domains and 0 off them where those are sharp.
fn gate_reach(input: &PairFitInput<'_>) -> Option<Array2<f64>> {
    let (pre, spaces) = (input.pre, input.spaces);
    if pre.reach.is_some() || input.dcfg.virt_extent().is_none() {
        return pre.reach.clone();
    }
    let mut s = Array2::<f64>::zeros((spaces.no, spaces.nv));
    for (i, dom) in pre.virt_dom.iter().enumerate() {
        dom.iter().for_each(|&a| s[(i, a)] = 1.0);
    }
    Some(s)
}

/// The Schwarz screen of the virtual candidates: `q_ia = √(b_iaᵀ V_{D_i D_i}⁻¹ b_ia)`
/// over the fit domain of i, times the root of the scale, and its largest value
/// over the virtuals; `a` stays in C_ij iff `scale·q_ia·qmax_j ≥ κε` or
/// `scale·q_ja·qmax_i ≥ κε`. Both Eq-8 orientations, Cauchy–Schwarz-exact on a global
/// Gram fit. The integrals of the robust local fits differ from those of a global fit by a
/// product of two fit errors, which this bound does not have. An occupied without
/// a strip on this rank has an empty `q` and `qmax = 0`.
fn schwarz_screen(
    input: &PairFitInput<'_>,
    no: usize,
    scale: f64,
) -> Result<(Vec<Vec<f64>>, Vec<f64>), FerricError> {
    let pre = input.pre;
    let inputs = StripInputs {
        strips: &pre.strips,
        metric: &pre.metric_blocks,
        dims: input.dfbs.shell_dims(),
        offsets: input.dfbs.shell_offsets(),
    };
    let of = |i: usize| -> Result<Vec<f64>, FerricError> {
        let cols = &pre.strips[i].cols;
        if cols.is_empty() {
            return Ok(Vec::new());
        }
        let shells = &pre.fit_dom[i].shells;
        let v = inputs.metric(shells, shells)?;
        let mut b = Array2::<f64>::zeros((v.nrows(), cols.len()));
        inputs.integrals(i, (shells, cols), b.view_mut())?;
        let mut c = b.clone();
        CholeskyFactor::of(v)?.solve_in_place(c.view_mut())?;
        let columns = b.columns().into_iter().zip(c.columns());
        Ok(columns
            .map(|(b, c)| (scale.abs() * b.dot(&c)).max(0.0).sqrt())
            .collect())
    };
    let one = |(k, st): (usize, &Strip)| {
        let read = inputs.off_memory_bytes(&[k], st.cols.len()).1;
        read + 16 * st.len() + 8 * st.rows.len() * st.rows.len()
    };
    let one = pre.strips.iter().enumerate().map(one).max().unwrap_or(0);
    let budget = input.gate.map_or(usize::MAX, |g| g.budget_bytes);
    let resident = pre.strips_in_memory() + pre.metric_blocks.bytes();
    let width = WorkerWidth::beside(one, resident, budget);
    let mut q = vec![Vec::new(); no];
    let what = "local MP2 Schwarz screen of the virtuals";
    Exec::kernel().try_tiles(what, no, width, || (), |_, i| of(i), |i, x| q[i] = x)?;
    let most = |q: &Vec<f64>| q.iter().copied().fold(0.0, f64::max);
    let qmax = q.iter().map(most).collect();
    Ok((q, qmax))
}

/// [`pair_candidates`] with the Schwarz screen of `virt_schwarz_kappa`.
fn candidates(
    input: &PairFitInput<'_>,
    (unique, mine): (&[(usize, usize)], &[bool]),
    stats: &mut DirectStats,
) -> Result<Vec<Vec<usize>>, FerricError> {
    let (pre, eps) = (input.pre, input.cut.floor());
    let kappa_eps = input.dcfg.virt_schwarz_kappa.filter(|_| eps > 0.0);
    let kappa_eps = kappa_eps.map(|k| k * eps);
    if kappa_eps.is_some() && input.fock_screen.is_some() {
        // The κ candidate screen bounds the BARE integrals (the Eq-8 mask);
        // the Fock-dressed gate can keep a virtual it drops, and its Fock
        // sums would run over the screened set only (book ch. 13,
        // §amplitude-lmp2-fock-screen-candidates).
        return Err(FerricError::General(
            "lmp2_direct: virt_schwarz_kappa is a Schwarz bound on the plain Eq-8 mask and \
             can drop virtuals the Fock screen keeps; set fock_screen = false to use it, \
             or leave virt_schwarz_kappa unset"
                .into(),
        ));
    }
    let (no, scale) = (input.spaces.no, input.scale);
    let q = match kappa_eps {
        None => None,
        Some(_) => {
            // an occupied without a strip here has none
            let solved = pre.strips.iter().filter(|st| !st.cols.is_empty());
            stats.n_fit_solves += solved.count();
            Some(schwarz_screen(input, no, scale)?)
        }
    };
    let cands = pair_candidates(
        unique,
        &pre.virt_dom,
        &pre.strips,
        q.as_ref(),
        kappa_eps,
        Some(mine),
    );
    let n = mine.iter().filter(|&&m| m).count().max(1);
    stats.virt_cand_mean = cands.iter().map(Vec::len).sum::<usize>() as f64 / n as f64;
    stats.virt_cand_max = cands.iter().map(Vec::len).max().unwrap_or(0);
    Ok(cands)
}

/// The blocks of every pair of this rank, [`RUNS_AT_ONCE`] products at a time.
/// Kept tiles go as soon as the blocks need their memory, the strip of an occupied in
/// memory once its pairs are done, and so do the weights of a pair. The weights refuse no
/// run, but count for all else.
fn all_pairs(
    stage: &PairStage<'_>,
    gate: &mut Gate<'_>,
    (resident, budget): (usize, usize),
    stats: &mut DirectStats,
) -> Result<(Vec<Option<PairDone>>, usize), FerricError> {
    let mut need = 0;
    let mut done: Vec<Option<PairDone>> = stage.unique.iter().map(|_| None).collect();
    let mut todo: Vec<usize> = Vec::new();
    let mut proved = vec![false; done.len()];
    for px in (0..stage.unique.len()).filter(|&px| stage.mine[px]) {
        let empty = stage.is_empty(px, gate.as_ref().map(|(_, w)| w));
        stats.n_pairs_proved_empty += usize::from(empty);
        proved[px] = empty;
        let skipped = empty && stage.input.pre.pair_skip == PairSkip::On;
        match skipped || stage.cands[px].is_empty() {
            true => done[px] = Some((Vec::new(), None)),
            false => todo.push(px),
        }
    }
    // strips that a failed disk leaves in memory do not refuse the run, nor do the integrals
    // that take their place
    let held = stage.rows.and_then(Source::held);
    let in_place = held.map_or(0, PairRows::bytes);
    let strips = stage.input.pre.over;
    let strips = strips.map(|_| stage.input.pre.strips_in_memory() + in_place);
    let charge = BlockCharge {
        budget_bytes: stage.input.gate.map_or(usize::MAX, |g| g.budget_bytes),
        base_bytes: AtomicUsize::new(resident - strips.unwrap_or(0)),
        est: stats.memory,
        scratch: AtomicUsize::new(0),
        ragged: AtomicUsize::new(0),
        vectors: AtomicUsize::new(0),
        tripped: Mutex::new(None),
    };
    // the pairs of one product stay together
    let unique = stage.unique;
    let product = |px: usize| match gate.as_ref() {
        Some((tiles, _)) => (unique[px].0, tiles.run_of(unique[px]).start),
        None => unique[px],
    };
    let runs: Vec<&[usize]> = todo.chunk_by(|&p, &q| product(p) == product(q)).collect();
    let (mut resident, mut first) = (resident, 0);
    for runs in runs.chunks(RUNS_AT_ONCE) {
        stats.n_pair_waves += 1;
        // the pairs come in the order of their first occupied, which has the lower index:
        // no strip of a lower one is read again
        let next = unique[runs[0][0]].0;
        let past = &stage.input.pre.strips[first..next.max(first)];
        let gone: usize = past.iter().map(Strip::forget).sum();
        let gone_too = |rows: &PairRows| (first..next.max(first)).map(|k| rows.forget(k)).sum();
        let gone = gone + held.map_or(0, gone_too);
        first = next.max(first);
        resident -= gone;
        if strips.is_none() {
            charge.base_bytes.fetch_sub(gone, Ordering::Relaxed);
        }
        let blocks: usize = runs
            .iter()
            .copied()
            .flatten()
            .map(|&px| stage.block_bytes(px))
            .sum();
        let weights = gate.as_ref().map_or(0, |(_, w)| w.bytes());
        let held = resident + weights + charge.ragged.load(Ordering::Relaxed);
        let most = |runs: &[&[usize]], gate: &Gate<'_>| {
            let bytes = runs.iter().map(|pxs| stage.pair_bytes(pxs, gate));
            bytes.fold(PairBytes::default(), PairBytes::max)
        };
        let mut one = most(runs, gate);
        let kept = gate.as_ref().map_or(0, |(tiles, _)| tiles.kept_bytes());
        if let Some((tiles, _)) = gate {
            if kept > 0 && held + kept + blocks + one.held > budget {
                tiles.release();
                one = most(runs, gate);
            }
        }
        // pair by pair where the budget may have no room for a product of several: the same
        // integrals, and more of them are made or read twice
        let mut runs = runs.to_vec();
        if held + blocks + one.held > budget {
            runs = runs.iter().flat_map(|pxs| pxs.chunks(1)).collect();
            one = most(&runs, gate);
        }
        let kept = gate.as_ref().map_or(0, |(tiles, _)| tiles.kept_bytes());
        let width = WorkerWidth::beside(one.held, held + kept + blocks, budget);
        stats.pair_scratch_bytes_max = stats.pair_scratch_bytes_max.max(one.held);
        let at_once = width.width.min(RUNS_AT_ONCE);
        stats.pair_products_at_once = match stats.pair_products_at_once {
            0 => at_once,
            fewest => fewest.min(at_once),
        };
        charge.scratch.store(one.refused_for, Ordering::Relaxed);
        Exec::kernel().try_tiles(
            "lmp2_direct pairs at once",
            runs.len(),
            width,
            || (),
            |_, r| stage.pairs(runs[r], gate),
            |r, pairs| {
                for (&px, (blocks, audit)) in runs[r].iter().zip(pairs) {
                    let slot = vec![(px, blocks)];
                    charge.charge(&slot);
                    let blocks = slot.into_iter().next().map(|s| s.1).unwrap_or_default();
                    stats.n_pairs_empty += usize::from(blocks.is_empty());
                    let wrong = proved[px] && !blocks.is_empty();
                    stats.pair_skip_audit_violations += usize::from(wrong);
                    done[px] = Some((blocks, audit));
                }
            },
        )?;
        let ragged = charge.ragged.load(Ordering::Relaxed);
        need = need.max(resident + weights + kept + one.held + ragged);
        if let Some((_, w)) = gate.as_mut() {
            let done = runs.iter().copied().flatten();
            done.for_each(|&px| w.forget(unique[px]));
        }
        if charge.is_tripped() {
            break;
        }
    }
    let tripped = charge.tripped.into_inner();
    let why = tripped.unwrap_or_else(std::sync::PoisonError::into_inner);
    match why {
        Some(why) => Err(FerricError::MemoryExhausted(why)),
        None => Ok((done, need)),
    }
}

/// The counters of the bounds, and with [`PairSkip::Audit`] how close the pairs come
/// to them.
fn audit_bounds(bounds: &Bounds, done: &[Option<PairDone>], stats: &mut DirectStats) {
    stats.n_pair_skip_bounded = bounds.g.iter().filter(|g| g.is_finite()).count();
    for (px, d) in done.iter().enumerate() {
        let Some((_, Some((g, gate)))) = d else {
            continue;
        };
        let bound = bounds.g[px];
        if !bound.is_finite() {
            continue;
        }
        stats.pair_skip_audit_n += 1;
        let ratio = |x: f64, most: f64| if x == 0.0 { 0.0 } else { x / most };
        let of = &mut stats.pair_skip_audit_max_ratio;
        *of = of.max(ratio(*g, bound));
        let of = &mut stats.pair_skip_audit_gate_max_ratio;
        *of = of.max(ratio(*gate, gate_bound(bound, bounds.fock)));
    }
}
