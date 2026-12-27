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
use super::*;
use crate::lmp2_pair_skip::{gate_bound, proved_empty, unit_fock_weight};
use crate::occupied_weights::{
    kept_within, mirror_lower, reach_of, tile_cap, virtual_blocks, Copies, GateInput,
    OccupiedWeights, TileSource, Tiles,
};
use crate::robust_fit::{
    column_runs, copy_runs, largest_column, least_pair_bytes, FitDomain, FitFrame, FitInputs,
    FitNorms, FitStore, FitTiles, PARTNERS,
};
use ferric_core::exec::Exec;
use ferric_core::linalg::CholeskyFactor;
use ferric_core::memory::{BudgetResolution, BudgetSource};
use ferric_tensors::store::Tier;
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

    /// Every strip is read once, for the columns asked for.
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
        for &k in occupieds {
            let from = &self.strips[k];
            if from.rows.is_empty() {
                continue;
            }
            let on = |a: &usize| from.col_pos[*a] != usize::MAX;
            let cols: Vec<usize> = virtuals.iter().copied().filter(on).collect();
            let at: Vec<usize> = cols.iter().map(|&a| from.col_pos[a]).collect();
            let mut col_pos = vec![usize::MAX; from.col_pos.len()];
            cols.iter().enumerate().for_each(|(c, &a)| col_pos[a] = c);
            strips[k] = Strip {
                b: from.columns(&at)?,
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
        let of = |st: &Strip| {
            let (rows, cols) = (st.rows.len(), st.cols.len().min(n));
            let read = st.disk.is_some();
            let read = if read {
                ColumnFile::buffer_bytes(rows, cols)
            } else {
                0
            };
            8 * rows * occupieds * cols + read
        };
        self.strips.iter().map(of).max().unwrap_or(0)
    }

    /// The strips on disk, and what they are read through.
    fn off_memory_bytes(&self, occupieds: &[usize], n: usize) -> (usize, usize) {
        let mut held = 0;
        let mut read = 0;
        for st in occupieds.iter().map(|&k| &self.strips[k]) {
            if st.disk.is_some() {
                let (rows, cols) = (st.rows.len(), st.cols.len().min(n));
                held += 8 * rows * cols;
                read = read.max(ColumnFile::buffer_bytes(rows, cols));
            }
        }
        (held, held + read)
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

    /// The positions in `of` of the virtuals in reach of `k` with any of `js`.
    fn in_reach(&self, k: usize, js: &[usize], of: &[usize]) -> Vec<usize> {
        let near = |a: usize| js.iter().any(|&j| self.near((k, j), a));
        (0..of.len()).filter(|&r| near(of[r])).collect()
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
        for js in here.chunk_by(|x, y| x + 1 == *y) {
            for js in js.chunks(PARTNERS) {
                let at_a = self.pairs.in_reach(k, js, a);
                let at_b = self.pairs.in_reach(k, js, b);
                if at_a.is_empty() || at_b.is_empty() {
                    continue;
                }
                let on = (pick(a, &at_a), pick(b, &at_b));
                let g = self
                    .source
                    .row(k, js[0]..js[0] + js.len(), (&on.0, &on.1))?;
                for (w, &j) in js.iter().enumerate() {
                    let near = |a: usize| self.pairs.near((k, j), a);
                    let of_b: Vec<usize> = (0..at_b.len()).filter(|&c| near(on.1[c])).collect();
                    for (r, _) in on.0.iter().enumerate().filter(|(_, &a)| near(a)) {
                        for &c in &of_b {
                            let to = (at_a[r], (j - first) * nb + at_b[c]);
                            out[to] = g[(r, w * at_b.len() + c)];
                        }
                    }
                }
            }
        }
        Ok(out)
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
    for (&(i, j), _) in unique.iter().zip(mine).filter(|(_, &m)| m) {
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
    let here = unique.iter().zip(&mine).filter(|(_, &m)| m);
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

/// Where the fits go beside the strips, the metric and the pair blocks: in memory,
/// on scratch disk, or made again for each reader. Never refused.
fn placed<'a>(
    inputs: StripInputs<'a>,
    frames: Vec<FitFrame>,
    (resident, blocks): (usize, usize),
    budget: usize,
) -> Result<FitStore<'a>, FerricError> {
    use ferric_core::memory::plan::{Lifetime, MemoryPlan};
    let mut plan = MemoryPlan::resolve(Some(budget), "lmp2_direct local fits");
    plan.reserve("strips and metric", resident / 8, Lifetime::Resident);
    let want = FitStore::want(&frames);
    let least = want.charged_elems(Tier::Recompute);
    let room = (budget / 8).saturating_sub(resident / 8 + least);
    // the pair blocks are a loose bound: they do not refuse a tier that is left
    let what = "pair blocks and one pair's scratch";
    plan.reserve(what, room.min(blocks / 8), Lifetime::Resident);
    let wants = std::slice::from_ref(&want);
    let tier = match crate::local_memory::decide_local_stores(&mut plan, wants) {
        Ok(placed) => placed[0].tier,
        Err(FerricError::MemoryExhausted(_)) => Tier::Recompute,
        Err(e) => return Err(e),
    };
    if tier == Tier::Disk {
        match FitStore::new(inputs, frames.clone(), tier, plan.remaining()) {
            Err(e) if !matches!(e, FerricError::MemoryExhausted(_)) => eprintln!(
                "ferric WARNING: the local fits are made again whenever they are read, with \
                 the same bits, because the scratch disk failed: {e}"
            ),
            fits => return fits,
        }
        return FitStore::new(inputs, frames, Tier::Recompute, plan.remaining());
    }
    FitStore::new(inputs, frames, tier, plan.remaining())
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
    source: &'a DirectTiles<'a>,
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
    fn pair_bytes(&self, pxs: &[usize], gate: &Gate<'_>) -> usize {
        let on = self.candidates(pxs);
        let (i, partners) = (self.unique[pxs[0]].0, self.partners(pxs));
        let (n, run) = (on.len(), partners.len());
        let squares = gate_squares(self.input.cut.floor(), self.input.fock_screen.is_some());
        // beside the product of a block of virtuals its copy, and that of the mirror block
        let made = match gate {
            Some((tiles, _)) if tiles.n_kept() == tiles.n_tiles() => 0,
            Some((tiles, _)) => {
                let (block, wide) = (tiles.block(), tiles.whole_blocks(&on));
                let made = self.fitted.pair_bytes((i, partners), &wide, block);
                made + 2 * 8 * run * block * block
            }
            None => self.fitted.pair_bytes((i, partners), &on, n),
        };
        8 * run * n * n + made.max(8 * squares * n * n)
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
/// within [`tile_cap`], and so do the squares of the partners. The strips and the fits,
/// which take at most as much, are counted wherever they are: the blocks must not
/// follow the storage.
fn gate_blocks(
    source: &dyn TileSource,
    input: &PairFitInput<'_>,
    budget: usize,
) -> (Vec<Vec<usize>>, usize) {
    let (no, nv) = (input.spaces.no, input.spaces.nv);
    let strips: usize = input.pre.strips.iter().map(|st| 8 * st.len()).sum();
    // the ranks add up tiles, so they cut the virtuals alike
    let strips = match &input.pre.stripe {
        Some(s) => s.ctx.all_reduce_extremes(strips as f64).1 as usize,
        None => strips,
    };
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
    let held = 2 * strips + input.pre.metric_blocks.bytes();
    let cap = tile_cap(strips, budget.saturating_sub(held));
    let cap = match &input.pre.stripe {
        Some(s) => s.ctx.all_reduce_extremes(cap as f64).1 as usize,
        None => cap,
    };
    let mut run = PARTNERS;
    while run > 1 && 8 * run * nv * nv > cap {
        run /= 2;
    }
    let blocks = virtual_blocks(&input.spaces.near, (no, nv), one, cap);
    (blocks, run)
}

/// The occupied gate over the pairs of every rank.
fn occupied_gate<'a>(
    source: &'a dyn TileSource,
    input: &PairFitInput<'_>,
    (pairs, reach): (&[(usize, usize)], Option<&Array2<f64>>),
    energies: (&[f64], &[f64]),
    (resident, budget): (usize, usize),
) -> Result<Gate<'a>, FerricError> {
    let no = input.spaces.no;
    let kappa = occupied_kappa(input.cut, input.fock_screen).filter(|_| no > 1);
    let Some(kappa) = kappa else {
        return Ok(None);
    };
    let ranks = input.pre.stripe.as_ref().map(|s| s.ctx);
    let (blocks, run) = gate_blocks(source, input, budget);
    let mut tiles = Tiles::new(source, blocks, no, run);
    let budget = BudgetResolution {
        bytes: budget,
        source: BudgetSource::Explicit,
    };
    let keep = kept_within(&mut tiles, resident, budget)?;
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

/// Stage 5: per pair slot the blocks this rank made, and the bytes they sit beside
/// (the strips, the metric and the fits in memory).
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
    // before the tiles, which the ranks add up
    let fits = frames(&inputs, &pre.fit_dom, &later).and_then(|frames| {
        let blocks = stats.memory.pair_block_bytes + stats.memory.pair_scratch_bytes;
        placed(inputs, frames, (resident, blocks), budget)
    });
    let fits = agree_on_stripe(input.dcfg, "the local fits", fits)?;
    let resident = match fits.tier() {
        Tier::Memory => resident + fits.bytes(),
        _ => resident,
    };
    stats.pair_fit_s[0] += lap(&mut clock);
    stats.n_pairs_here = mine.iter().filter(|&&m| m).count();
    let solved = |st: &&Strip| !st.cols.is_empty();
    stats.n_fit_solves += pre.strips.iter().filter(solved).count();
    stats.fit_bytes = fits.bytes();
    stats.fits_kept = fits.tier() != Tier::Recompute;

    stats.pair_skip = pre.pair_skip;
    let bounds = pair_bounds(&input, &inputs, &fits, (&unique, &mine));
    let bounds = agree_on_stripe(input.dcfg, "the bounds of the pairs", bounds)?;
    stats.t_pair_skip_s = lap(&mut clock);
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
    let source = DirectTiles {
        source: &fitted,
        pairs: &pairs,
    };
    let here = unique.iter().zip(&mine).filter(|(_, &m)| m);
    let own: Vec<(usize, usize)> = here.map(|(&ij, _)| ij).collect();
    let mut gate = occupied_gate(
        &source,
        &input,
        (&own, pairs.reach.as_ref()),
        (&fo, &fv),
        (resident, budget),
    )?;
    stats.pair_fit_s[1] += lap(&mut clock);

    let stage = PairStage {
        input,
        unique: &unique,
        mine: &mine,
        cands: &cands,
        fitted: &fitted,
        source: &source,
        bounds: bounds.as_ref(),
        energies: (&fo, &fv),
    };
    let done = all_pairs(&stage, &mut gate, (resident, budget), stats)?;
    stats.pair_fit_s[2] += lap(&mut clock);
    if let Some(b) = &bounds {
        audit_bounds(b, &done, stats);
    }
    Ok((done.into_iter().map(|d| d.map(|d| d.0)).collect(), resident))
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
/// Gram fit and measured escape-free against a local one at κ ≤ 1. An occupied without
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
    let one = |st: &Strip| 16 * st.len() + 8 * st.rows.len() * st.rows.len();
    let one = pre.strips.iter().map(one).max().unwrap_or(0);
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
            stats.n_fit_solves += no;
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
/// Kept tiles go as soon as the blocks need their memory.
fn all_pairs(
    stage: &PairStage<'_>,
    gate: &mut Gate<'_>,
    (resident, budget): (usize, usize),
    stats: &mut DirectStats,
) -> Result<Vec<Option<PairDone>>, FerricError> {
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
    // strips that a failed disk leaves in memory do not refuse the run
    let strips = stage
        .input
        .pre
        .over
        .map(|_| stage.input.pre.strips_in_memory());
    let charge = BlockCharge {
        budget_bytes: stage.input.gate.map_or(usize::MAX, |g| g.budget_bytes),
        base_bytes: resident - strips.unwrap_or(0),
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
    for runs in runs.chunks(RUNS_AT_ONCE) {
        stats.n_pair_waves += 1;
        let blocks: usize = runs
            .iter()
            .copied()
            .flatten()
            .map(|&px| stage.block_bytes(px))
            .sum();
        let held = resident + charge.ragged.load(Ordering::Relaxed);
        let most = |runs: &[&[usize]], gate: &Gate<'_>| {
            let bytes = runs.iter().map(|pxs| stage.pair_bytes(pxs, gate));
            bytes.max().unwrap_or(0)
        };
        let mut one = most(runs, gate);
        let kept = gate.as_ref().map_or(0, |(tiles, _)| tiles.kept_bytes());
        if let Some((tiles, _)) = gate {
            if kept > 0 && held + kept + blocks + one > budget {
                tiles.release();
                one = most(runs, gate);
            }
        }
        // pair by pair where the budget may have no room for a product of several: the same
        // integrals, and more of them are made or read twice
        let mut runs = runs.to_vec();
        if held + blocks + one > budget {
            runs = runs.iter().flat_map(|pxs| pxs.chunks(1)).collect();
            one = most(&runs, gate);
        }
        let kept = gate.as_ref().map_or(0, |(tiles, _)| tiles.kept_bytes());
        let width = WorkerWidth::beside(one, held + kept + blocks, budget);
        stats.pair_scratch_bytes_max = stats.pair_scratch_bytes_max.max(one);
        charge.scratch.store(one, Ordering::Relaxed);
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
        if charge.is_tripped() {
            break;
        }
    }
    let tripped = charge.tripped.into_inner();
    let why = tripped.unwrap_or_else(std::sync::PoisonError::into_inner);
    match why {
        Some(why) => Err(FerricError::MemoryExhausted(why)),
        None => Ok(done),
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
