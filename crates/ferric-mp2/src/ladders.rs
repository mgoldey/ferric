//! hh / pp ladder application on the ragged pair-block pattern — the ladder
//! part of the amplitude-threshold LinLCCD matvec, shared so other ladder
//! members of the local family (a local OP-MP3) reuse it rather than copy it.
//!
//! For each OUTPUT pair `(i, j)`:
//!
//! ```text
//! hh: R_ij += Σ_(k,l) (ik|jl) · gather(T_kl)          (coefficients: OoGram)
//! pp: R_ij[a,b] += Σ_(c,d) (ac|bd) T_ij[c,d]          (source: PpSource)
//! ```
//!
//! Moved verbatim from `ferric_cc::linlccd_amplitude` (ferric-cc depends on
//! ferric-mp2, not the reverse); the per-pair arithmetic order is unchanged,
//! so LinLCCD energies are bit-identical.
//!
//! The output is streamed by pair, so it can be asked for one run of blocks
//! at a time (the PCG with its vectors on disk does). The amplitudes `t` are
//! read at random and stay in memory.

use ferric_core::error::FerricError;
use ndarray::Array2;

use crate::lmp2_direct::{OoGram, PpBatch, PpFitted};
use crate::ragged::{gather_into, PairBlock, PairRef, Ragged};

/// pp-ladder source.
pub enum PpSource<'a> {
    /// No pp ladder (DriversOnly / Hh tiers).
    None,
    /// Licensed consistent Gram: per-pair gathers from ONE whitened global
    /// Bvv `(naux, nv²)` — provably structured, the original path.
    GlobalWhitened {
        /// Whitened `B_vv`, `(naux, nv²)`, column `a·nv + c`.
        bvv_t: &'a Array2<f64>,
        /// Number of localized virtuals.
        nv: usize,
    },
    /// Integral-direct domain-FITTED factors, one per pair aux domain — the
    /// PSD contract here is the MEASURED one (see [`PpFitted`]'s doc for the
    /// license).
    Fitted(&'a PpFitted),
}

/// pp block application shared by both pp sources: given the pair's block
/// `m` (rows (a,c), cols (b,d)), accumulate `out[a,b] += Σ_cd m T[c,d]`.
fn apply_pp_block(rp: &mut Array2<f64>, m: &Array2<f64>, nda: usize, ndb: usize, tp: &Array2<f64>) {
    for ra in 0..nda {
        for cb in 0..ndb {
            let mut acc = 0.0;
            for rc in 0..nda {
                for cd in 0..ndb {
                    acc += m[(ra * nda + rc, cb * ndb + cd)] * tp[(rc, cd)];
                }
            }
            rp[(ra, cb)] += acc;
        }
    }
}

/// Bytes one worker holds to apply a pp ladder to a pair of `na` row and `nb`
/// column virtuals from factors with `naux` aux functions: both gathered
/// factors, the `(ac|bd)` block and the pair's output.
pub fn pp_apply_bytes(naux: usize, na: usize, nb: usize) -> usize {
    let (na2, nb2) = (na.saturating_mul(na), nb.saturating_mul(nb));
    naux.saturating_mul(na2.saturating_add(nb2))
        .saturating_add(na2.saturating_mul(nb2))
        .saturating_add(na.saturating_mul(nb))
        .saturating_mul(8)
}

impl PpSource<'_> {
    /// Bytes one worker holds to apply the ladders to pair `p` of `rg`.
    fn apply_bytes(&self, rg: &Ragged, p: usize) -> usize {
        let pb = &rg.pairs[p];
        let (na, nb) = (pb.da.len(), pb.db.len());
        match self {
            PpSource::None => 8 * na * nb,
            PpSource::GlobalWhitened { bvv_t, .. } => pp_apply_bytes(bvv_t.nrows(), na, nb),
            PpSource::Fitted(f) => pp_apply_bytes(f.aux_len(p), na, nb),
        }
    }

    /// Bytes of the factors behind the source.
    pub fn heap_bytes(&self) -> usize {
        match self {
            PpSource::None => 0,
            PpSource::GlobalWhitened { bvv_t, .. } => 8 * bvv_t.len(),
            PpSource::Fitted(f) => f.heap_bytes(),
        }
    }
}

/// `(ac|bd)` of `pb`, rows (a,c), cols (b,d), from the whitened global `B_vv`.
fn whitened_block(bvv: &Array2<f64>, nv: usize, pb: &PairBlock) -> Array2<f64> {
    let gathered = |d: &[usize]| {
        let n = d.len();
        let mut b = Array2::<f64>::zeros((bvv.nrows(), n * n));
        for (ra, &a) in d.iter().enumerate() {
            for (rc, &c) in d.iter().enumerate() {
                b.column_mut(ra * n + rc).assign(&bvv.column(a * nv + c));
            }
        }
        b
    };
    gathered(&pb.da).t().dot(&gathered(&pb.db))
}

/// What the ladders of one output pair read.
struct Ladder<'a> {
    rg: &'a Ragged,
    sources: Vec<PairRef>,
    t: &'a [Array2<f64>],
    oo: Option<&'a OoGram>,
    pp: &'a PpSource<'a>,
}

impl Ladder<'_> {
    /// Add the ladders of pair `p` to `out`, project it, and count the
    /// multiply-adds. `batch` holds the fitted factors of the pair.
    fn pair(&self, p: usize, batch: Option<&PpBatch<'_>>, out: &mut Array2<f64>) -> u64 {
        let pb = &self.rg.pairs[p];
        let mut rp = Array2::<f64>::zeros((pb.da.len(), pb.db.len()));
        let mut fl = 0u64;
        if let Some(oo) = self.oo {
            self.hh(oo, pb, &mut rp, &mut fl);
        }
        let block = match self.pp {
            PpSource::None => None,
            PpSource::GlobalWhitened { bvv_t, nv } => {
                Some((whitened_block(bvv_t, *nv, pb), bvv_t.nrows()))
            }
            PpSource::Fitted(factors) => {
                let Some(batch) = batch else {
                    unreachable!("fitted factors are applied batch by batch")
                };
                Some((factors.block_in(batch, p), factors.aux_len(p)))
            }
        };
        if let Some((m, naux)) = block {
            let (nda, ndb) = (pb.da.len(), pb.db.len());
            fl += (nda * nda * ndb * ndb * naux) as u64;
            apply_pp_block(&mut rp, &m, nda, ndb, &self.t[p]);
        }
        *out += &rp;
        pb.project(out);
        fl
    }

    /// `out_ij += Σ_(k,l) (ik|jl) · gather(T_kl)`. For a FIXED output (i,j),
    /// sum over the ordered source pairs (k,l) with a nonzero OOOO
    /// coefficient. Every output scans the same sources but writes only into
    /// ITS rp. The virtuals of a pair's rows and columns are the same
    /// (swap-closed masks), so the stored block places the transposed
    /// amplitudes too.
    fn hh(&self, oo: &OoGram, pb: &PairBlock, rp: &mut Array2<f64>, fl: &mut u64) {
        for src in &self.sources {
            let coeff = oo.coeff(pb.i, src.i, pb.j, src.j);
            if coeff == 0.0 {
                continue;
            }
            let from = &self.rg.pairs[src.p];
            gather_into(rp, from, pb, coeff, &src.of(self.t), fl);
        }
    }
}

impl PpSource<'_> {
    /// `f` on lists that together hold every pair of `range` once, each with
    /// the fitted factors its pairs read: one list, or one per panel of
    /// factors on scratch disk.
    fn for_each_batch(
        &self,
        range: std::ops::Range<usize>,
        mut f: impl FnMut(Vec<usize>, Option<&PpBatch<'_>>),
    ) -> Result<(), FerricError> {
        match self {
            PpSource::Fitted(factors) => {
                factors.for_each_batch(range, |b| f(b.pairs.clone(), Some(b)))
            }
            _ => {
                f(range.collect(), None);
                Ok(())
            }
        }
    }
}

/// Add the hh ladder (`oo`, when given) and the pp ladder (`pp`) applied to
/// `t` into `r`, the blocks `first..first + r.len()` of the output, then
/// pattern-project every block of `r`; `flops` gets the ladder multiply-adds.
///
/// Each output block is computed and added wholly inside ONE rayon task keyed
/// by the OUTPUT pair (disjoint writes only), with the serial loop's per-block
/// arithmetic order: deterministic and bit-identical under any schedule. As
/// many tasks run at once as the memory budget has room for. Fitted factors on
/// scratch disk are read a panel of aux domains at a time, and the pairs of a
/// panel run together.
///
/// # Errors
///
/// A read of the fitted factors.
pub fn apply_ladders_into(
    rg: &Ragged,
    t: &[Array2<f64>],
    oo: Option<&OoGram>,
    pp: &PpSource<'_>,
    first: usize,
    r: &mut [Array2<f64>],
    flops: &mut u64,
) -> Result<(), FerricError> {
    let ladder = Ladder {
        rg,
        sources: rg.ordered(),
        t,
        oo,
        pp,
    };
    let range = first..first + r.len();
    let scratch = range
        .clone()
        .map(|p| pp.apply_bytes(rg, p))
        .max()
        .unwrap_or(0);
    let mut counts = vec![0u64; r.len()];
    let mut slots: Vec<_> = r.iter_mut().zip(&mut counts).map(Some).collect();
    pp.for_each_batch(range, |pairs, batch| {
        // each pair with its own output block
        let jobs: Vec<_> = pairs
            .into_iter()
            .filter_map(|p| Some((p, slots[p - first].take()?)))
            .collect();
        crate::pair_product::run(scratch, jobs, |(p, (out, count))| {
            *count = ladder.pair(p, batch, out);
        });
    })?;
    *flops += counts.iter().sum::<u64>();
    Ok(())
}
