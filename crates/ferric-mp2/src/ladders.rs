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

use ndarray::Array2;

use crate::lmp2_direct::{OoGram, PpFitted};
use crate::ragged::{gather_into, Ragged};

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

/// Add the hh ladder (`oo`, when given) and the pp ladder (`pp`) applied to
/// `t` into `r`, the blocks `first..first + r.len()` of the output, then
/// pattern-project every block of `r`; `flops` gets the ladder multiply-adds.
///
/// Each output block is computed and added wholly inside ONE rayon task keyed
/// by the OUTPUT pair (disjoint writes only), with the serial loop's per-block
/// arithmetic order: deterministic and bit-identical under any schedule. As
/// many tasks run at once as the memory budget has room for.
pub fn apply_ladders_into(
    rg: &Ragged,
    t: &[Array2<f64>],
    oo: Option<&OoGram>,
    pp: &PpSource<'_>,
    first: usize,
    r: &mut [Array2<f64>],
    flops: &mut u64,
) {
    let sources = rg.ordered();
    let scratch = (first..first + r.len())
        .map(|p| pp.apply_bytes(rg, p))
        .max()
        .unwrap_or(0);
    let mut counts = vec![0u64; r.len()];
    let jobs: Vec<_> = r.iter_mut().zip(&mut counts).enumerate().collect();
    crate::pair_product::run(
        scratch,
        jobs,
        |(k, (out, count)): (usize, (&mut Array2<f64>, &mut u64))| {
            let p = first + k;
            let pb = &rg.pairs[p];
            let mut rp = Array2::<f64>::zeros((pb.da.len(), pb.db.len()));
            let mut fl = 0u64;
            // hh: out_ij += Σ_(k,l) (ik|jl) · gather(T_kl). For a FIXED
            // output (i,j), sum over the ordered source pairs (k,l) with a
            // nonzero OOOO coefficient. Every output scans the same sources
            // but writes only into ITS rp. The virtuals of a pair's rows and
            // columns are the same (swap-closed masks), so the stored block
            // places the transposed amplitudes too.
            if let Some(oo) = oo {
                for src in &sources {
                    let coeff = oo.coeff(pb.i, src.i, pb.j, src.j);
                    if coeff == 0.0 {
                        continue;
                    }
                    let from = &rg.pairs[src.p];
                    gather_into(&mut rp, from, pb, coeff, &src.of(t), &mut fl);
                }
            }
            match pp {
                PpSource::None => {}
                PpSource::GlobalWhitened { bvv_t: bvv, nv } => {
                    let nv = *nv;
                    let naux = bvv.nrows();
                    let (da, db) = (&pb.da, &pb.db);
                    let (nda, ndb) = (da.len(), db.len());
                    let mut ba = Array2::<f64>::zeros((naux, nda * nda));
                    for (ra, &a) in da.iter().enumerate() {
                        for (rc, &c) in da.iter().enumerate() {
                            ba.column_mut(ra * nda + rc).assign(&bvv.column(a * nv + c));
                        }
                    }
                    let mut bb = Array2::<f64>::zeros((naux, ndb * ndb));
                    for (cb, &b) in db.iter().enumerate() {
                        for (cd, &d) in db.iter().enumerate() {
                            bb.column_mut(cb * ndb + cd).assign(&bvv.column(b * nv + d));
                        }
                    }
                    let m = ba.t().dot(&bb); // rows (a,c), cols (b,d)
                    fl += (nda * nda * ndb * ndb * naux) as u64;
                    apply_pp_block(&mut rp, &m, nda, ndb, &t[p]);
                }
                PpSource::Fitted(factors) => {
                    let (nda, ndb) = (pb.da.len(), pb.db.len());
                    let m = factors.block(p); // rows (a,c), cols (b,d)
                    fl += (nda * nda * ndb * ndb * factors.aux_len(p)) as u64;
                    apply_pp_block(&mut rp, &m, nda, ndb, &t[p]);
                }
            }
            *out += &rp;
            pb.project(out);
            *count = fl;
        },
    );
    *flops += counts.iter().sum::<u64>();
}
