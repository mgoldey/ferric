//! Panelled building blocks shared by the RI amplitude methods: dressed RI
//! factors as `Panels` (in memory, on disk, or recomputed), and the
//! contractions that read a stored or recomputed tensor one panel at a time.
//!
//! A method supplies shapes and producers; these pieces do the panel loops,
//! so every method gets the four access paths of [`ferric_tensors::store`]
//! with the same arithmetic. The closed-shell RI OP-MP3
//! ([`crate::opmp3_closed_shell`]) is the first user; the pair-packed pp
//! ladder that reads such panels is [`crate::packed_ladder`]'s
//! `ri_ladder_bare_store_into`.
//!
//! # Bits
//!
//! Every panel loop here k-blocks its sum by the panel rows, which the
//! caller fixes from (shape, budget). A tensor read in one panel gives the
//! bits of the plain GEMM over the whole tensor; any panel width gives the
//! same bits on every tier.

use crate::mo_factors::{DressStream, MoPair};
use crate::rimp2::{mo_transform_rows, DressRows, MO_STREAM_CHUNK};
use crate::u_mp3_eri::gemm_acc;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::zeros_huge_paged;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_tensors::store::{
    decide_all_with, PanelStore, Panels, Residency, StoragePolicy, StoreWant, Tier,
};
use ndarray::{s, Array2, Array3, ArrayView2, ArrayViewMut2};

/// `r`, or in memory for an empty tensor, where it costs nothing and needs
/// no scratch file.
pub fn placed(rows: usize, cols: usize, r: Residency) -> Residency {
    if rows * cols == 0 {
        Residency::memory(r.panel_rows)
    } else {
        r
    }
}

fn depth(t: Tier) -> u8 {
    match t {
        Tier::Memory => 0,
        Tier::Disk => 1,
        Tier::Recompute => 2,
    }
}

/// The deepest tiers `policy` may leave the wants at: one candidate per
/// policy, two under [`StoragePolicy::Auto`] (every movable want on disk,
/// when the scratch has room for all of them; and the recomputable ones
/// recomputed, the rest on disk if there is room). The cheapest is not
/// always the deepest: a recomputed store holds its producer's scratch.
fn floor_candidates(
    wants: &[StoreWant],
    policy: StoragePolicy,
    disk_free: Option<u64>,
) -> Vec<Vec<Tier>> {
    let room = |pick: &dyn Fn(&StoreWant) -> bool| {
        let need: u64 = wants
            .iter()
            .filter(|w| pick(w))
            .map(|w| {
                (w.rows as u64)
                    .saturating_mul(w.cols as u64)
                    .saturating_mul(8)
            })
            .sum();
        disk_free.is_none_or(|f| ferric_tensors::store::scratch::disk_fits(need, f))
    };
    let all = |f: &dyn Fn(&StoreWant) -> Tier| wants.iter().map(f).collect::<Vec<Tier>>();
    let disk = |w: &StoreWant| if w.movable { Tier::Disk } else { Tier::Memory };
    let rec = |disk_ok: bool| {
        move |w: &StoreWant| match (w.recomputable, w.movable && disk_ok) {
            (true, _) => Tier::Recompute,
            (false, true) => Tier::Disk,
            _ => Tier::Memory,
        }
    };
    match policy {
        StoragePolicy::Memory => vec![all(&|_| Tier::Memory)],
        StoragePolicy::Disk => vec![all(&disk)],
        StoragePolicy::Recompute => vec![all(&rec(true))],
        StoragePolicy::Auto => {
            let mut out = Vec::new();
            if room(&|w| w.movable) {
                out.push(all(&disk));
            }
            out.push(all(&rec(room(&|w| w.movable && !w.recomputable))));
            out
        }
    }
}

/// The plan `plan_for(tiers)` with each want declared at its tier, checked.
fn declared(
    plan_for: &mut impl FnMut(&[Tier]) -> (MemoryPlan, Vec<StoreWant>),
    tiers: &[Tier],
) -> (MemoryPlan, Result<Vec<Residency>, FerricError>) {
    let (mut plan, wants) = plan_for(tiers);
    for (w, &t) in wants.iter().zip(tiers) {
        plan.reserve(&w.label, w.charged_elems(t), Lifetime::Resident);
    }
    let res = wants
        .iter()
        .zip(tiers)
        .map(|(w, &tier)| Residency {
            tier,
            panel_rows: w.panel_rows,
        })
        .collect();
    let r = plan.check().map(|_| res);
    (plan, r)
}

/// [`decide_all_with`] for a plan whose own terms depend on where its stores
/// land: a build band charged only off memory, a store charged only from the
/// stage that creates it, a recompute path's integral block. `plan_for(tiers)`
/// builds the plan and its wants assuming the wants end at `tiers` (parallel
/// to the wants). Starting from all [`Tier::Memory`], each round decides
/// under the assumption and deepens it to the tiers chosen (never moving a
/// want back up), until a round chooses nothing deeper. The wants are then
/// declared at the assumed tiers: each charges no more there than at the
/// tier the round chose, and the plan's own terms are the assumed tiers', so
/// the plan is exact for what runs. When a round is refused, the cheapest
/// floor the policy allows is tried with its own terms
/// (`floor_candidates`): it runs if it fits, else its plan is the refusal
/// (the minimum, naming the terms). Under [`StoragePolicy::Auto`], `notice`
/// hears each want that left memory (as from
/// [`ferric_tensors::store::decide_all`]).
pub fn decide_tier_dependent(
    mut plan_for: impl FnMut(&[Tier]) -> (MemoryPlan, Vec<StoreWant>),
    policy: StoragePolicy,
    disk_free: Option<u64>,
    notice: &mut dyn FnMut(&StoreWant, Tier),
) -> (MemoryPlan, Result<Vec<Residency>, FerricError>) {
    let wants0 = plan_for(&[]).1;
    let mut assumed = vec![Tier::Memory; wants0.len()];
    let (plan, r) = loop {
        let (mut plan, wants) = plan_for(&assumed);
        match decide_all_with(&mut plan, &wants, policy, disk_free, &mut |_, _| {}) {
            Ok(res) => {
                let next: Vec<Tier> = assumed
                    .iter()
                    .zip(&res)
                    .map(|(&a, d)| if depth(d.tier) > depth(a) { d.tier } else { a })
                    .collect();
                if next == assumed {
                    break declared(&mut plan_for, &assumed);
                }
                assumed = next;
            }
            Err(e) => {
                // Refused: the cheapest floor the policy allows, each with
                // its own terms; it may fit where the rounds did not.
                let best = floor_candidates(&wants, policy, disk_free)
                    .into_iter()
                    .map(|t| declared(&mut plan_for, &t))
                    .min_by_key(|(p, _)| p.peak_bytes());
                break match best {
                    Some((p, Ok(res))) => (p, Ok(res)),
                    Some((p, Err(_))) => (p, Err(e)),
                    None => (plan, Err(e)),
                };
            }
        }
    };
    if let (Ok(res), StoragePolicy::Auto) = (&r, policy) {
        for (w, res) in wants0.iter().zip(res) {
            if res.tier != Tier::Memory {
                notice(w, res.tier);
            }
        }
    }
    (plan, r)
}

/// Where a dressed-factor producer reads the AO rows `(P|μν)`.
pub enum AoRows<'a> {
    /// The dense tensor `(naux, nao, nao)`.
    Dense(Array3<f64>),
    /// Integral-direct: `blk` aux rows at a time, rebuilt on every use.
    Direct {
        /// The two-electron operator.
        op: Operator,
        /// Orbital basis.
        obs: &'a PreparedBasis,
        /// Auxiliary basis.
        aux: &'a PreparedBasis,
        /// Aux rows per integral block.
        blk: usize,
    },
}

impl<'a> AoRows<'a> {
    /// The AO rows for a factor that will live at `tier`, `rows` aux rows
    /// held at once: the dense tensor when that is all of them and the
    /// factor is stored, otherwise integral-direct in blocks of `rows` (at
    /// most `MO_STREAM_CHUNK`, all the transform reads at a time;
    /// [`direct_rows`](Self::direct_rows)). A recomputed factor is always
    /// direct: it would otherwise hold the dense tensor for the whole run.
    /// The blocking never changes a bit.
    pub fn for_rows(
        (op, obs, aux): (Operator, &'a PreparedBasis, &'a PreparedBasis),
        rows: usize,
        tier: Tier,
    ) -> Result<Self, FerricError> {
        if tier != Tier::Recompute && rows >= aux.nbasis() {
            let eri3 = ferric_integrals::threeindex::eri3_tensor(op, obs, aux)?;
            return Ok(AoRows::Dense(eri3));
        }
        Ok(AoRows::Direct {
            op,
            obs,
            aux,
            blk: Self::direct_rows(rows, aux.nbasis()),
        })
    }

    /// Aux rows per integral-direct block when `rows` of `naux` are asked for.
    pub fn direct_rows(rows: usize, naux: usize) -> usize {
        rows.min(naux).clamp(1, MO_STREAM_CHUNK)
    }

    /// Feed every AO row, in order, to `stream`.
    fn feed(&self, naux: usize, stream: &mut DressStream<'_>) -> Result<(), FerricError> {
        match self {
            AoRows::Dense(eri3) => stream.feed(0, eri3.view()),
            AoRows::Direct { op, obs, aux, blk } => {
                let mut q0 = 0;
                while q0 < naux {
                    let q1 = (q0 + blk).min(naux);
                    let rows = ferric_integrals::threeindex::eri3_block(*op, obs, aux, q0, q1)?;
                    stream.feed(q0, rows.view())?;
                    q0 = q1;
                }
                Ok(())
            }
        }
    }

    /// The MO rows `c_leftᵀ (Q|μν) c_right` for `Q` in `q0..q1`. Each row
    /// reads only its own AO row, so the AO blocks never change a bit.
    fn mo_rows(
        &self,
        (q0, q1): (usize, usize),
        (left, right): (&Array2<f64>, &Array2<f64>),
    ) -> Result<Array2<f64>, FerricError> {
        let (op, obs, aux, blk) = match self {
            AoRows::Dense(eri3) => {
                let rows = eri3.slice(s![q0..q1, .., ..]);
                return Ok(mo_transform_rows(rows, left, right));
            }
            AoRows::Direct { op, obs, aux, blk } => (*op, *obs, *aux, (*blk).max(1)),
        };
        let part = |r0: usize, r1: usize| -> Result<Array2<f64>, FerricError> {
            let rows = ferric_integrals::threeindex::eri3_block(op, obs, aux, r0, r1)?;
            Ok(mo_transform_rows(rows.view(), left, right))
        };
        if blk >= q1 - q0 {
            return part(q0, q1);
        }
        let mut out = Array2::<f64>::zeros((q1 - q0, left.ncols() * right.ncols()));
        for r0 in (q0..q1).step_by(blk) {
            let r1 = (r0 + blk).min(q1);
            out.slice_mut(s![r0 - q0..r1 - q0, ..])
                .assign(&part(r0, r1)?);
        }
        Ok(out)
    }
}

/// The dressed blocks of `pairs` (`(naux, width)` each, in pair order) from
/// one pass over `ao`: [`crate::mo_factors::dressed_mo_blocks`] with the AO
/// rows of a panelled factor, the same bits at any AO blocking.
pub fn dressed_blocks_from(
    ao: &AoRows<'_>,
    m: &Array2<f64>,
    pairs: &[MoPair<'_>],
) -> Result<Vec<Array2<f64>>, FerricError> {
    let mut stream = DressStream::new(m, pairs, (0, m.nrows()), MO_STREAM_CHUNK);
    ao.feed(m.ncols(), &mut stream)?;
    Ok(stream.finish())
}

/// Dress the output row bands `(p0, rows)` of one factor in ONE pass over
/// `ao` (`rows` arrive zeroed). Each band runs its own dressing GEMM per
/// global `MO_STREAM_CHUNK` chunk, exactly as if it were dressed alone, so
/// how many bands share a pass never changes a bit.
fn dress_bands(
    ao: &AoRows<'_>,
    (m, dress): (&Array2<f64>, &DressRows),
    coeffs: (&Array2<f64>, &Array2<f64>),
    bands: &mut [(usize, Array2<f64>)],
) -> Result<(), FerricError> {
    let naux = m.ncols();
    for q0 in (0..naux).step_by(MO_STREAM_CHUNK) {
        let q1 = (q0 + MO_STREAM_CHUNK).min(naux);
        let mo = ao.mo_rows((q0, q1), coeffs)?;
        for (p0, out) in bands.iter_mut() {
            let band = (*p0, *p0 + out.nrows());
            dress.chunk(m, band, (q0, q1), &mo.view(), out);
        }
    }
    Ok(())
}

/// [`dressed_factor_panels_built`] with one panel dressed per pass over the
/// AO rows.
pub fn dressed_factor_panels<'a>(
    ao: AoRows<'a>,
    m: Array2<f64>,
    coeffs: (Array2<f64>, Array2<f64>),
    what: &str,
    r: Residency,
) -> Result<Panels<'a>, FerricError> {
    dressed_factor_panels_built(ao, m, coeffs, what, (r, r.panel_rows))
}

/// The dressed RI factor `B[P, (pq)] = Σ_Q m[P,Q] (c_leftᵀ (Q|μν) c_right)_pq`
/// (`naux × nleft·nright`, rows `P`) as [`Panels`] at `r`, a stored one built
/// `build_rows` aux rows per pass over the AO rows (rounded down to whole
/// panels, at least one).
///
/// Every panel of `r.panel_rows` aux rows is dressed by its own GEMMs,
/// k-blocked in the global `MO_STREAM_CHUNK` chunks, so neither the AO
/// blocking (dense or direct), nor `build_rows`, nor the tier ever changes a
/// bit: one panel (`panel_rows = naux`) is the bits of
/// [`crate::mo_transform::DressedRi`]; a narrower one splits the dressing
/// GEMM's rows, which may move the last bits, so the panel must come from
/// (shape, budget) like every other width. A recomputed panel re-runs the
/// integrals (when `ao` is direct) and the transform of every aux row, so it
/// is the last resort. Holds one chunk of MO rows and the rows being built
/// (one panel when recomputed) while producing; in memory in one panel the
/// dressed block becomes the store.
pub fn dressed_factor_panels_built<'a>(
    ao: AoRows<'a>,
    m: Array2<f64>,
    (left, right): (Array2<f64>, Array2<f64>),
    what: &str,
    (r, build_rows): (Residency, usize),
) -> Result<Panels<'a>, FerricError> {
    let naux = m.nrows();
    let cols = left.ncols() * right.ncols();
    let r = placed(naux, cols, r);
    let dress = DressRows::of(&m);
    let zeros = move |n: usize| -> Array2<f64> { zeros_huge_paged((n, cols)) };
    if r.tier == Tier::Recompute {
        return Panels::build(naux, cols, what, &r, move |p0, mut out| {
            let mut band = [(p0, zeros(out.nrows()))];
            dress_bands(&ao, (&m, &dress), (&left, &right), &mut band)?;
            out.assign(&band[0].1);
            Ok(())
        });
    }
    let panel = r.panel_rows.clamp(1, naux.max(1));
    let build = |p0: usize, p1: usize| -> Result<Vec<(usize, Array2<f64>)>, FerricError> {
        let mut bands: Vec<(usize, Array2<f64>)> = (p0..p1)
            .step_by(panel)
            .map(|p| (p, zeros(panel.min(p1 - p))))
            .collect();
        dress_bands(&ao, (&m, &dress), (&left, &right), &mut bands)?;
        Ok(bands)
    };
    if r.tier == Tier::Memory && panel >= naux {
        // One panel in memory: the dressed block IS the store (no copy).
        let data = match build(0, naux)?.pop() {
            Some((_, block)) => block.into_raw_vec_and_offset().0,
            None => Vec::new(), // naux = 0
        };
        let store = PanelStore::from_vec(naux, cols, naux, what, data)?;
        return Ok(Panels::stored(store));
    }
    let mut store = PanelStore::new(naux, cols, what, &r)?;
    let step = (build_rows / panel).max(1) * panel;
    for p0 in (0..naux).step_by(step) {
        for (p, rows) in build(p0, (p0 + step).min(naux))? {
            store.write_rows(p, rows.as_slice().expect("a standard-layout block"))?;
        }
        store.finish_writes();
    }
    Ok(Panels::stored(store))
}

/// `out += lhsᵀ B` with `lhs` `(naux, m)` and `B` `(naux, n)` read one aux
/// panel at a time (`out += lhs[panel]ᵀ B[panel]` per panel, in order).
pub fn aux_panels_tgemm_acc(
    lhs: ArrayView2<'_, f64>,
    b: &mut Panels<'_>,
    out: &mut ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    if lhs.nrows() != b.rows() || out.dim() != (lhs.ncols(), b.cols()) {
        return Err(FerricError::General(format!(
            "aux-panel GEMM: lhs {:?}, B {}×{}, out {:?}",
            lhs.dim(),
            b.rows(),
            b.cols(),
            out.dim()
        )));
    }
    b.for_each_panel(|p0, panel| {
        let p1 = p0 + panel.nrows();
        gemm_acc(1.0, lhs.slice(s![p0..p1, ..]).t(), panel, out);
        Ok(())
    })
}

/// `out += W T` with `W` `(m, rows)` and `T` a row store `(rows, n)` read
/// in its panels (`out += W[:, panel] T[panel, :]` per panel, in order).
pub fn row_panels_gemm_acc(
    w: ArrayView2<'_, f64>,
    t: &PanelStore,
    out: &mut ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    if w.ncols() != t.rows() || out.dim() != (w.nrows(), t.cols()) {
        return Err(FerricError::General(format!(
            "row-panel GEMM: W {:?}, T {}×{}, out {:?}",
            w.dim(),
            t.rows(),
            t.cols(),
            out.dim()
        )));
    }
    t.for_each_panel(|r0, panel| {
        let r1 = r0 + panel.nrows();
        gemm_acc(1.0, w.slice(s![.., r0..r1]), panel, out);
        Ok(())
    })
}

/// `f` on the `(nv, nv)` slab `[a, b]` of the pair `(i, j)` of a
/// `[i][j][a][b]` pair store (`no²` rows of `nv²`): zero-copy in memory,
/// read into `buf` on disk.
pub fn with_pair_slab<R>(
    t: &PanelStore,
    (no, nv): (usize, usize),
    (i, j): (usize, usize),
    buf: &mut Vec<f64>,
    f: impl FnOnce(ArrayView2<'_, f64>) -> R,
) -> Result<R, FerricError> {
    t.with_rows(i * no + j, 1, buf, |row| {
        f(row
            .into_shape_with_order((nv, nv))
            .expect("one row is one slab"))
    })
}

/// Write `col` (`(no, nv²)`, row `j` = slab `(j, k)`) as the column `k` of a
/// `[i][j][a][b]` pair store: the rows `(j, k)` for every `j`.
pub fn write_pair_column(
    t: &mut PanelStore,
    no: usize,
    k: usize,
    col: ArrayView2<'_, f64>,
) -> Result<(), FerricError> {
    if col.ncols() == 0 {
        return Ok(());
    }
    for (j, row) in col.outer_iter().enumerate() {
        match row.as_slice() {
            Some(s) => t.write_rows(j * no + k, s)?,
            None => t.write_rows(j * no + k, &row.to_vec())?,
        }
    }
    Ok(())
}

/// Form the rows `r0..r0 + n` of a store that is still zero there:
/// `f` gets them zeroed, in place in memory, else in `buf`, which is then
/// written out (and flushed, so the page cache never holds the whole store).
/// Nothing is read back.
pub fn form_rows(
    t: &mut PanelStore,
    (r0, n): (usize, usize),
    buf: &mut Vec<f64>,
    f: impl FnOnce(&mut [f64]) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    if t.tier() == Tier::Memory {
        let mut res = Ok(());
        t.update_rows(r0, n, buf, |mut rows| {
            res = f(rows.as_slice_mut().expect("whole rows are contiguous"));
        })?;
        return res;
    }
    buf.clear();
    buf.resize(n * t.cols(), 0.0);
    f(&mut buf[..])?;
    t.write_rows(r0, &buf[..])?;
    t.finish_writes();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }

    const TIERS: [Tier; 3] = [Tier::Memory, Tier::Disk, Tier::Recompute];

    /// A disk store whose build needs a band beside it does not fit where
    /// one recomputed panel (no band) does: the tier-dependent decision
    /// finds the recomputed tier and its plan is exact; plain
    /// `decide_all_with` on the band-free plan would pick disk and overrun.
    #[test]
    fn tier_dependent_terms_are_charged_for_the_tier_that_runs() {
        let budget = 1000 * 8;
        let want = StoreWant::new("A", 100, 10, 10).recomputable(); // 1000, panel 100
        let plan_for = |tiers: &[Tier]| {
            let mut p = MemoryPlan::with_budget_bytes(budget, "t");
            p.reserve("fixed", 400, Lifetime::Resident);
            if tiers.first() == Some(&Tier::Disk) {
                p.reserve("band", 450, Lifetime::Transient);
            }
            (p, vec![want.clone()])
        };
        let (mut naive, wants) = plan_for(&[Tier::Memory]);
        let r = decide_all_with(
            &mut naive,
            &wants,
            StoragePolicy::Auto,
            None,
            &mut |_, _| {},
        );
        assert_eq!(r.expect("fits")[0].tier, Tier::Disk);
        let (plan, r) = decide_tier_dependent(plan_for, StoragePolicy::Auto, None, &mut |_, _| {});
        assert_eq!(r.expect("fits")[0].tier, Tier::Recompute);
        assert_eq!(plan.peak_bytes(), (400 + 100) * 8);
        // Without the band, disk is kept.
        let (plan, r) = decide_tier_dependent(
            |_: &[Tier]| {
                let mut p = MemoryPlan::with_budget_bytes(budget, "t");
                p.reserve("fixed", 400, Lifetime::Resident);
                (p, vec![want.clone()])
            },
            StoragePolicy::Auto,
            None,
            &mut |_, _| {},
        );
        assert_eq!(r.expect("fits")[0].tier, Tier::Disk);
        assert_eq!(plan.peak_bytes(), (400 + 200) * 8);
    }

    fn res(tier: Tier, panel_rows: usize) -> Residency {
        Residency { tier, panel_rows }
    }

    fn bits(a: &Array2<f64>) -> Vec<u64> {
        a.iter().map(|x| x.to_bits()).collect()
    }

    /// A dressed factor read panel by panel has the same bits on every
    /// tier at any band; one band is `dressed_mo_blocks_dense`, a narrower
    /// one agrees with it to rounding.
    #[test]
    fn dressed_factor_panels_match_the_dense_block_on_every_tier() {
        let (naux, nao, nl, nr) = (MO_STREAM_CHUNK + 13, 6, 3, 4);
        let mut seed = 11u64;
        let eri = Array3::from_shape_fn((naux, nao, nao), |_| lcg(&mut seed));
        let m = Array2::from_shape_fn(
            (naux, naux),
            |(p, q)| {
                if q <= p {
                    lcg(&mut seed)
                } else {
                    0.0
                }
            },
        );
        let cl = Array2::from_shape_fn((nao, nl), |_| lcg(&mut seed));
        let cr = Array2::from_shape_fn((nao, nr), |_| lcg(&mut seed));
        let dense = crate::mo_factors::dressed_mo_blocks_dense(
            eri.view(),
            &m,
            &[MoPair::new(&cl, &cr)],
            MO_STREAM_CHUNK,
        )
        .pop()
        .unwrap();
        for band in [naux, 7] {
            let mut seen = Vec::new();
            for tier in TIERS {
                let mut p = dressed_factor_panels(
                    AoRows::Dense(eri.clone()),
                    m.clone(),
                    (cl.clone(), cr.clone()),
                    "test factor",
                    res(tier, band),
                )
                .unwrap();
                let mut got = Array2::<f64>::zeros((naux, nl * nr));
                p.for_each_panel(|p0, v| {
                    got.slice_mut(s![p0..p0 + v.nrows(), ..]).assign(&v);
                    Ok(())
                })
                .unwrap();
                if band == naux {
                    assert_eq!(bits(&got), bits(&dense), "{tier:?}");
                }
                assert!((&got - &dense).iter().all(|d| d.abs() < 1e-12));
                seen.push(bits(&got));
            }
            assert!(seen.iter().all(|b| *b == seen[0]), "band {band}");
            // How many panels one AO pass dresses changes no bit.
            for build_rows in [1, 2 * band, naux] {
                for tier in [Tier::Memory, Tier::Disk] {
                    let p = dressed_factor_panels_built(
                        AoRows::Dense(eri.clone()),
                        m.clone(),
                        (cl.clone(), cr.clone()),
                        "test factor",
                        (res(tier, band), build_rows),
                    )
                    .unwrap();
                    let all = p.store().unwrap().to_vec().unwrap();
                    let got: Vec<u64> = all.iter().map(|x| x.to_bits()).collect();
                    assert!(got == seen[0], "band {band}, build {build_rows}, {tier:?}");
                }
            }
        }
    }

    /// Rows formed through `form_rows` arrive zeroed and are the same on
    /// either tier; a producer's error comes back.
    #[test]
    fn formed_rows_are_tier_free_and_errors_propagate() {
        let mut out = Vec::new();
        for tier in [Tier::Memory, Tier::Disk] {
            let mut t = PanelStore::new(5, 3, "test rows", &res(tier, 1)).unwrap();
            let mut buf = vec![7.0; 4];
            for r0 in [0, 2, 4] {
                let n = 2.min(5 - r0);
                form_rows(&mut t, (r0, n), &mut buf, |rows| {
                    assert_eq!(rows.len(), n * 3);
                    for (k, x) in rows.iter_mut().enumerate() {
                        assert_eq!(*x, 0.0);
                        *x += (10 * r0 + k) as f64;
                    }
                    Ok(())
                })
                .unwrap();
            }
            let bad = form_rows(&mut t, (0, 1), &mut buf, |_| {
                Err(FerricError::General("no".into()))
            });
            assert!(bad.is_err());
            out.push(t.to_vec().unwrap());
        }
        assert_eq!(out[0], out[1]);
    }

    /// Both panel GEMMs: one panel is the plain GEMM; narrower panels give
    /// the same bits on every tier and agree to rounding.
    #[test]
    fn panel_gemms_are_the_plain_gemm_at_one_panel_and_tier_free_at_any() {
        let (rows, m, n) = (23, 5, 9);
        let mut seed = 3u64;
        let lhs = Array2::from_shape_fn((rows, m), |_| lcg(&mut seed));
        let b = Array2::from_shape_fn((rows, n), |_| lcg(&mut seed));
        let mut plain = Array2::<f64>::zeros((m, n));
        gemm_acc(1.0, lhs.t(), b.view(), &mut plain.view_mut());
        let w = lhs.t().to_owned();
        let mut plain_w = Array2::<f64>::zeros((m, n));
        gemm_acc(1.0, w.view(), b.view(), &mut plain_w.view_mut());
        for pr in [rows, 4] {
            let mut seen = Vec::new();
            for tier in TIERS {
                let mut p = Panels::build(rows, n, "test B", &res(tier, pr), |r0, mut v| {
                    let r1 = r0 + v.nrows();
                    v.assign(&b.slice(s![r0..r1, ..]));
                    Ok(())
                })
                .unwrap();
                let mut out = Array2::<f64>::zeros((m, n));
                aux_panels_tgemm_acc(lhs.view(), &mut p, &mut out.view_mut()).unwrap();
                seen.push(bits(&out));
                if pr == rows {
                    assert_eq!(bits(&out), bits(&plain), "{tier:?}");
                }
                assert!((&out - &plain).iter().all(|d| d.abs() < 1e-13));
                if tier != Tier::Recompute {
                    let mut t = PanelStore::new(rows, n, "test T", &res(tier, pr)).unwrap();
                    t.write_rows(0, b.as_slice().unwrap()).unwrap();
                    t.finish_writes();
                    let mut out = Array2::<f64>::zeros((m, n));
                    row_panels_gemm_acc(w.view(), &t, &mut out.view_mut()).unwrap();
                    seen.push(bits(&out));
                    if pr == rows {
                        assert_eq!(bits(&out), bits(&plain_w), "{tier:?}");
                    }
                }
            }
            // [aux M, row M, aux D, row D, aux R]
            assert_eq!(seen[0], seen[2]);
            assert_eq!(seen[0], seen[4]);
            assert_eq!(seen[1], seen[3]);
        }
    }

    /// Pair columns written into a store read back as their slabs.
    #[test]
    fn pair_columns_round_trip_through_slabs() {
        let (no, nv) = (3, 2);
        for tier in [Tier::Memory, Tier::Disk] {
            let mut t = PanelStore::new(no * no, nv * nv, "test pairs", &res(tier, 2)).unwrap();
            for k in 0..no {
                let col =
                    Array2::from_shape_fn((no, nv * nv), |(j, x)| (100 * j + 10 * k + x) as f64);
                write_pair_column(&mut t, no, k, col.view()).unwrap();
            }
            t.finish_writes();
            let mut buf = Vec::new();
            let v = with_pair_slab(&t, (no, nv), (2, 1), &mut buf, |s| s.to_owned()).unwrap();
            assert_eq!(v[[1, 0]], (200 + 10 + 2) as f64);
        }
    }
}
