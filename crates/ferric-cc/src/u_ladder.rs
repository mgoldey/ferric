//! The pp ladder's `(ac|bd)` blocks of an unrestricted reference, one per spin
//! pair, for every solver that contracts them with doubles amplitudes
//! ([`crate::u_ccsd`], [`crate::linlccd_u`]).
//!
//! The same-spin blocks are antisymmetrized over pairs `a<b`, `c<d`. Each block
//! is held, or its panels are rebuilt from `B_vv` as they are read: that is the
//! RI ladder. The kernels are [`ferric_tensors::contract::spin_ladder`].

use ferric_core::memory::plan::{WidthRule, F64_BYTES};
use ferric_core::FerricError;
use ferric_tensors::contract::ladder::{block_rows, pair_grid, VvSource, W_PAIRS};
use ferric_tensors::contract::spin_ladder::{spin_rows_into, spin_rows_scratch_elems, SpinPair};
use ferric_tensors::store::{PanelStore, Panels, Residency, StoragePolicy, StoreWant, Tier};

/// The spins of the pair `(a, b)` of each block.
pub(crate) const CASES: [(usize, usize); 3] = [(0, 0), (1, 1), (0, 1)];
const LABELS: [&str; 3] = [
    "(ac|bd) - (ad|bc) aa [a<b][c<d]",
    "(ac|bd) - (ad|bc) bb [a<b][c<d]",
    "(ac|BD) [Ba][cD]",
];

/// Most rows per panel, in units of the virtual count: past it a wider panel
/// only adds scratch.
const ROWS_PER_VIRTUAL: usize = 16;
/// Share of the budget one panel with its scratch may take.
const BUDGET_SHARE: usize = 8;

/// The amplitude blocks of [`CASES`]; each ladder block has
/// [`SpinPair::cols`] rows and columns.
pub(crate) fn spin_pairs(no: [usize; 2], nv: [usize; 2]) -> [SpinPair; 3] {
    CASES.map(|(s, t)| {
        if s == t {
            SpinPair::Same {
                no: no[s],
                nv: nv[s],
            }
        } else {
            SpinPair::Mixed { no, nv }
        }
    })
}

/// Rows (and columns) of the block of case `x`; no occupied orbital enters.
fn extent(nv: [usize; 2], x: usize) -> usize {
    spin_pairs([0; 2], nv)[x].cols()
}

/// Panel widths from the shape and `budget_bytes` only, whole blocks of
/// the [`pair_grid`], so they move no bit.
pub(crate) fn panel_rows(nv: [usize; 2], budget_bytes: usize) -> [usize; 3] {
    [0, 1, 2].map(|x| {
        let n = extent(nv, x);
        let scratch = spin_rows_scratch_elems(spin_pairs([0; 2], nv)[x], 1);
        let per_row = n.saturating_mul(2).saturating_add(scratch);
        let block = pair_grid(n).block();
        let rule = WidthRule {
            min: block,
            max: ROWS_PER_VIRTUAL.saturating_mul(nv[CASES[x].0]),
            align: block,
        };
        let w = rule.width_within(
            budget_bytes / BUDGET_SHARE,
            per_row.saturating_mul(F64_BYTES),
        );
        block_rows(n, w)
    })
}

/// Panel widths for a budget that does not hold those of [`panel_rows`],
/// widest first: one block of the [`pair_grid`] each, then its halves down to
/// [`W_PAIRS`] rows. A half cuts the block, so it can move the last digits
/// ([`cut_blocks`]).
pub(crate) fn narrow_rows(nv: [usize; 2]) -> impl Iterator<Item = [usize; 3]> {
    let grids = [0, 1, 2].map(|x| pair_grid(extent(nv, x)).down_to(W_PAIRS));
    halves_together(grids.map(|g| g.map(|g| g.whole(1))))
}

/// Step every list at once; one that has ended repeats its last value.
pub(crate) fn halves_together<const N: usize>(
    lists: [impl Iterator<Item = usize>; N],
) -> impl Iterator<Item = [usize; N]> {
    let lists = lists.map(|l| l.collect::<Vec<_>>());
    let longest = lists.iter().map(Vec::len).max().unwrap_or(0);
    (0..longest).map(move |k| {
        std::array::from_fn(|x| lists[x].get(k).or(lists[x].last()).copied().unwrap_or(1))
    })
}

/// The blocks out of memory whose panels are narrower than a block of the
/// [`pair_grid`]: label, rows, block.
pub(crate) fn cut_blocks(nv: [usize; 2], at: &[Residency; 3]) -> Vec<(&'static str, usize, usize)> {
    let cut = |x: usize| {
        let block = pair_grid(extent(nv, x)).widest();
        let out = at[x].tier != Tier::Memory && at[x].panel_rows < block;
        out.then_some((LABELS[x], at[x].panel_rows, block))
    };
    (0..3).filter_map(cut).collect()
}

/// The store requests of the blocks that are not empty, each with its index in
/// [`CASES`]. A block is rebuilt rather than put on disk unless disk is
/// forced: it is read whole every iteration, as fast as it is formed.
pub(crate) fn wants(
    nv: [usize; 2],
    rows: [usize; 3],
    policy: StoragePolicy,
) -> Vec<(usize, StoreWant)> {
    (0..3)
        .filter(|&x| extent(nv, x) > 0)
        .map(|x| {
            let n = extent(nv, x);
            let mut w = StoreWant::new(LABELS[x], n, n, rows[x]).recomputable();
            w.movable = policy == StoragePolicy::Disk;
            (x, w)
        })
        .collect()
}

/// f64 the three contractions hold beside the blocks: the packed same-spin
/// results, and the packed amplitudes of one spin with one panel's scratch, or
/// the opposite-spin result.
pub(crate) fn scratch_elems(no: [usize; 2], nv: [usize; 2], rows: [usize; 3]) -> usize {
    let [aa, bb, ab] = spin_pairs(no, nv);
    let same = [(aa, rows[0]), (bb, rows[1])].map(|(pair, rows)| {
        pair.len()
            .saturating_add(spin_rows_scratch_elems(pair, rows))
    });
    aa.len()
        .saturating_add(bb.len())
        .saturating_add(same[0].max(same[1]).max(ab.len()))
}

/// The three blocks from the per-spin `B_vv`, each where `at` puts it.
pub(crate) fn build<'b>(
    b_vv: &'b [PanelStore; 2],
    nv: [usize; 2],
    at: &[Residency; 3],
) -> Result<[Panels<'b>; 3], FerricError> {
    let block = |x: usize| {
        let (s, t) = CASES[x];
        let pair = spin_pairs([0; 2], nv)[x];
        let n = pair.cols();
        Panels::build(n, n, LABELS[x], &at[x], move |p0, out| {
            let (mut first, mut second) = (Panels::view(&b_vv[s]), Panels::view(&b_vv[t]));
            let vv = if s == t {
                VvSource::Same(&mut first)
            } else {
                VvSource::Mixed {
                    outer: &mut second,
                    inner: &mut first,
                }
            };
            spin_rows_into(vv, pair, p0, out)
        })
    };
    Ok([block(0)?, block(1)?, block(2)?])
}
