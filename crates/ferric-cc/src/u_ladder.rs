//! The pp ladder's `(ac|bd)` blocks of an unrestricted reference, one per spin
//! pair, for every solver that contracts them with doubles amplitudes
//! ([`crate::u_ccsd`], [`crate::linlccd_u`]).
//!
//! The same-spin blocks are antisymmetrized over pairs `a<b`, `c<d`. Each block
//! is held, or its panels are rebuilt from `B_vv` as they are read: that is the
//! RI ladder. The kernels are [`ferric_tensors::contract::pair_ladder`].

use ferric_core::memory::plan::{WidthRule, F64_BYTES};
use ferric_core::FerricError;
use ferric_tensors::contract::ladder::npair_strict;
use ferric_tensors::contract::pair_ladder as pairs;
use ferric_tensors::store::{PanelStore, Panels, Residency, StoragePolicy, StoreWant};

/// The spins of the pair `(a, b)` of each block.
pub(crate) const CASES: [(usize, usize); 3] = [(0, 0), (1, 1), (0, 1)];
const LABELS: [&str; 3] = [
    "(ac|bd) - (ad|bc) aa [a<b][c<d]",
    "(ac|bd) - (ad|bc) bb [a<b][c<d]",
    "(ac|BD) [aB][Dc]",
];

/// Most rows per panel, in units of the virtual count: past it a wider panel
/// only adds scratch.
const ROWS_PER_VIRTUAL: usize = 16;
/// Narrowest panel: below it the GEMMs that form a row are too small.
const MIN_ROWS: usize = 16;
/// Share of the budget one panel with its scratch may take.
const BUDGET_SHARE: usize = 8;

/// Rows (and columns) of block `(sa, sb)`.
fn extent(nv: [usize; 2], (sa, sb): (usize, usize)) -> usize {
    if sa == sb {
        npair_strict(nv[sa])
    } else {
        nv[sa].saturating_mul(nv[sb])
    }
}

/// Panel widths from the shape and `budget_bytes` only.
pub(crate) fn panel_rows(nv: [usize; 2], budget_bytes: usize) -> [usize; 3] {
    CASES.map(|(s, t)| {
        let n = extent(nv, (s, t));
        let scratch = pairs::antisym_scratch_elems(nv[s], usize::from(s == t));
        let per_row = n.saturating_mul(2).saturating_add(scratch);
        let rule = WidthRule {
            min: MIN_ROWS,
            max: ROWS_PER_VIRTUAL.saturating_mul(nv[t]),
            align: MIN_ROWS,
        };
        rule.width_within(
            budget_bytes / BUDGET_SHARE,
            per_row.saturating_mul(F64_BYTES),
        )
        .min(n.max(1))
    })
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
        .filter(|&x| extent(nv, CASES[x]) > 0)
        .map(|x| {
            let n = extent(nv, CASES[x]);
            let mut w = StoreWant::new(LABELS[x], n, n, rows[x]).recomputable();
            w.movable = policy == StoragePolicy::Disk;
            (x, w)
        })
        .collect()
}

/// f64 the three contractions hold beside the blocks: the packed same-spin
/// results, and the packed amplitudes of one spin with one panel's scratch, or
/// the reordered opposite-spin amplitudes and their result.
pub(crate) fn scratch_elems(no: [usize; 2], nv: [usize; 2], rows: [usize; 3]) -> usize {
    let packed = [0, 1].map(|s| npair_strict(no[s]).saturating_mul(npair_strict(nv[s])));
    let same =
        [0, 1].map(|s| packed[s].saturating_add(pairs::antisym_scratch_elems(nv[s], rows[s])));
    let mixed = no[0]
        .saturating_mul(no[1])
        .saturating_mul(nv[0])
        .saturating_mul(nv[1])
        .saturating_mul(2);
    packed[0]
        .saturating_add(packed[1])
        .saturating_add(same[0].max(same[1]).max(mixed))
}

/// The three blocks from the per-spin `B_vv`, each where `at` puts it.
pub(crate) fn build<'b>(
    b_vv: &'b [PanelStore; 2],
    nv: [usize; 2],
    at: &[Residency; 3],
) -> Result<[Panels<'b>; 3], FerricError> {
    let block = |x: usize| {
        let (s, t) = CASES[x];
        let n = extent(nv, (s, t));
        Panels::build(n, n, LABELS[x], &at[x], move |r0, out| {
            if s == t {
                pairs::antisym_rows_into(&b_vv[s], nv[s], r0, out)
            } else {
                pairs::mixed_rows_into((&b_vv[s], nv[s]), (&b_vv[t], nv[t]), r0, out)
            }
        })
    };
    Ok([block(0)?, block(1)?, block(2)?])
}
