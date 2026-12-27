//! The integrals of the pairs, kept, where the local fits stay neither in memory nor on
//! scratch disk.
//!
//! The gate and the pairs both read `J_kj`, block by block of virtuals. With fits that
//! are made again for each reader every block asks for the fits of all occupieds. Here
//! the integrals are made once, in the order of `k`: the fits of a few `k` are held,
//! those of the later occupieds go past them one at a time, and `J_kj`, `j ≥ k`, is kept.
//! No later pair reads the strip of such a `k`, so it goes, and the integrals take its
//! place. A fit is made about once for every block of occupieds before its own.
//!
//! The products are those the readers would make, on the same blocks of virtuals, so
//! the integrals have the same bits.

use super::*;
use crate::occupied_weights::TileSource;
use crate::robust_fit::{positions, FitStore};
use ferric_core::exec::Exec;
use ferric_mo::ov_store::charge_mo_side_soft;
use std::ops::Range;

/// `J_kj` on the virtuals `on`, `[a, b]` of virtual `a` of `k` and `b` of `j`.
struct Square {
    j: usize,
    on: Vec<usize>,
    x: Array2<f64>,
}

/// The integrals of every pair of this process.
pub(super) struct PairRows {
    /// Those of `k` with itself and the later occupieds, ascending.
    rows: Vec<RwLock<Vec<Square>>>,
    /// The blocks of occupieds they were made in.
    pub blocks: usize,
    /// The most bytes that making them took beside what was held before.
    pub made_beside: usize,
    _charge: ferric_core::memory::pool::Reservation,
}

/// A pair and the blocks of virtuals whose products its readers ask for.
pub(super) struct PairBlocks {
    pub j: usize,
    pub on: Vec<Vec<usize>>,
}

impl PairBlocks {
    pub(super) fn bytes(&self) -> usize {
        let n: usize = self.on.iter().map(Vec::len).sum();
        8 * n * n
    }
}

/// The bytes the order of the work is planned with, per occupied.
pub(super) struct RowBytes {
    /// The strip, which goes with its row; 0 where it is not counted.
    pub strip: Vec<usize>,
    pub fit: Vec<usize>,
    /// What making the fit takes beside it, or a product if that is more.
    pub solve: Vec<usize>,
}

/// Occupieds whose fits are held at once.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Block {
    /// The first occupied after it.
    pub end: usize,
    /// The bytes held while its integrals are made, with one fit or product at a time.
    pub need: usize,
}

/// The blocks of occupieds: each the longest that stays within `budget` beside `held`
/// bytes, the strips among them. `None` where a single occupied does not.
pub(super) fn blocks_within(
    pairs: &[Vec<PairBlocks>],
    bytes: &RowBytes,
    mut held: usize,
    budget: usize,
) -> Option<Vec<Block>> {
    let no = pairs.len();
    let row = |k: usize| pairs[k].iter().map(PairBlocks::bytes).sum::<usize>();
    let mut blocks = Vec::new();
    let mut k = 0;
    while k < no {
        let need = |end: usize| {
            let block = k..end;
            let later = pairs[block.clone()].iter().flatten().map(|p| p.j);
            let later: BTreeSet<usize> = later.filter(|j| !block.contains(j)).collect();
            let fits: usize = bytes.fit[block.clone()].iter().sum();
            let one = later.iter().map(|&j| bytes.fit[j]).max().unwrap_or(0);
            let every = block.clone().chain(later.iter().copied());
            let solve = every.map(|m| bytes.solve[m]).max().unwrap_or(0);
            held + fits + one + solve + block.map(row).sum::<usize>()
        };
        let end = (k + 1..=no).rev().find(|&end| need(end) <= budget)?;
        let need = need(end);
        blocks.push(Block { end, need });
        held += (k..end).map(row).sum::<usize>();
        held -= bytes.strip[k..end].iter().sum::<usize>();
        k = end;
    }
    Some(blocks)
}

/// Whether the integrals `rows` of the occupieds stay within the strips they replace while
/// both go one by one from the front, with `kept` bytes beside the rows and `left` beside
/// the strips.
pub(super) fn never_more(
    rows: &[usize],
    strips: &[usize],
    (mut kept, mut left): (usize, usize),
) -> bool {
    rows.iter().zip(strips).rev().all(|(row, strip)| {
        kept += row;
        left += strip;
        kept <= left
    })
}

impl PairRows {
    /// The rows of `pairs` in `blocks`, beside `held` bytes. `product` makes integrals from
    /// the fits that are held, `done` drops the strip of an occupied. Fits and products are
    /// made at once as far as `budget` has room for them beside what the block needs.
    pub(super) fn new(
        (pairs, blocks): (&[Vec<PairBlocks>], &[Block]),
        (fits, dims): (&FitStore<'_>, &[usize]),
        product: &(dyn Fn(&FitStore<'_>, Pair<'_>) -> Result<Array2<f64>, FerricError> + Sync),
        done: impl Fn(usize),
        (bytes, beside, budget): (&RowBytes, usize, usize),
    ) -> Result<Self, FerricError> {
        let no = pairs.len();
        let total: usize = pairs.iter().flatten().map(PairBlocks::bytes).sum();
        let what = "local MP2 integrals of the pairs";
        let most = blocks.iter().map(|b| b.need).max().unwrap_or(0);
        let out = Self {
            rows: (0..no).map(|_| RwLock::default()).collect(),
            blocks: blocks.len(),
            made_beside: most.saturating_sub(beside),
            _charge: charge_mo_side_soft(what, total),
        };
        let mut held = fits.none();
        let mut k = 0;
        for b in blocks {
            let block = k..b.end;
            k = b.end;
            // the fits are counted, so one more at once takes one more solve
            let solve = bytes.solve[block.clone()].iter().max();
            let solve = solve.copied().unwrap_or(0);
            let room = solve + budget.saturating_sub(b.need);
            let of: Vec<usize> = block.clone().filter(|&k| !pairs[k].is_empty()).collect();
            fits.hold(&mut held, &of, WorkerWidth::beside(solve, 0, room))?;
            out.squares(&block, None, (pairs, dims), (&held, room), product)?;
            let later = pairs[block.clone()].iter().flatten().map(|p| p.j);
            let later: BTreeSet<usize> = later.filter(|j| !block.contains(j)).collect();
            for j in later {
                fits.hold(&mut held, &[j], WorkerWidth::beside(1, 0, 0))?;
                out.squares(&block, Some(j), (pairs, dims), (&held, room), product)?;
                held.forget(j);
            }
            for k in block {
                held.forget(k);
                done(k);
            }
        }
        Ok(out)
    }

    /// The squares of the occupieds `block` with `j`, or with each other. `room`: for the
    /// products made at once.
    fn squares(
        &self,
        block: &Range<usize>,
        j: Option<usize>,
        (pairs, dims): (&[Vec<PairBlocks>], &[usize]),
        (held, room): (&FitStore<'_>, usize),
        product: &(dyn Fn(&FitStore<'_>, Pair<'_>) -> Result<Array2<f64>, FerricError> + Sync),
    ) -> Result<(), FerricError> {
        let wanted = |p: &&PairBlocks| match j {
            Some(j) => p.j == j,
            None => block.contains(&p.j),
        };
        let of = |k: usize| pairs[k].iter().filter(wanted).map(move |p| (k, p));
        let jobs: Vec<(usize, &PairBlocks)> = block.clone().flat_map(of).collect();
        let widest = |p: &PairBlocks| p.on.iter().map(Vec::len).max().unwrap_or(0);
        let n = jobs.iter().map(|(_, p)| widest(p)).max().unwrap_or(0);
        let rows = held.most_fitted();
        let one = crate::robust_fit::product_bytes(dims, rows, (1, n)) + 8 * n * n;
        let width = WorkerWidth::beside(one, 0, room);
        Exec::kernel().try_tiles(
            "local MP2 integrals of the pairs",
            jobs.len(),
            width,
            || (),
            |_, r| {
                let (k, p) = jobs[r];
                square((k, p), &|on| product(held, (k, p.j, on)))
            },
            |r, x| {
                let (k, p) = jobs[r];
                let on = p.on.concat();
                let mut row = self.rows[k].write().unwrap_or_else(PoisonError::into_inner);
                let at = row.partition_point(|s| s.j < p.j);
                row.insert(at, Square { j: p.j, on, x });
            },
        )
    }

    /// Bytes of the integrals still kept.
    pub(super) fn bytes(&self) -> usize {
        (0..self.rows.len()).map(|k| self.of(k)).sum()
    }

    fn of(&self, k: usize) -> usize {
        let row = self.rows[k].read().unwrap_or_else(PoisonError::into_inner);
        row.iter().map(|s| 8 * s.x.len()).sum()
    }

    /// Drop the integrals of `k`, which no pair reads any more. Their bytes.
    pub(super) fn forget(&self, k: usize) -> usize {
        let bytes = self.of(k);
        *self.rows[k].write().unwrap_or_else(PoisonError::into_inner) = Vec::new();
        bytes
    }
}

/// An occupied `k`, its partner and two blocks of virtuals.
pub(super) type Pair<'a> = (usize, usize, (&'a [usize], &'a [usize]));

/// The integrals of a pair from the products of its blocks. Of `J_kk` the readers take the
/// products of `x ≤ y` only.
fn square(
    (k, p): (usize, &PairBlocks),
    product: &dyn Fn((&[usize], &[usize])) -> Result<Array2<f64>, FerricError>,
) -> Result<Array2<f64>, FerricError> {
    let mut first = vec![0];
    first.extend(p.on.iter().scan(0, |n, b| {
        *n += b.len();
        Some(*n)
    }));
    let n = first[p.on.len()];
    let mut out = Array2::<f64>::zeros((n, n));
    for (x, a) in p.on.iter().enumerate() {
        for (y, b) in p.on.iter().enumerate() {
            let to = s![first[x]..first[x + 1], first[y]..first[y + 1]];
            if k != p.j || x <= y {
                out.slice_mut(to).assign(&product((a, b))?);
            } else {
                let mirror = s![first[y]..first[y + 1], first[x]..first[x + 1]];
                let mirror = out.slice(mirror).t().to_owned();
                out.slice_mut(to).assign(&mirror);
            }
        }
    }
    Ok(out)
}

impl TileSource for PairRows {
    /// Copied. Zero for a pair or a virtual that is not here.
    fn row(
        &self,
        k: usize,
        partners: Range<usize>,
        (a, b): (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError> {
        let (nb, first) = (b.len(), partners.start);
        let mut out = Array2::<f64>::zeros((a.len(), partners.len() * nb));
        let row = self.rows[k].read().unwrap_or_else(PoisonError::into_inner);
        for s in row.iter().filter(|s| partners.contains(&s.j)) {
            let (at_a, runs) = (positions(&s.on, a), column_runs(&positions(&s.on, b)));
            let to = (s.j - first) * nb;
            let mut out = out.slice_mut(s![.., to..to + nb]);
            for (out, &r) in out.rows_mut().into_iter().zip(&at_a) {
                if r != usize::MAX {
                    copy_runs(&runs, s.x.row(r), out);
                }
            }
        }
        Ok(out)
    }

    fn row_bytes(&self, partners: usize, block: usize) -> usize {
        8 * block * partners * block
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The longest blocks within the budget, by hand: three occupieds, one virtual (a pair
    /// is 8 bytes), strips and fits of 100 bytes, a solve of 50.
    #[test]
    fn blocks_are_the_longest_that_fit() {
        let of = |k: usize| {
            (k..3)
                .map(|j| PairBlocks {
                    j,
                    on: vec![vec![0]],
                })
                .collect()
        };
        let pairs: Vec<Vec<PairBlocks>> = (0..3).map(of).collect();
        let bytes = RowBytes {
            strip: vec![100; 3],
            fit: vec![100; 3],
            solve: vec![50; 3],
        };
        let blocks = |budget| {
            let blocks = blocks_within(&pairs, &bytes, 300, budget)?;
            Some(blocks.iter().map(|b| (b.end, b.need)).collect::<Vec<_>>())
        };
        // all three: 300 of strips, 300 of fits, 50 and 6 pairs
        assert_eq!(blocks(698), Some(vec![(3, 698)]));
        // the first two, a later one, 50 and 5 pairs
        assert_eq!(blocks(697), Some(vec![(2, 690), (3, 298)]));
        assert_eq!(blocks(690), Some(vec![(2, 690), (3, 298)]));
        // the first, a later one, 50 and 3 pairs: 574; the other two beside 224: 498
        assert_eq!(blocks(689), Some(vec![(1, 574), (3, 498)]));
        assert_eq!(blocks(574), Some(vec![(1, 574), (3, 498)]));
        assert_eq!(blocks(573), None);
        let none = blocks_within(&[], &bytes, 300, 0);
        assert_eq!(none, Some(Vec::new()));
    }

    /// The last rows must fit in the last strips, not only the sum in the sum.
    #[test]
    fn rows_stay_within_the_strips_they_replace() {
        assert!(never_more(&[9, 5, 1], &[5, 5, 5], (0, 0)));
        assert!(!never_more(&[1, 5, 6], &[5, 5, 5], (0, 0)));
        assert!(!never_more(&[1, 5, 5], &[5, 5, 5], (1, 0)));
        assert!(never_more(&[1, 5, 6], &[5, 5, 5], (0, 1)));
        assert!(!never_more(&[16, 0, 0], &[5, 5, 5], (0, 0)));
    }

    /// Rows read back the products they were made from, on the blocks and on virtuals in any
    /// order; a virtual or a pair that is not there gives zero.
    #[test]
    fn a_square_is_its_products() {
        let p = PairBlocks {
            j: 2,
            on: vec![vec![4, 1], vec![3]],
        };
        let value = |a: usize, b: usize| (10 * a + b) as f64;
        let product = |(a, b): (&[usize], &[usize])| {
            Ok(Array2::from_shape_fn((a.len(), b.len()), |(r, c)| {
                value(a[r], b[c])
            }))
        };
        let x = square((0, &p), &product).unwrap();
        let rows = PairRows {
            rows: vec![RwLock::new(vec![Square {
                j: 2,
                on: vec![4, 1, 3],
                x,
            }])],
            blocks: 1,
            made_beside: 0,
            _charge: ferric_core::memory::pool::Reservation::inert("test"),
        };
        let got = rows.row(0, 1..3, (&[3, 0, 4], &[1, 4])).unwrap();
        for (r, a) in [3, 0, 4].into_iter().enumerate() {
            for (c, b) in [1, 4].into_iter().enumerate() {
                let want = if a == 0 { 0.0 } else { value(a, b) };
                assert_eq!((got[(r, c)], got[(r, 2 + c)]), (0.0, want));
            }
        }
        assert_eq!((rows.forget(0), rows.bytes()), (72, 0));
        // of a pair of an occupied with itself the lower blocks are the mirrored upper ones
        let own = square((2, &p), &product).unwrap();
        assert_eq!((own[(2, 0)], own[(0, 2)]), (value(4, 3), value(4, 3)));
    }
}
