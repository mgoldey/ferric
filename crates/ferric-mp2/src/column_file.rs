//! Matrices on scratch disk that are read by columns: the strips and the local fits of
//! the integral-direct path, of which a tile or a pair needs some virtuals.
//!
//! A tile reads the same few virtuals of every occupied, so the file holds the columns
//! of the first [`GROUP`] virtuals of all matrices, then those of the next ones, and a
//! reader goes over it once, in its order.
use ferric_core::FerricError;
use ferric_tensors::store::slab_file::DIRECT_MIN;
use ferric_tensors::store::{RaggedStore, Tier};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};
use std::ops::Range;

/// The virtuals whose columns lie together.
const GROUP: usize = 16;

/// The columns read at once for a tile.
const AT_ONCE: usize = 64;

/// One matrix per occupied, its columns those of some virtuals.
pub(crate) struct ColumnFile {
    store: RaggedStore<'static>,
    /// The store's row of every column.
    row_of: Vec<Vec<usize>>,
    heights: Vec<usize>,
}

/// Columns of one matrix for a reader.
pub(crate) struct Wanted<'a> {
    /// The matrix.
    pub k: usize,
    /// The rows of the matrix that are the rows of `out`, one range after another.
    pub rows: &'a [Range<usize>],
    /// `(position in out, column of the matrix, length)`.
    pub runs: &'a [(usize, usize, usize)],
    pub out: ArrayViewMut2<'a, f64>,
}

impl Wanted<'_> {
    fn columns(&self) -> usize {
        self.runs.iter().map(|&(_, _, n)| n).sum()
    }
}

/// How a reader goes over the file.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass {
    /// For a tile: up to [`AT_ONCE`] columns at once, the next ones read ahead.
    Tile,
    /// For one pair of many at once: no more than its columns of one matrix.
    Pair,
}

impl ColumnFile {
    /// Room for matrices of `heights` rows with the columns of the virtuals `cols`,
    /// ascending.
    pub(crate) fn new(
        heights: Vec<usize>,
        cols: &[&[usize]],
        what: &str,
    ) -> Result<Self, FerricError> {
        let groups = cols.iter().filter_map(|c| c.last()).max();
        let groups = groups.map_or(0, |&a| a / GROUP + 1);
        let mut row_of: Vec<Vec<usize>> =
            cols.iter().map(|c| Vec::with_capacity(c.len())).collect();
        let mut lens = Vec::with_capacity(cols.iter().map(|c| c.len()).sum());
        for g in 0..groups {
            for (k, cols) in cols.iter().enumerate() {
                let here = cols[row_of[k].len()..].iter();
                for _ in here.take_while(|&&a| a / GROUP == g) {
                    row_of[k].push(lens.len());
                    lens.push(heights[k]);
                }
            }
        }
        Ok(Self {
            store: RaggedStore::new(&lens, AT_ONCE, what, Tier::Disk)?,
            row_of,
            heights,
        })
    }

    /// Write the matrices `xs`, the first of them matrix `k`. Columns that lie together
    /// are written together.
    pub(crate) fn write(
        &mut self,
        k: usize,
        xs: &[ArrayView2<'_, f64>],
    ) -> Result<(), FerricError> {
        let mut at: Vec<(usize, usize, usize)> = Vec::new();
        for (w, x) in xs.iter().enumerate() {
            let shape = (self.heights[k + w], self.row_of[k + w].len());
            assert_eq!(x.dim(), shape, "matrix {}", k + w);
            at.extend(
                self.row_of[k + w]
                    .iter()
                    .enumerate()
                    .map(|(c, &r)| (r, w, c)),
            );
        }
        at.sort_unstable();
        let mut part: Vec<f64> = Vec::new();
        for near in at.chunk_by(|x, y| x.0 + 1 == y.0) {
            for some in near.chunks(AT_ONCE) {
                part.clear();
                for &(_, w, c) in some {
                    part.extend(xs[w].column(c));
                }
                self.store.write_rows(some[0].0, some.len(), &part)?;
            }
        }
        Ok(())
    }

    /// Wait for the writes.
    pub(crate) fn finish(&mut self) -> Result<(), FerricError> {
        self.store.finish_writes()
    }

    /// Fill every `out` of `wanted` in one pass over the file.
    pub(crate) fn read(&self, mut wanted: Vec<Wanted<'_>>, pass: Pass) -> Result<(), FerricError> {
        let mut at: Vec<(usize, usize, usize)> = Vec::new();
        for (w, x) in wanted.iter().enumerate() {
            let of = |&(to, from, n): &(usize, usize, usize)| {
                (0..n).map(move |d| (self.row_of[x.k][from + d], w, to + d))
            };
            at.extend(x.runs.iter().flat_map(of));
        }
        at.sort_unstable();
        let asked = |x: &Wanted<'_>| (self.heights[x.k], x.columns());
        let most = Self::most(wanted.iter().map(asked), pass);
        let (spans, ends) = self.spans(&at, most);
        self.store
            .for_each_span(&spans, pass == Pass::Tile, |s, r0, data| {
                let of = match s {
                    0 => 0..ends[0],
                    _ => ends[s - 1]..ends[s],
                };
                let base = self.store.row_offset(r0);
                let next = |x: &(usize, usize, usize), y: &(usize, usize, usize)| {
                    (x.0 + 1, x.1, x.2 + 1) == *y
                };
                for run in at[of].chunk_by(next) {
                    let (row, w, to) = run[0];
                    let x = &mut wanted[w];
                    let height = self.heights[x.k];
                    let first = self.store.row_offset(row) - base;
                    let part = &data[first..first + run.len() * height];
                    let part = ArrayView2::from_shape((run.len(), height), part)
                        .map_err(|e| FerricError::General(format!("columns of a matrix: {e}")))?;
                    let mut out = x.out.slice_mut(s![.., to..to + run.len()]);
                    let mut r = 0;
                    for rows in x.rows {
                        let n = rows.len();
                        out.slice_mut(s![r..r + n, ..])
                            .assign(&part.slice(s![.., rows.clone()]).t());
                        r += n;
                    }
                }
                Ok(())
            })
    }

    /// The rows of the store read at once for the columns `at`, which are in its order:
    /// up to `most` elements, and with what lies between two columns where that is less
    /// than a read of its own is worth. Also where in `at` each ends.
    fn spans(
        &self,
        at: &[(usize, usize, usize)],
        most: usize,
    ) -> (Vec<(usize, usize)>, Vec<usize>) {
        let (mut spans, mut ends): (Vec<(usize, usize)>, Vec<usize>) = (Vec::new(), Vec::new());
        let offset = |r: usize| self.store.row_offset(r);
        for (n, &(row, ..)) in at.iter().enumerate() {
            match spans.last_mut() {
                Some((r0, r1))
                    if row < *r1
                        || (8 * (offset(row) - offset(*r1)) <= DIRECT_MIN
                            && offset(row + 1) - offset(*r0) <= most) =>
                {
                    *r1 = (*r1).max(row + 1);
                }
                _ => {
                    spans.push((row, row + 1));
                    ends.push(n);
                }
            }
            if let Some(end) = ends.last_mut() {
                *end = n + 1;
            }
        }
        (spans, ends)
    }

    /// Matrix `k`.
    pub(crate) fn whole(&self, k: usize) -> Result<Array2<f64>, FerricError> {
        let (rows, cols) = (self.heights[k], self.row_of[k].len());
        let mut out = Array2::zeros((rows, cols));
        let all = 0..rows;
        let wanted = Wanted {
            k,
            rows: std::slice::from_ref(&all),
            runs: &[(0, 0, cols)],
            out: out.view_mut(),
        };
        self.read(vec![wanted], Pass::Pair)?;
        Ok(out)
    }

    /// The elements of one read for matrices of these rows and columns asked for.
    fn most(asked: impl Iterator<Item = (usize, usize)> + Clone, pass: Pass) -> usize {
        let one = |(rows, cols): (usize, usize)| match pass {
            Pass::Tile => rows * AT_ONCE,
            Pass::Pair => rows * cols.min(AT_ONCE),
        };
        let all = asked.clone().map(|(rows, cols)| rows * cols).sum();
        asked.map(one).max().unwrap_or(0).min(all)
    }

    /// Bytes [`ColumnFile::read`] holds for matrices of these rows and columns asked
    /// for.
    pub(crate) fn buffer_bytes(
        asked: impl Iterator<Item = (usize, usize)> + Clone,
        pass: Pass,
    ) -> usize {
        let buffers = match pass {
            Pass::Tile => 2,
            Pass::Pair => 1,
        };
        8 * buffers * Self::most(asked, pass)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_tensors::store::trace::record_io;

    fn value(k: usize, r: usize, c: usize) -> f64 {
        ((k + 1) * (r + 3) * (c + 7)) as f64 / 7.0
    }

    /// Every pass gives the bits written, for rows and columns in any order, matrices
    /// that lack some virtuals, and matrices with nothing in them.
    #[test]
    fn columns_come_back_with_their_bits() {
        let third: Vec<usize> = (0..150).filter(|a| a % 3 == 0).collect();
        let all: Vec<usize> = (0..150).collect();
        let cols: [&[usize]; 4] = [&all, &[3, 4, 90, 91], &[], &third];
        let heights = vec![7, 0, 5, 3];
        let of =
            |k: usize| Array2::from_shape_fn((heights[k], cols[k].len()), |(r, c)| value(k, r, c));
        let x: Vec<_> = (0..4).map(of).collect();
        let mut file = ColumnFile::new(heights.clone(), &cols, "test").unwrap();
        file.write(2, &[x[2].view(), x[3].view()]).unwrap();
        file.write(0, &[x[0].view()]).unwrap();
        file.write(1, &[x[1].view()]).unwrap();
        file.finish().unwrap();
        for (k, x) in x.iter().enumerate() {
            assert_eq!(&file.whole(k).unwrap(), x, "{k}");
        }
        // rows 1, 2 and 5 of columns 140.., 3 and 70..140 of the first, after a column
        // that nobody fills, with some of the last
        for pass in [Pass::Tile, Pass::Pair] {
            let mut a = Array2::from_elem((3, 82), -1.0);
            let mut b = Array2::from_elem((3, 2), -1.0);
            let runs = [(1, 140, 10), (11, 3, 1), (12, 70, 70)];
            let (first, last) = ([1..3, 5..6], 0..3);
            let wanted = vec![
                Wanted {
                    k: 3,
                    rows: std::slice::from_ref(&last),
                    runs: &[(1, 0, 1), (0, 49, 1)],
                    out: b.view_mut(),
                },
                Wanted {
                    k: 0,
                    rows: &first,
                    runs: &runs,
                    out: a.view_mut(),
                },
            ];
            file.read(wanted, pass).unwrap();
            for (r, from) in [1, 2, 5].into_iter().enumerate() {
                assert_eq!(a[(r, 0)], -1.0);
                for &(to, c, n) in &runs {
                    for d in 0..n {
                        assert_eq!(a[(r, to + d)].to_bits(), value(0, from, c + d).to_bits());
                    }
                }
                assert_eq!([b[(r, 0)], b[(r, 1)]], [value(3, r, 49), value(3, r, 0)]);
            }
        }
    }

    /// The columns of a tile of every matrix are read together, not matrix by matrix.
    #[test]
    fn a_tile_is_read_in_few_pieces() {
        const NO: usize = 24;
        const ROWS: usize = 600;
        let all: Vec<usize> = (0..64).collect();
        let ((), io) = record_io(|| {
            let mut file = ColumnFile::new(vec![ROWS; NO], &[&all[..]; NO], "test").unwrap();
            let x: Vec<_> = (0..NO)
                .map(|k| Array2::from_shape_fn((ROWS, 64), |(r, c)| value(k, r, c)))
                .collect();
            let x: Vec<_> = x.iter().map(|x| x.view()).collect();
            file.write(0, &x).unwrap();
            file.finish().unwrap();
            let rows = 0..ROWS;
            let mut out = vec![Array2::zeros((ROWS, 16)); NO];
            let runs = [(0, 16, 8), (8, 48, 8)];
            let wanted = out.iter_mut().enumerate().map(|(k, out)| Wanted {
                k,
                rows: std::slice::from_ref(&rows),
                runs: &runs,
                out: out.view_mut(),
            });
            file.read(wanted.collect(), Pass::Tile).unwrap();
            for (k, out) in out.iter().enumerate() {
                assert_eq!(out[(5, 9)], value(k, 5, 49));
            }
        });
        // two groups of 16 columns of 24 matrices, 64 at once: 6 reads each, not 24
        assert_eq!((io[0].calls.reads, io[0].calls.writes), (12, 24));
    }
}
