//! Matrices on scratch disk that are read by columns: the strips and the local fits of
//! the integral-direct path, of which a tile or a pair needs some virtuals.
use ferric_core::FerricError;
use ferric_tensors::store::{RaggedStore, Tier};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};
use std::ops::Range;

/// The columns written or read at once.
const AT_ONCE: usize = 64;

/// One matrix per occupied, its columns one after another.
pub(crate) struct ColumnFile {
    store: RaggedStore<'static>,
    /// The store's row of the first column of each matrix.
    first: Vec<usize>,
    shapes: Vec<(usize, usize)>,
}

impl ColumnFile {
    /// Room for matrices of these shapes.
    pub(crate) fn new(shapes: &[(usize, usize)], what: &str) -> Result<Self, FerricError> {
        let columns = |&(rows, cols): &(usize, usize)| std::iter::repeat_n(rows, cols);
        let lens: Vec<usize> = shapes.iter().flat_map(columns).collect();
        let mut at = 0;
        let first = |&(_, cols): &(usize, usize)| {
            at += cols;
            at - cols
        };
        Ok(Self {
            first: shapes.iter().map(first).collect(),
            shapes: shapes.to_vec(),
            store: RaggedStore::new(&lens, AT_ONCE, what, Tier::Disk)?,
        })
    }

    /// Write matrix `k`.
    pub(crate) fn write(&mut self, k: usize, x: ArrayView2<'_, f64>) -> Result<(), FerricError> {
        assert_eq!(x.dim(), self.shapes[k], "matrix {k}");
        for from in (0..x.ncols()).step_by(AT_ONCE) {
            let to = x.ncols().min(from + AT_ONCE);
            let part = x.slice(s![.., from..to]);
            let part: Vec<f64> = part.t().iter().copied().collect();
            self.store
                .write_rows(self.first[k] + from, to - from, &part)?;
        }
        Ok(())
    }

    /// Wait for the writes.
    pub(crate) fn finish(&mut self) -> Result<(), FerricError> {
        self.store.finish_writes()
    }

    /// The columns `runs`, as `(position in out, column, length)`, of matrix `k` into
    /// `out`, whose rows are the ranges `rows` of the matrix, one after another.
    pub(crate) fn read(
        &self,
        k: usize,
        rows: &[Range<usize>],
        runs: &[(usize, usize, usize)],
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), FerricError> {
        let height = self.shapes[k].0;
        if out.is_empty() {
            return Ok(());
        }
        let mut buf = Vec::new();
        for &(to, from, n) in runs {
            for done in (0..n).step_by(AT_ONCE) {
                let width = AT_ONCE.min(n - done);
                let first = self.first[k] + from + done;
                let put = |x: &[f64]| {
                    let x = ArrayView2::from_shape((width, height), x)
                        .map_err(|e| FerricError::General(format!("columns of matrix {k}: {e}")))?;
                    let mut out = out.slice_mut(s![.., to + done..to + done + width]);
                    let mut row = 0;
                    for rows in rows {
                        let n = rows.len();
                        let part = x.slice(s![.., rows.clone()]);
                        out.slice_mut(s![row..row + n, ..]).assign(&part.t());
                        row += n;
                    }
                    Ok::<_, FerricError>(())
                };
                self.store.with_rows(first, width, &mut buf, put)??;
            }
        }
        Ok(())
    }

    /// Matrix `k`.
    pub(crate) fn whole(&self, k: usize) -> Result<Array2<f64>, FerricError> {
        let (rows, cols) = self.shapes[k];
        let mut out = Array2::zeros((rows, cols));
        let all = 0..rows;
        self.read(
            k,
            std::slice::from_ref(&all),
            &[(0, 0, cols)],
            out.view_mut(),
        )?;
        Ok(out)
    }

    /// Bytes [`ColumnFile::read`] holds for `cols` columns of `rows`.
    pub(crate) fn buffer_bytes(rows: usize, cols: usize) -> usize {
        8 * rows * cols.min(AT_ONCE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_come_back_with_their_bits() {
        let shapes = [(7, 150), (0, 4), (5, 0), (3, 64)];
        let of = |k: usize| {
            Array2::from_shape_fn(shapes[k], |(r, c)| {
                ((k + 1) * (r + 3) * (c + 7)) as f64 / 7.0
            })
        };
        let mut file = ColumnFile::new(&shapes, "test").unwrap();
        for k in [3, 0, 1, 2] {
            file.write(k, of(k).view()).unwrap();
        }
        file.finish().unwrap();
        for k in 0..4 {
            assert_eq!(file.whole(k).unwrap(), of(k), "{k}");
        }
        // rows 1, 2 and 5 of the columns 140.., 3 and 70..140, after an empty one
        let mut out = Array2::from_elem((3, 82), -1.0);
        let runs = [(1, 140, 10), (11, 3, 1), (12, 70, 70)];
        file.read(0, &[1..3, 5..6], &runs, out.view_mut()).unwrap();
        let x = of(0);
        for (r, from) in [1, 2, 5].into_iter().enumerate() {
            assert_eq!(out[(r, 0)], -1.0);
            for &(to, c, n) in &runs {
                for d in 0..n {
                    assert_eq!(out[(r, to + d)].to_bits(), x[(from, c + d)].to_bits());
                }
            }
        }
    }
}
