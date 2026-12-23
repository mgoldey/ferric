//! The exact AO integrals `(μν|λσ)`: the whole tensor ([`dense_ao_eri`](crate::dense_eri::dense_ao_eri)) or
//! any range of its rows ([`AoEriRows`](crate::dense_eri::AoEriRows)), row `μ`, column `(ν n + λ) n + σ`.

use crate::basis_bridge::PreparedBasis;
use crate::engine::Engine;
use crate::engine_pool::EnginePool;
use crate::operator::Operator;
use ferric_core::FerricError;
use ndarray::ArrayViewMut2;
use rayon::prelude::*;

/// libint precision of the quartets.
pub const PRECISION: f64 = 1e-14;

/// Computes rows of `(μν|λσ)`.
pub struct AoEriRows<'a> {
    prep: &'a PreparedBasis,
    pool: EnginePool,
    /// Canonical shell pairs `(s1 >= s2)`.
    pairs: Vec<(usize, usize)>,
}

/// The shared output of the scatter.
struct RowsPtr(*mut f64);
// SAFETY: tasks write disjoint element sets (each AO element is produced by
// exactly one canonical quartet, owned by exactly one task); no aliasing.
unsafe impl Send for RowsPtr {}
unsafe impl Sync for RowsPtr {}

impl<'a> AoEriRows<'a> {
    /// The integrals of `op` over `prep`. `op` is honored, so attenuated
    /// operators work too.
    pub fn new(prep: &'a PreparedBasis, op: Operator) -> Result<Self, FerricError> {
        let nsh = prep.nshells();
        Ok(Self {
            prep,
            pool: EnginePool::new(op, prep, PRECISION)?,
            pairs: (0..nsh)
                .flat_map(|s1| (0..=s1).map(move |s2| (s1, s2)))
                .collect(),
        })
    }

    /// Rows `μ0 .. μ0 + out.nrows()` into `out` (`nbas³` columns, zeroed: a
    /// quartet libint screens to nothing is left as it is).
    pub fn fill(&self, mu0: usize, mut out: ArrayViewMut2<'_, f64>) -> Result<(), FerricError> {
        let n = self.prep.nbasis();
        let rows = out.nrows();
        if mu0 + rows > n || out.ncols() != n.pow(3) {
            return Err(FerricError::General(format!(
                "AO integral rows {mu0}..{} x {} of an {n}-function basis",
                mu0 + rows,
                out.ncols()
            )));
        }
        let out = out.as_slice_mut().ok_or_else(|| {
            FerricError::General("AO integral rows: the panel is not contiguous".to_string())
        })?;
        let ptr = RowsPtr(out.as_mut_ptr());
        if rows == n {
            self.scatter(&ptr, None);
        } else if rows > 0 {
            self.scatter(&ptr, Some((mu0, mu0 + rows)));
        }
        Ok(())
    }

    /// Evaluate every canonical quartet with a shell in `range` (all of them
    /// for `None`), in parallel over the first pair.
    fn scatter(&self, out: &RowsPtr, range: Option<(usize, usize)>) {
        let (dims, offs) = (self.prep.shell_dims(), self.prep.shell_offsets());
        let in_range = |s: usize| match range {
            None => true,
            Some((lo, hi)) => offs[s] < hi && offs[s] + dims[s] > lo,
        };
        let touching: Vec<usize> = (0..self.pairs.len())
            .filter(|&p| in_range(self.pairs[p].0) || in_range(self.pairs[p].1))
            .collect();
        let touching = &touching;
        self.pairs
            .par_iter()
            .enumerate()
            .for_each(|(p12, &(s1, s2))| {
                self.pool.with(|eng| {
                    let mut one = |p34: usize| {
                        let (s3, s4) = self.pairs[p34];
                        let sh = [s1, s2, s3, s4];
                        match range {
                            // SAFETY (both): the ranges are those `out` was
                            // sized for in `fill`, and this task owns the
                            // quartet's elements.
                            None => unsafe { self.quartet(eng, sh, out, Some) },
                            Some((lo, hi)) => unsafe {
                                self.quartet(eng, sh, out, |m| (m >= lo && m < hi).then(|| m - lo))
                            },
                        }
                    };
                    if in_range(s1) || in_range(s2) {
                        (0..=p12).for_each(&mut one);
                    } else {
                        touching
                            .iter()
                            .copied()
                            .take_while(|&p34| p34 <= p12)
                            .for_each(&mut one);
                    }
                });
            });
    }

    /// Evaluate one quartet and write it to its eight images; `row(μ)` is the
    /// row of `out` that holds `μ`, `None` when no row does.
    ///
    /// # Safety
    ///
    /// Every `row(μ)` is a row of `out` (rows of `nbas³`), and no other task
    /// writes this quartet's elements.
    #[inline(always)]
    unsafe fn quartet(
        &self,
        eng: &mut Engine,
        [s1, s2, s3, s4]: [usize; 4],
        out: &RowsPtr,
        row: impl Fn(usize) -> Option<usize>,
    ) {
        let n = self.prep.nbasis();
        let (dims, offs) = (self.prep.shell_dims(), self.prep.shell_offsets());
        let Some(q) = eng.compute_quartet(self.prep, s1, s2, s3, s4) else {
            return;
        };
        let (n1, n2, n3, n4) = (dims[s1], dims[s2], dims[s3], dims[s4]);
        for a in 0..n1 {
            let mu = offs[s1] + a;
            for b in 0..n2 {
                let nu = offs[s2] + b;
                for c in 0..n3 {
                    let la = offs[s3] + c;
                    for d in 0..n4 {
                        let sg = offs[s4] + d;
                        let val = q[((a * n2 + b) * n3 + c) * n4 + d];
                        for [i, j, k, l] in [
                            [mu, nu, la, sg],
                            [nu, mu, la, sg],
                            [mu, nu, sg, la],
                            [nu, mu, sg, la],
                            [la, sg, mu, nu],
                            [sg, la, mu, nu],
                            [la, sg, nu, mu],
                            [sg, la, nu, mu],
                        ] {
                            if let Some(r) = row(i) {
                                // SAFETY: r is a row of `out` and j, k, l < n
                                // (this function's contract).
                                unsafe { *out.0.add(((r * n + j) * n + k) * n + l) = val };
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Build the dense AO ERI tensor `(μν|λσ)` exactly, with no density fitting.
///
/// Returns a flat `nbas⁴` buffer indexed `((μ·n + ν)·n + λ)·n + σ`, in chemist
/// notation. Uses 8-fold permutational symmetry, so only ~1/8 of the shell quartets
/// are evaluated and each is scattered to its distinct images.
///
/// This is O(nbas⁴) memory. Callers must apply their own memory guard; this
/// function does not (the caller knows what else it holds co-resident).
/// `ferric_mp2::ao_eri::AoEri` is the same tensor with a place to live.
pub fn dense_ao_eri(prep: &PreparedBasis, op: Operator) -> Result<Vec<f64>, FerricError> {
    let n = prep.nbasis();
    let mut ao = vec![0.0f64; n.pow(4)];
    let view = ArrayViewMut2::from_shape((n, n.pow(3)), &mut ao)
        .map_err(|e| FerricError::General(format!("AO integral shape: {e}")))?;
    AoEriRows::new(prep, op)?.fill(0, view)?;
    Ok(ao)
}
