//! `AoIntegrals.df_mo_batches(aux, c1, c2)`: `df_mo`'s fitted
//! B^P_pq = Σ_Q (V^-1/2)_PQ (Q|μν) C1_μp C2_νq streamed in batches of the
//! first MO index p, under a memory budget, so a Python prototype never holds
//! the full (naux, k1, k2) tensor or the AO (P|μν) tensor.
//!
//! Every kernel is an existing one: raw (P|μν) aux-row blocks from
//! `ferric_integrals::threeindex::eri3_block`, the metric from
//! `coulomb_metric_2c` and its inverse square root from RI-MP2's
//! `metric_inverse_sqrt` (Cholesky, or a regularized eigh for erf), exactly
//! the pieces `df_mo` uses. Only the order of the (exact) contractions differs.
//!
//! # Paths and memory planner ([`df_batch_plan`])
//!
//! Sizes in f64 words; A = naux, n = nao, b = batch rows, a = aux rows per
//! raw (P|μν) block, T = A·b·k2 (one batch, before and after fitting).
//!
//! * half-transformed: (P|μ q) = Σ_ν (P|μν) C2_νq is built ONCE (aux block by
//!   aux block, so the AO tensor is never whole) and kept; each batch is then
//!   two GEMMs (C1 over μ, then the metric). Peak
//!   max(2·A², A² + A·n·k2 + T + max(a·n², 2·T)).
//! * recompute: each batch rebuilds the raw (P|μν) blocks and contracts them
//!   with C1[:, batch] and C2 directly. Peak
//!   max(2·A², A² + 2·T + max(a·n², T)).
//!
//! The 2·A² is the metric and its factor while the factor is formed; A² stays
//! resident. One T in each stage is the PREVIOUS batch, which a `for` loop
//! still holds while the next is computed (measured: without it, benzene
//! cc-pVTZ at max_gb=0.25 overshot the plan by one batch). Not counted: the
//! libint 3-center engines, one per rayon worker inside `eri3_block`
//! (measured ~20 MiB each for benzene cc-pVTZ / cc-pVTZ-RI) and per-worker
//! GEMM scratch (one (b, n) or (n, k2) panel per thread), as in `ao2mo`.
//!
//! Half-transformed runs whenever its peak fits at the batch size (it
//! computes each 3-index integral once; recompute computes them once per
//! batch). Unless `batch_size` is given, the batch is the largest that fits,
//! with a raw block of at least one aux shell (one aux row if even that does
//! not fit); the raw block then grows into what is left, up to all of A.
//! When neither path fits one row (b = 1, a = 1) the call raises `ValueError`
//! naming the GiB that one row needs.

use super::{checked_coeffs, make_err, parse_operator, PyAoIntegrals, DEFAULT_ERI_MAX_GB};
use crate::PyBasisSet;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::threeindex::{coulomb_metric_2c, eri3_block};
use ndarray::{s, Array2, Array3, Axis};
use numpy::{PyArray3, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

const GIB: f64 = (1u64 << 30) as f64;

/// The two ways a batch is produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DfBatchPath {
    /// (P|μ q) held for the iterator's lifetime; batches are GEMMs only.
    HalfTransformed,
    /// Raw (P|μν) blocks recomputed for every batch.
    Recompute,
}

impl DfBatchPath {
    fn name(self) -> &'static str {
        match self {
            DfBatchPath::HalfTransformed => "half-transformed",
            DfBatchPath::Recompute => "recompute",
        }
    }
}

/// Problem sizes the planner reads.
#[derive(Clone, Copy, Debug)]
pub(super) struct DfDims {
    pub naux: usize,
    pub nao: usize,
    pub k1: usize,
    pub k2: usize,
    /// Largest aux shell: the raw block floor below which `eri3_block`
    /// recomputes a straddling shell once per block.
    pub max_aux_shell: usize,
}

/// What [`df_batch_plan`] picked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DfBatchPlan {
    pub path: DfBatchPath,
    /// Rows of p per batch (≥ 1; the last batch may be smaller).
    pub batch: usize,
    /// Aux rows per raw (P|μν) block.
    pub aux_block: usize,
    /// Peak f64 words of the plan (module docs).
    pub peak_words: usize,
}

/// Peak words of `path` at `b` batch rows and `a` raw aux rows (module docs).
fn peak(path: DfBatchPath, d: DfDims, b: usize, a: usize) -> usize {
    let metric = d.naux.saturating_mul(d.naux);
    let t = d.naux.saturating_mul(b).saturating_mul(d.k2);
    let slab = a.saturating_mul(d.nao).saturating_mul(d.nao);
    let stage = match path {
        DfBatchPath::HalfTransformed => {
            let half = d.naux.saturating_mul(d.nao).saturating_mul(d.k2);
            metric
                .saturating_add(half)
                .saturating_add(t)
                .saturating_add(slab.max(t.saturating_mul(2)))
        }
        DfBatchPath::Recompute => metric
            .saturating_add(t.saturating_mul(2))
            .saturating_add(slab.max(t)),
    };
    stage.max(metric.saturating_mul(2))
}

/// Largest `x` in `[lo, hi]` with `fits(x)`, for `fits` monotone decreasing;
/// `None` when `fits(lo)` fails.
fn largest(lo: usize, hi: usize, fits: impl Fn(usize) -> bool) -> Option<usize> {
    if lo > hi || !fits(lo) {
        return None;
    }
    let (mut ok, mut bad) = (lo, hi + 1);
    while bad - ok > 1 {
        let mid = ok + (bad - ok) / 2;
        if fits(mid) {
            ok = mid;
        } else {
            bad = mid;
        }
    }
    Some(ok)
}

/// The path, batch rows and raw block for `d` under `budget_words`
/// (module docs). `batch` = the caller's `batch_size`, clamped to k1.
/// `Err` carries the user-facing reason.
pub(super) fn df_batch_plan(
    d: DfDims,
    batch: Option<usize>,
    budget_words: usize,
) -> Result<DfBatchPlan, String> {
    let rows = d.k1.max(1);
    let naux = d.naux.max(1);
    let shell_floor = d.max_aux_shell.clamp(1, naux);
    for path in [DfBatchPath::HalfTransformed, DfBatchPath::Recompute] {
        let fits = |b: usize, a: usize| peak(path, d, b, a) <= budget_words;
        // Raw block floor: one aux shell when that fits one row, else one row.
        let floor = if fits(1, shell_floor) { shell_floor } else { 1 };
        let b = match batch {
            Some(b) => {
                let b = b.min(rows);
                if !fits(b, floor) {
                    continue;
                }
                b
            }
            None => match largest(1, rows, |b| fits(b, floor)) {
                Some(b) => b,
                None => continue,
            },
        };
        let a = largest(floor, naux, |a| fits(b, a)).unwrap_or(floor);
        return Ok(DfBatchPlan {
            path,
            batch: b,
            aux_block: a,
            peak_words: peak(path, d, b, a),
        });
    }
    let gb = |w: usize| w as f64 * 8.0 / GIB;
    let budget = gb(budget_words);
    Err(match batch {
        Some(b) if b.min(rows) > 1 && peak(DfBatchPath::Recompute, d, 1, 1) <= budget_words => {
            let b = b.min(rows);
            format!(
                "df_mo_batches: batch_size={b} needs {:.3e} GiB > max_gb={budget:.3e} (recompute \
                 path); lower batch_size or leave it unset",
                gb(peak(DfBatchPath::Recompute, d, b, 1))
            )
        }
        _ => format!(
            "df_mo_batches: even one row of p needs {:.3e} GiB > max_gb={budget:.3e} (naux={}, \
             nao={}, k2={}: the metric, two fitted rows and one raw aux row); raise max_gb",
            gb(peak(DfBatchPath::Recompute, d, 1, 1)),
            d.naux,
            d.nao,
            d.k2
        ),
    })
}

/// out[P, r, c] = Σ_μν cl_μr cr_νc raw[P, μ, ν] for one raw block, as
/// (rows, kl·kr); the smaller of kl, kr is contracted first. Parallel over P
/// (disjoint output rows).
fn mo_block(raw: &Array3<f64>, cl: &Array2<f64>, cr: &Array2<f64>) -> Array2<f64> {
    let (kl, kr) = (cl.ncols(), cr.ncols());
    let mut out = Array2::<f64>::zeros((raw.shape()[0], kl * kr));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(raw.axis_iter(Axis(0)).into_par_iter())
        .for_each(|(mut row, g)| {
            let m = if kl <= kr {
                cl.t().dot(&g).dot(cr)
            } else {
                cl.t().dot(&g.dot(cr))
            };
            row.iter_mut().zip(m.iter()).for_each(|(o, v)| *o = *v);
        });
    out
}

/// Aux-row block edges `[p0, p1)` of width `block` over `naux`.
fn aux_blocks(naux: usize, block: usize) -> impl Iterator<Item = (usize, usize)> {
    let block = block.max(1);
    (0..naux)
        .step_by(block)
        .map(move |p0| (p0, (p0 + block).min(naux)))
}

/// (P|μ q) = Σ_ν (P|μν) C2_νq as (naux, nao, k2), from raw blocks of
/// `aux_block` rows (the AO tensor is never whole).
fn half_transform(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    c2: &Array2<f64>,
    aux_block: usize,
) -> Result<Array3<f64>, FerricError> {
    let (naux, nao, k2) = (dfbs.nbasis(), obs.nbasis(), c2.ncols());
    let mut half = Array3::<f64>::zeros((naux, nao, k2));
    for (p0, p1) in aux_blocks(naux, aux_block) {
        let raw = eri3_block(op, obs, dfbs, p0, p1)?;
        half.slice_mut(s![p0..p1, .., ..])
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(raw.axis_iter(Axis(0)).into_par_iter())
            .for_each(|(mut h, g)| h.assign(&g.dot(c2)));
    }
    Ok(half)
}

/// The iterator `AoIntegrals.df_mo_batches` returns.
///
/// Yields `(i0, i1, B)` with B = `df_mo(aux, c1, c2)[:, i0:i1, :]`, shape
/// (naux, i1 - i0, k2), for consecutive row ranges covering `0..k1`.
/// `len()` is the total number of batches; `path` says which algorithm
/// runs ("half-transformed" or "recompute"); `batch_size`, `aux_block` and
/// `peak_gb` report the plan (module docs of `blocks/df_batches.rs`).
#[pyclass]
#[pyo3(name = "DfMoBatches")]
pub(super) struct PyDfMoBatches {
    ints: Py<PyAoIntegrals>,
    op: Operator,
    dfbs: PreparedBasis,
    c1: Array2<f64>,
    c2: Array2<f64>,
    v_is: Array2<f64>,
    /// (naux, nao, k2) on the half-transformed path.
    half: Option<Array3<f64>>,
    plan: DfBatchPlan,
    next_row: usize,
}

impl PyDfMoBatches {
    /// Fitted B for rows [i0, i1) of p, (naux, i1 - i0, k2).
    fn batch(&self, i0: usize, i1: usize) -> Result<Array3<f64>, FerricError> {
        let ints = self.ints.get();
        let (naux, k2) = (self.dfbs.nbasis(), self.c2.ncols());
        let c1b = self.c1.slice(s![.., i0..i1]).to_owned();
        let nb = i1 - i0;
        let t = match &self.half {
            Some(half) => {
                let mut t = Array2::<f64>::zeros((naux, nb * k2));
                t.axis_iter_mut(Axis(0))
                    .into_par_iter()
                    .zip(half.axis_iter(Axis(0)).into_par_iter())
                    .for_each(|(mut row, h)| {
                        let m = c1b.t().dot(&h);
                        row.iter_mut().zip(m.iter()).for_each(|(o, v)| *o = *v);
                    });
                t
            }
            None => {
                let mut t = Array2::<f64>::zeros((naux, nb * k2));
                for (p0, p1) in aux_blocks(naux, self.plan.aux_block) {
                    let raw = eri3_block(self.op, &ints.prep, &self.dfbs, p0, p1)?;
                    let mo = mo_block(&raw, &c1b, &self.c2);
                    drop(raw);
                    t.slice_mut(s![p0..p1, ..]).assign(&mo);
                }
                t
            }
        };
        let mut b = Array2::<f64>::zeros((naux, nb * k2));
        ferric_core::linalg::par_gemm_into(1.0, &self.v_is.view(), &t.view(), 0.0, b.view_mut());
        drop(t);
        Ok(b.into_shape_with_order((naux, nb, k2)).expect("contiguous"))
    }

    fn nbatches(&self) -> usize {
        self.c1.ncols().div_ceil(self.plan.batch.max(1))
    }
}

#[pymethods]
impl PyDfMoBatches {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<(usize, usize, Bound<'py, PyArray3<f64>>)>> {
        let k1 = slf.c1.ncols();
        let i0 = slf.next_row;
        if i0 >= k1 {
            return Ok(None);
        }
        let i1 = (i0 + slf.plan.batch).min(k1);
        let this: &PyDfMoBatches = &slf;
        let b = py.allow_threads(|| this.batch(i0, i1)).map_err(make_err)?;
        slf.next_row = i1;
        Ok(Some((i0, i1, PyArray3::from_owned_array(py, b))))
    }
    fn __len__(&self) -> usize {
        self.nbatches()
    }
    /// "half-transformed" or "recompute".
    #[getter]
    fn path(&self) -> &'static str {
        self.plan.path.name()
    }
    /// Rows of p per batch (the last may be smaller).
    #[getter]
    fn batch_size(&self) -> usize {
        self.plan.batch
    }
    /// Aux rows per raw (P|μν) block.
    #[getter]
    fn aux_block(&self) -> usize {
        self.plan.aux_block
    }
    /// The planned peak, GiB (module docs; per-worker scratch not counted).
    #[getter]
    fn peak_gb(&self) -> f64 {
        self.plan.peak_words as f64 * 8.0 / GIB
    }
    /// Number of auxiliary functions (B's first axis).
    #[getter]
    fn naux(&self) -> usize {
        self.dfbs.nbasis()
    }
    fn __repr__(&self) -> String {
        format!(
            "DfMoBatches(path='{}', naux={}, k1={}, k2={}, batch_size={}, batches={})",
            self.plan.path.name(),
            self.dfbs.nbasis(),
            self.c1.ncols(),
            self.c2.ncols(),
            self.plan.batch,
            self.nbatches()
        )
    }
}

/// The keyword arguments of `AoIntegrals.df_mo_batches`: the batching
/// request (`batch_size`, `max_gb`) and the two-electron operator.
pub(super) struct DfMoBatchesOptions<'a> {
    pub(super) batch_size: Option<usize>,
    pub(super) max_gb: Option<f64>,
    pub(super) operator: &'a str,
    pub(super) omega: Option<f64>,
}

/// `AoIntegrals.df_mo_batches`, called from the `#[pymethods]` block.
pub(super) fn df_mo_batches(
    slf: &Bound<'_, PyAoIntegrals>,
    aux: &PyBasisSet,
    c1: PyReadonlyArray2<'_, f64>,
    c2: PyReadonlyArray2<'_, f64>,
    opts: DfMoBatchesOptions<'_>,
) -> PyResult<PyDfMoBatches> {
    let DfMoBatchesOptions {
        batch_size,
        max_gb,
        operator,
        omega,
    } = opts;
    let py = slf.py();
    let ints = slf.get();
    let op = parse_operator(operator, omega)?;
    let n = ints.prep.nbasis();
    let (c1, c2) = (checked_coeffs(c1, n, "c1")?, checked_coeffs(c2, n, "c2")?);
    if batch_size == Some(0) {
        return Err(crate::errors::input_err(
            "df_mo_batches: batch_size must be >= 1",
        ));
    }
    let max_gb = max_gb.unwrap_or(DEFAULT_ERI_MAX_GB);
    if !(max_gb.is_finite() && max_gb > 0.0) {
        return Err(crate::errors::input_err(format!(
            "df_mo_batches: max_gb must be a positive finite number, got {max_gb}"
        )));
    }
    let dfbs = ints.aux_prep(aux)?;
    let dims = DfDims {
        naux: dfbs.nbasis(),
        nao: n,
        k1: c1.ncols(),
        k2: c2.ncols(),
        max_aux_shell: dfbs.shell_dims().iter().copied().max().unwrap_or(1),
    };
    let budget_words = (max_gb * GIB / 8.0) as usize;
    let plan = df_batch_plan(dims, batch_size, budget_words).map_err(crate::errors::input_err)?;
    let obs = &ints.prep;
    let (v_is, half) = py
        .allow_threads(|| -> Result<_, FerricError> {
            let v = coulomb_metric_2c(op, &dfbs)?;
            let v_is = ferric_mp2::rimp2::metric_inverse_sqrt(&v, op)?;
            drop(v);
            let half = match plan.path {
                DfBatchPath::HalfTransformed => {
                    Some(half_transform(op, obs, &dfbs, &c2, plan.aux_block)?)
                }
                DfBatchPath::Recompute => None,
            };
            Ok((v_is, half))
        })
        .map_err(make_err)?;
    ints.log
        .note(ints.op_use("df_mo_batches", operator, omega, Some(aux)));
    Ok(PyDfMoBatches {
        ints: slf.clone().unbind(),
        op,
        dfbs,
        c1,
        c2,
        v_is,
        half,
        plan,
        next_row: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims() -> DfDims {
        DfDims {
            naux: 100,
            nao: 50,
            k1: 40,
            k2: 30,
            max_aux_shell: 7,
        }
    }

    #[test]
    fn roomy_budget_takes_half_transformed_in_one_batch() {
        let p = df_batch_plan(dims(), None, usize::MAX / 4).unwrap();
        assert_eq!(p.path, DfBatchPath::HalfTransformed);
        assert_eq!((p.batch, p.aux_block), (40, 100));
    }

    #[test]
    fn budget_below_the_half_tensor_recomputes_and_one_row_floor_refuses() {
        let d = dims();
        let half = d.naux * d.nao * d.k2;
        let p = df_batch_plan(d, None, half).unwrap();
        assert_eq!(p.path, DfBatchPath::Recompute);
        assert!(p.peak_words <= half);
        let one_row = peak(DfBatchPath::Recompute, d, 1, 1);
        assert!(df_batch_plan(d, None, one_row).is_ok());
        let e = df_batch_plan(d, None, one_row - 1).unwrap_err();
        assert!(e.contains("one row"), "{e}");
    }

    #[test]
    fn plans_never_exceed_the_budget_and_batch_size_clamps() {
        let d = dims();
        for w in (20_000..400_000).step_by(7_919) {
            if let Ok(p) = df_batch_plan(d, None, w) {
                assert!(p.peak_words <= w);
            }
        }
        let p = df_batch_plan(d, Some(1000), usize::MAX / 4).unwrap();
        assert_eq!(p.batch, 40);
    }
}
