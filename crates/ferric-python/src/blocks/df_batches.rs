//! `AoIntegrals.df_mo_batches(aux, c1, c2)`: `df_mo`'s fitted
//! B^P_pq = Σ_Q (V^-1/2)_PQ (Q|μν) C1_μp C2_νq streamed in batches of the
//! first MO index p, under a memory budget that bounds the batch and raw aux
//! block sizes: the full (naux, k1, k2) tensor and the AO (P|μν) tensor are
//! never held unless they fit the budget (a roomy budget takes all of k1 in
//! one batch and all of naux in one raw block).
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
//! raw (P|μν) block, T = A·b·k2 (one batch, before and after fitting),
//! C = n·(k1 + k2) (the iterator's own copies of C1 and C2, held for its
//! lifetime), M = 2 for coulomb/erfc and 4 for erf (setup, below).
//!
//! * half-transformed: (P|μ q) = Σ_ν (P|μν) C2_νq is built ONCE (aux block by
//!   aux block, so the AO tensor is whole only when a = A) and kept; each
//!   batch is then two GEMMs (C1 over μ, then the metric). Peak
//!   max(M·A² + C, A² + C + A·n·k2 + T + max(a·n², 2·T)).
//! * recompute: each batch rebuilds the raw (P|μν) blocks and contracts them
//!   with C1[:, batch] and C2, writing each block's rows straight into the
//!   batch. Peak max(M·A² + C, A² + C + 2·T + max(a·n², T)).
//!
//! M·A² is the metric setup: the metric and its Cholesky factor (coulomb,
//! erfc), or for erf the metric, its eigenvectors, the scaled eigenvectors
//! and their product (`metric_inverse_sqrt`'s regularized eigh; dsyev's
//! O(n) workspace is below that). The factor, A², stays resident. One T in
//! each stage is the PREVIOUS batch, which a `for` loop still holds while
//! the next is computed (measured: without it, benzene cc-pVTZ at
//! max_gb=0.25 overshot the plan by one batch). Not counted: the
//! libint 3-center engines, one per rayon worker inside `eri3_block`
//! (measured ~20 MiB each for benzene cc-pVTZ / cc-pVTZ-RI) and per-worker
//! GEMM scratch (one (b, n) or (n, k2) panel per thread), as in `ao2mo`.
//!
//! Half-transformed runs whenever its peak fits at the batch size (it
//! computes each 3-index integral once; recompute computes them once per
//! batch). Unless `batch_size` is given, the batch is the largest that fits,
//! with a raw block of at least one aux shell (one aux row if even that does
//! not fit); a given `batch_size` must fit with one aux row, and its raw
//! block starts at one aux shell when that fits the batch. The raw block then
//! grows into what is left, up to all of A. When neither path fits the batch
//! (one row unless `batch_size` is given) with one aux row, the call raises
//! `ValueError` naming the GiB it needs. Shapes are read and the plan made
//! before C1 and C2 are copied.

use super::{checked_coeffs, make_err, parse_operator, PyAoIntegrals, DEFAULT_ERI_MAX_GB};
use crate::PyBasisSet;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::{Operator, OperatorKind};
use ferric_integrals::threeindex::{coulomb_metric_2c, eri3_block};
use ndarray::{s, Array2, Array3, ArrayView2, ArrayViewMut2, Axis};
use numpy::{PyArray3, PyReadonlyArray2, PyUntypedArrayMethods};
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
    /// (A, A) matrices live while the metric's inverse square root is
    /// formed (module docs: M).
    pub setup_metrics: usize,
}

impl DfDims {
    /// M of the module docs for `op`: 4 for erf's regularized eigh (metric,
    /// eigenvectors, scaled eigenvectors, product), 2 for the Cholesky
    /// factor of every other kernel `metric_inverse_sqrt` accepts.
    pub(super) fn setup_metrics_for(op: Operator) -> usize {
        match op.kind {
            OperatorKind::ErfCoulomb => 4,
            _ => 2,
        }
    }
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
    let coeffs = d.nao.saturating_mul(d.k1.saturating_add(d.k2));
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
    let setup = metric.saturating_mul(d.setup_metrics.max(2));
    stage.max(setup).saturating_add(coeffs)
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
        // Raw block floor: one aux shell when that fits the batch (one row
        // when the batch is the planner's to pick), else one aux row. A given
        // batch is accepted when it fits with one aux row.
        let (b, floor) = match batch {
            Some(b) => {
                let b = b.min(rows);
                if !fits(b, 1) {
                    continue;
                }
                (b, if fits(b, shell_floor) { shell_floor } else { 1 })
            }
            None => {
                let floor = if fits(1, shell_floor) { shell_floor } else { 1 };
                match largest(1, rows, |b| fits(b, floor)) {
                    Some(b) => (b, floor),
                    None => continue,
                }
            }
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
             nao={}, k1={}, k2={}: the metric setup, two fitted rows, one raw aux row and \
             the coefficients); raise max_gb",
            gb(peak(DfBatchPath::Recompute, d, 1, 1)),
            d.naux,
            d.nao,
            d.k1,
            d.k2
        ),
    })
}

/// out[P, r, c] = Σ_μν cl_μr cr_νc raw[P, μ, ν] for one raw block, written
/// into `out` (rows, kl·kr) in place (no block-sized buffer); the smaller of
/// kl, kr is contracted first. Parallel over P (disjoint output rows).
fn mo_block_into(
    raw: &Array3<f64>,
    cl: ArrayView2<'_, f64>,
    cr: ArrayView2<'_, f64>,
    mut out: ArrayViewMut2<'_, f64>,
) {
    let (kl, kr) = (cl.ncols(), cr.ncols());
    debug_assert_eq!(out.dim(), (raw.shape()[0], kl * kr));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(raw.axis_iter(Axis(0)).into_par_iter())
        .for_each(|(mut row, g)| {
            let m = if kl <= kr {
                cl.t().dot(&g).dot(&cr)
            } else {
                cl.t().dot(&g.dot(&cr))
            };
            row.iter_mut().zip(m.iter()).for_each(|(o, v)| *o = *v);
        });
}

/// Aux-row block edges `[p0, p1)` of width `block` over `naux`.
fn aux_blocks(naux: usize, block: usize) -> impl Iterator<Item = (usize, usize)> {
    let block = block.max(1);
    (0..naux)
        .step_by(block)
        .map(move |p0| (p0, (p0 + block).min(naux)))
}

/// (P|μ q) = Σ_ν (P|μν) C2_νq as (naux, nao, k2), from raw blocks of
/// `aux_block` rows (the AO tensor is whole only when `aux_block` = naux).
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
    /// Rows `[p0, p1)` of the fitted B this iterator yields (all of naux
    /// unless `aux_range` was given).
    band: (usize, usize),
}

impl PyDfMoBatches {
    /// Fitted B for rows [i0, i1) of p, (naux, i1 - i0, k2).
    fn batch(&self, i0: usize, i1: usize) -> Result<Array3<f64>, FerricError> {
        let ints = self.ints.get();
        let (naux, k2) = (self.dfbs.nbasis(), self.c2.ncols());
        let c1b = self.c1.slice(s![.., i0..i1]);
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
                    mo_block_into(&raw, c1b, self.c2.view(), t.slice_mut(s![p0..p1, ..]));
                }
                t
            }
        };
        // B[band] = V^-1/2[band, :] . t: the fit mixes every raw row Q, so t
        // is whole, but only this rank's rows of the product are formed.
        let (p0, p1) = self.band;
        let mut b = Array2::<f64>::zeros((p1 - p0, nb * k2));
        let rows = self.v_is.slice(s![p0..p1, ..]);
        ferric_core::linalg::par_gemm_into(1.0, &rows, &t.view(), 0.0, b.view_mut());
        drop(t);
        Ok(b.into_shape_with_order((p1 - p0, nb, k2))
            .expect("contiguous"))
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
    /// Length of B's first axis: the auxiliary functions, or the width of
    /// `aux_range` when one was given.
    #[getter]
    fn naux(&self) -> usize {
        self.band.1 - self.band.0
    }
    /// Rows `(p0, p1)` of the full fitted B this iterator yields.
    #[getter]
    fn aux_range(&self) -> (usize, usize) {
        self.band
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
    /// Rows `[p0, p1)` of the fitted B to yield (default: all of naux).
    pub(super) aux_range: Option<(usize, usize)>,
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
        aux_range,
    } = opts;
    let py = slf.py();
    let ints = slf.get();
    let op = parse_operator(operator, omega)?;
    let n = ints.prep.nbasis();
    // Shapes only: the copies (and their finiteness scan) wait for the plan,
    // so a budget that cannot hold them refuses before allocating them.
    let (k1, k2) = (coeff_cols(&c1, n, "c1")?, coeff_cols(&c2, n, "c2")?);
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
        k1,
        k2,
        max_aux_shell: dfbs.shell_dims().iter().copied().max().unwrap_or(1),
        setup_metrics: DfDims::setup_metrics_for(op),
    };
    let band = check_aux_range(aux_range, dfbs.nbasis(), "df_mo_batches")?;
    let budget_words = (max_gb * GIB / 8.0) as usize;
    let plan = df_batch_plan(dims, batch_size, budget_words).map_err(crate::errors::input_err)?;
    let (c1, c2) = (checked_coeffs(c1, n, "c1")?, checked_coeffs(c2, n, "c2")?);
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
        band,
    })
}

/// `aux_range` checked against `naux`: `[p0, p1)` with `p0 <= p1 <= naux`
/// (an empty band is allowed: a rank with no rows when ranks exceed naux).
pub(super) fn check_aux_range(
    r: Option<(usize, usize)>,
    naux: usize,
    what: &str,
) -> PyResult<(usize, usize)> {
    let (p0, p1) = r.unwrap_or((0, naux));
    if p0 > p1 || p1 > naux {
        return Err(crate::errors::input_err(format!(
            "{what}: aux_range=({p0}, {p1}) must satisfy 0 <= p0 <= p1 <= naux={naux}"
        )));
    }
    Ok((p0, p1))
}

/// Rows `[p0, p1)` of the fitted `df_mo` tensor, (p1 - p0, k1, k2):
/// B[P] = sum_Q V^-1/2[P, Q] (Q|pq). The raw (Q|mu nu) blocks stream (about
/// 512 MiB of AO rows at a time) and each is MO-transformed and folded into
/// the band at once, so neither the (naux, nao, nao) nor the (naux, k1, k2)
/// tensor is ever held: per rank, the metric factor (naux^2) plus the band.
pub(super) fn df_mo_band(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    c1: &Array2<f64>,
    c2: &Array2<f64>,
    band: (usize, usize),
) -> Result<Array3<f64>, FerricError> {
    let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
    let (k1, k2) = (c1.ncols(), c2.ncols());
    let (p0, p1) = band;
    let v = coulomb_metric_2c(op, dfbs)?;
    let v_is = ferric_mp2::rimp2::metric_inverse_sqrt(&v, op)?;
    drop(v);
    let mut out = Array2::<f64>::zeros((p1 - p0, k1 * k2));
    if p1 > p0 {
        let block = ((1usize << 26) / (nao * nao).max(1)).max(1);
        for (q0, q1) in aux_blocks(naux, block) {
            let raw = eri3_block(op, obs, dfbs, q0, q1)?;
            let mo = ferric_mp2::mo_transform::transform_3center_ov(&raw, c1, c2);
            drop(raw);
            let flat = mo
                .into_shape_with_order((q1 - q0, k1 * k2))
                .expect("contiguous");
            let rows = v_is.slice(s![p0..p1, q0..q1]);
            // The first block writes `out` (beta 0, so the zeros are never
            // read); later blocks accumulate into it (beta 1): no
            // band-sized temporary per raw block.
            let beta = if q0 == 0 { 0.0 } else { 1.0 };
            ferric_core::linalg::par_gemm_into(1.0, &rows, &flat.view(), beta, out.view_mut());
        }
    }
    Ok(out
        .into_shape_with_order((p1 - p0, k1, k2))
        .expect("contiguous"))
}

/// Columns of a `(nao, k)` coefficient argument, read from its shape alone
/// (no copy); the message is `checked_coeffs`'.
fn coeff_cols(c: &PyReadonlyArray2<'_, f64>, nao: usize, what: &str) -> PyResult<usize> {
    let (rows, cols) = (c.shape()[0], c.shape()[1]);
    if rows != nao {
        return Err(crate::errors::input_err(format!(
            "{what} has shape {:?}, expected ({nao}, k)",
            (rows, cols)
        )));
    }
    Ok(cols)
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
            setup_metrics: 2,
        }
    }

    /// n·(k1 + k2): the iterator's coefficient copies.
    fn coeffs(d: DfDims) -> usize {
        d.nao * (d.k1 + d.k2)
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

    #[test]
    fn peak_counts_the_coefficient_copies() {
        // recompute, b = 2, a = 7: A² + 2T + a·n² + n·(k1 + k2)
        let d = dims();
        assert_eq!(
            peak(DfBatchPath::Recompute, d, 2, 7),
            10_000 + 2 * 6_000 + 7 * 2_500 + coeffs(d)
        );
        let wide = DfDims { k1: 4_000, ..d };
        assert_eq!(
            peak(DfBatchPath::Recompute, wide, 2, 7) - peak(DfBatchPath::Recompute, d, 2, 7),
            d.nao * (4_000 - 40)
        );
        // A budget below the copies alone refuses before anything is held.
        let e = df_batch_plan(wide, None, coeffs(wide)).unwrap_err();
        assert!(e.contains("one row"), "{e}");
    }

    #[test]
    fn erf_setup_holds_four_metric_sized_matrices() {
        let d = DfDims {
            setup_metrics: 4,
            ..dims()
        };
        let one_row = peak(DfBatchPath::Recompute, d, 1, 1);
        assert_eq!(one_row, 4 * d.naux * d.naux + coeffs(d));
        assert!(df_batch_plan(d, None, one_row).is_ok());
        let e = df_batch_plan(d, None, one_row - 1).unwrap_err();
        assert!(e.contains("one row"), "{e}");
        // The Cholesky kernels plan at that budget.
        assert!(df_batch_plan(dims(), None, one_row - 1).is_ok());
        assert_eq!(
            DfDims::setup_metrics_for(Operator::erf(0.4)),
            4,
            "erf: eigh path"
        );
        assert_eq!(DfDims::setup_metrics_for(Operator::erfc(0.4)), 2);
        assert_eq!(DfDims::setup_metrics_for(Operator::coulomb()), 2);
    }

    /// The two GiB figures of a refusal message, in order.
    fn gib_figures(e: &str) -> (f64, f64) {
        let need = e.split("needs ").nth(1).unwrap().split(' ').next().unwrap();
        let have = e
            .split("max_gb=")
            .nth(1)
            .unwrap()
            .split(' ')
            .next()
            .unwrap();
        (need.parse().unwrap(), have.parse().unwrap())
    }

    #[test]
    fn explicit_batch_is_validated_at_one_aux_row() {
        // b = 5 fits with one aux row (A² + 2T + T + C = 58,500) but not
        // with one aux shell of 7 rows (A² + 2T + 7·n² + C = 61,000).
        let d = dims();
        let budget = 10_000 + 3 * 15_000 + coeffs(d);
        assert_eq!(peak(DfBatchPath::Recompute, d, 5, 1), budget);
        assert!(peak(DfBatchPath::Recompute, d, 5, 7) > budget);
        let p = df_batch_plan(d, Some(5), budget).unwrap();
        assert_eq!((p.path, p.batch), (DfBatchPath::Recompute, 5));
        assert_eq!(p.aux_block, 6);
        assert!(p.peak_words <= budget);
        assert!(df_batch_plan(d, Some(5), budget - 1).is_err());
        // Below it, the message's requirement (at one aux row) exceeds its
        // budget (it used to report the same figure as both).
        let e = df_batch_plan(d, Some(5), budget - 2_000).unwrap_err();
        assert!(e.contains("batch_size=5"), "{e}");
        let (need, have) = gib_figures(&e);
        assert!(need > have, "{e}");
        // The planner's own pick keeps the one-shell floor.
        let p = df_batch_plan(d, None, budget).unwrap();
        assert!(p.aux_block >= d.max_aux_shell, "{p:?}");
    }

    #[test]
    fn mo_block_writes_only_its_rows_of_the_batch() {
        let (np, n, kl, kr) = (3, 4, 2, 3);
        let f = |i: usize| ((i * 37 % 11) as f64 - 5.0) / 7.0;
        let raw = Array3::from_shape_fn((np, n, n), |(p, m, v)| f(p * 16 + m * 4 + v));
        let cl = Array2::from_shape_fn((n, kl), |(m, r)| f(3 * m + r + 1));
        let cr = Array2::from_shape_fn((n, kr), |(v, c)| f(5 * v + c + 2));
        let mut t = Array2::<f64>::from_elem((np + 2, kl * kr), 9.0);
        mo_block_into(&raw, cl.view(), cr.view(), t.slice_mut(s![1..1 + np, ..]));
        for p in 0..np {
            for r in 0..kl {
                for c in 0..kr {
                    let mut want = 0.0;
                    for m in 0..n {
                        for v in 0..n {
                            want += cl[[m, r]] * cr[[v, c]] * raw[[p, m, v]];
                        }
                    }
                    assert!((t[[1 + p, r * kr + c]] - want).abs() < 1e-12);
                }
            }
        }
        assert!(t
            .row(0)
            .iter()
            .chain(t.row(np + 1).iter())
            .all(|&x| x == 9.0));
    }
}
